import threading
import time

import pytest

from flowpilot import Engine, Node, SimulatedCrash, Workflow
from flowpilot.model import HeuristicLLM


def test_topo_and_cycle():
    wf = Workflow()
    wf.add(Node("b", depends_on=("a",))).add(Node("a")).add(Node("c", depends_on=("b",)))
    assert wf.topo_order().index("a") < wf.topo_order().index("b") < wf.topo_order().index("c")
    bad = Workflow()
    bad.add(Node("x", depends_on=("y",))).add(Node("y", depends_on=("x",)))
    with pytest.raises(ValueError):
        bad.validate()


def test_unknown_dependency_and_duplicate():
    wf = Workflow().add(Node("a", depends_on=("ghost",)))
    with pytest.raises(ValueError):
        wf.validate()
    with pytest.raises(ValueError):
        wf.add(Node("a"))


def test_chain_and_input_passing():
    wf = Workflow().add(Node("a", lambda c: 10)).add(Node("b", lambda c: c.inputs["a"] * 2, depends_on=("a",)))
    e = Engine()
    res = e.run(wf)
    assert res.status == "completed" and res.outputs["b"] == 20
    e.close()


def test_parallel_speedup():
    wf = Workflow().add(Node("root", lambda c: 1))
    for i in range(4):
        wf.add(Node(f"p{i}", lambda c: time.sleep(0.05) or i, depends_on=("root",)))
    e = Engine()
    seq = e.run(wf, mode="sequential").stats["wall_ms"]
    par = e.run(wf, mode="parallel", max_workers=4).stats["wall_ms"]
    assert par < seq * 0.65
    e.close()


def test_condition_branch_and_join():
    wf = Workflow().add(Node("start", lambda c: {"env": "prod"}))
    wf.add(Node("prod_path", lambda c: "prod_ok", depends_on=("start",), condition=lambda o: o["start"]["env"] == "prod"))
    wf.add(Node("dev_path", lambda c: "dev_ok", depends_on=("start",), condition=lambda o: o["start"]["env"] == "dev"))
    wf.add(Node("join", lambda c: "joined", depends_on=("prod_path", "dev_path"), require_deps=False))
    res = Engine().run(wf)
    assert res.status == "completed"
    assert res.outputs["prod_path"] == "prod_ok"
    assert res.outputs["join"] == "joined"
    assert "dev_path" not in res.outputs


def test_retry_transient_and_persisted_attempts(tmp_path):
    state = {"n": 0}
    def flaky(c):
        state["n"] += 1
        if state["n"] < 3:
            raise RuntimeError("transient")
        return "ok"
    wf = Workflow().add(Node("flaky", flaky, max_retries=3, retry_delay=0.005))
    db = tmp_path / "runs.db"
    e = Engine(str(db))
    res = e.run(wf)
    row = e.store.get_nodes(res.run_id)["flaky"]
    assert res.status == "completed" and row["attempt"] == 3
    assert any(ev["event"] == "attempt_failed" for ev in e.store.events(res.run_id))
    e.close()


def test_retry_exhausted_fails_run():
    wf = Workflow().add(Node("bad", lambda c: (_ for _ in ()).throw(ValueError("boom")), max_retries=1, retry_delay=0.001))
    res = Engine().run(wf)
    assert res.status == "failed" and "boom" in res.error


def test_structured_output_retry():
    attempts = {"n": 0}
    def build(c):
        attempts["n"] += 1
        return {"score": "bad"} if attempts["n"] == 1 else {"score": 92}
    schema = {"type": "object", "properties": {"score": {"type": "integer", "minimum": 0, "maximum": 100}}, "required": ["score"]}
    wf = Workflow().add(Node("gen", build, max_retries=2, retry_delay=0.001, output_schema=schema))
    res = Engine().run(wf)
    assert res.status == "completed" and res.outputs["gen"]["score"] == 92 and res.stats["retry_attempts"] == 1


def test_timeout_enforced():
    wf = Workflow().add(Node("slow", lambda c: time.sleep(0.4), timeout=0.05))
    t0 = time.perf_counter()
    res = Engine().run(wf)
    assert res.status == "failed" and (time.perf_counter() - t0) < 0.3


def test_on_error_continue():
    wf = Workflow().add(Node("err", lambda c: 1 / 0, on_error="continue")).add(Node("after", lambda c: "done", depends_on=("err",)))
    res = Engine().run(wf)
    assert res.status == "completed" and res.outputs["err"] is None and res.outputs["after"] == "done"


def test_token_budget_enforced():
    llm = HeuristicLLM(tokens_per_call=100)
    def call(c):
        return c.call_llm("hi")
    wf = Workflow().add(Node("one", call)).add(Node("two", call, depends_on=("one",)))
    e = Engine(llm=llm, token_budget=150)
    res = e.run(wf)
    assert res.status == "failed" and "budget" in res.error.lower()
    e.close()


def test_hitl_pause_resume_and_no_upstream_rerun(tmp_path):
    calls = {"prepare": 0, "deploy": 0}
    def prep(c):
        calls["prepare"] += 1
        return "plan"
    def deploy(c):
        calls["deploy"] += 1
        return "deployed"
    wf = Workflow().add(Node("prepare", prep)).add(Node("gate", kind="approval", depends_on=("prepare",))).add(Node("deploy", deploy, depends_on=("gate",)))
    db = str(tmp_path / "hitl.db")
    e1 = Engine(db)
    r1 = e1.run(wf)
    assert r1.status == "paused" and calls == {"prepare": 1, "deploy": 0}
    e1.close()

    e2 = Engine(db)
    r2 = e2.resume(wf, r1.run_id, approvals={"gate": True})
    assert r2.status == "completed" and calls == {"prepare": 1, "deploy": 1}
    assert r2.stats["resumed_completed_skips"] >= 1
    e2.close()


def test_hitl_rejection_blocks_side_effect():
    calls = []
    wf = Workflow().add(Node("gate", kind="approval")).add(Node("act", lambda c: calls.append(1), depends_on=("gate",)))
    e = Engine()
    r1 = e.run(wf)
    r2 = e.resume(wf, r1.run_id, approvals={"gate": False})
    assert r2.status == "failed" and calls == []
    e.close()


def test_crash_resume_new_instance_zero_reexecution(tmp_path):
    counts = {k: 0 for k in ("a", "b", "c", "d")}
    wf = Workflow()
    wf.add(Node("a", lambda c: counts.__setitem__("a", counts["a"] + 1) or "A"))
    wf.add(Node("b", lambda c: counts.__setitem__("b", counts["b"] + 1) or "B", depends_on=("a",)))
    wf.add(Node("c", lambda c: counts.__setitem__("c", counts["c"] + 1) or "C", depends_on=("b",)))
    wf.add(Node("d", lambda c: counts.__setitem__("d", counts["d"] + 1) or "D", depends_on=("b",)))
    db = str(tmp_path / "crash.db")
    e1 = Engine(db)
    def crash_hook(nid):
        if nid == "b":
            raise SimulatedCrash("power loss")
    r1 = e1.run(wf, on_node_complete=crash_hook)
    assert r1.status == "interrupted"
    e1.close()

    e2 = Engine(db)
    r2 = e2.resume(wf, r1.run_id)
    assert r2.status == "completed"
    assert counts == {"a": 1, "b": 1, "c": 1, "d": 1}
    e2.close()


def test_simulated_crash_not_retried():
    n = {"v": 0}
    def crasher(c):
        n["v"] += 1
        raise SimulatedCrash("fatal")
    wf = Workflow().add(Node("c", crasher, max_retries=5))
    res = Engine().run(wf)
    assert res.status == "interrupted" and n["v"] == 1


def test_resume_idempotent_completed_run():
    n = {"v": 0}
    wf = Workflow().add(Node("once", lambda c: n.__setitem__("v", n["v"] + 1) or n["v"]))
    e = Engine()
    r = e.run(wf)
    r2 = e.resume(wf, r.run_id)
    assert r2.status == "completed" and n["v"] == 1
    e.close()


@pytest.mark.parametrize("schema,val,ok", [
    ({"type": "string", "minLength": 2}, "a", False),
    ({"type": "string", "minLength": 2}, "ab", True),
    ({"type": "integer", "minimum": 1}, True, False),
    ({"type": "integer", "minimum": 1}, 3, True),
    ({"type": "object", "required": ["k"], "properties": {"k": {"type": "number"}}, "additionalProperties": False}, {"k": 1}, True),
    ({"type": "object", "required": ["k"]}, {}, False),
    ({"type": "array", "items": {"type": "string"}}, ["a", 2], False),
])
def test_output_schema_matrix(schema, val, ok):
    from flowpilot.schema import validate
    assert (not validate(val, schema)) is ok


@pytest.mark.parametrize("retries", [0, 1, 2, 4])
def test_retry_exact_attempt_count(retries):
    cnt = {"n": 0}
    def always_fail(c):
        cnt["n"] += 1
        raise RuntimeError("x")
    res = Engine().run(Workflow().add(Node("f", always_fail, max_retries=retries, retry_delay=0.0005)))
    assert res.status == "failed" and cnt["n"] == retries + 1


@pytest.mark.parametrize("n_branches", [2, 4, 8, 12])
def test_fanout_fanin_consistency(n_branches):
    wf = Workflow().add(Node("root", lambda c: 10))
    for i in range(n_branches):
        wf.add(Node(f"w{i}", lambda c, i=i: c.inputs["root"] + i, depends_on=("root",)))
    wf.add(Node("sum", lambda c: sum(c.inputs.values()), depends_on=tuple(f"w{i}" for i in range(n_branches))))
    res = Engine().run(wf, max_workers=n_branches)
    expected = sum(10 + i for i in range(n_branches))
    assert res.status == "completed" and res.outputs["sum"] == expected and res.stats["executed_nodes"] == n_branches + 2
