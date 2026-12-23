"""Reproducible engineering benchmark for FlowPilot."""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path

from .engine import Engine
from .model import Node, SimulatedCrash, Workflow


def make_agent_dag(work_ms: int = 25) -> Workflow:
    def work(key):
        def fn(c):
            time.sleep(work_ms / 1000.0)
            return f"{key}_done"
        return fn
    wf = Workflow("multi_agent_research")
    wf.add(Node("planner", work("plan")))
    for i in range(4):
        wf.add(Node(f"research_{i}", work(f"r{i}"), depends_on=("planner",), kind="tool"))
    wf.add(Node("analyst_1", work("a1"), depends_on=("research_0", "research_1")))
    wf.add(Node("analyst_2", work("a2"), depends_on=("research_2", "research_3")))
    wf.add(Node("verifier", work("verify"), depends_on=("analyst_1", "analyst_2")))
    wf.add(Node("writer", work("write"), depends_on=("verifier",)))
    wf.add(Node("critic", work("critic"), depends_on=("writer",)))
    return wf


def run_benchmark(output: str | Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="flowpilot_bench_") as tmp:
        db = str(Path(tmp) / "bench.db")
        engine = Engine(db)
        wf = make_agent_dag(work_ms=25)

        seq_ms, par_ms = [], []
        for _ in range(25):
            seq_ms.append(engine.run(wf, mode="sequential").stats["wall_ms"])
        for _ in range(25):
            par_ms.append(engine.run(wf, mode="parallel", max_workers=8).stats["wall_ms"])
        seq_mean, par_mean = statistics.mean(seq_ms), statistics.mean(par_ms)

        # Scheduling + SQLite checkpoint overhead on 120 instant no-op nodes.
        noop = Workflow("noop")
        for i in range(120):
            noop.add(Node(f"n{i}", lambda c: i, depends_on=() if i == 0 else (f"n{i-1}",)))
        noop_times = []
        for _ in range(10):
            r = engine.run(noop)
            noop_times.append(r.stats["wall_ms"] / 120.0)

        # Crash-recovery across NEW Engine instances sharing the same SQLite DB.
        crash_wf = Workflow()
        crash_wf.add(Node("ingest", lambda c: "ingested"))
        for i in range(3):
            crash_wf.add(Node(f"branch_{i}", lambda c, i=i: f"b{i}", depends_on=("ingest",)))
        crash_wf.add(Node("merge", lambda c: "merged", depends_on=tuple(f"branch_{i}" for i in range(3))))
        crash_wf.add(Node("commit", lambda c: "committed", depends_on=("merge",)))

        resumed_ok = 0
        zero_reruns_cases = 0
        avoided_pre_completed_runs = 0
        for case in range(30):
            counts: dict[str, int] = {}
            wf_local = Workflow()
            for n in crash_wf.topo_order():
                orig_deps = crash_wf.nodes[n].depends_on
                def make_fn(name):
                    def fn(c):
                        counts[name] = counts.get(name, 0) + 1
                        return name
                    return fn
                wf_local.add(Node(n, make_fn(n), depends_on=orig_deps))

            db_case = str(Path(tmp) / f"crash_{case}.db")
            eng1 = Engine(db_case)
            def hook(nid, counts=counts):
                if nid == "merge":
                    raise SimulatedCrash("injected crash after merge checkpoint")
            r1 = eng1.run(wf_local, on_node_complete=hook)
            eng1.close()
            pre_counts = dict(counts)
            pre_completed = sum(1 for v in pre_counts.values() if v > 0)

            eng2 = Engine(db_case)
            r2 = eng2.resume(wf_local, r1.run_id)
            eng2.close()
            reran = sum(1 for k, v in counts.items() if pre_counts.get(k, 0) > 0 and v > pre_counts[k])
            if r1.status == "interrupted" and r2.status == "completed":
                resumed_ok += 1
            if reran == 0:
                zero_reruns_cases += 1
            avoided_pre_completed_runs += pre_completed

        # Transient failure + structured-output repair benchmark.
        schema = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["pass", "fail"]}, "confidence": {"type": "number", "minimum": 0, "maximum": 1}}, "required": ["verdict", "confidence"]}
        retry_ok, extra_retries = 0, 0
        for case in range(30):
            st = {"calls": 0}
            def flaky_llm_node(c, st=st):
                st["calls"] += 1
                if st["calls"] <= 2:
                    raise ConnectionError("simulated 429 rate limit")
                return {"verdict": "wrong_label", "confidence": 0.9}  # invalid enum -> schema retry
            # One node tests transient exceptions, another tests schema validation on follow-up.
            st2 = {"calls": 0}
            def schema_node(c, st2=st2):
                st2["calls"] += 1
                return {"verdict": "pass", "confidence": 0.8} if st2["calls"] >= 2 else {"verdict": "maybe", "confidence": 2.0}
            wf_r = Workflow().add(Node("api", flaky_llm_node, max_retries=4, retry_delay=0.002)).add(
                Node("struct", schema_node, depends_on=("api",), max_retries=2, retry_delay=0.001, output_schema=schema)
            )
            rr = engine.run(wf_r)
            retry_ok += int(rr.status == "completed" and rr.outputs.get("struct") == {"verdict": "pass", "confidence": 0.8})
            extra_retries += rr.stats["retry_attempts"]

        # HITL pause/resume safety.
        hitl_ok, unapproved_side_effects = 0, 0
        for case in range(20):
            side = {"dangerous": 0}
            wf_h = Workflow().add(Node("plan", lambda c: "plan")).add(Node("gate", kind="approval", depends_on=("plan",))).add(
                Node("exec", lambda c: side.__setitem__("dangerous", side["dangerous"] + 1), depends_on=("gate",))
            )
            p1 = engine.run(wf_h)
            if side["dangerous"] != 0:
                unapproved_side_effects += 1
            r1 = engine.resume(wf_h, p1.run_id, approvals={"gate": True})
            if r1.status == "completed" and side["dangerous"] == 1:
                hitl_ok += 1
            # Also test a rejection case for each case.
            side2 = {"dangerous": 0}
            wf_h2 = Workflow().add(Node("gate", kind="approval")).add(Node("exec", lambda c: side2.__setitem__("dangerous", side2["dangerous"] + 1), depends_on=("gate",)))
            p2 = engine.run(wf_h2)
            rj = engine.resume(wf_h2, p2.run_id, approvals={"gate": False})
            if side2["dangerous"] != 0 or rj.status != "failed":
                unapproved_side_effects += 1

        engine.close()

    report = {
        "benchmark": "FlowPilot DAG orchestration & fault-tolerance benchmark",
        "environment": "Windows, Python stdlib, real SQLite WAL persistence + simulated work sleeps",
        "dag_nodes": len(wf.nodes),
        "sequential_vs_parallel": {
            "runs_each": 25,
            "sequential_mean_ms": round(seq_mean, 2),
            "parallel_mean_ms": round(par_mean, 2),
            "speedup": round(seq_mean / par_mean, 2),
            "work_nodes_sleep_ms": 25,
        },
        "checkpoint_overhead": {
            "noop_nodes_per_run": 120,
            "mean_ms_per_node_including_sqlite_persistence": round(statistics.mean(noop_times), 3),
        },
        "crash_recovery": {
            "cases": 30,
            "resume_success_rate_pct": round(resumed_ok / 30 * 100, 2),
            "zero_pre_crash_reruns_rate_pct": round(zero_reruns_cases / 30 * 100, 2),
            "pre_crash_completed_executions_reused": avoided_pre_completed_runs,
        },
        "retry_and_schema_recovery": {
            "cases": 30,
            "recovered_rate_pct": round(retry_ok / 30 * 100, 2),
            "total_extra_attempts": extra_retries,
            "avg_extra_attempts_per_run": round(extra_retries / 30, 2),
        },
        "hitl": {
            "approved_runs": 20,
            "approved_resume_success_pct": round(hitl_ok / 20 * 100, 2),
            "unapproved_side_effects_in_approved_and_rejected_cases": unapproved_side_effects,
        },
    }
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_benchmark("reports/benchmark_report.json"), ensure_ascii=False, indent=2))
