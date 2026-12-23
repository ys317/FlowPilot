"""DAG scheduler with parallel execution, retries, timeouts, checkpoints and HITL."""

from __future__ import annotations

import concurrent.futures
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from .model import (
    ApprovalRejectedError,
    HeuristicLLM,
    Node,
    NodeContext,
    NodeTimeoutError,
    OutputValidationError,
    SimulatedCrash,
    TokenLedger,
    Workflow,
)
from .schema import validate as validate_schema
from .store import SQLiteStore


class _PauseSignal(Exception):
    pass


TERMINAL_OK = {"completed", "skipped", "degraded"}


@dataclass
class RunResult:
    run_id: str
    status: str  # completed | paused | failed | interrupted
    outputs: dict[str, Any]
    stats: dict[str, Any]
    error: str | None = None


class Engine:
    def __init__(self, db_path: str = ":memory:", llm: Any | None = None, token_budget: int | None = None):
        self.store = SQLiteStore(db_path)
        self.llm = llm or HeuristicLLM()
        self.token_budget = token_budget
        self.ledger = TokenLedger(token_budget)
        self._tokens_delta = 0
        self._delta_lock = threading.Lock()

    def close(self) -> None:
        self.store.close()

    def run(self, wf: Workflow, inputs: dict[str, Any] | None = None, run_id: str | None = None,
            max_workers: int = 4, mode: str = "parallel",
            on_node_complete: Callable[[str], None] | None = None) -> RunResult:
        wf.validate()
        run_id = run_id or f"run_{uuid.uuid4().hex[:10]}"
        inputs = inputs or {}
        self.store.create_run(run_id, inputs)
        t0 = time.perf_counter()
        return self._loop(wf, inputs, run_id, t0, max_workers, mode, on_node_complete, start_fresh=True)

    def resume(self, wf: Workflow, run_id: str, approvals: dict[str, bool] | None = None,
               max_workers: int = 4, mode: str = "parallel",
               on_node_complete: Callable[[str], None] | None = None) -> RunResult:
        wf.validate()
        inputs = __import__("json").loads(self.store.get_run(run_id)["inputs"])
        for nid, decision in (approvals or {}).items():
            self.store.set_approval(run_id, nid, decision)
        t0 = time.perf_counter()
        return self._loop(wf, inputs, run_id, t0, max_workers, mode, on_node_complete, start_fresh=False)

    def _loop(self, wf: Workflow, inputs: dict[str, Any], run_id: str, t0: float, max_workers: int, mode: str,
              on_node_complete: Callable[[str], None] | None, start_fresh: bool) -> RunResult:
        self.ledger = TokenLedger(self.token_budget, initial=0 if start_fresh else (self.store.get_run(run_id) or {}).get("tokens_used", 0))
        rows = self.store.get_nodes(run_id)
        states: dict[str, str] = {}
        outputs: dict[str, Any] = {}
        latencies: dict[str, float] = {}
        resumed_skips = 0

        for nid in wf.topo_order():
            r = rows.get(nid)
            if r and r["status"] == "completed":
                states[nid] = "completed"
                outputs[nid] = r["output"]
                latencies[nid] = r["latency_ms"]
                resumed_skips += 1
            elif r and r["status"] == "skipped":
                states[nid] = "skipped"

        executed = 0
        retries = 0
        cond_skips = 0
        pause_requested = False
        hard_error: str | None = None
        status = "running"
        futures: dict[concurrent.futures.Future, str] = {}
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="flowpilot")
        topo = wf.topo_order()
        topo_index = {nid: i for i, nid in enumerate(topo)}

        def deps_satisfied(n: Node) -> tuple[bool, bool]:
            """Return (all_terminal, dep_failed_or_skipped)."""
            bad = False
            for dep in n.depends_on:
                st = states.get(dep)
                if st not in TERMINAL_OK:
                    if st in ("failed", "awaiting_approval"):
                        bad = True
                    else:
                        return False, False
                elif st != "completed":
                    bad = True
            return True, bad

        def record(n: Node, fn_res: tuple[Any, int, float]) -> None:
            nonlocal executed, retries
            out, attempts, lat = fn_res
            retries += max(0, attempts - 1)
            executed += 1
            latencies[n.id] = lat
            states[n.id] = "completed"
            outputs[n.id] = out
            with self._delta_lock:
                pass
            if on_node_complete is not None:
                on_node_complete(n.id)  # may raise SimulatedCrash after checkpoint committed

        try:
            while len(states) < len(wf.nodes):
                # 1. Skip nodes whose dependencies were skipped/degraded or condition is false.
                changed = True
                while changed and not pause_requested and hard_error is None:
                    changed = False
                    for nid in topo:
                        if nid in states:
                            continue
                        n = wf.nodes[nid]
                        term, dep_bad = deps_satisfied(n)
                        if not term:
                            continue
                        if dep_bad and n.require_deps:
                            states[nid] = "skipped"
                            cond_skips += 1
                            self.store.set_node(run_id, nid, "skipped", output=None,
                                                event="node_skipped", event_payload={"reason": "dependency_not_completed"})
                            changed = True
                            continue
                        if n.condition is not None and not n.condition(outputs):
                            states[nid] = "skipped"
                            cond_skips += 1
                            self.store.set_node(run_id, nid, "skipped", output=None,
                                                event="node_skipped", event_payload={"reason": "condition_false"})
                            changed = True
                            continue

                # 2. Schedule ready nodes (unless paused/failing).
                if not pause_requested and hard_error is None:
                    for nid in topo:
                        if nid in states or any(nid in futs.values() for futs in [futures]):
                            continue
                        n = wf.nodes[nid]
                        term, _ = deps_satisfied(n)
                        if not term:
                            continue
                        if mode == "sequential" and len(futures) >= 1:
                            break
                        fut = pool.submit(self._run_one, n, run_id, inputs, dict(outputs))
                        futures[fut] = nid

                if not futures:
                    if pause_requested:
                        status = "paused"
                        break
                    if len(states) < len(wf.nodes):
                        hard_error = "deadlock or unsatisfied dependency"
                        status = "failed"
                        break
                    break

                done, _ = concurrent.futures.wait(list(futures.keys()), return_when=concurrent.futures.FIRST_COMPLETED)
                for fut in sorted(done, key=lambda f: topo_index[futures[f]]):
                    nid = futures.pop(fut)
                    n = wf.nodes[nid]
                    try:
                        out, attempts, lat = fut.result()
                        record(n, (out, attempts, lat))
                    except _PauseSignal:
                        pause_requested = True
                        states[nid] = "awaiting_approval"
                        self.store.set_node(run_id, nid, "awaiting_approval", output=None)
                        self.store.event(run_id, nid, "approval_requested", {})
                    except SimulatedCrash as crash:
                        # Process-crash semantics: stop scheduling; already persisted checkpoints survive.
                        for f2 in futures:
                            f2.cancel()
                        status = "interrupted"
                        hard_error = str(crash)
                        break
                    except Exception as exc:
                        if n.on_error == "continue":
                            states[nid] = "completed"
                            outputs[nid] = None
                            executed += 1
                            self.store.set_node(run_id, nid, "completed", output=None, error=str(exc))
                            self.store.event(run_id, nid, "error_tolerated", {"error": str(exc)})
                        else:
                            states[nid] = "failed"
                            hard_error = f"{nid}: {type(exc).__name__}: {exc}"
                            self.store.set_node(run_id, nid, "failed", error=str(exc))
                            for f2 in list(futures):
                                f2.cancel()
                            status = "failed"
                            break
                if status in ("failed", "interrupted"):
                    break

            if status == "running":
                status = "paused" if pause_requested else "completed"
        except SimulatedCrash as crash:
            status = "interrupted"
            hard_error = str(crash)
            for f in futures:
                f.cancel()
        finally:
            pool.shutdown(wait=True)

        final_status = status if status in ("completed", "paused", "failed", "interrupted") else "failed"
        self.store.set_run_status(run_id, final_status, self.ledger.used)
        stats = {
            "wall_ms": round((time.perf_counter() - t0) * 1000, 3),
            "executed_nodes": executed,
            "resumed_completed_skips": resumed_skips,
            "condition_or_dep_skips": cond_skips,
            "retry_attempts": retries,
            "tokens_used": self.ledger.used,
            "node_latencies_ms": {k: round(v, 3) for k, v in latencies.items()},
        }
        return RunResult(run_id, final_status, outputs, stats, hard_error)

    def _run_one(self, n: Node, run_id: str, inputs: dict[str, Any], outputs_snapshot: dict[str, Any]) -> tuple[Any, int, float]:
        t0 = time.perf_counter()
        ctx = NodeContext(n.id, run_id, inputs, {k: outputs_snapshot[k] for k in n.depends_on if k in outputs_snapshot}, self, n)
        max_attempts = n.max_retries + 1
        last_err: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            try:
                if n.kind == "approval":
                    if ctx.approval is None:
                        raise _PauseSignal()
                    if ctx.approval is False:
                        raise ApprovalRejectedError(f"approval rejected for node {n.id}")
                    out = self._call_with_timeout(n.fn, ctx, n.timeout) if n.fn is not None else {"approved": True}
                else:
                    out = self._call_with_timeout(n.fn, ctx, n.timeout) if n.fn is not None else None

                if n.output_schema is not None:
                    errs = validate_schema(out, n.output_schema)
                    if errs:
                        raise OutputValidationError("; ".join(errs[:3]))
                lat = (time.perf_counter() - t0) * 1000
                self.store.set_node(run_id, n.id, "completed", attempt=attempt, output=out, latency_ms=lat,
                                    event="node_completed", event_payload={"attempt": attempt, "latency_ms": round(lat, 3)})
                return out, attempt, lat
            except _PauseSignal:
                raise
            except SimulatedCrash:
                raise
            except Exception as exc:
                last_err = exc
                self.store.event(run_id, n.id, "attempt_failed", {"attempt": attempt, "error": str(exc)})
                if attempt < max_attempts:
                    delay = min(2.0, n.retry_delay * (n.backoff ** (attempt - 1)))
                    time.sleep(delay)
                    continue
        raise last_err if last_err is not None else RuntimeError("node failed")

    @staticmethod
    def _call_with_timeout(fn: Callable[[NodeContext], Any], ctx: NodeContext, timeout: float) -> Any:
        box: list[Any] = []
        err: list[BaseException] = []

        def target():
            try:
                box.append(fn(ctx))
            except BaseException as exc:
                err.append(exc)

        th = threading.Thread(target=target, daemon=True)
        th.start()
        th.join(timeout=timeout)
        if th.is_alive():
            raise NodeTimeoutError(f"node {ctx.node_id} exceeded timeout {timeout}s")
        if err:
            raise err[0]
        return box[0] if box else None
