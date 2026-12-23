"""Workflow graph model, node definitions and LLM client protocols."""

from __future__ import annotations

import json
import threading
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable


class SimulatedCrash(BaseException):
    """Simulated process crash; bypasses Exception retry handlers."""


class BudgetExceededError(RuntimeError):
    pass


class NodeTimeoutError(TimeoutError):
    pass


class OutputValidationError(ValueError):
    pass


class ApprovalRejectedError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    tokens: int = 0


class HeuristicLLM:
    """Deterministic offline LLM stand-in: handler(prompt) -> str or (str, tokens)."""

    def __init__(self, handler: Callable[[str], Any] | None = None, tokens_per_call: int = 64):
        self.handler = handler or (lambda prompt: f"LLM response for: {prompt[:120]}")
        self.tokens_per_call = tokens_per_call

    def complete(self, prompt: str) -> LLMResult:
        res = self.handler(prompt)
        if isinstance(res, tuple):
            return LLMResult(str(res[0]), int(res[1]))
        return LLMResult(str(res), self.tokens_per_call)


class OpenAICompatibleLLM:
    """Minimal OpenAI-compatible chat completions client."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(self, prompt: str) -> LLMResult:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"].get("content") or ""
        tokens = int((data.get("usage") or {}).get("total_tokens") or max(1, len(text) // 2))
        return LLMResult(text, tokens)


class TokenLedger:
    def __init__(self, budget: int | None = None, initial: int = 0):
        self.budget = budget
        self.used = initial
        self._lock = threading.Lock()

    def consume(self, tokens: int) -> None:
        with self._lock:
            if self.budget is not None and self.used + tokens > self.budget:
                raise BudgetExceededError(f"token budget exceeded: {self.used}+{tokens}>{self.budget}")
            self.used += tokens


class NodeContext:
    def __init__(self, node_id: str, run_id: str, params: dict[str, Any], inputs: dict[str, Any], engine: Any, node: "Node"):
        self.node_id = node_id
        self.run_id = run_id
        self.params = params
        self.inputs = inputs
        self.engine = engine
        self.node = node
        self.approval = engine.store.get_approval(run_id, node_id)

    @property
    def llm(self):
        return self.engine.llm

    def call_llm(self, prompt: str) -> str:
        res = self.engine.llm.complete(prompt)
        self.engine.ledger.consume(res.tokens)
        self.engine._tokens_delta += res.tokens
        return res.text


@dataclass
class Node:
    id: str
    fn: Callable[[NodeContext], Any] | None = None
    depends_on: tuple[str, ...] = ()
    condition: Callable[[dict[str, Any]], bool] | None = None
    kind: str = "task"  # task | llm | tool | approval
    max_retries: int = 0
    retry_delay: float = 0.05
    backoff: float = 2.0
    timeout: float = 15.0
    output_schema: dict[str, Any] | None = None
    on_error: str = "fail"  # fail | continue
    require_deps: bool = True


class Workflow:
    def __init__(self, name: str = "workflow"):
        self.name = name
        self.nodes: dict[str, Node] = {}

    def add(self, node: Node) -> "Workflow":
        if node.id in self.nodes:
            raise ValueError(f"duplicate node id: {node.id}")
        self.nodes[node.id] = node
        return self

    def validate(self) -> list[str]:
        order: list[str] = []
        indeg = {nid: 0 for nid in self.nodes}
        adj: dict[str, list[str]] = {nid: [] for nid in self.nodes}
        for nid, n in self.nodes.items():
            for dep in n.depends_on:
                if dep not in self.nodes:
                    raise ValueError(f"node {nid} depends on unknown node {dep}")
                adj[dep].append(nid)
                indeg[nid] += 1
        q = deque(sorted(nid for nid, d in indeg.items() if d == 0))
        while q:
            u = q.popleft()
            order.append(u)
            for v in sorted(adj[u]):
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        if len(order) != len(self.nodes):
            raise ValueError("workflow contains a dependency cycle")
        return order

    def topo_order(self) -> list[str]:
        return self.validate()
