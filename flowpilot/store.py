"""Thread-safe SQLite persistence for checkpoints, attempts, approvals and events."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str, separators=(",", ":"))


class SQLiteStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        with self._lock, self.conn:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    inputs TEXT NOT NULL,
                    tokens_used INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS node_runs (
                    run_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempt INTEGER NOT NULL DEFAULT 0,
                    output TEXT,
                    error TEXT,
                    latency_ms REAL NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (run_id, node_id)
                );
                CREATE TABLE IF NOT EXISTS approvals (
                    run_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    PRIMARY KEY (run_id, node_id)
                );
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    node_id TEXT,
                    event TEXT NOT NULL,
                    payload TEXT,
                    ts REAL NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def create_run(self, run_id: str, inputs: dict[str, Any]) -> None:
        now = time.time()
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO runs(run_id,status,inputs,tokens_used,created_at,updated_at) VALUES(?,?,?,?,?,?)",
                (run_id, "running", _dumps(inputs), 0, now, now),
            )
        self.event(run_id, None, "run_created", {})

    def set_run_status(self, run_id: str, status: str, tokens_used: int | None = None) -> None:
        with self._lock, self.conn:
            if tokens_used is None:
                self.conn.execute("UPDATE runs SET status=?, updated_at=? WHERE run_id=?", (status, time.time(), run_id))
            else:
                self.conn.execute("UPDATE runs SET status=?, tokens_used=?, updated_at=? WHERE run_id=?", (status, tokens_used, time.time(), run_id))
        self.event(run_id, None, "run_status", {"status": status})

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            return dict(row) if row else None

    def set_node(self, run_id: str, node_id: str, status: str, attempt: int = 1, output: Any = None,
                 error: str | None = None, latency_ms: float = 0.0,
                 event: str | None = None, event_payload: dict[str, Any] | None = None) -> None:
        # Persist node state and its audit event in ONE SQLite transaction.
        with self._lock, self.conn:
            self.conn.execute(
                """INSERT INTO node_runs(run_id,node_id,status,attempt,output,error,latency_ms,updated_at)
                   VALUES(?,?,?,?,?,?,?,?)
                   ON CONFLICT(run_id,node_id) DO UPDATE SET
                     status=excluded.status, attempt=excluded.attempt, output=excluded.output,
                     error=excluded.error, latency_ms=excluded.latency_ms, updated_at=excluded.updated_at""",
                (run_id, node_id, status, attempt, _dumps(output) if output is not None else None, error, latency_ms, time.time()),
            )
            if event is not None:
                self.conn.execute(
                    "INSERT INTO events(run_id,node_id,event,payload,ts) VALUES(?,?,?,?,?)",
                    (run_id, node_id, event, _dumps(event_payload or {}), time.time()),
                )

    def get_nodes(self, run_id: str) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM node_runs WHERE run_id=?", (run_id,)).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            d["output"] = json.loads(d["output"]) if d["output"] is not None else None
            out[d["node_id"]] = d
        return out

    def set_approval(self, run_id: str, node_id: str, approved: bool) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO approvals(run_id,node_id,approved) VALUES(?,?,?)",
                (run_id, node_id, int(approved)),
            )
        self.event(run_id, node_id, "approval_decided", {"approved": approved})

    def get_approval(self, run_id: str, node_id: str) -> bool | None:
        with self._lock:
            r = self.conn.execute("SELECT approved FROM approvals WHERE run_id=? AND node_id=?", (run_id, node_id)).fetchone()
            return bool(r["approved"]) if r is not None else None

    def event(self, run_id: str, node_id: str | None, event: str, payload: dict[str, Any]) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO events(run_id,node_id,event,payload,ts) VALUES(?,?,?,?,?)",
                (run_id, node_id, event, _dumps(payload), time.time()),
            )

    def events(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute("SELECT * FROM events WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
        return [dict(r) for r in rows]
