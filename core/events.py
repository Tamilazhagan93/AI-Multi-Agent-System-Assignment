"""Run context: carries the live event stream and per-request shared state."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class RunContext:
    """One instance per customer request.

    * emit(...) pushes a step event to every listener (web UI via SSE, CLI printer, tests).
    * state is a dict shared by the tools of one request (retry counter, best option…).
    """
    listeners: list[Callable[[dict], None]] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)
    events: list[dict] = field(default_factory=list)

    def emit(self, agent: str, type_: str, **data: Any) -> None:
        event = {"agent": agent, "type": type_, "ts": round(time.time(), 3), **data}
        with self.lock:
            self.events.append(event)
        for listener in self.listeners:
            try:
                listener(event)
            except Exception:
                pass


class QueueListener:
    """Collects events in a thread-safe queue (used by the SSE endpoint)."""

    def __init__(self) -> None:
        self.q: queue.Queue = queue.Queue()

    def __call__(self, event: dict) -> None:
        self.q.put(event)
