"""
Tiny event recorder for the local harness.

The local stand-ins (LLM gateway wrapper, SQL cursor, vector index) call
`record(...)` at each step; `run.py` subscribes a printer so you can watch the
request move through the pipeline live.
"""

import contextvars
import threading
from typing import Any, Callable

# Which SQL agent the current thread is working for (set by run.py around
# run_sql_agent). None for router / synthesize steps.
current_agent: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_agent", default=None
)

_lock = threading.Lock()
_events: list[dict[str, Any]] = []
_listeners: list[Callable[[dict[str, Any]], None]] = []


def record(kind: str, **data: Any) -> None:
    event = {"kind": kind, "agent": current_agent.get(), **data}
    with _lock:
        _events.append(event)
        listeners = list(_listeners)
    # Call listeners outside the lock: they print, and one that calls events() would otherwise deadlock.
    for listener in listeners:
        listener(event)


def subscribe(listener: Callable[[dict[str, Any]], None]) -> None:
    with _lock:
        _listeners.append(listener)


def events() -> list[dict[str, Any]]:
    with _lock:
        return list(_events)


def reset() -> None:
    with _lock:
        _events.clear()
