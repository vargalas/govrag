"""What ``govrag ui serve`` hands to the page: the API's address, Grafana's, the telemetry.

The command configures it in its own process before Streamlit starts, and the page reads it
there (D6-12, D6-13). A page that finds nothing was not started by the command. No Streamlit
import.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from govrag.telemetry import Telemetry


class NotConfigured(RuntimeError):
    """The page runs in a process that ``govrag ui serve`` did not configure."""


@dataclass(frozen=True)
class UiRuntime:
    api_url: str
    grafana_url: str | None
    telemetry: Telemetry
    profile: str


# A re-entrant lock: a shared object's builder may ask for another shared object.
_LOCK = threading.RLock()
_configured: UiRuntime | None = None
_shared: dict[str, object] = {}


def configure(runtime: UiRuntime) -> None:
    global _configured
    with _LOCK:
        _configured = runtime


def current() -> UiRuntime:
    """What the command configured; ``NotConfigured`` unless it did so in this process."""
    with _LOCK:
        held = _configured
    if held is None:
        raise NotConfigured("start the page with govrag ui serve")
    return held


def shared[T](name: str, build: Callable[[], T]) -> T:
    """One object per process and name, built once, under a lock (a client, a histogram)."""
    with _LOCK:
        if name not in _shared:
            _shared[name] = build()
        return _shared[name]  # type: ignore[return-value]


def reset() -> None:
    """Forget the configuration and the shared objects; for tests."""
    global _configured
    with _LOCK:
        _configured = None
        _shared.clear()
