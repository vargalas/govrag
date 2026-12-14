"""LangSmith tracing as GovRAG sees it (D2-08): whether it is on, and sending what it holds.

GovRAG reads none of the ``LANGSMITH_`` variables and passes no key anywhere: the langsmith
library reads them. Tracing must never break or hold up a command, so nothing here raises and
nothing waits longer than it is told to.
"""

from __future__ import annotations

import threading


def tracing_on() -> bool:
    """Whether langsmith will trace runs in this process; ``False`` if it cannot tell."""
    try:
        from langsmith import utils

        return bool(utils.tracing_is_enabled())
    except Exception:
        return False


def flush_traces(timeout_s: float = 10.0) -> bool:
    """Send what tracing holds, waiting at most ``timeout_s``.

    ``True`` when tracing is off or everything was handed over in time. ``False`` when the wait
    timed out or failed: langsmith's sender may then still be waiting on the endpoint, and a
    command that ends normally would wait for it (plan check M8).
    """
    if not tracing_on():
        return True
    done = threading.Event()
    failed = threading.Event()

    def _flush() -> None:
        try:
            from langchain_core.tracers import langchain

            langchain.wait_for_all_tracers()
        except Exception:
            failed.set()
        finally:
            done.set()

    try:
        threading.Thread(target=_flush, name="govrag-flush-traces", daemon=True).start()
    except Exception:
        return False
    return done.wait(timeout_s) and not failed.is_set()
