"""The sessions of one process (D5-06): which conversation threads exist, and which is in use.

A session is a thread of the process's one in-memory checkpointer, under the session id. It keeps
the conversation of its runs and nothing else (``govrag.agent.graph``). The table answers two
questions for plan 05-06's API:

- May a run start in this session now? ``claim`` lets one run per session through and marks the
  session busy; a second run of a busy session gets false, and the API answers it with 409.
  ``release`` ends the mark when the run ends. A release of a session the table does not know
  does nothing.
- Which sessions are kept? At most ``max_sessions``. A session claimed for the first time is
  added; over the limit, the least recently claimed session that is not busy is deleted from the
  checkpointer with its ``delete_thread``. A busy session is never deleted, so with every session
  busy the table holds one more until a run ends.

``drop`` deletes a thread that was never a session: the thread that a request with an invalid
session id ran on once. Which thread a run takes is the API's choice: the session id when it is
a UUID, a new one when the request brings none, a throwaway one for an invalid id.

The table is used from several threads at once, so each method holds the one lock. The
checkpointer is passed in, so this module imports no LangGraph.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from typing import Any

# The most sessions the process keeps (D5-06).
MAX_SESSIONS = 200


def new_session_id() -> str:
    """A new session id: a UUID4 in its canonical lower-case form."""
    return str(uuid.uuid4())


class SessionTable:
    """The process's sessions, from the least to the most recently claimed, each busy or not."""

    def __init__(self, checkpointer: Any, *, max_sessions: int = MAX_SESSIONS) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        self._checkpointer = checkpointer
        self._max_sessions = max_sessions
        self._busy: OrderedDict[str, bool] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._busy)

    def claim(self, session_id: str) -> bool:
        """Mark the session busy and make it the most recent; false while it is busy already."""
        with self._lock:
            if self._busy.get(session_id, False):
                return False
            self._busy[session_id] = True
            self._busy.move_to_end(session_id)
            self._evict()
            return True

    def release(self, session_id: str) -> None:
        """End the busy mark of the session; a session the table does not know is left alone."""
        with self._lock:
            if session_id in self._busy:
                self._busy[session_id] = False

    def drop(self, thread_id: str) -> None:
        """Delete the checkpoints of a thread that was never a session."""
        with self._lock:
            self._checkpointer.delete_thread(thread_id)

    def _evict(self) -> None:
        """Over the limit, delete the least recently claimed sessions that are not busy."""
        while len(self._busy) > self._max_sessions:
            oldest = next((key for key, busy in self._busy.items() if not busy), None)
            if oldest is None:
                return
            del self._busy[oldest]
            self._checkpointer.delete_thread(oldest)
