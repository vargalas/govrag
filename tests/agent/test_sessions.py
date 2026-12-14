"""The session table of D5-06 (plan 05-05, Task 2, tests 9 to 15).

Default suite. The checkpointer is the process's in-memory one, ``new_checkpointer()``. A one-node
graph run on a thread gives that thread its checkpoints, so a test can see which threads keep
theirs. Every barrier and every join has a time-out.
"""

from __future__ import annotations

import inspect
import re
import threading
import uuid
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from govrag.agent.graph import new_checkpointer
from govrag.agent.sessions import MAX_SESSIONS, SessionTable, new_session_id
from govrag.agent.state import is_session_id

CANONICAL_UUID4 = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)


class CountState(TypedDict, total=False):
    count: int


def _fill(saver: Any, *threads: str) -> None:
    """Give each thread checkpoints: one run of a one-node graph on it."""
    builder = StateGraph(CountState)
    builder.add_node("count", lambda state: {"count": state.get("count", 0) + 1})
    builder.add_edge(START, "count")
    builder.add_edge("count", END)
    graph = builder.compile(checkpointer=saver)
    for thread in threads:
        graph.invoke({"count": 0}, {"configurable": {"thread_id": thread}})


def _kept(saver: Any) -> set[str]:
    """The threads that hold a checkpoint, a pending write or a stored value.

    The saver's storage is a defaultdict: reading a thread's checkpoints, as ``_checkpoints``
    does, leaves an empty entry for it, which holds nothing and is not counted.
    """
    kept = {item.config["configurable"]["thread_id"] for item in saver.list(None)}
    kept |= {thread for thread, spaces in saver.storage.items() if any(spaces.values())}
    kept |= {key[0] for key in saver.writes}
    kept |= {key[0] for key in saver.blobs}
    return kept


def _checkpoints(saver: Any, thread: str) -> int:
    return len(list(saver.list({"configurable": {"thread_id": thread}})))


def test_09_a_new_session_id_is_a_canonical_uuid4_and_each_is_new() -> None:
    first, second = new_session_id(), new_session_id()
    for value in (first, second):
        assert CANONICAL_UUID4.match(value), value
        assert str(uuid.UUID(value)) == value
        assert uuid.UUID(value).version == 4
        assert is_session_id(value)
    assert first != second


def test_10_a_claimed_session_is_busy_until_it_is_released() -> None:
    table = SessionTable(new_checkpointer())
    session = new_session_id()
    assert table.claim(session) is True
    assert table.claim(session) is False
    assert table.claim(session) is False
    table.release(session)
    assert table.claim(session) is True
    table.release(session)
    assert len(table) == 1
    # The release of a session the table does not know does nothing.
    table.release(new_session_id())
    table.release(session)
    assert len(table) == 1
    assert table.claim(session) is True


def test_11_over_the_limit_the_least_recently_used_session_is_deleted() -> None:
    saver = new_checkpointer()
    table = SessionTable(saver, max_sessions=3)
    a, b, c, d, e = (new_session_id() for _ in range(5))
    for session in (a, b, c):
        assert table.claim(session)
        _fill(saver, session)
        table.release(session)
    assert _kept(saver) == {a, b, c}
    # A fourth session deletes the least recently used one, a, from the checkpointer.
    assert _checkpoints(saver, a) > 0
    assert table.claim(d)
    _fill(saver, d)
    table.release(d)
    assert _checkpoints(saver, a) == 0
    assert _kept(saver) == {b, c, d}
    assert len(table) == 3
    # Claiming b again makes it the most recent, so a fifth session deletes c, not b.
    assert table.claim(b)
    table.release(b)
    assert table.claim(e)
    table.release(e)
    assert _kept(saver) == {b, d}
    assert len(table) == 3
    # The deleted session is new again when it comes back: it holds no checkpoint.
    assert table.claim(a)
    assert _checkpoints(saver, a) == 0


def test_12_a_busy_session_is_never_deleted() -> None:
    saver = new_checkpointer()
    table = SessionTable(saver, max_sessions=3)
    a, b, c, d, e = (new_session_id() for _ in range(5))
    for session in (a, b, c):
        assert table.claim(session)
    _fill(saver, a, b, c)
    assert table.claim(d)
    _fill(saver, d)
    assert len(table) == 4
    assert _kept(saver) == {a, b, c, d}
    # Once a is released, the next new session deletes a only: the others are still busy.
    table.release(a)
    assert table.claim(e)
    assert _kept(saver) == {b, c, d}
    assert len(table) == 4


def test_13_drop_deletes_that_thread_only() -> None:
    saver = new_checkpointer()
    table = SessionTable(saver)
    session = new_session_id()
    throwaway = uuid.uuid4().hex
    assert table.claim(session)
    _fill(saver, session, throwaway)
    table.release(session)
    assert _kept(saver) == {session, throwaway}
    table.drop(throwaway)
    assert _kept(saver) == {session}
    assert _checkpoints(saver, session) > 0
    assert len(table) == 1
    # A thread without a checkpoint is dropped without an error.
    table.drop(uuid.uuid4().hex)
    assert _kept(saver) == {session}


def test_14_of_twenty_threads_claiming_one_session_at_once_exactly_one_gets_it() -> None:
    table = SessionTable(new_checkpointer())
    session = new_session_id()
    barrier = threading.Barrier(20, timeout=10)
    results: list[bool] = []
    guard = threading.Lock()

    def claim() -> None:
        barrier.wait()
        got = table.claim(session)
        with guard:
            results.append(got)

    threads = [threading.Thread(target=claim) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert sorted(results) == [False] * 19 + [True]


def test_15_the_table_keeps_at_most_200_sessions_by_default() -> None:
    assert MAX_SESSIONS == 200
    parameter = inspect.signature(SessionTable).parameters["max_sessions"]
    assert parameter.default == MAX_SESSIONS
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
