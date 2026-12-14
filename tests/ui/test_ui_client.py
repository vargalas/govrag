"""The interface's API client (plan 06-05; D6-13, D6-16).

The client is tested against the fake API of ``tests/ui_fake_api.py``, served on 127.0.0.1 in a
thread. Every wait is a parameter of the client, and the tests pass small ones.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest

from govrag.ui import client
from govrag.ui.client import (
    BODY_DETAIL,
    ApiClient,
    ApiDown,
    ApiRefused,
    Readiness,
    SessionBusy,
    StreamEnded,
    StreamEvent,
    new_session_id,
    parse_events,
)
from ui_fake_api import (
    KEEPALIVE,
    FakeApi,
    error_frame,
    fake_api,
    frames_for,
    result_frame,
    step_frame,
)

QUESTION = "How long does it take to renew a passport?"
SESSION = "6f1c2f1e-8a51-4c0f-9d0e-2b9c6c1f4a10"  # a UUID in its canonical lower-case form
RUN_ID = "0b7e5a52-3d0c-4b8e-9a51-6c2f1e8d4a10"
TRACEPARENT = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
W1_NODES = ("validate", "analyse_intent", "rag", "verify", "synthesise")
STEP = {"n": 1, "node": "validate", "outcome": "ok"}
RESULT = {"run_id": RUN_ID, "outcome": "answered"}


def _step(n: int, node: str) -> dict[str, Any]:
    return {
        "n": n,
        "node": node,
        "task_id": None,
        "started_ms": 10.0 * n,
        "duration_ms": 5.0,
        "outcome": "ok",
        "detail": {},
    }


def _incident(kind: str) -> dict[str, Any]:
    return {
        "run_id": RUN_ID,
        "step": kind,
        "scenario": "made-up scenario",
        "policy_label": "made-up label",
        "outcome": "flagged",
        "simulated": True,
    }


def _record(*kinds: str) -> dict[str, Any]:
    """A small run record shaped like walk-through W1, with an incident of each kind given."""
    return {
        "run_id": RUN_ID,
        "outcome": "answered",
        "answer": "Renewing takes about three weeks [1].",
        "steps": [_step(n, node) for n, node in enumerate(W1_NODES, start=1)],
        "simulated_events": [_incident(kind) for kind in kinds],
    }


def _kinds_and_data(events: list[StreamEvent]) -> list[tuple[str, dict[str, Any]]]:
    return [(event.kind, event.data) for event in events]


@pytest.fixture
def fake() -> Iterator[FakeApi]:
    with fake_api() as served:
        yield served


@contextmanager
def _client(url: str, **options: Any) -> Iterator[ApiClient]:
    held = ApiClient(url, **options)
    try:
        yield held
    finally:
        held.close()


@pytest.fixture
def api(fake: FakeApi) -> Iterator[ApiClient]:
    with _client(fake.url, connect_s=1.0, read_s=5.0) as held:
        yield held


# --- test 1: parse_events, on lists of lines ------------------------------------------------------


def _lines(name: str, data: dict[str, Any], ending: str = "") -> list[str]:
    return [f"event: {name}{ending}", f"data: {json.dumps(data)}{ending}", ending]


def test_1_a_step_and_a_result_give_two_events_with_their_data() -> None:
    lines = [*_lines("step", STEP), *_lines("result", RESULT)]
    assert list(parse_events(lines)) == [StreamEvent("step", STEP), StreamEvent("result", RESULT)]


def test_1_comment_lines_give_nothing() -> None:
    assert list(parse_events([": keep-alive", "", ": keep-alive"])) == []
    lines = [": keep-alive", "", "event: step", ": inside an event", f"data: {json.dumps(STEP)}"]
    lines += ["", ": keep-alive", *_lines("result", RESULT)]
    assert list(parse_events(lines)) == [StreamEvent("step", STEP), StreamEvent("result", RESULT)]


def test_1_two_data_lines_are_joined_with_a_line_break() -> None:
    lines = ["event: step", 'data: {"n": 1,', 'data: "node": "validate"}', ""]
    assert list(parse_events(lines)) == [StreamEvent("step", {"n": 1, "node": "validate"})]
    # Joined without a break, "1" and "2" would read as the number 12; with one, as no JSON.
    with pytest.raises(StreamEnded) as caught:
        list(parse_events(["event: step", 'data: {"n": 1', "data: 2}", ""]))
    assert caught.value.reason == "unreadable"


@pytest.mark.parametrize("ending", ["\r\n", "\n", "\r"], ids=["CRLF", "LF", "CR"])
def test_1_a_line_may_keep_its_ending(ending: str) -> None:
    lines = [*_lines("step", STEP, ending), *_lines("result", RESULT, ending)]
    assert list(parse_events(lines)) == [StreamEvent("step", STEP), StreamEvent("result", RESULT)]


def test_1_the_fields_are_read_as_the_event_stream_format_reads_them() -> None:
    # One space after the colon is dropped, and none is needed; the fields come in any order.
    lines = [f"data:{json.dumps(STEP)}", "event:step", "id: 7", "retry: 1000", ""]
    lines += [f"data: {json.dumps(RESULT)}", "event: result", ""]
    assert list(parse_events(lines)) == [StreamEvent("step", STEP), StreamEvent("result", RESULT)]


def test_1_an_event_of_another_name_is_skipped() -> None:
    lines = [*_lines("other", {"x": 1}), "data: {}", "", "event: other", "data: no JSON", ""]
    lines += [*_lines("step", STEP), *_lines("result", RESULT)]
    assert list(parse_events(lines)) == [StreamEvent("step", STEP), StreamEvent("result", RESULT)]


@pytest.mark.parametrize("data", ["no JSON", "[1, 2]", '"a text"', "3", "null", ""])
def test_1_data_that_is_no_json_object_is_unreadable(data: str) -> None:
    with pytest.raises(StreamEnded) as caught:
        list(parse_events(["event: step", f"data: {data}", ""]))
    assert caught.value.reason == "unreadable"


@pytest.mark.parametrize("name", ["result", "error"])
def test_1_nothing_is_read_after_a_result_or_an_error(name: str) -> None:
    lines = iter([*_lines(name, RESULT), "event: step", f"data: {json.dumps(STEP)}", ""])
    assert list(parse_events(lines)) == [StreamEvent(name, RESULT)]
    assert next(lines) == "event: step"  # the iterator was not advanced past the event


def test_1_an_event_without_its_empty_line_gives_nothing() -> None:
    assert list(parse_events(["event: result", f"data: {json.dumps(RESULT)}"])) == []


# --- tests 2 to 5: a question, against the fake API -----------------------------------------------


def test_2_a_run_gives_each_step_and_then_the_result(fake: FakeApi, api: ApiClient) -> None:
    record = _record()
    fake.next_stream(*frames_for(record))
    events = api.ask(QUESTION, session_id=SESSION, headers={"traceparent": TRACEPARENT})
    assert fake.requests == []  # a generator: nothing is sent before the first next()
    assert _kinds_and_data(list(events)) == [
        *(("step", step) for step in record["steps"]),
        ("result", record),
    ]
    [seen] = fake.requests
    assert (seen.method, seen.path) == ("POST", "/v1/runs/stream")
    assert seen.json == {"question": QUESTION, "session_id": SESSION}
    assert seen.headers["traceparent"] == TRACEPARENT
    assert seen.headers["accept"] == "text/event-stream"


def test_2_the_chosen_record_goes_with_the_question(fake: FakeApi, api: ApiClient) -> None:
    fake.next_stream(*frames_for(_record()))
    assert list(api.ask(QUESTION, session_id=SESSION, record_id="R-01"))[-1].kind == "result"
    [seen] = fake.requests
    assert seen.json == {"question": QUESTION, "session_id": SESSION, "record_id": "R-01"}


@pytest.mark.parametrize(
    "keepalive", [KEEPALIVE, b": keep-alive\n"], ids=["with-empty-line", "line-alone"]
)
def test_3_keep_alives_are_no_events(fake: FakeApi, api: ApiClient, keepalive: bytes) -> None:
    record = _record()
    parts = [keepalive]
    for frame in frames_for(record):
        parts += [frame, keepalive]
    fake.next_stream(*parts)
    events = list(api.ask(QUESTION, session_id=SESSION))
    assert _kinds_and_data(events) == [
        *(("step", step) for step in record["steps"]),
        ("result", record),
    ]


def _frame(name: str, data: dict[str, Any], newline: str) -> bytes:
    """A frame with raw UTF-8 (no ASCII escapes) and the given line break."""
    text = json.dumps(data, ensure_ascii=False)
    return f"event: {name}{newline}data: {text}{newline}{newline}".encode()


def _cut(stream: bytes) -> list[bytes | float]:
    """The stream cut after the first byte of each line break and of each multi-byte character.

    A short pause at each cut makes the client read the pieces apart.
    """
    cuts = [i + 1 for i, byte in enumerate(stream) if byte in (0x0D, 0x0A) or byte >= 0xC0]
    parts: list[bytes | float] = []
    start = 0
    for cut in cuts:
        parts += [stream[start:cut], 0.01]
        start = cut
    return [*parts, stream[start:]]


@pytest.mark.parametrize("newline", ["\r\n", "\n", "\r"], ids=["CRLF", "LF", "CR"])
def test_3_lines_end_with_any_break_and_a_frame_may_be_cut_anywhere(
    fake: FakeApi, api: ApiClient, newline: str
) -> None:
    # U+2028 and U+0085 are line breaks to Python's str.splitlines, and JSON written without ASCII
    # escapes holds them raw; the event-stream format breaks lines at CR and LF only.
    record = _record() | {"answer": "The fee is £88.50 – paid online\u0085[1]."}
    stream = b"".join(_frame("step", step, newline) for step in record["steps"])
    fake.next_stream(*_cut(stream + _frame("result", record, newline)))
    events = list(api.ask(QUESTION, session_id=SESSION))
    assert _kinds_and_data(events) == [
        *(("step", step) for step in record["steps"]),
        ("result", record),
    ]


def test_4_each_simulated_incident_follows_its_step(fake: FakeApi, api: ApiClient) -> None:
    record = _record("route", "retrieve", "generate")
    fake.next_stream(*frames_for(record))
    events = list(api.ask(QUESTION, session_id=SESSION))
    assert [event.kind for event in events] == [
        "step",
        "step",
        "simulated",
        "step",
        "simulated",
        "step",
        "step",
        "simulated",
        "result",
    ]
    simulated = [event.data for event in events if event.kind == "simulated"]
    assert simulated == record["simulated_events"]


@pytest.mark.parametrize(
    "payload",
    [{"error": "UnreadablePayload", "detail": "made-up words"}, {"error": "internal"}],
    ids=["unreadable-payload", "internal"],
)
def test_5_the_error_event_ends_the_iteration(
    fake: FakeApi, api: ApiClient, payload: dict[str, Any]
) -> None:
    record = _record()
    first, second = record["steps"][:2]
    fake.next_stream(step_frame(first), error_frame(payload), 3.0, step_frame(second))
    started = time.monotonic()
    events = list(api.ask(QUESTION, session_id=SESSION))
    assert events == [StreamEvent("step", first), StreamEvent("error", payload)]
    assert time.monotonic() - started < 2.0  # the pause of 3 s after the error was not waited for


# --- test 10: the HTTP stream is closed when the reader stops ------------------------------------


def _long_tail(record: dict[str, Any]) -> list[bytes | float]:
    """The first step, then 4 s of keep-alives at 0.2 s, then the rest of the run."""
    frames = frames_for(record)
    return [frames[0], *([0.2, KEEPALIVE] * 20), *frames[1:]]


def test_10_closing_the_generator_closes_the_stream(fake: FakeApi, api: ApiClient) -> None:
    record = _record()
    fake.next_stream(*_long_tail(record))
    events = api.ask(QUESTION, session_id=SESSION)
    assert next(events) == StreamEvent("step", record["steps"][0])
    assert not fake.stream_closed.wait(0.5)  # the fake is still sending while the reader waits
    events.close()
    assert fake.stream_closed.wait(2.0)


def test_10_dropping_the_generator_closes_the_stream(fake: FakeApi, api: ApiClient) -> None:
    record = _record()
    fake.next_stream(*_long_tail(record))
    events = api.ask(QUESTION, session_id=SESSION)
    assert next(events) == StreamEvent("step", record["steps"][0])
    assert not fake.stream_closed.wait(0.5)
    del events
    gc.collect()
    assert fake.stream_closed.wait(2.0)


def test_the_fake_frames_a_record_without_steps() -> None:
    record = {"steps": [], "simulated_events": [_incident("route")], "outcome": "invalid_request"}
    events = list(parse_events(b"".join(frames_for(record)).decode().split("\n")))
    assert [event.kind for event in events] == ["simulated", "result"]
    assert result_frame(record) == frames_for(record)[-1]


# --- tests 6 to 9: each failure has its own signal, with no text of a reply or a library ---------

SENTINEL = "quokka-sentinel"  # a made-up word in the fake's bodies, which no exception may hold
BUSY_DETAIL = "a run is in progress for this session"


def _chain(error: BaseException) -> list[BaseException]:
    chain = [error]
    for linked in (error.__cause__, error.__context__):
        if linked is not None:
            chain += _chain(linked)
    return chain


def _assert_clean(error: BaseException) -> None:
    """No library exception rides along with ``error``, and no word of the reply is in it."""
    chain = _chain(error)
    assert [item for item in chain if type(item).__module__.split(".")[0] == "httpx"] == []
    texts = [
        text
        for item in chain
        for text in (str(item), repr(item), *map(repr, item.args), *map(repr, vars(item).values()))
    ]
    assert [text for text in texts if SENTINEL in text] == []


def _collect(events: Iterator[StreamEvent]) -> tuple[list[StreamEvent], StreamEnded]:
    seen: list[StreamEvent] = []
    with pytest.raises(StreamEnded) as caught:
        for event in events:
            seen.append(event)
    return seen, caught.value


@pytest.mark.parametrize("cut", [None, -1, 40], ids=["nothing", "no-empty-line", "cut-in-data"])
def test_6_a_stream_that_ends_before_its_result_is_closed(
    fake: FakeApi, api: ApiClient, cut: int | None
) -> None:
    record = _record()
    first, second = record["steps"][:2]
    tail = [] if cut is None else [result_frame(record)[:cut]]
    fake.next_stream(step_frame(first), step_frame(second), *tail)
    seen, ended = _collect(api.ask(QUESTION, session_id=SESSION))
    assert seen == [StreamEvent("step", first), StreamEvent("step", second)]
    assert ended.reason == "closed"
    _assert_clean(ended)


def test_7_a_silent_stream_ends_after_read_s(fake: FakeApi) -> None:
    record = _record()
    frames = frames_for(record)
    fake.next_stream(frames[0], 2.0, *frames[1:])
    with _client(fake.url, read_s=0.3) as api:
        started = time.monotonic()
        seen, ended = _collect(api.ask(QUESTION, session_id=SESSION))
    assert time.monotonic() - started < 1.5
    assert seen == [StreamEvent("step", record["steps"][0])]
    assert ended.reason == "silent"
    _assert_clean(ended)


def test_7_keep_alives_keep_a_stream_alive(fake: FakeApi) -> None:
    record = _record()
    frames = frames_for(record)
    fake.next_stream(frames[0], *([0.1, KEEPALIVE] * 10), *frames[1:])
    with _client(fake.url, read_s=0.3) as api:
        events = list(api.ask(QUESTION, session_id=SESSION))
    assert events[-1] == StreamEvent("result", record)


def test_7_bytes_without_a_line_do_not_keep_a_stream_alive(fake: FakeApi) -> None:
    # Rule 5 counts lines: here a byte comes every 0.1 s, and no line ends for 1.5 s.
    record = _record()
    frames = frames_for(record)
    trickle = [b"event: step\ndata: {", *([0.1, b" "] * 15), b'"n": 2}\n\n']
    fake.next_stream(frames[0], *trickle, *frames[1:])
    with _client(fake.url, read_s=0.3) as api:
        started = time.monotonic()
        seen, ended = _collect(api.ask(QUESTION, session_id=SESSION))
    assert time.monotonic() - started < 1.2
    assert seen == [StreamEvent("step", record["steps"][0])]
    assert ended.reason == "silent"


def test_7_the_waits() -> None:
    assert (client.CONNECT_S, client.READ_S) == (3.0, 60.0)


@pytest.mark.parametrize("detail", [BUSY_DETAIL, SENTINEL], ids=["phase-5-detail", "other"])
def test_8_a_busy_session_raises_session_busy(fake: FakeApi, api: ApiClient, detail: str) -> None:
    fake.next_stream(status=409, body={"detail": detail})
    with pytest.raises(SessionBusy) as caught:
        next(api.ask(QUESTION, session_id=SESSION))
    _assert_clean(caught.value)


@pytest.mark.parametrize(
    ("status", "body", "detail"),
    [
        (422, {"detail": BODY_DETAIL}, BODY_DETAIL),
        (422, {"detail": f"{SENTINEL} is not allowed"}, None),
        (422, {"detail": [{"loc": ["body", "question"], "input": SENTINEL}]}, None),
        (503, {**_record(), "outcome": "model_unavailable", "answer": SENTINEL}, None),
        (500, {"detail": SENTINEL}, None),
        (404, None, None),
    ],
    ids=["422-body-detail", "422-other", "422-list", "503-record", "500", "404-empty"],
)
def test_8_another_status_raises_api_refused(
    fake: FakeApi, api: ApiClient, status: int, body: dict[str, Any] | None, detail: str | None
) -> None:
    fake.next_stream(status=status, body=body)
    with pytest.raises(ApiRefused) as caught:
        next(api.ask(QUESTION, session_id=SESSION))
    assert (caught.value.status, caught.value.detail) == (status, detail)
    _assert_clean(caught.value)


def test_9_nothing_listening_raises_api_down(free_port: Any) -> None:
    port = free_port()
    with _client(f"http://127.0.0.1:{port}") as api:
        started = time.monotonic()
        with pytest.raises(ApiDown) as caught:
            next(api.ask(QUESTION, session_id=SESSION))
    assert time.monotonic() - started < 3.5
    assert caught.value.address == f"127.0.0.1:{port}"
    _assert_clean(caught.value)


def test_9_no_status_raises_api_down(silent_port: int) -> None:
    with _client(f"http://127.0.0.1:{silent_port}", read_s=0.3) as api:
        started = time.monotonic()
        with pytest.raises(ApiDown) as caught:
            next(api.ask(QUESTION, session_id=SESSION))
    assert time.monotonic() - started < 2.0
    assert caught.value.address == f"127.0.0.1:{silent_port}"
    _assert_clean(caught.value)


# --- test 11: the records, kept for a minute ------------------------------------------------------

RECORDS = [{"record_id": f"R-0{n}", "synthetic": True} for n in (1, 2, 3)]


class _Clock:
    """The test's clock: it moves only when the test moves it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _asked_for_records(fake: FakeApi) -> int:
    return len(
        [seen for seen in fake.requests if (seen.method, seen.path) == ("GET", "/v1/records")]
    )


def test_11_the_records_are_kept_for_a_minute(fake: FakeApi) -> None:
    fake.records = RECORDS
    clock = _Clock()
    with _client(fake.url, clock=clock) as api:
        first = api.records()
        assert first == RECORDS
        first.append({"record_id": "R-99"})  # the caller's copy, not the kept list
        clock.now += 59.0
        assert api.records() == RECORDS
        assert _asked_for_records(fake) == 1
        fake.records = RECORDS[:1]
        clock.now += 2.0  # 61 s after the first call
        assert api.records() == RECORDS[:1]
        assert _asked_for_records(fake) == 2


@pytest.mark.parametrize(
    "body",
    [
        {"records": RECORDS},
        {"synthetic": False, "records": RECORDS},
        {"synthetic": "true", "records": RECORDS},
        {"synthetic": True},
        {"synthetic": True, "records": {"R-01": RECORDS[0]}},
        {"synthetic": True, "records": ["R-01"]},
        [RECORDS],
        b"no JSON",
    ],
)
def test_11_a_200_body_of_another_shape_gives_no_records(fake: FakeApi, body: Any) -> None:
    fake.records_reply = (200, body)
    with _client(fake.url) as api:
        assert api.records() == []


def test_11_nothing_listening_raises_api_down_and_keeps_nothing(free_port: Any) -> None:
    port = free_port()
    with _client(f"http://127.0.0.1:{port}", clock=_Clock()) as api:
        with pytest.raises(ApiDown) as caught:
            api.records()
        assert caught.value.address == f"127.0.0.1:{port}"
        _assert_clean(caught.value)
        with fake_api(port) as fake:
            fake.records = RECORDS
            assert api.records() == RECORDS  # the clock did not move: the next call asked again
            assert _asked_for_records(fake) == 1


def test_11_a_status_other_than_200_raises_api_down_and_keeps_nothing(fake: FakeApi) -> None:
    fake.records = RECORDS
    fake.records_reply = (500, {"detail": SENTINEL})
    with _client(fake.url, clock=_Clock()) as api:
        with pytest.raises(ApiDown) as caught:
            api.records()
        _assert_clean(caught.value)
        fake.records_reply = None
        assert api.records() == RECORDS
    assert _asked_for_records(fake) == 2


# --- test 12: the readiness -----------------------------------------------------------------------

ALL_OK = dict.fromkeys(("database", "index", "chat_models", "embed_models"), "ok")


def test_12_ready(fake: FakeApi) -> None:
    fake.ready = (200, {"status": "ready", "checks": ALL_OK})
    with _client(fake.url) as api:
        assert api.ready() == Readiness("ready", ALL_OK)


def test_12_not_ready_with_its_failed_check(fake: FakeApi) -> None:
    checks = ALL_OK | {"database": "failed"}
    fake.ready = (503, {"status": "not_ready", "checks": checks})
    with _client(fake.url) as api:
        readiness = api.ready()
    assert readiness == Readiness("not_ready", checks)
    assert readiness.checks["database"] == "failed"


def test_12_another_word_is_unknown_and_another_name_is_left_out(fake: FakeApi) -> None:
    checks = {"database": "slow", "index": "failed", "chat_models": ["ok"], "embed_models": None}
    fake.ready = (503, {"status": "not_ready", "checks": checks | {"secret_store": "ok"}})
    with _client(fake.url) as api:
        assert api.ready() == Readiness(
            "not_ready",
            {"database": "unknown", "index": "failed", "chat_models": "unknown"}
            | {"embed_models": "unknown"},
        )


@pytest.mark.parametrize(
    "reply",
    [
        (200, {"status": "not_ready", "checks": ALL_OK}),
        (503, {"status": "ready", "checks": ALL_OK}),
        (500, {"status": "ready", "checks": ALL_OK}),
        (200, {"status": ["ready"], "checks": ALL_OK}),
        (200, [ALL_OK]),
        (200, b"ready"),
        (404, None),
    ],
)
def test_12_any_other_reply_is_down(fake: FakeApi, reply: tuple[int, Any]) -> None:
    fake.ready = reply
    with _client(fake.url) as api:
        assert api.ready() == Readiness("down", {})


def test_12_nothing_listening_is_down(free_port: Any) -> None:
    with _client(f"http://127.0.0.1:{free_port()}") as api:
        assert api.ready() == Readiness("down", {})


def test_12_no_reply_in_time_is_down(silent_port: int) -> None:
    with _client(f"http://127.0.0.1:{silent_port}", read_s=0.3) as api:
        started = time.monotonic()
        assert api.ready() == Readiness("down", {})
    assert time.monotonic() - started < 2.0


# --- test 13: the address, and no proxy -----------------------------------------------------------

REFUSED = ("https://127.0.0.1:8000", "http://localhost:8000", "http://other.example:8000")
REFUSED += ("http://127.0.0.1",)
PROXY_VARIABLES = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


@pytest.mark.parametrize(
    "url",
    [
        *REFUSED,
        "http://127.0.0.1:8000/v1",
        "http://someone@127.0.0.1:8000",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "http://127.0.0.1:8000?x=1",
        "http://[::1]:8000",
    ],
)
def test_13_only_plain_http_to_127_0_0_1_with_a_port_is_accepted(url: str) -> None:
    with pytest.raises(ValueError) as caught:
        ApiClient(url)
    message = str(caught.value)
    assert [value for value in (*REFUSED, url) if value in message] == []


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000", "http://127.0.0.1:8000/"])
def test_13_the_address_for_the_page_s_words(url: str) -> None:
    with _client(url) as api:
        assert api.address == "127.0.0.1:8000"


def test_13_proxy_variables_are_ignored(
    fake: FakeApi, free_port: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    nowhere = f"http://127.0.0.1:{free_port()}"
    for name in PROXY_VARIABLES:
        monkeypatch.setenv(name, nowhere)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    # The control: a client that trusts the environment goes to the proxy, where nothing listens.
    with httpx.Client(timeout=2.0) as trusting, pytest.raises(httpx.TransportError):
        trusting.get(f"{fake.url}/ready")
    assert fake.requests == []
    fake.next_stream(*frames_for(_record()))
    with _client(fake.url) as api:
        assert list(api.ask(QUESTION, session_id=SESSION))[-1].kind == "result"
    assert [seen.path for seen in fake.requests] == ["/v1/runs/stream"]


# --- test 14: the size of an event ----------------------------------------------------------------


def test_14_an_event_over_the_bound_is_unreadable(
    fake: FakeApi, api: ApiClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "MAX_EVENT_BYTES", 1000)
    record = _record() | {"answer": "x" * 2000}
    fake.next_stream(*frames_for(record))
    seen, ended = _collect(api.ask(QUESTION, session_id=SESSION))
    assert [event.kind for event in seen] == ["step"] * 5
    assert ended.reason == "unreadable"


def test_14_a_long_line_is_refused_before_it_ends(
    fake: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "MAX_EVENT_BYTES", 1000)
    fake.next_stream(step_frame(STEP), b"data: " + b"x" * 2000, 3.0, b"\n\n")
    with _client(fake.url, read_s=10.0) as api:
        started = time.monotonic()
        seen, ended = _collect(api.ask(QUESTION, session_id=SESSION))
    assert time.monotonic() - started < 2.0  # the client did not wait for the end of the line
    assert (seen, ended.reason) == ([StreamEvent("step", STEP)], "unreadable")


@pytest.mark.parametrize(
    "lines",
    [
        ["event: step", f'data: {{"a": {json.dumps("x" * 1200)}}}', ""],
        [
            "event: step",
            f'data: {{"a": {json.dumps("x" * 600)},',
            f'data: "b": "{"x" * 600}"}}',
            "",
        ],
        [": " + "x" * 1001],
    ],
    ids=["one-line", "one-event-of-two-lines", "a-comment"],
)
def test_14_parse_events_bounds_a_line_and_an_event(
    lines: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "MAX_EVENT_BYTES", 1000)
    with pytest.raises(StreamEnded) as caught:
        list(parse_events(lines))
    assert caught.value.reason == "unreadable"


# --- tests 15 and 16: the module's imports, and the session id -----------------------------------

CORE = ("govrag.agent", "govrag.rag", "govrag.db")
PROBE = "import json, sys\nimport govrag.ui.client\nprint(json.dumps(sorted(sys.modules)))\n"


def test_15_the_client_loads_no_streamlit_and_no_core_module(base_env: dict[str, str]) -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-c", PROBE],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr[-1500:]
    loaded = json.loads(result.stdout)
    assert "govrag.ui.client" in loaded
    assert [name for name in loaded if name.split(".")[0] == "streamlit"] == []
    below = tuple(f"{package}." for package in CORE)
    assert [name for name in loaded if name in CORE or name.startswith(below)] == []
    # S6-01, point 13: the package govrag.llm itself is allowed, and nothing below it.
    assert [name for name in loaded if name.startswith("govrag.llm.")] == []


def test_16_a_session_id_is_a_canonical_uuid() -> None:
    first, second = new_session_id(), new_session_id()
    assert str(uuid.UUID(first)) == first == first.lower()
    assert first != second


@pytest.mark.parametrize("inside", [False, True], ids=["outside", "inside"])
def test_a_service_name_is_the_api_s_address_in_the_image_only(
    monkeypatch: pytest.MonkeyPatch, inside: bool
) -> None:
    # D6.1-07: the page in the package's container reaches the API by its service name.
    from govrag import net

    if inside:
        monkeypatch.setattr(net, "in_package_image", lambda: True)
        with _client("http://api:8000") as api:
            assert api.address == "api:8000"
    else:
        with pytest.raises(ValueError, match="127.0.0.1"):
            ApiClient("http://api:8000")
    for url in ("http://api.made-up:8000", "http://API:8000", "http://api:8000/v1"):
        with pytest.raises(ValueError):
            ApiClient(url)
