"""The API (plan 05-06, Tasks 2 and 3; D5-06, D5-14, D5-17, D5-21, D5-22; 04-REVIEW.md, N-8).

Task 2, tests 1 to 30: the app with FastAPI's test client. The runner is ``scripted_runner`` of
plan 05-05, or a fake whose ``run`` waits on an event, notes its calls, or raises. The sessions and
the runner share one checkpointer. Tests 10 and 19 serve the app with ``serve_in_thread`` on
127.0.0.1, because they need two requests at once or a client that goes away.

The stream's events are read as blocks that end with an empty line: a comment block
(``: keep-alive``), or ``event: <kind>`` and ``data: <JSON>``.
"""

from __future__ import annotations

import ast
import copy
import functools
import json
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient

from agent_helpers import (
    EX1,
    QUESTION_WORD,
    SENTINEL_QUESTION,
    W1_SESSION,
    W6_STANDALONE,
    WALKTHROUGHS,
    agent_data,
    run_walkthrough,
    scripted_runner,
    settings_for_tests,
)
from govrag import api
from govrag.agent.graph import new_checkpointer
from govrag.agent.records import KEYS as RECORD_FIELDS
from govrag.agent.runner import RunRequest
from govrag.agent.runrecord import RECORD_KEYS
from govrag.agent.sessions import SessionTable, new_session_id
from govrag.agent.state import is_session_id
from govrag.api import (
    KEEPALIVE_S,
    READY_TTL_S,
    ROUTES,
    SERVICE,
    UNAVAILABLE,
    RunBody,
    create_app,
    ready_checks,
)
from govrag.guard import UnreadablePayload
from govrag.llm.calls import ModelUnavailable
from govrag.net import serve_in_thread
from govrag.rag.store import IndexMissing
from govrag.telemetry import disabled

ROOT = Path(__file__).resolve().parents[2]
API = ROOT / "src" / "govrag" / "api.py"
SENTINEL = "SENTINEL-made-up-body-text"
SHAPE = {"detail": "the body must be {question, session_id?, record_id?}"}
BUSY = {"detail": "a run is in progress for this session"}
CHECKS = ("database", "index", "chat_models", "embed_models")


@functools.cache
def _walked(name: str) -> dict[str, Any]:
    walk = WALKTHROUGHS[name]
    return run_walkthrough(scripted_runner(walk.replies), walk)


def _record(name: str = "W1", **changes: Any) -> dict[str, Any]:
    """A copy of the record of a walk-through, with ``changes``."""
    return {**copy.deepcopy(_walked(name)), **changes}


def _unavailable(outcome: str) -> dict[str, Any]:
    return _record(
        outcome=outcome, answer="", errors=[{"node": "rag", "error_type": "OperationalError"}]
    )


class FakeRunner:
    """A runner that notes each call, waits ``pause`` seconds, sends ``steps`` to ``on_step``,
    waits on ``gate`` when one is given, and then raises ``raises`` or returns a copy of
    ``record`` with the request's session id."""

    def __init__(
        self,
        record: dict[str, Any] | None = None,
        *,
        raises: BaseException | None = None,
        steps: list[dict[str, Any]] | None = None,
        gate: threading.Event | None = None,
        pause: float = 0.0,
    ) -> None:
        self.record = record if record is not None else _record()
        self.raises = raises
        self.steps = steps or []
        self.gate = gate
        self.pause = pause
        self.checkpointer = new_checkpointer()
        self.calls: list[tuple[RunRequest, str]] = []
        self.started = threading.Event()

    def run(
        self,
        request: RunRequest,
        *,
        thread_id: str,
        on_step: Any = None,
        on_simulated: Any = None,
    ) -> dict[str, Any]:
        self.calls.append((request, thread_id))
        self.started.set()
        time.sleep(self.pause)
        for step in self.steps:
            if on_step is not None:
                on_step(copy.deepcopy(step))
        if self.gate is not None:
            assert self.gate.wait(10), "the test never opened the gate"
        if self.raises is not None:
            raise self.raises
        session = request.session_id if is_session_id(request.session_id) else None
        return {**copy.deepcopy(self.record), "session_id": session}


class Recording:
    """A real runner whose calls are noted, with whether the thread held a checkpoint when the
    run returned (before the API could drop it)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.checkpointer = inner.checkpointer
        self.calls: list[tuple[RunRequest, str]] = []
        self.kept_after_run: list[bool] = []

    def run(
        self,
        request: RunRequest,
        *,
        thread_id: str,
        on_step: Any = None,
        on_simulated: Any = None,
    ) -> dict[str, Any]:
        self.calls.append((request, thread_id))
        try:
            return self.inner.run(
                request, thread_id=thread_id, on_step=on_step, on_simulated=on_simulated
            )
        finally:
            self.kept_after_run.append(bool(self.checkpointer.storage.get(thread_id)))


def _app(runner: Any, **options: Any) -> tuple[Any, SessionTable]:
    """The app over ``runner``, with a session table on the runner's checkpointer."""
    sessions = SessionTable(runner.checkpointer)
    records, _ = agent_data()
    app = create_app(
        settings_for_tests(), runner=runner, sessions=sessions, records=records, **options
    )
    return app, sessions


def _is_free(sessions: SessionTable, session_id: str) -> bool:
    """Whether a run could start in the session now; the table is left as it was."""
    if not sessions.claim(session_id):
        return False
    sessions.release(session_id)
    return True


def _events(text: str) -> list[tuple[str, Any]]:
    """The stream's blocks in order: ``("comment", <text>)`` or ``(<event>, <parsed data>)``."""
    found: list[tuple[str, Any]] = []
    for block in text.split("\n\n"):
        if not block:
            continue
        lines = block.split("\n")
        if all(line.startswith(":") for line in lines):
            found.append(("comment", block))
            continue
        fields = dict(line.split(": ", 1) for line in lines)
        assert set(fields) == {"event", "data"}, block
        found.append((fields["event"], json.loads(fields["data"])))
    return found


def _kinds(events: list[tuple[str, Any]]) -> list[str]:
    return [kind for kind, _ in events]


def _comparable(record: dict[str, Any]) -> dict[str, Any]:
    """The record without its ids and its timings."""
    record = copy.deepcopy(record)
    for key in ("run_id", "trace_id"):
        record.pop(key)
    for step in record["steps"]:
        step.pop("started_ms")
        step.pop("duration_ms")
    return record


# --- tests 1 to 8: the routes and the statuses ----------------------------------------------------


def test_1_health_names_the_service() -> None:
    app, _ = _app(FakeRunner())
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "govrag-api"}


def test_2_the_routes_are_exactly_the_five_and_no_documentation_route() -> None:
    assert SERVICE == "govrag-api"
    assert ROUTES == frozenset({"/health", "/ready", "/v1/runs", "/v1/runs/stream", "/v1/records"})
    assert (KEEPALIVE_S, READY_TTL_S) == (15.0, 10.0)
    assert UNAVAILABLE == ("model_unavailable", "backend_unavailable")
    app, _ = _app(FakeRunner())
    assert {route.path for route in app.routes} == ROUTES
    client = TestClient(app)
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404, path


def test_3_a_run_answers_200_with_the_record_and_a_new_session_id() -> None:
    app, _ = _app(scripted_runner(WALKTHROUGHS["W1"].replies))
    response = TestClient(app).post("/v1/runs", json={"question": EX1})
    assert response.status_code == 200
    record = response.json()
    assert list(record) == list(RECORD_KEYS)
    assert record["outcome"] == "answered"
    assert is_session_id(record["session_id"])


def test_4_an_invalid_request_is_a_run_with_200() -> None:
    app, _ = _app(scripted_runner(WALKTHROUGHS["W0"].replies))
    response = TestClient(app).post("/v1/runs", json={"question": "   "})
    assert response.status_code == 200
    assert response.json()["outcome"] == "invalid_request"


@pytest.mark.parametrize("outcome", ["model_unavailable", "backend_unavailable"])
def test_5_an_unavailable_model_or_back_end_answers_503_with_the_record(outcome: str) -> None:
    from govrag.commands.ask import UNAVAILABLE as ASK_UNAVAILABLE

    assert ASK_UNAVAILABLE == UNAVAILABLE  # the command keeps its own copy of the pair
    record = _unavailable(outcome)
    app, _ = _app(FakeRunner(record))
    response = TestClient(app).post("/v1/runs", json={"question": EX1})
    assert response.status_code == 503
    assert response.json() == {**record, "session_id": response.json()["session_id"]}
    assert response.json()["outcome"] == outcome


@pytest.mark.parametrize(
    "body",
    [
        {"json": {"session_id": SENTINEL}},
        {"json": {"question": 12345, "record_id": SENTINEL}},
        {"json": {"question": EX1, SENTINEL: "made-up"}},
        {"json": {"question": f"{SENTINEL} {'x' * 20000}"}},
        {"json": {"question": EX1, "session_id": f"{SENTINEL}{'x' * 200}"}},
        {"content": f"{SENTINEL} is not JSON", "headers": {"content-type": "application/json"}},
    ],
    ids=["no question", "question a number", "extra key", "question too long", "long id", "text"],
)
def test_6_a_body_of_another_shape_is_422_with_the_fixed_detail_and_no_echo(
    body: dict[str, Any],
) -> None:
    runner = FakeRunner()
    app, _ = _app(runner)
    client = TestClient(app)
    for path in ("/v1/runs", "/v1/runs/stream"):
        response = client.post(path, **body)
        assert response.status_code == 422, path
        assert response.json() == SHAPE
        assert SENTINEL not in response.text
    assert runner.calls == []


def test_7_an_unexpected_error_is_a_plain_500_and_frees_the_session() -> None:
    runner = FakeRunner(raises=RuntimeError(f"provider said: {SENTINEL}"))
    app, sessions = _app(runner)
    session = new_session_id()
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/v1/runs", json={"question": EX1, "session_id": session})
    assert response.status_code == 500
    assert SENTINEL not in response.text
    assert _is_free(sessions, session)


def test_8_the_guard_s_unreadable_payload_is_500_in_govrag_s_words_on_both_routes() -> None:
    words = UnreadablePayload("generator").in_plain_words()
    runner = FakeRunner(raises=UnreadablePayload("generator"))
    app, sessions = _app(runner)
    client = TestClient(app)
    session = new_session_id()
    response = client.post("/v1/runs", json={"question": EX1, "session_id": session})
    assert response.status_code == 500
    assert response.json() == {"detail": words, "error_type": "UnreadablePayload"}
    assert _is_free(sessions, session)

    response = client.post("/v1/runs/stream", json={"question": EX1, "session_id": session})
    assert response.status_code == 200
    assert _events(response.text) == [
        ("error", {"error": "UnreadablePayload", "detail": words}),
    ]
    assert _is_free(sessions, session)


# --- tests 9 to 14: sessions ----------------------------------------------------------------------


def test_9_a_request_without_a_session_gets_one_and_its_thread_is_the_session() -> None:
    runner = FakeRunner()
    app, _ = _app(runner)
    client = TestClient(app)
    first = client.post("/v1/runs", json={"question": EX1}).json()
    session = first["session_id"]
    assert is_session_id(session)
    second = client.post("/v1/runs", json={"question": EX1, "session_id": session})
    assert second.status_code == 200
    assert [(request.session_id, thread) for request, thread in runner.calls] == [
        (session, session),
        (session, session),
    ]


def test_10_a_busy_session_gets_409_before_anything_runs() -> None:
    gate = threading.Event()
    runner = FakeRunner(gate=gate)
    app, _ = _app(runner)
    session = new_session_id()
    body = {"question": EX1, "session_id": session}
    answers: dict[str, httpx.Response] = {}
    with serve_in_thread(app) as url:

        def first() -> None:
            answers["first"] = httpx.post(f"{url}/v1/runs", json=body, timeout=20)

        worker = threading.Thread(target=first)
        worker.start()
        try:
            assert runner.started.wait(10)
            second = httpx.post(f"{url}/v1/runs", json=body, timeout=10)
            assert second.status_code == 409
            assert second.json() == BUSY
            assert len(runner.calls) == 1
        finally:
            gate.set()
            worker.join(20)
        assert answers["first"].status_code == 200
        third = httpx.post(f"{url}/v1/runs", json=body, timeout=10)
        assert third.status_code == 200
    assert len(runner.calls) == 2


@pytest.mark.parametrize(
    ("runner", "status"),
    [
        (lambda: FakeRunner(), 200),
        (lambda: FakeRunner(_unavailable("backend_unavailable")), 503),
        (lambda: FakeRunner(raises=RuntimeError("made-up defect")), 500),
    ],
    ids=["200", "503", "500"],
)
def test_11_the_session_is_free_again_after_the_run(runner: Any, status: int) -> None:
    app, sessions = _app(runner())
    session = new_session_id()
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/v1/runs", json={"question": EX1, "session_id": session})
    assert response.status_code == status
    assert _is_free(sessions, session)


def test_12_a_session_id_that_is_not_a_uuid_is_a_run_on_a_dropped_thread() -> None:
    runner = Recording(scripted_runner([]))
    app, sessions = _app(runner)
    response = TestClient(app).post(
        "/v1/runs", json={"question": EX1, "session_id": "not-a-session-id"}
    )
    assert response.status_code == 200
    record = response.json()
    assert record["outcome"] == "invalid_request"
    assert record["session_id"] is None
    ((request, thread_id),) = runner.calls
    assert request.session_id == "not-a-session-id"  # passed on as sent: validate refuses it
    assert thread_id != "not-a-session-id"
    assert runner.kept_after_run == [True]  # the run wrote a checkpoint on its thread...
    assert thread_id not in runner.checkpointer.storage  # ...and the thread was dropped
    assert len(sessions) == 0


def test_13_a_record_id_reaches_the_runner_and_no_field_of_a_record_is_accepted() -> None:
    runner = FakeRunner()
    app, _ = _app(runner)
    client = TestClient(app)
    response = client.post("/v1/runs", json={"question": EX1, "record_id": "R-02"})
    assert response.status_code == 200
    assert runner.calls[0][0].record_id == "R-02"
    for extra in ({"documents": ["made-up"]}, {"record": {"record_id": "R-02"}}):
        response = client.post("/v1/runs", json={"question": EX1, "record_id": "R-02", **extra})
        assert response.status_code == 422
    assert len(runner.calls) == 1
    assert set(RunBody.model_fields) == {"question", "session_id", "record_id"}


def test_14_a_follow_up_in_the_same_session_reads_the_earlier_question() -> None:
    w1, w6 = WALKTHROUGHS["W1"], WALKTHROUGHS["W6"]
    app, _ = _app(scripted_runner([*w1.replies, *w6.replies]))
    client = TestClient(app)
    first = client.post("/v1/runs", json={"question": EX1, "session_id": W1_SESSION})
    second = client.post(
        "/v1/runs", json={"question": w6.request.question, "session_id": W1_SESSION}
    )
    assert (first.status_code, second.status_code) == (200, 200)
    assert first.json()["outcome"] == second.json()["outcome"] == "answered"
    assert second.json()["standalone_question"] == W6_STANDALONE


# --- tests 15 to 20: the stream -------------------------------------------------------------------


def test_15_the_stream_sends_each_step_and_then_the_record() -> None:
    body = {"question": EX1, "session_id": W1_SESSION}
    plain, _ = _app(scripted_runner(WALKTHROUGHS["W1"].replies))
    expected = TestClient(plain).post("/v1/runs", json=body).json()
    streamed, _ = _app(scripted_runner(WALKTHROUGHS["W1"].replies))
    response = TestClient(streamed).post("/v1/runs/stream", json=body)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.text.endswith("\n\n")
    events = _events(response.text)
    assert _kinds(events) == ["step"] * 5 + ["result"]
    steps = [data for kind, data in events if kind == "step"]
    assert [step["node"] for step in steps] == list(WALKTHROUGHS["W1"].nodes)
    result = events[-1][1]
    assert steps == result["steps"]
    assert _comparable(result) == _comparable(expected)


def test_16_a_keep_alive_comment_is_sent_while_nothing_happens() -> None:
    record = _record()
    runner = FakeRunner(record, steps=record["steps"], pause=0.3)
    app, _ = _app(runner, keepalive_s=0.05)
    response = TestClient(app).post("/v1/runs/stream", json={"question": EX1})
    events = _events(response.text)
    first_step = _kinds(events).index("step")
    assert ("comment", ": keep-alive") in events[:first_step]
    assert _kinds(events)[-1] == "result"


def test_17_an_unavailable_model_in_the_stream_is_200_with_the_outcome_in_the_result() -> None:
    app, _ = _app(scripted_runner([ModelUnavailable("StandInError")]))
    response = TestClient(app).post("/v1/runs/stream", json={"question": EX1})
    assert response.status_code == 200
    events = _events(response.text)
    steps = [data for kind, data in events if kind == "step"]
    assert [(step["node"], step["outcome"]) for step in steps] == [
        ("validate", "ok"),
        ("analyse_intent", "failed"),
    ]
    assert events[-1][0] == "result"
    assert events[-1][1]["outcome"] == "model_unavailable"


def test_18_409_and_422_on_the_stream_route_are_plain_statuses() -> None:
    runner = FakeRunner()
    app, sessions = _app(runner)
    client = TestClient(app)
    session = new_session_id()
    assert sessions.claim(session)  # a run is in progress in this session
    busy = client.post("/v1/runs/stream", json={"question": EX1, "session_id": session})
    assert busy.status_code == 409
    assert busy.json() == BUSY
    assert busy.headers["content-type"] == "application/json"
    shaped = client.post("/v1/runs/stream", json={"question": 5})
    assert shaped.status_code == 422
    assert shaped.json() == SHAPE
    assert shaped.headers["content-type"] == "application/json"
    assert runner.calls == []


def test_19_a_client_that_goes_away_leaves_the_run_to_end_and_free_its_session() -> None:
    gate = threading.Event()
    record = _record()
    runner = FakeRunner(record, steps=record["steps"][:1], gate=gate)
    app, _ = _app(runner, keepalive_s=0.05)
    session = new_session_id()
    body = {"question": EX1, "session_id": session}
    with serve_in_thread(app) as url:
        with httpx.stream("POST", f"{url}/v1/runs/stream", json=body, timeout=10) as response:
            assert response.status_code == 200
            lines = response.iter_lines()
            while next(lines) != "event: step":
                pass
            assert next(lines).startswith("data: ")
        # The client has gone; the run still waits on the gate.
        assert len(runner.calls) == 1
        gate.set()
        deadline = time.monotonic() + 2
        status = None
        while time.monotonic() < deadline:
            status = httpx.post(f"{url}/v1/runs", json=body, timeout=5).status_code
            if status == 200:
                break
            time.sleep(0.05)
        assert status == 200


def test_20_an_unexpected_error_in_the_stream_is_one_error_event_without_its_text() -> None:
    runner = FakeRunner(raises=RuntimeError(f"provider said: {SENTINEL}"))
    app, sessions = _app(runner)
    session = new_session_id()
    response = TestClient(app).post(
        "/v1/runs/stream", json={"question": EX1, "session_id": session}
    )
    assert response.status_code == 200
    assert _events(response.text) == [("error", {"error": "internal"})]
    assert SENTINEL not in response.text
    assert _is_free(sessions, session)


# --- tests 21 to 25: the records and the readiness check ------------------------------------------


def test_21_the_records_are_listed_with_their_eight_fields_under_synthetic() -> None:
    app, _ = _app(FakeRunner())
    response = TestClient(app).get("/v1/records")
    assert response.status_code == 200
    body = response.json()
    assert body["synthetic"] is True
    assert [record["record_id"] for record in body["records"]] == ["R-01", "R-02", "R-03"]
    records, _ = agent_data()
    assert body["records"] == [records[key].as_dict() for key in ("R-01", "R-02", "R-03")]
    assert all(list(record) == list(RECORD_FIELDS) for record in body["records"])
    assert list(body) == ["synthetic", "records"]


def test_22_ready_is_200_when_the_four_checks_pass_and_503_otherwise() -> None:
    answers = {"checks": dict.fromkeys(CHECKS, "ok")}
    app, _ = _app(
        FakeRunner(), ready=lambda: dict(answers["checks"]), clock=iter(range(0, 1000, 20)).__next__
    )
    client = TestClient(app)
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": dict.fromkeys(CHECKS, "ok")}
    answers["checks"] = {**dict.fromkeys(CHECKS, "ok"), "index": "failed"}
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {**dict.fromkeys(CHECKS, "ok"), "index": "failed"},
    }
    assert set(response.json()["checks"].values()) <= {"ok", "failed"}


def test_23_the_readiness_result_is_kept_for_10_seconds() -> None:
    now = {"t": 100.0}
    probes: list[float] = []

    def probe() -> dict[str, str]:
        probes.append(now["t"])
        return dict.fromkeys(CHECKS, "ok")

    app, _ = _app(FakeRunner(), ready=probe, clock=lambda: now["t"])
    client = TestClient(app)
    assert client.get("/ready").status_code == 200
    now["t"] = 109.5
    assert client.get("/ready").status_code == 200
    assert probes == [100.0]
    now["t"] = 110.5
    assert client.get("/ready").status_code == 200
    assert probes == [100.0, 110.5]


class _Connection:
    def __init__(self, fails: bool) -> None:
        self.fails = fails
        self.closed = False
        self.executed: list[str] = []

    def execute(self, query: str) -> None:
        self.executed.append(query)
        if self.fails:
            raise psycopg.OperationalError(f"server said: {SENTINEL}")

    def close(self) -> None:
        self.closed = True


class _Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _Client:
    """The HTTP client of ``ready_checks``: answers each URL with its status, or raises."""

    def __init__(self, statuses: dict[str, int | BaseException], sent: list[tuple]) -> None:
        self._statuses = statuses
        self._sent = sent

    def __enter__(self) -> _Client:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    @contextmanager
    def stream(self, method: str, url: str, *, headers: dict[str, str]) -> Iterator[_Response]:
        self._sent.append((method, url, headers.get("authorization")))
        answer = self._statuses.get(url, 404)
        if isinstance(answer, BaseException):
            raise answer
        yield _Response(answer)


@pytest.fixture
def fake_backends(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``ready_checks`` with the connection, the store and the HTTP client replaced."""
    state: dict[str, Any] = {
        "connect": "ok",
        "select": "ok",
        "store": "ok",
        "statuses": {},
        "sent": [],
        "schemas": [],
        "connections": [],
    }

    def connect(settings: Any) -> _Connection:
        if state["connect"] != "ok":
            raise psycopg.OperationalError(f"connection refused: {SENTINEL}")
        connection = _Connection(fails=state["select"] != "ok")
        state["connections"].append(connection)
        return connection

    class Store:
        @classmethod
        def open(cls, conn: Any, identity: Any, *, schema: str) -> Store:
            state["schemas"].append(schema)
            if state["store"] != "ok":
                raise IndexMissing(f"no index: {SENTINEL}")
            return cls()

    monkeypatch.setattr(api.db, "connect", connect)
    monkeypatch.setattr(api, "PgVectorStore", Store)
    monkeypatch.setattr(api, "_http_client", lambda: _Client(state["statuses"], state["sent"]))
    return state


MADE_UP_KEY = "made-up-key-for-a-test"
KEYED_URL = "https://models.example.test/v1"  # a made-up server that wants a key
KEYED_MODELS = f"{KEYED_URL}/models"
LOCAL_MODELS = "http://127.0.0.1:9/v1/models"
DEFAULT_MODELS = "http://127.0.0.1:12434/engines/v1/models"  # Docker Model Runner: no key


def test_24_each_readiness_check_fails_alone_and_says_ok_or_failed_only(
    fake_backends: dict[str, Any],
) -> None:
    # Both back ends at the default server, which wants no key: one request serves both model
    # checks, with the fixed bearer token.
    same = settings_for_tests(db_schema="made_up_schema")
    fake_backends["statuses"] = {DEFAULT_MODELS: 200}
    assert ready_checks(same) == dict.fromkeys(CHECKS, "ok")
    assert fake_backends["sent"] == [("GET", DEFAULT_MODELS, "Bearer not-needed")]
    assert fake_backends["schemas"] == ["made_up_schema"]
    assert fake_backends["connections"][0].executed == ["SELECT 1"]
    assert all(connection.closed for connection in fake_backends["connections"])

    # One server that wants a key, for both back ends: one request again, with the key as bearer.
    keyed = settings_for_tests(
        chat_base_url=KEYED_URL,
        chat_api_key=MADE_UP_KEY,
        embed_base_url=KEYED_URL,
        embed_api_key=MADE_UP_KEY,
    )
    fake_backends["sent"].clear()
    fake_backends["statuses"] = {KEYED_MODELS: 200}
    assert ready_checks(keyed) == dict.fromkeys(CHECKS, "ok")
    assert fake_backends["sent"] == [("GET", KEYED_MODELS, f"Bearer {MADE_UP_KEY}")]

    # The embeddings elsewhere: two requests, each with its own back end's bearer.
    apart = settings_for_tests(
        chat_base_url=KEYED_URL,
        chat_api_key=MADE_UP_KEY,
        embed_base_url="http://127.0.0.1:9/v1",
    )
    fake_backends["sent"].clear()
    fake_backends["statuses"] = {KEYED_MODELS: 200, LOCAL_MODELS: 200}
    assert ready_checks(apart) == dict.fromkeys(CHECKS, "ok")
    assert fake_backends["sent"] == [
        ("GET", KEYED_MODELS, f"Bearer {MADE_UP_KEY}"),
        ("GET", LOCAL_MODELS, "Bearer not-needed"),
    ]

    failures = {
        "database": {"select": "failed"},
        "index": {"store": "failed"},
        "chat_models": {"statuses": {KEYED_MODELS: 401, LOCAL_MODELS: 200}},
        "embed_models": {
            "statuses": {KEYED_MODELS: 200, LOCAL_MODELS: httpx.ConnectError(SENTINEL)}
        },
    }
    for check, change in failures.items():
        fake_backends.update({"select": "ok", "store": "ok"}, statuses={})
        fake_backends["statuses"] = {KEYED_MODELS: 200, LOCAL_MODELS: 200}
        fake_backends.update(change)
        result = ready_checks(apart)
        assert result == {**dict.fromkeys(CHECKS, "ok"), check: "failed"}, check
        assert SENTINEL not in json.dumps(result)

    # No connection: both database checks fail, and nothing of the error is in the result.
    fake_backends.update({"connect": "failed", "select": "ok", "store": "ok"})
    fake_backends["statuses"] = {KEYED_MODELS: 200, LOCAL_MODELS: 200}
    result = ready_checks(apart)
    assert result == {
        **dict.fromkeys(CHECKS, "ok"),
        "database": "failed",
        "index": "failed",
    }
    assert SENTINEL not in json.dumps(result)

    # A key that is still encrypted cannot be sent: a failed check, not an error, and no request
    # for that back end. The other back end is still asked.
    fake_backends["connect"] = "ok"
    fake_backends["sent"].clear()
    fake_backends["statuses"] = {DEFAULT_MODELS: 200}
    encrypted = settings_for_tests(chat_api_key="encrypted:made-up-value")
    result = ready_checks(encrypted)
    assert (result["chat_models"], result["embed_models"]) == ("failed", "ok")
    assert fake_backends["sent"] == [("GET", DEFAULT_MODELS, "Bearer not-needed")]
    assert "made-up-value" not in json.dumps(result)


def test_25_the_readiness_client_reads_no_proxy_and_follows_no_redirect() -> None:
    tree = ast.parse(API.read_text(encoding="utf-8"))
    clients = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "Client"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "httpx"
    ]
    assert len(clients) == 1
    keywords = {
        keyword.arg: keyword.value.value
        for keyword in clients[0].keywords
        if isinstance(keyword.value, ast.Constant)
    }
    assert keywords["trust_env"] is False
    assert keywords["follow_redirects"] is False


# --- tests 26 and 27: the stop --------------------------------------------------------------------


def _noting_telemetry(events: list[str]) -> Any:
    telemetry = disabled("api")
    shutdown = telemetry.shutdown

    def noted() -> None:
        events.append("shutdown")
        shutdown()

    telemetry.shutdown = noted
    return telemetry


def test_26_on_stop_is_called_once_when_the_app_stops_before_the_telemetry_shuts_down() -> None:
    events: list[str] = []
    app, _ = _app(
        FakeRunner(),
        telemetry=_noting_telemetry(events),
        on_stop=lambda: events.append("on_stop"),
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert events == []
    assert events == ["on_stop", "shutdown"]


def test_27_an_on_stop_that_raises_does_not_keep_the_telemetry_from_shutting_down() -> None:
    events: list[str] = []

    def on_stop() -> None:
        events.append("on_stop")
        raise RuntimeError("made-up failure of the stop hook")

    app, _ = _app(FakeRunner(), telemetry=_noting_telemetry(events), on_stop=on_stop)
    with pytest.raises(RuntimeError, match="made-up failure of the stop hook"):
        with TestClient(app):
            pass
    assert events == ["on_stop", "shutdown"]


# --- tests 28 to 30: telemetry and the module's imports -------------------------------------------


def test_28_requests_are_recorded_by_their_route_and_no_record_holds_the_question(
    otel_memory: Any,
) -> None:
    runner = scripted_runner(WALKTHROUGHS["W1"].replies, telemetry=otel_memory.telemetry)
    app, _ = _app(runner, telemetry=otel_memory.telemetry)
    client = TestClient(app)
    response = client.post("/v1/runs", json={"question": SENTINEL_QUESTION})
    assert response.json()["outcome"] == "answered"
    assert client.get(f"/made-up/{QUESTION_WORD}").status_code == 404
    requests = [log for log in otel_memory.finished_logs() if log.body == "http.request"]
    assert [log.attributes["http.route"] for log in requests] == ["/v1/runs", "other"]
    assert QUESTION_WORD not in otel_memory.exported_text()


def test_29_the_run_s_span_is_a_child_of_the_request_s_span_on_both_routes(
    otel_memory: Any,
) -> None:
    replies = WALKTHROUGHS["W1"].replies
    runner = scripted_runner([*replies, *replies], telemetry=otel_memory.telemetry)
    app, _ = _app(runner, telemetry=otel_memory.telemetry)
    client = TestClient(app)
    assert client.post("/v1/runs", json={"question": EX1}).status_code == 200
    assert client.post("/v1/runs/stream", json={"question": EX1}).status_code == 200
    spans = otel_memory.finished_spans()
    requests = {span.name: span for span in spans if span.name.startswith("POST ")}
    assert set(requests) == {"POST /v1/runs", "POST /v1/runs/stream"}
    runs = [span for span in spans if span.name == "agent.run"]
    assert len(runs) == 2
    assert {run.parent.span_id for run in runs} == {
        span.context.span_id for span in requests.values()
    }


def test_30_api_py_imports_no_server_and_no_langgraph_binds_nothing_and_prints_nothing() -> None:
    tree = ast.parse(API.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert "fastapi" in imported
    assert [name for name in imported if name.split(".")[0] in ("uvicorn", "langgraph")] == []
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert [call for call in calls if any(k.arg == "host" for k in call.keywords)] == []
    assert [
        call
        for call in calls
        if (isinstance(call.func, ast.Name) and call.func.id == "print")
        or (isinstance(call.func, ast.Attribute) and call.func.attr == "print")
    ] == []


def test_the_body_model_bounds_the_body_and_forbids_other_keys() -> None:
    # The body's own bounds (the plan's figures): 20000 characters for the question, 200 for each
    # id, and no other key.
    assert RunBody(question="x" * 20000).question == "x" * 20000
    for bad in (
        {"question": "x" * 20001},
        {"question": "x", "session_id": "x" * 201},
        {"question": "x", "record_id": "x" * 201},
        {"question": "x", "other": 1},
    ):
        with pytest.raises(ValueError):
            RunBody(**bad)
    assert RunBody(question="x", session_id=str(uuid.uuid4())).record_id is None


# --- Task 3, tests 1 to 5: the command govrag api serve (D5-17, D5-19; S5-07, I8) ----------------

COMMAND = ROOT / "src" / "govrag" / "commands" / "api.py"
MADE_UP_PASSWORD = "made-up-password-for-a-test"


def test_serve_1_the_parser_knows_api_serve_with_a_port_and_no_host(run_govrag: Any) -> None:
    from govrag.cli import build_parser

    assert build_parser().parse_args(["api", "serve", "--port", "8123"]).port == 8123
    assert build_parser().parse_args(["api", "serve"]).port is None
    result = run_govrag(["api", "serve", "--host", "127.0.0.1"])
    assert result.returncode == 2
    assert "unrecognized arguments: --host 127.0.0.1" in result.stderr
    assert result.stdout == ""


def test_serve_2_the_command_module_loads_no_graph_no_server_no_api_and_no_http_client() -> None:
    tree = ast.parse(COMMAND.read_text(encoding="utf-8"))
    inside = {
        id(node)
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        for node in ast.walk(function)
    }
    imported: list[str] = []
    for node in ast.walk(tree):
        if id(node) in inside:
            continue
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imported += [module, *(f"{module}.{alias.name}" for alias in node.names)]
    assert "govrag.cli" in imported
    # S5-08, warning 5: the heavy modules, and with them httpx, are imported where they are used.
    banned = ("langgraph", "uvicorn", "httpx", "govrag.api", "govrag.agent", "govrag.net")
    assert [
        name
        for name in imported
        if any(name == module or name.startswith(f"{module}.") for module in banned)
    ] == []


@pytest.mark.parametrize("name", ["GOVRAG_CHAT_API_KEY", "GOVRAG_EMBED_API_KEY"])
def test_serve_3_a_still_encrypted_key_ends_the_command_with_one_error_line_before_it_listens(
    run_govrag: Any, base_env: dict[str, str], free_port: Any, name: str
) -> None:
    # A key is optional, and a server that wants none is the default; one that is still encrypted
    # cannot be sent as the bearer token.
    env = {**base_env, "POSTGRES_PASSWORD": MADE_UP_PASSWORD, name: "encrypted:made-up-value"}
    started = time.monotonic()
    result = run_govrag(["api", "serve", "--port", str(free_port())], env=env, timeout=30)
    assert time.monotonic() - started < 30
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert len(lines) == 1, lines
    assert lines[0].startswith(f"error: {name} is still encrypted")
    assert "made-up-value" not in result.stderr
    assert result.stdout == ""  # it never said that it listens


def test_serve_4_the_stop_hook_hands_the_traces_over_and_prints_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    import govrag.agent.runner as runner_module
    import govrag.api as api_module
    import govrag.commands.api as command
    import govrag.net as net
    from govrag.cli import main

    handed_over: list[str] = []
    served: list[tuple[Any, int]] = []
    parts: dict[str, Any] = {}

    def create_app(settings: Any, **given: Any) -> str:
        parts.update(given)
        return "the app"

    monkeypatch.setenv("POSTGRES_PASSWORD", MADE_UP_PASSWORD)
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", str(ROOT / "data" / "corpus"))
    monkeypatch.setattr(runner_module, "AgentRunner", lambda settings, **options: "the runner")
    monkeypatch.setattr(api_module, "create_app", create_app)
    monkeypatch.setattr(net, "serve", lambda app, port: served.append((app, port)))
    monkeypatch.setattr(command, "hand_over_traces", lambda: handed_over.append("handed over"))
    assert main(["api", "serve", "--port", "8123"]) == 0
    assert served == [("the app", 8123)]
    assert capsys.readouterr().out == "GovRAG API on http://127.0.0.1:8123\n"
    assert handed_over == []  # building the hook hands nothing over yet
    parts["on_stop"]()
    assert handed_over == ["handed over"]
    assert capsys.readouterr().out == ""  # and the stop prints no closing line


def test_serve_5_the_test_embedder_lists_its_model_and_does_not_count_that_request() -> None:
    from embedding_helpers import TEST_MODEL, EmbedderServer

    server = EmbedderServer()
    client = TestClient(server.create_app())
    response = client.get("/v1/models")
    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == [TEST_MODEL]
    assert server.requests == []
    assert client.post("/v1/embeddings", json={"input": ["made-up text"]}).status_code == 200
    assert server.requests == [1]
