"""GovRAG's API (plan 05-06; D5-06, D5-14, D5-17, D5-19, D5-22): the workflow over HTTP.

The five routes:

- ``GET /health``: ``{"status": "ok", "service": "govrag-api"}``.
- ``GET /ready``: whether the database answers, the index of the configured embedding model is
  there, and both model endpoints list their models (``ready_checks``). 200 ``ready`` or 503
  ``not_ready``, with the four checks as the words ``ok`` and ``failed`` only. The result is kept
  for ``READY_TTL_S`` seconds, and no paid call is made.
- ``POST /v1/runs``: one run of the workflow, with its record as the body. 200 for every run that
  reached an outcome, an invalid request included; 503 with the record for an unavailable model or
  back end.
- ``POST /v1/runs/stream``: the same run as server-sent events. One ``step`` event per finished
  node, a ``: keep-alive`` comment while nothing happens, and one ``result`` event with the record.
  Once the stream has begun its status is 200 whatever the outcome, which the ``result`` carries.
  When the API reports to the mock doctoral runtime (plan 06-04, D6-10), one ``simulated`` event,
  the incident as JSON, follows the step that was reported; the record's ``simulated_events`` hold
  the same incidents.
- ``GET /v1/records``: the fictitious records (D5-14). A request names one by its id only.

A body of another shape gets 422 with a fixed detail, and the body is never echoed. A busy session
gets 409 before anything runs.

Sessions (D5-06): a request without a session id gets a new one. A session id that is a UUID is
claimed for the run and released when the run ends, whatever it did. Any other session id is passed
on as sent, so ``validate`` refuses it, on a thread of its own that is dropped after the run. The
stream's run is made by a worker thread: it goes on when the client goes away, and frees its
session at its end.

The guard's refusal of a payload it cannot read is answered in GovRAG's own words (04-REVIEW.md,
N-8): 500 with ``detail`` and ``error_type`` on ``POST /v1/runs``, one ``error`` event in the
stream. Any other error is a defect. ``POST /v1/runs`` gives the client a plain 500 without the
error's text, the stream one ``error`` event ``internal``; the traceback goes to the server's
error output, as at the command line.

The run handlers and ``/ready`` are plain functions, so FastAPI runs them in its thread pool. The
app writes no question, answer or passage to its output or to telemetry. It imports no server and
no LangGraph: ``govrag.net`` serves it, and the runner it is given has loaded the graph.
"""

from __future__ import annotations

import contextvars
import functools
import json
import queue
import threading
import time
import traceback
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from govrag import db
from govrag.agent.sessions import SessionTable, new_session_id
from govrag.agent.state import is_session_id
from govrag.guard import UnreadablePayload
from govrag.ingestion.identity import identity_from
from govrag.rag.store import PgVectorStore
from govrag.telemetry import RequestTelemetry

if TYPE_CHECKING:
    from govrag.agent.records import Record
    from govrag.agent.runner import AgentRunner, RunRequest
    from govrag.config import Settings
    from govrag.telemetry import Telemetry

SERVICE = "govrag-api"
# The paths telemetry names; any other path is recorded as "other".
ROUTES = frozenset({"/health", "/ready", "/v1/runs", "/v1/runs/stream", "/v1/records"})
KEEPALIVE_S = 15.0
READY_TTL_S = 10.0
# The outcomes of a run that a model or the database ended (D5-07): 503 on POST /v1/runs.
UNAVAILABLE = ("model_unavailable", "backend_unavailable")
# The bound of each request of the readiness check.
READY_TIMEOUT_S = 5.0
CHECKS = ("database", "index", "chat_models", "embed_models")
_SHAPE = "the body must be {question, session_id?, record_id?}"
_BUSY = "a run is in progress for this session"
_STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class RunBody(BaseModel):
    """The body of both run routes: the question and the two ids, nothing else (D5-17).

    The bounds only keep a huge body out. A blank question, a question over
    ``GOVRAG_AGENT_MAX_QUESTION_CHARS`` and an unknown record are runs, which ``validate`` refuses.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(max_length=20000)
    session_id: str | None = Field(default=None, max_length=200)
    record_id: str | None = Field(default=None, max_length=200)


# --- the readiness check --------------------------------------------------------------------------


def _http_client() -> httpx.Client:
    """No proxy from the environment, and no redirect: the key goes to the configured host only."""
    return httpx.Client(trust_env=False, follow_redirects=False, timeout=READY_TIMEOUT_S)


def _passes(check: Callable[[], object]) -> str:
    """``ok`` when ``check`` returns anything but false, else ``failed``; an error's text is
    dropped."""
    try:
        return "failed" if check() is False else "ok"
    except Exception:
        return "failed"


def _lists_models(client: httpx.Client, base_url: str, key: str) -> bool:
    """``GET <base>/models`` answers 200. The body is not read: a server's list can be large."""
    url = f"{base_url}/models"
    with client.stream("GET", url, headers={"authorization": f"Bearer {key}"}) as response:
        return response.status_code == 200


def ready_checks(settings: Settings) -> dict[str, str]:
    """The four checks of ``GET /ready``, each ``ok`` or ``failed`` (D5-17).

    - ``database``: a connection of ``db.connect`` answers ``SELECT 1``;
    - ``index``: the store of ``identity_from(settings)`` opens in the configured schema, over the
      same connection;
    - ``chat_models`` and ``embed_models``: ``GET <base>/models`` answers 200, with the back end's
      key as the bearer token (``not-needed`` when it has none). A key that is still encrypted
      fails without a request, and one request serves both when the base URL and the key are the
      same.

    No error text is kept, and no model is called.
    """
    checks = dict.fromkeys(CHECKS, "failed")
    try:
        connection = db.connect(settings)
    except Exception:
        connection = None
    if connection is not None:
        try:
            checks["database"] = _passes(lambda: connection.execute("SELECT 1"))
            checks["index"] = _passes(
                lambda: PgVectorStore.open(
                    connection, identity_from(settings), schema=settings.db_schema
                )
            )
        finally:
            _passes(connection.close)
    endpoints = {
        "chat_models": (settings.chat_base_url, settings.chat_bearer),
        "embed_models": (settings.embed_base_url, settings.embed_bearer),
    }
    answered: dict[tuple[str, str], str] = {}
    with _http_client() as client:
        for check, (base_url, key_of) in endpoints.items():
            try:
                key = key_of()
            except Exception:
                continue  # no key: failed, and nothing is sent
            where = (base_url.rstrip("/"), key)
            if where not in answered:
                answered[where] = _passes(functools.partial(_lists_models, client, *where))
            checks[check] = answered[where]
    return checks


class _Readiness:
    """The probe's result, kept for ``READY_TTL_S`` seconds by the app's clock, under a lock."""

    def __init__(self, probe: Callable[[], Mapping[str, str]], clock: Callable[[], float]) -> None:
        self._probe = probe
        self._clock = clock
        self._lock = threading.Lock()
        self._kept: dict[str, str] | None = None
        self._at = 0.0

    def checks(self) -> dict[str, str]:
        with self._lock:
            now = self._clock()
            if self._kept is None or now - self._at >= READY_TTL_S:
                self._kept = {
                    name: "ok" if value == "ok" else "failed"
                    for name, value in self._probe().items()
                }
                self._at = now
            return dict(self._kept)


# --- the stream -----------------------------------------------------------------------------------


def _event(kind: str, data: Any) -> str:
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


def _stream(items: queue.SimpleQueue[tuple[str, Any]], keepalive_s: float) -> Iterator[str]:
    """The events of one run: a keep-alive comment while nothing comes, each step and each
    simulated incident as it comes, then the result or an error, which ends the stream."""
    while True:
        try:
            kind, data = items.get(timeout=keepalive_s)
        except queue.Empty:
            yield ": keep-alive\n\n"
            continue
        yield _event(kind, data)
        if kind not in ("step", "simulated"):
            return


def _unreadable(error: UnreadablePayload) -> dict[str, str]:
    return {"detail": error.in_plain_words(), "error_type": "UnreadablePayload"}


# --- the app --------------------------------------------------------------------------------------


def create_app(
    settings: Settings,
    *,
    runner: AgentRunner,
    sessions: SessionTable,
    records: Mapping[str, Record],
    telemetry: Telemetry | None = None,
    ready: Callable[[], dict[str, str]] | None = None,
    on_stop: Callable[[], None] | None = None,
    keepalive_s: float = KEEPALIVE_S,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """The API over one runner and one session table, which share the process's checkpointer.

    ``ready`` replaces ``ready_checks(settings)``. When the server stops, the lifespan calls
    ``on_stop`` and then shuts ``telemetry`` down, also when ``on_stop`` raised; its error then
    leaves the lifespan. uvicorn re-raises SIGTERM after its graceful shutdown, so the lifespan's
    end is the last place that is reached.
    """
    # The runner's module loads LangGraph. The runner given here has loaded it already, and
    # importing this module alone loads none of it.
    from govrag.agent.runner import RunRequest

    readiness = _Readiness(ready if ready is not None else lambda: ready_checks(settings), clock)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        try:
            if on_stop is not None:
                on_stop()
        finally:
            if telemetry is not None:
                telemetry.shutdown()

    app = FastAPI(
        title="GovRAG API", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
    )
    if telemetry is not None:
        app.add_middleware(RequestTelemetry, telemetry=telemetry, routes=ROUTES)

    @app.exception_handler(RequestValidationError)
    async def refuse_the_shape(request: Request, error: RequestValidationError) -> JSONResponse:
        # FastAPI's own reply would echo the body.
        return JSONResponse({"detail": _SHAPE}, status_code=422)

    def claim(body: RunBody) -> tuple[RunRequest, str, Callable[[], None]] | None:
        """The run's request, its thread and the end of its claim; ``None`` for a busy session."""
        session_id = new_session_id() if body.session_id is None else body.session_id
        if is_session_id(session_id):
            if not sessions.claim(session_id):
                return None
            thread_id = session_id
            finish = functools.partial(sessions.release, session_id)
        else:
            # Not a session id: validate refuses it, on a thread that is dropped after the run.
            thread_id = uuid.uuid4().hex
            finish = functools.partial(sessions.drop, thread_id)
        request = RunRequest(body.question, session_id=session_id, record_id=body.record_id)
        return request, thread_id, finish

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": SERVICE}

    @app.get("/ready")
    def ready_route() -> JSONResponse:
        checks = readiness.checks()
        if all(value == "ok" for value in checks.values()):
            return JSONResponse({"status": "ready", "checks": checks})
        return JSONResponse({"status": "not_ready", "checks": checks}, status_code=503)

    @app.get("/v1/records")
    async def list_records() -> dict[str, Any]:
        return {"synthetic": True, "records": [records[key].as_dict() for key in sorted(records)]}

    @app.post("/v1/runs")
    def run(body: RunBody) -> Response:
        claimed = claim(body)
        if claimed is None:
            return JSONResponse({"detail": _BUSY}, status_code=409)
        request, thread_id, finish = claimed
        try:
            record = runner.run(request, thread_id=thread_id)
        except UnreadablePayload as error:
            return JSONResponse(_unreadable(error), status_code=500)
        finally:
            finish()
        return JSONResponse(record, status_code=503 if record["outcome"] in UNAVAILABLE else 200)

    @app.post("/v1/runs/stream")
    def run_stream(body: RunBody) -> Response:
        claimed = claim(body)
        if claimed is None:
            return JSONResponse({"detail": _BUSY}, status_code=409)
        request, thread_id, finish = claimed
        # Without a bound, so the worker never waits for a reader that went away.
        items: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()

        def work() -> None:
            last: tuple[str, Any] = ("error", {"error": "internal"})
            try:
                record = runner.run(
                    request,
                    thread_id=thread_id,
                    on_step=lambda step: items.put(("step", step)),
                    on_simulated=lambda incident: items.put(("simulated", incident)),
                )
                last = ("result", record)
            except UnreadablePayload as error:
                last = ("error", {"error": "UnreadablePayload", "detail": error.in_plain_words()})
            except Exception:
                traceback.print_exc()  # a defect: its traceback goes to the error output only
            finally:
                try:
                    finish()  # the session is free before the client reads the last event
                finally:
                    items.put(last)

        # The worker runs in a copy of the request's context, so the run's spans sit under the
        # request's span.
        worker = threading.Thread(
            target=contextvars.copy_context().run, args=(work,), name="govrag-api-run", daemon=True
        )
        try:
            worker.start()
        except BaseException:
            finish()
            raise
        return StreamingResponse(
            _stream(items, keepalive_s), media_type="text/event-stream", headers=_STREAM_HEADERS
        )

    return app
