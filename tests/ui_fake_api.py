"""A fake of GovRAG's API for the interface's tests (plan 06-05; D6-16).

It is served on 127.0.0.1 in a thread, by ``govrag.net.serve_in_thread``, and answers the three
routes the page uses, as plan 05-06 gives them:

- ``POST /v1/runs/stream`` plays the reply that ``next_stream`` queued. Bytes are written as they
  are, and a number is a pause in seconds. A reply with another status is its body, as JSON;
- ``GET /v1/records`` serves ``{"synthetic": true, "records": records}``, or ``records_reply`` when
  a test sets one;
- ``GET /ready`` serves ``ready``.

The frames are written as plan 05-06 gives them: the line ``event: <name>``, the line
``data: <JSON>`` and an empty line. The keep-alive is the comment line ``: keep-alive``.

A stream is a plain generator, which Starlette runs in the server's thread pool, so a pause holds a
thread as a slow run does. When the client goes away, Starlette stops reading the generator but
does not close it: its ``finally`` would wait for the garbage collector. The reply closes it itself,
so ``stream_closed`` is set as soon as the pause that runs then has ended. Scripts that test the
closing therefore use short pauses. ``stream_played`` is set when the stream has come to its last
part, so it tells a stream that was read to its end from one that was closed early.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from govrag.net import serve_in_thread

KEEPALIVE = b": keep-alive\n\n"
# The kind of step that each node reports to the mock doctoral runtime (D6-10). A literal of this
# file: the map of the same name in plan 06-04 was not built when this file was written, and plan
# 06-08 compares the two.
KIND_OF_NODE = {
    "analyse_intent": "route",
    "rag": "retrieve",
    "execute_task": "tool",
    "synthesise": "generate",
}
READY_CHECKS = ("database", "index", "chat_models", "embed_models")
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
NO_REPLY = {"detail": "the fake API has no reply queued for this stream"}


def _frame(name: str, data: Mapping[str, Any]) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()


def step_frame(step: Mapping[str, Any]) -> bytes:
    """``event: step``, with a step of the run record."""
    return _frame("step", step)


def simulated_frame(incident: Mapping[str, Any]) -> bytes:
    """``event: simulated``, with an incident of the mock doctoral runtime (D6-10)."""
    return _frame("simulated", incident)


def result_frame(record: Mapping[str, Any]) -> bytes:
    """``event: result``, with the run record."""
    return _frame("result", record)


def error_frame(payload: Mapping[str, Any]) -> bytes:
    """``event: error``, with the API's ``{"error": …}`` payload."""
    return _frame("error", payload)


def frames_for(record: Mapping[str, Any]) -> list[bytes]:
    """The frames of a run as the API sends them.

    A frame for each of ``record["steps"]``; each incident of ``record["simulated_events"]`` right
    after the first step of its kind (``KIND_OF_NODE``); then the result. An incident whose kind
    has no step follows the last step, as the page shows it (plan 06-06).
    """
    steps = list(record.get("steps") or [])
    first_of_kind: dict[str, int] = {}
    for index, step in enumerate(steps):
        kind = KIND_OF_NODE.get(step.get("node"))
        if kind is not None:
            first_of_kind.setdefault(kind, index)
    after: dict[int, list[Mapping[str, Any]]] = {}
    for incident in record.get("simulated_events") or []:
        index = first_of_kind.get(incident.get("step"), len(steps) - 1)
        after.setdefault(index, []).append(incident)
    frames: list[bytes] = []
    for index, step in enumerate(steps):
        frames.append(step_frame(step))
        frames.extend(simulated_frame(incident) for incident in after.pop(index, []))
    for incidents in after.values():  # only a record without steps has any left
        frames.extend(simulated_frame(incident) for incident in incidents)
    frames.append(result_frame(record))
    return frames


@dataclass(frozen=True)
class Seen:
    """One request that the fake received."""

    method: str
    path: str
    json: Any  # the body read as JSON; None without a body, or for a body that is not JSON
    headers: dict[str, str]  # names in lower case


@dataclass(frozen=True)
class _Reply:
    parts: tuple[bytes | float, ...]
    status: int
    body: Any


def _response(status: int, body: Any) -> Response:
    if body is None:
        return Response(status_code=status)
    if isinstance(body, bytes):
        return Response(content=body, status_code=status, media_type="text/plain")
    return JSONResponse(body, status_code=status)


class _ClosingStream(StreamingResponse):
    """A streamed reply over a plain generator, which it closes when the reply ends, however."""

    def __init__(self, parts: Generator[bytes, None, None]) -> None:
        super().__init__(parts, media_type="text/event-stream", headers=STREAM_HEADERS)
        self._parts = parts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # The thread pool has finished its step: Starlette waits for it before it returns.
            self._parts.close()


class FakeApi:
    """What the fake serves, and what it saw. Its attributes are set by the test's thread."""

    def __init__(self) -> None:
        self.url = ""
        self.requests: list[Seen] = []
        self.records: list[dict[str, Any]] = []
        # When set, GET /v1/records serves this status and body instead: bytes are sent as they are.
        self.records_reply: tuple[int, Any] | None = None
        self.ready: tuple[int, Any] = (
            200,
            {"status": "ready", "checks": dict.fromkeys(READY_CHECKS, "ok")},
        )
        self.stream_closed = threading.Event()
        self.stream_played = threading.Event()
        self._replies: deque[_Reply] = deque()
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self.app = self._build()

    def next_stream(
        self, *parts: bytes | float, status: int = 200, body: Mapping[str, Any] | None = None
    ) -> None:
        """Queue the reply to the next ``POST /v1/runs/stream``; each queued reply is used once.

        With the status 200, the parts are played: bytes are written, a number is a pause in
        seconds. With another status, the reply is ``body`` as JSON, and the parts are not used.
        """
        for part in parts:
            if isinstance(part, bool) or not isinstance(part, bytes | int | float):
                raise TypeError("each part of a stream is bytes, or a pause in seconds")
        with self._lock:
            self._replies.append(_Reply(tuple(parts), status, body))

    def _play(self, parts: tuple[bytes | float, ...]) -> Generator[bytes, None, None]:
        try:
            for index, part in enumerate(parts):
                if index == len(parts) - 1:
                    self.stream_played.set()  # the last part: nothing is left to play after it
                if isinstance(part, bytes):
                    yield part
                elif self._stopping.wait(part):
                    return  # the fake is stopping: its server must not wait for this stream
        finally:
            self.stream_closed.set()

    async def _see(self, request: Request) -> None:
        raw = await request.body()
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = None
        headers = {name.lower(): value for name, value in request.headers.items()}
        with self._lock:
            self.requests.append(Seen(request.method, request.url.path, body, headers))

    def _build(self) -> FastAPI:
        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

        @app.post("/v1/runs/stream")
        async def stream(request: Request) -> Response:
            await self._see(request)
            with self._lock:
                reply = self._replies.popleft() if self._replies else None
            if reply is None:
                return JSONResponse(NO_REPLY, status_code=500)
            if reply.status != 200:
                return _response(reply.status, reply.body)
            self.stream_closed.clear()
            self.stream_played.clear()
            return _ClosingStream(self._play(reply.parts))

        @app.get("/v1/records")
        async def records(request: Request) -> Response:
            await self._see(request)
            if self.records_reply is not None:
                return _response(*self.records_reply)
            return JSONResponse({"synthetic": True, "records": self.records})

        @app.get("/ready")
        async def ready(request: Request) -> Response:
            await self._see(request)
            return _response(*self.ready)

        return app


@contextmanager
def fake_api(port: int = 0) -> Iterator[FakeApi]:
    """A ``FakeApi`` served on 127.0.0.1 until the block ends; ``port`` 0 takes any free port.

    At the end every pause of a stream ends at once, so the server stops without waiting for it.
    """
    fake = FakeApi()
    with serve_in_thread(fake.app, port) as url:
        fake.url = url
        try:
            yield fake
        finally:
            fake._stopping.set()
