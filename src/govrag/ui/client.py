"""The page's client of GovRAG's API (D6-13, D6-15).

The page talks to the API over HTTP only, on 127.0.0.1 (the specification's decision D-01). This
module needs neither Streamlit nor any part of GovRAG's core, so every case is tested against a
fake API served in a thread.

``ApiClient.ask`` sends one question to ``POST /v1/runs/stream`` and yields the run's events as they
arrive: ``step`` and ``simulated`` events, then ``result`` or ``error``. The stream is read in the
event-stream format, as plan 05-06 writes it. ``records`` reads ``GET /v1/records`` and ``ready``
reads ``GET /ready``.

Each failure is one of four exceptions, which hold an address, a status or a closed reason, and
never a reply's text or a library's message: no httpx exception leaves this module, so the page
words every case itself.
"""

from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from govrag import net

CONNECT_S = 3.0
READ_S = 60.0  # four of the API's keep-alives, which come every 15 s (plan 05-06)
RECORDS_TTL_S = 60.0
MAX_EVENT_BYTES = 4 * 1024 * 1024
EVENTS = ("step", "simulated", "result", "error")
# The API's one fixed 422 detail (plan 05-06), and the only text of a reply that the client keeps.
BODY_DETAIL = "the body must be {question, session_id?, record_id?}"

STREAM_PATH = "/v1/runs/stream"
RECORDS_PATH = "/v1/records"
READY_PATH = "/ready"
CHECKS = ("database", "index", "chat_models", "embed_models")  # the API's checks (plan 05-06)
_ENDS = frozenset({"result", "error"})
_CHECK_WORDS = frozenset({"ok", "failed"})
_ADDRESS_RULE = "the API's address must be plain http to 127.0.0.1 with a port"
_IMAGE_ADDRESS_RULE = (
    "the API's address must be plain http to 127.0.0.1 or to one service name without a dot, "
    "with a port"
)
_DETAIL_BYTES = 4096  # a 422 is read this far, for its detail; no other refusal is read
# Every exception that httpx raises; HTTPError does not cover the last two.
_HTTPX_ERRORS = (httpx.HTTPError, httpx.InvalidURL, httpx.StreamError)

Reason = Literal["closed", "silent", "unreadable"]


class ApiDown(Exception):
    """Nothing answered at the API's address: the connection was refused, or no status came."""

    def __init__(self, address: str) -> None:
        super().__init__(f"nothing answers at {address}")
        self.address = address


class SessionBusy(Exception):
    """409: a run is in progress for this session."""

    def __init__(self) -> None:
        super().__init__("a run is in progress for this session")


class ApiRefused(Exception):
    """Another status but 200. ``detail`` is ``BODY_DETAIL`` when the API sent exactly that."""

    def __init__(self, status: int, detail: str | None = None) -> None:
        super().__init__(f"the API refused the request with the status {status}")
        self.status = status
        self.detail = detail


class StreamEnded(Exception):
    """The run's stream ended before its result: ``closed``, ``silent`` or ``unreadable``."""

    def __init__(self, reason: Reason) -> None:
        super().__init__(f"the run's stream ended early: {reason}")
        self.reason = reason


@dataclass(frozen=True)
class StreamEvent:
    """One event of a run's stream: its name, one of ``EVENTS``, and its data, a JSON object."""

    kind: str
    data: dict[str, Any]


@dataclass(frozen=True)
class Readiness:
    """The API's readiness: ``ready``, ``not_ready`` or ``down``, with the checks it reported."""

    state: str
    checks: Mapping[str, str]


def new_session_id() -> str:
    """A new session id: a random UUID in the canonical lower-case form that the API accepts."""
    return str(uuid.uuid4())


def parse_events(lines: Iterable[str]) -> Iterator[StreamEvent]:
    """The events of a stream's lines, read as the event-stream format reads them.

    A line may keep its ending (CR LF, LF or CR). A line that begins with ``:`` is a comment and
    gives nothing. ``event:`` names the event and each ``data:`` line adds to its data, joined with
    a line break; an empty line ends the event. An event whose name is not in ``EVENTS`` is skipped.
    Data that is not a JSON object, or a line or an event over ``MAX_EVENT_BYTES``, raises
    ``StreamEnded("unreadable")``. Nothing more is read after a ``result`` or an ``error``, and an
    event that the lines end before its empty line gives nothing.
    """
    name = ""
    data: list[str] = []
    size = 0
    for raw in lines:
        line = _without_ending(raw)
        length = len(line.encode("utf-8"))
        if length > MAX_EVENT_BYTES:
            raise StreamEnded("unreadable")
        if not line:
            if data and name in EVENTS:
                value = _json_object("\n".join(data))
                if value is None:
                    raise StreamEnded("unreadable")
                yield StreamEvent(name, value)
                if name in _ENDS:
                    return
            name, data, size = "", [], 0
        elif not line.startswith(":"):
            size += length
            if size > MAX_EVENT_BYTES:
                raise StreamEnded("unreadable")
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                name = value
            elif field == "data":
                data.append(value)


class ApiClient:
    """The page's client of the API, on ``http://127.0.0.1:<port>``: one for the whole process."""

    def __init__(
        self,
        base_url: str,
        *,
        connect_s: float = CONNECT_S,
        read_s: float = READ_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        found = net.parse_service_url(base_url)
        if found is None:
            raise ValueError(_IMAGE_ADDRESS_RULE if net.in_package_image() else _ADDRESS_RULE)
        self.address = f"{found[0]}:{found[1]}"
        self._read_s = read_s
        self._clock = clock
        self._lock = threading.Lock()
        self._kept: list[dict[str, Any]] | None = None
        self._kept_at = 0.0
        self._http = httpx.Client(
            base_url=f"http://{self.address}",
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(connect=connect_s, read=read_s, write=connect_s, pool=connect_s),
        )

    def ask(
        self,
        question: str,
        *,
        session_id: str,
        record_id: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Iterator[StreamEvent]:
        """Send one question and yield the run's events as they arrive.

        A generator: the request is sent at the first ``next()``. It is made inside a ``with``
        block, so closing the generator, or dropping it, closes the HTTP stream.

        Before the stream: ``ApiDown`` when the connection is refused or no status comes within
        the waits, ``SessionBusy`` for 409, ``ApiRefused`` for any other status but 200. After it
        began: ``StreamEnded``, ``closed`` when it ends or breaks before a ``result`` or an
        ``error``, ``silent`` after ``read_s`` seconds without a line (a keep-alive is a line), and
        ``unreadable`` as ``parse_events`` says.
        """
        body = {"question": question, "session_id": session_id}
        if record_id is not None:
            body["record_id"] = record_id
        sent = httpx.Headers(headers or {})
        sent["Accept"] = "text/event-stream"
        with ExitStack() as stack:
            try:
                response = stack.enter_context(
                    self._http.stream("POST", STREAM_PATH, json=body, headers=sent)
                )
            except _HTTPX_ERRORS:
                response = None
            # Raised outside the except clauses, so that no httpx exception rides along.
            if response is None:
                raise ApiDown(self.address)
            if response.status_code != 200:
                raise _refusal(response)
            yield from self._events(response)

    def _events(self, response: httpx.Response) -> Iterator[StreamEvent]:
        reason: Reason = "closed"
        try:
            for event in parse_events(_lines(response.iter_bytes(), self._read_s)):
                yield event
                if event.kind in _ENDS:
                    return
        except httpx.ReadTimeout:
            reason = "silent"
        except _HTTPX_ERRORS:
            reason = "closed"
        raise StreamEnded(reason)

    def records(self) -> list[dict[str, Any]]:
        """The fictitious records of ``GET /v1/records`` (D6-05), kept for ``RECORDS_TTL_S``.

        The list when the reply is ``{"synthetic": true, "records": [<objects>]}``, and an empty
        list for any other 200 body. Every failure, a status other than 200 too, raises ``ApiDown``
        and keeps nothing. The kept list is the process's, under a lock, and timed by the client's
        clock; the request itself is made outside the lock. Each caller gets its own copy.
        """
        with self._lock:
            if self._kept is not None and self._clock() - self._kept_at < RECORDS_TTL_S:
                return copy.deepcopy(self._kept)
        asked_at = self._clock()
        raw: bytes | None = None
        try:
            with self._http.stream("GET", RECORDS_PATH) as response:
                answered = response.status_code == 200
                if answered:
                    raw = _capped(response, MAX_EVENT_BYTES)
        except _HTTPX_ERRORS:
            answered = False
        if not answered:
            raise ApiDown(self.address)
        records = _records_of(raw)
        with self._lock:
            self._kept, self._kept_at = records, asked_at
        return copy.deepcopy(records)

    def ready(self) -> Readiness:
        """The API's readiness, from ``GET /ready``.

        ``ready`` for 200 with the status ``ready``; ``not_ready`` for 503 with the status
        ``not_ready``; ``down``, with no checks, for anything else, a timeout too. Only the API's
        four checks are kept, and a check's word that is not ``ok`` or ``failed`` reads ``unknown``.
        """
        try:
            with self._http.stream("GET", READY_PATH) as response:
                status = response.status_code
                raw = _capped(response, MAX_EVENT_BYTES)
        except _HTTPX_ERRORS:
            return Readiness("down", {})
        body = _json_object(raw) if raw is not None else None
        state = body.get("status") if body is not None else None
        if body is None or not (
            (status == 200 and state == "ready") or (status == 503 and state == "not_ready")
        ):
            return Readiness("down", {})
        checks = body.get("checks")
        if not isinstance(checks, dict):
            checks = {}
        return Readiness(state, {name: _word(checks[name]) for name in CHECKS if name in checks})

    def close(self) -> None:
        """Close the client's connections."""
        self._http.close()


def _lines(chunks: Iterable[bytes], read_s: float) -> Iterator[str]:
    """The lines of a stream's bytes, broken at CR LF, LF or CR only, as the format says.

    httpx's ``iter_lines`` also breaks lines at U+0085, U+2028 and U+2029, which JSON written
    without ASCII escapes holds raw, and it keeps a line in memory without a bound. Here a line
    that grows over ``MAX_EVENT_BYTES``, or that is not UTF-8, raises ``StreamEnded("unreadable")``
    at once. Bytes that bring no whole line for ``read_s`` seconds raise ``StreamEnded("silent")``:
    httpx's read timeout covers a stream that sends no byte at all. The time is the real one, as
    the socket's is, and the reader's own time between two lines does not count.
    """
    pending = bytearray()
    after_cr = False
    waiting_since = time.monotonic()
    for chunk in chunks:
        if not chunk:
            continue
        if after_cr and chunk.startswith(b"\n"):
            chunk = chunk[1:]  # the LF of a CR LF that the chunks cut apart
        for piece in chunk.splitlines(keepends=True):
            if piece.endswith(b"\r\n"):
                body, ended = piece[:-2], True
            elif piece.endswith((b"\n", b"\r")):
                body, ended = piece[:-1], True
            else:
                body, ended = piece, False
            if len(pending) + len(body) > MAX_EVENT_BYTES:
                raise StreamEnded("unreadable")
            pending += body
            if ended:
                line = _utf8(pending)
                pending.clear()
                if line is None:
                    raise StreamEnded("unreadable")
                yield line
                waiting_since = time.monotonic()
        after_cr = chunk.endswith(b"\r")
        if time.monotonic() - waiting_since > read_s:
            raise StreamEnded("silent")


def _refusal(response: httpx.Response) -> SessionBusy | ApiRefused:
    """The exception for a status that is not 200. Only a 422's body is read, and only its start."""
    if response.status_code == 409:
        return SessionBusy()
    if response.status_code == 422:
        try:
            raw = _capped(response, _DETAIL_BYTES)
        except _HTTPX_ERRORS:
            raw = None
        body = _json_object(raw) if raw is not None else None
        if body is not None and body.get("detail") == BODY_DETAIL:
            return ApiRefused(422, BODY_DETAIL)
    return ApiRefused(response.status_code)


def _capped(response: httpx.Response, limit: int) -> bytes | None:
    """The reply's body, or None as soon as it passes ``limit`` bytes; no more of it is read."""
    body = bytearray()
    for chunk in response.iter_bytes():
        body += chunk
        if len(body) > limit:
            return None
    return bytes(body)


def _records_of(raw: bytes | None) -> list[dict[str, Any]]:
    body = _json_object(raw) if raw is not None else None
    if body is None or body.get("synthetic") is not True:
        return []
    records = body.get("records")
    if isinstance(records, list) and all(isinstance(record, dict) for record in records):
        return records
    return []


def _word(value: object) -> str:
    return value if isinstance(value, str) and value in _CHECK_WORDS else "unknown"


def _without_ending(line: str) -> str:
    if line.endswith("\n"):
        line = line[:-1]
    if line.endswith("\r"):
        line = line[:-1]
    return line


def _utf8(data: bytes | bytearray) -> str | None:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _json_object(text: str | bytes) -> dict[str, Any] | None:
    """The JSON object that ``text`` holds, or None: for no JSON, or for JSON of another type."""
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None
