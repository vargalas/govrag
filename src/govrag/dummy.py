"""The stand-in models of the tests: an OpenAI-compatible server with marked, deterministic replies.

Every reply names the model ``govrag-dummy`` and the system fingerprint ``dummy-llm``, and every
response carries the header ``x-govrag-stand-in: 1`` (D2-07). Nothing from a request body is
logged (specification lines 370 to 376). Start it with ``govrag dummy serve``, tests only.

A chat request whose ``response_format`` is a JSON schema (``json_schema``) gets one object that
the schema accepts, built by fixed rules (D5-23). Where the schema has an enum, the object holds
its first value: the workflow's schemas put first the value that ends a run without evidence
(plan 05-04 pins that order), so a run on the stand-in ends on the fixed answer.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import random
import struct
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from govrag.guard import STAND_IN_FINGERPRINT, STAND_IN_HEADER, STAND_IN_MODEL
from govrag.telemetry import RequestTelemetry, app_lifespan

if TYPE_CHECKING:
    from govrag.telemetry import Telemetry

EMBED_DIM = 1024
_NOT_A_MODEL = "Stand-in reply (govrag-dummy). Not a model answer."
# How deep a reply format's schema may nest before the stand-in refuses it.
_SCHEMA_DEPTH = 32
_UNREADABLE_SCHEMA = "response_format: the json_schema holds a schema the stand-in cannot read"
# The paths telemetry names; any other path is recorded as "other".
ROUTES = frozenset({"/health", "/v1/models", "/v1/chat/completions", "/v1/embeddings"})


class _MarkEveryResponse:
    """ASGI middleware: the stand-in header on every HTTP response, errors included."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_marked(message: dict) -> None:
            if message["type"] == "http.response.start":
                headers = [*message.get("headers", []), (STAND_IN_HEADER.encode(), b"1")]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_marked)


def create_app(telemetry: Telemetry | None = None) -> FastAPI:
    """The app; with ``telemetry``, every request is recorded and the telemetry stops with it."""
    app = FastAPI(
        title="GovRAG stand-in models (tests only)",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=app_lifespan(telemetry),
    )
    app.add_middleware(_MarkEveryResponse)
    if telemetry is not None:
        app.add_middleware(RequestTelemetry, telemetry=telemetry, routes=ROUTES)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "stand_in": True, "model": STAND_IN_MODEL}

    @app.get("/v1/models")
    async def models() -> dict:
        model = {"id": STAND_IN_MODEL, "object": "model", "created": 0, "owned_by": "govrag-tests"}
        return {"object": "list", "data": [model]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        body = await _json_object(request)
        if body is None:
            return _bad_request("the request body must be a JSON object")
        if body.get("stream"):
            return _bad_request("the stand-in does not stream")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _bad_request("messages must be a non-empty list")
        try:
            return JSONResponse(_chat_reply(body, messages))
        except _RequestProblem as problem:
            return _bad_request(str(problem))

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> JSONResponse:
        body = await _json_object(request)
        if body is None:
            return _bad_request("the request body must be a JSON object")
        texts = body.get("input")
        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            return _bad_request("input must be a string or a non-empty list of strings")
        encoding = body.get("encoding_format") or "float"
        if encoding not in ("float", "base64"):
            return _bad_request("encoding_format must be float or base64")
        data = []
        for index, text in enumerate(texts):
            vector = _vector(text)
            if encoding == "base64":
                packed = struct.pack(f"<{EMBED_DIM}f", *vector)
                embedding: Any = base64.b64encode(packed).decode("ascii")
            else:
                embedding = vector
            data.append({"object": "embedding", "index": index, "embedding": embedding})
        tokens = sum(len(text) for text in texts) // 4 + 1
        return JSONResponse(
            {
                "object": "list",
                "model": STAND_IN_MODEL,
                "system_fingerprint": STAND_IN_FINGERPRINT,
                "data": data,
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            }
        )

    return app


class _RequestProblem(ValueError):
    """A request the stand-in cannot answer; becomes HTTP 400 with a fixed message."""


async def _json_object(request: Request) -> dict | None:
    try:
        body = json.loads(await request.body())
    except (ValueError, UnicodeDecodeError):
        return None
    return body if isinstance(body, dict) else None


def _bad_request(message: str) -> JSONResponse:
    error = {"message": message, "type": "invalid_request_error"}
    return JSONResponse({"error": error}, status_code=400)


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _chat_reply(body: dict, messages: list) -> dict:
    tools = body.get("tools")
    tool_choice = body.get("tool_choice")
    schema = _reply_schema(body.get("response_format"))
    covered = {"messages": messages, "tools": tools, "tool_choice": tool_choice}
    digest = _digest(covered)
    last_role = messages[-1].get("role") if isinstance(messages[-1], dict) else None
    if isinstance(tools, list) and tools and tool_choice != "none" and last_role != "tool":
        name, arguments = _tool_call(tools, tool_choice)
        arguments_text = _canonical(arguments)
        message: dict = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_dummy_{digest[12:20]}",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments_text},
                }
            ],
        }
        finish_reason, completion_chars = "tool_calls", len(arguments_text)
    elif schema is not None:
        # Bound tools win; otherwise a JSON-schema reply format gets a fitting object, and the
        # reply's id covers the reply format too.
        digest = _digest({**covered, "response_format": body["response_format"]})
        content = _canonical(_schema_value(schema))
        message = {"role": "assistant", "content": content}
        finish_reason, completion_chars = "stop", len(content)
    else:
        content = f"{_NOT_A_MODEL} digest={digest[:16]}"
        message = {"role": "assistant", "content": content}
        finish_reason, completion_chars = "stop", len(content)
    prompt_tokens = len(_canonical(messages)) // 4 + 1
    completion_tokens = completion_chars // 4 + 1
    return {
        "id": f"chatcmpl-dummy-{digest[:12]}",
        "object": "chat.completion",
        "created": 0,
        "model": STAND_IN_MODEL,
        "system_fingerprint": STAND_IN_FINGERPRINT,
        "choices": [
            {"index": 0, "message": message, "finish_reason": finish_reason, "logprobs": None}
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _tool_call(tools: list, tool_choice: object) -> tuple[str, dict]:
    functions = [t.get("function") for t in tools if isinstance(t, dict)]
    functions = [f for f in functions if isinstance(f, dict) and isinstance(f.get("name"), str)]
    if not functions:
        raise _RequestProblem("tools must hold functions with names")
    chosen = functions[0]
    if isinstance(tool_choice, dict):
        wanted = (tool_choice.get("function") or {}).get("name")
        matches = [f for f in functions if f["name"] == wanted]
        if not matches:
            raise _RequestProblem("tool_choice names a tool that is not in tools")
        chosen = matches[0]
    schema = chosen.get("parameters") or {}
    properties = schema.get("properties") or {}
    arguments = {
        name: _dummy_value(properties.get(name) or {}) for name in schema.get("required") or []
    }
    return chosen["name"], arguments


def _reply_schema(response_format: object) -> dict | None:
    """The schema of a ``json_schema`` reply format; None without one or for ``text``.

    A reply format the stand-in cannot answer raises ``_RequestProblem``; the message quotes
    nothing of the request.
    """
    if response_format is None:
        return None
    if not isinstance(response_format, dict):
        raise _RequestProblem("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return None
    if kind != "json_schema":
        raise _RequestProblem("response_format must have the type text or json_schema")
    spec = response_format.get("json_schema")
    schema = spec.get("schema") if isinstance(spec, dict) else None
    if not isinstance(schema, dict):
        raise _RequestProblem("response_format: json_schema must hold its schema as an object")
    if schema.get("type") != "object":
        raise _RequestProblem("response_format: the schema must describe an object at its top")
    return schema


def _schema_value(schema: object, depth: int = 0) -> object:
    """A value the schema accepts, by fixed rules (D5-23).

    The first value of an enum; for an object, each key of ``required`` in the order of
    ``properties``, each built by the same rules; ``dummy`` for a string, cut to ``maxLength``
    when that is shorter; 0 for an integer or a number; false for a boolean; an empty list for an
    array.
    """
    if not isinstance(schema, dict) or depth > _SCHEMA_DEPTH:
        raise _RequestProblem(_UNREADABLE_SCHEMA)
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        return enum[0]
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    if kind == "object":
        properties = schema.get("properties") or {}
        required = schema.get("required") or []
        if not (
            isinstance(properties, dict)
            and isinstance(required, list)
            and all(isinstance(name, str) for name in required)
        ):
            raise _RequestProblem(_UNREADABLE_SCHEMA)
        names = [name for name in properties if name in required]
        names += [name for name in required if name not in properties]
        return {name: _schema_value(properties.get(name, {}), depth + 1) for name in names}
    value = _dummy_value(schema)
    limit = schema.get("maxLength")
    if kind == "string" and isinstance(limit, int) and not isinstance(limit, bool) and limit >= 0:
        value = str(value)[:limit]
    return value


def _dummy_value(prop: dict) -> object:
    enum = prop.get("enum")
    if isinstance(enum, list) and enum:
        return enum[0]
    kind = prop.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    return {
        "string": "dummy",
        "integer": 0,
        "number": 0,
        "boolean": False,
        "array": [],
        "object": {},
    }.get(kind, "dummy")


def _vector(text: str) -> list[float]:
    rng = random.Random(int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest(), "big"))
    values = [rng.uniform(-1.0, 1.0) for _ in range(EMBED_DIM)]
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]
