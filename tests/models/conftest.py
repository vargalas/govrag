"""The model server look-alike and the made-up key for the model-client tests (plans 02-04, 02-05).

The look-alike is an OpenAI-compatible server. It replays what a hosted server really sent (the
recorded reply, which names a provider and reports a cost), so it carries no stand-in marker. Set
``reports_provider`` and ``reports_cost`` to False for a server that reports neither, as the local
model servers do. Everything here listens on 127.0.0.1. Nothing in ``src/`` imports this file.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[2]
RECORDED_CHAT = ROOT / "tests" / "fixtures" / "model_server" / "chat_reply.json"

SENTINEL_KEY = "test-model-key-SENTINEL-0001"

ROUTES = ("chat", "embeddings")


class FakeModelServer:
    """A look-alike of an OpenAI-compatible server: records every request, replays its replies."""

    def __init__(self) -> None:
        self.base_url = ""
        self.requests: list[dict[str, Any]] = []
        self.chat_reply: dict[str, Any] = json.loads(RECORDED_CHAT.read_text(encoding="utf-8"))
        self.embed_dim = 1024
        self.embed_reverse = False
        self.embed_provider = "DeepInfra"
        # The model name every embeddings reply reports.
        self.embed_model = "BAAI/bge-m3"
        self.embedding_replies: list[dict[str, Any]] = []
        # A hosted server names its provider and reports a cost; a local one does neither.
        self.reports_provider = True
        self.reports_cost = True
        self._failures: dict[str, list[int]] = {route: [] for route in ROUTES}
        self._lock = threading.Lock()

    # --- what tests use ---------------------------------------------------------------------

    def fail_next(self, route: str, statuses: Sequence[int]) -> None:
        """The next requests on ``route`` get these HTTP statuses first, in order."""
        if route not in ROUTES:
            raise ValueError(f"unknown route {route!r}; one of {ROUTES}")
        with self._lock:
            self._failures[route].extend(statuses)

    def vector_for(self, text: str) -> list[float]:
        """The unit vector the embeddings route returns for ``text``."""
        rng = random.Random(hashlib.sha256(text.encode("utf-8")).digest())
        values = [rng.uniform(-1.0, 1.0) for _ in range(self.embed_dim)]
        norm = math.sqrt(sum(value * value for value in values))
        return [value / norm for value in values]

    def requests_to(self, route_path: str) -> list[dict[str, Any]]:
        return [request for request in self.requests if request["path"] == route_path]

    # --- the server -------------------------------------------------------------------------

    async def _record(self, request: Request) -> dict[str, Any]:
        raw = await request.body()
        body = json.loads(raw) if raw else None
        with self._lock:
            self.requests.append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "query": dict(request.query_params),
                    "headers": {name.lower(): value for name, value in request.headers.items()},
                    "body": body,
                    # When it arrived, on the clock spans use (the model.call span test).
                    "arrived_ns": time.time_ns(),
                }
            )
        return body if isinstance(body, dict) else {}

    def _failure(self, route: str) -> JSONResponse | None:
        with self._lock:
            if not self._failures[route]:
                return None
            status = self._failures[route].pop(0)
        message = f"made-up failure with HTTP {status}"
        headers = {"retry-after-ms": "10"} if status == 429 else None
        return JSONResponse(
            {"error": {"message": message, "code": status}}, status_code=status, headers=headers
        )

    def _chat_body(self) -> dict[str, Any]:
        body = copy.deepcopy(self.chat_reply)
        if not self.reports_provider:
            body.pop("provider", None)
        if not self.reports_cost:
            body.get("usage", {}).pop("cost", None)
        return body

    def create_app(self) -> FastAPI:
        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

        @app.post("/v1/chat/completions")
        async def chat(request: Request) -> JSONResponse:
            await self._record(request)
            return self._failure("chat") or JSONResponse(self._chat_body())

        @app.post("/v1/embeddings")
        async def embeddings(request: Request) -> JSONResponse:
            body = await self._record(request)
            failure = self._failure("embeddings")
            if failure is not None:
                return failure
            texts = body.get("input")
            if isinstance(texts, str):
                texts = [texts]
            if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                return JSONResponse({"error": {"message": "input", "code": 400}}, 400)
            items = [
                {"object": "embedding", "index": index, "embedding": self.vector_for(text)}
                for index, text in enumerate(texts)
            ]
            if self.embed_reverse:
                items.reverse()
            tokens = math.ceil(sum(len(text) for text in texts) / 4)
            with self._lock:
                number = len(self.embedding_replies) + 1
                usage: dict[str, Any] = {"prompt_tokens": tokens, "total_tokens": tokens}
                reply: dict[str, Any] = {
                    "object": "list",
                    "id": f"emb-{number}",
                    "model": self.embed_model,
                    "data": items,
                    "usage": usage,
                }
                if self.reports_provider:
                    reply["provider"] = self.embed_provider
                if self.reports_cost:
                    usage["cost"] = tokens * 1e-8
                self.embedding_replies.append(reply)
            return JSONResponse(reply)

        return app


def _server_values(base_url: str) -> dict[str, str]:
    return {
        "GOVRAG_PROFILE": "test",
        "GOVRAG_CHAT_BASE_URL": base_url,
        "GOVRAG_EMBED_BASE_URL": base_url,
        "GOVRAG_CHAT_API_KEY": SENTINEL_KEY,
        "GOVRAG_EMBED_API_KEY": SENTINEL_KEY,
    }


@pytest.fixture
def sentinel_key() -> str:
    return SENTINEL_KEY


@pytest.fixture
def fake_server() -> Iterator[FakeModelServer]:
    """A new look-alike for each test, at ``fake.base_url`` (``http://127.0.0.1:<port>/v1``)."""
    from govrag.net import serve_in_thread

    fake = FakeModelServer()
    with serve_in_thread(fake.create_app()) as url:
        fake.base_url = f"{url}/v1"
        yield fake


@pytest.fixture
def server_settings(monkeypatch: pytest.MonkeyPatch, fake_server: FakeModelServer):
    """Settings for the back end ``openai-compatible`` aimed at the look-alike, with the key."""
    from govrag.config import load_settings

    for name, value in _server_values(fake_server.base_url).items():
        monkeypatch.setenv(name, value)
    return load_settings()


@pytest.fixture
def reload_settings(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """Set more variables on top of the current ones and load the settings again."""
    from govrag.config import load_settings

    def _reload(**values: str):
        for name, value in values.items():
            monkeypatch.setenv(name, value)
        return load_settings()

    return _reload


@pytest.fixture
def server_env(base_env: dict[str, str], fake_server: FakeModelServer) -> dict[str, str]:
    """The same values as ``server_settings``, as an environment for a subprocess."""
    return {**base_env, **_server_values(fake_server.base_url)}


@pytest.fixture(scope="module")
def stand_in_url() -> Iterator[str]:
    """The stand-in models at ``http://127.0.0.1:<port>``; a client's base URL adds ``/v1``."""
    from govrag.dummy import create_app
    from govrag.net import serve_in_thread

    with serve_in_thread(create_app()) as url:
        yield url
