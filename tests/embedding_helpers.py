"""The deterministic test embedder of plan 04-06: for tests only (D4-13).

- ``bag_vector(text)``: 1,024 numbers of unit length. Each lower-cased word, a run of letters or
  digits, adds 1 to the cell ``int(sha256(word)) % 1024``, so texts that share words are close. A
  text without letters or digits gives the first axis.
- ``EmbedderServer`` answers ``POST /v1/embeddings`` in the OpenAI shape with ``bag_vector`` of
  each input. Each reply names a model from ``models`` in turn, and the last one repeats. It sends
  no system fingerprint and no cost. It keeps only the number of inputs of each request
  (``requests``), never a request body. It also answers ``GET /v1/models`` with the list of its
  model names, as the readiness check of the API asks (plan 05-06); that request is not counted
  in ``requests``, which counts embedding requests only.
- ``serving_embedder(models)`` serves one on 127.0.0.1 through ``govrag.net.serve_in_thread``;
  its ``url`` is the base URL a client takes (``http://127.0.0.1:<port>/v1``).

The model name carries no stand-in marker on purpose, so that its vectors pass the guard
(``govrag.guard``) and a writer's test can succeed. Its vectors are written to throwaway schemas
only (``govrag_test_…``), never to the development index (D4-13). Nothing in ``src/`` imports
this file.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from govrag.net import serve_in_thread

TEST_MODEL = "govrag-test-embedder"
# A second name, for a run whose replies report two models.
OTHER_MODEL = "govrag-test-other"
DIM = 1024
# A word: a run of letters or digits (``\w`` without the underscore).
_WORD = re.compile(r"[^\W_]+")


def bag_vector(text: str) -> list[float]:
    """The test embedder's vector of ``text``: word counts in 1,024 cells, at unit length."""
    cells = [0.0] * DIM
    for word in _WORD.findall(text.lower()):
        digest = hashlib.sha256(word.encode("utf-8")).digest()
        cells[int.from_bytes(digest, "big") % DIM] += 1.0
    norm = math.sqrt(sum(value * value for value in cells))
    if norm == 0.0:
        cells[0] = 1.0
        return cells
    return [value / norm for value in cells]


class EmbedderServer:
    """The test embedder as an OpenAI-compatible app; serve ``create_app()`` on 127.0.0.1."""

    def __init__(self, models: Sequence[str] = (TEST_MODEL,)) -> None:
        if not models:
            raise ValueError("an embedder server needs at least one model name")
        self.url = ""
        self.requests: list[int] = []  # the number of inputs of each request, in order
        self.models: list[str] = list(models)  # the model each reply reports, in turn
        self._lock = threading.Lock()

    def create_app(self) -> FastAPI:
        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

        @app.get("/v1/models")
        async def models() -> dict:
            names = list(dict.fromkeys(self.models))
            data = [
                {"id": name, "object": "model", "created": 0, "owned_by": "govrag-tests"}
                for name in names
            ]
            return {"object": "list", "data": data}

        @app.post("/v1/embeddings")
        async def embeddings(request: Request) -> JSONResponse:
            try:
                body = json.loads(await request.body())
            except (ValueError, UnicodeDecodeError):
                body = None
            texts = body.get("input") if isinstance(body, dict) else None
            if isinstance(texts, str):
                texts = [texts]
            if not (isinstance(texts, list) and texts and all(isinstance(t, str) for t in texts)):
                error = {
                    "message": "input must be a string or a non-empty list of strings",
                    "type": "invalid_request_error",
                }
                return JSONResponse({"error": error}, status_code=400)
            with self._lock:
                model = self.models[min(len(self.requests), len(self.models) - 1)]
                self.requests.append(len(texts))
            data = [
                {"object": "embedding", "index": index, "embedding": bag_vector(text)}
                for index, text in enumerate(texts)
            ]
            tokens = sum(len(text) for text in texts) // 4 + 1
            return JSONResponse(
                {
                    "object": "list",
                    "model": model,
                    "data": data,
                    "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
                }
            )

        return app


@contextmanager
def serving_embedder(models: Sequence[str] = (TEST_MODEL,)) -> Iterator[EmbedderServer]:
    """An ``EmbedderServer`` served on 127.0.0.1 until the block ends."""
    server = EmbedderServer(models)
    with serve_in_thread(server.create_app()) as url:
        server.url = f"{url}/v1"
        yield server
