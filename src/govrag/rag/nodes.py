"""The three steps of the RAG subgraph as plain functions: embed the query, search, select (D4-14).

``RagNodes`` holds what the steps need, and all of it is passed in: an embedder (anything with
``embed_query``), a store (anything with ``search``), the selection settings, the telemetry, and
a function that names the model the embedder's last reply reported. So the steps are tested alone,
with designed vectors and an in-memory store, and plan 04-08 makes these three methods the nodes
of the subgraph. Each step reads the state and returns only its own keys; ``run`` applies the
three in order, without LangGraph. The steps know nothing of what the caller does with the
passages, and write no text anywhere.

Telemetry (D4-17): each step has its own span, ``rag.embed_query``, ``rag.search`` and
``rag.select``, under the caller's span, so the time of embedding and of the database search can
be told apart (spec section 5). The spans carry the model, the counts and the outcome, and each
kept passage gives one event ``rag.passage`` with its source and chunk ids. Never the query, a
passage text or a similarity value; a value read from the store or from a reply goes through
``telemetry.label``. Without a ``telemetry`` argument the steps run on telemetry that sends
nothing.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from govrag.config import Settings
from govrag.rag import selection
from govrag.rag.schemas import Candidate, RagOutput, RagState, check_input
from govrag.telemetry import Telemetry, disabled, label

# The bounds of the settings GOVRAG_RAG_TOP_K and GOVRAG_RAG_MIN_SIMILARITY (govrag.config).
TOP_K_MAX = 50
SIMILARITY_BOUNDS = (-1.0, 1.0)


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class Store(Protocol):
    def search(
        self, vector: Sequence[float], *, k: int, source_ids: Sequence[str] | None = None
    ) -> list[Candidate]: ...


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class RagSettings:
    """The selection settings (D4-15): the k nearest, at most n kept, and the similarity floor.

    The numbers are checked by the rules of the settings they come from: ``top_k`` 1 to 50,
    ``max_passages`` at least 1 and at most ``top_k``, ``min_similarity`` -1 to 1. The default
    floor is 0: a ``RagSettings`` applies no other floor unless one is given.
    """

    top_k: int = 8
    max_passages: int = 5
    min_similarity: float = 0.0

    def __post_init__(self) -> None:
        if not (_whole(self.top_k) and 1 <= self.top_k <= TOP_K_MAX):
            raise ValueError(f"top_k must be a whole number from 1 to {TOP_K_MAX}")
        if not (_whole(self.max_passages) and 1 <= self.max_passages <= self.top_k):
            raise ValueError("max_passages must be a whole number from 1 to top_k")
        low, high = SIMILARITY_BOUNDS
        floor = self.min_similarity
        if not (
            isinstance(floor, int | float)
            and not isinstance(floor, bool)
            and math.isfinite(floor)
            and low <= floor <= high
        ):
            raise ValueError("min_similarity must be a number from -1 to 1")

    @classmethod
    def from_settings(cls, settings: Settings) -> RagSettings:
        """``rag_top_k``, ``rag_max_passages`` and ``rag_min_similarity`` of the settings."""
        return cls(
            top_k=settings.rag_top_k,
            max_passages=settings.rag_max_passages,
            min_similarity=settings.rag_min_similarity,
        )


class RagNodes:
    """The three steps over a passed-in embedder and store.

    ``reported_model``, when given, returns the model name that the embedder's last reply
    reported, or ``None``; the span ``rag.embed_query`` carries it through ``telemetry.label``.
    """

    def __init__(
        self,
        *,
        embedder: Embedder,
        store: Store,
        settings: RagSettings = RagSettings(),
        telemetry: Telemetry | None = None,
        reported_model: Callable[[], str | None] | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._settings = settings
        self._telemetry = disabled("rag") if telemetry is None else telemetry
        self._reported_model = reported_model

    def embed_query(self, state: RagState) -> dict[str, Any]:
        """The query's vector: ``{"query_vector": [...]}``. The input is checked first."""
        query, _ = check_input(state)
        with self._telemetry.span("rag.embed_query") as span:
            vector = list(self._embedder.embed_query(query))
            if self._reported_model is not None:
                model = self._reported_model()
                if isinstance(model, str):
                    span.set(model=label(model))
        return {"query_vector": vector}

    def search(self, state: RagState) -> dict[str, Any]:
        """The ``top_k`` nearest chunks, limited to the context's source ids if it lists any:
        ``{"candidates": [...]}``."""
        _, source_ids = check_input(state)
        with self._telemetry.span("rag.search") as span:
            candidates = self._store.search(
                state["query_vector"], k=self._settings.top_k, source_ids=source_ids
            )
            span.set(count=len(candidates))
        return {"candidates": list(candidates)}

    def select(self, state: RagState) -> dict[str, Any]:
        """The rule of D4-15 on the candidates: ``{"passages", "status", "message"}``."""
        with self._telemetry.span("rag.select") as span:
            passages = selection.select(
                state["candidates"],
                min_similarity=self._settings.min_similarity,
                max_passages=self._settings.max_passages,
            )
            status, message = selection.result_of(passages)
            span.set(count=len(passages), outcome=status)
            for passage in passages:
                self._telemetry.event(
                    "rag.passage",
                    source_id=label(passage["source_id"]),
                    chunk_id=label(passage["chunk_id"]),
                )
        return {"passages": passages, "status": status, "message": message}

    def run(self, rag_input: Mapping[str, Any]) -> RagOutput:
        """The three steps in order on one growing state, without LangGraph.

        The output holds the passages, the status and the message, and the context unchanged when
        the input had one; never the working values ``query_vector`` and ``candidates``.
        """
        query, _ = check_input(rag_input)
        state: RagState = {"query": query}
        if "context" in rag_input:
            state["context"] = rag_input["context"]
        for step in (self.embed_query, self.search, self.select):
            state.update(step(state))
        output: RagOutput = {
            "passages": state["passages"],
            "status": state["status"],
            "message": state["message"],
        }
        if "context" in rag_input:
            output["context"] = rag_input["context"]
        return output
