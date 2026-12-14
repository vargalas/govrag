"""Designed vectors, a fake embedder, fake stores and a seeded index for the RAG tests (plan 04-04).

No test of the retrieval core calls a model: every vector is designed here, or drawn in a test from
a seeded ``random.Random``. Every title, address and passage text is invented.

- ``DIM``, ``axis(i)`` and ``blend(i, j)``: unit vectors of 1,024 numbers. Two axes are at right
  angles (similarity 0); ``blend(i, j)`` lies halfway between two axes (similarity 0.7071 to each).
- ``candidate(**changes)``: a ``Candidate`` with invented defaults.
- ``FakeEmbedder(vectors)``: the vector stored for each text; ``calls`` records every call as a
  pair of the method's name and its argument.
- ``FakeStore(candidates)``: its candidates for every search; ``calls`` records every search.
- ``stored(vector, **changes)`` and ``MemoryStore(chunks)``: designed chunks ranked by cosine
  similarity in plain Python, as the search statement of ``govrag.rag.store`` ranks them: closest
  first, then by source id, then by position. ``calls`` records every search.
- ``page(source_id, *chunks, ...)`` and ``seed_index(conn, identity, pages)``: an index written
  straight into the throwaway schema that the connection selects, for the docker tests. Names go
  into SQL through ``psycopg.sql.Identifier`` and values as parameters.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import psycopg
from psycopg import sql

import db_helpers
from govrag.db import cosine_distance
from govrag.ingestion.identity import IndexIdentity
from govrag.ingestion.plan import chunk_id
from govrag.rag.schemas import Candidate

DIM = 1024
HALF = 1.0 / math.sqrt(2.0)

_CANDIDATE_DEFAULTS: dict[str, Any] = {
    "similarity": 0.9,
    "source_id": "p01",
    "chunk_id": "p01-0a1b2c3d4e5f",
    "title": "Made-up page title",
    "address": "https://www.gov.uk/made-up-page",
    "part": "",
    "heading": "",
    "text": "A made-up passage about a made-up form.",
}


def axis(i: int) -> list[float]:
    """The unit vector along axis ``i``."""
    vector = [0.0] * DIM
    vector[i] = 1.0
    return vector


def blend(i: int, j: int) -> list[float]:
    """The unit vector halfway between axes ``i`` and ``j``: similarity 0.7071 to each."""
    vector = [0.0] * DIM
    vector[i] = HALF
    vector[j] = HALF
    return vector


def candidate(**changes: Any) -> Candidate:
    """A ``Candidate`` with invented defaults; ``changes`` replace fields by name."""
    unknown = sorted(set(changes) - set(_CANDIDATE_DEFAULTS))
    if unknown:
        raise TypeError(f"a Candidate has no field {', '.join(unknown)}")
    return Candidate(**{**_CANDIDATE_DEFAULTS, **changes})


def _search_call(
    vector: Sequence[float], k: int, source_ids: Sequence[str] | None
) -> dict[str, Any]:
    return {
        "vector": list(vector),
        "k": k,
        "source_ids": None if source_ids is None else list(source_ids),
    }


class FakeEmbedder:
    """The vector stored for each text; an unknown text raises ``KeyError``."""

    def __init__(self, vectors: Mapping[str, Sequence[float]]) -> None:
        self.vectors = {text: list(vector) for text, vector in vectors.items()}
        self.calls: list[tuple[str, object]] = []

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(("embed_query", text))
        return list(self.vectors[text])

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        texts = list(texts)
        self.calls.append(("embed_documents", tuple(texts)))
        return [list(self.vectors[text]) for text in texts]


class FakeStore:
    """Its candidates, as given and in a fresh copy, for every search."""

    def __init__(self, candidates: Sequence[Mapping[str, Any]]) -> None:
        self.candidates = [dict(item) for item in candidates]
        self.calls: list[dict[str, Any]] = []

    def search(
        self, vector: Sequence[float], *, k: int, source_ids: Sequence[str] | None = None
    ) -> list[Candidate]:
        self.calls.append(_search_call(vector, k, source_ids))
        return [Candidate(**item) for item in self.candidates]


def stored(vector: Sequence[float], *, position: int = 0, **changes: Any) -> dict[str, Any]:
    """One designed chunk for ``MemoryStore``: a candidate's fields without the similarity, its
    position on its page, and its vector."""
    fields = dict(candidate(**changes))
    del fields["similarity"]
    return {**fields, "position": position, "vector": list(vector)}


class MemoryStore:
    """Designed chunks ranked by cosine similarity in plain Python.

    The order is the search statement's: closest first, then by source id, then by position.
    ``source_ids`` keeps the chunks of those pages only, and ``k`` the nearest k.
    """

    def __init__(self, chunks: Sequence[Mapping[str, Any]]) -> None:
        self.chunks = [dict(item) for item in chunks]
        self.calls: list[dict[str, Any]] = []

    def search(
        self, vector: Sequence[float], *, k: int, source_ids: Sequence[str] | None = None
    ) -> list[Candidate]:
        self.calls.append(_search_call(vector, k, source_ids))
        ranked = sorted(
            (
                (cosine_distance(vector, item["vector"]), item["source_id"], item["position"], item)
                for item in self.chunks
                if source_ids is None or item["source_id"] in source_ids
            ),
            key=lambda entry: entry[:3],
        )
        found = []
        for distance, _, _, item in ranked[:k]:
            fields = {name: item[name] for name in _CANDIDATE_DEFAULTS if name != "similarity"}
            found.append(Candidate(similarity=1.0 - distance, **fields))
        return found


# --- the seeded index of the docker tests --------------------------------------------------------

_INSERT_INDEX = sql.SQL(
    "INSERT INTO {} (embed_model, embed_backend, served_by, embed_dim, pipeline_version,"
    " chunk_max_words, chunk_heading_break_words, chunk_min_words)"
    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id"
)
_INSERT_RUN = sql.SQL(
    "INSERT INTO {} (index_id, status, started_at, finished_at, corpus_hash, report)"
    " VALUES (%s, %s, now(), now(), %s, %s) RETURNING id"
)
_INSERT_PAGE = sql.SQL(
    "INSERT INTO {} (index_id, source_id, fingerprint, file_sha256, title, address,"
    " publishing_office, licence, topics, date_fetched, status, created_run_id)"
    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id"
)
_INSERT_VECTOR = sql.SQL(
    "INSERT INTO {} (index_id, embed_sha256, embedding, created_run_id) VALUES (%s, %s, %s, %s)"
)
_INSERT_CHUNK = sql.SQL(
    "INSERT INTO {} (page_version_id, position, index_id, chunk_id, embed_sha256, text, words,"
    " part_title, address, heading_path) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
)


def page(
    source_id: str,
    *chunks: Mapping[str, Any],
    title: str | None = None,
    address: str | None = None,
    status: str = "current",
) -> dict[str, Any]:
    """A page version for ``seed_index``.

    Each chunk needs its ``vector``; its other fields default from the page: ``position`` its place
    in ``chunks``, an invented ``text``, the ``chunk_id`` of that text, the part title ``""``, the
    page's ``address`` and the heading path ``[]``.
    """
    page_address = address or f"https://www.gov.uk/made-up-page-{source_id}"
    filled = []
    for number, given in enumerate(chunks):
        item = dict(given)
        item.setdefault("position", number)
        item.setdefault(
            "text", f"Made-up passage {item['position']} of the made-up page {source_id}."
        )
        item.setdefault("chunk_id", chunk_id(source_id, item["text"]))
        item.setdefault("part_title", "")
        item.setdefault("address", page_address)
        item.setdefault("heading_path", [])
        item["vector"] = list(item["vector"])
        filled.append(item)
    return {
        "source_id": source_id,
        "title": title or f"Made-up page {source_id}",
        "address": page_address,
        "status": status,
        "chunks": filled,
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seed_index(
    conn: psycopg.Connection, identity: IndexIdentity, pages: Sequence[Mapping[str, Any]]
) -> int:
    """Write one index with one completed run, ``pages`` and their chunks and vectors; its id.

    The rows go into ``current_schema()``, which must be a throwaway schema (``govrag_test_…``),
    in one transaction. Each chunk gets a vector row of its own, keyed by its page's place in
    ``pages`` and its position, so two chunks may carry the same vector.
    """
    from pgvector import Vector
    from pgvector.psycopg import register_vector
    from psycopg.types.json import Jsonb

    (schema,) = conn.execute("SELECT current_schema()").fetchone()
    if not (isinstance(schema, str) and schema.startswith(db_helpers.SCRATCH_PREFIX)):
        raise ValueError("seed_index writes into a throwaway schema govrag_test_… only")
    register_vector(conn)

    def table(name: str) -> sql.Identifier:
        return sql.Identifier(schema, name)

    with conn.transaction():
        (index_id,) = conn.execute(
            _INSERT_INDEX.format(table("vector_indexes")), identity.as_row()
        ).fetchone()
        (run_id,) = conn.execute(
            _INSERT_RUN.format(table("ingest_runs")),
            (index_id, "completed", "0" * 64, Jsonb({})),
        ).fetchone()
        for number, item in enumerate(pages):
            source_id = item["source_id"]
            (version_id,) = conn.execute(
                _INSERT_PAGE.format(table("page_versions")),
                (
                    index_id,
                    source_id,
                    _sha256(f"fingerprint {number} {source_id}"),
                    _sha256(f"file {number} {source_id}"),
                    item["title"],
                    item["address"],
                    "Made-up office",
                    "Open Government Licence v3.0",
                    ["made-up-topic"],
                    "2026-12-12T00:00:00Z",
                    item["status"],
                    run_id,
                ),
            ).fetchone()
            for each in item["chunks"]:
                embed_sha256 = _sha256(f"page {number} position {each['position']}")
                conn.execute(
                    _INSERT_VECTOR.format(table("vectors")),
                    (index_id, embed_sha256, Vector(list(each["vector"])), run_id),
                )
                conn.execute(
                    _INSERT_CHUNK.format(table("chunks")),
                    (
                        version_id,
                        each["position"],
                        index_id,
                        each["chunk_id"],
                        embed_sha256,
                        each["text"],
                        len(each["text"].split()),
                        each["part_title"],
                        each["address"],
                        list(each["heading_path"]),
                    ),
                )
    return index_id
