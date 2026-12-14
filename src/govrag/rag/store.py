"""Exact search over the corpus index in PostgreSQL with pgvector (D4-11, D4-12; D-04, DATA-03).

``PgVectorStore.search`` orders the current chunks of one index by pgvector's cosine distance
``<=>`` to the query and returns the k nearest, with their citation tags (RAG-02). There is no
approximate index on the vector column (migration 0001), so the order is exact. The statement
computes the similarity, ``1 - distance``; no vector is ever read back from the database. Equal
distances come back by source id, then by position.

An index is found by all eight values of its identity (``IndexIdentity.as_row()``), so a search
never reads the vectors of another model, back end, provider, size, pipeline or chunking rule.
``open`` checks the schema version first (``require_current``, which names ``govrag db migrate``)
and stops with ``IndexMissing``, which names ``govrag ingest``, when the index is not there: a
missing index is an error, never an empty result.

``index_record`` reads what the database records of the index for ``govrag rag measure`` (plan
04-07): the chunks of its current page versions, the corpus hash of its last completed run, and
the distinct models its runs reported. A run writes its pages one transaction each, so a run that
failed may have left vectors behind: the models of every run count, whatever its status.

The statements are constants; every value goes as a parameter. The table names carry no schema:
they are read in the schema the connection selects (``db.connect``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from govrag.ingestion.identity import IndexIdentity
from govrag.migrations import require_current
from govrag.rag.schemas import Candidate

# The column vectors.embedding of migration 0001 is vector(1024).
DIMENSIONS = 1024
HEADING_SEPARATOR = " > "

FIND_INDEX = """
SELECT id FROM vector_indexes
WHERE embed_model = %s AND embed_backend = %s AND served_by = %s AND embed_dim = %s
  AND pipeline_version = %s AND chunk_max_words = %s AND chunk_heading_break_words = %s
  AND chunk_min_words = %s
"""

SEARCH = """
SELECT p.source_id, c.chunk_id, p.title, c.address, c.part_title, c.heading_path, c.text,
       1 - (v.embedding <=> %(query)s) AS similarity
FROM chunks c
JOIN page_versions p ON p.id = c.page_version_id
JOIN vectors v ON v.index_id = c.index_id AND v.embed_sha256 = c.embed_sha256
WHERE c.index_id = %(index_id)s AND p.status = 'current'
ORDER BY v.embedding <=> %(query)s, p.source_id, c.position
LIMIT %(k)s
"""

# SEARCH with one line more: the pages of the listed source ids only.
SEARCH_IN_SOURCES = """
SELECT p.source_id, c.chunk_id, p.title, c.address, c.part_title, c.heading_path, c.text,
       1 - (v.embedding <=> %(query)s) AS similarity
FROM chunks c
JOIN page_versions p ON p.id = c.page_version_id
JOIN vectors v ON v.index_id = c.index_id AND v.embed_sha256 = c.embed_sha256
WHERE c.index_id = %(index_id)s AND p.status = 'current'
AND p.source_id = ANY(%(source_ids)s)
ORDER BY v.embedding <=> %(query)s, p.source_id, c.position
LIMIT %(k)s
"""

COUNT_CHUNKS = """
SELECT count(*)
FROM chunks c
JOIN page_versions p ON p.id = c.page_version_id
WHERE c.index_id = %(index_id)s AND p.status = 'current'
"""

LAST_CORPUS_HASH = """
SELECT corpus_hash FROM ingest_runs
WHERE index_id = %(index_id)s AND status = 'completed'
ORDER BY id DESC
LIMIT 1
"""

REPORTED_MODELS = """
SELECT DISTINCT reported_model FROM ingest_runs
WHERE index_id = %(index_id)s AND reported_model IS NOT NULL
ORDER BY reported_model
"""


class IndexMissing(Exception):
    """The schema holds no index of the configured identity: ``govrag ingest`` builds it."""


@dataclass(frozen=True)
class IndexRecord:
    """What the database records of one index (plan 04-07).

    ``chunks``: the chunks of its current page versions; ``corpus_hash``: that of its last
    completed run, ``None`` before one; ``reported_models``: the distinct models its runs
    reported, by name, empty when no run reported one.
    """

    index_id: int
    chunks: int
    corpus_hash: str | None
    reported_models: tuple[str, ...]


def find_index(conn: psycopg.Connection, identity: IndexIdentity) -> int | None:
    """The id of the index of ``identity`` in the selected schema, or ``None``."""
    row = conn.execute(FIND_INDEX, identity.as_row()).fetchone()
    return None if row is None else row[0]


def _query_vector(vector: Sequence[float]) -> Vector:
    values = list(vector)
    if len(values) != DIMENSIONS:
        raise ValueError(
            f"the query vector has {len(values)} numbers; the index holds vectors of {DIMENSIONS}"
        )
    if not all(
        isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
        for value in values
    ):
        raise ValueError("the query vector must hold finite numbers only")
    if not any(values):
        raise ValueError("the query vector is all zeros: it has no direction to compare")
    return Vector([float(value) for value in values])


def _check_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a whole number of at least 1")


def _source_ids(source_ids: Sequence[str]) -> list[str]:
    ids = [] if isinstance(source_ids, str) else list(source_ids)
    if not ids or not all(isinstance(item, str) and item.strip() for item in ids):
        raise ValueError("source_ids must be None or a non-empty list of source ids")
    return ids


def _candidate(row: tuple) -> Candidate:
    """A row of the search statement as a ``Candidate``: ``part`` is the part title, ``heading``
    the heading path joined by `` > ``, and ``similarity`` a Python float."""
    source_id, chunk_id, title, address, part_title, heading_path, text, similarity = row
    return Candidate(
        similarity=float(similarity),
        source_id=source_id,
        chunk_id=chunk_id,
        title=title,
        address=address,
        part=part_title,
        heading=HEADING_SEPARATOR.join(heading_path),
        text=text,
    )


class PgVectorStore:
    """The exact search over one index of the selected schema."""

    def __init__(self, conn: psycopg.Connection, *, index_id: int) -> None:
        register_vector(conn)
        self._conn = conn
        self._index_id = index_id

    @classmethod
    def open(
        cls, conn: psycopg.Connection, identity: IndexIdentity, *, schema: str
    ) -> PgVectorStore:
        """The store of the index of ``identity`` in ``schema``, which the connection selects.

        ``SchemaBehind`` (or another ``MigrationError``) when the schema is not current;
        ``IndexMissing`` when it holds no index of ``identity``.
        """
        require_current(conn, schema=schema)
        index_id = find_index(conn, identity)
        if index_id is None:
            raise IndexMissing(
                f"no index for {identity.describe()} in schema {schema} - run govrag ingest"
            )
        return cls(conn, index_id=index_id)

    @property
    def index_id(self) -> int:
        return self._index_id

    def search(
        self, vector: Sequence[float], *, k: int, source_ids: Sequence[str] | None = None
    ) -> list[Candidate]:
        """The ``k`` nearest current chunks, closest first; with ``source_ids``, of those pages.

        The query is checked before any statement is sent: 1024 finite numbers, not all zero;
        ``k`` a whole number of at least 1; ``source_ids`` ``None`` or a non-empty list. Otherwise
        ``ValueError``.
        """
        query = _query_vector(vector)
        _check_k(k)
        if source_ids is None:
            statement = SEARCH
            params: dict[str, object] = {"query": query, "index_id": self._index_id, "k": k}
        else:
            statement = SEARCH_IN_SOURCES
            params = {
                "query": query,
                "index_id": self._index_id,
                "source_ids": _source_ids(source_ids),
                "k": k,
            }
        rows = self._conn.execute(statement, params).fetchall()
        return [_candidate(row) for row in rows]

    def count_chunks(self) -> int:
        """The number of chunks of the current page versions of this index."""
        return self._conn.execute(COUNT_CHUNKS, {"index_id": self._index_id}).fetchone()[0]

    def index_record(self) -> IndexRecord:
        """The chunks, the corpus hash of the last completed run and the reported models."""
        params = {"index_id": self._index_id}
        last = self._conn.execute(LAST_CORPUS_HASH, params).fetchone()
        models = self._conn.execute(REPORTED_MODELS, params).fetchall()
        return IndexRecord(
            index_id=self._index_id,
            chunks=self.count_chunks(),
            corpus_hash=None if last is None else last[0],
            reported_models=tuple(model for (model,) in models),
        )
