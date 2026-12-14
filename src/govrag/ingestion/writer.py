"""The guarded writer of an ingest run (plan 04-06; D4-09, D4-10, D4-13, D4-26).

``write_run(conn, payload)`` writes the payload of ``govrag.ingestion.payload.build_payload``:
1. the guard reads the whole payload first (D4-13): stand-in output is never written;
2. one transaction: the index row unless it exists, and the run row, status ``running``;
3. one transaction per page: its current version marked ``superseded``, the vectors its chunks
   name, its new version as ``current`` and its chunks. A failure undoes that page as a whole;
4. one transaction: the current version of each retired source marked ``retired``;
5. the run row ``completed``, with its counts;
6. when a step after 2 fails, the run row is marked ``failed`` before the error goes on.
Nothing is ever removed: an earlier version stays, marked ``superseded`` or ``retired``.

The reads of a run: ``current_versions`` (the fingerprint of each current page),
``current_chunks`` (each current page's file checksum and chunk ids, for the duplicate shifts of
D4-26) and ``known_vectors`` (the hashes the index holds). Each is empty when there is no index.

Every statement is a constant and every value a parameter. The table names carry no schema: they
are written in the schema the connection selects (``db.connect``). Transactions are
``conn.transaction()`` blocks on the autocommit connection.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from govrag.guard import refuse_stand_in_output
from govrag.ingestion.identity import IndexIdentity
from govrag.rag.store import find_index

CURRENT_VERSIONS = """
SELECT source_id, fingerprint FROM page_versions
WHERE index_id = %(index_id)s AND status = 'current'
"""

# A current version that keeps no chunk (its only block is a skipped copy) still comes back.
CURRENT_CHUNKS = """
SELECT p.source_id, p.file_sha256, c.chunk_id
FROM page_versions p LEFT JOIN chunks c ON c.page_version_id = p.id
WHERE p.index_id = %(index_id)s AND p.status = 'current'
"""

KNOWN_VECTORS = "SELECT embed_sha256 FROM vectors WHERE index_id = %(index_id)s"

INSERT_INDEX = """
INSERT INTO vector_indexes (embed_model, embed_backend, served_by, embed_dim, pipeline_version,
                            chunk_max_words, chunk_heading_break_words, chunk_min_words)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT ON CONSTRAINT vector_indexes_identity DO NOTHING
"""

INSERT_RUN = """
INSERT INTO ingest_runs (index_id, status, started_at, corpus_hash, reported_model,
                         embedding_calls, report)
VALUES (%(index_id)s, 'running', %(started_at)s, %(corpus_hash)s, %(reported_model)s,
        %(embedding_calls)s, %(report)s)
RETURNING id
"""

SUPERSEDE_VERSION = """
UPDATE page_versions SET status = 'superseded', closed_run_id = %(run_id)s, closed_at = now()
WHERE index_id = %(index_id)s AND source_id = %(source_id)s AND status = 'current'
"""

INSERT_VECTOR = """
INSERT INTO vectors (index_id, embed_sha256, embedding, created_run_id)
VALUES (%(index_id)s, %(embed_sha256)s, %(embedding)s, %(run_id)s)
ON CONFLICT DO NOTHING
"""

INSERT_VERSION = """
INSERT INTO page_versions (index_id, source_id, fingerprint, file_sha256, title, address,
                           publishing_office, licence, topics, date_fetched, status,
                           created_run_id)
VALUES (%(index_id)s, %(source_id)s, %(fingerprint)s, %(file_sha256)s, %(title)s, %(address)s,
        %(publishing_office)s, %(licence)s, %(topics)s, %(date_fetched)s, 'current', %(run_id)s)
RETURNING id
"""

INSERT_CHUNK = """
INSERT INTO chunks (page_version_id, position, index_id, chunk_id, embed_sha256, text, words,
                    part_title, address, heading_path)
VALUES (%(page_version_id)s, %(position)s, %(index_id)s, %(chunk_id)s, %(embed_sha256)s,
        %(text)s, %(words)s, %(part_title)s, %(address)s, %(heading_path)s)
"""

RETIRE_VERSION = """
UPDATE page_versions SET status = 'retired', closed_run_id = %(run_id)s, closed_at = now()
WHERE index_id = %(index_id)s AND source_id = %(source_id)s AND status = 'current'
"""

COMPLETE_RUN = """
UPDATE ingest_runs
SET status = 'completed', finished_at = now(), embedding_calls = %(embedding_calls)s,
    pages_added = %(pages_added)s, pages_changed = %(pages_changed)s,
    pages_retired = %(pages_retired)s, pages_unchanged = %(pages_unchanged)s,
    chunks_added = %(chunks_added)s, vectors_added = %(vectors_added)s,
    duplicates_skipped = %(duplicates_skipped)s
WHERE id = %(run_id)s
"""

FAIL_RUN = "UPDATE ingest_runs SET status = 'failed', finished_at = now() WHERE id = %(run_id)s"


@dataclass(frozen=True)
class RunWritten:
    """The run row and the index a run wrote to; ``index_created`` when this run made it."""

    run_id: int
    index_id: int
    index_created: bool


def current_versions(conn: psycopg.Connection, index_id: int | None) -> dict[str, str]:
    """The fingerprint of each source's current version in the index; ``{}`` without one."""
    if index_id is None:
        return {}
    return dict(conn.execute(CURRENT_VERSIONS, {"index_id": index_id}).fetchall())


def current_chunks(
    conn: psycopg.Connection, index_id: int | None
) -> dict[str, tuple[str, frozenset[str]]]:
    """Each current version's file checksum and the ids of its chunks (D4-26)."""
    if index_id is None:
        return {}
    files: dict[str, str] = {}
    ids: dict[str, set[str]] = {}
    for source_id, file_sha256, chunk_id in conn.execute(
        CURRENT_CHUNKS, {"index_id": index_id}
    ).fetchall():
        files[source_id] = file_sha256
        held = ids.setdefault(source_id, set())
        if chunk_id is not None:
            held.add(chunk_id)
    return {source_id: (files[source_id], frozenset(ids[source_id])) for source_id in files}


def known_vectors(conn: psycopg.Connection, index_id: int | None) -> set[str]:
    """The embedding hashes whose vector the index holds; empty without an index."""
    if index_id is None:
        return set()
    return {row[0] for row in conn.execute(KNOWN_VECTORS, {"index_id": index_id}).fetchall()}


def write_run(conn: psycopg.Connection, payload: Mapping[str, Any]) -> RunWritten:
    """Write one run's payload, after the guard read all of it (D4-13)."""
    refuse_stand_in_output(payload, what="the ingest run")
    register_vector(conn)
    identity = IndexIdentity(**payload["identity"])
    run = payload["run"]
    with conn.transaction():
        created = conn.execute(INSERT_INDEX, identity.as_row()).rowcount == 1
        index_id = find_index(conn, identity)
        if index_id is None:
            raise RuntimeError("the index row was neither written nor found")
        run_id = conn.execute(
            INSERT_RUN,
            {
                "index_id": index_id,
                "started_at": datetime.fromisoformat(run["started_at"]),
                "corpus_hash": run["corpus_hash"],
                "reported_model": run["reported_model"],
                "embedding_calls": run["embedding_calls"],
                "report": Jsonb(run["report"]),
            },
        ).fetchone()[0]
    try:
        _write_pages(conn, payload, index_id=index_id, run_id=run_id)
        with conn.transaction():
            for source_id in payload["retired"]:
                conn.execute(
                    RETIRE_VERSION,
                    {"run_id": run_id, "index_id": index_id, "source_id": source_id},
                )
        conn.execute(COMPLETE_RUN, {"run_id": run_id} | _counts(run))
    except BaseException:
        # The failed page's transaction is undone by now; this mark stands on its own.
        with contextlib.suppress(Exception):
            conn.execute(FAIL_RUN, {"run_id": run_id})
        raise
    return RunWritten(run_id=run_id, index_id=index_id, index_created=created)


def _write_pages(
    conn: psycopg.Connection, payload: Mapping[str, Any], *, index_id: int, run_id: int
) -> None:
    vectors = {item["embed_sha256"]: item["embedding"] for item in payload["vectors"]}
    for page in payload["pages"]:
        with conn.transaction():
            conn.execute(
                SUPERSEDE_VERSION,
                {"run_id": run_id, "index_id": index_id, "source_id": page["source_id"]},
            )
            named = dict.fromkeys(chunk["embed_sha256"] for chunk in page["chunks"])
            for embed_sha256 in named:
                if embed_sha256 in vectors:
                    conn.execute(
                        INSERT_VECTOR,
                        {
                            "index_id": index_id,
                            "embed_sha256": embed_sha256,
                            "embedding": Vector(vectors[embed_sha256]),
                            "run_id": run_id,
                        },
                    )
            version_id = conn.execute(
                INSERT_VERSION,
                {
                    "index_id": index_id,
                    "source_id": page["source_id"],
                    "fingerprint": page["fingerprint"],
                    "file_sha256": page["file_sha256"],
                    "title": page["title"],
                    "address": page["address"],
                    "publishing_office": page["publishing_office"],
                    "licence": page["licence"],
                    "topics": list(page["topics"]),
                    "date_fetched": page["date_fetched"],
                    "run_id": run_id,
                },
            ).fetchone()[0]
            for chunk in page["chunks"]:
                conn.execute(
                    INSERT_CHUNK,
                    {
                        "page_version_id": version_id,
                        "position": chunk["position"],
                        "index_id": index_id,
                        "chunk_id": chunk["chunk_id"],
                        "embed_sha256": chunk["embed_sha256"],
                        "text": chunk["text"],
                        "words": chunk["words"],
                        "part_title": chunk["part_title"],
                        "address": chunk["address"],
                        "heading_path": list(chunk["heading_path"]),
                    },
                )


def _counts(run: Mapping[str, Any]) -> dict[str, int]:
    names = (
        "embedding_calls",
        "pages_added",
        "pages_changed",
        "pages_retired",
        "pages_unchanged",
        "chunks_added",
        "vectors_added",
        "duplicates_skipped",
    )
    return {name: run[name] for name in names}
