"""The guarded writer and the ingest job (plan 04-06, Task 2; criterion 1, D4-10, D4-11, D4-13,
D4-26, D4-29).

Tests 16 to 37 are marked ``docker``. Each migrates a throwaway schema ``govrag_test_<8 hex>``,
runs the job against the test embedder on 127.0.0.1 (tests/embedding_helpers.py) and drops the
schema again (D4-13): nothing is written to ``public`` and no paid model is called:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_ingest_job.py

The tests named ``test_note_…`` answer the notes of earlier plans: a reply that the client refuses
(plan 04-05), and the cases a fingerprint test must cover (plan 04-03).
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import psycopg
import pytest

import db_helpers
from corpus_helpers import (
    SHARED_BLOCK,
    SHARED_BLOCK_CORPUS,
    SMALL_CORPUS,
    FixturePage,
    body_reply,
    with_changed_line,
    with_new_page,
    without_page,
    without_shared_block,
    words,
    write_corpus,
)
from embedding_helpers import (
    OTHER_MODEL,
    TEST_MODEL,
    EmbedderServer,
    bag_vector,
    serving_embedder,
)
from govrag.config import Settings, load_settings
from govrag.corpus.snapshot import SnapshotError, load_snapshot
from govrag.dummy import create_app as create_stand_in
from govrag.guard import STAND_IN_FINGERPRINT, STAND_IN_MODEL, StandInError
from govrag.ingestion import plan as plan_module
from govrag.ingestion.chunking import ChunkingRule
from govrag.ingestion.identity import identity_from
from govrag.ingestion.job import IngestBusy, IngestReport, run_ingest
from govrag.ingestion.origins import MixedModels, ReplyOrigin
from govrag.ingestion.payload import build_payload, diff_pages, texts_to_embed
from govrag.ingestion.plan import CorpusPlan, PlanError, build_corpus_plan
from govrag.ingestion.writer import write_run
from govrag.llm.cost import CostMeter
from govrag.llm.embeddings import EmbeddingDimensionError, EmbeddingError, build_embeddings
from govrag.migrations import SchemaBehind, migrate
from govrag.net import serve_in_thread
from govrag.rag.store import PgVectorStore

pytestmark = [pytest.mark.docker, pytest.mark.usefixtures("services_up")]

TABLES = ("vector_indexes", "ingest_runs", "page_versions", "chunks", "vectors")
EMPTY = dict.fromkeys(TABLES, 0)
SENTINEL = "numbatword"  # a made-up word put into a page's text; no telemetry may carry it
REFUSED = "the ingest run: this output carries the stand-in marker and is never written as a result"

RUNS = """
SELECT id, index_id, status, started_at, finished_at, corpus_hash, reported_model,
       embedding_calls, pages_added, pages_changed, pages_retired, pages_unchanged, chunks_added,
       vectors_added, duplicates_skipped, report
FROM ingest_runs ORDER BY id
"""
INDEX_ROWS = """
SELECT embed_model, embed_backend, served_by, embed_dim, pipeline_version, chunk_max_words,
       chunk_heading_break_words, chunk_min_words
FROM vector_indexes ORDER BY id
"""
VERSIONS = """
SELECT id, index_id, source_id, fingerprint, file_sha256, title, address, publishing_office,
       licence, topics, date_fetched, status, created_run_id, closed_run_id, closed_at
FROM page_versions ORDER BY id
"""
STORED_CHUNKS = """
SELECT p.source_id, c.position, c.chunk_id, c.text, c.words, c.address, c.part_title,
       c.heading_path, c.embed_sha256
FROM chunks c JOIN page_versions p ON p.id = c.page_version_id
WHERE p.status = 'current'
ORDER BY p.source_id, c.position
"""
CURRENT_SET = """
SELECT p.source_id, c.position, c.chunk_id, c.embed_sha256
FROM chunks c JOIN page_versions p ON p.id = c.page_version_id
WHERE p.status = 'current'
"""
STORED_VECTORS = "SELECT embed_sha256, embedding::real[] FROM vectors ORDER BY embed_sha256"
CHUNKS_OF_VERSION = "SELECT count(*) FROM chunks WHERE page_version_id = %s"
INDEX_ONE_ROWS = """
SELECT 'version', p.id::text, p.source_id, p.status, p.fingerprint FROM page_versions p
WHERE p.index_id = %(index_id)s
UNION ALL
SELECT 'chunk', c.page_version_id::text, c.chunk_id, c.embed_sha256, c.text FROM chunks c
WHERE c.index_id = %(index_id)s
UNION ALL
SELECT 'vector', v.embed_sha256, v.created_run_id::text, '', '' FROM vectors v
WHERE v.index_id = %(index_id)s
ORDER BY 1, 2, 3
"""
TRY_LOCK = "SELECT pg_try_advisory_lock(%s)"
UNLOCK = "SELECT pg_advisory_unlock(%s)"


# --- fixtures and helpers -------------------------------------------------------------------------


@pytest.fixture
def conn(scratch_conn: psycopg.Connection, scratch_schema: str) -> psycopg.Connection:
    """The scratch connection, its schema migrated."""
    migrate(scratch_conn, schema=scratch_schema)
    return scratch_conn


@pytest.fixture
def ingest(
    conn: psycopg.Connection, ingest_settings: Settings, corpus_dir: Path
) -> Callable[..., IngestReport]:
    """Run the job with a client built anew for the run."""

    def _ingest(
        settings: Settings | None = None,
        *,
        corpus: Path | None = None,
        lines: list[str] | None = None,
        telemetry: Any = None,
    ) -> IngestReport:
        settings = ingest_settings if settings is None else settings
        return run_ingest(
            conn,
            settings,
            embedder=build_embeddings(settings),
            corpus_dir=corpus_dir if corpus is None else corpus,
            telemetry=telemetry,
            say=None if lines is None else lines.append,
        )

    return _ingest


def counts(conn: psycopg.Connection, schema: str) -> dict[str, int]:
    found = db_helpers.table_counts(conn, schema)
    return {table: found[table] for table in TABLES}


def rows(conn: psycopg.Connection, statement: str, params: Any = None) -> list[dict[str, Any]]:
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cursor:
        return cursor.execute(statement, params).fetchall()


def current_set(conn: psycopg.Connection) -> set[tuple[str, int, str, str]]:
    return set(conn.execute(CURRENT_SET).fetchall())


def plan_of(corpus: Path, settings: Settings) -> CorpusPlan:
    return build_corpus_plan(load_snapshot(corpus), ChunkingRule.from_settings(settings))


def kept_chunks(plan: CorpusPlan) -> int:
    return sum(len(page.chunks) for page in plan.pages)


def lock_key(schema: str) -> int:
    """The key of the ingest lock, by the plan's formula; computed here, not imported."""
    digest = hashlib.sha256(f"govrag ingest {schema}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def fresh_current_set(
    held_secret: Callable[[str], str], settings: Settings, corpus: Path
) -> set[tuple[str, int, str, str]]:
    """The current chunks of a fresh run on ``corpus`` in a second throwaway schema."""
    password = held_secret("POSTGRES_PASSWORD")
    with (
        db_helpers.scratch_schema(password) as other,
        db_helpers.connect(password, schema=other) as other_conn,
    ):
        migrate(other_conn, schema=other)
        fresh = settings.model_copy(update={"db_schema": other})
        run_ingest(other_conn, fresh, embedder=build_embeddings(fresh), corpus_dir=corpus)
        return current_set(other_conn)


def payload_of_a_run(settings: Settings, corpus: Path) -> dict[str, Any]:
    """The payload of a first run of the test embedder, built without a model call."""
    plan = plan_of(corpus, settings)
    diff = diff_pages(plan, {})
    texts = texts_to_embed(diff, set())
    return build_payload(
        identity=identity_from(settings),
        plan=plan,
        diff=diff,
        stored={},
        vectors={embed_sha256: bag_vector(text) for embed_sha256, text in texts},
        origins=[ReplyOrigin(TEST_MODEL, None, 1)],
        provider=None,
        started_at=datetime.now(UTC).isoformat(),
    )


def reloaded(monkeypatch: pytest.MonkeyPatch, **values: str) -> Settings:
    """The settings after ``values`` were set in the test process."""
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return load_settings()


# --- tests 16 to 21: the first run, and a second run that adds nothing ---------------------------


def test_16_the_first_run_fills_one_index(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    corpus_dir: Path,
) -> None:
    report = ingest()
    kept = kept_chunks(plan_of(corpus_dir, ingest_settings))
    assert kept == 8
    assert counts(conn, scratch_schema) == {
        "vector_indexes": 1,
        "ingest_runs": 1,
        "page_versions": 3,
        "chunks": kept,
        "vectors": kept,
    }
    assert report.index_created is True
    assert (report.pages_added, report.chunks_added, report.vectors_added) == (3, kept, kept)
    assert (report.chunks_kept, report.texts_embedded, report.duplicates_skipped) == (kept, kept, 0)
    run = rows(conn, RUNS)[0]
    assert (run["pages_added"], run["chunks_added"], run["vectors_added"]) == (3, kept, kept)
    assert (run["id"], run["index_id"]) == (report.run_id, report.index_id)


def test_17_the_run_row_records_what_the_replies_reported(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
) -> None:
    # Three texts per request, so that the run needs more than one request.
    report = ingest(ingest_settings.model_copy(update={"embed_batch_max_texts": 3}))
    assert embedder_server.requests == [3, 3, 2]
    requests = len(embedder_server.requests)
    [run] = rows(conn, RUNS)
    assert run["status"] == "completed"
    assert run["finished_at"] is not None
    assert run["corpus_hash"] == load_snapshot(corpus_dir).corpus_hash == report.corpus_hash
    assert run["reported_model"] == TEST_MODEL == report.reported_model
    assert run["embedding_calls"] == requests == report.embedding_calls
    assert set(run["report"]) == {
        "reported",
        "provider",
        "duplicates",
        "duplicate_shifts",
        "chunks_cut",
        "chunk_sizes",
    }
    assert run["report"]["reported"] == [
        {"model": TEST_MODEL, "system_fingerprint": None, "calls": requests}
    ]
    assert run["report"]["duplicates"] == []
    assert run["report"]["duplicate_shifts"] == []
    assert run["report"]["chunks_cut"] == 8
    assert run["report"]["chunk_sizes"]["count"] == 8


def test_18_the_index_row_holds_the_eight_values_of_the_identity(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    embedder_server: EmbedderServer,
) -> None:
    ingest()
    port = urlsplit(embedder_server.url).port
    assert conn.execute(INDEX_ROWS).fetchall() == [identity_from(ingest_settings).as_row()]
    assert conn.execute(INDEX_ROWS).fetchone()[:4] == (
        TEST_MODEL,
        "openai-compatible",
        f"127.0.0.1:{port}",
        1024,
    )


def test_19_what_is_stored_equals_the_plan(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    corpus_dir: Path,
) -> None:
    ingest()
    plan = plan_of(corpus_dir, ingest_settings)
    versions = rows(conn, VERSIONS)
    assert [version["source_id"] for version in versions] == ["p01", "p02", "p03"]
    for version, page in zip(versions, plan.pages, strict=True):
        entry = page.entry
        assert version["status"] == "current"
        assert (version["closed_run_id"], version["closed_at"]) == (None, None)
        assert (
            version["title"],
            version["address"],
            version["publishing_office"],
            version["licence"],
            version["topics"],
            version["date_fetched"],
            version["file_sha256"],
            version["fingerprint"],
        ) == (
            entry.title,
            entry.address,
            entry.publishing_office,
            entry.licence,
            list(page.topics),
            entry.date_fetched,
            entry.sha256,
            page.fingerprint,
        )
    assert conn.execute(STORED_CHUNKS).fetchall() == [
        (
            page.entry.source_id,
            chunk.position,
            chunk.chunk_id,
            chunk.text,
            chunk.words,
            chunk.address,
            chunk.part_title,
            list(chunk.heading_path),
            chunk.embed_sha256,
        )
        for page in plan.pages
        for chunk in page.chunks
    ]
    # A guide: the page version holds the guide's title, a chunk its part's address and title.
    guide = plan.pages[0]
    assert versions[0]["title"] == "Made-up guide"
    assert {(chunk.address, chunk.part_title) for chunk in guide.chunks} == {
        (guide.entry.address, "Made-up overview"),
        (guide.entry.address + "/made-up-details", "Made-up details"),
    }
    texts = {
        chunk.embed_sha256: chunk.embedding_text for page in plan.pages for chunk in page.chunks
    }
    stored = conn.execute(STORED_VECTORS).fetchall()
    assert sorted(embed_sha256 for embed_sha256, _ in stored) == sorted(texts)
    for embed_sha256, embedding in stored:
        expected = bag_vector(texts[embed_sha256])
        assert max(abs(a - b) for a, b in zip(embedding, expected, strict=True)) <= 1e-6


def test_20_the_second_run_adds_nothing_and_calls_no_model(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest: Callable[..., IngestReport],
    embedder_server: EmbedderServer,
) -> None:
    ingest()
    before = counts(conn, scratch_schema)
    requests = list(embedder_server.requests)
    report = ingest()
    after = counts(conn, scratch_schema)
    assert {table: after[table] for table in TABLES if table != "ingest_runs"} == {
        table: before[table] for table in TABLES if table != "ingest_runs"
    }
    assert after["ingest_runs"] == 2
    second = rows(conn, RUNS)[1]
    for name in (
        "pages_added",
        "pages_changed",
        "pages_retired",
        "chunks_added",
        "vectors_added",
        "embedding_calls",
    ):
        assert second[name] == 0, name
    assert second["pages_unchanged"] == 3
    assert second["reported_model"] is None
    assert second["status"] == "completed"
    assert second["report"]["reported"] == []
    assert embedder_server.requests == requests
    assert (report.texts_embedded, report.embedding_calls, report.index_created) == (0, 0, False)


def test_21_a_query_time_setting_is_not_part_of_the_identity(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest: Callable[..., IngestReport],
    embedder_server: EmbedderServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingest()
    before = counts(conn, scratch_schema)
    requests = list(embedder_server.requests)
    report = ingest(reloaded(monkeypatch, GOVRAG_RAG_TOP_K="20"))
    after = counts(conn, scratch_schema)
    assert after == before | {"ingest_runs": 2}
    assert (report.pages_unchanged, report.vectors_added) == (3, 0)
    assert embedder_server.requests == requests


# --- tests 22 to 25: a changed, a new and a retired page ------------------------------------------


def test_22_a_changed_page_gets_a_new_version_and_keeps_the_earlier_one(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
) -> None:
    ingest()
    earlier = plan_of(corpus_dir, ingest_settings)
    requests = len(embedder_server.requests)
    write_corpus(corpus_dir, with_changed_line(SMALL_CORPUS, "p02"))
    later = plan_of(corpus_dir, ingest_settings)
    known = {chunk.embed_sha256 for page in earlier.pages for chunk in page.chunks}
    new_texts = [chunk for chunk in later.pages[1].chunks if chunk.embed_sha256 not in known]
    assert len(new_texts) == 1  # the changed line is in the page's first chunk only
    report = ingest()
    assert (report.pages_changed, report.pages_unchanged, report.pages_added) == (1, 2, 0)
    versions = rows(conn, VERSIONS)
    p02 = [version for version in versions if version["source_id"] == "p02"]
    assert [version["status"] for version in p02] == ["superseded", "current"]
    assert p02[0]["closed_run_id"] == report.run_id
    assert p02[0]["closed_at"] is not None
    assert p02[1]["created_run_id"] == report.run_id
    assert conn.execute(CHUNKS_OF_VERSION, (p02[0]["id"],)).fetchone()[0] == 2
    assert Counter(version["source_id"] for version in versions) == {"p01": 1, "p02": 2, "p03": 1}
    assert sum(embedder_server.requests[requests:]) == len(new_texts)
    assert rows(conn, RUNS)[1]["pages_changed"] == 1


def test_23_a_new_page_is_added_and_only_its_texts_are_embedded(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
) -> None:
    ingest()
    requests = len(embedder_server.requests)
    write_corpus(corpus_dir, with_new_page(SMALL_CORPUS))
    new_page = plan_of(corpus_dir, ingest_settings).pages[3]
    assert new_page.entry.source_id == "p04"
    assert len(new_page.chunks) == 2
    report = ingest()
    assert (report.pages_added, report.pages_changed, report.pages_unchanged) == (1, 0, 3)
    assert sum(embedder_server.requests[requests:]) == len(new_page.chunks)
    assert report.vectors_added == len(new_page.chunks)
    assert [version["source_id"] for version in rows(conn, VERSIONS)] == [
        "p01",
        "p02",
        "p03",
        "p04",
    ]


def test_24_a_page_that_left_the_corpus_is_retired_and_nothing_is_deleted(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest: Callable[..., IngestReport],
    embedder_server: EmbedderServer,
    corpus_dir: Path,
) -> None:
    ingest()
    before = counts(conn, scratch_schema)
    requests = list(embedder_server.requests)
    write_corpus(corpus_dir, without_page(SMALL_CORPUS, "p03"))
    lines: list[str] = []
    report = ingest(lines=lines)
    assert (report.pages_retired, report.pages_unchanged) == (1, 2)
    # A run that only retires adds nothing: its sixth line says so, its fourth names the page.
    assert lines[3] == "pages: to add 0, changed 0, to retire 1, unchanged 2"
    assert lines[5] == f"written: run {report.run_id}; nothing added"
    after = counts(conn, scratch_schema)
    assert after == before | {"ingest_runs": 2}
    p03 = [version for version in rows(conn, VERSIONS) if version["source_id"] == "p03"]
    assert [version["status"] for version in p03] == ["retired"]
    assert p03[0]["closed_run_id"] == report.run_id
    assert p03[0]["closed_at"] is not None
    assert conn.execute(CHUNKS_OF_VERSION, (p03[0]["id"],)).fetchone()[0] == 1
    assert rows(conn, RUNS)[1]["pages_retired"] == 1
    assert embedder_server.requests == requests


def test_25_search_reads_the_current_versions_only(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    corpus_dir: Path,
) -> None:
    ingest()
    write_corpus(corpus_dir, with_changed_line(SMALL_CORPUS, "p02"))
    ingest()
    current = kept_chunks(plan_of(corpus_dir, ingest_settings))
    assert counts(conn, scratch_schema)["chunks"] == current + 2  # the earlier p02 version's
    store = PgVectorStore.open(conn, identity_from(ingest_settings), schema=scratch_schema)
    assert store.count_chunks() == current == len(current_set(conn))


# --- tests 26 and 27: duplicates across pages ----------------------------------------------------


def test_26_a_shared_block_is_stored_once_on_the_first_page(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "shared"
    write_corpus(corpus, SHARED_BLOCK_CORPUS)
    plan = plan_of(corpus, ingest_settings)
    report = ingest(corpus=corpus)
    [duplicate] = plan.duplicates
    block = plan.pages[0].chunks[1]
    assert duplicate.repeats == block.chunk_id
    stored = current_set(conn)
    assert ("p01", 1, block.chunk_id, block.embed_sha256) in stored
    assert [item for item in stored if item[0] == "p02"] != []
    assert {item[1] for item in stored if item[0] == "p02"} == {0, 2}
    assert report.duplicates_skipped == 1
    run = rows(conn, RUNS)[0]
    assert run["duplicates_skipped"] == 1
    assert run["report"]["duplicates"] == [
        {
            "source_id": "p02",
            "position": 1,
            "chunk_id": duplicate.chunk_id,
            "repeats": block.chunk_id,
        }
    ]
    assert run["report"]["duplicate_shifts"] == []


def test_27_the_shift_of_a_duplicate_is_named_and_the_index_equals_a_fresh_one(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    embedder_server: EmbedderServer,
    held_secret: Callable[[str], str],
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "shared"
    write_corpus(corpus, SHARED_BLOCK_CORPUS)
    shared = plan_of(corpus, ingest_settings)
    ingest(corpus=corpus)

    write_corpus(corpus, without_shared_block(SHARED_BLOCK_CORPUS, "p01"))
    lost = plan_of(corpus, ingest_settings)
    copy = lost.pages[1].chunks[1]
    assert lost.pages[1].entry.sha256 == shared.pages[1].entry.sha256  # page 2's file is the same
    report = ingest(corpus=corpus)
    assert (report.pages_changed, report.pages_unchanged) == (2, 0)
    second = rows(conn, RUNS)[1]
    assert second["report"]["duplicate_shifts"] == [
        {"source_id": "p02", "now_kept": [copy.chunk_id], "now_skipped": []}
    ]
    assert current_set(conn) == fresh_current_set(held_secret, ingest_settings, corpus)

    write_corpus(corpus, SHARED_BLOCK_CORPUS)
    requests = list(embedder_server.requests)
    report = ingest(corpus=corpus)
    assert (report.pages_changed, report.texts_embedded) == (2, 0)
    third = rows(conn, RUNS)[2]
    assert third["report"]["duplicate_shifts"] == [
        {
            "source_id": "p02",
            "now_kept": [],
            "now_skipped": [
                {"chunk_id": copy.chunk_id, "repeats": shared.pages[0].chunks[1].chunk_id}
            ],
        }
    ]
    assert embedder_server.requests == requests  # every vector was in the index already
    assert third["embedding_calls"] == 0
    versions = Counter(version["source_id"] for version in rows(conn, VERSIONS))
    assert versions == {"p01": 3, "p02": 3}


def test_27_a_page_whose_only_block_is_a_skipped_copy_keeps_its_version_and_its_shift(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    tmp_path: Path,
) -> None:
    # Page 2 holds the shared block alone: behind page 1 it keeps no chunk, yet its version is
    # current. When page 1 loses the block, page 2's file is the same and it keeps its copy now;
    # the stored state of a version without chunks must be read for that shift (D4-26).
    first, _ = SHARED_BLOCK_CORPUS
    only = FixturePage.of(
        2, body_reply("/made-up-block-only-page", "Made-up block only page", SHARED_BLOCK)
    )
    corpus = tmp_path / "block-only"
    write_corpus(corpus, (first, only))
    assert plan_of(corpus, ingest_settings).pages[1].chunks == ()
    ingest(corpus=corpus)
    versions = rows(conn, VERSIONS)
    assert [(version["source_id"], version["status"]) for version in versions] == [
        ("p01", "current"),
        ("p02", "current"),
    ]
    assert conn.execute(CHUNKS_OF_VERSION, (versions[1]["id"],)).fetchone()[0] == 0

    write_corpus(corpus, (*without_shared_block((first,), "p01"), only))
    copy = plan_of(corpus, ingest_settings).pages[1].chunks[0]
    report = ingest(corpus=corpus)
    assert report.pages_changed == 2
    assert rows(conn, RUNS)[1]["report"]["duplicate_shifts"] == [
        {"source_id": "p02", "now_kept": [copy.chunk_id], "now_skipped": []}
    ]


# --- test 28: another chunking number is another index -------------------------------------------


def test_28_another_chunking_number_writes_into_a_second_index(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = ingest()
    before = conn.execute(INDEX_ONE_ROWS, {"index_id": first.index_id}).fetchall()
    second = ingest(reloaded(monkeypatch, GOVRAG_CHUNK_MAX_WORDS="200"))
    assert second.index_id != first.index_id
    assert second.index_created is True
    assert [row[5] for row in conn.execute(INDEX_ROWS).fetchall()] == [250, 200]
    assert conn.execute(INDEX_ONE_ROWS, {"index_id": first.index_id}).fetchall() == before


# --- tests 29 to 31: the guard and the reported model ---------------------------------------------


@pytest.mark.parametrize("backend", ["stand-in", "openai-compatible"])
def test_29_the_stand_in_on_the_real_path_writes_nothing(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest_settings: Settings,
    corpus_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    with serve_in_thread(create_stand_in()) as url:
        # The configured model keeps its default name: only the replies show the stand-in (D4-21).
        monkeypatch.delenv("GOVRAG_EMBED_MODEL")
        settings = reloaded(
            monkeypatch, GOVRAG_EMBED_BACKEND=backend, GOVRAG_EMBED_BASE_URL=f"{url}/v1"
        )
        assert settings.embed_model != STAND_IN_MODEL
        embedder = build_embeddings(settings)
        with pytest.raises(StandInError) as caught:
            run_ingest(conn, settings, embedder=embedder, corpus_dir=corpus_dir)
    assert str(caught.value) == REFUSED
    assert counts(conn, scratch_schema) == EMPTY
    assert embedder.reported_calls == Counter({(STAND_IN_MODEL, STAND_IN_FINGERPRINT): 1})


@pytest.mark.parametrize(
    "mark",
    ["a-model", "a-fingerprint", "a-chunk-text"],
)
def test_30_a_marked_payload_is_never_written(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest_settings: Settings,
    corpus_dir: Path,
    mark: str,
) -> None:
    payload = payload_of_a_run(ingest_settings, corpus_dir)
    if mark == "a-model":
        payload["run"]["report"]["reported"][0]["model"] = STAND_IN_MODEL
    elif mark == "a-fingerprint":
        payload["run"]["report"]["reported"][0]["system_fingerprint"] = STAND_IN_FINGERPRINT
    else:
        payload["pages"][1]["chunks"][0]["text"] += f" {STAND_IN_FINGERPRINT}"
    with pytest.raises(StandInError) as caught:
        write_run(conn, payload)
    assert str(caught.value) == REFUSED
    assert counts(conn, scratch_schema) == EMPTY


def test_30_a_payload_the_guard_cannot_read_is_treated_as_marked(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest_settings: Settings,
    corpus_dir: Path,
) -> None:
    payload = payload_of_a_run(ingest_settings, corpus_dir)
    payload["run"]["report"]["duplicates"] = (item for item in ())
    with pytest.raises(TypeError):
        write_run(conn, payload)
    assert counts(conn, scratch_schema) == EMPTY


def test_31_replies_that_name_two_models_write_nothing(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest_settings: Settings,
    corpus_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with serving_embedder(models=(TEST_MODEL, OTHER_MODEL)) as server:
        settings = reloaded(
            monkeypatch, GOVRAG_EMBED_BASE_URL=server.url, GOVRAG_EMBED_BATCH_MAX_TEXTS="3"
        )
        with pytest.raises(MixedModels) as caught:
            run_ingest(conn, settings, embedder=build_embeddings(settings), corpus_dir=corpus_dir)
    assert str(caught.value) == (
        "the embedding replies report more than one model "
        "(govrag-test-embedder, govrag-test-other); nothing was written"
    )
    assert server.requests == [3, 3, 2]
    assert counts(conn, scratch_schema) == EMPTY


# --- tests 32 to 35: what stops a run -------------------------------------------------------------


def test_32_a_schema_behind_stops_the_run_before_a_request(
    scratch_conn: psycopg.Connection,
    scratch_schema: str,
    ingest_settings: Settings,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
) -> None:
    with pytest.raises(SchemaBehind) as caught:
        run_ingest(
            scratch_conn,
            ingest_settings,
            embedder=build_embeddings(ingest_settings),
            corpus_dir=corpus_dir,
        )
    assert str(caught.value) == (
        f"the database schema {scratch_schema} is at version 0 and this code needs 1"
        " - run govrag db migrate"
    )
    assert embedder_server.requests == []


def test_33_a_broken_snapshot_stops_the_run_before_a_request(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest: Callable[..., IngestReport],
    embedder_server: EmbedderServer,
    corpus_dir: Path,
) -> None:
    page_file = sorted((corpus_dir / "pages").glob("*.md"))[1]
    page_file.write_text(page_file.read_text(encoding="utf-8") + "A made-up line.\n", "utf-8")
    with pytest.raises(SnapshotError, match="^the snapshot in "):
        ingest()
    assert embedder_server.requests == []
    assert counts(conn, scratch_schema) == EMPTY


def test_34_a_failure_between_pages_keeps_the_pages_before_it_and_marks_the_run_failed(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    held_secret: Callable[[str], str],
    corpus_dir: Path,
) -> None:
    payload = payload_of_a_run(ingest_settings, corpus_dir)
    missing = payload["pages"][1]["chunks"][1]["embed_sha256"]
    payload["vectors"] = [item for item in payload["vectors"] if item["embed_sha256"] != missing]
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        write_run(conn, payload)
    first = payload["pages"][0]
    versions = rows(conn, VERSIONS)
    assert [(version["source_id"], version["status"]) for version in versions] == [
        ("p01", "current")
    ]
    assert conn.execute(CHUNKS_OF_VERSION, (versions[0]["id"],)).fetchone()[0] == len(
        first["chunks"]
    )
    assert counts(conn, scratch_schema) == {
        "vector_indexes": 1,
        "ingest_runs": 1,
        "page_versions": 1,
        "chunks": len(first["chunks"]),
        "vectors": len(first["chunks"]),
    }
    [run] = rows(conn, RUNS)
    assert run["status"] == "failed"
    assert run["finished_at"] is not None

    report = ingest()
    assert (report.pages_added, report.pages_unchanged) == (2, 1)
    assert report.texts_embedded == 3  # the chunks of p02 and p03; p01's vectors are stored
    assert current_set(conn) == fresh_current_set(held_secret, ingest_settings, corpus_dir)


def test_35_a_second_run_at_once_finds_the_lock_and_writes_nothing(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest: Callable[..., IngestReport],
    embedder_server: EmbedderServer,
    held_secret: Callable[[str], str],
) -> None:
    key = lock_key(scratch_schema)
    with db_helpers.connect(held_secret("POSTGRES_PASSWORD")) as other:
        assert other.execute(TRY_LOCK, (key,)).fetchone()[0] is True
        with pytest.raises(IngestBusy) as caught:
            ingest()
        assert str(caught.value) == f"another ingest is running on schema {scratch_schema}"
        assert counts(conn, scratch_schema) == EMPTY
        assert embedder_server.requests == []
        assert other.execute(UNLOCK, (key,)).fetchone()[0] is True
        report = ingest()
        assert report.pages_added == 3
        # The run released its lock: another session can take it now.
        assert other.execute(TRY_LOCK, (key,)).fetchone()[0] is True
        assert other.execute(UNLOCK, (key,)).fetchone()[0] is True


# --- tests 36 and 37: the lines and the telemetry -------------------------------------------------


def test_36_the_six_lines_of_a_first_and_a_second_run(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    ingest_settings: Settings,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
) -> None:
    port = urlsplit(embedder_server.url).port
    corpus_hash = load_snapshot(corpus_dir).corpus_hash
    first: list[str] = []
    report = ingest(lines=first)
    patterns = [
        rf"snapshot: 3 pages verified, corpus hash {corpus_hash[:12]}…",
        rf"index: govrag-test-embedder via openai-compatible/127\.0\.0\.1:{port}, 1024 numbers, "
        r"pipeline 1, chunking 250/100/40 \(new\)",
        r"chunks: cut 8, kept 8, duplicates skipped 0; words minimum 54, median 102, "
        r"maximum 134; under 40 words: 0",
        r"pages: to add 3, changed 0, to retire 0, unchanged 0",
        r"embedding: 8 texts in 1 request; model reported govrag-test-embedder",
        rf"written: run {report.run_id}; page versions 3, chunks 8, vectors 8",
    ]
    assert len(first) == 6
    for line, pattern in zip(first, patterns, strict=True):
        assert re.fullmatch(pattern, line), line
    second: list[str] = []
    again = ingest(lines=second)
    assert len(second) == 6
    assert second[1].endswith(f"(id {report.index_id})")
    assert second[3] == "pages: to add 0, changed 0, to retire 0, unchanged 3"
    assert second[4] == "embedding: nothing to embed, no model call"
    assert second[5] == f"written: run {again.run_id}; nothing added"
    assert again.run_id == 2
    # More than one request: the plural.
    third: list[str] = []
    write_corpus(corpus_dir, with_changed_line(SMALL_CORPUS, "p01"))
    ingest(ingest_settings.model_copy(update={"embed_batch_max_texts": 1}), lines=third)
    assert third[4] == "embedding: 1 text in 1 request; model reported govrag-test-embedder"
    assert third[5] == "written: run 3; page versions 1, chunks 5, vectors 1"


def test_37_telemetry_holds_the_three_spans_and_one_event_per_page_and_no_text(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    corpus_dir: Path,
    otel_memory: Any,
) -> None:
    write_corpus(corpus_dir, with_changed_line(SMALL_CORPUS, "p02", word=SENTINEL))
    ingest(telemetry=otel_memory.telemetry)
    write_corpus(corpus_dir, without_page(SMALL_CORPUS, "p03"))  # p02 changes back, p03 leaves
    ingest(telemetry=otel_memory.telemetry)
    spans = [span for span in otel_memory.finished_spans() if span.name.startswith("ingest.")]
    assert [span.name for span in spans] == ["ingest.plan", "ingest.embed", "ingest.write"] * 2
    embed, write = spans[1], spans[2]
    assert (embed.attributes["count"], embed.attributes["model"]) == (8, TEST_MODEL)
    assert write.attributes["count"] == 3
    assert spans[4].attributes["count"] == 1  # the second run embeds the first chunk of p02 anew
    events = [
        (record.attributes["source_id"], record.attributes["outcome"], record.attributes["count"])
        for record in otel_memory.finished_logs()
        if record.body == "ingest.page"
    ]
    assert events == [
        ("p01", "added", 5),
        ("p02", "added", 2),
        ("p03", "added", 1),
        ("p02", "changed", 2),
        ("p03", "retired", 0),
    ]
    assert SENTINEL not in otel_memory.exported_text()


# --- the notes of plans 04-05 and 04-03 -----------------------------------------------------------


def test_note_04_05_a_marked_reply_the_client_refuses_still_meets_the_guard(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest_settings: Settings,
    corpus_dir: Path,
) -> None:
    # The client keeps what a reply reported before it checks the reply (plan 04-05). A reply
    # that names the stand-in and then fails the check of its size ends the embed step; the job
    # gives the guard what the run's replies reported before it lets the error go. The run
    # writes no row; the refused call stays in the client's record and in the meter.
    settings = ingest_settings.model_copy(update={"embed_dim": 512})
    meter = CostMeter()
    with serving_embedder(models=(STAND_IN_MODEL,)) as server:
        settings = settings.model_copy(update={"embed_base_url": server.url})
        embedder = build_embeddings(settings, meter=meter)
        with pytest.raises(StandInError) as caught:
            run_ingest(conn, settings, embedder=embedder, corpus_dir=corpus_dir)
    assert str(caught.value) == REFUSED
    assert isinstance(caught.value.__context__, EmbeddingDimensionError)
    assert server.requests == [8]
    assert embedder.reported_calls == Counter({(STAND_IN_MODEL, None): 1})
    assert (meter.calls, meter.calls_without_cost) == (1, 1)
    assert counts(conn, scratch_schema) == EMPTY


def test_note_04_05_an_unmarked_reply_the_client_refuses_leaves_as_its_own_error(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest_settings: Settings,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
) -> None:
    settings = ingest_settings.model_copy(update={"embed_dim": 512})
    embedder = build_embeddings(settings)
    with pytest.raises(EmbeddingError) as caught:
        run_ingest(conn, settings, embedder=embedder, corpus_dir=corpus_dir)
    assert type(caught.value) is EmbeddingDimensionError
    assert str(caught.value) == "vector 0 has 1024 numbers; expected 512"
    assert embedder.reported_calls == Counter({(TEST_MODEL, None): 1})
    assert counts(conn, scratch_schema) == EMPTY


def test_note_04_03_a_collision_on_a_skipped_copy_stops_the_run_before_a_request(
    conn: psycopg.Connection,
    scratch_schema: str,
    ingest: Callable[..., IngestReport],
    embedder_server: EmbedderServer,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Page 2's second chunk repeats page 1's only chunk, so it is skipped; under ids whose first
    # 12 hex digits are 0 its id collides with page 2's first chunk (the pattern of test 35 in
    # tests/ingestion/test_corpus_plan.py).
    corpus = tmp_path / "collision"
    write_corpus(
        corpus,
        (
            FixturePage.of(
                1, body_reply("/made-up-block-page", "Made-up block page", SHARED_BLOCK)
            ),
            FixturePage.of(
                2,
                body_reply(
                    "/made-up-second-holder",
                    "Made-up second holder",
                    f"<p>{words(120, 'holder-2-1')}.</p>{SHARED_BLOCK}",
                ),
            ),
        ),
    )
    real = plan_module._sha256
    monkeypatch.setattr(plan_module, "_sha256", lambda text: "0" * 12 + real(text)[12:])
    with pytest.raises(PlanError) as caught:
        ingest(corpus=corpus)
    assert str(caught.value) == (
        "p02: the chunks at positions 0 and 1 have different texts and the same chunk id "
        "p02-000000000000"
    )
    assert embedder_server.requests == []
    assert counts(conn, scratch_schema) == EMPTY


def test_note_04_03_a_new_date_alone_gives_new_versions_without_a_model_call(
    conn: psycopg.Connection,
    ingest: Callable[..., IngestReport],
    embedder_server: EmbedderServer,
    tmp_path: Path,
) -> None:
    ingest()
    requests = list(embedder_server.requests)
    later = tmp_path / "later"
    write_corpus(later, SMALL_CORPUS, today="2026-12-13")
    lines: list[str] = []
    report = ingest(corpus=later, lines=lines)
    assert (report.pages_changed, report.texts_embedded, report.vectors_added) == (3, 0, 0)
    assert report.chunks_added == 8
    assert embedder_server.requests == requests
    assert rows(conn, RUNS)[1]["report"]["duplicate_shifts"] == []
    assert {version["date_fetched"] for version in rows(conn, VERSIONS)} == {
        "2026-12-12",
        "2026-12-13",
    }
    assert lines[4] == "embedding: nothing to embed, no model call"
    assert lines[5] == f"written: run {report.run_id}; page versions 3, chunks 8, vectors 0"
