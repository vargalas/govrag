"""``govrag rag measure`` on a throwaway schema (plan 04-07, Task 2; D4-12, D4-15, D4-21).

Tests 21 to 25 are marked ``docker``. Each migrates a throwaway schema, which is dropped afterwards
(D4-13), and runs the commands as subprocesses with ``embedder_env``: the test embedder on
127.0.0.1 embeds the questions, and no paid model is called:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_rag_measure.py

The answerable questions are the embedding texts of the first chunk of each page of the small
corpus, so that the bag-of-words test embedder ranks each one's own page first (similarity 1);
the outside questions are made of words that no page holds.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import psycopg
import pytest

from embedding_helpers import TEST_MODEL, EmbedderServer
from govrag.config import Settings, load_settings
from govrag.corpus.snapshot import load_snapshot
from govrag.dummy import create_app as create_stand_in
from govrag.ingestion.chunking import ChunkingRule
from govrag.ingestion.identity import identity_from
from govrag.ingestion.plan import build_corpus_plan
from govrag.migrations import migrate as migrate_schema
from govrag.net import serve_in_thread
from govrag.rag.store import IndexRecord, PgVectorStore
from rag_helpers import axis, page, seed_index
from secret_env import SecretEnv

pytestmark = [pytest.mark.docker, pytest.mark.usefixtures("services_up")]

SENTINEL = "wombatword"  # a made-up word put into questions; no line, file or telemetry holds it
REFUSED = (
    "error: the retrieval measurement: this output carries the stand-in marker and is never "
    "written as a result\n"
)
OUTSIDE = ("Zeppelin harmonica trombone?", "Volcano saxophone igloo?")
PAYLOAD_KEYS = [
    "format",
    "date",
    "identity",
    "chunks",
    "corpus_hash",
    "reported",
    "index_reported_models",
    "top_k",
    "max_passages",
    "questions",
    "answerable",
    "first",
    "in_top_n",
    "in_top_k",
    "outside",
    "outside_highest_similarity",
    "lowest_expected_similarity",
    "lowest_expected_number",
    "proposed_floor",
    "outside_returning_nothing",
    "search_ms",
]
SIMILARITY = r"-?[01]\.\d{3}"

Run = Callable[..., subprocess.CompletedProcess[str]]


def migrate(run_govrag: Run, env: SecretEnv) -> None:
    result = run_govrag(["db", "migrate"], env=env)
    assert result.returncode == 0, result.stderr


def ingest(run_govrag: Run, env: SecretEnv) -> None:
    result = run_govrag(["ingest"], env=env)
    assert result.returncode == 0, result.stderr


def questions_file(folder: Path, corpus_dir: Path, *, word: str = "") -> tuple[Path, list[str]]:
    """A questions file: the first chunk of each page as an answerable question, then the two
    outside questions; ``word``, when given, is added to the first and the last question."""
    plan = build_corpus_plan(load_snapshot(corpus_dir), ChunkingRule())
    answerable = [
        {
            "number": number,
            "question": planned.chunks[0].embedding_text,
            "expected_source_id": planned.entry.source_id,
        }
        for number, planned in enumerate(plan.pages, start=1)
    ]
    outside = [
        {"number": number, "question": text}
        for number, text in enumerate(OUTSIDE, start=len(answerable) + 1)
    ]
    if word:
        answerable[0]["question"] += f" {word}"
        outside[-1]["question"] = f"{outside[-1]['question'][:-1]} {word}?"
    path = folder / "questions.json"
    data = {"format": 1, "answerable": answerable, "outside": outside}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path, [entry["question"] for entry in (*answerable, *outside)]


def measure_args(questions: Path, out: Path | None = None) -> list[str]:
    args = ["rag", "measure", "--questions", str(questions)]
    return args if out is None else [*args, "--out", str(out)]


def reloaded(monkeypatch: pytest.MonkeyPatch, **values: str) -> Settings:
    """The settings after ``values`` were set in the test process."""
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return load_settings()


# --- test 21: the lines and the written measurement ----------------------------------------------


def test_21_measure_prints_the_lines_and_writes_the_measurement(
    run_govrag: Run,
    embedder_env: SecretEnv,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
    tmp_path: Path,
) -> None:
    migrate(run_govrag, embedder_env)
    ingest(run_govrag, embedder_env)
    questions, texts = questions_file(tmp_path, corpus_dir)
    out = tmp_path / "measurement.json"
    before = len(embedder_server.requests)
    result = run_govrag(measure_args(questions, out), env=embedder_env)
    print(result.stdout)  # numbers and ids only, for the summary of plan 04-07
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    port = urlsplit(embedder_server.url).port
    patterns = [
        rf"index: govrag-test-embedder via openai-compatible/127\.0\.0\.1:{port}, 1024 numbers, "
        r"pipeline 1, chunking 250/100/40 \(id \d+, 8 chunks\)",
        "models: questions embedded by govrag-test-embedder; index built with govrag-test-embedder",
        rf"q01 expected p01: rank 1, similarity {SIMILARITY}",
        rf"q02 expected p02: rank 1, similarity {SIMILARITY}",
        rf"q03 expected p03: rank 1, similarity {SIMILARITY}",
        rf"q04 outside: top p0[123], similarity {SIMILARITY}",
        rf"q05 outside: top p0[123], similarity {SIMILARITY}",
        r"answerable: 3 questions; expected page first for 3, in the top 5 for 3, in the top 8 "
        r"for 3",
        rf"outside: 2 questions; highest similarity {SIMILARITY}",
        rf"floor: lowest similarity of an expected page in the top 5 is {SIMILARITY} "
        r"\(q0[123]\); proposed floor (-?\d\.\d\d)",
        r"with the floor (-?\d\.\d\d): 3 of 3 answerable questions keep their expected page; "
        r"2 of 2 outside questions return nothing",
        r"database search alone: p50 \d+\.\d ms, p95 \d+\.\d ms over 5 queries, exact search "
        r"over 8 chunks",
    ]
    lines = result.stdout.splitlines()
    assert len(lines) == len(patterns), lines
    for line, pattern in zip(lines, patterns, strict=True):
        assert re.fullmatch(pattern, line), line
    # The five questions went to the embedder in one request.
    assert embedder_server.requests[before:] == [5]

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert list(payload) == PAYLOAD_KEYS
    assert payload["reported"] == [{"model": TEST_MODEL, "system_fingerprint": None, "calls": 1}]
    assert payload["index_reported_models"] == [TEST_MODEL]
    assert payload["identity"]["embed_model"] == TEST_MODEL
    assert payload["chunks"] == 8
    assert payload["corpus_hash"] == load_snapshot(corpus_dir).corpus_hash
    assert (payload["top_k"], payload["max_passages"]) == (8, 5)
    assert [entry["rank"] for entry in payload["questions"]] == [1, 1, 1, None, None]
    lowest = payload["lowest_expected_similarity"]
    floor = math.floor(round((lowest - 0.02) * 100, 6)) / 100
    assert payload["proposed_floor"] == floor
    floor_line = re.fullmatch(patterns[9], lines[9])
    with_line = re.fullmatch(patterns[10], lines[10])
    assert floor_line is not None and with_line is not None
    assert float(floor_line.group(1)) == float(with_line.group(1)) == floor
    assert payload["search_ms"]["queries"] == 5
    written = out.read_text(encoding="utf-8")
    assert [text for text in texts if text in written or text in result.stdout] == []


# --- test 22: the record of the index -------------------------------------------------------------


def test_22_index_record_gives_the_chunks_the_corpus_hash_and_the_reported_model(
    run_govrag: Run,
    embedder_env: SecretEnv,
    ingest_settings: Settings,
    scratch_conn: psycopg.Connection,
    scratch_schema: str,
    corpus_dir: Path,
) -> None:
    migrate(run_govrag, embedder_env)
    ingest(run_govrag, embedder_env)
    store = PgVectorStore.open(scratch_conn, identity_from(ingest_settings), schema=scratch_schema)
    expected = IndexRecord(
        index_id=store.index_id,
        chunks=8,
        corpus_hash=load_snapshot(corpus_dir).corpus_hash,
        reported_models=(TEST_MODEL,),
    )
    assert store.index_record() == expected
    assert store.count_chunks() == 8
    # A second run embeds nothing and reports no model: the record stays the same.
    ingest(run_govrag, embedder_env)
    assert store.index_record() == expected


# --- test 23: no index ----------------------------------------------------------------------------


def test_23_without_an_ingest_one_line_names_govrag_ingest_and_nothing_is_written(
    run_govrag: Run,
    embedder_env: SecretEnv,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
    tmp_path: Path,
) -> None:
    migrate(run_govrag, embedder_env)
    questions, _ = questions_file(tmp_path, corpus_dir)
    out = tmp_path / "measurement.json"
    result = run_govrag(measure_args(questions, out), env=embedder_env)
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert len(lines) == 1, lines
    assert lines[0].startswith("error: no index for govrag-test-embedder via openai-compatible/")
    assert lines[0].endswith(" - run govrag ingest")
    assert result.stdout == ""
    assert not out.exists()
    assert embedder_server.requests == []  # a missing index costs no model call


# --- test 24: the stand-in ------------------------------------------------------------------------


def test_24_the_stand_in_is_measured_but_its_measurement_is_never_written(
    run_govrag: Run,
    embedder_env: SecretEnv,
    ingest_settings: Settings,
    scratch_conn: psycopg.Connection,
    scratch_schema: str,
    corpus_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    questions, _ = questions_file(tmp_path, corpus_dir)
    out = tmp_path / "measurement.json"
    migrate_schema(scratch_conn, schema=scratch_schema)
    with serve_in_thread(create_stand_in()) as url:
        stand_in = {"GOVRAG_EMBED_BACKEND": "stand-in", "GOVRAG_EMBED_BASE_URL": f"{url}/v1"}
        # The identity the command computes, from the same values set in this process.
        identity = identity_from(reloaded(monkeypatch, **stand_in))
        seed_index(
            scratch_conn,
            identity,
            [page("p01", {"vector": axis(0)}), page("p02", {"vector": axis(1)})],
        )
        result = run_govrag(measure_args(questions, out), env=embedder_env | stand_in)
    assert result.returncode == 1
    assert result.stderr == REFUSED
    assert not out.exists()
    lines = result.stdout.splitlines()
    assert lines[1] == (
        "models: questions embedded by govrag-dummy; index built with no reported model"
    )


# --- test 25: telemetry ---------------------------------------------------------------------------


def test_25_one_command_span_and_one_event_with_the_count_and_no_question_text(
    run_govrag: Run,
    embedder_env: SecretEnv,
    corpus_dir: Path,
    otlp_recorder: Any,
    held_secret: Callable[[str], str],
    tmp_path: Path,
) -> None:
    migrate(run_govrag, embedder_env)
    ingest(run_govrag, embedder_env)
    questions, texts = questions_file(tmp_path, corpus_dir, word=SENTINEL)
    telemetry = {"GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    result = run_govrag(measure_args(questions), env=embedder_env | telemetry)
    assert result.returncode == 0, result.stderr
    assert SENTINEL not in result.stdout + result.stderr

    commands = [span for span in otlp_recorder.spans() if span["name"] == "command"]
    assert [span["command"] for span in commands] == ["rag.measure"]
    records = otlp_recorder.log_records()
    measured = [record for record in records if record["body"] == "rag.measured"]
    assert [record["count"] for record in measured] == [5]
    finished = [record for record in records if record["body"] == "command.finished"]
    assert [(record["command"], record["outcome"]) for record in finished] == [
        ("rag.measure", "ok")
    ]
    raw = otlp_recorder.raw()
    assert SENTINEL.encode() not in raw
    assert [text for text in texts if text.encode() in raw] == []
    leaked = held_secret("POSTGRES_PASSWORD").encode() in raw
    assert not leaked, "the PostgreSQL password reached the telemetry"
