"""The command ``govrag ingest`` (plan 04-06, Task 3; D4-10, D4-17, D4-18).

Tests 38 to 44 are marked ``docker``: each runs ``govrag db migrate`` and ``govrag ingest`` as
subprocesses with ``embedder_env``, in a throwaway schema that is dropped afterwards (D4-13), with
the test embedder on 127.0.0.1; no paid model is called:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_ingest_command.py
Tests 45, 46 and 52 run in the default suite and reach no database.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import psycopg
import pytest

import db_helpers
from corpus_helpers import SMALL_CORPUS, with_changed_line, write_corpus
from embedding_helpers import OTHER_MODEL, TEST_MODEL, EmbedderServer, serving_embedder
from govrag.dummy import create_app as create_stand_in
from govrag.net import serve_in_thread
from secret_env import SecretEnv

needs_services = pytest.mark.usefixtures("services_up")

TABLES = ("vector_indexes", "ingest_runs", "page_versions", "chunks", "vectors")
EMPTY = dict.fromkeys(TABLES, 0)
SENTINEL = "numbatword"  # a made-up word put into a page's text; no telemetry may carry it
MADE_UP_PASSWORD = "made-up-password-for-an-ingest-test"
STAGES = ("snapshot:", "index:", "chunks:", "pages:", "embedding:", "written:")
REFUSED = (
    "error: the ingest run: this output carries the stand-in marker and is never written as a "
    "result\n"
)

Run = Callable[..., subprocess.CompletedProcess[str]]


def stage_lines_only(stdout: str) -> bool:
    """Whether every line of ``stdout`` is the line of one stage of the job, and no other."""
    return all(line.startswith(STAGES) for line in stdout.splitlines())


def migrate(run_govrag: Run, env: SecretEnv) -> None:
    result = run_govrag(["db", "migrate"], env=env)
    assert result.returncode == 0, result.stderr


def counts(conn: psycopg.Connection, schema: str) -> dict[str, int]:
    found = db_helpers.table_counts(conn, schema)
    return {table: found.get(table, 0) for table in TABLES}


def offline_env(base_env: dict[str, str], free_port: Callable[[], int], corpus: Path) -> dict:
    """The back end ``openai-compatible``, and PostgreSQL on a closed port: nothing answers."""
    write_corpus(corpus)
    return {
        **base_env,
        "GOVRAG_PROFILE": "test",
        "GOVRAG_EMBED_BACKEND": "openai-compatible",
        "GOVRAG_EMBED_BASE_URL": f"http://127.0.0.1:{free_port()}/v1",
        "GOVRAG_EMBED_MODEL": TEST_MODEL,
        "GOVRAG_CORPUS_DIR": str(corpus),
        "POSTGRES_PORT": str(free_port()),
    }


# --- tests 38 to 44: the command on a throwaway schema ------------------------------------------


@pytest.mark.docker
@needs_services
def test_38_govrag_ingest_prints_six_lines(
    run_govrag: Run,
    embedder_env: SecretEnv,
    embedder_server: EmbedderServer,
    scratch_conn: psycopg.Connection,
    scratch_schema: str,
) -> None:
    migrate(run_govrag, embedder_env)
    result = run_govrag(["ingest"], env=embedder_env)
    print(result.stdout)  # the lines of one run, for the summary of plan 04-06
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert len(lines) == 6
    port = urlsplit(embedder_server.url).port
    patterns = [
        r"snapshot: 3 pages verified, corpus hash [0-9a-f]{12}…",
        rf"index: govrag-test-embedder via openai-compatible/127\.0\.0\.1:{port}, 1024 numbers, "
        r"pipeline 1, chunking 250/100/40 \(new\)",
        r"chunks: cut 8, kept 8, duplicates skipped 0; words minimum 54, median 102, "
        r"maximum 134; under 40 words: 0",
        r"pages: to add 3, changed 0, to retire 0, unchanged 0",
        r"embedding: 8 texts in 1 request; model reported govrag-test-embedder",
        r"written: run 1; page versions (\d+), chunks (\d+), vectors (\d+)",
    ]
    for line, pattern in zip(lines, patterns, strict=False):
        assert re.fullmatch(pattern, line), line
    written = re.fullmatch(patterns[5], lines[5])
    stored = counts(scratch_conn, scratch_schema)
    assert tuple(int(number) for number in written.groups()) == (
        stored["page_versions"],
        stored["chunks"],
        stored["vectors"],
    )
    assert (stored["page_versions"], stored["chunks"]) == (3, 8)
    assert embedder_server.requests == [8]


@pytest.mark.docker
@needs_services
def test_39_the_second_run_adds_nothing_and_makes_no_request(
    run_govrag: Run, embedder_env: SecretEnv, embedder_server: EmbedderServer
) -> None:
    migrate(run_govrag, embedder_env)
    first = run_govrag(["ingest"], env=embedder_env)
    assert first.returncode == 0, first.stderr
    requests = list(embedder_server.requests)
    second = run_govrag(["ingest"], env=embedder_env)
    assert second.returncode == 0, second.stderr
    lines = second.stdout.splitlines()
    assert lines[3] == "pages: to add 0, changed 0, to retire 0, unchanged 3"
    assert lines[4] == "embedding: nothing to embed, no model call"
    assert lines[5] == "written: run 2; nothing added"
    assert len(lines) == 6
    assert embedder_server.requests == requests


@pytest.mark.docker
@needs_services
def test_40_without_the_migration_one_line_names_govrag_db_migrate(
    run_govrag: Run,
    embedder_env: SecretEnv,
    embedder_server: EmbedderServer,
    scratch_schema: str,
) -> None:
    result = run_govrag(["ingest"], env=embedder_env)
    assert result.returncode == 1
    assert result.stderr == (
        f"error: the database schema {scratch_schema} is at version 0 and this code needs 1"
        " - run govrag db migrate\n"
    )
    assert stage_lines_only(result.stdout)
    assert embedder_server.requests == []


@pytest.mark.docker
@needs_services
def test_41_a_broken_snapshot_gives_one_line_and_writes_nothing(
    run_govrag: Run,
    embedder_env: SecretEnv,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
    scratch_conn: psycopg.Connection,
    scratch_schema: str,
) -> None:
    migrate(run_govrag, embedder_env)
    page_file = sorted((corpus_dir / "pages").glob("*.md"))[1]
    page_file.write_text(page_file.read_text(encoding="utf-8") + "A made-up line.\n", "utf-8")
    result = run_govrag(["ingest"], env=embedder_env)
    assert result.returncode == 1
    [line] = result.stderr.splitlines()
    # The number of problems and the command that names them (ruling 187).
    assert line == (
        f"error: the snapshot in {corpus_dir} failed verification with 1 problem"
        " - run govrag corpus verify"
    )
    assert result.stdout == ""  # the snapshot did not verify, so no stage line came
    assert embedder_server.requests == []
    assert counts(scratch_conn, scratch_schema) == EMPTY


@pytest.mark.docker
@needs_services
def test_42_the_stand_in_through_the_command_writes_nothing(
    run_govrag: Run,
    embedder_env: SecretEnv,
    scratch_conn: psycopg.Connection,
    scratch_schema: str,
) -> None:
    migrate(run_govrag, embedder_env)
    with serve_in_thread(create_stand_in()) as url:
        env = embedder_env | {
            "GOVRAG_EMBED_BACKEND": "stand-in",
            "GOVRAG_EMBED_BASE_URL": f"{url}/v1",
        }
        result = run_govrag(["ingest"], env=env)
    assert result.returncode == 1
    assert result.stderr == REFUSED
    assert stage_lines_only(result.stdout)
    assert counts(scratch_conn, scratch_schema) == EMPTY


@pytest.mark.docker
@needs_services
def test_43_two_models_through_the_command_write_nothing(
    run_govrag: Run,
    embedder_env: SecretEnv,
    scratch_conn: psycopg.Connection,
    scratch_schema: str,
) -> None:
    migrate(run_govrag, embedder_env)
    with serving_embedder(models=(TEST_MODEL, OTHER_MODEL)) as server:
        env = embedder_env | {
            "GOVRAG_EMBED_BASE_URL": server.url,
            "GOVRAG_EMBED_BATCH_MAX_TEXTS": "3",
        }
        result = run_govrag(["ingest"], env=env)
    assert result.returncode == 1
    assert result.stderr == (
        "error: the embedding replies report more than one model "
        "(govrag-test-embedder, govrag-test-other); nothing was written\n"
    )
    assert server.requests == [3, 3, 2]
    assert stage_lines_only(result.stdout)
    assert counts(scratch_conn, scratch_schema) == EMPTY


@pytest.mark.docker
@needs_services
def test_44_the_command_sends_its_spans_and_events_without_text(
    run_govrag: Run,
    embedder_env: SecretEnv,
    corpus_dir: Path,
    otlp_recorder: Any,
    held_secret: Callable[[str], str],
) -> None:
    migrate(run_govrag, embedder_env)
    write_corpus(corpus_dir, with_changed_line(SMALL_CORPUS, "p02", word=SENTINEL))
    telemetry = {"GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    ok = run_govrag(["ingest"], env=embedder_env | telemetry)
    assert ok.returncode == 0, ok.stderr
    with serve_in_thread(create_stand_in()) as url:
        stand_in = {"GOVRAG_EMBED_BACKEND": "stand-in", "GOVRAG_EMBED_BASE_URL": f"{url}/v1"}
        failed = run_govrag(["ingest"], env=embedder_env | telemetry | stand_in)
    assert failed.returncode == 1
    assert failed.stderr == REFUSED

    spans = otlp_recorder.spans()
    commands = [span for span in spans if span["name"] == "command"]
    assert [span["command"] for span in commands] == ["ingest", "ingest"]
    first = commands[0]["trace_id"]
    stages = sorted(
        (span for span in spans if span["trace_id"] == first and span["name"] != "command"),
        key=lambda span: span["end_ns"],
    )
    assert [span["name"] for span in stages] == ["ingest.plan", "ingest.embed", "ingest.write"]
    assert {span["service"] for span in spans} == {"govrag-cli"}
    records = otlp_recorder.log_records()
    finished = [record for record in records if record["body"] == "command.finished"]
    assert [
        (record["command"], record["outcome"], record.get("error_type")) for record in finished
    ] == [("ingest", "ok", None), ("ingest", "failed", "StandInError")]
    pages = [record for record in records if record["body"] == "ingest.page"]
    assert sorted((record["source_id"], record["outcome"]) for record in pages) == [
        ("p01", "added"),
        ("p02", "added"),
        ("p03", "added"),
    ]
    raw = otlp_recorder.raw()
    assert SENTINEL.encode() not in raw
    leaked = held_secret("POSTGRES_PASSWORD").encode() in raw
    assert not leaked, "the PostgreSQL password reached the telemetry"


# --- tests 45, 46 and 52: the default suite -------------------------------------------------------


def test_45_govrag_ingest_takes_no_option_and_is_listed(run_govrag: Run) -> None:
    result = run_govrag(["ingest", "--help"])
    assert result.returncode == 0, result.stderr
    assert re.findall(r"--[a-z][a-z-]*", result.stdout) == ["--help"]
    assert "url" not in result.stdout.lower()
    listing = run_govrag(["--help"])
    assert listing.returncode == 0, listing.stderr
    assert re.search(r"^\s+ingest\s", listing.stdout, re.MULTILINE)


def test_46_a_closed_postgresql_port_gives_one_line(
    run_govrag: Run, base_env: dict[str, str], free_port: Callable[[], int], tmp_path: Path
) -> None:
    env = offline_env(base_env, free_port, tmp_path / "corpus")
    env["POSTGRES_PASSWORD"] = MADE_UP_PASSWORD
    result = run_govrag(["ingest"], env=env, timeout=30)
    assert result.returncode == 1
    assert result.stderr == (
        f"error: PostgreSQL does not answer on 127.0.0.1:{env['POSTGRES_PORT']}"
        " - start it with scripts/dev-services.sh up\n"
    )
    assert result.stdout == ""
    assert MADE_UP_PASSWORD not in result.stdout + result.stderr


def test_52_without_the_postgresql_password_one_line(
    run_govrag: Run, base_env: dict[str, str], free_port: Callable[[], int], tmp_path: Path
) -> None:
    env = offline_env(base_env, free_port, tmp_path / "corpus")
    result = run_govrag(["ingest"], env=env, timeout=30)
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("error: POSTGRES_PASSWORD is not set")
    assert result.stdout == ""
    assert "Traceback" not in result.stdout + result.stderr
