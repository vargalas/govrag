"""``govrag ingest`` against the model server look-alike: what it asks of the server, what it
records and what it prints (plan 04-06, Task 3; D4-10, D4-17, D4-21, D4-29).

Every request goes to the look-alike on 127.0.0.1 (tests/models/conftest.py). Tests 47 and 51 run
in the default suite and reach no database. Tests 48 to 50 are marked ``docker``: each writes into
its own throwaway schema, which is dropped afterwards (D4-13):
    dotenvx run -q -f .env -- uv run pytest -m docker tests/models/test_ingest_report.py
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import db_helpers
from corpus_helpers import write_corpus
from secret_env import SecretEnv

LOOKALIKE_MODEL = "govrag-test-lookalike"
REPORTED = "BAAI/bge-m3"
EMBEDDINGS = "/v1/embeddings"
MADE_UP_PASSWORD = "made-up-password-for-an-ingest-report-test"
MADE_UP_CIPHERTEXT = "made-up-ciphertext-of-an-ingest-report-test"

Run = Callable[..., subprocess.CompletedProcess[str]]


@contextmanager
def scratch_ingest_env(
    docker_env: SecretEnv,
    server_env: dict[str, str],
    held_secret: Callable[[str], str],
    corpus: Path,
) -> Iterator[tuple[SecretEnv, str]]:
    """The look-alike's environment on a throwaway schema, and the schema's name.

    Every command of these tests runs with this environment, so none of them writes to ``public``.
    """
    write_corpus(corpus)
    with db_helpers.scratch_schema(held_secret("POSTGRES_PASSWORD")) as schema:
        if not schema.startswith(db_helpers.SCRATCH_PREFIX):
            raise AssertionError("an ingest test writes into a throwaway schema only")
        yield (
            (
                docker_env
                | server_env
                | {
                    "GOVRAG_DB_SCHEMA": schema,
                    "GOVRAG_EMBED_MODEL": LOOKALIKE_MODEL,
                    "GOVRAG_CORPUS_DIR": str(corpus),
                }
            ),
            schema,
        )


def migrate_and_ingest(run_govrag: Run, env: SecretEnv) -> subprocess.CompletedProcess[str]:
    migrated = run_govrag(["db", "migrate"], env=env)
    assert migrated.returncode == 0, migrated.stderr
    return run_govrag(["ingest"], env=env)


# --- tests 47 and 51: the default suite ----------------------------------------------------------


def test_47_a_closed_postgresql_port_gives_one_line_and_no_model_call(
    run_govrag: Run,
    server_env: dict[str, str],
    fake_server: Any,
    free_port: Callable[[], int],
    sentinel_key: str,
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    write_corpus(corpus)
    port = free_port()
    env = server_env | {
        "POSTGRES_PASSWORD": MADE_UP_PASSWORD,
        "POSTGRES_PORT": str(port),
        "GOVRAG_CORPUS_DIR": str(corpus),
    }
    result = run_govrag(["ingest"], env=env, timeout=30)
    assert result.returncode == 1
    assert result.stderr == (
        f"error: PostgreSQL does not answer on 127.0.0.1:{port}"
        " - start it with scripts/dev-services.sh up\n"
    )
    assert result.stdout == ""  # nothing was done, so there is no line to print
    assert fake_server.requests_to(EMBEDDINGS) == []
    assert sentinel_key not in result.stdout + result.stderr
    assert MADE_UP_PASSWORD not in result.stdout + result.stderr


@pytest.mark.parametrize("password", [None, MADE_UP_PASSWORD], ids=["no-password", "a-password"])
def test_51_a_key_that_is_still_encrypted_is_refused_before_anything_opens(
    run_govrag: Run,
    server_env: dict[str, str],
    fake_server: Any,
    free_port: Callable[[], int],
    tmp_path: Path,
    password: str | None,
) -> None:
    corpus = tmp_path / "corpus"
    write_corpus(corpus)
    env = server_env | {
        "GOVRAG_EMBED_API_KEY": f"encrypted:{MADE_UP_CIPHERTEXT}",
        "POSTGRES_PORT": str(free_port()),
        "GOVRAG_CORPUS_DIR": str(corpus),
    }
    if password is not None:
        env["POSTGRES_PASSWORD"] = password
    result = run_govrag(["ingest"], env=env, timeout=30)
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("error: GOVRAG_EMBED_API_KEY is still encrypted")
    assert result.stdout == ""  # nothing was opened
    assert fake_server.requests == []
    assert "Traceback" not in result.stderr
    assert MADE_UP_CIPHERTEXT not in result.stdout + result.stderr


# --- tests 48 to 50: a run against the look-alike, on a throwaway schema -------------------------


@pytest.mark.docker
@pytest.mark.parametrize(("batch", "requests"), [("12", 1), ("3", 3)])
def test_48_the_run_reports_the_model_and_sends_one_request_per_batch(
    run_govrag: Run,
    docker_env: SecretEnv,
    server_env: dict[str, str],
    held_secret: Callable[[str], str],
    fake_server: Any,
    sentinel_key: str,
    tmp_path: Path,
    batch: str,
    requests: int,
) -> None:
    with scratch_ingest_env(docker_env, server_env, held_secret, tmp_path / "corpus") as (
        env,
        _,
    ):
        result = migrate_and_ingest(run_govrag, env | {"GOVRAG_EMBED_BATCH_MAX_TEXTS": batch})
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    noun = "1 request" if requests == 1 else f"{requests} requests"
    assert lines[4] == f"embedding: 8 texts in {noun}; model reported {REPORTED}"
    assert len(fake_server.requests_to(EMBEDDINGS)) == requests
    assert sentinel_key not in result.stdout + result.stderr


@pytest.mark.docker
def test_49_the_reported_model_is_recorded_beside_the_configured_one(
    run_govrag: Run,
    docker_env: SecretEnv,
    server_env: dict[str, str],
    held_secret: Callable[[str], str],
    fake_server: Any,
    tmp_path: Path,
) -> None:
    with scratch_ingest_env(docker_env, server_env, held_secret, tmp_path / "corpus") as (
        env,
        schema,
    ):
        result = migrate_and_ingest(run_govrag, env)
        with db_helpers.connect(held_secret("POSTGRES_PASSWORD"), schema=schema) as conn:
            runs = conn.execute(
                "SELECT reported_model, embedding_calls, report FROM ingest_runs"
            ).fetchall()
            indexes = conn.execute(
                "SELECT embed_model, embed_backend FROM vector_indexes"
            ).fetchall()
    assert result.returncode == 0, result.stderr
    calls = len(fake_server.requests_to(EMBEDDINGS))
    [(reported_model, embedding_calls, report)] = runs
    assert indexes == [(LOOKALIKE_MODEL, "openai-compatible")]
    assert reported_model == REPORTED
    assert embedding_calls == calls
    assert report["reported"] == [{"model": REPORTED, "system_fingerprint": None, "calls": calls}]
    assert report["provider"] == "DeepInfra"


@pytest.mark.docker
def test_50_a_second_run_sends_no_request(
    run_govrag: Run,
    docker_env: SecretEnv,
    server_env: dict[str, str],
    held_secret: Callable[[str], str],
    fake_server: Any,
    tmp_path: Path,
) -> None:
    with scratch_ingest_env(docker_env, server_env, held_secret, tmp_path / "corpus") as (
        env,
        _,
    ):
        first = migrate_and_ingest(run_govrag, env)
        assert first.returncode == 0, first.stderr
        before = len(fake_server.requests_to(EMBEDDINGS))
        second = run_govrag(["ingest"], env=env)
    assert second.returncode == 0, second.stderr
    lines = second.stdout.splitlines()
    assert lines[4] == "embedding: nothing to embed, no model call"
    assert len(fake_server.requests_to(EMBEDDINGS)) == before
