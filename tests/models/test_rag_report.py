"""``govrag rag search`` against the model server look-alike: one embeddings request, and no
line after the passages (plan 04-08, Task 2; D4-10, D4-16, D4-18).

Every request goes to the look-alike on 127.0.0.1 (tests/models/conftest.py). Test 31 runs in the
default suite and reaches no database. Test 30 is marked ``docker`` and writes into its own
throwaway schema, which is dropped afterwards (D4-13), through the helpers of
tests/models/test_ingest_report.py:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/models/test_rag_report.py
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_ingest_report import (
    EMBEDDINGS,
    MADE_UP_PASSWORD,
    migrate_and_ingest,
    scratch_ingest_env,
)

from secret_env import SecretEnv

QUESTION = "How much does a made-up table cost?"

Run = Callable[..., subprocess.CompletedProcess[str]]


# --- test 30: a search through the look-alike, on a throwaway schema ------------------------------


@pytest.mark.docker
def test_30_a_search_sends_one_embeddings_request(
    run_govrag: Run,
    docker_env: SecretEnv,
    server_env: dict[str, str],
    held_secret: Callable[[str], str],
    fake_server: Any,
    sentinel_key: str,
    tmp_path: Path,
) -> None:
    with scratch_ingest_env(docker_env, server_env, held_secret, tmp_path / "corpus") as (
        env,
        _,
    ):
        ingested = migrate_and_ingest(run_govrag, env)
        assert ingested.returncode == 0, ingested.stderr
        before = len(fake_server.requests_to(EMBEDDINGS))
        result = run_govrag(["rag", "search", QUESTION], env=env)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0].startswith("status: ")
    assert len(fake_server.requests_to(EMBEDDINGS)) == before + 1
    assert sentinel_key not in result.stdout + result.stderr


# --- test 31: the default suite -------------------------------------------------------------------


def test_31_a_closed_postgresql_port_gives_one_line_and_no_model_call(
    run_govrag: Run,
    server_env: dict[str, str],
    fake_server: Any,
    free_port: Callable[[], int],
    sentinel_key: str,
) -> None:
    port = free_port()
    env = server_env | {"POSTGRES_PASSWORD": MADE_UP_PASSWORD, "POSTGRES_PORT": str(port)}
    result = run_govrag(["rag", "search", QUESTION], env=env, timeout=30)
    assert result.returncode == 1
    assert result.stderr == (
        f"error: PostgreSQL does not answer on 127.0.0.1:{port}"
        " - start it with scripts/dev-services.sh up\n"
    )
    assert result.stdout == ""  # nothing was done, so there is no line to print
    assert fake_server.requests_to(EMBEDDINGS) == []
    assert sentinel_key not in result.stdout + result.stderr
    assert MADE_UP_PASSWORD not in result.stdout + result.stderr
