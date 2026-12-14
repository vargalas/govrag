"""Fixtures for the checks on the running development services (plans 02-03, 04-01 and 04-06)."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path

import psycopg
import pytest

import db_helpers
from corpus_helpers import write_corpus
from embedding_helpers import TEST_MODEL, EmbedderServer, serving_embedder
from govrag.config import Settings, load_settings
from secret_env import SecretEnv

PROJECT_FILTER = "label=com.docker.compose.project=govrag-dev"
VPN_NAME = "DEV_SERVICES_VPN_ADDRESS"


@pytest.fixture(scope="session")
def vpn_address() -> str | None:
    """The owner's VPN address the services are also published on, or None (D2, 2026-12-12).

    scripts/dev-services.sh adds it only when .env sets it and this Mac holds it now, and the
    checks expect the same. ``dotenvx run`` puts the plain value into the environment.
    """
    value = os.environ.get(VPN_NAME, "")
    if not value:
        return None
    result = subprocess.run(["/sbin/ifconfig"], capture_output=True, text=True, timeout=30)
    return value if f"inet {value} " in result.stdout else None


@pytest.fixture(scope="session")
def services_up() -> dict[str, str]:
    """The project's containers (name to status); fails unless both run and are healthy."""
    result = subprocess.run(
        [
            "docker",
            "ps",
            "--filter",
            PROJECT_FILTER,
            "--format",
            "{{.Names}}\t{{.State}}\t{{.Status}}",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    rows = [line.split("\t") for line in result.stdout.splitlines() if line.strip()]
    healthy = [
        row for row in rows if len(row) == 3 and row[1] == "running" and "(healthy)" in row[2]
    ]
    if result.returncode != 0 or len(rows) != 2 or len(healthy) != 2:
        pytest.fail(
            "the development services are not up: scripts/dev-services.sh up", pytrace=False
        )
    return {row[0]: row[2] for row in rows}


@pytest.fixture(scope="session")
def inspected(services_up: dict[str, str]) -> dict[str, dict]:
    """``docker inspect`` of both containers, keyed by service; environment values removed."""
    result = subprocess.run(
        ["docker", "inspect", *services_up], capture_output=True, text=True, timeout=30
    )
    if result.returncode != 0:
        pytest.fail("docker inspect failed for the project's containers", pytrace=False)
    containers = json.loads(result.stdout)
    del result  # it holds the environment values
    by_service = {}
    for container in containers:
        env = container["Config"].get("Env") or []
        container["Config"]["Env"] = [entry.split("=", 1)[0] for entry in env]
        by_service[container["Config"]["Labels"]["com.docker.compose.service"]] = container
    return by_service


# --- throwaway schemas on the development database (plan 04-01, D4-13) --------------------------


@pytest.fixture
def admin_conn(held_secret: Callable[[str], str]) -> Iterator[psycopg.Connection]:
    """A connection as govrag with the role's own search path, for checks across schemas."""
    with db_helpers.connect(held_secret("POSTGRES_PASSWORD")) as conn:
        yield conn


@pytest.fixture
def scratch_schema(held_secret: Callable[[str], str]) -> Iterator[str]:
    """The name of a new schema ``govrag_test_<8 hex digits>``, dropped after the test."""
    with db_helpers.scratch_schema(held_secret("POSTGRES_PASSWORD")) as name:
        yield name


@pytest.fixture
def scratch_conn(
    held_secret: Callable[[str], str], scratch_schema: str
) -> Iterator[psycopg.Connection]:
    """A connection whose search path is the scratch schema, then public."""
    with db_helpers.connect(held_secret("POSTGRES_PASSWORD"), schema=scratch_schema) as conn:
        yield conn


@pytest.fixture
def scratch_env(docker_env: SecretEnv, scratch_schema: str) -> SecretEnv:
    """``docker_env`` with ``GOVRAG_DB_SCHEMA`` set to the scratch schema; merge with ``|`` only."""
    return docker_env | {"GOVRAG_DB_SCHEMA": scratch_schema}


# --- the test embedder and a corpus for the ingest tests (plan 04-06, D4-13) ---------------------


@pytest.fixture
def embedder_server() -> Iterator[EmbedderServer]:
    """The deterministic test embedder on 127.0.0.1 (tests/embedding_helpers.py)."""
    with serving_embedder() as server:
        yield server


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    """A folder in ``tmp_path`` that holds the snapshot of ``SMALL_CORPUS``."""
    folder = tmp_path / "corpus"
    write_corpus(folder)
    return folder


def _embedder_values(server: EmbedderServer, corpus: Path) -> dict[str, str]:
    # The floor is pinned: the test embedder's similarities are not the real model's, and the
    # default floor is a measured value from plan 04-09 on.
    return {
        "GOVRAG_PROFILE": "test",
        "GOVRAG_EMBED_BACKEND": "openai-compatible",
        "GOVRAG_EMBED_BASE_URL": server.url,
        "GOVRAG_EMBED_MODEL": TEST_MODEL,
        "GOVRAG_CORPUS_DIR": str(corpus),
        "GOVRAG_RAG_MIN_SIMILARITY": "0",
    }


@pytest.fixture
def embedder_env(
    scratch_env: SecretEnv, embedder_server: EmbedderServer, corpus_dir: Path
) -> SecretEnv:
    """``scratch_env`` for the test embedder and ``corpus_dir``; merge with ``|`` only.

    A command run with it writes into the scratch schema only, never into ``public``.
    """
    return scratch_env | _embedder_values(embedder_server, corpus_dir)


@pytest.fixture
def ingest_settings(
    monkeypatch: pytest.MonkeyPatch,
    held_secret: Callable[[str], str],
    scratch_schema: str,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
) -> Settings:
    """The settings of ``embedder_env``, loaded in the test process for ``run_ingest``."""
    values = _embedder_values(embedder_server, corpus_dir) | {"GOVRAG_DB_SCHEMA": scratch_schema}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("POSTGRES_PASSWORD", held_secret("POSTGRES_PASSWORD"))
    return load_settings()
