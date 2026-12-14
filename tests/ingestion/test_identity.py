"""The identity of an index (plan 04-03, Task 2; D4-11, D4-28).

Tests 18 to 21, default suite. The root conftest removes every ``GOVRAG_*`` variable before any
test, so ``Settings()`` gives the defaults; other settings are passed to ``Settings`` by name. No
test opens a connection: an endpoint's address is only read.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

import pytest

from govrag.config import ConfigError, Settings
from govrag.ingestion import identity as identity_module
from govrag.ingestion.identity import PIPELINE_VERSION, IndexIdentity, identity_from

ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "src" / "govrag" / "migrations" / "0001_corpus_index.sql"
MODEL = "made-up-embedder"


def endpoint(base_url: str, backend: str = "openai-compatible", **changes: Any) -> Settings:
    """Settings for an embedding endpoint at ``base_url``."""
    if backend == "stand-in":
        changes.setdefault("profile", "test")  # the settings refuse the stand-in otherwise
    return Settings(embed_backend=backend, embed_base_url=base_url, embed_model=MODEL, **changes)


# --- test 18: the defaults -----------------------------------------------------------------------


def test_18_the_default_settings_give_the_identity_of_the_development_index() -> None:
    assert PIPELINE_VERSION == 1
    assert identity_from(Settings()) == IndexIdentity(
        embed_model="govrag/bge-m3:q8_0",
        embed_backend="openai-compatible",
        served_by="127.0.0.1:12434",
        embed_dim=1024,
        pipeline_version=PIPELINE_VERSION,
        chunk_max_words=250,
        chunk_heading_break_words=100,
        chunk_min_words=40,
    )


def test_18_the_identity_reads_each_of_its_settings() -> None:
    settings = Settings(
        embed_model="made-up/model",
        embed_base_url="http://127.0.0.1:9090/v1",
        embed_dim=768,
        chunk_max_words=300,
        chunk_heading_break_words=90,
        chunk_min_words=30,
    )
    assert identity_from(settings).as_row() == (
        "made-up/model",
        "openai-compatible",
        "127.0.0.1:9090",
        768,
        PIPELINE_VERSION,
        300,
        90,
        30,
    )


# --- test 19: served_by --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("base_url", "served_by"),
    [
        ("http://127.0.0.1:8081/v1", "127.0.0.1:8081"),
        ("http://made-up-user:made-up-password@127.0.0.1:8081/v1", "127.0.0.1:8081"),
        ("https://127.0.0.1/v1", "127.0.0.1:443"),
        ("http://127.0.0.1/v1", "127.0.0.1:80"),
        ("HTTP://LocalHost:8081/Made-Up/Path?made-up-query=1", "localhost:8081"),
        ("http://[::1]:8081/v1", "[::1]:8081"),
    ],
)
@pytest.mark.parametrize("backend", ["openai-compatible", "stand-in"])
def test_19_a_back_end_is_served_by_the_endpoints_host_and_port(
    backend: str, base_url: str, served_by: str
) -> None:
    identity = identity_from(endpoint(base_url, backend))
    assert identity.served_by == served_by
    assert identity.embed_backend == backend
    for secret in ("made-up-user", "made-up-password", "Made-Up", "made-up-query", "/v1"):
        assert secret not in repr(identity)
        assert secret not in identity.describe()


def test_19_two_ports_on_one_host_are_two_identities() -> None:
    # D4-28: the host and port, not the host alone.
    first = identity_from(endpoint("http://127.0.0.1:8081/v1"))
    second = identity_from(endpoint("http://127.0.0.1:8082/v1"))
    assert first != second


@pytest.mark.parametrize(
    "base_url",
    [
        "made-up text with no host",
        "127.0.0.1:8081/v1",
        "http://127.0.0.1:99999/v1",
        "http://127.0.0.1:made-up/v1",
        "http://[::1/v1",
        "made-up-scheme://127.0.0.1/v1",
    ],
)
def test_19_an_address_without_a_host_and_port_is_refused(base_url: str) -> None:
    with pytest.raises(ConfigError) as caught:
        identity_from(endpoint(base_url))
    message = str(caught.value)
    assert "GOVRAG_EMBED_BASE_URL" in message
    assert base_url not in message
    assert "made-up" not in message


# --- test 20: describe ---------------------------------------------------------------------------


def test_20_describe_names_the_identity_in_one_line() -> None:
    assert identity_from(Settings()).describe() == (
        "govrag/bge-m3:q8_0 via openai-compatible/127.0.0.1:12434, 1024 numbers, pipeline 1, "
        "chunking 250/100/40"
    )
    assert identity_from(endpoint("http://127.0.0.1:8081/v1")).describe() == (
        "made-up-embedder via openai-compatible/127.0.0.1:8081, 1024 numbers, pipeline 1, "
        "chunking 250/100/40"
    )


# --- test 21: equality and the row ---------------------------------------------------------------


def identity_columns() -> list[str]:
    """The columns of ``vector_indexes`` in migration 0001, without ``id`` and ``created_at``."""
    sql = MIGRATION.read_text(encoding="utf-8")
    table = re.search(r"^CREATE TABLE vector_indexes \((.*?)^\);", sql, re.MULTILINE | re.DOTALL)
    assert table is not None
    columns = re.findall(r"^    ([a-z_]+) +[a-z]+", table.group(1), re.MULTILINE)
    assert columns[0] == "id" and columns[-1] == "created_at", columns
    unique = re.search(r"UNIQUE \(([^)]*)\)", table.group(1))
    assert unique is not None
    # The identity constraint names the same columns, in the same order.
    assert re.split(r",\s*", unique.group(1).strip()) == columns[1:-1]
    return columns[1:-1]


def test_21_as_row_gives_the_eight_values_in_the_column_order_of_vector_indexes() -> None:
    columns = identity_columns()
    assert len(columns) == 8
    assert [field.name for field in dataclasses.fields(IndexIdentity)] == columns
    for settings in (Settings(), endpoint("http://127.0.0.1:8081/v1")):
        identity = identity_from(settings)
        assert identity.as_row() == tuple(getattr(identity, name) for name in columns)


def test_21_equal_values_give_equal_identities() -> None:
    first = identity_from(Settings())
    second = identity_from(Settings())
    assert first == second
    assert hash(first) == hash(second)
    assert len({first, second}) == 1


@pytest.mark.parametrize(
    "settings",
    [
        Settings(embed_model="made-up/model"),
        Settings(embed_base_url="http://127.0.0.1:8081/v1"),
        Settings(embed_dim=768),
        Settings(chunk_max_words=300),
        Settings(chunk_heading_break_words=90),
        Settings(chunk_min_words=30),
        Settings(profile="test", embed_backend="stand-in"),
    ],
    ids=["model", "address", "size", "max-words", "heading-break", "min-words", "back-end"],
)
def test_21_a_change_of_one_setting_gives_another_identity(settings: Settings) -> None:
    base = identity_from(Settings())
    changed = identity_from(settings)
    assert changed != base
    assert changed.as_row() != base.as_row()  # the change is in the row that names the index


def test_21_a_new_pipeline_version_gives_another_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    base = identity_from(Settings())
    monkeypatch.setattr(identity_module, "PIPELINE_VERSION", 2)
    changed = identity_from(Settings())
    assert changed.pipeline_version == 2
    assert changed != base
    assert dataclasses.replace(changed, pipeline_version=1) == base
