"""The schema setting and the throwaway-schema helpers (plan 04-01, Task 2; D4-13).

Every test here needs the running services:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_schema_setting.py
"""

from __future__ import annotations

import re

import pytest
from test_db import REPORT  # the six lines of govrag db check, pinned in tests/services/test_db.py

import db_helpers
from govrag import db
from govrag.config import load_settings

needs_services = pytest.mark.usefixtures("services_up")
pytestmark = [pytest.mark.docker, needs_services]


def test_17_the_fixture_yields_a_throwaway_schema(scratch_schema: str, admin_conn) -> None:
    assert re.fullmatch(r"govrag_test_[0-9a-f]{8}", scratch_schema)
    assert scratch_schema in db_helpers.scratch_schemas(admin_conn)


def test_18_the_schema_is_dropped_also_when_the_body_raises(held_secret, admin_conn) -> None:
    with pytest.raises(RuntimeError, match="made-up failure"):
        with db_helpers.scratch_schema(held_secret("POSTGRES_PASSWORD")) as name:
            assert name in db_helpers.scratch_schemas(admin_conn)
            raise RuntimeError("made-up failure")
    assert name not in db_helpers.scratch_schemas(admin_conn)


def test_19_connect_selects_the_configured_schema(
    monkeypatch: pytest.MonkeyPatch, held_secret, scratch_schema: str
) -> None:
    for name, value in {
        "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": "15432",
        "POSTGRES_USER": "govrag",
        "POSTGRES_DB": "govrag",
        "GOVRAG_DB_SCHEMA": scratch_schema,
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("POSTGRES_PASSWORD", held_secret("POSTGRES_PASSWORD"))
    settings = load_settings()
    with db.connect(settings) as conn:
        current = conn.execute("SELECT current_schema()").fetchone()[0]
        search_path = conn.execute("SHOW search_path").fetchone()[0]
    assert current == scratch_schema
    schemas = [part.strip().strip('"') for part in search_path.split(",")]
    assert scratch_schema in schemas and "public" in schemas, search_path
    assert schemas.index(scratch_schema) < schemas.index("public"), search_path


def test_20_db_check_runs_in_the_scratch_schema_and_leaves_nothing(
    run_govrag, scratch_env, scratch_schema: str, admin_conn
) -> None:
    result = run_govrag(["db", "check"], env=scratch_env)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == len(REPORT), lines
    mismatched = [
        line for line, pattern in zip(lines, REPORT, strict=True) if not re.fullmatch(pattern, line)
    ]
    assert mismatched == []
    left = admin_conn.execute(
        "SELECT n.nspname, c.relname FROM pg_class c"
        " JOIN pg_namespace n ON n.oid = c.relnamespace"
        " WHERE n.nspname = ANY(%s) AND c.relname LIKE %s",
        ([scratch_schema, "public"], "govrag\\_db\\_check\\_%"),
    ).fetchall()
    assert left == []


def test_21_table_counts_reads_every_table_of_a_schema(
    scratch_conn, scratch_schema: str, admin_conn
) -> None:
    assert db_helpers.table_counts(admin_conn, scratch_schema) == {}
    scratch_conn.execute("CREATE TABLE counted (id integer NOT NULL)")
    scratch_conn.execute("INSERT INTO counted (id) VALUES (1), (2)")
    scratch_conn.execute("CREATE TABLE still_empty (id integer NOT NULL)")
    assert db_helpers.table_counts(admin_conn, scratch_schema) == {"counted": 2, "still_empty": 0}
