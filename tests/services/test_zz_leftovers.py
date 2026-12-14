"""Nothing of a test stays in the development database (plan 04-01, Task 2; D4-13).

The file name sorts last, so a run of tests/services ends with these checks:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_zz_leftovers.py

A docker test writes into a throwaway schema whose name starts with govrag_test_ and drops it;
the index in ``public`` never holds a test vector, a test model or a stand-in reply.
"""

from __future__ import annotations

import pytest

import db_helpers

needs_services = pytest.mark.usefixtures("services_up")
pytestmark = [pytest.mark.docker, needs_services]


def _exists(conn, table: str) -> bool:
    return conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()[0] is not None


def test_22_no_throwaway_schema_is_left(admin_conn) -> None:
    assert db_helpers.SCRATCH_PREFIX == "govrag_test_"
    left = db_helpers.scratch_schemas(admin_conn)
    assert left == [], (
        f"throwaway schemas were left behind: {', '.join(left)}. "
        "db_helpers.drop_scratch_schemas(conn) removes them"
    )


def test_23_the_public_index_holds_no_test_row(admin_conn) -> None:
    found = {}
    if _exists(admin_conn, "public.vector_indexes"):
        found["public.vector_indexes"] = admin_conn.execute(
            "SELECT count(*) FROM public.vector_indexes"
            " WHERE starts_with(embed_model, %s) OR embed_backend = %s",
            ("govrag-test", "stand-in"),
        ).fetchone()[0]
    if _exists(admin_conn, "public.ingest_runs"):
        found["public.ingest_runs"] = admin_conn.execute(
            "SELECT count(*) FROM public.ingest_runs WHERE strpos(reported_model, %s) > 0",
            ("govrag-dummy",),
        ).fetchone()[0]
    assert {table: rows for table, rows in found.items() if rows} == {}
