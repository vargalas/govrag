"""Throwaway schemas on the development database, for the docker tests of Phase 4 (D4-13).

A docker test that writes to PostgreSQL writes into a schema ``govrag_test_<8 hex digits>`` and
drops it again, so nothing of a test lands in ``public``. tests/services/test_zz_leftovers.py
checks at the end of a run that no such schema is left; ``drop_scratch_schemas`` removes them.

A plain module: the fixtures that use it are in tests/services/conftest.py. Names go into SQL
through ``psycopg.sql.Identifier`` and values as parameters.
"""

from __future__ import annotations

import secrets
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
import pytest
from psycopg import sql

SCRATCH_PREFIX = "govrag_test_"
HOST = "127.0.0.1"
PORT = 15432
USER = "govrag"
DATABASE = "govrag"


def connect(password: str, *, schema: str | None = None) -> psycopg.Connection:
    """An autocommit connection as govrag; with ``schema`` its search path is that, then public."""
    # A failed connect is reported by its class only: psycopg keeps the password in its arguments.
    try:
        conn = psycopg.connect(
            host=HOST,
            port=PORT,
            user=USER,
            dbname=DATABASE,
            password=password,
            connect_timeout=5,
            autocommit=True,
        )
    except psycopg.Error as error:
        reason = f"PostgreSQL did not take the connection ({type(error).__name__})"
        pytest.fail(reason, pytrace=False)
    if schema is not None:
        try:
            conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
        except BaseException:
            conn.close()
            raise
    return conn


def _drop(conn: psycopg.Connection, name: str) -> None:
    if not name.startswith(SCRATCH_PREFIX):
        raise ValueError("only a schema whose name starts with govrag_test_ is dropped")
    conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(name)))


@contextmanager
def scratch_schema(password: str) -> Iterator[str]:
    """Create ``govrag_test_<8 hex digits>``, yield its name, and drop it, also after an error."""
    name = SCRATCH_PREFIX + secrets.token_hex(4)
    with connect(password) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(name)))
    try:
        yield name
    finally:
        with connect(password) as conn:
            _drop(conn, name)


def table_counts(conn: psycopg.Connection, schema: str) -> dict[str, int]:
    """The number of rows of every table of ``schema``, by table name; ``{}`` when it has none."""
    rows = conn.execute(
        "SELECT table_name FROM information_schema.tables"
        " WHERE table_schema = %s AND table_type = 'BASE TABLE' ORDER BY table_name",
        (schema,),
    ).fetchall()
    counts = {}
    for (table,) in rows:
        query = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(schema, table))
        counts[table] = conn.execute(query).fetchone()[0]
    return counts


def scratch_schemas(conn: psycopg.Connection) -> list[str]:
    """The names of the throwaway schemas that exist now, sorted."""
    rows = conn.execute(
        "SELECT nspname FROM pg_namespace WHERE starts_with(nspname, %s) ORDER BY nspname",
        (SCRATCH_PREFIX,),
    ).fetchall()
    return [name for (name,) in rows]


def drop_scratch_schemas(conn: psycopg.Connection) -> list[str]:
    """Drop every throwaway schema, and nothing else; returns the names it dropped."""
    names = scratch_schemas(conn)
    for name in names:
        _drop(conn, name)
    return names
