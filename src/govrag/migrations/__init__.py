"""Schema migrations: numbered plain SQL files, applied in order by ``govrag db migrate`` (D4-09).

Each file of this package named ``NNNN_lower_case.sql`` is one migration, and the versions run 1,
2, … without a gap. ``migrate`` applies the missing ones to the schema the connection selects:
each file in its own transaction, under one advisory lock, recorded with the SHA-256 of its bytes
in the ledger ``schema_migrations`` of that schema. A file that was changed after it was applied,
or a ledger ahead of the files, stops ``migrate`` and every command that checks with
``require_current``. There is no ORM and no migration package (specification, section 4).

The ledger is always read in ``current_schema()`` and named through ``psycopg.sql.Identifier``; a
ledger that another schema of the search path holds is never trusted.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import psycopg
from psycopg import sql

LEDGER = "schema_migrations"
# The key of pg_advisory_xact_lock, one for every GovRAG migration: "govrag" in ASCII.
LOCK_KEY = 0x676F76726167
_FILE_NAME = re.compile(r"(\d{4})_[a-z][a-z0-9_]*\.sql")
_LOCK = "SELECT pg_advisory_xact_lock(%s)"
_CREATE_SCHEMA = sql.SQL("CREATE SCHEMA IF NOT EXISTS {}")
_CREATE_LEDGER = sql.SQL(
    "CREATE TABLE IF NOT EXISTS {} ("
    "version integer PRIMARY KEY, "
    "name text NOT NULL, "
    "sha256 text NOT NULL, "
    "applied_at timestamptz NOT NULL DEFAULT now())"
)
_READ_LEDGER = sql.SQL("SELECT version, name, sha256 FROM {} ORDER BY version")
_RECORD = sql.SQL("INSERT INTO {} (version, name, sha256) VALUES (%s, %s, %s)")
_WHERE_AM_I = (
    "SELECT current_schema(), EXISTS (SELECT 1 FROM information_schema.tables"
    " WHERE table_schema = current_schema() AND table_name = %s)"
)


class MigrationError(Exception):
    """The migrations cannot run, or the schema does not match them; one line, no driver text."""


class SchemaBehind(MigrationError):
    """The schema lacks migrations that this code needs."""


class SchemaAhead(MigrationError):
    """The ledger records a version that this code does not have."""


class MigrationChanged(MigrationError):
    """An applied migration's file is no longer the file that was applied."""


@dataclass(frozen=True)
class Migration:
    """One migration file: its version, file name, text, and the SHA-256 of its bytes."""

    version: int
    name: str
    sql: str
    sha256: str


@dataclass(frozen=True)
class LedgerRow:
    """One applied migration, as the ledger records it."""

    version: int
    name: str
    sha256: str


def available(directory: Path | None = None) -> list[Migration]:
    """The migrations of this package, or of ``directory``, in version order.

    Only files that end in ``.sql`` count. Each must be named ``NNNN_lower_case.sql``, and the
    versions must run 1, 2, … without a gap or a repeat.
    """
    source = resources.files(__name__) if directory is None else Path(directory)
    found = []
    for entry in source.iterdir():
        if not entry.name.endswith(".sql") or not entry.is_file():
            continue
        match = _FILE_NAME.fullmatch(entry.name)
        if match is None:
            raise MigrationError(
                f"the migration file {entry.name} is not named NNNN_lower_case.sql"
            )
        data = entry.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise MigrationError(f"the migration file {entry.name} is not UTF-8 text") from None
        found.append(
            Migration(
                version=int(match.group(1)),
                name=entry.name,
                sql=text,
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    found.sort(key=lambda migration: (migration.version, migration.name))
    if [migration.version for migration in found] != list(range(1, len(found) + 1)):
        names = ", ".join(migration.name for migration in found)
        raise MigrationError(
            f"the migration files must be numbered 1, 2, … without a gap or a repeat: {names}"
        )
    return found


def _where(conn: psycopg.Connection) -> tuple[str | None, bool]:
    """``current_schema()``, and whether that schema holds a ledger."""
    schema, has_ledger = conn.execute(_WHERE_AM_I, (LEDGER,)).fetchone()
    return schema, bool(has_ledger)


def _ledger_rows(conn: psycopg.Connection, schema: str) -> list[LedgerRow]:
    rows = conn.execute(_READ_LEDGER.format(sql.Identifier(schema, LEDGER))).fetchall()
    return [LedgerRow(version, name, sha256) for version, name, sha256 in rows]


def applied(conn: psycopg.Connection) -> list[LedgerRow]:
    """The ledger of ``current_schema()`` in version order; ``[]`` when that schema has none."""
    schema, has_ledger = _where(conn)
    if schema is None or not has_ledger:
        return []
    return _ledger_rows(conn, schema)


def _check_ledger(rows: list[LedgerRow], files: list[Migration], schema: str) -> None:
    """Every applied row must be the file of its version: ``SchemaAhead``, ``MigrationChanged``."""
    newest = max((row.version for row in rows), default=0)
    if newest > len(files):
        raise SchemaAhead(
            f"the database schema {schema} is at version {newest} and this code knows only "
            f"version {len(files)}: it was migrated by newer code"
        )
    if [row.version for row in rows] != list(range(1, len(rows) + 1)):
        raise MigrationError(
            f"the ledger {LEDGER} of the database schema {schema} does not hold the versions "
            "1, 2, … without a gap: it was edited by hand"
        )
    for row in rows:
        migration = files[row.version - 1]
        if (row.name, row.sha256) != (migration.name, migration.sha256):
            raise MigrationChanged(
                f"migration {migration.name} was changed after it was applied: the ledger of the "
                f"database schema {schema} records another name or SHA-256 for version "
                f"{row.version} - restore the file as it was applied, and put the change into a "
                "new migration"
            )


def migrate(conn: psycopg.Connection, *, schema: str) -> list[Migration]:
    """Apply the missing migrations to ``schema``, which the connection must select.

    ``schema`` is created when it does not exist. Each file runs in its own transaction under one
    advisory lock, so two runs at once take turns and a failed file leaves no row in the ledger.
    Returns the migrations applied now, in order; ``[]`` when the schema was current.
    """
    files = available()
    with conn.transaction():
        conn.execute(_LOCK, (LOCK_KEY,))
        conn.execute(_CREATE_SCHEMA.format(sql.Identifier(schema)))
    current, _ = _where(conn)
    if current != schema:
        raise MigrationError(
            f"the connection does not select the database schema {schema}: its search path "
            "must start with it"
        )
    ledger = sql.Identifier(schema, LEDGER)
    done: list[Migration] = []
    while True:
        with conn.transaction():
            conn.execute(_LOCK, (LOCK_KEY,))
            conn.execute(_CREATE_LEDGER.format(ledger))
            rows = _ledger_rows(conn, schema)
            _check_ledger(rows, files, schema)
            if len(rows) == len(files):
                return done
            migration = files[len(rows)]
            conn.execute(migration.sql)
            conn.execute(
                _RECORD.format(ledger), (migration.version, migration.name, migration.sha256)
            )
        done.append(migration)


def require_current(conn: psycopg.Connection, *, schema: str) -> int:
    """The version of ``schema``, if it is current; else ``SchemaBehind``, ``SchemaAhead`` or
    ``MigrationChanged``.

    A connection that does not select ``schema`` counts as version 0: the ledger of another schema
    on the search path is never read.
    """
    files = available()
    current, has_ledger = _where(conn)
    rows = _ledger_rows(conn, schema) if current == schema and has_ledger else []
    _check_ledger(rows, files, schema)
    if len(rows) < len(files):
        raise SchemaBehind(
            f"the database schema {schema} is at version {len(rows)} and this code needs "
            f"{len(files)} - run govrag db migrate"
        )
    return len(rows)
