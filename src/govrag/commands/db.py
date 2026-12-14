"""``govrag db``: the development database.

``check`` proves on the running database that pgvector works, then cleans up. ``migrate`` applies
the numbered SQL migrations to the schema of ``GOVRAG_DB_SCHEMA`` (D4-09).
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from govrag.cli import CommandError

if TYPE_CHECKING:
    from govrag.config import Settings
    from govrag.telemetry import Telemetry


def register(subparsers: argparse._SubParsersAction) -> None:
    database = subparsers.add_parser(
        "db", help="the development database (PostgreSQL with pgvector)"
    )
    actions = database.add_subparsers(title="actions", metavar="<action>")
    actions.required = True
    check = actions.add_parser(
        "check",
        help="write three vectors to a scratch table, search them exactly, drop the table",
    )
    check.set_defaults(func=_check)
    migrate = actions.add_parser(
        "migrate",
        help="apply the numbered SQL migrations to the schema of GOVRAG_DB_SCHEMA",
    )
    migrate.set_defaults(func=_migrate)


def _check(args: argparse.Namespace) -> int:
    from govrag import telemetry
    from govrag.config import ConfigError, load_settings

    try:
        settings = load_settings()
        settings.postgres_password_value()
        run_telemetry = telemetry.start("cli", settings, metrics=False)
    except ConfigError as error:
        raise CommandError(str(error)) from None
    try:
        with run_telemetry.command("db.check"):
            return _run_check(settings)
    finally:
        run_telemetry.shutdown()


def _run_check(settings: Settings) -> int:
    import psycopg

    from govrag import db

    # One line of our own wording per failure (db.describe_error); the driver's text is never shown.
    try:
        with db.connect(settings) as conn:
            lines = db.run_check(conn)
    except db.DbCheckError as error:
        raise CommandError(str(error)) from None
    except psycopg.Error as error:
        raise CommandError(db.describe_error(error, settings, doing="the check")) from None

    for line in lines:
        print(line)
    return 0


def _migrate(args: argparse.Namespace) -> int:
    from govrag import telemetry
    from govrag.config import ConfigError, load_settings

    try:
        settings = load_settings()
        settings.postgres_password_value()
        run_telemetry = telemetry.start("cli", settings, metrics=False)
    except ConfigError as error:
        raise CommandError(str(error)) from None
    try:
        with run_telemetry.command("db.migrate"):
            return _run_migrate(settings, run_telemetry)
    finally:
        run_telemetry.shutdown()


def _run_migrate(settings: Settings, run_telemetry: Telemetry) -> int:
    import psycopg

    from govrag import db, migrations

    schema = settings.db_schema
    # One line of our own wording per failure (db.describe_error); the driver's text is never shown.
    try:
        with db.connect(settings) as conn:
            done = migrations.migrate(conn, schema=schema)
            version = migrations.require_current(conn, schema=schema)
        known = len(migrations.available())
    except migrations.MigrationError as error:
        raise CommandError(str(error)) from None
    except psycopg.Error as error:
        raise CommandError(db.describe_error(error, settings, doing="the migration")) from None

    run_telemetry.event("db.migrated", count=len(done))
    if not done:
        print(f"schema {schema}: version {version} of {known}, nothing to apply")
        return 0
    print(f"schema {schema}: version {version - len(done)} of {known}")
    for migration in done:
        print(f"applied {migration.name} (SHA-256 {migration.sha256[:12]}…)")
    print(f"schema {schema}: version {version} of {known}")
    return 0
