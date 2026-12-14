"""Migrations, the schema of the corpus index, and ``govrag db migrate`` (plan 04-01, Task 3).

Tests 24 to 29 are in the default suite. The tests marked ``docker`` need the running services and
write into throwaway schemas only (D4-13):
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_migrations.py
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import re
import secrets
from pathlib import Path
from types import ModuleType

import psycopg
import pytest
from psycopg import errors, sql

import db_helpers

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "govrag"
SQL_FILE = SRC / "migrations" / "0001_corpus_index.sql"
NAME = "0001_corpus_index.sql"
TABLES = {
    "schema_migrations",
    "vector_indexes",
    "ingest_runs",
    "page_versions",
    "vectors",
    "chunks",
}
MADE_UP_PASSWORD = "made-up-password-for-a-migrate-test"
needs_services = pytest.mark.usefixtures("services_up")


@pytest.fixture
def migrations() -> ModuleType:
    # Imported by each test, not at the top: before the package existed, every test that needs it
    # failed on its own import, and test 27 still ran on the code that was there.
    return importlib.import_module("govrag.migrations")


def _no_answer(port: int) -> str:
    return (
        f"PostgreSQL does not answer on 127.0.0.1:{port} - start it with scripts/dev-services.sh up"
    )


# --- default suite -----------------------------------------------------------------------------


def test_24_the_package_holds_one_migration(migrations: ModuleType) -> None:
    (migration,) = migrations.available()
    assert (migration.version, migration.name) == (1, NAME)
    assert migration.sha256 == hashlib.sha256(SQL_FILE.read_bytes()).hexdigest()
    assert migration.sql == SQL_FILE.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "names",
    [
        ["0001_a.sql", "0003_b.sql"],
        ["0001_a.sql", "0001_b.sql"],
        ["0001_a.sql", "0002-b.sql"],
        ["0001_A.sql"],
        ["1_a.sql"],
        ["0002_a.sql"],
    ],
    ids=["gap", "two-of-one-version", "hyphen", "upper-case", "short-number", "not-from-1"],
)
def test_25_a_bad_set_of_files_is_refused(
    migrations: ModuleType, tmp_path: Path, names: list[str]
) -> None:
    for name in names:
        (tmp_path / name).write_text("SELECT 1;\n", encoding="utf-8")
    with pytest.raises(migrations.MigrationError):
        migrations.available(directory=tmp_path)


def test_25_files_that_do_not_end_in_sql_are_ignored(
    migrations: ModuleType, tmp_path: Path
) -> None:
    (tmp_path / "0002_second.sql").write_text("SELECT 2;\n", encoding="utf-8")
    (tmp_path / "0001_first.sql").write_text("SELECT 1;\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("notes\n", encoding="utf-8")
    (tmp_path / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "0003_draft.sql.orig").write_text("SELECT 3;\n", encoding="utf-8")
    found = migrations.available(directory=tmp_path)
    assert [(item.version, item.name) for item in found] == [
        (1, "0001_first.sql"),
        (2, "0002_second.sql"),
    ]
    assert found[1].sha256 == hashlib.sha256(b"SELECT 2;\n").hexdigest()


def test_26_the_migration_text_builds_no_approximate_index() -> None:
    text = SQL_FILE.read_text(encoding="utf-8")
    assert "vector(1024)" in text
    assert [word for word in ("hnsw", "ivfflat", "drop") if word in text.lower()] == []
    statements_text = "\n".join(line.split("--", 1)[0] for line in text.splitlines())
    # No schema name before a table name: the statements hold no qualified name at all.
    assert re.findall(r"\b\w+\s*\.\s*\w+", statements_text) == []
    # The only schema the file names is public, for the extension.
    statements = [part.strip() for part in statements_text.split(";") if part.strip()]
    naming_a_schema = [part for part in statements if re.search(r"\bSCHEMA\b", part, re.I)]
    assert naming_a_schema == ["CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public"]


def _is_text_formatting(node: ast.AST) -> bool:
    # The rule of tests/services/test_db.py: an f-string, a % operation or "…".format(…).
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
        and isinstance(node.func.value, ast.Constant)
        and isinstance(node.func.value.value, str)
    )


def test_27_the_rule_that_no_sql_is_assembled_from_text() -> None:
    # Plans 04-04, 04-06 and 04-07 select this test with -k "assembled or rule".
    files = sorted(
        path for path in SRC.rglob("*") if path.is_file() and "__pycache__" not in path.parts
    )
    modules = [path for path in files if path.suffix == ".py"]
    assert len(modules) >= 10
    assembled = []
    for path in modules:
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr in {"execute", "executemany"}
            ):
                continue
            arguments = [*call.args, *(keyword.value for keyword in call.keywords)]
            if any(_is_text_formatting(node) for arg in arguments for node in ast.walk(arg)):
                assembled.append(f"{path.relative_to(ROOT)}: {ast.unparse(call)}")
    assert assembled == []
    contents = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in files}
    assert [name for name, data in contents.items() if b"postgresql://" in data] == []
    connecting = [name for name, data in contents.items() if b"psycopg.connect(" in data]
    assert connecting == ["src/govrag/db.py"]


def test_28_db_migrate_against_a_closed_port_gives_one_line(
    run_govrag, base_env: dict[str, str], free_port
) -> None:
    port = free_port()
    env = {**base_env, "POSTGRES_PORT": str(port), "POSTGRES_PASSWORD": MADE_UP_PASSWORD}
    result = run_govrag(["db", "migrate"], env=env, timeout=30)
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == f"error: {_no_answer(port)}\n"


def test_29_db_lists_check_and_migrate(run_govrag, base_env: dict[str, str]) -> None:
    helped = run_govrag(["db", "migrate", "--help"], env=base_env)
    assert helped.returncode == 0, helped.stderr
    listed = run_govrag(["db", "--help"], env=base_env)
    assert listed.returncode == 0, listed.stderr
    actions = re.findall(r"^ {4}([a-z]+) ", listed.stdout, re.MULTILINE)
    assert {"check", "migrate"} <= set(actions), listed.stdout


# --- on the running database, in throwaway schemas (marked docker) ------------------------------


def _ledger(schema: str) -> sql.Composed:
    return sql.SQL("{}").format(sql.Identifier(schema, "schema_migrations"))


def _change_the_recorded_sha256(conn: psycopg.Connection, schema: str) -> None:
    conn.execute(
        sql.SQL("UPDATE {} SET sha256 = %s WHERE version = 1").format(_ledger(schema)), ("0" * 64,)
    )


@pytest.mark.docker
@needs_services
def test_30_migrate_builds_the_corpus_index(
    migrations: ModuleType, scratch_conn, scratch_schema: str, admin_conn
) -> None:
    done = migrations.migrate(scratch_conn, schema=scratch_schema)
    assert done == migrations.available()
    expected = {table: 1 if table == "schema_migrations" else 0 for table in TABLES}
    assert db_helpers.table_counts(admin_conn, scratch_schema) == expected
    (migration,) = done
    rows = admin_conn.execute(
        sql.SQL("SELECT version, name, sha256 FROM {}").format(_ledger(scratch_schema))
    ).fetchall()
    assert rows == [(1, NAME, migration.sha256)]


@pytest.mark.docker
@needs_services
def test_31_a_second_migrate_applies_nothing(
    migrations: ModuleType, scratch_conn, scratch_schema: str, admin_conn
) -> None:
    migrations.migrate(scratch_conn, schema=scratch_schema)
    assert migrations.migrate(scratch_conn, schema=scratch_schema) == []
    assert db_helpers.table_counts(admin_conn, scratch_schema)["schema_migrations"] == 1


@pytest.mark.docker
@needs_services
def test_32_require_current_names_the_command_while_the_schema_is_behind(
    migrations: ModuleType, scratch_conn, scratch_schema: str
) -> None:
    with pytest.raises(migrations.SchemaBehind) as excinfo:
        migrations.require_current(scratch_conn, schema=scratch_schema)
    assert str(excinfo.value) == (
        f"the database schema {scratch_schema} is at version 0 and this code needs 1 "
        "- run govrag db migrate"
    )
    migrations.migrate(scratch_conn, schema=scratch_schema)
    assert migrations.require_current(scratch_conn, schema=scratch_schema) == 1


@pytest.mark.docker
@needs_services
def test_33_the_ledger_of_another_schema_on_the_path_is_never_trusted(
    migrations: ModuleType, held_secret, scratch_conn, scratch_schema: str
) -> None:
    migrations.migrate(scratch_conn, schema=scratch_schema)  # A, migrated
    password = held_secret("POSTGRES_PASSWORD")
    with db_helpers.scratch_schema(password) as empty:  # B, empty
        with db_helpers.connect(password) as conn:
            path = sql.SQL("SET search_path TO {}, {}")
            conn.execute(path.format(sql.Identifier(empty), sql.Identifier(scratch_schema)))
            assert migrations.applied(conn) == []
            with pytest.raises(migrations.SchemaBehind):
                migrations.require_current(conn, schema=empty)


@pytest.mark.docker
@needs_services
def test_34_a_changed_applied_file_stops_migrate_and_require_current(
    migrations: ModuleType, scratch_conn, scratch_schema: str
) -> None:
    migrations.migrate(scratch_conn, schema=scratch_schema)
    _change_the_recorded_sha256(scratch_conn, scratch_schema)
    with pytest.raises(migrations.MigrationChanged, match=re.escape(NAME)):
        migrations.migrate(scratch_conn, schema=scratch_schema)
    with pytest.raises(migrations.MigrationChanged, match=re.escape(NAME)):
        migrations.require_current(scratch_conn, schema=scratch_schema)


@pytest.mark.docker
@needs_services
def test_35_a_newer_version_in_the_ledger_stops_migrate_and_require_current(
    migrations: ModuleType, scratch_conn, scratch_schema: str
) -> None:
    migrations.migrate(scratch_conn, schema=scratch_schema)
    scratch_conn.execute(
        sql.SQL("INSERT INTO {} (version, name, sha256) VALUES (%s, %s, %s)").format(
            _ledger(scratch_schema)
        ),
        (2, "0002_from_newer_code.sql", "1" * 64),
    )
    with pytest.raises(migrations.SchemaAhead):
        migrations.migrate(scratch_conn, schema=scratch_schema)
    with pytest.raises(migrations.SchemaAhead):
        migrations.require_current(scratch_conn, schema=scratch_schema)


@pytest.mark.docker
@needs_services
def test_36_migrate_creates_a_schema_that_does_not_exist_yet(
    migrations: ModuleType, held_secret, admin_conn
) -> None:
    password = held_secret("POSTGRES_PASSWORD")
    name = db_helpers.SCRATCH_PREFIX + secrets.token_hex(4)
    try:
        assert name not in db_helpers.scratch_schemas(admin_conn)
        with db_helpers.connect(password, schema=name) as conn:
            assert [item.version for item in migrations.migrate(conn, schema=name)] == [1]
            assert migrations.require_current(conn, schema=name) == 1
        assert name in db_helpers.scratch_schemas(admin_conn)
    finally:
        admin_conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(name)))


@pytest.mark.docker
@needs_services
def test_37_vectors_have_1024_numbers_and_no_approximate_index(
    migrations: ModuleType, scratch_conn, scratch_schema: str, admin_conn
) -> None:
    migrations.migrate(scratch_conn, schema=scratch_schema)
    (column_type,) = admin_conn.execute(
        "SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a"
        " JOIN pg_class c ON c.oid = a.attrelid JOIN pg_namespace n ON n.oid = c.relnamespace"
        " WHERE n.nspname = %s AND c.relname = 'vectors' AND a.attname = 'embedding'",
        (scratch_schema,),
    ).fetchone()
    assert column_type == "vector(1024)"
    indexes = dict(
        admin_conn.execute(
            "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = %s", (scratch_schema,)
        ).fetchall()
    )
    # Migration 0001 makes nine: six primary keys, two unique constraints, one partial index.
    assert len(indexes) >= 9
    assert "page_versions_one_current" in indexes
    assert [name for name, text in indexes.items() if re.search(r"hnsw|ivfflat", text, re.I)] == []


def _index_row(conn: psycopg.Connection, *, embed_dim: int = 1024) -> int:
    return conn.execute(
        "INSERT INTO vector_indexes (embed_model, embed_backend, served_by, embed_dim,"
        " pipeline_version, chunk_max_words, chunk_heading_break_words, chunk_min_words)"
        " VALUES (%s, %s, %s, %s, 1, 250, 100, 40) RETURNING id",
        ("govrag-test-model", "stand-in", "127.0.0.1:18080", embed_dim),
    ).fetchone()[0]


def _current_version(conn: psycopg.Connection, index_id: int, run_id: int) -> int:
    return conn.execute(
        "INSERT INTO page_versions (index_id, source_id, fingerprint, file_sha256, title, address,"
        " publishing_office, licence, topics, date_fetched, status, created_run_id)"
        " VALUES (%s, 'p01', %s, %s, 'A made-up page', 'https://www.gov.uk/made-up',"
        " 'A made-up office', 'Open Government Licence v3.0', %s, '2026-12-12', 'current', %s)"
        " RETURNING id",
        (index_id, "f" * 64, "e" * 64, ["renewal"], run_id),
    ).fetchone()[0]


@pytest.mark.docker
@needs_services
def test_38_the_constraints_of_the_tables_hold(
    migrations: ModuleType, scratch_conn, scratch_schema: str
) -> None:
    migrations.migrate(scratch_conn, schema=scratch_schema)
    index_id = _index_row(scratch_conn)
    run_id = scratch_conn.execute(
        "INSERT INTO ingest_runs (index_id, status, started_at, corpus_hash, report)"
        " VALUES (%s, 'running', now(), %s, '{}') RETURNING id",
        (index_id, "c" * 64),
    ).fetchone()[0]
    version_id = _current_version(scratch_conn, index_id, run_id)
    with pytest.raises(errors.UniqueViolation) as second_current:
        _current_version(scratch_conn, index_id, run_id)
    assert second_current.value.diag.constraint_name == "page_versions_one_current"
    with pytest.raises(errors.ForeignKeyViolation) as no_vector:
        scratch_conn.execute(
            "INSERT INTO chunks (page_version_id, position, index_id, chunk_id, embed_sha256,"
            " text, words, part_title, address, heading_path)"
            " VALUES (%s, 0, %s, 'p01-0123456789ab', %s, 'Made-up text.', 2, '',"
            " 'https://www.gov.uk/made-up', %s)",
            (version_id, index_id, "d" * 64, []),
        )
    assert no_vector.value.diag.constraint_name == "chunks_have_a_vector"
    with pytest.raises(errors.CheckViolation) as wrong_size:
        _index_row(scratch_conn, embed_dim=768)
    assert wrong_size.value.diag.constraint_name == "vector_indexes_embed_dim_check"


@pytest.mark.docker
@needs_services
def test_39_db_migrate_prints_its_lines_and_runs_once(
    migrations: ModuleType, run_govrag, scratch_env, scratch_schema: str
) -> None:
    (migration,) = migrations.available()
    first = run_govrag(["db", "migrate"], env=scratch_env)
    assert first.returncode == 0, first.stderr
    assert first.stderr == ""
    assert first.stdout.splitlines() == [
        f"schema {scratch_schema}: version 0 of 1",
        f"applied {NAME} (SHA-256 {migration.sha256[:12]}…)",
        f"schema {scratch_schema}: version 1 of 1",
    ]
    second = run_govrag(["db", "migrate"], env=scratch_env)
    assert second.returncode == 0, second.stderr
    assert second.stdout.splitlines() == [
        f"schema {scratch_schema}: version 1 of 1, nothing to apply"
    ]


@pytest.mark.docker
@needs_services
def test_40_db_migrate_stops_on_a_changed_file(
    migrations: ModuleType, run_govrag, scratch_env, scratch_conn, scratch_schema: str
) -> None:
    migrations.migrate(scratch_conn, schema=scratch_schema)
    _change_the_recorded_sha256(scratch_conn, scratch_schema)
    result = run_govrag(["db", "migrate"], env=scratch_env)
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert len(lines) == 1, lines
    assert lines[0].startswith(f"error: migration {NAME} was changed after it was applied")


@pytest.mark.docker
@needs_services
def test_41_db_migrate_sends_one_command_span_and_one_finished_event(
    run_govrag, scratch_env, otlp_recorder, held_secret
) -> None:
    env = scratch_env | {"GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    result = run_govrag(["db", "migrate"], env=env)
    assert result.returncode == 0, result.stderr
    spans = otlp_recorder.spans()
    assert [(span["name"], span["command"]) for span in spans] == [("command", "db.migrate")]
    records = otlp_recorder.log_records()
    finished = [record for record in records if record["body"] == "command.finished"]
    assert [(record["command"], record["outcome"]) for record in finished] == [("db.migrate", "ok")]
    assert [record["count"] for record in records if record["body"] == "db.migrated"] == [1]
    leaked = held_secret("POSTGRES_PASSWORD").encode() in otlp_recorder.raw()
    assert not leaked, "the PostgreSQL password reached the telemetry"
