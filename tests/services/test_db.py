"""``govrag db check`` and ``govrag.db`` (plan 02-03, Task 3).

The tests marked ``docker`` need the running services:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services
"""

from __future__ import annotations

import ast
import math
import re
import time
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from govrag import db

ROOT = Path(__file__).resolve().parents[2]
DB_SOURCE = ROOT / "src" / "govrag" / "db.py"
SENTINEL = "sentinel-db-password-7f3a"
HINT = "run the command through dotenvx (dotenvx run -q -f .env -- …)"
REPORT = [
    r"PostgreSQL 17\.\d+ on 127\.0\.0\.1:15432, database govrag",
    r"pgvector \d+\.\d+(\.\d+)?: extension present",
    r"scratch table govrag_db_check_[0-9a-f]{8}: 3 vectors of 1024 numbers written",
    r"nearest to the query by exact cosine distance: "
    r"id 1 \(0\.000000\), then id 3 \(0\.292893\), then id 2 \(1\.000000\)",
    r"scratch table dropped",
    r"db check passed",
]
needs_services = pytest.mark.usefixtures("services_up")


def _nonzero(vector: list[float]) -> dict[int, float]:
    return {index: value for index, value in enumerate(vector) if value != 0.0}


# --- default suite ------------------------------------------------------------------------------


def test_the_scratch_vectors_and_their_expected_order() -> None:
    pairs = db.scratch_vectors()
    assert [vector_id for vector_id, _ in pairs] == [1, 2, 3]
    assert [len(vector) for _, vector in pairs] == [1024, 1024, 1024]
    assert all(isinstance(value, float) for _, vector in pairs for value in vector)
    vectors = dict(pairs)
    half = 1 / math.sqrt(2)
    assert _nonzero(vectors[1]) == {0: 1.0}
    assert _nonzero(vectors[2]) == {1: 1.0}
    assert _nonzero(vectors[3]) == {0: pytest.approx(half), 1: pytest.approx(half)}
    assert db.query_vector() == vectors[1]
    distances = [db.cosine_distance(db.query_vector(), vectors[i]) for i in (1, 2, 3)]
    assert distances == pytest.approx([0.0, 1.0, 0.292893], abs=1e-6)
    assert db.EXPECTED_ORDER == [1, 3, 2]


def test_a_closed_port_gives_one_line(run_govrag, base_env, free_port) -> None:
    port = free_port()
    env = {**base_env, "POSTGRES_PORT": str(port), "POSTGRES_PASSWORD": SENTINEL}
    started = time.monotonic()
    result = run_govrag(["db", "check"], env=env, timeout=30)
    assert time.monotonic() - started < 15
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith(f"error: PostgreSQL does not answer on 127.0.0.1:{port}")
    assert SENTINEL not in result.stdout + result.stderr
    assert "Traceback" not in result.stderr


def test_no_password_names_the_variable(run_govrag, base_env) -> None:
    result = run_govrag(["db", "check"], env=base_env)
    assert result.returncode == 1
    assert result.stderr == f"error: POSTGRES_PASSWORD is not set: {HINT}\n"


def test_an_encrypted_password_names_the_variable(run_govrag, base_env) -> None:
    env = {**base_env, "POSTGRES_PASSWORD": "encrypted:BDmadeupvalue"}
    result = run_govrag(["db", "check"], env=env)
    assert result.returncode == 1
    assert result.stderr == f"error: POSTGRES_PASSWORD is still encrypted: {HINT}\n"
    assert "BDmadeupvalue" not in result.stdout + result.stderr


def _is_text_formatting(node: ast.AST) -> bool:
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


def test_the_sql_is_never_assembled_from_text() -> None:
    source = DB_SOURCE.read_text(encoding="utf-8")
    assert "postgresql://" not in source
    assert "CREATE INDEX" not in source
    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    executes = [
        call
        for call in calls
        if isinstance(call.func, ast.Attribute) and call.func.attr in {"execute", "executemany"}
    ]
    assert len(executes) >= 5
    assembled = [
        ast.unparse(call)
        for call in executes
        for argument in [*call.args, *(keyword.value for keyword in call.keywords)]
        if any(_is_text_formatting(node) for node in ast.walk(argument))
    ]
    assert assembled == []
    connects = [
        call
        for call in calls
        if isinstance(call.func, ast.Attribute)
        and call.func.attr == "connect"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "psycopg"
    ]
    assert len(connects) == 1
    assert connects[0].args == []
    assert "password" in {keyword.arg for keyword in connects[0].keywords}


# --- on the running database (marked docker) ----------------------------------------------------


@pytest.fixture
def conn(held_secret) -> Iterator[psycopg.Connection]:
    # A failed connect is reported by name only: psycopg keeps the password in its arguments.
    try:
        connection = psycopg.connect(
            host="127.0.0.1",
            port=15432,
            user="govrag",
            dbname="govrag",
            password=held_secret("POSTGRES_PASSWORD"),
            connect_timeout=5,
            autocommit=True,
        )
    except psycopg.Error as exc:
        pytest.fail(f"PostgreSQL did not take the connection ({type(exc).__name__})", pytrace=False)
    with connection:
        yield connection


def _scratch_tables(connection: psycopg.Connection) -> list[str]:
    rows = connection.execute(
        "SELECT relname FROM pg_class WHERE relname LIKE %s", ("govrag\\_db\\_check\\_%",)
    ).fetchall()
    return [row[0] for row in rows]


@pytest.mark.docker
@needs_services
def test_db_check_passes_on_the_running_database(run_govrag, docker_env) -> None:
    result = run_govrag(["db", "check"], env=docker_env)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == len(REPORT), lines
    mismatched = [
        line for line, pattern in zip(lines, REPORT, strict=True) if not re.fullmatch(pattern, line)
    ]
    assert mismatched == []


@pytest.mark.docker
@needs_services
def test_db_check_leaves_no_table_behind(run_govrag, docker_env, conn) -> None:
    result = run_govrag(["db", "check"], env=docker_env)
    assert result.returncode == 0
    assert _scratch_tables(conn) == []
    assert conn.execute(
        "SELECT count(*) FROM pg_extension WHERE extname = 'vector'"
    ).fetchone() == (1,)


@pytest.mark.docker
@needs_services
def test_two_runs_in_a_row_both_pass(run_govrag, docker_env) -> None:
    results = [run_govrag(["db", "check"], env=docker_env) for _ in range(2)]
    assert [result.returncode for result in results] == [0, 0]
    assert [result.stdout.splitlines()[-1] for result in results] == ["db check passed"] * 2


@pytest.mark.docker
@needs_services
def test_a_wrong_password_is_refused_in_one_line(run_govrag, docker_env) -> None:
    wrong = "wrong-made-up-password-1b2c"
    result = run_govrag(["db", "check"], env=docker_env | {"POSTGRES_PASSWORD": wrong})
    assert result.returncode == 1
    assert result.stderr == (
        "error: PostgreSQL refused the login for user govrag on 127.0.0.1:15432\n"
    )
    assert wrong not in result.stdout + result.stderr


@pytest.mark.docker
@needs_services
def test_a_wrong_order_raises_and_still_drops_the_table(conn) -> None:
    with pytest.raises(db.DbCheckError, match="order"):
        db.run_check(conn, expected_order=[2, 3, 1])
    assert _scratch_tables(conn) == []
