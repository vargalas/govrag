"""One wording for PostgreSQL failures (plan 04-01, Task 1; finding M8, D4-18).

Tests 1 to 7 need no database. The tests marked ``docker`` need the running services:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_db_wording.py
"""

from __future__ import annotations

import re

import psycopg
import pytest
from psycopg import errors
from test_db import REPORT  # the six lines of govrag db check, pinned in tests/services/test_db.py

from govrag import db
from govrag.config import Settings, load_settings

WHERE = "127.0.0.1:15432"
REFUSED = f"PostgreSQL refused the login for user govrag on {WHERE}"
NO_DATABASE = f"PostgreSQL on {WHERE} has no database govrag_nope"
NO_ANSWER = f"PostgreSQL does not answer on {WHERE} - start it with scripts/dev-services.sh up"
SENTINEL = "sentinel-driver-text"
# What libpq puts before the server's own message when a connection fails.
DRIVER_PREFIX = 'connection failed: connection to server at "127.0.0.1", port 15432 failed: '
LOGIN_TEXT = 'FATAL:  password authentication failed for user "govrag"'
DATABASE_TEXT = 'FATAL:  database "govrag_nope" does not exist'
HINT = "\n\tIs the server running on that host and accepting TCP/IP connections?"
needs_services = pytest.mark.usefixtures("services_up")


def _driver(text: str) -> psycopg.OperationalError:
    """A failed connect as psycopg raises it: a plain OperationalError that holds text only."""
    return psycopg.OperationalError(DRIVER_PREFIX + text)


NO_ANSWER_ERRORS = {
    "connection-refused": _driver("Connection refused" + HINT),
    "timeout-expired": _driver("timeout expired"),
    "no-route-to-host": _driver("No route to host" + HINT),
    # The class alone decides: its text matches none of the text rules.
    "connection-timeout": errors.ConnectionTimeout(SENTINEL),
}
CODES = {
    "28P01": REFUSED,
    "28000": REFUSED,
    "3D000": NO_DATABASE,
    "08006": NO_ANSWER,
    "08001": NO_ANSWER,
    "57P01": NO_ANSWER,
    "57P02": NO_ANSWER,
    "57P03": NO_ANSWER,
}
# (error, doing, expected line) for every case of tests 1 to 6; test 7 reads them all.
CASES = [
    (_driver(LOGIN_TEXT), "the check", REFUSED),
    (_driver(DATABASE_TEXT), "the check", NO_DATABASE),
    *[(error, "the check", NO_ANSWER) for error in NO_ANSWER_ERRORS.values()],
    (
        _driver(f"FATAL:  {SENTINEL}"),
        "the check",
        f"PostgreSQL stopped the check on {WHERE} (SQLSTATE unknown)",
    ),
    *[(errors.lookup(code)("x"), "the check", line) for code, line in CODES.items()],
    (
        errors.lookup("42P01")("x"),
        "the migration",
        f"PostgreSQL stopped the migration on {WHERE} (SQLSTATE 42P01)",
    ),
]


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    values = {
        "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": "15432",
        "POSTGRES_USER": "govrag",
        "POSTGRES_DB": "govrag_nope",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return load_settings()


# --- default suite: describe_error ------------------------------------------------------------


def test_1_a_failed_password_is_a_refused_login(settings: Settings) -> None:
    assert db.describe_error(_driver(LOGIN_TEXT), settings, doing="the check") == REFUSED


def test_2_an_unknown_database_is_named(settings: Settings) -> None:
    assert db.describe_error(_driver(DATABASE_TEXT), settings, doing="the check") == NO_DATABASE


@pytest.mark.parametrize("error", NO_ANSWER_ERRORS.values(), ids=NO_ANSWER_ERRORS.keys())
def test_3_a_server_that_does_not_answer(settings: Settings, error: psycopg.Error) -> None:
    assert db.describe_error(error, settings, doing="the check") == NO_ANSWER


def test_4_any_other_failure_without_a_code_is_unknown(settings: Settings) -> None:
    line = db.describe_error(_driver(f"FATAL:  {SENTINEL}"), settings, doing="the check")
    assert line == f"PostgreSQL stopped the check on {WHERE} (SQLSTATE unknown)"
    assert SENTINEL not in line


@pytest.mark.parametrize(("code", "expected"), CODES.items(), ids=CODES.keys())
def test_5_an_error_with_a_sqlstate_is_read_by_its_code(
    settings: Settings, code: str, expected: str
) -> None:
    error = errors.lookup(code)("x")
    assert error.sqlstate == code
    assert db.describe_error(error, settings, doing="the check") == expected


def test_6_any_other_code_is_named(settings: Settings) -> None:
    line = db.describe_error(errors.lookup("42P01")("x"), settings, doing="the migration")
    assert line == f"PostgreSQL stopped the migration on {WHERE} (SQLSTATE 42P01)"


def test_7_no_line_holds_a_quote_fatal_or_the_driver_text(settings: Settings) -> None:
    problems = []
    for error, doing, expected in CASES:
        line = db.describe_error(error, settings, doing=doing)
        if line != expected:
            problems.append(f"{type(error).__name__}: {line!r}")
        if '"' in line or "FATAL" in line or str(error) in line:
            problems.append(f"{type(error).__name__}: driver wording in {line!r}")
    assert problems == []


# --- on the running database (marked docker) ----------------------------------------------------


@pytest.mark.docker
@needs_services
def test_8_db_check_names_an_unknown_database(run_govrag, docker_env) -> None:
    result = run_govrag(["db", "check"], env=docker_env | {"POSTGRES_DB": "govrag_nope"})
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == "error: PostgreSQL on 127.0.0.1:15432 has no database govrag_nope\n"


@pytest.mark.docker
@needs_services
def test_9_a_failed_login_carries_no_sqlstate() -> None:
    # A fact of psycopg 3.3.10: libpq hands a failed connect over as text only, so the error is a
    # plain OperationalError without a SQLSTATE. That is why describe_error reads the text for
    # tests 1 to 4. When this test starts to fail, the code arrives, and the text rules can go.
    with pytest.raises(psycopg.OperationalError) as excinfo:
        psycopg.connect(
            host="127.0.0.1",
            port=15432,
            user="govrag",
            dbname="govrag",
            password="wrong-made-up-password-4e9d",
            connect_timeout=5,
        )
    assert type(excinfo.value) is psycopg.OperationalError
    assert excinfo.value.sqlstate is None


@pytest.mark.docker
@needs_services
def test_10_db_check_still_passes_with_its_six_lines(run_govrag, docker_env) -> None:
    result = run_govrag(["db", "check"], env=docker_env)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == len(REPORT), lines
    mismatched = [
        line for line, pattern in zip(lines, REPORT, strict=True) if not re.fullmatch(pattern, line)
    ]
    assert mismatched == []


def test_7_in_the_image_the_hint_names_the_package_script(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from govrag import net

    monkeypatch.setattr(net, "in_package_image", lambda: True)
    error = next(iter(NO_ANSWER_ERRORS.values()))
    line = db.describe_error(error, settings, doing="the check")
    assert line == NO_ANSWER.replace("scripts/dev-services.sh", "scripts/package.sh")
    assert "dev-services" not in line
