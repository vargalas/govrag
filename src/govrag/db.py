"""The development database: connect, and prove that pgvector works (``govrag db check``).

The check writes three vectors of 1,024 numbers to a scratch table without an index, so the
search is exact, finds the nearest to a query by cosine distance, and drops the table again.
Table names go into SQL through ``psycopg.sql.Identifier``; values always go as parameters.
"""

from __future__ import annotations

import math
import secrets
from collections.abc import Sequence
from typing import TYPE_CHECKING

import psycopg
from psycopg import sql

from govrag.net import services_script

if TYPE_CHECKING:
    from govrag.config import Settings

DIM = 1024
EXPECTED_ORDER = [1, 3, 2]
TOLERANCE = 1e-6

# SQLSTATE codes, by the line they give. Every code of class 08 (connection exception) also reads
# as "does not answer".
_REFUSED_LOGIN_CODES = frozenset({"28P01", "28000"})
_UNKNOWN_DATABASE_CODE = "3D000"
_NOT_ANSWERING_CODES = frozenset({"57P01", "57P02", "57P03"})
# libpq's words for a server that cannot be reached, in a failed connect that carries no code.
_NOT_ANSWERING_TEXTS = (
    "Connection refused",
    "timeout expired",
    "timed out",
    "No route to host",
    "Network is unreachable",
    "Connection reset",
    "server closed the connection unexpectedly",
)


class DbCheckError(Exception):
    """The database answered, but not as the check expects."""


def describe_error(error: psycopg.Error, settings: Settings, *, doing: str) -> str:
    """One line of GovRAG's own wording for a PostgreSQL failure (finding M8, D4-18).

    ``doing`` names the work that stopped, such as ``"the check"``. The first rule that matches
    wins:

    - an error with a SQLSTATE is read by its code: a refused login, an unknown database, a
      server that does not answer (class 08, and 57P01 to 57P03), or the code itself;
    - a failed connect carries no SQLSTATE, since libpq hands it over as text only, so the text of
      an ``OperationalError`` is read, and never returned: a failed password, an unknown database,
      or a server that does not answer (also any ``ConnectionTimeout``);
    - anything else reads ``SQLSTATE unknown``.

    The user, database, host and port come from the settings, never from the driver. The server's
    messages are in English in the pinned image; with another language a failed password reads as
    ``SQLSTATE unknown``.
    """
    where = f"{settings.postgres_host}:{settings.postgres_port}"
    refused = f"PostgreSQL refused the login for user {settings.postgres_user} on {where}"
    unknown_database = f"PostgreSQL on {where} has no database {settings.postgres_db}"
    not_answering = f"PostgreSQL does not answer on {where} - start it with {services_script()} up"
    code = error.sqlstate
    if code:
        if code in _REFUSED_LOGIN_CODES:
            return refused
        if code == _UNKNOWN_DATABASE_CODE:
            return unknown_database
        if code.startswith("08") or code in _NOT_ANSWERING_CODES:
            return not_answering
        return f"PostgreSQL stopped {doing} on {where} (SQLSTATE {code})"
    if isinstance(error, psycopg.OperationalError):
        text = str(error)
        if "password authentication failed" in text:
            return refused
        opening = text.find('database "')
        if opening >= 0 and text.find('" does not exist', opening + len('database "')) >= 0:
            return unknown_database
        if isinstance(error, psycopg.errors.ConnectionTimeout) or any(
            words in text for words in _NOT_ANSWERING_TEXTS
        ):
            return not_answering
    return f"PostgreSQL stopped {doing} on {where} (SQLSTATE unknown)"


def scratch_vectors() -> list[tuple[int, list[float]]]:
    """Three vectors: id 1 and id 2 at right angles, id 3 halfway between them."""
    half = 1.0 / math.sqrt(2.0)
    one = [0.0] * DIM
    one[0] = 1.0
    two = [0.0] * DIM
    two[1] = 1.0
    three = [0.0] * DIM
    three[0] = half
    three[1] = half
    return [(1, one), (2, two), (3, three)]


def query_vector() -> list[float]:
    """The query: the vector of id 1."""
    return scratch_vectors()[0][1]


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """``1 - cos(a, b)`` in plain Python, the measure of pgvector's ``<=>``."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return 1.0 - dot / (norm_a * norm_b)


def connect(settings: Settings) -> psycopg.Connection:
    """A connection with autocommit that selects the schema of ``GOVRAG_DB_SCHEMA``.

    The password is passed as a keyword, never in a URL. The search path is the configured schema,
    then ``public``, which holds the vector extension. If selecting the schema fails, the
    connection is closed and the error raised.
    """
    conn = psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        user=settings.postgres_user,
        dbname=settings.postgres_db,
        password=settings.postgres_password_value(),
        connect_timeout=5,
        autocommit=True,
    )
    try:
        conn.execute(
            sql.SQL("SET search_path TO {}, public").format(sql.Identifier(settings.db_schema))
        )
    except BaseException:
        conn.close()
        raise
    return conn


def _ids(order: Sequence[int]) -> str:
    return ", ".join(str(vector_id) for vector_id in order)


def run_check(
    conn: psycopg.Connection, *, expected_order: Sequence[int] = EXPECTED_ORDER
) -> list[str]:
    """Run the check on an autocommit connection and return its six report lines."""
    from pgvector import Vector
    from pgvector.psycopg import register_vector

    version = conn.execute("SHOW server_version").fetchone()[0].split()[0]
    info = conn.info
    lines = [f"PostgreSQL {version} on {info.host}:{info.port}, database {info.dbname}"]

    # In public, whatever the search path, so that dropping a throwaway schema cannot take the
    # extension with it.
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
    register_vector(conn)
    extversion = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = %s", ("vector",)
    ).fetchone()[0]
    lines.append(f"pgvector {extversion}: extension present")

    name = "govrag_db_check_" + secrets.token_hex(4)
    table = sql.Identifier(name)
    try:
        conn.execute(
            sql.SQL("CREATE TABLE {} (id integer NOT NULL, embedding vector({}) NOT NULL)").format(
                table, sql.Literal(DIM)
            )
        )
        rows = scratch_vectors()
        with conn.cursor() as cursor:
            cursor.executemany(
                sql.SQL("INSERT INTO {} (id, embedding) VALUES (%s, %s)").format(table),
                [(vector_id, Vector(values)) for vector_id, values in rows],
            )
        lines.append(f"scratch table {name}: {len(rows)} vectors of {DIM} numbers written")

        found = conn.execute(
            sql.SQL("SELECT id, embedding <=> %s AS distance FROM {} ORDER BY distance, id").format(
                table
            ),
            (Vector(query_vector()),),
        ).fetchall()
        order = [vector_id for vector_id, _ in found]
        if order != list(expected_order):
            raise DbCheckError(
                f"the order by exact cosine distance was id {_ids(order)}; "
                f"expected id {_ids(expected_order)}"
            )
        vectors = dict(rows)
        for vector_id, distance in found:
            expected = cosine_distance(query_vector(), vectors[vector_id])
            if abs(distance - expected) > TOLERANCE:
                raise DbCheckError(
                    f"the cosine distance of id {vector_id} was {distance:.6f}; "
                    f"expected {expected:.6f}"
                )
        lines.append(
            "nearest to the query by exact cosine distance: "
            + ", then ".join(f"id {vector_id} ({distance:.6f})" for vector_id, distance in found)
        )
    finally:
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table))

    if conn.execute("SELECT to_regclass(%s)", (name,)).fetchone()[0] is not None:
        raise DbCheckError(f"the scratch table {name} is still there after DROP TABLE")
    lines.append("scratch table dropped")
    lines.append("db check passed")
    return lines
