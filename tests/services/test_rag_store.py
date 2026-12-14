"""The exact search over the corpus index (plan 04-04, Task 1; D4-11, D4-12, D-04, DATA-03).

Tests 11 to 22 are marked ``docker``. Each migrates a throwaway schema, fills it with designed
vectors through ``rag_helpers.seed_index``, and drops it again (D4-13); nothing is written to
``public`` and no model is called:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_rag_store.py
"""

from __future__ import annotations

import dataclasses
import math
import random
from array import array
from collections.abc import Callable
from typing import Any

import psycopg
import pytest

from govrag.db import cosine_distance
from govrag.ingestion.identity import IndexIdentity
from govrag.migrations import SchemaBehind, migrate
from govrag.rag.store import SEARCH, IndexMissing, PgVectorStore, find_index
from rag_helpers import DIM, axis, blend, page, seed_index

pytestmark = [pytest.mark.docker, pytest.mark.usefixtures("services_up")]

IDENTITY = IndexIdentity(
    embed_model="govrag-test-embedder",
    embed_backend="openai-compatible",
    served_by="127.0.0.1:9",
    embed_dim=1024,
    pipeline_version=1,
    chunk_max_words=250,
    chunk_heading_break_words=100,
    chunk_min_words=40,
)
OTHER_IDENTITY = dataclasses.replace(IDENTITY, embed_model="govrag-test-other-embedder")
CANDIDATE_KEYS = frozenset(
    {"similarity", "source_id", "chunk_id", "title", "address", "part", "heading", "text"}
)


@pytest.fixture
def conn(scratch_conn: psycopg.Connection, scratch_schema: str) -> psycopg.Connection:
    """The scratch connection, its schema migrated."""
    migrate(scratch_conn, schema=scratch_schema)
    return scratch_conn


@pytest.fixture
def store_of(conn: psycopg.Connection, scratch_schema: str) -> Callable[..., PgVectorStore]:
    """Seed the index of ``IDENTITY`` with ``pages`` and open its store."""

    def _store_of(*pages: dict[str, Any]) -> PgVectorStore:
        seed_index(conn, IDENTITY, pages)
        return PgVectorStore.open(conn, IDENTITY, schema=scratch_schema)

    return _store_of


def _ids(found: list[dict[str, Any]]) -> list[str]:
    return [item["chunk_id"] for item in found]


def _chunk_ids(stored_page: dict[str, Any]) -> list[str]:
    return [item["chunk_id"] for item in stored_page["chunks"]]


# --- tests 11 to 13: the order -----------------------------------------------------------------


def test_11_the_nearest_chunks_come_back_closest_first(store_of) -> None:
    p01 = page("p01", {"vector": axis(0)}, {"vector": axis(1)}, {"vector": blend(0, 1)})
    store = store_of(p01)
    found = store.search(axis(0), k=8)
    first, second, third = _chunk_ids(p01)
    assert _ids(found) == [first, third, second]
    assert [item["similarity"] for item in found] == pytest.approx([1.0, 0.7071, 0.0], abs=1e-4)


def test_12_k_bounds_the_number_of_chunks(store_of) -> None:
    p01 = page("p01", {"vector": axis(0)}, {"vector": axis(1)}, {"vector": blend(0, 1)})
    store = store_of(p01)
    first, _, third = _chunk_ids(p01)
    assert _ids(store.search(axis(0), k=2)) == [first, third]
    assert len(store.search(axis(0), k=8)) == 3
    assert len(store.search(axis(0), k=1)) == 1


def test_13_equal_distances_come_back_by_source_id_then_by_position(store_of) -> None:
    p02 = page("p02", {"vector": axis(3)})
    # Written position 1 first, so neither the order of writing nor of the ids decides.
    p01 = page("p01", {"vector": axis(3), "position": 1}, {"vector": axis(3), "position": 0})
    store = store_of(p02, p01)
    found = store.search(axis(3), k=8)
    by_position = {item["position"]: item["chunk_id"] for item in p01["chunks"]}
    assert _ids(found) == [by_position[0], by_position[1], _chunk_ids(p02)[0]]
    assert [item["similarity"] for item in found] == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)


# --- tests 14 to 16: what is read ---------------------------------------------------------------


def test_14_superseded_and_retired_versions_never_come_back(store_of) -> None:
    old = page("p01", {"vector": axis(0), "text": "Made-up superseded text."}, status="superseded")
    current = page("p01", {"vector": axis(5), "text": "Made-up current text."})
    retired = page("p02", {"vector": axis(0), "text": "Made-up retired text."}, status="retired")
    other = page("p03", {"vector": blend(0, 5)})
    store = store_of(old, current, retired, other)
    found = store.search(axis(0), k=8)
    assert _ids(found) == [*_chunk_ids(other), *_chunk_ids(current)]
    assert {item["text"] for item in found} & {
        "Made-up superseded text.",
        "Made-up retired text.",
    } == set()


def test_15_another_index_in_the_same_schema_is_never_read(
    conn: psycopg.Connection, store_of
) -> None:
    seed_index(
        conn,
        OTHER_IDENTITY,
        [page("p01", {"vector": axis(0), "text": "Made-up text of another index."})],
    )
    mine = page("p01", {"vector": blend(0, 1)})
    store = store_of(mine)
    found = store.search(axis(0), k=8)
    assert _ids(found) == _chunk_ids(mine)
    assert found[0]["similarity"] == pytest.approx(0.7071, abs=1e-4)
    assert store.count_chunks() == 1


def test_16_source_ids_keep_the_chunks_of_those_pages_only(store_of) -> None:
    p01 = page("p01", {"vector": axis(0)})
    p02 = page("p02", {"vector": axis(1)}, {"vector": blend(0, 1)})
    p03 = page("p03", {"vector": axis(2)})
    store = store_of(p01, p02, p03)
    first, second = _chunk_ids(p02)
    assert _ids(store.search(axis(0), k=8, source_ids=["p02"])) == [second, first]
    assert {item["source_id"] for item in store.search(axis(0), k=8, source_ids=["p02"])} == {"p02"}
    assert len(store.search(axis(0), k=8, source_ids=None)) == 4
    assert len(store.search(axis(0), k=8)) == 4
    assert {
        item["source_id"] for item in store.search(axis(0), k=8, source_ids=["p01", "p03"])
    } == {
        "p01",
        "p03",
    }
    assert store.search(axis(0), k=8, source_ids=["p99"]) == []


# --- test 17: the citation tags -----------------------------------------------------------------


def test_17_a_candidate_carries_what_was_stored(store_of) -> None:
    guide = page(
        "p04",
        {
            "vector": axis(0),
            "text": "## Fees\n### Refunds\nA made-up passage on refunds.",
            "part_title": "Made-up part",
            "address": "https://www.gov.uk/made-up-guide/made-up-part",
            "heading_path": ["Fees", "Refunds"],
        },
        {"vector": axis(1), "text": "A made-up passage before any heading."},
        title="Made-up guide",
        address="https://www.gov.uk/made-up-guide",
    )
    store = store_of(guide)
    first, second = store.search(axis(0), k=8)
    assert set(first) == CANDIDATE_KEYS
    assert type(first["similarity"]) is float
    assert {**first, "similarity": round(first["similarity"], 6)} == {
        "similarity": 1.0,
        "source_id": "p04",
        "chunk_id": guide["chunks"][0]["chunk_id"],
        "title": "Made-up guide",
        "address": "https://www.gov.uk/made-up-guide/made-up-part",
        "part": "Made-up part",
        "heading": "Fees > Refunds",
        "text": "## Fees\n### Refunds\nA made-up passage on refunds.",
    }
    assert (second["title"], second["address"]) == (
        "Made-up guide",
        "https://www.gov.uk/made-up-guide",
    )
    assert (second["part"], second["heading"]) == ("", "")


# --- test 18: exact means exact -------------------------------------------------------------------


def _float32(values: list[float]) -> list[float]:
    """The values as pgvector stores them: 4-byte floats, read back as Python floats."""
    return array("f", values).tolist()


def test_18_the_order_equals_the_order_computed_in_plain_python(
    store_of, record_property: Callable[[str, object], None]
) -> None:
    rng = random.Random(4)
    vectors = [_float32([rng.gauss(0.0, 1.0) for _ in range(DIM)]) for _ in range(60)]
    queries = [_float32([rng.gauss(0.0, 1.0) for _ in range(DIM)]) for _ in range(5)]
    pages = [
        page(f"p{number + 1:02d}", *({"vector": vectors[number * 10 + i]} for i in range(10)))
        for number in range(6)
    ]
    store = store_of(*pages)
    stored = [
        (item["source_id"], each["position"], each["chunk_id"], each["vector"])
        for item in pages
        for each in item["chunks"]
    ]
    largest_difference = 0.0
    smallest_gap = math.inf
    for query in queries:
        expected = sorted(
            (
                (cosine_distance(query, vector), source, position, chunk)
                for source, position, chunk, vector in stored
            )
        )
        found = store.search(query, k=60)
        assert _ids(found) == [chunk for _, _, _, chunk in expected]
        for item, (distance, *_) in zip(found, expected, strict=True):
            assert item["similarity"] == pytest.approx(1.0 - distance, abs=1e-4)
            largest_difference = max(largest_difference, abs(item["similarity"] - (1.0 - distance)))
        neighbours = zip(expected, expected[1:], strict=False)  # one pair fewer than chunks
        gaps = [later[0] - earlier[0] for earlier, later in neighbours]
        smallest_gap = min(smallest_gap, *gaps)
    record_property("largest_difference", f"{largest_difference:.3e}")
    record_property("smallest_gap_between_neighbours", f"{smallest_gap:.3e}")


# --- test 19: the query is checked before any statement -----------------------------------------


@pytest.mark.parametrize(
    ("vector", "changes"),
    [
        ([0.5, 0.5, 0.5], {}),
        ([*axis(0), 0.0], {}),
        ([math.nan, *axis(0)[1:]], {}),
        ([math.inf, *axis(0)[1:]], {}),
        (["0.5", *axis(0)[1:]], {}),
        ([0.0] * DIM, {}),
        (axis(0), {"k": 0}),
        (axis(0), {"k": True}),
        (axis(0), {"k": 2.0}),
        (axis(0), {"source_ids": []}),
        (axis(0), {"source_ids": "p01"}),
        (axis(0), {"source_ids": ["p01", 1]}),
    ],
    ids=[
        "three-numbers",
        "1025-numbers",
        "nan",
        "infinity",
        "text",
        "all-zero",
        "k-zero",
        "k-a-boolean",
        "k-a-float",
        "source-ids-empty",
        "source-ids-text",
        "source-ids-a-number",
    ],
)
def test_19_a_query_that_cannot_be_searched_raises_before_any_statement(
    conn: psycopg.Connection,
    store_of,
    monkeypatch: pytest.MonkeyPatch,
    vector: list[Any],
    changes: dict[str, Any],
) -> None:
    store = store_of(page("p01", {"vector": axis(0)}))
    sent: list[object] = []
    real_execute, real_cursor = conn.execute, conn.cursor

    def recording_execute(*args: Any, **kwargs: Any) -> Any:
        sent.append(args[0] if args else kwargs.get("query"))
        return real_execute(*args, **kwargs)

    def recording_cursor(*args: Any, **kwargs: Any) -> Any:
        sent.append("cursor")
        return real_cursor(*args, **kwargs)

    monkeypatch.setattr(conn, "execute", recording_execute)
    monkeypatch.setattr(conn, "cursor", recording_cursor)
    with pytest.raises(ValueError) as excinfo:
        store.search(vector, **{"k": 8, **changes})
    assert sent == []
    if vector == [0.5, 0.5, 0.5]:
        assert str(excinfo.value) == (
            "the query vector has 3 numbers; the index holds vectors of 1024"
        )
    # The recorder sees what a search that can run sends (Connection.execute opens a cursor
    # through self.cursor, so the statement comes with a "cursor" entry).
    assert len(store.search(axis(0), k=8)) == 1
    assert sent[0] == SEARCH
    assert set(sent) <= {SEARCH, "cursor"}


# --- tests 20 to 22: the index ------------------------------------------------------------------


@pytest.mark.parametrize("field", [field.name for field in dataclasses.fields(IndexIdentity)])
def test_20_find_index_needs_all_eight_values(conn: psycopg.Connection, field: str) -> None:
    index_id = seed_index(conn, IDENTITY, [page("p01", {"vector": axis(0)})])
    assert find_index(conn, IDENTITY) == index_id
    value = getattr(IDENTITY, field)
    other = value + 1 if isinstance(value, int) else f"{value}-other"
    assert find_index(conn, dataclasses.replace(IDENTITY, **{field: other})) is None


def test_20_find_index_tells_two_indexes_apart(conn: psycopg.Connection) -> None:
    mine = seed_index(conn, IDENTITY, [page("p01", {"vector": axis(0)})])
    other = seed_index(conn, OTHER_IDENTITY, [page("p01", {"vector": axis(0)})])
    assert mine != other
    assert (find_index(conn, IDENTITY), find_index(conn, OTHER_IDENTITY)) == (mine, other)


def test_21_open_needs_a_migrated_schema(
    scratch_conn: psycopg.Connection, scratch_schema: str
) -> None:
    with pytest.raises(SchemaBehind) as excinfo:
        PgVectorStore.open(scratch_conn, IDENTITY, schema=scratch_schema)
    assert str(excinfo.value).endswith("- run govrag db migrate")


def test_21_open_without_the_index_names_govrag_ingest(
    conn: psycopg.Connection, scratch_schema: str
) -> None:
    seed_index(conn, OTHER_IDENTITY, [page("p01", {"vector": axis(0)})])
    with pytest.raises(IndexMissing) as excinfo:
        PgVectorStore.open(conn, IDENTITY, schema=scratch_schema)
    assert str(excinfo.value) == (
        f"no index for {IDENTITY.describe()} in schema {scratch_schema} - run govrag ingest"
    )


def test_22_count_chunks_counts_the_current_chunks_of_this_index(
    conn: psycopg.Connection, store_of
) -> None:
    seed_index(
        conn,
        OTHER_IDENTITY,
        [page("p01", {"vector": axis(0)}, {"vector": axis(1)}, {"vector": axis(2)})],
    )
    store = store_of(
        page("p01", {"vector": axis(0)}, {"vector": axis(1)}),
        page("p01", {"vector": axis(2)}, {"vector": axis(3)}, status="superseded"),
        page("p02", {"vector": axis(4)}, status="retired"),
        page("p03", {"vector": axis(5)}),
    )
    assert store.count_chunks() == 3
    assert len(store.search(axis(0), k=50)) == 3
