"""The schemas and the selection rule of the RAG subgraph (plan 04-04, Task 1; D4-14, D4-15).

Tests 1 to 10, default suite: pure functions on designed candidates, with no database, no model and
no LangGraph. ``select`` applies the floor, then drops repeated texts, then the cap (D4-15).
"""

from __future__ import annotations

import ast
import copy
import math
from pathlib import Path
from typing import Any

import pytest

from govrag.rag.schemas import (
    FOUND,
    NOTHING_RELEVANT,
    Candidate,
    Passage,
    RagInput,
    RagInputError,
    RagOutput,
    RagState,
    check_input,
)
from govrag.rag.selection import result_of, select
from rag_helpers import candidate

ROOT = Path(__file__).resolve().parents[2]
RAG = ROOT / "src" / "govrag" / "rag"
SENTINEL = "sentinel-question"
CANDIDATE_KEYS = frozenset(
    {"similarity", "source_id", "chunk_id", "title", "address", "part", "heading", "text"}
)


def _ranked(*similarities: float) -> list[Candidate]:
    """Candidates with these similarities, in this order, and the texts t1, t2, …"""
    return [
        candidate(similarity=value, text=f"t{number}", chunk_id=f"p01-{number:012x}")
        for number, value in enumerate(similarities, start=1)
    ]


def _texts(passages: list[Passage]) -> list[str]:
    return [passage["text"] for passage in passages]


# --- tests 1 to 7: select ----------------------------------------------------------------------


def test_01_select_keeps_the_order_it_was_given_and_numbers_the_passages() -> None:
    given = _ranked(0.9, 0.8, 0.7)
    passages = select(given, min_similarity=0.0, max_passages=5)
    assert [passage["rank"] for passage in passages] == [1, 2, 3]
    assert passages == [{**item, "rank": rank} for rank, item in enumerate(given, start=1)]


def test_01_select_does_not_sort_what_it_was_given() -> None:
    passages = select(_ranked(0.5, 0.9, 0.7), min_similarity=0.0, max_passages=5)
    assert _texts(passages) == ["t1", "t2", "t3"]
    assert [passage["rank"] for passage in passages] == [1, 2, 3]


def test_02_a_candidate_below_the_floor_is_dropped_and_one_at_it_is_kept() -> None:
    passages = select(_ranked(0.31, 0.3, 0.29, 0.3), min_similarity=0.3, max_passages=5)
    assert _texts(passages) == ["t1", "t2", "t4"]
    assert [passage["rank"] for passage in passages] == [1, 2, 3]


@pytest.mark.parametrize(
    ("first", "second", "kept"),
    [
        ("Fees are made up.", "Fees  are\nmade   up. ", ["Fees are made up."]),
        ("A café form.", "A café form.", ["A café form."]),
        ("Fees are made up.", "fees are made up.", ["Fees are made up.", "fees are made up."]),
    ],
    ids=["white-space", "nfc", "letter-case"],
)
def test_03_a_repeated_text_is_dropped_after_normalising(
    first: str, second: str, kept: list[str]
) -> None:
    given = [
        candidate(similarity=0.9, text=first, chunk_id="p01-000000000001"),
        candidate(similarity=0.8, text=second, source_id="p02", chunk_id="p02-000000000002"),
    ]
    passages = select(given, min_similarity=0.0, max_passages=5)
    assert _texts(passages) == kept
    assert [passage["rank"] for passage in passages] == list(range(1, len(kept) + 1))


def test_03_only_a_repeat_of_a_candidate_that_passed_the_floor_is_dropped() -> None:
    # select does not sort: the first, below the floor, does not count as kept, so its later
    # twin above the floor stays.
    given = [
        candidate(similarity=0.1, text="Same made-up text.", chunk_id="p01-000000000001"),
        candidate(similarity=0.6, text="Same made-up text.", chunk_id="p02-000000000002"),
    ]
    (passage,) = select(given, min_similarity=0.3, max_passages=5)
    assert passage["chunk_id"] == "p02-000000000002"
    assert passage["rank"] == 1


def test_04_at_most_max_passages_are_kept() -> None:
    given = _ranked(0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)
    assert _texts(select(given, min_similarity=0.0, max_passages=5)) == [
        "t1",
        "t2",
        "t3",
        "t4",
        "t5",
    ]
    assert _texts(select(given, min_similarity=0.0, max_passages=1)) == ["t1"]


@pytest.mark.parametrize("max_passages", [0, -1, True, 2.0])
def test_04_max_passages_must_be_a_whole_number_of_at_least_one(max_passages: Any) -> None:
    with pytest.raises(ValueError, match="max_passages"):
        select(_ranked(0.9), min_similarity=0.0, max_passages=max_passages)


def test_05_the_rule_runs_floor_then_repeats_then_cap() -> None:
    given = _ranked(0.95, 0.9, 0.85, 0.8, 0.75, 0.7)
    given[1]["text"] = given[0]["text"]  # the second repeats the first
    passages = select(given, min_similarity=0.5, max_passages=5)
    assert [passage["chunk_id"] for passage in passages] == [
        given[index]["chunk_id"] for index in (0, 2, 3, 4, 5)
    ]
    assert [passage["rank"] for passage in passages] == [1, 2, 3, 4, 5]


def test_06_edges_of_the_floor() -> None:
    assert select([], min_similarity=0.0, max_passages=5) == []
    assert _texts(select(_ranked(0.0), min_similarity=0.0, max_passages=5)) == ["t1"]
    assert select(_ranked(-0.01), min_similarity=0.0, max_passages=5) == []
    # A similarity that is not a number never passes a floor, not even the lowest one.
    assert select(_ranked(math.nan), min_similarity=-1.0, max_passages=5) == []


def test_07_select_does_not_change_its_input() -> None:
    given = _ranked(0.9, 0.8, 0.8)
    given[2]["text"] = given[1]["text"]
    before = copy.deepcopy(given)
    passages = select(given, min_similarity=0.0, max_passages=5)
    assert given == before
    assert all("rank" not in item for item in given)
    assert all(passage is not item for passage in passages for item in given)


# --- test 8: the status and the message ------------------------------------------------------


def test_08_result_of_gives_the_status_and_the_message() -> None:
    assert (FOUND, NOTHING_RELEVANT) == ("found", "nothing_relevant")
    assert result_of([]) == ("nothing_relevant", "nothing relevant was found in the corpus index")
    one = select(_ranked(0.9), min_similarity=0.0, max_passages=5)
    three = select(_ranked(0.9, 0.8, 0.7), min_similarity=0.0, max_passages=5)
    assert result_of(one) == ("found", "1 passage found")
    assert result_of(three) == ("found", "3 passages found")


# --- test 9: the input ---------------------------------------------------------------------------


def test_09_check_input_gives_the_query_and_the_source_ids() -> None:
    assert check_input({"query": "q"}) == ("q", None)
    context = {"source_ids": ["p02"], "task": "t1"}
    assert check_input({"query": "q", "context": context}) == ("q", ["p02"])
    assert check_input({"query": "q", "context": {"task": "t1"}}) == ("q", None)
    # Working keys of the state are not part of the input and are not checked.
    assert check_input({"query": "q", "query_vector": [0.0], "candidates": []}) == ("q", None)


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"query": 42},
        {"query": None},
        {"query": ""},
        {"query": " \n\t"},
        {"query": SENTINEL, "context": "p02"},
        {"query": SENTINEL, "context": None},
        {"query": SENTINEL, "context": ["p02"]},
        {"query": SENTINEL, "context": {"source_ids": []}},
        {"query": SENTINEL, "context": {"source_ids": "p02"}},
        {"query": SENTINEL, "context": {"source_ids": ("p02",)}},
        {"query": SENTINEL, "context": {"source_ids": ["p02", " "]}},
        {"query": SENTINEL, "context": {"source_ids": [""]}},
        {"query": SENTINEL, "context": {"source_ids": ["p02", 3]}},
        {"query": SENTINEL, "context": {"source_ids": [None]}},
        ["query", SENTINEL],
    ],
    ids=[
        "no-query",
        "query-a-number",
        "query-none",
        "query-empty",
        "query-blank",
        "context-text",
        "context-none",
        "context-a-list",
        "source-ids-empty",
        "source-ids-text",
        "source-ids-a-tuple",
        "source-ids-a-blank",
        "source-ids-empty-text",
        "source-ids-a-number",
        "source-ids-none-inside",
        "input-not-a-mapping",
    ],
)
def test_09_check_input_refuses_what_cannot_be_searched(value: Any) -> None:
    with pytest.raises(RagInputError) as excinfo:
        check_input(value)
    assert SENTINEL not in str(excinfo.value)
    assert isinstance(excinfo.value, ValueError)


def test_09_the_typed_dicts_mark_what_is_optional() -> None:
    # schemas.py has no "from __future__ import annotations": with it, Python 3.12 counts a key
    # marked NotRequired as required, and LangGraph reads these classes in plan 04-08.
    assert RagInput.__required_keys__ == {"query"}
    assert RagInput.__optional_keys__ == {"context"}
    assert RagOutput.__required_keys__ == {"passages", "status", "message"}
    assert RagOutput.__optional_keys__ == {"context"}
    assert RagState.__required_keys__ == frozenset()
    assert RagState.__optional_keys__ == {
        "query",
        "context",
        "query_vector",
        "candidates",
        "passages",
        "status",
        "message",
    }
    assert Candidate.__required_keys__ == CANDIDATE_KEYS
    assert Passage.__required_keys__ == CANDIDATE_KEYS | {"rank"}


# --- test 10: no LangGraph ----------------------------------------------------------------------

# By name, not by walking the folder: plan 04-08 adds graph.py, the one module that imports
# LangGraph. nodes.py comes with Task 2, so it is read once it exists; test_nodes.py requires it.
NAMED = ("schemas.py", "selection.py", "store.py", "nodes.py")
REQUIRED_NOW = ("schemas.py", "selection.py", "store.py")
BANNED_PACKAGES = {"langgraph", "numpy", "httpx", "requests", "urllib3", "aiohttp", "openai"}
BANNED_MODULES = {"http.client", "urllib.request"}


def banned_imports(source: str) -> list[str]:
    """The modules that ``source`` imports and this plan bans, read with ``ast``: LangGraph, numpy
    and HTTP clients. Comments and strings do not count."""
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return sorted(
        name for name in names if name.split(".")[0] in BANNED_PACKAGES or name in BANNED_MODULES
    )


def test_10_the_modules_import_no_langgraph_numpy_or_http_client() -> None:
    present = [name for name in NAMED if (RAG / name).is_file()]
    assert set(REQUIRED_NOW) <= set(present)
    found = {name: banned_imports((RAG / name).read_text(encoding="utf-8")) for name in present}
    assert {name: banned for name, banned in found.items() if banned} == {}


def test_10_the_rule_finds_an_import() -> None:
    assert banned_imports("import langgraph\n") == ["langgraph"]
    assert banned_imports("from langgraph.graph import StateGraph\n") == ["langgraph.graph"]
    assert banned_imports("import numpy as np\n") == ["numpy"]
    assert banned_imports("from urllib.request import urlopen\n") == ["urllib.request"]
    assert banned_imports("import httpx\nfrom urllib.parse import urlsplit\n") == ["httpx"]
    assert banned_imports("# import langgraph\nx = 'from langgraph import y'\n") == []
