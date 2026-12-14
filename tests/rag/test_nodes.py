"""The three steps of the RAG subgraph, tested alone (plan 04-04, Task 2; D4-14, D4-15, D4-17).

Tests 23 to 38, default suite, with no model, no database and no LangGraph. The fixture corpus is
designed here: four chunks on three pages with the vectors ``axis(0)``, ``axis(1)``, ``axis(2)``
and ``blend(0, 1)``, in a ``MemoryStore``. The ``FakeEmbedder`` maps an answerable question to
``axis(0)``, a second one to ``blend(0, 1)``, and a question outside the corpus to ``axis(9)``.
Every title, address and text is invented.

Plan 04-08 runs the same fixture corpus through the compiled subgraph.
"""

from __future__ import annotations

import ast
import copy
import math
import typing
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.trace import StatusCode

from govrag import telemetry
from govrag.config import Settings
from govrag.rag import nodes as nodes_module
from govrag.rag.nodes import RagNodes, RagSettings
from govrag.rag.schemas import RagInputError, RagState
from govrag.rag.selection import result_of
from otel_helpers import Memory
from rag_helpers import FakeEmbedder, FakeStore, MemoryStore, axis, blend, candidate, stored

ROOT = Path(__file__).resolve().parents[2]
NODES_PY = ROOT / "src" / "govrag" / "rag" / "nodes.py"

ANSWERABLE = "How many weeks does a made-up renewal take?"
SECOND = "Which made-up fee goes with the made-up form?"
OUTSIDE = "How long should a made-up sourdough loaf rest?"
SENTINEL_QUESTION = "What does sentinel-question mean on a made-up form?"
SENTINEL_PASSAGE = "A made-up passage that holds the word sentinel-passage."

CHUNKS = [
    stored(
        axis(0),
        source_id="p01",
        chunk_id="p01-00000000a000",
        position=0,
        title="Made-up renewal guide",
        address="https://www.gov.uk/made-up-renewal",
        part="Overview",
        text="A made-up renewal takes a made-up number of weeks.",
    ),
    stored(
        axis(1),
        source_id="p01",
        chunk_id="p01-00000000a001",
        position=1,
        title="Made-up renewal guide",
        address="https://www.gov.uk/made-up-renewal/fees",
        part="Fees",
        heading="Fees > Refunds",
        text="## Fees\n### Refunds\nA made-up fee is refunded in made-up cases.",
    ),
    stored(
        axis(2),
        source_id="p02",
        chunk_id="p02-00000000b000",
        position=0,
        title="Made-up photo rules",
        address="https://www.gov.uk/made-up-photos",
        heading="Size",
        text="## Size\nA made-up photo has a made-up size.",
    ),
    stored(
        blend(0, 1),
        source_id="p03",
        chunk_id="p03-00000000c000",
        position=0,
        title="Made-up forms",
        address="https://www.gov.uk/made-up-forms",
        text="The made-up form and the made-up fee go together.",
    ),
]
VECTORS = {ANSWERABLE: axis(0), SECOND: blend(0, 1), OUTSIDE: axis(9)}
PASSAGE_KEYS = {
    "text",
    "source_id",
    "chunk_id",
    "title",
    "address",
    "part",
    "heading",
    "similarity",
    "rank",
}
# The cases of test 9 that check_input refuses.
BAD_INPUTS = [
    {},
    {"query": 42},
    {"query": " \n\t"},
    {"query": ANSWERABLE, "context": "p02"},
    {"query": ANSWERABLE, "context": {"source_ids": []}},
    {"query": ANSWERABLE, "context": {"source_ids": "p02"}},
    {"query": ANSWERABLE, "context": {"source_ids": ["p02", " "]}},
    {"query": ANSWERABLE, "context": {"source_ids": ["p02", 3]}},
]


def build(
    store: Any = None,
    *,
    vectors: dict[str, list[float]] | None = None,
    **options: Any,
) -> tuple[RagNodes, FakeEmbedder, Any]:
    """The steps over the fixture corpus (or ``store``); ``options`` go to ``RagNodes``."""
    embedder = FakeEmbedder(VECTORS if vectors is None else vectors)
    store = MemoryStore(CHUNKS) if store is None else store
    return RagNodes(embedder=embedder, store=store, **options), embedder, store


def _ids(result: dict[str, Any]) -> list[str]:
    return [passage["chunk_id"] for passage in result["passages"]]


def _by_name(memory: Memory) -> dict[str, dict[str, object]]:
    return {span.name: dict(span.attributes) for span in memory.finished_spans()}


def _span(memory: Memory, name: str) -> Any:
    (found,) = [span for span in memory.finished_spans() if span.name == name]
    return found


# --- tests 23 to 28: the run --------------------------------------------------------------------


def test_23_run_calls_the_embedder_once_and_the_store_once() -> None:
    nodes, embedder, store = build()
    result = nodes.run({"query": ANSWERABLE})
    assert embedder.calls == [("embed_query", ANSWERABLE)]
    assert store.calls == [{"vector": axis(0), "k": 8, "source_ids": None}]
    assert set(result) == {"passages", "status", "message"}


def test_24_answerable_the_designed_chunk_comes_first_with_its_tags() -> None:
    nodes, _, _ = build()
    result = nodes.run({"query": ANSWERABLE})
    first = result["passages"][0]
    assert first["chunk_id"] == "p01-00000000a000"
    assert first["rank"] == 1
    assert first["similarity"] == pytest.approx(1.0)
    # Closest first; equal similarities by source id, then by position.
    assert _ids(result) == [
        "p01-00000000a000",
        "p03-00000000c000",
        "p01-00000000a001",
        "p02-00000000b000",
    ]
    similarities = [passage["similarity"] for passage in result["passages"]]
    assert similarities == sorted(similarities, reverse=True)
    assert [passage["rank"] for passage in result["passages"]] == [1, 2, 3, 4]
    assert all(set(passage) == PASSAGE_KEYS for passage in result["passages"])
    assert {key: first[key] for key in PASSAGE_KEYS - {"similarity"}} == {
        "text": "A made-up renewal takes a made-up number of weeks.",
        "source_id": "p01",
        "chunk_id": "p01-00000000a000",
        "title": "Made-up renewal guide",
        "address": "https://www.gov.uk/made-up-renewal",
        "part": "Overview",
        "heading": "",
        "rank": 1,
    }
    assert (result["status"], result["message"]) == ("found", "4 passages found")


def test_24_answerable_the_second_question_finds_its_own_chunk_first() -> None:
    nodes, _, _ = build()
    result = nodes.run({"query": SECOND})
    assert _ids(result)[0] == "p03-00000000c000"
    assert result["passages"][1]["similarity"] == pytest.approx(0.7071, abs=1e-4)
    assert result["status"] == "found"


def test_25_unanswerable_a_question_outside_the_corpus_finds_nothing_relevant() -> None:
    nodes, _, _ = build(settings=RagSettings(min_similarity=0.3))
    result = nodes.run({"query": OUTSIDE})
    status, message = result_of([])
    assert result == {"passages": [], "status": status, "message": message}
    assert status == "nothing_relevant"
    # The same floor keeps the answerable question's chunk.
    assert _ids(nodes.run({"query": ANSWERABLE}))[0] == "p01-00000000a000"


def test_26_unanswerable_an_empty_store_finds_nothing_relevant() -> None:
    nodes, _, store = build(MemoryStore([]))
    result = nodes.run({"query": ANSWERABLE})
    assert result == {
        "passages": [],
        "status": "nothing_relevant",
        "message": "nothing relevant was found in the corpus index",
    }
    assert len(store.calls) == 1


def test_27_the_settings_reach_the_store_and_the_selection() -> None:
    settings = RagSettings(top_k=3, max_passages=2, min_similarity=0.5)
    nodes, _, store = build(settings=settings)
    for question in (ANSWERABLE, SECOND):
        result = nodes.run({"query": question})
        assert store.calls[-1]["k"] == 3
        assert 1 <= len(result["passages"]) <= 2
        assert all(passage["similarity"] >= 0.5 for passage in result["passages"])
    # Of the three nearest to SECOND, all pass the floor; the cap keeps two.
    assert _ids(nodes.run({"query": SECOND})) == ["p03-00000000c000", "p01-00000000a000"]
    # Of the three nearest to a photo question (1.0, 0.0, 0.0), the floor keeps one where the
    # cap alone would keep two: the floor reaches the selection.
    photo = "What size is a made-up photo?"
    nodes, _, store = build(settings=settings, vectors={**VECTORS, photo: axis(2)})
    assert _ids(nodes.run({"query": photo})) == ["p02-00000000b000"]
    assert store.calls[-1]["k"] == 3


def test_28_the_context_limits_the_search_and_comes_back_unchanged() -> None:
    nodes, _, store = build()
    context = {"source_ids": ["p02"], "task": "t1"}
    before = copy.deepcopy(context)
    result = nodes.run({"query": ANSWERABLE, "context": context})
    assert store.calls == [{"vector": axis(0), "k": 8, "source_ids": ["p02"]}]
    assert set(result) == {"passages", "status", "message", "context"}
    assert result["context"] == before
    assert context == before
    assert {passage["source_id"] for passage in result["passages"]} == {"p02"}


def test_28_a_context_without_source_ids_searches_every_page() -> None:
    nodes, _, store = build()
    result = nodes.run({"query": ANSWERABLE, "context": {"task": "t1"}})
    assert store.calls[0]["source_ids"] is None
    assert result["context"] == {"task": "t1"}


# --- tests 29 to 31: the steps, the input and the settings ---------------------------------------


def test_29_each_step_returns_only_its_own_keys() -> None:
    nodes, _, _ = build()
    state: RagState = {"query": ANSWERABLE}
    before = copy.deepcopy(state)
    embedded = nodes.embed_query(state)
    assert set(embedded) == {"query_vector"}
    assert embedded["query_vector"] == axis(0)
    assert state == before
    state = {**state, **embedded}
    before = copy.deepcopy(state)
    searched = nodes.search(state)
    assert set(searched) == {"candidates"}
    assert len(searched["candidates"]) == 4
    assert state == before
    state = {**state, **searched}
    before = copy.deepcopy(state)
    selected = nodes.select(state)
    assert set(selected) == {"passages", "status", "message"}
    assert state == before
    result = nodes.run({"query": ANSWERABLE})
    assert "query_vector" not in result
    assert "candidates" not in result
    assert result == selected


def test_29_the_steps_are_annotated_with_the_state() -> None:
    # LangGraph reads a node's annotation to choose what it passes in (plan 04-08).
    for step in (RagNodes.embed_query, RagNodes.search, RagNodes.select):
        assert typing.get_type_hints(step)["state"] is RagState


@pytest.mark.parametrize("value", BAD_INPUTS)
def test_30_an_input_error_stops_before_the_embedder(value: Any) -> None:
    nodes, embedder, store = build()
    with pytest.raises(RagInputError):
        nodes.run(value)
    with pytest.raises(RagInputError):
        nodes.embed_query(value)
    assert embedder.calls == []
    assert store.calls == []


def test_31_rag_settings_from_the_settings() -> None:
    settings = Settings(rag_top_k=12, rag_max_passages=4, rag_min_similarity=0.25)
    assert RagSettings.from_settings(settings) == RagSettings(
        top_k=12, max_passages=4, min_similarity=0.25
    )
    assert RagSettings() == RagSettings(top_k=8, max_passages=5, min_similarity=0.0)


@pytest.mark.parametrize(
    "changes",
    [
        {"top_k": 0},
        {"top_k": 51},
        {"top_k": True},
        {"top_k": 8.0},
        {"max_passages": 0},
        {"max_passages": 9},
        {"min_similarity": 1.5},
        {"min_similarity": -1.01},
        {"min_similarity": math.nan},
        {"min_similarity": "0.3"},
    ],
    ids=[
        "top-k-zero",
        "top-k-over-50",
        "top-k-a-boolean",
        "top-k-a-float",
        "max-passages-zero",
        "max-passages-over-top-k",
        "floor-over-1",
        "floor-under-minus-1",
        "floor-nan",
        "floor-text",
    ],
)
def test_31_rag_settings_check_their_numbers_by_the_settings_rules(changes: dict) -> None:
    with pytest.raises(ValueError):
        RagSettings(**changes)


# --- tests 32 to 38: telemetry ------------------------------------------------------------------


def test_32_without_telemetry_the_steps_run_and_send_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: list[telemetry.Telemetry] = []

    def spy(part: str) -> telemetry.Telemetry:
        made.append(telemetry.disabled(part))
        return made[-1]

    monkeypatch.setattr(nodes_module, "disabled", spy)
    nodes, _, _ = build()
    assert nodes.run({"query": ANSWERABLE})["status"] == "found"
    assert [(item.part, item.exporting) for item in made] == [("rag", False)]


def test_33_three_spans_finish_in_order_under_the_callers_span(otel_memory: Memory) -> None:
    nodes, _, _ = build(telemetry=otel_memory.telemetry)
    with otel_memory.telemetry.span("command", command="rag.search"):
        nodes.run({"query": ANSWERABLE})
    spans = otel_memory.finished_spans()
    assert [span.name for span in spans] == [
        "rag.embed_query",
        "rag.search",
        "rag.select",
        "command",
    ]
    command = spans[-1]
    for span in spans[:3]:
        assert span.context.trace_id == command.context.trace_id
        assert span.parent is not None
        assert span.parent.span_id == command.context.span_id


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ("BAAI/bge-m3", {"model": "BAAI/bge-m3"}),
        ("made up model", {"model": "unlisted"}),
        # A file path passes the log rule, but it is no name (built from parts: no home path here).
        ("/".join(["", "Users", "reviewer", ".docker", "model.gguf"]), {"model": "unlisted"}),
        (None, {}),
    ],
    ids=["a-name", "a-name-that-is-not-safe-text", "a-file-path", "no-name"],
)
def test_34_the_spans_carry_counts_the_model_and_the_outcome(
    otel_memory: Memory, reported: str | None, expected: dict[str, str]
) -> None:
    nodes, _, _ = build(telemetry=otel_memory.telemetry, reported_model=lambda: reported)
    result = nodes.run({"query": ANSWERABLE})
    spans = _by_name(otel_memory)
    assert spans["rag.embed_query"] == expected
    if reported is not None:
        assert spans["rag.embed_query"]["model"] == telemetry.label(reported)
    assert spans["rag.search"] == {"count": 4}
    assert spans["rag.select"] == {"count": len(result["passages"]), "outcome": "found"}


def test_34_without_reported_model_the_embed_span_has_no_model(otel_memory: Memory) -> None:
    nodes, _, _ = build(telemetry=otel_memory.telemetry, settings=RagSettings(min_similarity=0.3))
    nodes.run({"query": OUTSIDE})
    spans = _by_name(otel_memory)
    assert spans["rag.embed_query"] == {}
    assert spans["rag.search"] == {"count": 4}
    assert spans["rag.select"] == {"count": 0, "outcome": "nothing_relevant"}


def test_35_one_event_per_kept_passage_with_its_two_ids(otel_memory: Memory) -> None:
    settings = RagSettings(top_k=8, max_passages=3)
    nodes, _, _ = build(telemetry=otel_memory.telemetry, settings=settings)
    result = nodes.run({"query": ANSWERABLE})
    records = otel_memory.finished_logs()
    assert [record.body for record in records] == ["rag.passage"] * 3
    assert [dict(record.attributes) for record in records] == [
        {"source_id": passage["source_id"], "chunk_id": passage["chunk_id"]}
        for passage in result["passages"]
    ]
    select_span = _span(otel_memory, "rag.select")
    assert {record.span_id for record in records} == {select_span.context.span_id}


def test_35_nothing_relevant_sends_no_passage_event(otel_memory: Memory) -> None:
    nodes, _, _ = build(telemetry=otel_memory.telemetry, settings=RagSettings(min_similarity=0.3))
    nodes.run({"query": OUTSIDE})
    assert otel_memory.finished_logs() == []


def test_36_no_question_passage_or_similarity_leaves_the_process(otel_memory: Memory) -> None:
    sentinel_chunk = stored(
        axis(4),
        source_id="p03",
        chunk_id="p03-00000000c001",
        position=1,
        title="Made-up forms",
        address="https://www.gov.uk/made-up-forms",
        text=SENTINEL_PASSAGE,
    )
    nodes, _, _ = build(
        MemoryStore([*CHUNKS, sentinel_chunk]),
        vectors={**VECTORS, SENTINEL_QUESTION: axis(4)},
        telemetry=otel_memory.telemetry,
        reported_model=lambda: "BAAI/bge-m3",
    )
    with otel_memory.telemetry.span("command", command="rag.search"):
        result = nodes.run({"query": SENTINEL_QUESTION})
    assert result["passages"][0]["text"] == SENTINEL_PASSAGE
    exported = otel_memory.exported_text()
    assert "sentinel-question" not in exported
    assert "sentinel-passage" not in exported
    names: set[str] = set()
    for span in otel_memory.finished_spans():
        names |= set(span.attributes)
    for record in otel_memory.finished_logs():
        names |= set(record.attributes)
    assert names & {"similarity", "query", "text"} == set()
    assert names <= {"command", "model", "count", "outcome", "source_id", "chunk_id"}


@pytest.mark.parametrize(
    ("source_id", "chunk_id", "expected"),
    [
        ("p 01", "p01-000000000001", {"source_id": "unlisted", "chunk_id": "p01-000000000001"}),
        ("p01", "p01-0000\n00001", {"source_id": "p01", "chunk_id": "unlisted"}),
    ],
    ids=["source-id-with-a-space", "chunk-id-with-a-line-break"],
)
def test_37_an_id_that_is_not_safe_text_is_recorded_as_unlisted(
    otel_memory: Memory, source_id: str, chunk_id: str, expected: dict[str, str]
) -> None:
    store = FakeStore([candidate(similarity=0.9, source_id=source_id, chunk_id=chunk_id)])
    nodes, _, _ = build(store, telemetry=otel_memory.telemetry)
    result = nodes.run({"query": ANSWERABLE})
    assert result["status"] == "found"
    assert (result["passages"][0]["source_id"], result["passages"][0]["chunk_id"]) == (
        source_id,
        chunk_id,
    )
    (record,) = otel_memory.finished_logs()
    assert dict(record.attributes) == expected


class MadeUpEmbedderError(RuntimeError):
    """A failure of the made-up embedder."""


class FailingEmbedder:
    """An embedder whose every call fails with one error, whose text holds the question."""

    def __init__(self) -> None:
        self.error = MadeUpEmbedderError(f"the made-up embedder failed on {SENTINEL_QUESTION}")
        self.calls: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        raise self.error


def test_38_an_embedder_error_marks_its_span_and_stops_the_run(otel_memory: Memory) -> None:
    embedder = FailingEmbedder()
    store = MemoryStore(CHUNKS)
    asked: list[bool] = []

    def reported_model() -> str:
        asked.append(True)
        return "BAAI/bge-m3"

    nodes = RagNodes(
        embedder=embedder,
        store=store,
        telemetry=otel_memory.telemetry,
        reported_model=reported_model,
    )
    with pytest.raises(MadeUpEmbedderError) as excinfo:
        nodes.run({"query": SENTINEL_QUESTION})
    assert excinfo.value is embedder.error
    assert embedder.calls == [SENTINEL_QUESTION]
    (span,) = otel_memory.finished_spans()
    assert span.name == "rag.embed_query"
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    assert dict(span.attributes) == {"error_type": "MadeUpEmbedderError"}
    assert store.calls == []
    assert asked == []
    assert otel_memory.finished_logs() == []
    assert "sentinel-question" not in otel_memory.exported_text()


# --- the module itself ---------------------------------------------------------------------------


def _source_problems(source: str) -> list[str]:
    """LangGraph, numpy, an HTTP client or logging imported, or print called; read with ast."""
    banned = {"langgraph", "numpy", "httpx", "requests", "urllib3", "aiohttp", "openai", "logging"}
    problems = []
    for node in ast.walk(ast.parse(source)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        problems += [
            f"imports {name}"
            for name in names
            if name.split(".")[0] in banned or name in {"http.client", "urllib.request"}
        ]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "print":
                problems.append("calls print")
    return problems


def test_10_nodes_py_imports_no_langgraph_and_writes_no_log_of_its_own() -> None:
    # Test 10 of test_selection.py reads nodes.py once it exists; this file requires it.
    assert NODES_PY.is_file()
    assert _source_problems(NODES_PY.read_text(encoding="utf-8")) == []
    assert _source_problems("import langgraph\nimport logging\nprint(1)\n") == [
        "imports langgraph",
        "imports logging",
        "calls print",
    ]


def test_10_the_steps_name_no_plan_tool_or_answer() -> None:
    # D4-14: the subgraph knows nothing of plans or tools and writes no answer. Read in the code,
    # not in comments or docstrings.
    tree = ast.parse(NODES_PY.read_text(encoding="utf-8"))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}
    assert {name for name in names if name.lower().startswith(("plan", "tool", "answer"))} == set()


def test_23_the_fixture_corpus_is_as_described() -> None:
    assert [item["vector"] for item in CHUNKS] == [axis(0), axis(1), axis(2), blend(0, 1)]
    assert sorted({item["source_id"] for item in CHUNKS}) == ["p01", "p02", "p03"]
    assert VECTORS == {ANSWERABLE: axis(0), SECOND: blend(0, 1), OUTSIDE: axis(9)}
    assert isinstance(build()[0], RagNodes)
