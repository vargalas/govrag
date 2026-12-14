"""The RAG subgraph, alone and as one node of a parent graph (plan 04-08, Task 1; RAG-01, RAG-02).

Tests 3 to 20, default suite, with no model, no database and no network (D4-14, D4-17, D4-22).
The fixture corpus is the one of tests/rag/test_nodes.py, whose constants are imported: four
designed chunks on three pages in a ``MemoryStore``, and a ``FakeEmbedder`` that maps an
answerable question to ``axis(0)``, a second one to ``blend(0, 1)`` and a question outside the
corpus to ``axis(9)``. Every title, address and text is invented.

Tests 19 and 20 are the two parent tests that Phase 4 carried to Phase 5 (plan 05-05, Task 1;
04-REVIEW.md, M-2 and M-7; 04-VERIFICATION.md, minor 8): a context passed through shared keys and
cleared with an empty mapping, and a parent with an in-memory checkpointer, whose checkpoints hold
none of the subgraph's working values (D5-05).

LangGraph's own API is read in a few helpers only: ``_node_names`` and ``_edges`` for the shape,
``_namespaces`` and ``_held`` for what a checkpointer keeps. A recording subclass of ``RagNodes``,
whose steps keep the annotation ``RagState``, shows the state each node receives.
"""

from __future__ import annotations

import ast
import copy
import inspect
import os
import socket
import subprocess
import sys
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from test_nodes import (
    ANSWERABLE,
    CHUNKS,
    OUTSIDE,
    PASSAGE_KEYS,
    SECOND,
    SENTINEL_PASSAGE,
    SENTINEL_QUESTION,
    VECTORS,
)

from govrag.config import ConfigError
from govrag.llm import LANGSMITH_MODES, LANGSMITH_OTEL_SWITCHES
from govrag.llm.tracing import tracing_on
from govrag.rag import graph as graph_module
from govrag.rag.graph import NODES, build_rag_subgraph
from govrag.rag.nodes import RagNodes, RagSettings
from govrag.rag.schemas import RagInputError, RagState
from otel_helpers import Memory
from rag_helpers import FakeEmbedder, MemoryStore, axis, stored

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "govrag"
FIRST_CHUNK = "p01-00000000a000"
# The settings these tests build with unless a test passes its own: the floor 0, on purpose. The
# builder itself has no default, so no caller gets a floor of 0 by leaving them out (ruling 192).
FLOOR_0 = RagSettings()
NOTHING_RELEVANT = {
    "passages": [],
    "status": "nothing_relevant",
    "message": "nothing relevant was found in the corpus index",
}
# Test 15: each OpenTelemetry switch of langsmith set to true, and each mode set to otel.
LANGSMITH_SETTINGS = [(name, "true") for name in LANGSMITH_OTEL_SWITCHES] + [
    (name, "otel") for name in LANGSMITH_MODES
]
# Test 20: the subgraph's working values, which no checkpoint of a parent may hold (D5-05).
WORKING_VALUES = ("query_vector", "candidates")


class SharedParentState(TypedDict, total=False):
    """A parent whose state shares the subgraph's keys (tests 13, 18 and 20)."""

    query: str
    passages: list[dict[str, Any]]
    status: str
    message: str


class ContextParentState(TypedDict, total=False):
    """A parent whose state shares all five keys of the subgraph, ``context`` too (test 19)."""

    query: str
    context: dict[str, Any] | None
    passages: list[dict[str, Any]]
    status: str
    message: str


class OwnParentState(TypedDict, total=False):
    """A parent with keys of its own (test 14)."""

    question: str
    evidence: list[dict[str, Any]]


def _build(
    store: Any = None,
    *,
    vectors: dict[str, list[float]] | None = None,
    settings: RagSettings = FLOOR_0,
    **options: Any,
) -> tuple[Any, FakeEmbedder, Any]:
    """The compiled subgraph over the fixture corpus (or ``store``); ``settings`` (``FLOOR_0``
    unless given) and ``options`` go to the builder."""
    embedder = FakeEmbedder(VECTORS if vectors is None else vectors)
    store = MemoryStore(CHUNKS) if store is None else store
    graph = build_rag_subgraph(embedder=embedder, store=store, settings=settings, **options)
    return graph, embedder, store


def _plain(rag_input: Mapping[str, Any], **options: Any) -> dict[str, Any]:
    """What ``RagNodes.run`` returns for the same input, over a fresh fixture corpus."""
    nodes = RagNodes(embedder=FakeEmbedder(VECTORS), store=MemoryStore(CHUNKS), **options)
    return dict(nodes.run(rag_input))


def _shared_parent(subgraph: Any, *, checkpointer: Any = None) -> Any:
    """A compiled parent graph whose only node, ``rag``, is the compiled subgraph; compiled with
    ``checkpointer`` (none unless given)."""
    builder = StateGraph(SharedParentState)
    builder.add_node("rag", subgraph)
    builder.add_edge(START, "rag")
    builder.add_edge("rag", END)
    return builder.compile(checkpointer=checkpointer)


def _names_in(value: object, names: tuple[str, ...]) -> set[str]:
    """Which of ``names`` stand anywhere in ``value``: as a key of a mapping, or as a text in a
    list, a tuple or a set. A pending write is a tuple of a task id, a channel name and a value,
    so a channel name counts too."""
    found: set[str] = set()
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if item in names:
                found.add(item)
        elif isinstance(item, Mapping):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list | tuple | set | frozenset):
            pending.extend(item)
    return found


def _namespaces(saver: InMemorySaver) -> set[str]:
    """The namespace of every checkpoint, every pending write and every stored channel value."""
    found = {item.config["configurable"]["checkpoint_ns"] for item in saver.list(None)}
    found |= {namespace for thread in saver.storage.values() for namespace in thread}
    found |= {key[1] for key in saver.writes}
    found |= {key[1] for key in saver.blobs}
    return found


def _held(saver: InMemorySaver, names: tuple[str, ...]) -> set[str]:
    """Which of ``names`` any checkpoint of the saver holds at any depth: its values, its
    metadata, its pending writes, or the channel names of its stored values."""
    found: set[str] = set()
    for item in saver.list(None):
        found |= _names_in(item.checkpoint, names)
        found |= _names_in(item.metadata, names)
        found |= _names_in(list(item.pending_writes or []), names)
    found |= _names_in([key[2] for key in saver.blobs], names)
    return found


def _node_names(compiled: Any) -> set[str]:
    """The nodes of a compiled graph, the start and the end apart."""
    return set(compiled.get_graph().nodes) - {START, END}


def _edges(compiled: Any) -> set[tuple[str, str]]:
    """The edges of a compiled graph, as pairs of source and target."""
    return {(edge.source, edge.target) for edge in compiled.get_graph().edges}


def _ids(result: Mapping[str, Any]) -> list[str]:
    return [passage["chunk_id"] for passage in result["passages"]]


def _recording_nodes(seen: list[tuple[str, dict[str, Any]]]) -> type[RagNodes]:
    """``RagNodes`` whose steps first keep a copy of the state they receive.

    The steps keep the annotation ``RagState``, from which LangGraph chooses what it passes in.
    """

    class Recording(RagNodes):
        def embed_query(self, state: RagState) -> dict[str, Any]:
            seen.append(("embed_query", copy.deepcopy(dict(state))))
            return super().embed_query(state)

        def search(self, state: RagState) -> dict[str, Any]:
            seen.append(("search", copy.deepcopy(dict(state))))
            return super().search(state)

        def select(self, state: RagState) -> dict[str, Any]:
            seen.append(("select", copy.deepcopy(dict(state))))
            return super().select(state)

    return Recording


def _watch_the_builder(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record each use of ``RagNodes`` and ``StateGraph`` by the builder, then pass it on."""
    made: list[str] = []
    for name in ("RagNodes", "StateGraph"):
        real = getattr(graph_module, name)

        def spy(*args: Any, _name: str = name, _real: Any = real, **kwargs: Any) -> Any:
            made.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(graph_module, name, spy)
    return made


# --- tests 3 and 4: the library and the shape ----------------------------------------------------


def test_03_state_graph_takes_its_input_and_output_schemas_by_keyword() -> None:
    # A fact of LangGraph 1.3.3 that the builder relies on.
    parameters = inspect.signature(StateGraph.__init__).parameters
    for name in ("input_schema", "output_schema"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is None


def test_04_the_subgraph_has_exactly_three_nodes_in_order() -> None:
    graph, embedder, store = _build()
    assert NODES == ("embed_query", "search", "select")
    assert _node_names(graph) == set(NODES)
    assert _edges(graph) == {
        (START, "embed_query"),
        ("embed_query", "search"),
        ("search", "select"),
        ("select", END),
    }
    # Building it calls neither the embedder nor the store.
    assert embedder.calls == []
    assert store.calls == []


# --- tests 5 to 12: the subgraph alone -----------------------------------------------------------


def test_05_alone_an_answerable_question_gets_ranked_passages_with_their_ids() -> None:
    # Success criterion 2: invoked alone, it returns ranked passages with source identifiers.
    graph, embedder, store = _build()
    result = graph.invoke({"query": ANSWERABLE})
    assert isinstance(result, Mapping)
    assert set(result) == {"passages", "status", "message"}
    passages = result["passages"]
    assert [passage["rank"] for passage in passages] == list(range(1, len(passages) + 1))
    similarities = [passage["similarity"] for passage in passages]
    assert similarities == sorted(similarities, reverse=True)
    assert all(set(passage) == PASSAGE_KEYS for passage in passages)
    assert passages[0]["chunk_id"] == FIRST_CHUNK
    assert passages[0]["source_id"] == "p01"
    assert passages[0]["similarity"] == pytest.approx(1.0)
    assert (result["status"], result["message"]) == ("found", "4 passages found")
    assert embedder.calls == [("embed_query", ANSWERABLE)]
    assert store.calls == [{"vector": axis(0), "k": 8, "source_ids": None}]


def test_06_alone_a_question_outside_the_corpus_finds_nothing_relevant() -> None:
    graph, _, store = _build(settings=RagSettings(min_similarity=0.3))
    assert graph.invoke({"query": OUTSIDE}) == NOTHING_RELEVANT
    assert len(store.calls) == 1


def test_07_its_own_schemas_keep_the_working_values_and_other_keys_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(graph_module, "RagNodes", _recording_nodes(seen))
    graph, _, _ = _build()
    result = graph.invoke({"query": ANSWERABLE, "plan": ["t1", "t2"]})
    assert set(result) == {"passages", "status", "message"}
    assert {"query", "query_vector", "candidates", "plan"} & set(result) == set()
    assert [name for name, _ in seen] == list(NODES)
    # Each node receives the query and what the steps before it returned, and nothing else.
    assert [set(state) for _, state in seen] == [
        {"query"},
        {"query", "query_vector"},
        {"query", "query_vector", "candidates"},
    ]
    assert all(state["query"] == ANSWERABLE for _, state in seen)


def test_08_a_given_context_limits_the_search_and_comes_back_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(graph_module, "RagNodes", _recording_nodes(seen))
    graph, _, store = _build()
    context = {"source_ids": ["p02"], "task": "t1"}
    before = copy.deepcopy(context)
    result = graph.invoke({"query": ANSWERABLE, "context": context})
    assert store.calls == [{"vector": axis(0), "k": 8, "source_ids": ["p02"]}]
    assert set(result) == {"passages", "status", "message", "context"}
    assert result["context"] == before
    assert context == before
    assert {passage["source_id"] for passage in result["passages"]} == {"p02"}
    assert len(seen) == 3
    assert all(state["context"] == before for _, state in seen)


def test_08_without_a_context_neither_a_node_nor_the_result_holds_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ruling 178: an absent context stays absent; the graph never makes one of None.
    seen: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(graph_module, "RagNodes", _recording_nodes(seen))
    graph, _, store = _build()
    result = graph.invoke({"query": ANSWERABLE})
    assert result.get("context") is None
    assert "context" not in result
    assert store.calls[0]["source_ids"] is None
    assert len(seen) == 3
    assert all("context" not in state for _, state in seen)


def test_08_an_explicit_context_of_none_is_refused_as_run_refuses_it() -> None:
    # A given context passes through as given (ruling 178), and check_input refuses None as a
    # context that is not a mapping (plan 04-04, ruling 7), before the embedder is called.
    graph, embedder, store = _build()
    with pytest.raises(RagInputError, match="the context must be a mapping"):
        graph.invoke({"query": ANSWERABLE, "context": None})
    with pytest.raises(RagInputError, match="the context must be a mapping"):
        _plain({"query": ANSWERABLE, "context": None})
    assert embedder.calls == []
    assert store.calls == []


def test_09_the_settings_reach_the_store_and_the_selection() -> None:
    settings = RagSettings(top_k=3, max_passages=2, min_similarity=0.5)
    graph, _, store = _build(settings=settings)
    for question in (ANSWERABLE, SECOND):
        result = graph.invoke({"query": question})
        assert store.calls[-1]["k"] == 3
        assert 1 <= len(result["passages"]) <= 2
        assert all(passage["similarity"] >= 0.5 for passage in result["passages"])
    assert len(store.calls) == 2
    # For a photo question (1.0, 0.0 and 0.0 among the three nearest) the floor, not the cap,
    # decides: one passage where the cap alone would keep two.
    photo = "What size is a made-up photo?"
    graph, _, store = _build(settings=settings, vectors={**VECTORS, photo: axis(2)})
    assert _ids(graph.invoke({"query": photo})) == ["p02-00000000b000"]
    assert store.calls == [{"vector": axis(2), "k": 3, "source_ids": None}]


def test_09_a_build_without_settings_is_refused() -> None:
    # The floor is the one control of this layer against unrelated passages: a caller passes it
    # on purpose, and none gets a floor of 0 by leaving the settings out (ruling 192; review M-3).
    embedder = FakeEmbedder(VECTORS)
    store = MemoryStore(CHUNKS)
    with pytest.raises(TypeError, match="settings"):
        build_rag_subgraph(embedder=embedder, store=store)
    assert embedder.calls == []
    assert store.calls == []


def test_09_the_subgraph_is_compiled_without_a_checkpointer() -> None:
    # D5-05; 04-REVIEW.md, M-2: False, not None. None lets the subgraph take the checkpointer of
    # a parent that has one; False never checkpoints, under any parent (test 20).
    graph, _, _ = _build()
    assert graph.checkpointer is False


@pytest.mark.parametrize(
    "settings",
    [
        RagSettings(),
        RagSettings(min_similarity=0.3),
        RagSettings(top_k=3, max_passages=2, min_similarity=0.5),
    ],
    ids=["default", "floor-0.3", "three-two-floor-0.5"],
)
def test_10_the_graph_returns_what_the_three_steps_return(settings: RagSettings) -> None:
    graph, _, _ = _build(settings=settings)
    inputs = [
        {"query": ANSWERABLE},
        {"query": SECOND},
        {"query": OUTSIDE},
        {"query": SECOND, "context": {"source_ids": ["p01", "p03"], "task": "t2"}},
    ]
    for rag_input in inputs:
        assert graph.invoke(rag_input) == _plain(rag_input, settings=settings)


def test_11_an_input_error_stops_before_the_embedder() -> None:
    graph, embedder, store = _build()
    with pytest.raises(RagInputError, match="the query is blank"):
        graph.invoke({"query": "  "})
    assert embedder.calls == []
    assert store.calls == []


def test_12_nothing_is_kept_between_two_calls() -> None:
    graph, _, store = _build()
    first_input = {"query": ANSWERABLE, "context": {"source_ids": ["p02"], "task": "t1"}}
    second_input = {"query": SECOND}
    first = graph.invoke(first_input)
    second = graph.invoke(second_input)
    assert first == _build()[0].invoke(first_input)
    assert second == _build()[0].invoke(second_input)
    assert "context" not in second
    assert [call["source_ids"] for call in store.calls] == [["p02"], None]


# --- tests 13 and 14: callable from a parent graph (D4-14, RAG-01) -------------------------------


def test_13_a_parent_graph_with_shared_keys_calls_the_subgraph_as_one_node() -> None:
    subgraph, _, _ = _build()
    parent = _shared_parent(subgraph)
    result = parent.invoke({"query": ANSWERABLE})
    alone = _build()[0].invoke({"query": ANSWERABLE})
    assert result["passages"] == alone["passages"]
    assert [passage["source_id"] for passage in result["passages"]] == ["p01", "p03", "p01", "p02"]
    assert (result["status"], result["message"]) == ("found", "4 passages found")
    # The subgraph counts toward no node total: its three nodes are not nodes of the parent.
    assert _node_names(parent) == {"rag"}


def test_14_a_parent_graph_with_its_own_keys_calls_the_subgraph_from_a_node() -> None:
    subgraph, _, _ = _build()

    def gather(state: OwnParentState) -> dict[str, Any]:
        out = subgraph.invoke({"query": state["question"]})
        return {"evidence": out["passages"]}

    builder = StateGraph(OwnParentState)
    builder.add_node("gather", gather)
    builder.add_edge(START, "gather")
    builder.add_edge("gather", END)
    result = builder.compile().invoke({"question": ANSWERABLE})
    assert set(result) == {"question", "evidence"}
    assert result["evidence"] == _build()[0].invoke({"query": ANSWERABLE})["passages"]
    assert result["evidence"][0]["chunk_id"] == FIRST_CHUNK


# --- test 15: langsmith's OpenTelemetry modes are refused where the graph is built (D4-22) -------


def test_15_langsmith_s_switches_are_checked_under_both_prefixes() -> None:
    names = [name for name, _ in LANGSMITH_SETTINGS]
    assert len(names) == len(set(names)) == 6
    assert {name.split("_", 1)[0] for name in names} == {"LANGSMITH", "LANGCHAIN"}


@pytest.mark.parametrize(
    ("name", "value"), LANGSMITH_SETTINGS, ids=[name for name, _ in LANGSMITH_SETTINGS]
)
def test_15_langsmith_s_opentelemetry_modes_stop_the_build_before_any_call(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    made = _watch_the_builder(monkeypatch)
    embedder = FakeEmbedder(VECTORS)
    store = MemoryStore(CHUNKS)
    with pytest.raises(ConfigError, match=name):
        build_rag_subgraph(embedder=embedder, store=store, settings=FLOOR_0)
    assert made == []
    assert embedder.calls == []
    assert store.calls == []


@pytest.mark.parametrize("name", LANGSMITH_MODES)
def test_15_langsmith_s_mode_langsmith_builds_the_subgraph(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name, "langsmith")
    made = _watch_the_builder(monkeypatch)
    graph, _, _ = _build()
    assert made == ["RagNodes", "StateGraph"]
    assert _node_names(graph) == set(NODES)


# --- test 16: telemetry through the graph (D4-17) -------------------------------------------------


def test_16_one_run_through_the_graph_gives_three_spans_the_ids_and_no_text(
    otel_memory: Memory,
) -> None:
    sentinel_chunk = stored(
        axis(4),
        source_id="p03",
        chunk_id="p03-00000000c001",
        position=1,
        title="Made-up forms",
        address="https://www.gov.uk/made-up-forms",
        text=SENTINEL_PASSAGE,
    )
    graph, _, _ = _build(
        MemoryStore([*CHUNKS, sentinel_chunk]),
        vectors={**VECTORS, SENTINEL_QUESTION: axis(4)},
        telemetry=otel_memory.telemetry,
        reported_model=lambda: "BAAI/bge-m3",
    )
    with otel_memory.telemetry.span("command", command="rag.search"):
        result = graph.invoke({"query": SENTINEL_QUESTION})
    passages = result["passages"]
    assert passages[0]["text"] == SENTINEL_PASSAGE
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
    assert dict(spans[0].attributes) == {"model": "BAAI/bge-m3"}
    assert dict(spans[1].attributes) == {"count": 5}
    assert dict(spans[2].attributes) == {"count": len(passages), "outcome": "found"}
    records = otel_memory.finished_logs()
    assert [record.body for record in records] == ["rag.passage"] * len(passages)
    assert [dict(record.attributes) for record in records] == [
        {"source_id": passage["source_id"], "chunk_id": passage["chunk_id"]} for passage in passages
    ]
    exported = otel_memory.exported_text()
    assert "sentinel-question" not in exported
    assert "sentinel-passage" not in exported


# --- tests 17 and 18: where LangGraph is loaded, and no connection -------------------------------


def _imports_langgraph(path: Path) -> bool:
    """Whether a module imports langgraph anywhere in its code; comments do not count."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        else:
            continue
        if any(name.split(".")[0] == "langgraph" for name in names):
            return True
    return False


def _modules_after(base_env: dict[str, str], imports: str) -> str:
    """The langgraph modules in ``sys.modules`` of a new interpreter after ``imports``."""
    probe = (
        "import sys\n"
        f"{imports}\n"
        "print(sorted(name for name in sys.modules if name.split('.')[0] == 'langgraph'))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], env=base_env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_17_langgraph_is_loaded_by_graph_py_only(base_env: dict[str, str]) -> None:
    importers = sorted(
        path.relative_to(SRC).as_posix() for path in SRC.rglob("*.py") if _imports_langgraph(path)
    )
    # Two modules import LangGraph: the subgraph's and the main workflow's (plan 05-05).
    assert importers == ["agent/graph.py", "rag/graph.py"]
    assert _imports_langgraph(Path(__file__))  # the rule sees an import of langgraph
    # Building the command parser, loading the retrieval core and loading the workflow's modules
    # around its graph does not load LangGraph. The list names only modules that exist (S5-07,
    # finding W3).
    without = _modules_after(
        base_env,
        "import govrag.rag.nodes, govrag.rag.store, govrag.rag.measure\n"
        "import govrag.agent.nodes, govrag.agent.state, govrag.agent.schemas\n"
        "import govrag.agent.prompts, govrag.agent.answer, govrag.agent.tools\n"
        "import govrag.agent.runrecord, govrag.agent.sessions\n"
        "from govrag.cli import build_parser\n"
        "build_parser()",
    )
    assert without == "[]\n"
    # The probe sees LangGraph once either graph module is loaded.
    for module in ("govrag.rag.graph", "govrag.agent.graph"):
        assert "'langgraph'" in _modules_after(base_env, f"import {module}"), module


def test_18_no_connection_is_made_and_langsmith_tracing_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The suite's network fence is in place for this file, and LangSmith tracing is off.
    assert socket.socket.connect.__name__ == "_fenced_connect"
    assert os.environ.get("LANGSMITH_TRACING") == "false"
    assert tracing_on() is False
    # No connection at all, the loopback included, while the subgraph is built and run, alone
    # and inside a parent graph.
    reached: list[object] = []
    fenced_connect = socket.socket.connect
    fenced_connect_ex = socket.socket.connect_ex

    def connect(self: socket.socket, address: object) -> None:
        reached.append(address)
        return fenced_connect(self, address)

    def connect_ex(self: socket.socket, address: object) -> int:
        reached.append(address)
        return fenced_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    graph, _, _ = _build()
    assert graph.invoke({"query": ANSWERABLE})["status"] == "found"
    assert _shared_parent(graph).invoke({"query": SECOND})["status"] == "found"
    assert reached == []


# --- tests 19 and 20: the two parent tests carried from Phase 4 (plan 05-05; D5-05) -------------


def _context_parent(subgraph: Any, setter: Any) -> Any:
    """A parent that shares all five keys: a node sets a context, the subgraph searches, a second
    node writes the context ``setter`` returns, and the subgraph searches again."""

    def limit(state: ContextParentState) -> dict[str, Any]:
        return {"context": {"source_ids": ["p02"], "task": "t1"}}

    def then(state: ContextParentState) -> dict[str, Any]:
        return {"context": setter()}

    builder = StateGraph(ContextParentState)
    builder.add_node("limit", limit)
    builder.add_node("first", subgraph)
    builder.add_node("then", then)
    builder.add_node("second", subgraph)
    for before, after in pairwise((START, "limit", "first", "then", "second", END)):
        builder.add_edge(before, after)
    return builder.compile()


def test_19_a_context_passes_through_shared_keys_and_is_cleared_with_an_empty_mapping() -> None:
    # 04-VERIFICATION.md, minor 8; 04-REVIEW.md, M-7. A state key cannot be unset once written,
    # so a parent clears the limit of a task with {}; None is refused. This pins behaviour that
    # exists: the main workflow sends no context at all (D5-05).
    subgraph, _, store = _build()
    updates = dict(
        next(iter(update.items()))
        for update in _context_parent(subgraph, dict).stream(
            {"query": ANSWERABLE}, stream_mode="updates"
        )
    )
    # The context of a parent node reaches the search and comes back unchanged.
    first = updates["first"]
    assert store.calls[0] == {"vector": axis(0), "k": 8, "source_ids": ["p02"]}
    assert first["context"] == {"source_ids": ["p02"], "task": "t1"}
    assert {passage["source_id"] for passage in first["passages"]} == {"p02"}
    # A later node's {} clears it: the next search is limited to no page.
    second = updates["second"]
    assert store.calls[1] == {"vector": axis(0), "k": 8, "source_ids": None}
    assert second["context"] == {}
    assert second["passages"] == _plain({"query": ANSWERABLE})["passages"]
    assert len(store.calls) == 2
    # A parent node that sets the context to None stops the second search before the embedder.
    subgraph, embedder, store = _build()
    with pytest.raises(RagInputError, match="the context must be a mapping"):
        _context_parent(subgraph, lambda: None).invoke({"query": ANSWERABLE})
    assert len(store.calls) == 1
    assert embedder.calls == [("embed_query", ANSWERABLE)]


def test_20_under_a_parent_with_a_checkpointer_the_subgraph_keeps_no_checkpoint() -> None:
    # 04-REVIEW.md, M-2 and M-7; D5-05. Compiled with checkpointer=None, the subgraph took the
    # parent's in-memory saver and wrote checkpoints of its own under the namespace rag:<id>, three
    # of which held its working values (the probe of plan 05-05).
    saver = InMemorySaver()
    subgraph, _, _ = _build()
    parent = _shared_parent(subgraph, checkpointer=saver)
    result = parent.invoke({"query": ANSWERABLE}, {"configurable": {"thread_id": "test-20"}})
    assert (result["status"], len(result["passages"])) == ("found", 4)
    assert _namespaces(saver) == {""}
    assert _held(saver, WORKING_VALUES) == set()
    # The saver did keep the parent's run, and the check reads values: the parent's passages.
    assert len(list(saver.list(None))) >= 2
    assert _held(saver, ("passages",)) == {"passages"}
