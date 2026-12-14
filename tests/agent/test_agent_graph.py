"""The main workflow as one LangGraph graph (plan 05-05, Task 1, tests 5 to 11).

Default suite (D5-03 to D5-06; AGT-01, AGT-02). The model replies are scripted with
``ScriptedTransport``, and the retrieval is the real subgraph over a ``MemoryStore`` of four
invented chunks, built with the settings' floor, so no test opens a connection. Each run has its
own ``AgentNodes`` and its own compiled graph, as a run of the runner has (D5-19); two runs of one
session share the checkpointer only.

LangGraph's own API is read in a few helpers only: ``get_graph`` for the shape, the channels for
the reducer, and the saver's ``list``, ``storage``, ``writes`` and ``blobs`` for what it keeps.
"""

from __future__ import annotations

import copy
import typing
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START
from langgraph.graph.message import add_messages

from call_helpers import ScriptedTransport
from govrag.agent import graph as graph_module
from govrag.agent.graph import (
    MAIN_NODES,
    RAG_NODE,
    AgentState,
    build_agent_graph,
    new_checkpointer,
    recursion_limit,
)
from govrag.agent.lookup import load_departments
from govrag.agent.nodes import AgentNodes
from govrag.agent.records import load_records
from govrag.agent.requirements import load_requirements
from govrag.agent.state import STATE_KEYS, Limits, OutputCaps, RunLog
from govrag.agent.tools import build_tools
from govrag.config import ConfigError, Settings
from govrag.llm import LANGSMITH_MODES, LANGSMITH_OTEL_SWITCHES
from govrag.llm.calls import CallBudget, ShortCalls
from govrag.rag.graph import build_rag_subgraph
from govrag.rag.nodes import RagSettings
from rag_helpers import FakeEmbedder, MemoryStore, axis, stored

ROOT = Path(__file__).resolve().parents[2]
TABLE = load_departments(ROOT / "data" / "lookup" / "departments.json")
RECORDS = load_records(ROOT / "data" / "records")
REQUIREMENTS = load_requirements(ROOT / "data" / "lookup" / "requirements.json")
SETTINGS = Settings(profile="test")
LIMITS = Limits.from_settings(SETTINGS)
CAPS = OutputCaps.from_settings(SETTINGS)
RUN_ID = "0123456789abcdef0123456789abcdef"
WORKING_VALUES = ("query_vector", "candidates")
LANGSMITH_SETTINGS = [(name, "true") for name in LANGSMITH_OTEL_SWITCHES] + [
    (name, "otel") for name in LANGSMITH_MODES
]

# The questions and the queries; each query has its own designed vector (rag_helpers.axis).
EX1 = "What do I need to renew an adult passport?"
EX2 = (
    "My daughter is 12 and needs her first passport. The surname she uses is not the one on her "
    "birth certificate. What do I send, and how long does it take?"
)
CHILD_QUERY = "documents to send for a child's first passport"
NAME_QUERY = "child's passport in a name that differs from the birth certificate"
TIME_QUERY = "how long a passport application takes"
FOLLOW_UP = "And how long does it take?"
STANDALONE = "How long does a passport application take?"
VECTORS = {
    EX1: axis(0),
    CHILD_QUERY: axis(1),
    NAME_QUERY: axis(2),
    TIME_QUERY: axis(3),
    STANDALONE: axis(3),
}
CHUNKS = [
    stored(
        axis(0),
        source_id="p02",
        chunk_id="p02-00000000a201",
        title="Made-up renewal guide",
        address="https://www.gov.uk/made-up-renewal",
        text="A made-up renewal passage: send the old passport.",
    ),
    stored(
        axis(1),
        source_id="p03",
        chunk_id="p03-00000000a301",
        title="Made-up child guide",
        address="https://www.gov.uk/made-up-child",
        text="A made-up passage on a child's first passport.",
    ),
    stored(
        axis(2),
        source_id="p03",
        chunk_id="p03-00000000a302",
        position=1,
        title="Made-up child guide",
        address="https://www.gov.uk/made-up-child",
        text="A made-up passage on a name that differs.",
    ),
    stored(
        axis(3),
        source_id="p10",
        chunk_id="p10-00000000a101",
        title="Made-up timing page",
        address="https://www.gov.uk/made-up-timing",
        text="A made-up passage on how long it takes.",
    ),
]


def _intent(kind: str = "simple") -> dict[str, Any]:
    return {"kind": kind, "needs": "retrieval", "reason": "A made-up reason."}


def _grade(*keep: int) -> dict[str, Any]:
    return {"keep": list(keep), "reason": "A made-up reason."}


def _retrieve(query: str) -> dict[str, str]:
    return {"op": "retrieve", "query": query, "category": "none"}


W1_ANSWER = "Send your old passport [1]."
W1 = [_intent(), _grade(1), W1_ANSWER]
W2 = [
    _intent("several_parts"),
    {
        "case": "first child passport, name differs from the birth certificate",
        "tasks": [_retrieve(CHILD_QUERY), _retrieve(NAME_QUERY), _retrieve(TIME_QUERY)],
        "reason": "A made-up reason.",
    },
    _grade(1),
    _grade(1),
    _grade(1),
    "Send the documents [1] and proof of the name [2]. It takes about 3 weeks [3].",
]
W2_NODES = ["validate", "analyse_intent", "plan"] + ["rag", "verify"] * 3 + ["synthesise"]
FOLLOW_UP_ANSWER = "It takes about three weeks [1]."
FOLLOW_UP_RUN = [
    {
        "kind": "simple",
        "needs": "retrieval",
        "standalone_question": STANDALONE,
        "reason": "A made-up reason.",
    },
    _grade(1),
    FOLLOW_UP_ANSWER,
]


def _recording(seen: list[dict[str, Any]]) -> type[AgentNodes]:
    """``AgentNodes`` whose ``validate`` first keeps a copy of the state it receives."""

    class Recording(AgentNodes):
        def validate(self, state: Mapping[str, Any]) -> dict[str, Any]:
            seen.append(copy.copy(dict(state)))
            return super().validate(state)

    return Recording


def _nodes(
    replies: list[object],
    *,
    limits: Limits = LIMITS,
    seen: list[dict[str, Any]] | None = None,
) -> tuple[AgentNodes, ScriptedTransport]:
    """The nodes of one run: its scripted calls, its log, and the real subgraph over the corpus."""
    transport = ScriptedTransport(list(replies))
    budget = CallBudget(limits.max_model_calls)
    calls = ShortCalls(transport=transport, budget=budget, model_name="scripted-model")
    subgraph = build_rag_subgraph(
        embedder=FakeEmbedder(VECTORS),
        store=MemoryStore(CHUNKS),
        settings=RagSettings.from_settings(SETTINGS),
    )
    kind = AgentNodes if seen is None else _recording(seen)
    nodes = kind(
        calls=calls,
        tools=build_tools(TABLE),
        records=RECORDS,
        table=TABLE,
        requirements=REQUIREMENTS,
        retrieve=lambda query: subgraph.invoke({"query": query}),
        limits=limits,
        caps=CAPS,
        log=RunLog(budget=budget, run_id=RUN_ID),
    )
    return nodes, transport


def _request(question: str) -> dict[str, Any]:
    return {
        "run_id": RUN_ID,
        "session_id": None,
        "trace_id": None,
        "question": question,
        "record_id": None,
    }


def _config(thread: str | None = None, *, limit: int | None = None) -> dict[str, Any]:
    steps = recursion_limit(LIMITS) if limit is None else limit
    config: dict[str, Any] = {"recursion_limit": steps}
    if thread is not None:
        config["configurable"] = {"thread_id": thread}
    return config


def _names_in(value: object, names: tuple[str, ...]) -> set[str]:
    """Which of ``names`` stand anywhere in ``value``: as a key of a mapping, or as a text in a
    list, a tuple or a set (a pending write is a tuple of a task id, a channel and a value)."""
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
    """Which of ``names`` any checkpoint of the saver holds at any depth."""
    found: set[str] = set()
    for item in saver.list(None):
        found |= _names_in(item.checkpoint, names)
        found |= _names_in(item.metadata, names)
        found |= _names_in(list(item.pending_writes or []), names)
    found |= _names_in([key[2] for key in saver.blobs], names)
    return found


# --- test 5: six main nodes and the rag node (AGT-01, D5-03) -------------------------------------


def test_05_the_graph_has_six_main_nodes_and_the_rag_node() -> None:
    assert MAIN_NODES == (
        "validate",
        "analyse_intent",
        "plan",
        "execute_task",
        "verify",
        "synthesise",
    )
    assert RAG_NODE == "rag"
    assert RAG_NODE not in MAIN_NODES
    nodes, _ = _nodes([])
    graph = build_agent_graph(nodes, checkpointer=None)
    assert set(graph.get_graph().nodes) == {*MAIN_NODES, RAG_NODE, START, END}


# --- test 6: four decisions, the only conditional edges (AGT-02, D5-03) ---------------------------


def test_06_four_conditional_edges_decide_the_path_and_nothing_else_routes() -> None:
    nodes, _ = _nodes([])
    edges = build_agent_graph(nodes, checkpointer=None).get_graph().edges
    plain = {(edge.source, edge.target) for edge in edges if not edge.conditional}
    conditional = {(edge.source, edge.target) for edge in edges if edge.conditional}
    assert plain == {
        (START, "validate"),
        (RAG_NODE, "verify"),
        ("execute_task", "verify"),
        ("synthesise", END),
    }
    assert conditional == {
        ("validate", "analyse_intent"),
        ("validate", END),
        ("analyse_intent", RAG_NODE),
        ("analyse_intent", "plan"),
        ("plan", RAG_NODE),
        ("plan", "execute_task"),
        ("verify", RAG_NODE),
        ("verify", "execute_task"),
        ("verify", "synthesise"),
    }
    assert {source for source, _ in conditional} == {"validate", "analyse_intent", "plan", "verify"}


# --- test 7: the state and its one reducer (D5-04) ------------------------------------------------


def test_07_the_state_has_the_24_keys_and_messages_is_the_one_key_with_a_reducer() -> None:
    hints = typing.get_type_hints(AgentState, include_extras=True)
    assert tuple(hints) == STATE_KEYS
    assert len(hints) == 24
    reduced = {key for key, hint in hints.items() if typing.get_origin(hint) is typing.Annotated}
    assert reduced == {"messages"}
    assert hints["messages"].__metadata__ == (add_messages,)
    # The compiled graph reads it so: one channel with a reducer, every other one a last value.
    nodes, _ = _nodes([])
    channels = build_agent_graph(nodes, checkpointer=None).channels
    kinds = {key: type(channels[key]).__name__ for key in STATE_KEYS}
    assert {key for key, kind in kinds.items() if kind != "LastValue"} == {"messages"}


# --- test 8: the subgraph's working values stay out of the checkpoints (D5-05) -------------------


def test_08_w1_under_the_in_memory_checkpointer_keeps_no_working_value_of_the_subgraph() -> None:
    saver = new_checkpointer()
    assert isinstance(saver, InMemorySaver)
    nodes, transport = _nodes(W1)
    graph = build_agent_graph(nodes, checkpointer=saver)
    state = graph.invoke(_request(EX1), _config("test-08"))
    assert (state["route"], state["outcome"]) == ("simple", "answered")
    assert [item["chunk_id"] for item in state["retrieved"]] == ["p02-00000000a201"]
    assert len(transport.sent) == 3
    assert _namespaces(saver) == {""}
    assert _held(saver, WORKING_VALUES) == set()
    # The check reads the values: the run's own keys are there.
    assert _held(saver, ("retrieved", "standalone_question")) == {
        "retrieved",
        "standalone_question",
    }


# --- test 9: the conversation persists, and nothing else of a run (D5-06) -------------------------


def test_09_a_second_run_on_the_thread_sees_the_conversation_and_nothing_else() -> None:
    saver = new_checkpointer()
    first, _ = _nodes(W1)
    build_agent_graph(first, checkpointer=saver).invoke(_request(EX1), _config("test-09"))
    seen: list[dict[str, Any]] = []
    second, transport = _nodes(FOLLOW_UP_RUN, seen=seen)
    graph = build_agent_graph(second, checkpointer=saver)
    state = graph.invoke(_request(FOLLOW_UP), _config("test-09"))
    # validate of the second run received the first run's exchange, and its own question.
    (received,) = seen
    messages = received["messages"]
    assert [type(message) for message in messages] == [HumanMessage, AIMessage]
    assert [message.content for message in messages] == [EX1, W1_ANSWER]
    assert received["question"] == FOLLOW_UP
    # The intent call got the earlier question and the follow-up schema.
    assert f"Earlier question: {EX1}" in transport.sent[0]["prompt"]
    assert transport.sent[0]["response_format"]["json_schema"]["name"] == "intent_follow_up"
    # After it, the run's keys hold the second run's values only.
    values = graph.get_state(_config("test-09")).values
    assert [task["query"] for task in values["tasks"]] == [STANDALONE]
    assert [item["chunk_id"] for item in values["retrieved"]] == ["p10-00000000a101"]
    assert values["answer"] == FOLLOW_UP_ANSWER
    assert [item["chunk_id"] for item in values["citations"]] == ["p10-00000000a101"]
    assert state["standalone_question"] == STANDALONE
    assert [message.content for message in values["messages"]] == [
        EX1,
        W1_ANSWER,
        STANDALONE,
        FOLLOW_UP_ANSWER,
    ]


# --- test 10: the recursion limit (D5-03; S5-05; T-05-36) -----------------------------------------


@pytest.mark.parametrize("max_rounds", [1, 6, 50])
def test_10_the_recursion_limit_is_two_rounds_and_eight(max_rounds: int) -> None:
    limits = Limits(**(LIMITS.as_dict() | {"max_rounds": max_rounds}))
    assert recursion_limit(limits) == 2 * max_rounds + 8
    # The longest path, validate, analyse_intent, plan, a node and verify per round, then
    # synthesise, stays under it.
    assert 4 + 2 * max_rounds < recursion_limit(limits)


def test_10_w2_with_six_rounds_stays_under_the_limit_and_the_limit_is_applied() -> None:
    assert LIMITS.max_rounds == 6
    assert recursion_limit(LIMITS) == 20
    nodes, _ = _nodes(W2)
    graph = build_agent_graph(nodes, checkpointer=None)
    visited = [
        next(iter(update))
        for update in graph.stream(_request(EX2), _config(), stream_mode="updates")
    ]
    assert visited == W2_NODES
    # LangGraph counts a step per node: a limit of W2's ten nodes stops it.
    nodes, _ = _nodes(W2)
    with pytest.raises(GraphRecursionError):
        build_agent_graph(nodes, checkpointer=None).invoke(_request(EX2), _config(limit=10))


# --- test 11: LangSmith's OpenTelemetry modes are refused where the graph is built (D4-22) -------


@pytest.mark.parametrize(
    ("name", "value"), LANGSMITH_SETTINGS, ids=[name for name, _ in LANGSMITH_SETTINGS]
)
def test_11_langsmith_s_opentelemetry_modes_stop_the_build(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    nodes, _ = _nodes([])
    monkeypatch.setenv(name, value)
    made: list[str] = []
    real = graph_module.StateGraph

    def spy(*args: Any, **kwargs: Any) -> Any:
        made.append("StateGraph")
        return real(*args, **kwargs)

    monkeypatch.setattr(graph_module, "StateGraph", spy)
    with pytest.raises(ConfigError, match=name):
        build_agent_graph(nodes, checkpointer=None)
    assert made == []


@pytest.mark.parametrize("name", LANGSMITH_MODES)
def test_11_langsmith_s_mode_langsmith_builds_the_graph(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    nodes, _ = _nodes([])
    monkeypatch.setenv(name, "langsmith")
    graph = build_agent_graph(nodes, checkpointer=None)
    assert set(MAIN_NODES) < set(graph.get_graph().nodes)
