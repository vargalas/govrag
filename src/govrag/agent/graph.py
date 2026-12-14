"""The main workflow as one LangGraph graph: its state, its seven nodes and four decisions (D5-03,
D5-04; AGT-01, AGT-02).

The six main nodes are ``MAIN_NODES``: validate, analyse_intent, plan, execute_task, verify and
synthesise (AGT-01). The seventh, ``rag``, is the retrieval subgraph's place in the graph: the node
calls the compiled subgraph with a task's query alone and copies the result into the task and into
``retrieved`` (D5-05), so it counts toward no node total (RAG-01). The four decisions of
``govrag.agent.nodes`` are the graph's conditional edges, after validate, analyse_intent, plan and
verify, each with its explicit map of targets. rag and execute_task go to verify, and synthesise
ends the run; nothing else routes (AGT-02).

``AgentState`` holds the 24 keys of ``STATE_KEYS``. ``messages`` is the conversation and the one
key with a reducer, LangGraph's ``add_messages``. Every other key is written whole by the node that
changes it, and validate writes all of them afresh, so a session keeps its conversation and
nothing else of a run (D5-06). This module holds no ``from __future__ import annotations``, so
LangGraph reads the reducer as it is written.

``new_checkpointer`` gives the process its one in-memory checkpointer, whose threads are the
sessions (D5-06). ``recursion_limit`` bounds the steps of a run: the longest path has
4 + 2 × max_rounds nodes, and LangGraph's own default of this version, 10007, would let a defect
loop for a long time (S5-05; T-05-36).

The builder first calls the refusal that the model clients and the subgraph's builder call, and
builds nothing while LangSmith would export its runs through OpenTelemetry (D4-22). This module
and ``govrag.rag.graph`` are the two modules of GovRAG that import LangGraph. No command module
imports either at module level.
"""

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from govrag.agent.nodes import AgentNodes, after_intent, after_validate, after_verify, next_task
from govrag.agent.state import Limits
from govrag.llm import keep_langsmith_apart

MAIN_NODES = ("validate", "analyse_intent", "plan", "execute_task", "verify", "synthesise")
RAG_NODE = "rag"
# The nodes in the order they are added: the order of govrag.agent.state.NODES.
_ADDED = ("validate", "analyse_intent", "plan", RAG_NODE, "execute_task", "verify", "synthesise")


class AgentState(TypedDict, total=False):
    """The state of one run: the 24 keys of ``STATE_KEYS`` in their order (D5-04).

    None collides with the subgraph's keys (``query``, ``context``, ``passages``, ``status``,
    ``message``). ``question`` and ``record_id`` are as the request sent them, so validate can
    refuse what is not text or not a known record.
    """

    run_id: str
    session_id: str | None
    trace_id: str | None
    question: Any
    standalone_question: str | None
    record_id: Any
    record: dict[str, Any] | None
    messages: Annotated[list[AnyMessage], add_messages]
    route: str | None
    intent: dict[str, Any] | None
    plan: dict[str, Any] | None
    tasks: list[dict[str, Any]]
    current_task: str | None
    retrieved: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    counters: dict[str, int]
    limits: dict[str, int]
    errors: list[dict[str, Any]]
    verification: dict[str, Any] | None
    outcome: str | None
    answer: str
    citations: list[dict[str, Any]]
    steps: list[dict[str, Any]]
    simulated_events: list[dict[str, Any]]


def build_agent_graph(
    nodes: AgentNodes, *, checkpointer: BaseCheckpointSaver | None
) -> CompiledStateGraph:
    """The compiled main graph over the nodes of one run, with ``checkpointer`` (D5-03).

    Raises ``ConfigError``, naming the variable, before anything is built when LangSmith would
    export its runs through OpenTelemetry.
    """
    keep_langsmith_apart()
    builder = StateGraph(AgentState)
    for name in _ADDED:
        builder.add_node(name, getattr(nodes, name))
    builder.add_edge(START, "validate")
    builder.add_conditional_edges(
        "validate", after_validate, {"analyse_intent": "analyse_intent", "end": END}
    )
    builder.add_conditional_edges("analyse_intent", after_intent, {"rag": RAG_NODE, "plan": "plan"})
    builder.add_conditional_edges(
        "plan", next_task, {"rag": RAG_NODE, "execute_task": "execute_task"}
    )
    builder.add_edge(RAG_NODE, "verify")
    builder.add_edge("execute_task", "verify")
    builder.add_conditional_edges(
        "verify",
        after_verify,
        {"rag": RAG_NODE, "execute_task": "execute_task", "synthesise": "synthesise"},
    )
    builder.add_edge("synthesise", END)
    return builder.compile(checkpointer=checkpointer)


def new_checkpointer() -> InMemorySaver:
    """The in-memory checkpointer of a process: one thread per session (D5-06)."""
    return InMemorySaver()


def recursion_limit(limits: Limits) -> int:
    """The most steps a run may take: ``2 * max_rounds + 8``, above the longest path's
    ``4 + 2 * max_rounds`` nodes (S5-05)."""
    return 2 * limits.max_rounds + 8
