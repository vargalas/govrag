"""The RAG subgraph: the three steps of ``RagNodes`` as a LangGraph StateGraph (D4-14; RAG-01).

``build_rag_subgraph`` compiles a graph with its own input schema, ``RagInput`` (the query, and
optionally the context of the task it belongs to), its own output schema, ``RagOutput`` (the
passages, closest first, with their source and chunk ids; the status ``found`` or
``nothing_relevant``; a short message; and the context, when one was given), and three nodes,
``embed_query``, ``search`` and ``select``, which are the steps of ``RagNodes`` themselves. The
working values ``query_vector`` and ``candidates`` stay inside.

It is compiled with ``checkpointer=False``: it never checkpoints, alone or under a parent graph
that does (D5-05). Compiled with ``None``, it would take the checkpointer of such a parent and
write checkpoints of its own under the namespace ``rag:<id>``, and the query's vector and the
candidates with their text would be stored with the parent's state at each step (review M-2). Run
alone, it keeps nothing from one call to the next either way.

A search limited to some pages through the context's ``source_ids`` does not find a block that the
corpus keeps on an earlier page only: a block that several pages share is stored once, with the
first of them in page order (D4-08, D4-26).

The subgraph knows nothing of plans or tools and writes no answer: Response synthesis writes the
answer outside it (spec section 2). Its embedder and its store are passed in, so it is tested
alone. For a parent graph it is one node: the main workflow calls it, and it counts toward no node
total (RAG-01).

LangSmith traces a LangGraph run as a whole, and its OpenTelemetry modes would export that run on
their own, beside GovRAG's telemetry. So the builder first calls the refusal that the model
clients call, and builds nothing while one of those modes is set (D4-22).

Two modules of GovRAG import LangGraph: this one and ``govrag.agent.graph``, the main workflow
around it. No command module imports either at module level, so building the command parser does
not load LangGraph.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from govrag.llm import keep_langsmith_apart
from govrag.rag.nodes import Embedder, RagNodes, RagSettings, Store
from govrag.rag.schemas import RagInput, RagOutput, RagState
from govrag.telemetry import Telemetry

# The nodes, in the order they run; each is the step of RagNodes of the same name.
NODES = ("embed_query", "search", "select")


def build_rag_subgraph(
    *,
    embedder: Embedder,
    store: Store,
    settings: RagSettings,
    telemetry: Telemetry | None = None,
    reported_model: Callable[[], str | None] | None = None,
) -> CompiledStateGraph:
    """The compiled RAG subgraph: input ``RagInput``, output ``RagOutput``, three nodes.

    ``settings`` has no default: the similarity floor is this layer's control against unrelated
    passages, so a caller passes it on purpose, usually ``RagSettings.from_settings`` (ruling
    192). Raises ``ConfigError``, naming the variable, before anything is built when langsmith
    would export its runs through OpenTelemetry.
    """
    keep_langsmith_apart()
    nodes = RagNodes(
        embedder=embedder,
        store=store,
        settings=settings,
        telemetry=telemetry,
        reported_model=reported_model,
    )
    builder = StateGraph(RagState, input_schema=RagInput, output_schema=RagOutput)
    for name in NODES:
        builder.add_node(name, getattr(nodes, name))
    for before, after in pairwise((START, *NODES, END)):
        builder.add_edge(before, after)
    # False, not None: no checkpointer, also under a parent that has one (D5-05; review M-2).
    return builder.compile(checkpointer=False)
