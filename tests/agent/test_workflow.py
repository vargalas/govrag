"""The main workflow end to end: the runner, what a run owns, and every walk-through through the
real graph and the real subgraph (plan 05-05, Task 3, tests 1 to 27).

Default suite (D5-05, D5-06, D5-18, D5-19, D5-22, D5-24). The replies are scripted, the store is
the ``MemoryStore`` of tests/agent_helpers.py and the embedder its ``HelperEmbedder``, so no test
calls a model or opens a database connection. Tests 18 and 27 replace the connection, the store,
the embedder and the subgraph through the runner module's names. Every barrier and every join has
a time-out.
"""

from __future__ import annotations

import copy
import json
import re
import threading
import uuid
from collections import Counter
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from test_agent_nodes import EXPECTED_CHECK

import agent_helpers
from agent_helpers import (
    ANSWER_WORD,
    BOOKLET_QUERY,
    CHILD_QUERY,
    CHUNK_IDS,
    CHUNK_WORDS,
    COUNTERSIGN_QUERY,
    DOCS_QUERY,
    EX1,
    EX3,
    EX5,
    GUIDE_QUERY,
    HELPER_MODEL,
    LOST_QUERY,
    NAME_QUERY,
    NEAR_QUESTION,
    QUESTION_WORD,
    SENTINEL_QUESTION,
    TIME_QUERY,
    VECTORS,
    W1_ANSWER,
    W1_SESSION,
    W5_SIMILARITY,
    W6_QUESTION,
    W6_STANDALONE,
    WALKTHROUGHS,
    MemoryResources,
    MeteredTransport,
    ScriptedRunner,
    agent_data,
    follow_up_reply,
    grade_reply,
    intent_reply,
    lookup_item,
    plan_reply,
    requirements_data,
    retrieve_item,
    run_walkthrough,
    scripted_runner,
    settings_for_tests,
)
from call_helpers import ScriptedTransport
from govrag.agent import runner as runner_module
from govrag.agent.graph import new_checkpointer
from govrag.agent.runner import AgentRunner, RunRequest, RunResources
from govrag.agent.runrecord import RECORD_KEYS
from govrag.agent.sessions import new_session_id
from govrag.agent.state import CHECK, LOOKUP, BackendUnavailable
from govrag.guard import StandInError
from govrag.llm.calls import CALL_ENTRY_KEYS, ModelUnavailable, Reply
from govrag.llm.cost import CostMeter
from govrag.llm.embeddings import EmbeddingError, EmbeddingNoAnswer
from govrag.migrations import SchemaBehind
from govrag.rag.graph import build_rag_subgraph
from govrag.rag.nodes import RagSettings
from govrag.rag.store import IndexMissing
from govrag.telemetry import disabled

W0, W1, W2, W3, W4, W5, W6 = (
    WALKTHROUGHS[name] for name in ("W0", "W1", "W2", "W3", "W4", "W5", "W6")
)
# W4 without its retrieval: a plan of one lookup (test 12).
LOOKUP_ONLY = [
    intent_reply("simple", "tool"),
    plan_reply("official copy of a lost birth certificate", lookup_item("certificate_copies")),
    "Ask the General Register Office [T1].",
]
BOOKLET_RULE = (
    "- Where the passport booklet of 2022 (p08) and a guide page differ, the guide page counts."
)
HEX_32 = re.compile(r"[0-9a-f]{32}")
QUESTION_LINE = re.compile(r"^Question: (.+)$", re.MULTILINE)
PASSAGE_LINE = re.compile(r"^\[(\d+)\] [^\n]*\n([^\n]*)$", re.MULTILINE)


# --- helpers of this file -------------------------------------------------------------------------


def _walk(name: str, **options: Any) -> tuple[ScriptedRunner, dict[str, Any]]:
    """The runner and the record of one walk-through; W6 runs after W1 in W1's session."""
    walk = WALKTHROUGHS[name]
    earlier = [W1] if name == "W6" else []
    replies = [reply for each in [*earlier, walk] for reply in each.replies]
    runner = scripted_runner(replies, **options)
    for each in earlier:
        assert run_walkthrough(runner, each)["outcome"] == "answered"
    return runner, run_walkthrough(runner, walk)


def _new_thread() -> str:
    return uuid.uuid4().hex


def _values(checkpointer: Any, thread: str) -> dict[str, Any]:
    """The state values of the thread's last checkpoint."""
    found = checkpointer.get_tuple({"configurable": {"thread_id": thread}})
    return {} if found is None else dict(found.checkpoint["channel_values"])


def _conversation(checkpointer: Any, thread: str) -> list[BaseMessage]:
    return list(_values(checkpointer, thread).get("messages") or [])


def _contents(checkpointer: Any, thread: str) -> list[str]:
    return [message.content for message in _conversation(checkpointer, thread)]


def _task(record: dict[str, Any], op: str) -> dict[str, Any]:
    (task,) = [task for task in record["tasks"] if task["op"] == op]
    return task


def _retrieved(record: dict[str, Any], task_id: str | None = None) -> list[str]:
    return [
        item["chunk_id"]
        for item in record["retrieved"]
        if task_id is None or item["task_id"] == task_id
    ]


def _passage(source: str, key: str) -> dict[str, Any]:
    return {
        "rank": 1,
        "similarity": 0.9,
        "source_id": source,
        "chunk_id": CHUNK_IDS[key],
        "title": f"Made-up title of {source}",
        "address": f"https://www.gov.uk/made-up-{source}",
        "part": "",
        "heading": "",
        "text": "A made-up passage.",
    }


class ByQuestion:
    """A transport for several runs at once: each call goes to the script of the question that
    its prompt names on its ``Question:`` line."""

    def __init__(self, scripts: dict[str, list[object]]) -> None:
        self.transports = {
            question: ScriptedTransport(replies) for question, replies in scripts.items()
        }

    def send(self, prompt: str, *, max_tokens: int, response_format: Any) -> Reply:
        (question,) = set(QUESTION_LINE.findall(prompt)) & set(self.transports)
        return self.transports[question].send(
            prompt, max_tokens=max_tokens, response_format=response_format
        )


def _answer(question: str) -> str:
    return f"The made-up answer to {question} [1]."


def _simple_script(question: str) -> list[object]:
    return [intent_reply(), grade_reply(1), _answer(question)]


def _shared_runner(
    scripts: dict[str, list[object]], *, checkpointer: Any = None, **options: Any
) -> AgentRunner:
    """One runner for several runs at once, each question with its own script."""
    router = ByQuestion(scripts)
    records, table = agent_data()
    return AgentRunner(
        settings_for_tests(),
        telemetry=disabled("test"),
        checkpointer=checkpointer if checkpointer is not None else new_checkpointer(),
        records=records,
        table=table,
        requirements=requirements_data(),
        transport=lambda meter: MeteredTransport(router, meter),
        **options,
    )


# --- the fakes of what a run opens (tests 18 and 27) ----------------------------------------------


class FakeConnection:
    def __init__(self) -> None:
        self.closed_by: list[str] = []

    def close(self) -> None:
        self.closed_by.append(threading.current_thread().name)


class OpenedStore:
    def __init__(self, connection: FakeConnection, identity: Any, schema: str) -> None:
        self.connection = connection
        self.identity = identity
        self.schema = schema


class StubEmbedder:
    """What the runner reads of an embedder: the pairs its replies reported, and the provider."""

    def __init__(self, reported_calls: Counter | None = None, provider: str | None = None) -> None:
        self.reported_calls: Counter = Counter(reported_calls or {})
        self.reported = set(self.reported_calls)
        self.last_model = None
        self.last_provider = provider

    def embed_query(self, text: str) -> list[float]:
        return list(VECTORS[text])


class RefusingEmbedder(StubEmbedder):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def embed_query(self, text: str) -> list[float]:
        raise self.error


class FakeSubgraph:
    def __init__(self, options: dict[str, Any], barrier: threading.Barrier | None) -> None:
        self.embedder = options["embedder"]
        self.store = options["store"]
        self.settings = options["settings"]
        self.invoked: list[dict[str, Any]] = []
        self._barrier = barrier

    def invoke(self, payload: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.invoked.append(copy.deepcopy(payload))
        if self._barrier is not None:
            self._barrier.wait()
        found = (
            _passage("p02", "p02-renewal")
            if payload["query"] == EX1
            else _passage("p03", "p03-first-child")
        )
        return {"passages": [found], "status": "found", "message": "1 passage found."}


class Opened:
    """Fakes of ``db.connect``, ``PgVectorStore.open``, ``build_embeddings`` and
    ``build_rag_subgraph`` that count their calls and hand out a new object at each."""

    def __init__(
        self,
        *,
        connect_error: Exception | None = None,
        open_error: Exception | None = None,
        embedder: Any = None,
        real_subgraph: bool = False,
        barrier: threading.Barrier | None = None,
    ) -> None:
        self.connect_error = connect_error
        self.open_error = open_error
        self.embedder = embedder
        self.real_subgraph = real_subgraph
        self.barrier = barrier
        self.lock = threading.Lock()
        self.connections: list[FakeConnection] = []
        self.stores: list[Any] = []
        self.embedders: list[Any] = []
        self.subgraphs: list[Any] = []

    def counts(self) -> tuple[int, int, int, int]:
        return len(self.connections), len(self.stores), len(self.embedders), len(self.subgraphs)

    def connect(self, settings: Any) -> FakeConnection:
        if self.connect_error is not None:
            raise self.connect_error
        connection = FakeConnection()
        with self.lock:
            self.connections.append(connection)
        return connection

    def open_store(self, connection: FakeConnection, identity: Any, *, schema: str) -> Any:
        if self.open_error is not None:
            raise self.open_error
        store = OpenedStore(connection, identity, schema)
        if self.real_subgraph:
            from agent_helpers import CHUNKS
            from rag_helpers import MemoryStore

            store = MemoryStore(CHUNKS)
        with self.lock:
            self.stores.append(store)
        return store

    def build_embeddings(self, settings: Any, *, meter: CostMeter) -> Any:
        embedder = self.embedder if self.embedder is not None else StubEmbedder()
        with self.lock:
            self.embedders.append(embedder)
        return embedder

    def build_subgraph(self, **options: Any) -> Any:
        graph = (
            build_rag_subgraph(**options)
            if self.real_subgraph
            else FakeSubgraph(options, self.barrier)
        )
        with self.lock:
            self.subgraphs.append(graph)
        return graph

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(runner_module, "db", SimpleNamespace(connect=self.connect))
        monkeypatch.setattr(runner_module, "PgVectorStore", SimpleNamespace(open=self.open_store))
        monkeypatch.setattr(runner_module, "build_embeddings", self.build_embeddings)
        monkeypatch.setattr(runner_module, "build_rag_subgraph", self.build_subgraph)


def _resources() -> RunResources:
    return RunResources(settings_for_tests(), meter=CostMeter(), telemetry=disabled("test"))


# --- tests 1 to 8: the walk-throughs (D5-24) ------------------------------------------------------


@pytest.mark.parametrize("name", list(WALKTHROUGHS))
def test_01_each_walkthrough_takes_its_nodes_and_counts(name: str) -> None:
    walk = WALKTHROUGHS[name]
    runner, record = _walk(name)
    assert [step["node"] for step in record["steps"]] == list(walk.nodes)
    assert (record["outcome"], record["route"]) == (walk.outcome, walk.route)
    counters = record["counters"]
    assert (counters["model_calls"], counters["tool_calls"], counters["rounds"]) == (
        walk.model_calls,
        walk.tool_calls,
        walk.rounds,
    )
    # The script was used up exactly.
    earlier = len(W1.replies) if name == "W6" else 0
    assert len(runner.script.sent) == earlier + len(walk.replies)


def test_02_w1_is_simple_and_w2_is_planned_with_three_tasks_of_their_own() -> None:
    _, w1 = _walk("W1")
    assert w1["route"] == "simple"
    assert [(task["task_id"], task["query"]) for task in w1["tasks"]] == [("t1", EX1)]
    _, w2 = _walk("W2")
    assert w2["route"] == "planned"
    expected = [
        ("t1", CHILD_QUERY, CHUNK_IDS["p03-first-child"]),
        ("t2", NAME_QUERY, CHUNK_IDS["p03-name-change"]),
        ("t3", TIME_QUERY, CHUNK_IDS["p10-timing"]),
    ]
    assert len(w2["tasks"]) == 3
    for task, (task_id, query, chunk) in zip(w2["tasks"], expected, strict=True):
        assert (task["task_id"], task["query"], task["status"]) == (task_id, query, "done")
        assert task["retrieval"]["status"] == "found"
        assert task["retrieval"]["chunk_ids"] == [chunk]
        assert task["evidence"] == [chunk]
    assert [(item["task_id"], item["chunk_id"]) for item in w2["retrieved"]] == [
        (task_id, chunk) for task_id, _, chunk in expected
    ]


def test_03_w4_keeps_the_lookups_rows_and_w3_and_w3b_the_check_of_their_record() -> None:
    _, w4 = _walk("W4")
    lookup = _task(w4, LOOKUP)
    assert lookup["tool_result"]["status"] == "ok"
    assert lookup["tool_result"]["result"]["category"] == "certificate_copies"
    assert len(lookup["tool_result"]["result"]["rows"]) == 4
    for name, record_id in (("W3", "R-01"), ("W3b", "R-02")):
        _, record = _walk(name)
        assert record["record_id"] == record_id
        check = _task(record, CHECK)
        assert check["tool_result"]["status"] == "ok"
        assert check["tool_result"]["result"] == EXPECTED_CHECK[record_id]


def test_04_the_carried_second_retrievals_find_their_chunk_at_rank_1() -> None:
    _, w2 = _walk("W2")
    (t3,) = [item for item in w2["retrieved"] if item["task_id"] == "t3"]
    assert (t3["rank"], t3["source_id"], t3["chunk_id"]) == (1, "p10", CHUNK_IDS["p10-timing"])
    _, w4 = _walk("W4")
    (t2,) = [item for item in w4["retrieved"] if item["task_id"] == "t2"]
    assert (t2["rank"], t2["source_id"], t2["chunk_id"]) == (1, "p01", CHUNK_IDS["p01-documents"])


def test_05_w5_finds_nothing_relevant_and_answers_without_a_grade_call() -> None:
    runner, record = _walk("W5")
    assert record["counters"]["nothing_relevant"] == 1
    assert [entry["step"] for entry in record["calls"]] == ["intent"]
    assert len(runner.script.sent) == 1
    assert record["retrieved"] == []
    assert record["answer"].startswith("Not enough evidence")


def test_06_passages_of_which_the_grade_keeps_none_give_not_enough_evidence() -> None:
    runner = scripted_runner([intent_reply(), grade_reply()])
    record = runner.run(RunRequest(NEAR_QUESTION), thread_id=_new_thread())
    assert len(record["retrieved"]) == 4
    assert not any(item["kept"] for item in record["retrieved"])
    assert record["outcome"] == "not_enough_evidence"
    assert record["counters"]["model_calls"] == 2
    assert [entry["step"] for entry in record["calls"]] == ["intent", "grade"]
    assert record["answer"].startswith("Not enough evidence")


def test_07_the_answer_gets_six_passages_each_tasks_best_first_and_the_booklet_rule() -> None:
    plan = plan_reply(
        "documents in the booklet and the guides",
        retrieve_item(BOOKLET_QUERY),
        retrieve_item(GUIDE_QUERY),
    )
    keep_four = grade_reply(1, 2, 3, 4)
    runner = scripted_runner(
        [intent_reply("several_parts"), plan, keep_four, keep_four, "An answer [1] [2]."]
    )
    record = runner.run(
        RunRequest("What do the booklet and the guides ask for?"), thread_id=_new_thread()
    )
    assert record["outcome"] == "answered"
    first = ["p08-booklet-1", "p08-booklet-2", "p01-documents", "p01-paper"]
    second = ["p02-renewal", "p02-photos", "p03-first-child", "p03-name-change"]
    assert _retrieved(record, "t1") == [CHUNK_IDS[key] for key in first]
    assert _retrieved(record, "t2") == [CHUNK_IDS[key] for key in second]
    assert [task["evidence"] for task in record["tasks"]] == [
        [CHUNK_IDS[key] for key in first],
        [CHUNK_IDS[key] for key in second],
    ]
    prompt = runner.script.sent[-1]["prompt"]
    shown = PASSAGE_LINE.findall(prompt)
    words = dict(zip(CHUNK_WORDS, CHUNK_IDS, strict=True))
    order = [next(key for word, key in words.items() if word in text) for _, text in shown]
    assert [number for number, _ in shown] == ["1", "2", "3", "4", "5", "6"]
    assert order == [
        "p08-booklet-1",
        "p02-renewal",
        "p08-booklet-2",
        "p02-photos",
        "p01-documents",
        "p03-first-child",
    ]
    assert BOOKLET_RULE in prompt


def test_08_w6_gets_w1s_question_and_not_its_answer_and_retrieves_its_standalone_question() -> None:
    runner, record = _walk("W6")
    intent = runner.script.sent[len(W1.replies)]
    assert f"Earlier question: {EX1}" in intent["prompt"]
    assert W1_ANSWER not in intent["prompt"]
    assert intent["response_format"]["json_schema"]["name"] == "intent_follow_up"
    assert record["standalone_question"] == W6_STANDALONE
    assert record["session_id"] == W1_SESSION
    assert runner.made[1].embedder.calls == [("embed_query", W6_STANDALONE)]
    assert _retrieved(record) == [CHUNK_IDS["p03-first-child"]]


# --- tests 9 to 13: the run's parts (D5-05, D5-18, D5-19) ----------------------------------------


def test_09_on_step_gets_each_finished_nodes_step_in_order() -> None:
    seen: list[dict[str, Any]] = []
    record = run_walkthrough(scripted_runner(W4.replies), W4, on_step=seen.append)
    assert seen == record["steps"]
    assert [step["node"] for step in seen] == list(W4.nodes)
    assert [step["n"] for step in seen] == list(range(1, len(W4.nodes) + 1))


@pytest.mark.parametrize("name", list(WALKTHROUGHS))
def test_10_every_record_has_its_keys_and_names_each_call_and_each_embedding_pair(
    name: str,
) -> None:
    _, record = _walk(name)
    assert tuple(record) == RECORD_KEYS
    assert HEX_32.fullmatch(record["run_id"])
    assert json.loads(json.dumps(record)) == record
    assert len(record["calls"]) == record["counters"]["model_calls"]
    assert all(tuple(entry) == CALL_ENTRY_KEYS for entry in record["calls"])
    assert tuple(record["embeddings_reported"]) == ("pairs", "last_provider")
    assert record["embeddings_reported"]["last_provider"] is None
    pairs = record["embeddings_reported"]["pairs"]
    queries = sum(1 for step in record["steps"] if step["node"] == "rag")
    if queries:
        assert pairs == [{"model": HELPER_MODEL, "system_fingerprint": None, "count": queries}]
    else:
        assert pairs == []
    if name == "W1":
        assert [entry["step"] for entry in record["calls"]] == ["intent", "grade", "synthesise"]
    if name == "W2":
        assert pairs[0]["count"] == 3


def test_11_the_subgraph_gets_the_query_alone_with_the_floor_and_its_spans_hang_under_agent_rag(
    monkeypatch: pytest.MonkeyPatch, otel_memory: Any
) -> None:
    built: list[dict[str, Any]] = []
    sent: list[dict[str, Any]] = []

    class Watched:
        def __init__(self, graph: Any) -> None:
            self.graph = graph

        def invoke(self, payload: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            sent.append(copy.deepcopy(payload))
            return self.graph.invoke(payload, *args, **kwargs)

    def spy(**options: Any) -> Watched:
        built.append(options)
        return Watched(build_rag_subgraph(**options))

    monkeypatch.setattr(runner_module, "build_rag_subgraph", spy)
    runner = scripted_runner([*W5.replies, *W4.replies], telemetry=otel_memory.telemetry)
    w5 = run_walkthrough(runner, W5)
    w4 = run_walkthrough(runner, W4)
    # The query alone, and the settings' floor.
    assert sent == [{"query": EX5}, {"query": LOST_QUERY}]
    assert [options["settings"] for options in built] == [
        RagSettings(top_k=8, max_passages=5, min_similarity=0.58)
    ] * 2
    assert all(options["telemetry"] is otel_memory.telemetry for options in built)
    # No search was limited to pages, and each took the settings' top_k.
    searches = [call for made in runner.made for call in made.store.calls]
    assert [(call["k"], call["source_ids"]) for call in searches] == [(8, None), (8, None)]
    # W5's best chunk lies at 0.54: the store has it, and the subgraph's floor keeps it out.
    (best,) = runner.made[0].store.search(VECTORS[EX5], k=1)
    assert best["chunk_id"] == CHUNK_IDS["p06-fees"]
    assert best["similarity"] == pytest.approx(W5_SIMILARITY)
    assert (w5["retrieved"], w5["counters"]["nothing_relevant"]) == ([], 1)
    # The spans: the node spans under agent.run, the subgraph's three under agent.rag.
    spans = otel_memory.finished_spans()
    (run_span,) = [
        span
        for span in spans
        if span.name == "agent.run" and span.attributes.get("run_id") == w4["run_id"]
    ]

    def children(parent: Any) -> list[Any]:
        return [
            span
            for span in spans
            if span.parent is not None and span.parent.span_id == parent.context.span_id
        ]

    assert sorted(span.name for span in children(run_span)) == sorted(
        f"agent.{node}" for node in W4.nodes
    )
    (rag_span,) = [span for span in children(run_span) if span.name == "agent.rag"]
    assert sorted(span.name for span in children(rag_span)) == [
        "rag.embed_query",
        "rag.search",
        "rag.select",
    ]


def test_12_a_runs_resources_are_closed_once_and_opened_only_for_a_retrieval() -> None:
    runner = scripted_runner(
        [*W1.replies, *LOOKUP_ONLY, intent_reply(), ModelUnavailable("OpenAITimeoutError")]
    )
    assert run_walkthrough(runner, W0)["outcome"] == "invalid_request"
    assert run_walkthrough(runner, W1)["outcome"] == "answered"
    lookup = runner.run(RunRequest(W4.request.question), thread_id=_new_thread())
    assert [step["node"] for step in lookup["steps"]] == [
        "validate",
        "analyse_intent",
        "plan",
        "execute_task",
        "verify",
        "synthesise",
    ]
    failed = runner.run(RunRequest(EX1), thread_id=_new_thread())
    assert failed["outcome"] == "model_unavailable"
    assert [made.closed for made in runner.made] == [1, 1, 1, 1]
    assert [made.opened for made in runner.made] == [0, 1, 0, 1]
    assert [made.embedder is None for made in runner.made] == [True, False, True, False]


def test_13_the_runs_meter_feeds_the_process_meter() -> None:
    process = CostMeter()
    priced = [
        Reply(text=json.dumps(intent_reply()), finish_reason="stop", cost=0.00001),
        Reply(text=json.dumps(grade_reply(1)), finish_reason="stop", cost=0.00002),
        Reply(text=W1_ANSWER, finish_reason="stop", cost=0.00003),
    ]
    runner = scripted_runner([*priced, *W5.replies], process_meter=process)
    w1 = run_walkthrough(runner, W1)
    w5 = run_walkthrough(runner, W5)
    # W1: three priced replies and one query of the embedder without a cost.
    assert w1["cost_usd"] == pytest.approx(0.00006)
    assert w1["calls_without_cost"] == 1
    # W5: one reply and one query, neither with a cost.
    assert (w5["cost_usd"], w5["calls_without_cost"]) == (None, 2)
    assert process.calls == 4 + 2
    assert process.calls_without_cost == 1 + 2
    assert process.total_cost == pytest.approx(0.00006)


# --- tests 14 to 18: failures (D5-07) -------------------------------------------------------------


def test_14_an_unavailable_model_at_the_grade_ends_the_run_with_its_failed_step() -> None:
    seen: list[dict[str, Any]] = []
    runner = scripted_runner([intent_reply(), ModelUnavailable("OpenAITimeoutError")])
    record = run_walkthrough(runner, W1, on_step=seen.append)
    assert record["outcome"] == "model_unavailable"
    assert record["answer"] == ""
    assert record["errors"] == [{"node": "verify", "error_type": "OpenAITimeoutError"}]
    assert [step["node"] for step in record["steps"]] == [
        "validate",
        "analyse_intent",
        "rag",
        "verify",
    ]
    assert record["steps"][-1]["outcome"] == "failed"
    assert record["counters"]["model_calls"] == 2
    assert record["calls"][-1] == {
        "step": "grade",
        "model": None,
        "provider": None,
        "outcome": "failed",
        "cost_usd": None,
    }
    assert seen == record["steps"]
    assert seen[-1]["outcome"] == "failed"
    assert [made.closed for made in runner.made] == [1]
    assert json.loads(json.dumps(record)) == record


class _Unreachable:
    """A subgraph whose database is gone."""

    def invoke(self, payload: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        raise psycopg.OperationalError("made-up: the database is gone")


def _first_build_fails(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    builds: list[dict[str, Any]] = []

    def build(**options: Any) -> Any:
        builds.append(options)
        return _Unreachable() if len(builds) == 1 else build_rag_subgraph(**options)

    monkeypatch.setattr(runner_module, "build_rag_subgraph", build)
    return builds


def test_15_an_unavailable_backend_in_the_retrieval_ends_the_run_at_rag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _first_build_fails(monkeypatch)
    runner = scripted_runner([intent_reply()])
    record = run_walkthrough(runner, W1)
    assert record["outcome"] == "backend_unavailable"
    assert (record["steps"][-1]["node"], record["steps"][-1]["outcome"]) == ("rag", "failed")
    assert record["errors"] == [{"node": "rag", "error_type": "OperationalError"}]
    assert "database is gone" not in json.dumps(record)
    assert [made.closed for made in runner.made] == [1]


def test_16_after_a_failed_run_the_next_run_of_the_session_works_with_its_own_exchange(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builds = _first_build_fails(monkeypatch)
    runner = scripted_runner([intent_reply(), *W1.replies])
    assert run_walkthrough(runner, W1)["outcome"] == "backend_unavailable"
    assert _conversation(runner.checkpointer, W1_SESSION) == []
    record = run_walkthrough(runner, W1)
    assert record["outcome"] == "answered"
    assert len(builds) == 2
    messages = _conversation(runner.checkpointer, W1_SESSION)
    assert [type(message) for message in messages] == [HumanMessage, AIMessage]
    assert [message.content for message in messages] == [EX1, W1_ANSWER]
    # The failed run left no earlier question: the second intent call is the plain one.
    assert runner.script.sent[1]["response_format"]["json_schema"]["name"] == "intent"


def test_17_another_exception_leaves_run_and_the_resources_are_still_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Broken:
        def invoke(self, payload: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("made-up defect")

    monkeypatch.setattr(runner_module, "build_rag_subgraph", lambda **options: Broken())
    runner = scripted_runner([intent_reply()])
    with pytest.raises(RuntimeError, match="made-up defect"):
        run_walkthrough(runner, W1)
    assert [(made.opened, made.closed) for made in runner.made] == [(1, 1)]


def test_18_run_resources_open_nothing_before_the_first_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = Opened()
    opened.install(monkeypatch)
    resources = _resources()
    assert opened.counts() == (0, 0, 0, 0)
    assert resources.stand_in() is False
    assert resources.embeddings_reported() == {"pairs": [], "last_provider": None}
    resources.close()  # nothing was opened, so nothing is closed
    assert opened.counts() == (0, 0, 0, 0)
    result = resources.retrieve(EX1)
    assert result["status"] == "found"
    assert opened.counts() == (1, 1, 1, 1)
    # The store got the run's connection and the schema; the subgraph the store, the embedder,
    # the settings' floor, and the query alone.
    (connection,), (store,), (subgraph,) = opened.connections, opened.stores, opened.subgraphs
    assert store.connection is connection
    assert store.schema == settings_for_tests().db_schema
    assert (subgraph.store, subgraph.embedder) == (store, opened.embedders[0])
    assert subgraph.settings == RagSettings(top_k=8, max_passages=5, min_similarity=0.58)
    resources.retrieve(CHILD_QUERY)
    assert opened.counts() == (1, 1, 1, 1)
    assert subgraph.invoked == [{"query": EX1}, {"query": CHILD_QUERY}]
    assert connection.closed_by == []
    resources.close()
    assert len(connection.closed_by) == 1


@pytest.mark.parametrize(
    ("error", "name"),
    [
        (psycopg.OperationalError("made-up: secret-host refused"), "OperationalError"),
        (psycopg.errors.UndefinedTable("made-up: secret-table"), "UndefinedTable"),
    ],
)
def test_18_a_connection_that_fails_gives_backend_unavailable_with_the_class_name(
    monkeypatch: pytest.MonkeyPatch, error: Exception, name: str
) -> None:
    Opened(connect_error=error).install(monkeypatch)
    resources = _resources()
    with pytest.raises(BackendUnavailable) as caught:
        resources.retrieve(EX1)
    assert caught.value.error_type == name
    assert "secret" not in str(caught.value)
    assert (caught.value.__cause__, caught.value.__context__) == (None, None)
    resources.close()


@pytest.mark.parametrize(
    ("error", "name"),
    [
        (IndexMissing("made-up: no index"), "IndexMissing"),
        (SchemaBehind("made-up"), "SchemaBehind"),
    ],
)
def test_18_a_missing_index_gives_backend_unavailable_and_the_connection_is_still_closed(
    monkeypatch: pytest.MonkeyPatch, error: Exception, name: str
) -> None:
    opened = Opened(open_error=error)
    opened.install(monkeypatch)
    resources = _resources()
    with pytest.raises(BackendUnavailable) as caught:
        resources.retrieve(EX1)
    assert caught.value.error_type == name
    (connection,) = opened.connections
    assert connection.closed_by == []
    resources.close()
    assert len(connection.closed_by) == 1


@pytest.mark.parametrize(
    ("error", "name"),
    [
        (EmbeddingError("made-up: secret"), "EmbeddingError"),
        (EmbeddingNoAnswer("made-up: secret"), "EmbeddingNoAnswer"),
        (StandInError("made-up: secret"), "StandInError"),
    ],
)
def test_18_an_embedder_that_fails_gives_model_unavailable_with_the_class_name(
    monkeypatch: pytest.MonkeyPatch, error: Exception, name: str
) -> None:
    opened = Opened(embedder=RefusingEmbedder(error), real_subgraph=True)
    opened.install(monkeypatch)
    resources = _resources()
    with pytest.raises(ModelUnavailable) as caught:
        resources.retrieve(EX1)
    assert caught.value.error_type == name
    assert "secret" not in str(caught.value)
    assert (caught.value.__cause__, caught.value.__context__) == (None, None)
    resources.close()
    assert len(opened.connections[0].closed_by) == 1


def test_18_stand_in_and_the_embedders_pairs_are_read_from_the_runs_embedder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = Counter(
        {
            ("made-up/embed-b", "fp-2"): 2,
            ("made-up/embed-a", None): 1,
            (None, None): 3,
            ("made-up/embed-a", "fp-1"): 1,
        }
    )
    Opened(embedder=StubEmbedder(calls, provider="Made-up-Provider")).install(monkeypatch)
    resources = _resources()
    resources.retrieve(EX1)
    assert resources.stand_in() is False
    assert resources.embeddings_reported() == {
        "pairs": [
            {"model": None, "system_fingerprint": None, "count": 3},
            {"model": "made-up/embed-a", "system_fingerprint": None, "count": 1},
            {"model": "made-up/embed-a", "system_fingerprint": "fp-1", "count": 1},
            {"model": "made-up/embed-b", "system_fingerprint": "fp-2", "count": 2},
        ],
        "last_provider": "Made-up-Provider",
    }
    resources.close()
    Opened(embedder=StubEmbedder(Counter({("govrag-dummy", None): 1}))).install(monkeypatch)
    marked = _resources()
    assert marked.stand_in() is False
    marked.retrieve(EX1)
    assert marked.stand_in() is True
    marked.close()


# --- tests 19 to 23: sessions (D5-06) -------------------------------------------------------------


def test_19_two_sessions_do_not_read_each_other() -> None:
    other = new_session_id()
    runner = scripted_runner([*W1.replies, intent_reply()])
    run_walkthrough(runner, W1)
    record = runner.run(RunRequest(W6_QUESTION, session_id=other), thread_id=other)
    intent = runner.script.sent[len(W1.replies)]
    assert "Earlier question" not in intent["prompt"]
    assert EX1 not in intent["prompt"]
    assert intent["response_format"]["json_schema"]["name"] == "intent"
    assert record["standalone_question"] == W6_QUESTION
    assert _contents(runner.checkpointer, W1_SESSION) == [EX1, W1_ANSWER]
    assert _contents(runner.checkpointer, other) == [W6_QUESTION, record["answer"]]


def test_20_the_conversation_keeps_the_last_five_exchanges() -> None:
    session = new_session_id()
    standalones = [CHILD_QUERY, NAME_QUERY, TIME_QUERY, DOCS_QUERY, COUNTERSIGN_QUERY]
    replies: list[object] = [*W1.replies]
    for number, standalone in enumerate(standalones, start=2):
        replies += [follow_up_reply(standalone), grade_reply(1), f"Made-up answer {number} [1]."]
    runner = scripted_runner(replies)
    assert (
        runner.run(RunRequest(EX1, session_id=session), thread_id=session)["outcome"] == "answered"
    )
    for number in range(2, 7):
        record = runner.run(
            RunRequest(f"And part {number}?", session_id=session), thread_id=session
        )
        assert record["outcome"] == "answered"
    messages = _conversation(runner.checkpointer, session)
    assert len(messages) == 10
    assert [message.content for message in messages] == [
        text
        for number, standalone in enumerate(standalones, start=2)
        for text in (standalone, f"Made-up answer {number} [1].")
    ]
    assert len(runner.script.sent) == len(replies)


def test_21_nothing_but_the_conversation_reaches_the_next_run() -> None:
    session = new_session_id()
    runner = scripted_runner(
        [*WALKTHROUGHS["W3"].replies, follow_up_reply(EX1), grade_reply(1), W1_ANSWER]
    )
    first = runner.run(RunRequest(EX3, session_id=session, record_id="R-01"), thread_id=session)
    assert (first["record_id"], first["outcome"]) == ("R-01", "answered")
    assert first["plan"] is not None
    record = runner.run(RunRequest(EX1, session_id=session), thread_id=session)
    assert record["outcome"] == "answered"
    assert (record["record_id"], record["plan"]) == (None, None)
    assert [(task["task_id"], task["op"], task["query"]) for task in record["tasks"]] == [
        ("t1", "retrieve", EX1)
    ]
    assert _retrieved(record) == [CHUNK_IDS["p02-renewal"]]
    assert record["verification"]["tasks"] == [{"task_id": "t1", "verdict": "supported"}]
    values = _values(runner.checkpointer, session)
    assert (values["record"], values["plan"], values["tool_results"]) == (None, None, [])
    assert [task["task_id"] for task in values["tasks"]] == ["t1"]


def test_22_an_invalid_request_and_a_failed_run_append_nothing() -> None:
    runner = scripted_runner([*W1.replies, ModelUnavailable("OpenAITimeoutError")])
    run_walkthrough(runner, W1)
    assert _contents(runner.checkpointer, W1_SESSION) == [EX1, W1_ANSWER]
    invalid = runner.run(RunRequest("   ", session_id=W1_SESSION), thread_id=W1_SESSION)
    assert invalid["outcome"] == "invalid_request"
    assert _contents(runner.checkpointer, W1_SESSION) == [EX1, W1_ANSWER]
    failed = runner.run(RunRequest(W6_QUESTION, session_id=W1_SESSION), thread_id=W1_SESSION)
    assert failed["outcome"] == "model_unavailable"
    assert _contents(runner.checkpointer, W1_SESSION) == [EX1, W1_ANSWER]


def test_23_six_runs_at_once_in_six_sessions_keep_to_their_own() -> None:
    own = {
        EX1: "p02-renewal",
        CHILD_QUERY: "p03-first-child",
        NAME_QUERY: "p03-name-change",
        TIME_QUERY: "p10-timing",
        DOCS_QUERY: "p01-documents",
        COUNTERSIGN_QUERY: "p01-paper",
    }
    made: list[MemoryResources] = []

    def resources(meter: CostMeter) -> MemoryResources:
        found = MemoryResources(settings_for_tests(), meter=meter, telemetry=disabled("test"))
        made.append(found)
        return found

    checkpointer = new_checkpointer()
    runner = _shared_runner(
        {question: _simple_script(question) for question in own},
        checkpointer=checkpointer,
        resources=resources,
    )
    sessions = {question: new_session_id() for question in own}
    barrier = threading.Barrier(len(own), timeout=10)
    records: dict[str, dict[str, Any]] = {}
    failures: list[BaseException] = []

    def run(question: str) -> None:
        try:
            barrier.wait()
            session = sessions[question]
            records[question] = runner.run(
                RunRequest(question, session_id=session), thread_id=session
            )
        except BaseException as error:  # handed to the test thread
            failures.append(error)

    threads = [threading.Thread(target=run, args=(question,)) for question in own]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    assert failures == []
    assert len({record["run_id"] for record in records.values()}) == len(own)
    for question, key in own.items():
        record = records[question]
        assert record["session_id"] == sessions[question]
        assert [step["node"] for step in record["steps"]] == list(W1.nodes)
        assert _retrieved(record) == [CHUNK_IDS[key]]
        assert record["answer"] == _answer(question)
        assert _contents(checkpointer, sessions[question]) == [question, _answer(question)]
    assert len(made) == len(own)
    assert all((found.opened, found.closed) == (1, 1) for found in made)


# --- tests 24 to 26: telemetry and the stand-in (D5-22) -------------------------------------------


def test_24_one_agent_run_event_per_run_and_no_text_of_a_run_in_telemetry(otel_memory: Any) -> None:
    sentinel_answer = f"Send your old passport, {ANSWER_WORD} [1]."
    runner = scripted_runner(
        [intent_reply(), grade_reply(1), sentinel_answer, *WALKTHROUGHS["W3"].replies],
        telemetry=otel_memory.telemetry,
    )
    first = runner.run(RunRequest(SENTINEL_QUESTION), thread_id=_new_thread())
    second = run_walkthrough(runner, WALKTHROUGHS["W3"])
    # The words went through the runs.
    assert ANSWER_WORD in first["answer"]
    assert first["standalone_question"] == SENTINEL_QUESTION
    records, _ = agent_data()
    label = records["R-01"].label
    events = [record for record in otel_memory.finished_logs() if record.body == "agent.run"]
    assert len(events) == 2
    for event, record in zip(events, (first, second), strict=True):
        fields = dict(event.attributes)
        counters = record["counters"]
        assert fields["run_id"] == record["run_id"]
        assert fields["outcome"] == record["outcome"] == "answered"
        assert (fields["model_calls"], fields["tool_calls"], fields["rounds"]) == (
            counters["model_calls"],
            counters["tool_calls"],
            counters["rounds"],
        )
        assert fields["duration_ms"] > 0
        assert "cost_usd" not in fields  # no reply reported a cost
    text = otel_memory.exported_text()
    for word in (QUESTION_WORD, ANSWER_WORD, label, *CHUNK_WORDS):
        assert word not in text, word


def test_25_the_records_trace_id_is_that_of_the_agent_run_span(otel_memory: Any) -> None:
    runner, record = _walk("W1", telemetry=otel_memory.telemetry)
    (span,) = [span for span in otel_memory.finished_spans() if span.name == "agent.run"]
    assert record["trace_id"] == format(span.context.trace_id, "032x")
    assert HEX_32.fullmatch(record["trace_id"])
    assert span.attributes["outcome"] == "answered"
    _, plain = _walk("W1")
    assert plain["trace_id"] is None


def test_26_stand_in_follows_the_replies_and_the_calls_name_their_model_and_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    named = [
        Reply(
            text=json.dumps(intent_reply()),
            finish_reason="stop",
            model="made-up/chat-a",
            provider="Made-up-Provider",
        ),
        Reply(text=json.dumps(grade_reply(1)), finish_reason="stop", model="made-up/chat-b"),
        W1_ANSWER,
    ]
    record = run_walkthrough(scripted_runner(named), W1)
    assert record["stand_in"] is False
    assert [(entry["model"], entry["provider"]) for entry in record["calls"]] == [
        ("made-up/chat-a", "Made-up-Provider"),
        ("made-up/chat-b", None),
        (None, None),
    ]
    marked = [
        Reply(
            text=json.dumps(intent_reply()),
            finish_reason="stop",
            model="govrag-dummy",
            stand_in=True,
        ),
        grade_reply(1),
        W1_ANSWER,
    ]
    record = run_walkthrough(scripted_runner(marked), W1)
    assert record["stand_in"] is True
    assert record["calls"][0]["model"] == "govrag-dummy"
    # The embedder's replies count too (T-05-40): no chat reply carries the marker, and the run's
    # embedder names the stand-in model.
    monkeypatch.setattr(agent_helpers, "HELPER_MODEL", "govrag-dummy")
    record = run_walkthrough(scripted_runner(W1.replies), W1)
    assert [entry["model"] for entry in record["calls"]] == [None, None, None]
    assert record["embeddings_reported"]["pairs"] == [
        {"model": "govrag-dummy", "system_fingerprint": None, "count": 1}
    ]
    assert record["stand_in"] is True


# --- test 27: parallel runs share nothing a run opens (D5-19; carried from Phase 4) --------------


def test_27_two_parallel_runs_share_nothing_that_a_run_opens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = Opened(barrier=threading.Barrier(2, timeout=10))
    opened.install(monkeypatch)
    questions = (EX1, CHILD_QUERY)
    runner = _shared_runner({question: _simple_script(question) for question in questions})
    records: dict[str, tuple[dict[str, Any], str]] = {}
    failures: list[BaseException] = []

    def run(question: str) -> None:
        try:
            record = runner.run(RunRequest(question), thread_id=_new_thread())
            records[question] = (record, threading.current_thread().name)
        except BaseException as error:  # handed to the test thread
            failures.append(error)

    threads = [
        threading.Thread(target=run, args=(question,), name=f"run-{number}")
        for number, question in enumerate(questions)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    assert failures == []
    # Each fake was called twice and handed out two different objects.
    assert opened.counts() == (2, 2, 2, 2)
    for objects in (opened.connections, opened.stores, opened.embedders, opened.subgraphs):
        assert len({id(item) for item in objects}) == 2
    # Each run's retrieval went through its own subgraph, store and connection, and each
    # connection was closed once, by the run that opened it.
    for subgraph in opened.subgraphs:
        (payload,) = subgraph.invoked
        record, thread_name = records[payload["query"]]
        assert _retrieved(record) == [
            CHUNK_IDS["p02-renewal" if payload["query"] == EX1 else "p03-first-child"]
        ]
        assert subgraph.store in opened.stores
        assert subgraph.embedder in opened.embedders
        assert subgraph.store.connection.closed_by == [thread_name]
    assert {id(subgraph.store) for subgraph in opened.subgraphs} == {
        id(store) for store in opened.stores
    }
