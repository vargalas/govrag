"""The walk-throughs of D5-24 as test data, a small corpus, and a runner with scripted replies
(plan 05-05, Task 3).

The tests of plan 05-06 use the names ``Walkthrough``, ``WALKTHROUGHS``, ``settings_for_tests``,
``agent_data`` and ``scripted_runner``; the other names here serve this plan's tests. This file
imports nothing from a test module, so a test in any folder can import it.

The corpus is ten invented chunks for a ``MemoryStore``. Each text holds a sentinel word of its
own (``CHUNK_WORDS``), which telemetry must never carry. The vectors have 1,024 numbers:

- cluster A lies around axis 0: the two chunks of p08 (the passport booklet of 2022), then the
  documents chunk and the paper-form chunk of p01;
- cluster B lies around axis 1: the renewal and the photo chunk of p02, then the first-child and
  the name-change chunk of p03;
- each of those eight chunks also has an axis of its own, and lies at 0.78, 0.74, 0.70 or 0.66 to
  its cluster's axis and at sqrt(1 - a²) to its own, so both are above the floor of 0.58. A query
  on a chunk's own axis finds that chunk alone; a query on a cluster's axis finds the cluster's
  four chunks in that order;
- the timing chunk of p10 and a fee chunk of p06 each lie on an axis of their own. W5's question
  lies at 0.54 to the fee chunk and at right angles to every other chunk: below the floor, so the
  subgraph finds nothing relevant.

``scripted_runner`` gives an ``AgentRunner`` whose runs all read one script of replies, in order,
and each open their own ``MemoryResources``: the runner's own retrieval, the subgraph, its input
and its error mapping, over the ``MemoryStore`` and the helper's embedder, with no connection. The
embedder names the model ``agent-helpers-embedder`` without a fingerprint and no provider; each
query and each reply is counted on the run's meter without a cost, as the real ones count them.
"""

from __future__ import annotations

import functools
import math
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from call_helpers import ScriptedTransport
from govrag.agent.graph import new_checkpointer
from govrag.agent.lookup import DepartmentTable
from govrag.agent.records import Record
from govrag.agent.requirements import RequirementsTable
from govrag.agent.runner import AgentRunner, RunRequest, RunResources, load_agent_data
from govrag.agent.state import CHECK, LOOKUP, is_session_id
from govrag.config import Settings
from govrag.doctoral import StepReporter
from govrag.doctoral import create_app as create_mock
from govrag.ingestion.plan import chunk_id
from govrag.llm.calls import Reply
from govrag.llm.cost import CostMeter
from govrag.telemetry import Telemetry, disabled
from rag_helpers import DIM, FakeEmbedder, MemoryStore, stored

ROOT = Path(__file__).resolve().parents[1]
HELPER_MODEL = "agent-helpers-embedder"

# --- the questions and the queries ----------------------------------------------------------------

# The five example questions of docs/PROBLEM.md (EX2 in its first wording), and W6's follow-up.
EX1 = "What do I need to renew an adult passport?"
EX2 = (
    "My daughter is 12 and needs her first passport. The surname she uses is not the one on her "
    "birth certificate. What do I send, and how long does it take?"
)
EX3 = (
    "This application has a birth certificate and two photos. Is it complete for a first adult "
    "passport?"
)
EX4 = "Which office deals with a lost birth certificate that I need for the application?"
EX5 = "What is the fee for a Hungarian visa?"
W6_QUESTION = "And for a child?"
W6_STANDALONE = "What do I need to renew a child's passport?"

# The queries of the plans of D5-24.
CHILD_QUERY = "documents to send for a child's first passport"
NAME_QUERY = "child's passport in a name that differs from the birth certificate"
TIME_QUERY = "how long a passport application takes"
DOCS_QUERY = "documents needed for a first adult passport for someone born in the UK after 1982"
COUNTERSIGN_QUERY = "countersigning a paper passport application"
LOST_QUERY = "official copy of a lost birth certificate for a passport application"

# Questions of single tests: near the corpus (test 6), the evidence cap (test 7), a sentinel.
NEAR_QUESTION = "What do I need to send with a passport application?"
BOOKLET_QUERY = "what the passport booklet of 2022 says about the documents"
GUIDE_QUERY = "what the guide pages say about renewals and first passports"
QUESTION_WORD = "zebraquestionword"
ANSWER_WORD = "zebraanswerword"
SENTINEL_QUESTION = f"What do I need to renew an adult passport, {QUESTION_WORD}?"

# W1 and W6 run in one session; every other walk-through brings no session id.
W1_SESSION = "5d8e2f4a-9c1b-4e7d-a3f6-2b4c6d8e0f1a"

# --- the corpus -----------------------------------------------------------------------------------

CLUSTER_A, CLUSTER_B, FEE_AXIS, UNUSED_AXIS = 0, 1, 11, 12
# key: source id, position on its page, own axis, cluster axis, similarity to that axis, topic,
# sentinel word.
_DESIGN: dict[str, tuple[str, int, int, int | None, float, str, str]] = {
    "p08-booklet-1": ("p08", 0, 2, CLUSTER_A, 0.78, "the booklet's documents", "quokkabooklet"),
    "p08-booklet-2": ("p08", 1, 3, CLUSTER_A, 0.74, "the booklet's photos", "quokkaleaflet"),
    "p01-documents": ("p01", 0, 4, CLUSTER_A, 0.70, "the documents to send", "quokkadocuments"),
    "p01-paper": ("p01", 1, 5, CLUSTER_A, 0.66, "the paper form", "quokkapaperform"),
    "p02-renewal": ("p02", 0, 6, CLUSTER_B, 0.78, "renewing a passport", "quokkarenewal"),
    "p02-photos": ("p02", 1, 7, CLUSTER_B, 0.74, "the photos of a renewal", "quokkaphotos"),
    "p03-first-child": ("p03", 0, 8, CLUSTER_B, 0.70, "a child's first passport", "quokkachild"),
    "p03-name-change": ("p03", 1, 9, CLUSTER_B, 0.66, "a name that differs", "quokkaname"),
    "p10-timing": ("p10", 0, 10, None, 0.0, "how long it takes", "quokkatiming"),
    "p06-fees": ("p06", 0, FEE_AXIS, None, 0.0, "the fees", "quokkafees"),
}


def _unit(components: Mapping[int, float]) -> list[float]:
    """The unit vector with these components on these axes."""
    vector = [0.0] * DIM
    for index, value in components.items():
        vector[index] = value
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector]


def _chunk_vector(own: int, cluster: int | None, closeness: float) -> list[float]:
    if cluster is None:
        return _unit({own: 1.0})
    return _unit({cluster: closeness, own: math.sqrt(1.0 - closeness * closeness)})


def _text(source: str, topic: str, word: str) -> str:
    return f"A made-up passage of {source} on {topic}, with the word {word}."


CHUNK_IDS = {
    key: chunk_id(source, _text(source, topic, word))
    for key, (source, _, _, _, _, topic, word) in _DESIGN.items()
}
CHUNK_WORDS = tuple(design[6] for design in _DESIGN.values())
CHUNKS = [
    stored(
        _chunk_vector(own, cluster, closeness),
        position=position,
        source_id=source,
        chunk_id=CHUNK_IDS[key],
        title=f"Made-up title of {source}",
        address=f"https://www.gov.uk/made-up-{source}",
        text=_text(source, topic, word),
    )
    for key, (source, position, own, cluster, closeness, topic, word) in _DESIGN.items()
]


def _own(key: str) -> list[float]:
    """A query on the chunk's own axis: it finds that chunk alone."""
    return _unit({_DESIGN[key][2]: 1.0})


W5_SIMILARITY = 0.54
VECTORS: dict[str, list[float]] = {
    EX1: _own("p02-renewal"),
    CHILD_QUERY: _own("p03-first-child"),
    NAME_QUERY: _own("p03-name-change"),
    TIME_QUERY: _own("p10-timing"),
    DOCS_QUERY: _own("p01-documents"),
    COUNTERSIGN_QUERY: _own("p01-paper"),
    LOST_QUERY: _own("p01-documents"),
    W6_STANDALONE: _own("p03-first-child"),
    SENTINEL_QUESTION: _own("p02-renewal"),
    EX5: _unit(
        {FEE_AXIS: W5_SIMILARITY, UNUSED_AXIS: math.sqrt(1.0 - W5_SIMILARITY * W5_SIMILARITY)}
    ),
    W6_QUESTION: _unit({UNUSED_AXIS: 1.0}),
    NEAR_QUESTION: _unit({CLUSTER_B: 1.0}),
    BOOKLET_QUERY: _unit({CLUSTER_A: 1.0}),
    GUIDE_QUERY: _unit({CLUSTER_B: 1.0}),
}

# --- the scripted replies -------------------------------------------------------------------------


def intent_reply(kind: str = "simple", needs: str = "retrieval") -> dict[str, Any]:
    return {"kind": kind, "needs": needs, "reason": "A made-up reason."}


def follow_up_reply(standalone: str, kind: str = "simple") -> dict[str, Any]:
    return {
        "kind": kind,
        "needs": "retrieval",
        "standalone_question": standalone,
        "reason": "A made-up reason.",
    }


def grade_reply(*keep: int) -> dict[str, Any]:
    return {"keep": list(keep), "reason": "A made-up reason."}


def plan_reply(case: str, *tasks: dict[str, Any]) -> dict[str, Any]:
    return {"case": case, "tasks": list(tasks), "reason": "A made-up reason."}


def retrieve_item(query: str) -> dict[str, str]:
    return {"op": "retrieve", "query": query, "category": "none"}


def lookup_item(category: str) -> dict[str, str]:
    return {"op": LOOKUP, "query": "", "category": category}


CHECK_ITEM = {"op": CHECK, "query": "", "category": "none"}
W2_PLAN = plan_reply(
    "first child passport, name differs from the birth certificate",
    retrieve_item(CHILD_QUERY),
    retrieve_item(NAME_QUERY),
    retrieve_item(TIME_QUERY),
)
W3_PLAN = plan_reply(
    "first adult passport, paper, born in the UK in 1990",
    retrieve_item(DOCS_QUERY),
    retrieve_item(COUNTERSIGN_QUERY),
    CHECK_ITEM,
)
W4_PLAN = plan_reply(
    "official copy of a lost birth certificate",
    lookup_item("certificate_copies"),
    retrieve_item(LOST_QUERY),
)
W1_ANSWER = "Send your old passport [1]."
W2_ANSWER = "Send the documents [1] and proof of the name [2]. It takes about 3 weeks [3]."
W3_ANSWER = (
    "No. The parent's document is missing [1], and so is the countersignatory's part [2] [T1]."
)
W3B_ANSWER = "No. The countersignatory's part is missing [2] [T1]."
W4_ANSWER = "Ask the General Register Office [T1]. Send the official copy with the form [1]."
W6_ANSWER = "Send the child's old passport [1]."


@dataclass(frozen=True)
class Walkthrough:
    """One walk-through of D5-24: the request, the scripted replies in order, and what the run
    gives: the nodes in order, the outcome, the route, the model calls, the tool calls and the
    rounds."""

    request: RunRequest
    replies: tuple[object, ...]
    nodes: tuple[str, ...]
    outcome: str
    route: str
    model_calls: int
    tool_calls: int
    rounds: int


_SIMPLE = ("validate", "analyse_intent", "rag", "verify", "synthesise")
_W3_NODES = (
    "validate",
    "analyse_intent",
    "plan",
    "rag",
    "verify",
    "rag",
    "verify",
    "execute_task",
    "verify",
    "synthesise",
)
_W3_REPLIES = (intent_reply("simple", "tool"), W3_PLAN, grade_reply(1), grade_reply(1))
WALKTHROUGHS: dict[str, Walkthrough] = {
    "W0": Walkthrough(RunRequest("   "), (), ("validate",), "invalid_request", "invalid", 0, 0, 0),
    "W1": Walkthrough(
        RunRequest(EX1, session_id=W1_SESSION),
        (intent_reply(), grade_reply(1), W1_ANSWER),
        _SIMPLE,
        "answered",
        "simple",
        3,
        0,
        1,
    ),
    "W2": Walkthrough(
        RunRequest(EX2),
        (intent_reply("several_parts"), W2_PLAN, *[grade_reply(1)] * 3, W2_ANSWER),
        ("validate", "analyse_intent", "plan", *("rag", "verify") * 3, "synthesise"),
        "answered",
        "planned",
        6,
        0,
        3,
    ),
    "W3": Walkthrough(
        RunRequest(EX3, record_id="R-01"),
        (*_W3_REPLIES, W3_ANSWER),
        _W3_NODES,
        "answered",
        "planned",
        5,
        1,
        3,
    ),
    "W3b": Walkthrough(
        RunRequest(EX3, record_id="R-02"),
        (*_W3_REPLIES, W3B_ANSWER),
        _W3_NODES,
        "answered",
        "planned",
        5,
        1,
        3,
    ),
    "W4": Walkthrough(
        RunRequest(EX4),
        (intent_reply("several_parts", "both"), W4_PLAN, grade_reply(1), W4_ANSWER),
        (
            "validate",
            "analyse_intent",
            "plan",
            "execute_task",
            "verify",
            "rag",
            "verify",
            "synthesise",
        ),
        "answered",
        "planned",
        4,
        1,
        2,
    ),
    "W5": Walkthrough(
        RunRequest(EX5), (intent_reply(),), _SIMPLE, "not_enough_evidence", "simple", 1, 0, 1
    ),
    "W6": Walkthrough(
        RunRequest(W6_QUESTION, session_id=W1_SESSION),
        (follow_up_reply(W6_STANDALONE), grade_reply(1), W6_ANSWER),
        _SIMPLE,
        "answered",
        "simple",
        3,
        0,
        1,
    ),
}

# --- the settings, the data and the runner --------------------------------------------------------


def settings_for_tests(**changes: Any) -> Settings:
    """The test profile with the default limits and no key; ``changes`` replace fields."""
    return Settings(profile="test", **changes)


@functools.cache
def _committed_data() -> tuple[dict[str, Record], DepartmentTable, RequirementsTable]:
    return load_agent_data(settings_for_tests(corpus_dir=str(ROOT / "data" / "corpus")))


def agent_data() -> tuple[dict[str, Record], DepartmentTable]:
    """The committed records and department table, read by ``load_agent_data``."""
    records, table, _ = _committed_data()
    return dict(records), table


def requirements_data() -> RequirementsTable:
    """The committed requirements table, read by ``load_agent_data``."""
    return _committed_data()[2]


def thread_for(request: RunRequest) -> str:
    """The thread a run takes, as plan 05-06's API picks it: the session id when it is a UUID,
    else a new thread."""
    if is_session_id(request.session_id):
        return str(request.session_id)
    return uuid.uuid4().hex


def run_walkthrough(runner: AgentRunner, walk: Walkthrough, **options: Any) -> dict[str, Any]:
    """One run of the walk-through's request on its thread; ``options`` go to ``run``."""
    return runner.run(walk.request, thread_id=thread_for(walk.request), **options)


class HelperEmbedder(FakeEmbedder):
    """``FakeEmbedder`` with what ``GovragEmbeddings`` records of its replies: every reply names
    ``HELPER_MODEL`` without a fingerprint and no provider, and is counted on the run's meter
    without a cost."""

    def __init__(self, vectors: Mapping[str, Sequence[float]], *, meter: CostMeter) -> None:
        super().__init__(vectors)
        self._meter = meter
        self.last_model: str | None = None
        self.last_fingerprint: str | None = None
        self.last_provider: str | None = None
        self.reported: set[tuple[str | None, str | None]] = set()
        self.reported_calls: Counter[tuple[str | None, str | None]] = Counter()

    def embed_query(self, text: str) -> list[float]:
        vector = super().embed_query(text)
        self._meter.add(cost=None)
        self.last_model = HELPER_MODEL
        self.reported.add((HELPER_MODEL, None))
        self.reported_calls[(HELPER_MODEL, None)] += 1
        return vector


class MemoryResources(RunResources):
    """What a run of ``scripted_runner`` opens at its first retrieval: the runner's own subgraph
    over a ``MemoryStore`` of the corpus and a ``HelperEmbedder``, and no connection.

    ``opened`` and ``closed`` count; ``store`` and ``embedder`` show what was asked.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        meter: CostMeter,
        telemetry: Telemetry,
        vectors: Mapping[str, Sequence[float]] = VECTORS,
    ) -> None:
        super().__init__(settings, meter=meter, telemetry=telemetry)
        self._run_meter = meter
        self._vectors = vectors
        self.store = MemoryStore(CHUNKS)
        self.embedder: HelperEmbedder | None = None
        self.opened = 0
        self.closed = 0

    def _open(self) -> tuple[MemoryStore, HelperEmbedder]:
        self.opened += 1
        self.embedder = HelperEmbedder(self._vectors, meter=self._run_meter)
        return self.store, self.embedder

    def close(self) -> None:
        self.closed += 1
        super().close()


class MeteredTransport:
    """A run's view of a shared script: each reply is counted on the run's meter with its cost,
    as ``ChatTransport`` counts a reply; a call that raises is not counted."""

    def __init__(self, script: Any, meter: CostMeter) -> None:
        self._script = script
        self._meter = meter

    def send(
        self, prompt: str, *, max_tokens: int, response_format: Mapping[str, Any] | None
    ) -> Reply:
        reply = self._script.send(prompt, max_tokens=max_tokens, response_format=response_format)
        self._meter.add(cost=reply.cost)
        return reply


class ScriptedRunner(AgentRunner):
    """An ``AgentRunner`` whose runs read one script in order and retrieve from the corpus.

    ``script`` is the ``ScriptedTransport`` (its ``sent`` holds each call), ``made`` the
    ``MemoryResources`` of each run in order, and ``checkpointer`` the one the runs share. The
    requirements table is the committed one unless ``requirements`` is given.
    """

    def __init__(
        self,
        replies: Sequence[object],
        *,
        settings: Settings,
        telemetry: Telemetry,
        checkpointer: Any,
        process_meter: CostMeter | None = None,
        reporter: StepReporter | None = None,
        requirements: RequirementsTable | None = None,
    ) -> None:
        self.script = ScriptedTransport(list(replies))
        self.made: list[MemoryResources] = []
        self.checkpointer = checkpointer
        records, table = agent_data()

        def transport(meter: CostMeter) -> MeteredTransport:
            return MeteredTransport(self.script, meter)

        def resources(meter: CostMeter) -> MemoryResources:
            made = MemoryResources(settings, meter=meter, telemetry=telemetry)
            self.made.append(made)
            return made

        super().__init__(
            settings,
            telemetry=telemetry,
            checkpointer=checkpointer,
            records=records,
            table=table,
            requirements=requirements if requirements is not None else requirements_data(),
            transport=transport,
            resources=resources,
            process_meter=process_meter,
            reporter=reporter,
        )


def scripted_runner(
    replies: Sequence[object],
    *,
    settings: Settings | None = None,
    telemetry: Telemetry | None = None,
    checkpointer: Any = None,
    process_meter: CostMeter | None = None,
    reporter: StepReporter | None = None,
    requirements: RequirementsTable | None = None,
) -> ScriptedRunner:
    """An ``AgentRunner`` over ``replies``: the test settings, the disabled telemetry and a new
    checkpointer unless given. With a ``reporter`` its runs report their steps (plan 06-04)."""
    return ScriptedRunner(
        replies,
        settings=settings if settings is not None else settings_for_tests(),
        telemetry=telemetry if telemetry is not None else disabled("test"),
        checkpointer=checkpointer if checkpointer is not None else new_checkpointer(),
        process_meter=process_meter,
        reporter=reporter,
        requirements=requirements,
    )


class CountingMock:
    """The mock doctoral runtime's app (plan 06-04), and how many reports it got."""

    def __init__(self, telemetry: Telemetry | None = None) -> None:
        self.app = create_mock(telemetry)
        self.reports = 0

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope["path"] == "/v1/steps":
            self.reports += 1
        await self.app(scope, receive, send)


@contextmanager
def reporting(telemetry: Telemetry | None = None) -> Iterator[tuple[StepReporter, CountingMock]]:
    """The real mock in a thread on a free port, and a ``StepReporter`` for it. ``telemetry``
    is the mock's own; share the runner's to see both in one trace."""
    from govrag.net import serve_in_thread

    mock = CountingMock(telemetry)
    with serve_in_thread(mock) as url:
        reporter = StepReporter(int(url.rsplit(":", 1)[1]))
        try:
            yield reporter, mock
        finally:
            reporter.close()
