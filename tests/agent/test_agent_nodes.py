"""The seven nodes of the workflow and its four decisions (plan 05-04, Task 2, tests 1 to 44).

Default suite (D5-03 to D5-11, D5-15, D5-21; S5-07, finding W4). Every model reply is scripted
with ``ScriptedTransport`` and the retrieval is a stub that plays scripted outputs, so no test
opens a connection. ``run_nodes`` runs the nodes in the order that the four decisions give, as the
graph of plan 05-05 will, and merges each node's keys by hand: the conversation by message id, as
LangGraph's message reducer does, and every other key by replacing it. The passages are invented.
"""

from __future__ import annotations

import ast
import copy
import json
import uuid
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage
from test_check_summary import R01, R03

from call_helpers import ScriptedTransport
from govrag.agent.answer import FIXED_ANSWER, NOTES
from govrag.agent.lookup import load_departments
from govrag.agent.nodes import AgentNodes, after_intent, after_validate, after_verify, next_task
from govrag.agent.prompts import ANSWER_CHECK_STATED
from govrag.agent.records import Record, load_records
from govrag.agent.requirements import RequirementRow, RequirementsTable, load_requirements
from govrag.agent.schemas import GRADE_SCHEMA, INTENT_FOLLOW_UP_SCHEMA, INTENT_SCHEMA, plan_schema
from govrag.agent.state import (
    CALL_LIMIT_ERROR,
    BackendUnavailable,
    Limits,
    OutputCaps,
    RunLog,
    fresh_state,
    new_task,
)
from govrag.agent.tools import CHECK, LOOKUP, build_tools, failed, run_tool
from govrag.llm.calls import CallBudget, ModelUnavailable, ShortCalls
from govrag.rag.schemas import FOUND, NOTHING_RELEVANT

ROOT = Path(__file__).resolve().parents[2]
NODES_FILE = ROOT / "src" / "govrag" / "agent" / "nodes.py"
TABLE = load_departments(ROOT / "data" / "lookup" / "departments.json")
CATEGORIES = tuple(TABLE.categories)
RECORDS = load_records(ROOT / "data" / "records")
REQUIREMENTS = load_requirements(ROOT / "data" / "lookup" / "requirements.json")
TOOLS = build_tools(TABLE)
RUN_ID = "0123456789abcdef0123456789abcdef"
SESSION = "3f2b8c1e-7a4d-4e5f-9b6a-0c1d2e3f4a5b"
LIMITS = Limits(
    max_question_chars=1000,
    max_tasks=4,
    max_rounds=6,
    max_model_calls=10,
    max_tool_calls=4,
    max_evidence=6,
    max_task_attempts=2,
)
CAPS = OutputCaps(intent=100, plan=300, grade=100, answer=500)

# The five example questions of docs/PROBLEM.md (EX2 in its first wording).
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

# Words that must never reach telemetry or a step's detail (test 42).
PASSAGE_WORD = "zebrapassageword"
QUESTION_WORD = "zebraquestionword"
ANSWER_WORD = "zebraanswerword"

PARENT_GROUP = [
    "parent_uk_birth_certificate",
    "parent_registration_or_naturalisation_certificate",
    "parent_british_passport",
    "parent_immigration_status_evidence",
]
# The chunks that the requirements table names: the documents part of p01, its paper-form part
# and its countersignatory part.
DOCUMENTS = "p01-7d5d31bb4fb2"
PAPER_FORM = "p01-2412143fc97a"
COUNTERSIGNATORY = "p01-25007ec33530"


# --- scripted replies and retrieval outputs -------------------------------------------------------


def passage(source: str, number: int, *, text: str | None = None) -> dict[str, Any]:
    """An invented passage of ``source`` whose chunk id ends with ``number``."""
    return {
        "rank": 0,
        "similarity": 0.0,
        "source_id": source,
        "chunk_id": f"{source}-{number:012x}",
        "title": f"Made-up title of {source}",
        "address": f"https://www.gov.uk/made-up-{source}",
        "part": "Made-up part",
        "heading": f"Made-up heading {number}",
        "text": text if text is not None else f"Made-up text {number} of {source} {PASSAGE_WORD}.",
    }


def found(*passages: dict[str, Any]) -> dict[str, Any]:
    ranked = [
        item | {"rank": rank, "similarity": round(0.9 - rank / 100, 2)}
        for rank, item in enumerate(passages, start=1)
    ]
    return {"passages": ranked, "status": FOUND, "message": f"{len(ranked)} passages found."}


NOTHING = {"passages": [], "status": NOTHING_RELEVANT, "message": "Nothing relevant was found."}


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
    retrieve_item("documents to send for a child's first passport"),
    retrieve_item("child's passport in a name that differs from the birth certificate"),
    retrieve_item("how long a passport application takes"),
)
W3_PLAN = plan_reply(
    "first adult passport, paper, born in the UK in 1990",
    retrieve_item(
        "documents needed for a first adult passport for someone born in the UK after 1982"
    ),
    retrieve_item("countersigning a paper passport application"),
    CHECK_ITEM,
)
W4_PLAN = plan_reply(
    "official copy of a lost birth certificate",
    lookup_item("certificate_copies"),
    retrieve_item("official copy of a lost birth certificate for a passport application"),
)


# --- the harness ----------------------------------------------------------------------------------


class StubRetrieve:
    """Plays scripted retrieval outputs in order, and records the arguments of each call; an
    exception in the script is raised."""

    def __init__(self, outputs: list[object]) -> None:
        self._outputs = list(outputs)
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((args, kwargs))
        assert self._outputs, "the stub holds no retrieval output for this call"
        output = self._outputs.pop(0)
        if isinstance(output, BaseException):
            raise output
        return copy.deepcopy(output)


@dataclass
class Harness:
    nodes: AgentNodes
    transport: ScriptedTransport
    retrieve: StubRetrieve
    log: RunLog
    budget: CallBudget


def build(
    replies: list[object] = (),  # type: ignore[assignment]
    outputs: list[object] = (),  # type: ignore[assignment]
    *,
    limits: Limits = LIMITS,
    telemetry: Any = None,
    records: Mapping[str, Record] = RECORDS,
    requirements: RequirementsTable = REQUIREMENTS,
) -> Harness:
    transport = ScriptedTransport(list(replies))
    budget = CallBudget(limits.max_model_calls)
    calls = ShortCalls(
        transport=transport, budget=budget, model_name="scripted-model", telemetry=telemetry
    )
    log = RunLog(budget=budget, run_id=RUN_ID, telemetry=telemetry)
    retrieve = StubRetrieve(list(outputs))
    nodes = AgentNodes(
        calls=calls,
        tools=TOOLS,
        records=records,
        table=TABLE,
        requirements=requirements,
        retrieve=retrieve,
        limits=limits,
        caps=CAPS,
        log=log,
        telemetry=telemetry,
    )
    return Harness(nodes, transport, retrieve, log, budget)


def request(
    question: object, *, record_id: object = None, session_id: object = None
) -> dict[str, Any]:
    return {
        "run_id": RUN_ID,
        "session_id": session_id,
        "trace_id": None,
        "question": question,
        "record_id": record_id,
    }


def merge_messages(left: list[BaseMessage], right: list[BaseMessage]) -> list[BaseMessage]:
    """What LangGraph's message reducer does: a message without an id gets one; a RemoveMessage
    removes the message of its id, which must be there; another message replaces the one of its
    id or is appended."""
    merged = list(left)
    for message in right:
        if isinstance(message, RemoveMessage):
            assert any(kept.id == message.id for kept in merged), message.id
            merged = [kept for kept in merged if kept.id != message.id]
            continue
        if message.id is None:
            message = message.model_copy(update={"id": str(uuid.uuid4())})
        merged = [kept for kept in merged if kept.id != message.id] + [message]
    return merged


def merge(state: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = dict(state)
    for key, value in update.items():
        if key == "messages":
            merged["messages"] = merge_messages(state.get("messages", []), value)
        else:
            merged[key] = value
    return merged


def apply(harness: Harness, state: dict[str, Any], *names: str) -> dict[str, Any]:
    """Run the nodes ``names`` in order; each must leave the state it was given unchanged."""
    for name in names:
        before = copy.deepcopy(state)
        update = getattr(harness.nodes, name)(state)
        assert state == before, f"{name} changed the state it was given"
        assert update["steps"][-1]["node"] == name
        state = merge(state, update)
    return state


DECISIONS = {
    "validate": after_validate,
    "analyse_intent": after_intent,
    "plan": next_task,
    "rag": lambda state: "verify",
    "execute_task": lambda state: "verify",
    "verify": after_verify,
    "synthesise": lambda state: "end",
}


def run_nodes(
    harness: Harness,
    start: dict[str, Any],
    *,
    messages: list[BaseMessage] = (),  # type: ignore[assignment]
) -> tuple[dict[str, Any], list[str]]:
    """The nodes in the order the decisions give, from ``validate`` to the end; at most 30."""
    state = {"messages": list(messages), **start}
    visited: list[str] = []
    name = "validate"
    while name != "end":
        assert len(visited) < 30, visited
        visited.append(name)
        state = apply(harness, state, name)
        name = DECISIONS[name](state)
    return state, visited


@dataclass(frozen=True)
class Walk:
    start: dict[str, Any]
    replies: list[object]
    outputs: list[object]
    nodes: list[str]
    model_calls: int
    tool_calls: int
    rounds: int
    route: str
    outcome: str = "answered"
    extra: dict[str, Any] = field(default_factory=dict)


W1 = Walk(
    request(EX1),
    [
        intent_reply(),
        grade_reply(1, 2),
        "Send your old passport [1]. On paper, add two printed photos [2].",
    ],
    [found(passage("p02", 1), passage("p02", 2), passage("p02", 3))],
    ["validate", "analyse_intent", "rag", "verify", "synthesise"],
    3,
    0,
    1,
    "simple",
)
W2 = Walk(
    request(EX2),
    [
        intent_reply("several_parts"),
        W2_PLAN,
        grade_reply(1),
        grade_reply(1),
        grade_reply(1),
        "Send the documents [1] and proof of the name [2]. It takes about 3 weeks [3].",
    ],
    [
        found(passage("p03", 1), passage("p03", 2)),
        found(passage("p03", 3)),
        found(passage("p10", 1)),
    ],
    ["validate", "analyse_intent", "plan"] + ["rag", "verify"] * 3 + ["synthesise"],
    6,
    0,
    3,
    "planned",
)
W3 = Walk(
    request(EX3, record_id="R-01"),
    [
        intent_reply("simple", "tool"),
        W3_PLAN,
        grade_reply(1),
        grade_reply(1),
        "No. The parent's document is missing [1], and so is the countersignatory's part [2] [T1].",
    ],
    [found(passage("p01", 1)), found(passage("p01", 2))],
    ["validate", "analyse_intent", "plan", "rag", "verify", "rag", "verify"]
    + ["execute_task", "verify", "synthesise"],
    5,
    1,
    3,
    "planned",
)
W4 = Walk(
    request(EX4),
    [
        intent_reply("several_parts", "both"),
        W4_PLAN,
        grade_reply(1),
        "Ask the General Register Office [T1]. Send the official copy with the form [1].",
    ],
    [found(passage("p01", 1))],
    ["validate", "analyse_intent", "plan", "execute_task", "verify", "rag", "verify", "synthesise"],
    4,
    1,
    2,
    "planned",
)
W5 = Walk(
    request(EX5),
    [intent_reply()],
    [NOTHING],
    ["validate", "analyse_intent", "rag", "verify", "synthesise"],
    1,
    0,
    1,
    "simple",
    outcome="not_enough_evidence",
)


def walk(
    plan: Walk, *, limits: Limits = LIMITS, telemetry: Any = None, replies: list | None = None
) -> tuple[Harness, dict[str, Any], list[str]]:
    harness = build(
        plan.replies if replies is None else replies,
        plan.outputs,
        limits=limits,
        telemetry=telemetry,
    )
    state, visited = run_nodes(harness, plan.start)
    return harness, state, visited


def started(harness: Harness, start: dict[str, Any], *, messages=()) -> dict[str, Any]:
    """The state after ``validate``."""
    return apply(harness, {"messages": list(messages), **start}, "validate")


def task_of(state: dict[str, Any], task_id: str) -> dict[str, Any]:
    (task,) = [task for task in state["tasks"] if task["task_id"] == task_id]
    return task


def last_step(state: dict[str, Any]) -> dict[str, Any]:
    return state["steps"][-1]


def sent_schema(harness: Harness, number: int) -> tuple[str, dict[str, Any]]:
    """The schema name and the schema of the request ``number``, counted from 1."""
    format_ = harness.transport.sent[number - 1]["response_format"]["json_schema"]
    return format_["name"], format_["schema"]


def verdicts(state: dict[str, Any]) -> dict[str, str]:
    return {item["task_id"]: item["verdict"] for item in state["verification"]["tasks"]}


def events(memory: Any, name: str) -> list[dict[str, Any]]:
    return [
        {"body": record.body, **dict(record.attributes)}
        for record in memory.finished_logs()
        if record.body == name
    ]


# --- validate (D5-21): tests 1 to 4 ---------------------------------------------------------------

INVALID = [
    ("not_text", request(42), "The question must be text."),
    ("not_text", request(None), "The question must be text."),
    ("not_text", request(["a list"]), "The question must be text."),
    ("blank_question", request(""), "The question is empty."),
    ("blank_question", request("  \n\t "), "The question is empty."),
    ("too_long", request("a" * 1001), "The question is longer than 1000 characters."),
    (
        "control_characters",
        request("What do I need?\x00"),
        "The question holds control characters.",
    ),
    ("control_characters", request("Renew \x1b[31mnow"), "The question holds control characters."),
    ("control_characters", request("Renew\rnow"), "The question holds control characters."),
    ("unknown_record", request(EX3, record_id="R-99"), "No fictitious record has this id."),
    ("unknown_record", request(EX3, record_id=7), "No fictitious record has this id."),
    ("bad_session_id", request(EX1, session_id="not-a-uuid"), "The session id is not a UUID."),
    ("bad_session_id", request(EX1, session_id=SESSION.upper()), "The session id is not a UUID."),
]


@pytest.mark.parametrize(("reason", "start", "message"), INVALID)
def test_1_each_invalid_request_ends_with_its_fixed_answer_and_closed_word(
    reason: str, start: dict[str, Any], message: str
) -> None:
    harness = build()
    state, visited = run_nodes(harness, start)
    assert visited == ["validate"]
    assert (state["route"], state["outcome"], state["answer"]) == (
        "invalid",
        "invalid_request",
        message,
    )
    step = last_step(state)
    assert (step["node"], step["outcome"], step["detail"]) == (
        "validate",
        "refused",
        {"reason": reason},
    )
    assert harness.transport.sent == []
    assert harness.retrieve.calls == []
    assert after_validate(state) == "end"
    assert state["counters"]["model_calls"] == 0


def test_1_an_invalid_session_id_is_not_kept_in_the_state() -> None:
    # Ruling: the state keeps no session id that is not a UUID, so the record's is none (05-06).
    state = started(build(), request(EX1, session_id="not-a-uuid"))
    assert state["session_id"] is None


@pytest.mark.parametrize(
    ("start", "reason"),
    [
        (request("   ", record_id="R-99", session_id="bad"), "blank_question"),
        (request("a\x00" * 600, record_id="R-99"), "too_long"),
        (request(5, record_id="R-99", session_id="bad"), "not_text"),
        (request("Renew\x07", record_id="R-99", session_id="bad"), "control_characters"),
        (request(EX3, record_id="R-99", session_id="bad"), "unknown_record"),
    ],
)
def test_2_the_checks_run_in_their_order(start: dict[str, Any], reason: str) -> None:
    state = started(build(), start)
    assert last_step(state)["detail"] == {"reason": reason}


def test_3_a_valid_request_with_r01_gets_the_records_eight_fields() -> None:
    state = started(build(), request(EX3, record_id="R-01", session_id=SESSION))
    assert state["record"] == RECORDS["R-01"].as_dict()
    assert len(state["record"]) == 8
    assert (state["route"], state["outcome"], state["answer"]) == (None, None, "")
    assert (state["session_id"], state["record_id"]) == (SESSION, "R-01")
    assert last_step(state)["outcome"] == "ok"
    assert after_validate(state) == "analyse_intent"


@pytest.mark.parametrize(
    "question",
    ["Renew my passport.\nI am 30.", "Renew\tmy passport.", "Renew my passport.\r\nI am 30."],
    ids=["line_break", "tab", "crlf"],
)
def test_3_a_line_break_and_a_tab_pass(question: str) -> None:
    state = started(build(), request(question))
    assert state["route"] is None and state["record"] is None
    assert last_step(state)["outcome"] == "ok"
    assert after_validate(state) == "analyse_intent"


def test_3_a_session_id_of_none_is_valid() -> None:
    # Ruling: a run without a session id (the command line's ``ask``) is valid.
    state = started(build(), request(EX1, session_id=None))
    assert last_step(state)["outcome"] == "ok"
    assert state["session_id"] is None


def test_4_validate_writes_every_key_afresh_and_returns_no_messages() -> None:
    harness = build()
    earlier = {
        "messages": [HumanMessage("An earlier question?", id="m1")],
        **request(EX1),
        "tasks": [new_task("t1", "retrieve", query="old")],
        "answer": "An earlier answer.",
        "retrieved": [passage("p02", 1) | {"task_id": "t1", "kept": True}],
        "outcome": "answered",
        "route": "planned",
        "plan": {"case": "old", "reason": None, "repairs": [], "notes": []},
        "counters": {"model_calls": 3},
    }
    update = harness.nodes.validate(earlier)
    assert "messages" not in update
    expected = fresh_state(
        run_id=RUN_ID, session_id=None, trace_id=None, question=EX1, record_id=None, limits=LIMITS
    )
    for key, value in expected.items():
        if key != "steps":
            assert update[key] == value, key
    assert [step["node"] for step in update["steps"]] == ["validate"]


# --- analyse_intent (D5-08): tests 5 to 8 ---------------------------------------------------------


def test_5_a_simple_retrieval_question_without_a_record_takes_the_simple_route() -> None:
    harness = build([intent_reply()])
    state = apply(harness, started(harness, request(EX1)), "analyse_intent")
    assert state["route"] == "simple"
    assert state["tasks"] == [new_task("t1", "retrieve", query=EX1)]
    assert state["plan"] is None
    assert state["standalone_question"] == EX1
    assert state["intent"] == {
        "kind": "simple",
        "needs": "retrieval",
        "reason": "A made-up reason.",
    }
    assert after_intent(state) == "rag"
    assert sent_schema(harness, 1) == ("intent", INTENT_SCHEMA)
    assert harness.transport.sent[0]["max_tokens"] == CAPS.intent
    assert last_step(state)["detail"] == {"route": "simple"}
    assert state["counters"]["model_calls"] == 1


@pytest.mark.parametrize(
    ("kind", "needs"), [("several_parts", "retrieval"), ("simple", "tool"), ("simple", "both")]
)
def test_6_other_intents_take_the_planned_route(kind: str, needs: str) -> None:
    harness = build([intent_reply(kind, needs)])
    state = apply(harness, started(harness, request(EX2)), "analyse_intent")
    assert state["route"] == "planned"
    assert state["tasks"] == []
    assert after_intent(state) == "plan"
    assert last_step(state)["detail"] == {"route": "planned"}


def test_6_a_simple_retrieval_question_with_a_record_is_planned() -> None:
    harness = build([intent_reply()])
    state = apply(harness, started(harness, request(EX3, record_id="R-01")), "analyse_intent")
    assert state["route"] == "planned"
    assert after_intent(state) == "plan"
    assert last_step(state)["detail"] == {"route": "planned", "reason": "record_attached"}
    assert "A fictitious application record is attached" in harness.transport.sent[0]["prompt"]


EARLIER = [
    HumanMessage(EX1, id="m1"),
    AIMessage("You send your old passport and two photos [1].", id="m2"),
]


def test_7_a_follow_up_sends_the_earlier_question_and_not_the_earlier_answer() -> None:
    standalone = "What do I need to renew a child's passport?"
    harness = build([follow_up_reply(standalone)])
    state = started(harness, request("And for a child?"), messages=EARLIER)
    state = apply(harness, state, "analyse_intent")
    prompt = harness.transport.sent[0]["prompt"]
    assert f"Earlier question: {EX1}" in prompt
    assert "You send your old passport" not in prompt
    assert sent_schema(harness, 1) == ("intent_follow_up", INTENT_FOLLOW_UP_SCHEMA)
    assert state["standalone_question"] == standalone
    assert state["tasks"] == [new_task("t1", "retrieve", query=standalone)]


def test_7_without_messages_the_plain_schema_is_sent() -> None:
    harness = build([intent_reply()])
    state = apply(harness, started(harness, request("And for a child?")), "analyse_intent")
    assert sent_schema(harness, 1) == ("intent", INTENT_SCHEMA)
    assert "Earlier question" not in harness.transport.sent[0]["prompt"]
    assert state["standalone_question"] == "And for a child?"


@pytest.mark.parametrize(
    ("replies", "failure", "messages"),
    [
        ([follow_up_reply("  "), follow_up_reply("")], "check", EARLIER),
        ([intent_reply("complex"), intent_reply("simple", "web")], "schema", []),
    ],
    ids=["blank_standalone", "outside_the_schema"],
)
def test_8_two_failed_replies_give_the_fallback(
    replies: list[object], failure: str, messages: list[BaseMessage]
) -> None:
    harness = build(replies)
    state = started(harness, request("And for a child?"), messages=messages)
    state = apply(harness, state, "analyse_intent")
    assert state["route"] == "simple"
    assert state["standalone_question"] == "And for a child?"
    assert state["intent"]["kind"] == "simple" and state["intent"]["needs"] == "retrieval"
    assert state["tasks"] == [new_task("t1", "retrieve", query="And for a child?")]
    step = last_step(state)
    assert step["outcome"] == "fallback"
    assert step["detail"] == {"fallback": failure, "route": "simple"}
    assert state["counters"]["model_calls"] == 2


def test_8_the_fallback_with_a_record_is_still_planned() -> None:
    harness = build(["not json", "not json"])
    state = apply(harness, started(harness, request(EX3, record_id="R-01")), "analyse_intent")
    assert state["route"] == "planned"
    assert last_step(state)["detail"] == {
        "fallback": "not_json",
        "route": "planned",
        "reason": "record_attached",
    }


# --- plan (D5-09): tests 9 to 12 ------------------------------------------------------------------


def planned(replies: list[object], start: dict[str, Any], outputs=()) -> tuple[Harness, dict]:
    harness = build(replies, list(outputs))
    state = apply(harness, started(harness, start), "analyse_intent", "plan")
    return harness, state


def test_9_w2s_reply_gives_three_retrievals_in_order() -> None:
    harness, state = planned([intent_reply("several_parts"), W2_PLAN], request(EX2))
    assert [(task["task_id"], task["op"], task["query"]) for task in state["tasks"]] == [
        ("t1", "retrieve", "documents to send for a child's first passport"),
        ("t2", "retrieve", "child's passport in a name that differs from the birth certificate"),
        ("t3", "retrieve", "how long a passport application takes"),
    ]
    assert state["plan"] == {
        "case": "first child passport, name differs from the birth certificate",
        "reason": "A made-up reason.",
        "repairs": [],
        "notes": [],
    }
    assert next_task(state) == "rag"
    assert sent_schema(harness, 2) == ("plan", plan_schema(CATEGORIES))
    assert harness.transport.sent[1]["max_tokens"] == CAPS.plan


def test_10_w4s_reply_gives_a_lookup_and_then_a_retrieval() -> None:
    _, state = planned([intent_reply("several_parts", "both"), W4_PLAN], request(EX4))
    assert [(task["task_id"], task["op"], task["category"]) for task in state["tasks"]] == [
        ("t1", LOOKUP, "certificate_copies"),
        ("t2", "retrieve", None),
    ]
    assert next_task(state) == "execute_task"


@pytest.mark.parametrize(("record_id", "notes"), [(None, []), ("R-01", ["check_not_done"])])
def test_11_a_failed_plan_call_gives_one_retrieval_of_the_standalone_question(
    record_id: str | None, notes: list[str]
) -> None:
    question = EX3 if record_id else EX2
    _, state = planned(
        [intent_reply("several_parts"), "not json", "not json"],
        request(question, record_id=record_id),
    )
    assert state["tasks"] == [new_task("t1", "retrieve", query=question)]
    assert state["plan"]["notes"] == notes
    assert state["plan"]["repairs"] == []
    step = last_step(state)
    assert (step["outcome"], step["detail"]) == ("fallback", {"fallback": "not_json", "tasks": 1})
    assert state["counters"]["model_calls"] == 3


def test_12_the_steps_detail_names_the_repairs_and_the_count_of_tasks_and_no_query() -> None:
    reply = plan_reply(
        "a case",
        retrieve_item("documents to send for a child"),
        retrieve_item("Documents to send  for a CHILD"),
        retrieve_item("how long it takes"),
    )
    _, state = planned([intent_reply("several_parts"), reply], request(EX2))
    detail = last_step(state)["detail"]
    assert detail == {"repairs": ["dropped_repeated:1"], "tasks": 2}
    assert "documents" not in str(detail).lower()


# --- rag (D5-05): tests 13 to 16 ------------------------------------------------------------------


def test_13_a_found_result_is_written_into_the_task_and_retrieved() -> None:
    output = found(passage("p02", 1), passage("p02", 2))
    harness = build([intent_reply()], [output])
    state = apply(harness, started(harness, request(EX1)), "analyse_intent", "rag")
    task = task_of(state, "t1")
    assert task["retrieval"] == {
        "status": FOUND,
        "message": output["message"],
        "chunk_ids": ["p02-000000000001", "p02-000000000002"],
    }
    assert (task["status"], task["attempts"]) == ("open", 1)
    assert state["retrieved"] == [
        item | {"task_id": "t1", "kept": False} for item in output["passages"]
    ]
    assert state["current_task"] == "t1"
    assert harness.retrieve.calls == [((EX1,), {})]
    assert last_step(state)["detail"] == {"status": FOUND, "passages": 2}
    assert last_step(state)["task_id"] == "t1"


def test_14_nothing_relevant_is_counted_and_adds_no_passage() -> None:
    harness = build([intent_reply()], [NOTHING])
    state = apply(harness, started(harness, request(EX5)), "analyse_intent", "rag")
    assert state["counters"]["nothing_relevant"] == 1
    assert state["retrieved"] == []
    assert task_of(state, "t1")["retrieval"]["status"] == NOTHING_RELEVANT
    assert task_of(state, "t1")["retrieval"]["chunk_ids"] == []


def test_15_a_second_retrieval_appends_and_leaves_the_first_tasks_result() -> None:
    harness, state = planned(
        [intent_reply("several_parts"), W2_PLAN, grade_reply(1)],
        request(EX2),
        outputs=[found(passage("p03", 1), passage("p03", 2)), found(passage("p03", 3))],
    )
    state = apply(harness, state, "rag", "verify")
    first = copy.deepcopy(task_of(state, "t1"))
    state = apply(harness, state, "rag")
    assert task_of(state, "t1") == first
    assert [(item["task_id"], item["chunk_id"]) for item in state["retrieved"]] == [
        ("t1", "p03-000000000001"),
        ("t1", "p03-000000000002"),
        ("t2", "p03-000000000003"),
    ]
    assert state["current_task"] == "t2"
    assert [args for args, _ in harness.retrieve.calls] == [
        ("documents to send for a child's first passport",),
        ("child's passport in a name that differs from the birth certificate",),
    ]


@pytest.mark.parametrize(
    ("error", "error_type"),
    [
        (BackendUnavailable("OperationalError"), "OperationalError"),
        (ModelUnavailable("EmbeddingError"), "EmbeddingError"),
    ],
)
def test_16_an_unavailable_backend_or_model_leaves_the_node_after_its_step(
    error: Exception, error_type: str
) -> None:
    harness = build([intent_reply()], [error])
    state = apply(harness, started(harness, request(EX1)), "analyse_intent")
    with pytest.raises(type(error)):
        harness.nodes.rag(state)
    step = harness.log.steps[-1]
    assert (step["node"], step["task_id"], step["outcome"]) == ("rag", "t1", "failed")
    assert step["detail"]["error_type"] == error_type
    assert harness.log.errors == [{"node": "rag", "error_type": error_type}]


# --- verify (D5-10): tests 17 to 21 ---------------------------------------------------------------


def graded(keep_reply: list[object], *, limits: Limits = LIMITS) -> tuple[Harness, dict]:
    """W1 up to its verify: three passages of p02 and the scripted grade replies."""
    output = found(passage("p02", 1), passage("p02", 2), passage("p02", 3))
    harness = build([intent_reply(), *keep_reply], [output], limits=limits)
    state = apply(harness, started(harness, request(EX1)), "analyse_intent", "rag", "verify")
    return harness, state


def test_17_the_grades_numbers_become_the_tasks_evidence() -> None:
    harness, state = graded([grade_reply(1, 3)])
    task = task_of(state, "t1")
    assert task["evidence"] == ["p02-000000000001", "p02-000000000003"]
    assert task["status"] == "done"
    assert [item["kept"] for item in state["retrieved"]] == [True, False, True]
    assert state["counters"]["rounds"] == 1
    assert state["verification"] == {
        "tasks": [{"task_id": "t1", "verdict": "supported"}],
        "limits_reached": [],
    }
    assert after_verify(state) == "synthesise"
    assert sent_schema(harness, 2) == ("grade", GRADE_SCHEMA)
    assert harness.transport.sent[1]["max_tokens"] == CAPS.grade
    prompt = harness.transport.sent[1]["prompt"]
    assert f"Question: {EX1}" in prompt and "[3] Made-up title of p02" in prompt
    assert last_step(state)["detail"] == {"kept": 2, "dropped": 0}


def test_18_numbers_outside_the_passages_are_dropped_and_counted() -> None:
    _, state = graded([grade_reply(0, 2, 4, 2, 9)])
    assert task_of(state, "t1")["evidence"] == ["p02-000000000002"]
    assert last_step(state)["detail"] == {"kept": 1, "dropped": 3}


def test_18_an_empty_keep_gives_no_evidence() -> None:
    _, state = graded([grade_reply()])
    task = task_of(state, "t1")
    assert (task["status"], task["evidence"], task["error"]) == ("done", [], None)
    assert verdicts(state) == {"t1": "unsupported"}
    assert not any(item["kept"] for item in state["retrieved"])


def test_18_a_failed_grade_call_keeps_nothing() -> None:
    _, state = graded(["not json", {"keep": "one", "reason": "r"}])
    task = task_of(state, "t1")
    assert (task["status"], task["evidence"]) == ("done", [])
    step = last_step(state)
    assert (step["outcome"], step["detail"]) == ("fallback", {"fallback": "schema", "kept": 0})
    assert state["counters"]["model_calls"] == 3


def test_18_a_grade_call_refused_for_the_limit_is_not_sent() -> None:
    harness, state = graded([], limits=Limits(**(LIMITS.as_dict() | {"max_model_calls": 2})))
    assert len(harness.transport.sent) == 1
    task = task_of(state, "t1")
    assert (task["status"], task["evidence"], task["error"]) == ("done", [], CALL_LIMIT_ERROR)
    step = last_step(state)
    assert (step["outcome"], step["detail"]) == (
        "refused",
        {"limit": "max_model_calls", "kept": 0},
    )
    assert state["verification"]["limits_reached"] == ["max_model_calls"]


def test_19_a_nothing_relevant_task_is_done_without_a_call() -> None:
    harness = build([intent_reply()], [NOTHING])
    state = apply(harness, started(harness, request(EX5)), "analyse_intent", "rag", "verify")
    assert len(harness.transport.sent) == 1
    assert task_of(state, "t1")["status"] == "done"
    assert verdicts(state) == {"t1": "unsupported"}
    assert state["counters"]["rounds"] == 1
    assert after_verify(state) == "synthesise"


def tool_state(task: dict[str, Any], *others: dict[str, Any]) -> dict[str, Any]:
    state = fresh_state(
        run_id=RUN_ID, session_id=None, trace_id=None, question=EX4, record_id=None, limits=LIMITS
    )
    return {"messages": [], **state, "tasks": [task, *others], "current_task": task["task_id"]}


def lookup_task(envelope: dict[str, Any] | None, *, attempts: int = 1) -> dict[str, Any]:
    task = new_task("t1", LOOKUP, category="certificate_copies")
    return (
        task
        | {"tool_input": {"category": "certificate_copies"}, "tool_result": envelope}
        | {"attempts": attempts}
    )


def test_20_a_tool_result_that_is_ok_makes_the_task_done_with_its_evidence() -> None:
    envelope = run_tool(TOOLS, LOOKUP, {"category": "certificate_copies"})
    harness = build()
    harness.log.count("tool_calls")
    state = apply(harness, tool_state(lookup_task(envelope)), "verify")
    task = task_of(state, "t1")
    assert (task["status"], task["evidence"]) == ("done", envelope["evidence"])
    assert task["evidence"]
    assert verdicts(state) == {"t1": "supported"}
    assert harness.transport.sent == []


def test_20_a_retryable_error_with_attempts_left_leaves_the_task_open() -> None:
    harness = build()
    harness.log.count("tool_calls")
    retry = failed("OSError", retryable=True)
    state = apply(
        harness, tool_state(lookup_task(retry), new_task("t2", "retrieve", query="q")), "verify"
    )
    assert task_of(state, "t1")["status"] == "open"
    assert after_verify(state) == "execute_task"


@pytest.mark.parametrize(
    ("envelope", "attempts"),
    [
        (failed("OSError", retryable=True), 2),
        (failed("invalid arguments: category", retryable=False), 1),
    ],
    ids=["retryable_at_max_attempts", "not_retryable"],
)
def test_20_other_errors_make_the_task_failed(envelope: dict[str, Any], attempts: int) -> None:
    harness = build()
    harness.log.count("tool_calls", attempts)
    state = apply(harness, tool_state(lookup_task(envelope, attempts=attempts)), "verify")
    task = task_of(state, "t1")
    assert (task["status"], task["error"]) == ("failed", envelope["error"]["description"])
    assert verdicts(state) == {"t1": "failed"}
    assert after_verify(state) == "synthesise"


def test_20_a_retryable_error_at_the_tool_call_limit_makes_the_task_failed() -> None:
    harness = build()
    harness.log.count("tool_calls", LIMITS.max_tool_calls)
    state = apply(harness, tool_state(lookup_task(failed("OSError", retryable=True))), "verify")
    assert task_of(state, "t1")["status"] == "failed"


def test_21_the_verification_lists_each_task_and_names_a_reached_limit() -> None:
    supported = new_task("t1", "retrieve", query="a") | {"status": "done", "evidence": ["x"]}
    broken = new_task("t2", LOOKUP, category="urgent_passport") | {
        "status": "failed",
        "error": "the tool call limit was reached",
    }
    empty = new_task("t3", "retrieve", query="c") | {
        "attempts": 1,
        "retrieval": {"status": NOTHING_RELEVANT, "message": "m", "chunk_ids": []},
    }
    waiting = new_task("t4", "retrieve", query="d")
    state = tool_state(empty, supported, broken, waiting)
    state["tasks"] = [supported, broken, empty, waiting]
    harness = build()
    after = apply(harness, state, "verify")
    assert verdicts(after) == {
        "t1": "supported",
        "t2": "failed",
        "t3": "unsupported",
        "t4": "not_run",
    }
    assert after["verification"]["limits_reached"] == []
    assert after_verify(after) == "rag"
    at_limit = build()
    at_limit.log.count("rounds", LIMITS.max_rounds - 1)
    after = apply(at_limit, state, "verify")
    assert after["verification"]["limits_reached"] == ["max_rounds"]
    assert after_verify(after) == "synthesise"


# --- execute_task (D5-12 to D5-15): tests 22 to 28 ------------------------------------------------


def test_22_the_lookup_runs_the_tool_once_without_a_model_call(otel_memory) -> None:
    harness = build(
        [intent_reply("several_parts", "both"), W4_PLAN], telemetry=otel_memory.telemetry
    )
    state = apply(harness, started(harness, request(EX4)), "analyse_intent", "plan")
    state = apply(harness, state, "execute_task")
    task = task_of(state, "t1")
    envelope = task["tool_result"]
    assert envelope["status"] == "ok"
    assert len(envelope["result"]["rows"]) == 4
    assert task["tool_input"] == {"category": "certificate_copies"}
    assert (task["status"], task["attempts"]) == ("open", 1)
    assert state["tool_results"] == [{"task_id": "t1", "tool": LOOKUP, "envelope": envelope}]
    assert state["current_task"] == "t1"
    assert (state["counters"]["tool_calls"], state["counters"]["model_calls"]) == (1, 2)
    assert len(harness.transport.sent) == 2
    (event,) = events(otel_memory, "tool.call")
    assert (event["tool"], event["outcome"], event["run_id"]) == (LOOKUP, "ok", RUN_ID)
    assert "error_type" not in event
    assert last_step(state)["detail"] == {"tool": LOOKUP}


def until_check(
    record_id: str,
    *,
    limits: Limits = LIMITS,
    records: Mapping[str, Record] = RECORDS,
    requirements: RequirementsTable = REQUIREMENTS,
) -> tuple[Harness, dict]:
    """W3 for ``record_id`` up to the check: two retrievals graded. The script holds no more
    reply, so a model call of the check would raise."""
    replies = [intent_reply("simple", "tool"), W3_PLAN, grade_reply(1), grade_reply(1)]
    harness = build(replies, W3.outputs, limits=limits, records=records, requirements=requirements)
    state = started(harness, request(EX3, record_id=record_id))
    state = apply(harness, state, "analyse_intent", "plan", "rag", "verify", "rag", "verify")
    return harness, state


EXPECTED_CHECK = {
    "R-01": {
        "complete": "no",
        "satisfied": [
            {
                "any_of": ["birth_or_adoption_certificate"],
                "supplied": "birth_or_adoption_certificate",
                "chunk_id": DOCUMENTS,
            },
            {"any_of": ["printed_photos"], "supplied": "printed_photos", "chunk_id": PAPER_FORM},
        ],
        "missing": [
            {"any_of": PARENT_GROUP, "chunk_id": DOCUMENTS},
            {"any_of": ["countersignatory_part"], "chunk_id": COUNTERSIGNATORY},
        ],
        "conditional": [
            {
                "any_of": ["parents_marriage_certificate"],
                "depends_on": ["parent_document_is_fathers"],
                "chunk_id": DOCUMENTS,
            }
        ],
    },
    "R-02": {
        "complete": "no",
        "satisfied": [
            {
                "any_of": ["birth_or_adoption_certificate"],
                "supplied": "birth_or_adoption_certificate",
                "chunk_id": DOCUMENTS,
            },
            {"any_of": ["printed_photos"], "supplied": "printed_photos", "chunk_id": PAPER_FORM},
        ],
        "missing": [{"any_of": ["countersignatory_part"], "chunk_id": COUNTERSIGNATORY}],
        "conditional": [],
    },
    "R-03": {
        "complete": "yes",
        "satisfied": [
            {
                "any_of": ["birth_or_adoption_certificate"],
                "supplied": "birth_or_adoption_certificate",
                "chunk_id": DOCUMENTS,
            },
            {"any_of": ["printed_photos"], "supplied": "printed_photos", "chunk_id": PAPER_FORM},
            {
                "any_of": ["countersignatory_part"],
                "supplied": "countersignatory_part",
                "chunk_id": COUNTERSIGNATORY,
            },
        ],
        "missing": [],
        "conditional": [],
    },
}
QUESTIONS = json.loads((ROOT / "data" / "evaluation" / "questions.json").read_text("utf-8"))
RENEWAL = replace(RECORDS["R-01"], record_id="R-09", case="adult_renewal")
BORN_ABROAD = replace(RECORDS["R-01"], record_id="R-08", born_in="abroad")


@pytest.mark.parametrize(
    ("record_id", "dropped_by_condition"), [("R-01", 2), ("R-02", 4), ("R-03", 4)]
)
def test_23_24_the_check_gives_each_records_expected_result_without_a_model_call(
    record_id: str, dropped_by_condition: int
) -> None:
    harness, state = until_check(record_id)
    assert state["counters"]["model_calls"] == 4
    state = apply(harness, state, "execute_task")
    task = task_of(state, "t3")
    envelope = task["tool_result"]
    assert envelope["status"] == "ok"
    assert envelope["result"] == EXPECTED_CHECK[record_id]
    assert envelope["evidence"] == [DOCUMENTS, PAPER_FORM, COUNTERSIGNATORY]
    assert task["tool_input"]["supplied"] == list(RECORDS[record_id].documents)
    # No model call: none was counted or sent, and the script holds no reply for one.
    assert (state["counters"]["model_calls"], state["counters"]["tool_calls"]) == (4, 1)
    assert len(harness.transport.sent) == 4
    assert last_step(state)["detail"] == {
        "tool": CHECK,
        "rows": 7,
        "dropped_by_condition": dropped_by_condition,
    }
    state = apply(harness, state, "verify")
    assert task_of(state, "t3")["status"] == "done"
    assert verdicts(state)["t3"] == "supported"


def _groups_of(result: Mapping[str, Any]) -> dict[str, Any]:
    """A check result as the evaluation compares it: groups of types, the order apart."""
    return {
        "complete": result["complete"],
        "satisfied": {frozenset(item["any_of"]) for item in result["satisfied"]},
        "missing": {frozenset(item["any_of"]) for item in result["missing"]},
        "conditional": {
            (frozenset(item["any_of"]), frozenset(item["depends_on"]))
            for item in result["conditional"]
        },
    }


@pytest.mark.parametrize(("question_id", "record_id"), [("E13", "R-03"), ("E14", "R-01")])
def test_23_24_the_result_is_the_one_that_the_evaluation_expects(
    question_id: str, record_id: str
) -> None:
    (entry,) = [item for item in QUESTIONS["questions"] if item["id"] == question_id]
    assert entry["record_id"] == record_id
    expected = entry["expect"]["tool"]
    harness, state = until_check(record_id)
    state = apply(harness, state, "execute_task")
    result = task_of(state, "t3")["tool_result"]["result"]
    assert _groups_of(result) == {
        "complete": expected["complete"],
        "satisfied": {frozenset(group) for group in expected["satisfied"]},
        "missing": {frozenset(group) for group in expected["missing"]},
        "conditional": {
            (frozenset(item["any_of"]), frozenset(item["depends_on"]))
            for item in expected["conditional"]
        },
    }


def test_25_a_case_without_rows_fails_the_check_without_a_call() -> None:
    harness, state = until_check("R-09", records={**RECORDS, "R-09": RENEWAL})
    state = apply(harness, state, "execute_task")
    task = task_of(state, "t3")
    assert (task["status"], task["error"]) == (
        "failed",
        "the requirements table has no rows for this case",
    )
    assert (state["counters"]["model_calls"], state["counters"]["tool_calls"]) == (4, 0)
    assert len(harness.transport.sent) == 4
    assert state["tool_results"] == []
    step = last_step(state)
    assert (step["outcome"], step["detail"]) == (
        "refused",
        {"tool": CHECK, "reason": "no_requirements_for_case"},
    )
    # Ruling: every check that fails carries the note, so the answer says it was not done.
    assert state["plan"]["notes"] == ["check_not_done"]


def test_27_a_table_of_which_nothing_applies_fails_the_check() -> None:
    online_only = RequirementsTable(
        rows=(
            RequirementRow(
                case="first_adult_passport",
                any_of=("digital_photo",),
                only_if=("online_application",),
                chunk_id="p01-b1d1f9ed602b",
                quote="a digital photo of you",
            ),
        )
    )
    harness, state = until_check("R-01", requirements=online_only)
    state = apply(harness, state, "execute_task")
    task = task_of(state, "t3")
    assert (task["status"], task["error"]) == ("failed", "no requirement applies to this record")
    assert state["counters"]["tool_calls"] == 0 and state["tool_results"] == []
    assert state["plan"]["notes"] == ["check_not_done"]
    step = last_step(state)
    assert step["outcome"] == "refused"
    assert step["detail"] == {
        "tool": CHECK,
        "rows": 1,
        "dropped_by_condition": 1,
        "reason": "nothing_applies",
    }


def test_27_a_record_born_abroad_gets_no_requirement_from_the_table_and_no_wrong_result() -> None:
    harness, state = until_check("R-08", records={**RECORDS, "R-08": BORN_ABROAD})
    state = apply(harness, state, "execute_task")
    task = task_of(state, "t3")
    assert (task["status"], task["error"]) == ("failed", "no requirement applies to this record")
    assert state["counters"]["tool_calls"] == 0 and state["tool_results"] == []
    assert last_step(state)["detail"]["dropped_by_condition"] == 7


def test_28_at_the_tool_call_limit_no_tool_runs() -> None:
    limits = Limits(**(LIMITS.as_dict() | {"max_tool_calls": 1}))
    harness = build([intent_reply("several_parts", "both"), W4_PLAN], limits=limits)
    state = apply(harness, started(harness, request(EX4)), "analyse_intent", "plan")
    harness.log.count("tool_calls")
    state = apply(harness, state, "execute_task")
    task = task_of(state, "t1")
    assert (task["status"], task["error"]) == ("failed", "the tool call limit was reached")
    assert (task["tool_result"], task["attempts"]) == (None, 0)
    assert state["tool_results"] == []
    step = last_step(state)
    assert (step["outcome"], step["detail"]) == (
        "refused",
        {"tool": LOOKUP, "limit": "max_tool_calls"},
    )
    assert state["plan"]["notes"] == []
    state = apply(harness, state, "verify")
    assert verdicts(state)["t1"] == "failed"


def test_28_with_only_the_answers_call_left_the_check_still_runs() -> None:
    limits = Limits(**(LIMITS.as_dict() | {"max_model_calls": 5}))
    harness, state = until_check("R-01", limits=limits)
    # The check needs no model call, so the answer's call being the last one stops nothing.
    assert state["verification"]["limits_reached"] == []
    state = apply(harness, state, "execute_task", "verify")
    task = task_of(state, "t3")
    assert (task["status"], task["tool_result"]["status"]) == ("done", "ok")
    assert state["counters"]["tool_calls"] == 1
    assert state["verification"]["limits_reached"] == []
    assert state["plan"]["notes"] == []


def test_28_a_retried_check_runs_the_tool_again() -> None:
    harness, state = until_check("R-01")
    state = apply(harness, state, "execute_task")
    retry = task_of(state, "t3") | {"tool_result": failed("OSError", retryable=True)}
    state = state | {"tasks": [*state["tasks"][:2], retry]}
    state = apply(harness, state, "verify")
    assert task_of(state, "t3")["status"] == "open"
    assert after_verify(state) == "execute_task"
    state = apply(harness, state, "execute_task", "verify")
    task = task_of(state, "t3")
    assert (task["status"], task["attempts"]) == ("done", 2)
    assert (state["counters"]["model_calls"], state["counters"]["tool_calls"]) == (4, 2)
    assert len(harness.transport.sent) == 4


# --- synthesise (D5-11): tests 29 to 35 -----------------------------------------------------------


def test_29_no_evidence_gives_the_fixed_answer_without_a_call() -> None:
    harness, state, _ = walk(W5)
    assert len(harness.transport.sent) == 1
    assert (state["answer"], state["outcome"]) == (FIXED_ANSWER, "not_enough_evidence")
    assert state["citations"] == []
    human, ai = state["messages"]
    assert isinstance(human, HumanMessage) and human.content == EX5
    assert isinstance(ai, AIMessage) and ai.content == FIXED_ANSWER


def test_30_the_prompt_holds_at_most_max_evidence_passages_in_their_order() -> None:
    limits = Limits(**(LIMITS.as_dict() | {"max_evidence": 2}))
    reply = "Send your old passport [1]. Add two printed photos [2]."
    harness, state, _ = walk(
        W1, limits=limits, replies=[intent_reply(), grade_reply(3, 1, 2), reply]
    )
    prompt = harness.transport.sent[-1]["prompt"]
    assert harness.transport.sent[-1]["max_tokens"] == CAPS.answer
    assert (
        "[1] Made-up title of p02 (p02, https://www.gov.uk/made-up-p02)\nMade-up text 1" in prompt
    )
    assert (
        "[2] Made-up title of p02 (p02, https://www.gov.uk/made-up-p02)\nMade-up text 2" in prompt
    )
    assert "Made-up text 3" not in prompt and "[3]" not in prompt
    assert state["answer"] == reply
    assert state["outcome"] == "answered"
    assert state["citations"] == [
        {
            "marker": "[1]",
            "chunk_id": "p02-000000000001",
            "source_id": "p02",
            "title": "Made-up title of p02",
            "address": "https://www.gov.uk/made-up-p02",
        },
        {
            "marker": "[2]",
            "chunk_id": "p02-000000000002",
            "source_id": "p02",
            "title": "Made-up title of p02",
            "address": "https://www.gov.uk/made-up-p02",
        },
    ]


def test_31_an_invalid_marker_is_removed_and_counted() -> None:
    reply = "Send your old passport [1]. The fee is on another page [7]."
    _, state, _ = walk(W1, replies=[intent_reply(), grade_reply(1, 2), reply])
    assert state["answer"] == "Send your old passport [1]. The fee is on another page."
    assert state["counters"]["citations_removed"] == 1
    assert [item["marker"] for item in state["citations"]] == ["[1]"]


def test_32_a_task_without_evidence_beside_one_with_gives_partly_answered() -> None:
    replies = list(W2.replies)
    replies[3] = grade_reply()
    harness, state, _ = walk(W2, replies=replies)
    assert verdicts(state) == {"t1": "supported", "t2": "unsupported", "t3": "supported"}
    assert state["outcome"] == "partly_answered"
    prompt = harness.transport.sent[-1]["prompt"]
    assert (
        "Parts without evidence: child's passport in a name that differs from the birth certificate"
    ) in prompt
    assert "Case: first child passport, name differs from the birth certificate" in prompt


@pytest.mark.parametrize(
    "reply",
    [
        "Not enough evidence. The passages do not say how long it takes.",
        "**Not enough evidence.** The passages do not cover it.",
        "  not enough evidence: nothing here covers the fee.",
    ],
)
def test_32_a_reply_that_begins_with_not_enough_evidence(reply: str) -> None:
    _, state, _ = walk(W1, replies=[intent_reply(), grade_reply(1), reply])
    assert state["outcome"] == "not_enough_evidence"
    assert state["answer"] == reply.strip()


# --- synthesise with the statement of the check (D5-15) -------------------------------------------


def check_run(
    record_id: str, *answers: object, records: Mapping[str, Record] = RECORDS
) -> tuple[Harness, dict[str, Any]]:
    """W3 for ``record_id`` to its end; ``answers`` are the replies of the answer call."""
    replies = [intent_reply("simple", "tool"), W3_PLAN, grade_reply(1), grade_reply(1), *answers]
    harness = build(replies, W3.outputs, records=records)
    state, _ = run_nodes(harness, request(EX3, record_id=record_id))
    return harness, state


def test_32_the_answer_begins_with_the_statement_of_the_check_and_cites_it() -> None:
    reply = "The parent's document is missing [1], and so is the countersignatory's part [2] [T1]."
    harness, state = check_run("R-01", reply)
    assert state["answer"] == f"{R01}\n\n{reply}"
    assert [item["marker"] for item in state["citations"]] == ["[T1]", "[1]", "[2]"]
    assert state["citations"][0] == {"marker": "[T1]", "task_id": "t3", "tool": CHECK}
    assert state["outcome"] == "answered"
    assert state["messages"][-1].content == state["answer"]
    assert len(harness.transport.sent) == 5


def test_32_a_reply_that_begins_with_not_enough_evidence_does_not_hide_the_check() -> None:
    reply = (
        "Not enough evidence. The provided documents do not state whether the application is"
        " complete."
    )
    _, state = check_run("R-03", reply)
    assert state["answer"] == R03
    assert state["outcome"] == "answered"
    assert state["citations"] == [{"marker": "[T1]", "task_id": "t3", "tool": CHECK}]


def test_32_only_the_first_paragraph_of_a_not_enough_evidence_reply_is_dropped() -> None:
    reply = (
        "**Not enough evidence.** The passages do not give the fee.\n\n"
        "Send the documents together [1]."
    )
    _, state = check_run("R-03", reply)
    assert state["answer"] == f"{R03}\n\nSend the documents together [1]."
    assert [item["marker"] for item in state["citations"]] == ["[T1]", "[1]"]
    assert state["outcome"] == "answered"


def test_32_a_reply_without_a_marker_is_accepted_when_the_statement_cites_the_check() -> None:
    reply = "Send the original documents and the photos together."
    harness, state = check_run("R-03", reply)
    assert len(harness.transport.sent) == 5
    assert state["answer"] == f"{R03}\n\n{reply}"
    assert state["outcome"] == "answered"


def test_32_a_blank_reply_leaves_the_statement_as_a_partly_answered_run() -> None:
    harness, state = check_run("R-01", "   ", "")
    assert state["answer"] == R01
    assert state["outcome"] == "partly_answered"
    assert [item["marker"] for item in state["citations"]] == ["[T1]"]
    step = last_step(state)
    assert (step["outcome"], step["detail"]["fallback"]) == ("fallback", "empty")
    assert state["messages"][-1].content == R01
    assert len(harness.transport.sent) == 6


def test_32_the_prompt_says_that_the_checks_result_is_already_stated() -> None:
    harness, _ = check_run("R-03", "Send the documents [1].")
    prompt = harness.transport.sent[-1]["prompt"]
    assert ANSWER_CHECK_STATED in prompt
    assert "[T1] check_required_documents: complete: yes." in prompt
    without, _, _ = walk(W1)
    assert ANSWER_CHECK_STATED not in without.transport.sent[-1]["prompt"]


def test_32_a_check_that_failed_gives_no_statement_and_the_other_rules_apply() -> None:
    reply = "Send your birth certificate [1]."
    _, state = check_run("R-09", reply, records={**RECORDS, "R-09": RENEWAL})
    assert state["answer"] == f"{reply}\n\n{NOTES['check_not_done']}"
    assert state["outcome"] == "partly_answered"
    assert [item["marker"] for item in state["citations"]] == ["[1]"]


@pytest.mark.parametrize(
    ("replies", "failure"),
    [
        (["   ", ""], "empty"),
        (["You send your old passport.", "Send the old passport [9]."], "check"),
    ],
    ids=["blank", "no_marker"],
)
def test_33_a_failed_answer_call_gives_answer_failed(replies: list[str], failure: str) -> None:
    harness = build([intent_reply(), grade_reply(1, 2), *replies], W1.outputs)
    state = apply(harness, started(harness, request(EX1)), "analyse_intent", "rag", "verify")
    update = harness.nodes.synthesise(state)
    assert "messages" not in update
    state = merge(state, update)
    assert (state["outcome"], state["answer"], state["citations"]) == ("answer_failed", "", [])
    assert [item["kept"] for item in state["retrieved"]] == [True, True, False]
    step = last_step(state)
    assert (step["outcome"], step["detail"]["fallback"]) == ("fallback", failure)
    assert state["counters"]["model_calls"] == 4


def test_34_the_plans_note_adds_its_fixed_sentence_once() -> None:
    reply = plan_reply("first adult passport", retrieve_item("documents to send"), CHECK_ITEM)
    answer = "Send your birth certificate [1]."
    harness = build(
        [intent_reply("simple", "tool"), reply, grade_reply(1), answer], [found(passage("p01", 1))]
    )
    state, visited = run_nodes(harness, request(EX3))
    assert state["plan"]["notes"] == ["check_needs_record"]
    assert state["plan"]["repairs"] == ["dropped_check_without_record:1"]
    assert visited == ["validate", "analyse_intent", "plan", "rag", "verify", "synthesise"]
    assert state["answer"] == f"{answer}\n\n{NOTES['check_needs_record']}"
    assert state["answer"].count(NOTES["check_needs_record"]) == 1
    assert state["outcome"] == "partly_answered"
    assert state["messages"][-1].content == state["answer"]


def test_35_the_answer_is_appended_to_the_conversation() -> None:
    standalone = "What do I need to renew a child's passport?"
    replies = [follow_up_reply(standalone), grade_reply(1), "Send the old passport [1]."]
    harness = build(replies, W1.outputs)
    state, _ = run_nodes(harness, request("And for a child?"), messages=EARLIER)
    assert [message.id for message in state["messages"][:2]] == ["m1", "m2"]
    human, ai = state["messages"][2:]
    assert (human.type, human.content) == ("human", standalone)
    assert (ai.type, ai.content) == ("ai", "Send the old passport [1].")


def test_35_over_ten_messages_the_oldest_are_removed() -> None:
    earlier = [
        (HumanMessage if number % 2 else AIMessage)(f"Message {number}.", id=f"m{number}")
        for number in range(1, 11)
    ]
    replies = [follow_up_reply(EX1), grade_reply(1), "Send the old passport [1]."]
    harness = build(replies, W1.outputs)
    state = started(harness, request(EX1), messages=earlier)
    state = apply(harness, state, "analyse_intent", "rag", "verify")
    update = harness.nodes.synthesise(state)
    removed = [item.id for item in update["messages"] if isinstance(item, RemoveMessage)]
    assert removed == ["m1", "m2"]
    state = merge(state, update)
    assert len(state["messages"]) == 10
    assert [message.id for message in state["messages"][:8]] == [f"m{n}" for n in range(3, 11)]
    assert state["messages"][-1].content == "Send the old passport [1]."


# --- whole runs, as the walk-throughs: tests 36 to 41 ---------------------------------------------


@pytest.mark.parametrize("plan", [W1, W2, W3, W4, W5], ids=["W1", "W2", "W3", "W4", "W5"])
def test_36_to_40_each_walk_through(plan: Walk) -> None:
    harness, state, visited = walk(plan)
    assert visited == plan.nodes
    counters = state["counters"]
    assert (counters["model_calls"], counters["tool_calls"], counters["rounds"]) == (
        plan.model_calls,
        plan.tool_calls,
        plan.rounds,
    )
    assert (state["route"], state["outcome"]) == (plan.route, plan.outcome)
    assert [step["node"] for step in state["steps"]] == plan.nodes
    assert [step["n"] for step in state["steps"]] == list(range(1, len(plan.nodes) + 1))
    assert all(step["outcome"] == "ok" for step in state["steps"])
    assert len(harness.transport.sent) == plan.model_calls
    assert state["verification"]["limits_reached"] == []


def test_38_w3s_answer_prompt_holds_the_check_as_t1() -> None:
    harness, state, _ = walk(W3)
    prompt = harness.transport.sent[-1]["prompt"]
    assert "Tool results:\n[T1] check_required_documents: complete: no." in prompt
    assert {"marker": "[T1]", "task_id": "t3", "tool": CHECK} in state["citations"]
    assert state["answer"].startswith(R01)
    assert verdicts(state) == {"t1": "supported", "t2": "supported", "t3": "supported"}


def test_39_w4s_lookup_runs_before_its_retrieval() -> None:
    harness, state, _ = walk(W4)
    assert harness.retrieve.calls == [
        (("official copy of a lost birth certificate for a passport application",), {})
    ]
    assert "[T1] lookup_department: " in harness.transport.sent[-1]["prompt"]
    assert [item["marker"] for item in state["citations"]] == ["[T1]", "[1]"]


def test_40_w5_ends_on_the_fixed_answer() -> None:
    _, state, _ = walk(W5)
    assert state["answer"] == FIXED_ANSWER
    assert state["counters"]["nothing_relevant"] == 1


def test_41_with_four_model_calls_w2_answers_with_the_last_one() -> None:
    limits = Limits(**(LIMITS.as_dict() | {"max_model_calls": 4}))
    answer = "Send the documents [1]."
    replies = [intent_reply("several_parts"), W2_PLAN, grade_reply(1), answer]
    harness, state, visited = walk(W2, limits=limits, replies=replies)
    assert visited == ["validate", "analyse_intent", "plan", "rag", "verify", "synthesise"]
    assert state["verification"]["limits_reached"] == ["max_model_calls"]
    assert verdicts(state) == {"t1": "supported", "t2": "not_run", "t3": "not_run"}
    assert state["answer"] == f"{answer}\n\n{NOTES['limit_reached']}"
    assert state["outcome"] == "partly_answered"
    assert state["counters"]["model_calls"] == 4 == len(harness.transport.sent)


def test_41_with_one_round_w2_answers_after_its_first_task() -> None:
    limits = Limits(**(LIMITS.as_dict() | {"max_rounds": 1}))
    answer = "Send the documents [1]."
    replies = [intent_reply("several_parts"), W2_PLAN, grade_reply(1), answer]
    _, state, visited = walk(W2, limits=limits, replies=replies)
    assert visited == ["validate", "analyse_intent", "plan", "rag", "verify", "synthesise"]
    assert state["verification"]["limits_reached"] == ["max_rounds"]
    assert verdicts(state) == {"t1": "supported", "t2": "not_run", "t3": "not_run"}
    assert state["answer"].endswith(NOTES["limit_reached"])
    assert state["outcome"] == "partly_answered"


def test_41_a_limit_that_stops_nothing_adds_no_sentence() -> None:
    # Ruling: W1 with one round ends its only task in that round, so nothing is missing.
    limits = Limits(**(LIMITS.as_dict() | {"max_rounds": 1}))
    _, state, _ = walk(W1, limits=limits)
    assert state["verification"]["limits_reached"] == []
    assert NOTES["limit_reached"] not in state["answer"]
    assert state["outcome"] == "answered"


# --- telemetry and the module's imports: tests 42 and 43 ------------------------------------------


def test_42_telemetry_holds_one_span_per_step_and_no_question_passage_or_answer(
    otel_memory,
) -> None:
    answer = f"No. The parent's document is missing [1] {ANSWER_WORD} [T1]."
    replies = [*W3.replies[:-1], answer]
    plan = Walk(
        request(f"{EX3} {QUESTION_WORD}", record_id="R-01"),
        replies,
        W3.outputs,
        W3.nodes,
        5,
        1,
        3,
        "planned",
    )
    harness, state, _ = walk(plan, telemetry=otel_memory.telemetry)
    assert ANSWER_WORD in state["answer"]
    spans = otel_memory.finished_spans()
    assert Counter(span.name for span in spans) == Counter(f"agent.{node}" for node in W3.nodes)
    for span in spans:
        attributes = dict(span.attributes)
        assert attributes["run_id"] == RUN_ID
        assert attributes["step"] == span.name.removeprefix("agent.")
        assert attributes["outcome"] == "ok"
    calls = events(otel_memory, "model.call")
    assert [event["step"] for event in calls] == [
        "intent",
        "plan",
        "grade",
        "grade",
        "synthesise",
    ]
    (tool,) = events(otel_memory, "tool.call")
    assert (tool["tool"], tool["outcome"]) == (CHECK, "ok")
    exported = otel_memory.exported_text().lower()
    details = str(state["steps"]).lower()
    for word in (QUESTION_WORD, PASSAGE_WORD, ANSWER_WORD):
        assert word not in exported, word
        assert word not in details, word
    assert RECORDS["R-01"].label.lower() not in exported


BANNED_IMPORTS = {
    "langgraph",
    "psycopg",
    "httpx",
    "requests",
    "urllib",
    "http",
    "aiohttp",
    "openai",
    "langchain_openai",
}


def test_43_nodes_imports_no_graph_database_http_or_model_client_and_prints_nothing() -> None:
    tree = ast.parse(NODES_FILE.read_text(encoding="utf-8"))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules.append(node.module or "")
    assert modules
    for module in modules:
        assert module.split(".")[0] not in BANNED_IMPORTS, module
        if module.startswith("langchain_core"):
            assert module == "langchain_core.messages", module
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not {"print", "open"} & called


# --- the call limit before the first grade: test 44 -----------------------------------------------


def test_44_the_grade_call_refused_on_the_first_task_still_names_the_limit() -> None:
    limits = Limits(**(LIMITS.as_dict() | {"max_model_calls": 2}))
    harness, state, visited = walk(W1, limits=limits)
    assert visited == W1.nodes
    assert len(harness.transport.sent) == 1
    verify = [step for step in state["steps"] if step["node"] == "verify"]
    assert [step["outcome"] for step in verify] == ["refused"]
    assert state["verification"]["limits_reached"] == ["max_model_calls"]
    assert verdicts(state) == {"t1": "unsupported"}
    assert last_step(state)["node"] == "synthesise"
    assert state["answer"] == f"{FIXED_ANSWER}\n\n{NOTES['limit_reached']}"
    assert state["outcome"] == "not_enough_evidence"
    assert state["counters"]["model_calls"] == 1
