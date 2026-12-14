"""The state and its log, the reply schemas, the route and the plan repairs (plan 05-04, Task 1,
tests 1 to 13).

Default suite (D5-04, D5-07 to D5-09, D5-16; rulings P5-a and P5-b; S5-07, findings I5 and W4).
No model is called: the replies are written here, and the stand-in's object for a schema is built
by ``govrag.dummy``'s own rules.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

from govrag.agent.lookup import load_departments
from govrag.agent.schemas import (
    GRADE_SCHEMA,
    INTENT_FOLLOW_UP_SCHEMA,
    INTENT_SCHEMA,
    PlanRepair,
    plan_schema,
    repair_plan,
    route_for,
    shorten,
)
from govrag.agent.state import (
    CALL_LIMIT_ERROR,
    OPS,
    OUTCOMES,
    ROUTES,
    STATE_KEYS,
    STEP_OUTCOMES,
    BackendUnavailable,
    Limits,
    OutputCaps,
    RunLog,
    fresh_state,
    is_session_id,
    limits_reached,
    new_task,
    open_task,
)
from govrag.agent.tools import CHECK, LOOKUP
from govrag.config import Settings
from govrag.dummy import _schema_value
from govrag.llm.calls import CallBudget, ModelUnavailable, schema_problem

ROOT = Path(__file__).resolve().parents[2]
TABLE = load_departments(ROOT / "data" / "lookup" / "departments.json")
CATEGORIES = tuple(TABLE.categories)
LIMITS = Limits(
    max_question_chars=1000,
    max_tasks=4,
    max_rounds=6,
    max_model_calls=10,
    max_tool_calls=4,
    max_evidence=6,
    max_task_attempts=2,
)
SESSION = "3f2b8c1e-7a4d-4e5f-9b6a-0c1d2e3f4a5b"
QUESTION = "Which office deals with a lost birth certificate that I need for the application?"

# The 24 keys of D5-04, in its order.
D5_04_KEYS = (
    "run_id",
    "session_id",
    "trace_id",
    "question",
    "standalone_question",
    "record_id",
    "record",
    "messages",
    "route",
    "intent",
    "plan",
    "tasks",
    "current_task",
    "retrieved",
    "tool_results",
    "counters",
    "limits",
    "errors",
    "verification",
    "outcome",
    "answer",
    "citations",
    "steps",
    "simulated_events",
)
COUNTER_NAMES = ("model_calls", "tool_calls", "rounds", "nothing_relevant", "citations_removed")

# The plans of walk-throughs W2 and W3 (05-CONTEXT.md), as the model would reply them.
W2_PLAN = {
    "case": "first child passport, name differs from the birth certificate",
    "tasks": [
        {
            "op": "retrieve",
            "query": "documents to send for a child's first passport",
            "category": "none",
        },
        {
            "op": "retrieve",
            "query": "child's passport in a name that differs from the birth certificate",
            "category": "none",
        },
        {"op": "retrieve", "query": "how long a passport application takes", "category": "none"},
    ],
    "reason": "Three parts: documents, the name and the time.",
}
W3_PLAN = {
    "case": "first adult passport, paper, born in the UK in 1990",
    "tasks": [
        {
            "op": "retrieve",
            "query": (
                "documents needed for a first adult passport for someone born in the UK after 1982"
            ),
            "category": "none",
        },
        {
            "op": "retrieve",
            "query": "countersigning a paper passport application",
            "category": "none",
        },
        {"op": "check_required_documents", "query": "", "category": "none"},
    ],
    "reason": "Search the documents and the paper route, then check.",
}


def _repair(tasks: list[dict[str, Any]], **changes: Any) -> PlanRepair:
    reply = {"case": changes.pop("case", "first adult passport"), "tasks": tasks, "reason": "r"}
    arguments = {
        "question": QUESTION,
        "has_record": True,
        "max_tasks": 4,
        "categories": CATEGORIES,
    } | changes
    return repair_plan(reply, **arguments)


def _retrieve(query: str, category: str = "none") -> dict[str, str]:
    return {"op": "retrieve", "query": query, "category": category}


def _lookup(category: str = "certificate_copies") -> dict[str, str]:
    return {"op": "lookup_department", "query": "", "category": category}


def _check(category: str = "none") -> dict[str, str]:
    return {"op": "check_required_documents", "query": "", "category": category}


def _shape(repair: PlanRepair) -> list[tuple[str, str, str, str | None]]:
    return [(task["task_id"], task["op"], task["query"], task["category"]) for task in repair.tasks]


# --- test 1: the keys of the state ----------------------------------------------------------------


def test_1_the_state_has_the_24_keys_of_d5_04_and_none_of_the_subgraph() -> None:
    assert STATE_KEYS == D5_04_KEYS
    assert len(STATE_KEYS) == 24
    assert not {"query", "context", "passages", "status", "message"} & set(STATE_KEYS)
    assert OPS == ("retrieve", LOOKUP, CHECK)
    assert ROUTES == ("simple", "planned", "invalid")
    assert STEP_OUTCOMES == ("ok", "fallback", "refused", "failed")
    assert OUTCOMES == (
        "answered",
        "partly_answered",
        "not_enough_evidence",
        "invalid_request",
        "answer_failed",
        "model_unavailable",
        "backend_unavailable",
    )


def test_1_fresh_state_writes_every_key_but_messages_with_its_empty_value() -> None:
    state = fresh_state(
        run_id="run-1",
        session_id=SESSION,
        trace_id=None,
        question=QUESTION,
        record_id="R-01",
        limits=LIMITS,
    )
    assert list(state) == [key for key in STATE_KEYS if key != "messages"]
    assert (state["run_id"], state["session_id"], state["trace_id"]) == ("run-1", SESSION, None)
    assert (state["question"], state["record_id"]) == (QUESTION, "R-01")
    for key in ("tasks", "retrieved", "tool_results", "errors", "citations", "steps"):
        assert state[key] == [], key
    assert state["simulated_events"] == []
    assert state["counters"] == dict.fromkeys(COUNTER_NAMES, 0)
    assert list(state["counters"]) == list(COUNTER_NAMES)
    assert state["limits"] == LIMITS.as_dict()
    for key in (
        "standalone_question",
        "record",
        "route",
        "intent",
        "plan",
        "current_task",
        "verification",
        "outcome",
    ):
        assert state[key] is None, key
    assert state["answer"] == ""
    # Each call builds new lists, so one run's state never shares a list with another's.
    again = fresh_state(
        run_id="run-2", session_id=None, trace_id=None, question="q", record_id=None, limits=LIMITS
    )
    assert again["tasks"] is not state["tasks"]
    assert again["counters"] is not state["counters"]


# --- test 2: the task record, the next open task and the session id -------------------------------


def test_2_new_task_has_the_eleven_keys_of_d5_09() -> None:
    task = new_task("t1", "retrieve", query="what to send")
    assert task == {
        "task_id": "t1",
        "op": "retrieve",
        "query": "what to send",
        "category": None,
        "status": "open",
        "attempts": 0,
        "retrieval": None,
        "evidence": [],
        "tool_input": None,
        "tool_result": None,
        "error": None,
    }
    lookup = new_task("t2", LOOKUP, category="certificate_copies")
    assert (lookup["query"], lookup["category"]) == ("", "certificate_copies")
    with pytest.raises(ValueError):
        new_task("t3", "search")


def test_2_open_task_is_the_first_task_whose_status_is_open() -> None:
    done = new_task("t1", "retrieve", query="a") | {"status": "done"}
    failed = new_task("t2", LOOKUP, category="urgent_passport") | {"status": "failed"}
    second = new_task("t3", "retrieve", query="b")
    third = new_task("t4", CHECK)
    assert open_task({"tasks": [done, failed, second, third]}) is second
    assert open_task({"tasks": [done, failed]}) is None
    assert open_task({"tasks": []}) is None
    assert open_task({}) is None


@pytest.mark.parametrize(
    "value", [SESSION, str(uuid.uuid4()), "00000000-0000-0000-0000-000000000000"]
)
def test_2_a_uuid_in_its_canonical_lower_case_form_is_a_session_id(value: str) -> None:
    assert is_session_id(value)


@pytest.mark.parametrize(
    "value",
    [
        SESSION.upper(),
        SESSION.replace("-", ""),
        SESSION[:-1],
        SESSION + "0",
        "{" + SESSION + "}",
        "urn:uuid:" + SESSION,
        SESSION + "\n",
        " " + SESSION,
        "not a session",
        "",
        None,
        12,
        uuid.UUID(SESSION),
        [SESSION],
    ],
    ids=[
        "upper",
        "no_hyphens",
        "short",
        "long",
        "braces",
        "urn",
        "newline",
        "space",
        "text",
        "empty",
        "none",
        "int",
        "uuid_object",
        "list",
    ],
)
def test_2_anything_else_is_not_a_session_id(value: object) -> None:
    assert not is_session_id(value)


# --- test 3: the limits and the caps come from the settings ---------------------------------------


def test_3_limits_and_output_caps_read_the_settings_of_plan_05_02() -> None:
    settings = Settings(
        agent_max_question_chars=500,
        agent_max_tasks=3,
        agent_max_rounds=5,
        agent_max_model_calls=9,
        agent_max_tool_calls=2,
        agent_max_evidence=4,
        agent_max_task_attempts=3,
        agent_intent_max_tokens=90,
        agent_plan_max_tokens=310,
        agent_grade_max_tokens=110,
        agent_answer_max_tokens=520,
    )
    limits = Limits.from_settings(settings)
    assert limits == Limits(
        max_question_chars=500,
        max_tasks=3,
        max_rounds=5,
        max_model_calls=9,
        max_tool_calls=2,
        max_evidence=4,
        max_task_attempts=3,
    )
    assert limits.as_dict() == {
        "max_question_chars": 500,
        "max_tasks": 3,
        "max_rounds": 5,
        "max_model_calls": 9,
        "max_tool_calls": 2,
        "max_evidence": 4,
        "max_task_attempts": 3,
    }
    caps = OutputCaps.from_settings(settings)
    assert caps == OutputCaps(intent=90, plan=310, grade=110, answer=520)
    defaults = Settings()
    assert Limits.from_settings(defaults) == LIMITS
    assert OutputCaps.from_settings(defaults) == OutputCaps(
        intent=100, plan=300, grade=100, answer=500
    )


# --- tests 4 and 5: the run's step log ------------------------------------------------------------


class _Clock:
    def __init__(self, *readings: float) -> None:
        self._readings = list(readings)

    def __call__(self) -> float:
        return self._readings.pop(0)


def test_4_a_step_records_its_number_node_task_times_outcome_and_detail() -> None:
    budget = CallBudget(10)
    log = RunLog(budget=budget, run_id="run-1", clock=_Clock(100.0, 100.25, 100.5, 101.0, 101.125))
    with log.step("validate") as step:
        assert (step.outcome, step.detail) == ("ok", {})
    with log.step("verify", task_id="t2") as step:
        step.outcome = "fallback"
        step.detail["kept"] = 0
    assert log.steps == [
        {
            "n": 1,
            "node": "validate",
            "task_id": None,
            "started_ms": 250.0,
            "duration_ms": 250.0,
            "outcome": "ok",
            "detail": {},
        },
        {
            "n": 2,
            "node": "verify",
            "task_id": "t2",
            "started_ms": 1000.0,
            "duration_ms": 125.0,
            "outcome": "fallback",
            "detail": {"kept": 0},
        },
    ]
    assert log.errors == []


@pytest.mark.parametrize(
    ("error", "error_type"),
    [
        (ModelUnavailable("OpenAITimeoutError"), "OpenAITimeoutError"),
        (BackendUnavailable("OperationalError"), "OperationalError"),
        (KeyError("t9"), "KeyError"),
    ],
    ids=["model", "backend", "other"],
)
def test_4_a_step_that_raises_is_recorded_as_failed_and_the_error_leaves(
    error: Exception, error_type: str
) -> None:
    log = RunLog(budget=CallBudget(10), run_id="run-1")
    with pytest.raises(type(error)) as raised, log.step("rag", task_id="t1") as step:
        step.detail["status"] = "found"
        raise error
    assert raised.value is error
    (record,) = log.steps
    assert (record["node"], record["task_id"], record["outcome"]) == ("rag", "t1", "failed")
    assert record["detail"] == {"status": "found", "error_type": error_type}
    assert log.errors == [{"node": "rag", "error_type": error_type}]


def test_4_backend_unavailable_carries_its_error_type() -> None:
    error = BackendUnavailable("OperationalError")
    assert error.error_type == "OperationalError"
    assert "OperationalError" in str(error)


def test_4_the_counters_hold_the_five_names_with_the_model_calls_from_the_budget() -> None:
    budget = CallBudget(10)
    log = RunLog(budget=budget, run_id="run-1")
    assert log.counters() == dict.fromkeys(COUNTER_NAMES, 0)
    budget.take()
    budget.take()
    log.count("tool_calls")
    log.count("rounds", 3)
    log.count("nothing_relevant")
    log.count("citations_removed", 2)
    counters = log.counters()
    assert list(counters) == list(COUNTER_NAMES)
    assert counters == {
        "model_calls": 2,
        "tool_calls": 1,
        "rounds": 3,
        "nothing_relevant": 1,
        "citations_removed": 2,
    }
    with pytest.raises(ValueError):
        log.count("model_calls")
    with pytest.raises(ValueError):
        log.count("rounds", -1)
    with pytest.raises(ValueError):
        log.step("search").__enter__()


def test_4_a_run_log_cannot_be_built_without_a_run_id() -> None:
    with pytest.raises(TypeError):
        RunLog(budget=CallBudget(10))  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        RunLog(budget=CallBudget(10), run_id="")


def test_5_a_step_opens_one_span_with_the_run_id_the_step_and_its_outcome(otel_memory) -> None:
    log = RunLog(budget=CallBudget(10), run_id="run-1", telemetry=otel_memory.telemetry)
    with log.step("plan") as step:
        step.outcome = "fallback"
    with pytest.raises(BackendUnavailable), log.step("rag", task_id="t1"):
        raise BackendUnavailable("OperationalError")
    spans = otel_memory.finished_spans()
    assert [span.name for span in spans] == ["agent.plan", "agent.rag"]
    plan, rag = (dict(span.attributes) for span in spans)
    assert plan == {"run_id": "run-1", "step": "plan", "outcome": "fallback"}
    assert (rag["run_id"], rag["step"], rag["outcome"]) == ("run-1", "rag", "failed")
    assert rag["error_type"] == "BackendUnavailable"


# --- tests 6 and 7: the reply schemas -------------------------------------------------------------


def _schemas() -> dict[str, dict[str, Any]]:
    return {
        "intent": INTENT_SCHEMA,
        "intent_follow_up": INTENT_FOLLOW_UP_SCHEMA,
        "plan": plan_schema(CATEGORIES),
        "grade": GRADE_SCHEMA,
    }


FITTING = {
    "intent": {"kind": "several_parts", "needs": "both", "reason": "Two parts and a tool."},
    "intent_follow_up": {
        "kind": "simple",
        "needs": "retrieval",
        "standalone_question": "What do I need to renew a child passport?",
        "reason": "A follow-up about a child.",
    },
    "plan": {
        "case": "a lost birth certificate",
        "tasks": [
            {"op": "lookup_department", "query": "", "category": "certificate_copies"},
            {"op": "retrieve", "query": "official copy of a birth certificate", "category": "none"},
        ],
        "reason": "A lookup and a search.",
    },
    "grade": {"keep": [1, 3], "reason": "Passages 1 and 3 answer it."},
}


def _walk(node: Any, path: str = "") -> list[tuple[str, dict[str, Any]]]:
    """Every schema object inside ``node``, with its path of property names."""
    found = [(path, node)]
    for key, inner in node.get("properties", {}).items():
        found += _walk(inner, f"{path}.{key}" if path else key)
    if "items" in node:
        found += _walk(node["items"], f"{path}[]")
    return found


@pytest.mark.parametrize("name", list(FITTING))
def test_6_each_schema_passes_the_wrappers_check_with_a_fitting_reply(name: str) -> None:
    assert schema_problem(FITTING[name], _schemas()[name]) is None


@pytest.mark.parametrize("name", list(FITTING))
def test_6_max_length_is_on_reason_only_at_80(name: str) -> None:
    schema = _schemas()[name]
    lengths = {path: node["maxLength"] for path, node in _walk(schema) if "maxLength" in node}
    if "reason" in schema["properties"]:
        assert lengths == {"reason": 80}
    else:
        assert lengths == {}
    # A reason of 81 characters is refused; no other text field has a limit (ruling P5-a).
    if "reason" in schema["properties"]:
        too_long = FITTING[name] | {"reason": "x" * 81}
        assert schema_problem(too_long, schema) == "reason: longer than 80 characters"


@pytest.mark.parametrize("name", list(FITTING))
def test_6_every_object_forbids_extra_keys_and_requires_all_its_properties(name: str) -> None:
    objects = [node for _, node in _walk(_schemas()[name]) if node.get("type") == "object"]
    assert objects
    for node in objects:
        assert node["additionalProperties"] is False
        assert node["required"] == list(node["properties"])


def test_6_the_schemas_hold_the_properties_of_the_table_in_order() -> None:
    assert list(INTENT_SCHEMA["properties"]) == ["kind", "needs", "reason"]
    assert list(INTENT_FOLLOW_UP_SCHEMA["properties"]) == [
        "kind",
        "needs",
        "standalone_question",
        "reason",
    ]
    plan = plan_schema(CATEGORIES)
    assert list(plan["properties"]) == ["case", "tasks", "reason"]
    task = plan["properties"]["tasks"]["items"]
    assert list(task["properties"]) == ["op", "query", "category"]
    assert task["properties"]["category"]["enum"] == ["none", *CATEGORIES]
    assert list(GRADE_SCHEMA["properties"]) == ["keep", "reason"]
    assert GRADE_SCHEMA["properties"]["keep"]["items"] == {"type": "integer"}
    # Each call builds its own object, so a change to one request reaches no other.
    assert plan_schema(CATEGORIES) is not plan


def test_7_the_enum_orders_put_first_what_ends_a_run_without_evidence() -> None:
    assert INTENT_SCHEMA["properties"]["kind"]["enum"] == ["simple", "several_parts"]
    assert INTENT_SCHEMA["properties"]["needs"]["enum"] == ["retrieval", "tool", "both"]
    assert INTENT_FOLLOW_UP_SCHEMA["properties"]["kind"]["enum"][0] == "simple"
    assert INTENT_FOLLOW_UP_SCHEMA["properties"]["needs"]["enum"][0] == "retrieval"
    task = plan_schema(CATEGORIES)["properties"]["tasks"]["items"]
    assert task["properties"]["op"]["enum"] == list(OPS)
    assert task["properties"]["op"]["enum"][0] == "retrieve"
    assert task["properties"]["category"]["enum"][0] == "none"


def test_7_the_stand_ins_objects_read_as_a_simple_question_with_nothing_to_keep() -> None:
    intent = _schema_value(INTENT_SCHEMA)
    assert (intent["kind"], intent["needs"]) == ("simple", "retrieval")
    assert route_for(intent, has_record=False) == "simple"
    follow_up = _schema_value(INTENT_FOLLOW_UP_SCHEMA)
    assert (follow_up["kind"], follow_up["needs"]) == ("simple", "retrieval")
    assert _schema_value(plan_schema(CATEGORIES))["tasks"] == []
    assert _schema_value(GRADE_SCHEMA)["keep"] == []
    for name, schema in _schemas().items():
        assert schema_problem(_schema_value(schema), schema) is None, name


# --- test 8: the route ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["simple", "several_parts"])
@pytest.mark.parametrize("needs", ["retrieval", "tool", "both"])
@pytest.mark.parametrize("has_record", [False, True], ids=["no_record", "record"])
def test_8_only_a_simple_retrieval_without_a_record_takes_the_simple_route(
    kind: str, needs: str, has_record: bool
) -> None:
    route = route_for({"kind": kind, "needs": needs, "reason": "r"}, has_record=has_record)
    simple = kind == "simple" and needs == "retrieval" and not has_record
    assert route == ("simple" if simple else "planned")


# --- test 9: ruling P5-b --------------------------------------------------------------------------


def test_9_a_retrieve_task_with_a_lookup_category_keeps_its_query_and_loses_the_category() -> None:
    repair = _repair([_retrieve("copy of a birth certificate", "certificate_copies")])
    assert _shape(repair) == [("t1", "retrieve", "copy of a birth certificate", None)]
    assert repair.repairs == []


def test_9_a_check_task_gets_the_category_null() -> None:
    repair = _repair([_retrieve("documents to send"), _check("certificate_copies")])
    assert _shape(repair) == [
        ("t1", "retrieve", "documents to send", None),
        ("t2", CHECK, "", None),
    ]


def test_9_a_lookup_keeps_its_category_and_loses_its_query() -> None:
    repair = _repair(
        [{"op": LOOKUP, "query": "lost certificate", "category": "certificate_copies"}]
    )
    assert _shape(repair) == [("t1", LOOKUP, "", "certificate_copies")]


@pytest.mark.parametrize(
    "lookup",
    [
        {"op": LOOKUP, "query": "", "category": "none"},
        {"op": LOOKUP, "query": ""},
        {"op": LOOKUP, "query": "", "category": "passport_offices_abroad"},
        {"op": LOOKUP, "query": "", "category": None},
    ],
    ids=["none", "missing", "unknown", "null"],
)
def test_9_a_lookup_without_a_known_category_is_dropped_and_the_plan_becomes_one_retrieval(
    lookup: dict[str, Any],
) -> None:
    repair = _repair([lookup])
    assert _shape(repair) == [("t1", "retrieve", QUESTION, None)]
    assert repair.repairs == ["dropped_malformed:1", "empty_plan:1"]
    assert repair.notes == []


# --- test 10: the other repairs -------------------------------------------------------------------


def test_10_an_unknown_op_and_a_retrieval_with_a_blank_query_are_dropped() -> None:
    repair = _repair(
        [
            {"op": "search", "query": "documents", "category": "none"},
            _retrieve("   "),
            _retrieve("documents to send"),
            "not a task",
            {"op": "retrieve", "query": 7, "category": "none"},
        ]
    )
    assert _shape(repair) == [("t1", "retrieve", "documents to send", None)]
    assert repair.repairs == ["dropped_malformed:4"]


def test_10_a_repeated_query_lookup_or_check_is_dropped() -> None:
    repair = _repair(
        [
            _retrieve("Documents to send  for a child"),
            _lookup("certificate_copies"),
            _retrieve(" documents TO send for a child "),
            _lookup("certificate_copies"),
            _retrieve("how long it takes"),
            _check(),
            _check(),
        ]
    )
    assert _shape(repair) == [
        ("t1", "retrieve", "Documents to send  for a child", None),
        ("t2", LOOKUP, "", "certificate_copies"),
        ("t3", "retrieve", "how long it takes", None),
        ("t4", CHECK, "", None),
    ]
    assert repair.repairs == ["dropped_repeated:3"]


def test_10_a_check_without_a_record_is_dropped_with_a_note() -> None:
    repair = _repair([_retrieve("documents to send"), _check()], has_record=False)
    assert _shape(repair) == [("t1", "retrieve", "documents to send", None)]
    assert repair.repairs == ["dropped_check_without_record:1"]
    assert repair.notes == ["check_needs_record"]


def test_10_a_check_with_no_retrieval_before_it_gets_one_for_the_case() -> None:
    repair = _repair([_lookup("certificate_copies"), _check()], case="first adult passport, paper")
    assert _shape(repair) == [
        ("t1", LOOKUP, "", "certificate_copies"),
        ("t2", "retrieve", "documents needed for first adult passport, paper", None),
        ("t3", CHECK, "", None),
    ]
    assert repair.repairs == ["inserted_retrieval:1"]
    blank = _repair([_check()], case="   ")
    assert _shape(blank) == [
        ("t1", "retrieve", f"documents needed for {QUESTION}", None),
        ("t2", CHECK, "", None),
    ]
    assert blank.case == ""


def test_10_a_long_query_and_a_long_case_are_shortened_at_a_word_boundary() -> None:
    query = " ".join(["passport"] * 30)  # 269 characters
    case = " ".join(["application"] * 10)  # 119 characters
    repair = _repair([_retrieve(query)], case=case)
    shortened = repair.tasks[0]["query"]
    assert len(shortened) <= 200
    assert query.startswith(shortened)
    assert shortened.split() == ["passport"] * len(shortened.split())
    assert query[len(shortened)] == " "
    assert len(repair.case) <= 80 and case.startswith(repair.case)
    assert case[len(repair.case)] == " "
    assert repair.repairs == []


def test_10_shorten_cuts_at_a_word_boundary() -> None:
    assert shorten("a short text", 80) == "a short text"
    assert shorten("  padded text  ", 80) == "padded text"
    assert shorten("one two three", 7) == "one two"
    assert shorten("one two three", 8) == "one two"
    assert shorten("one two three", 6) == "one"
    assert shorten("abcdefghij", 4) == "abcd"
    assert shorten("", 5) == ""


def test_10_the_tasks_are_numbered_after_the_repairs() -> None:
    repair = _repair(
        [
            {"op": "search", "query": "x", "category": "none"},
            _retrieve("first"),
            _retrieve("FIRST"),
            _retrieve("second"),
        ]
    )
    assert [task["task_id"] for task in repair.tasks] == ["t1", "t2"]
    assert all(task["status"] == "open" and task["attempts"] == 0 for task in repair.tasks)
    assert repair.repairs == ["dropped_malformed:1", "dropped_repeated:1"]


# --- test 11: the cut to max_tasks ----------------------------------------------------------------


def test_11_five_retrievals_and_a_check_keep_the_first_three_and_the_check() -> None:
    tasks = [_retrieve(f"part {number}") for number in range(1, 6)] + [_check()]
    repair = _repair(tasks, max_tasks=4)
    assert _shape(repair) == [
        ("t1", "retrieve", "part 1", None),
        ("t2", "retrieve", "part 2", None),
        ("t3", "retrieve", "part 3", None),
        ("t4", CHECK, "", None),
    ]
    assert repair.repairs == ["cut_to_max_tasks:2"]
    assert repair.notes == []


def test_11_with_a_limit_of_one_the_check_goes_with_a_note() -> None:
    repair = _repair([_retrieve("documents to send"), _check()], max_tasks=1)
    assert _shape(repair) == [("t1", "retrieve", "documents to send", None)]
    assert repair.repairs == ["cut_to_max_tasks:1"]
    assert repair.notes == ["check_not_done"]


@pytest.mark.parametrize("max_tasks", [1, 2, 3, 4])
def test_11_an_inserted_retrieval_never_pushes_a_plan_over_the_limit(max_tasks: int) -> None:
    tasks = [_lookup("certificate_copies"), _lookup("urgent_passport"), _lookup(), _check()]
    repair = _repair(tasks, max_tasks=max_tasks)
    assert 1 <= len(repair.tasks) <= max_tasks
    assert "inserted_retrieval:1" in repair.repairs
    only_check = _repair([_check()], max_tasks=max_tasks)
    assert len(only_check.tasks) <= max_tasks


# --- test 12: the names of the repairs ------------------------------------------------------------


def test_12_the_plans_of_w2_and_w3_need_no_repair() -> None:
    w2 = repair_plan(
        W2_PLAN, question=QUESTION, has_record=False, max_tasks=4, categories=CATEGORIES
    )
    assert w2.repairs == [] and w2.notes == []
    assert [task["query"] for task in w2.tasks] == [task["query"] for task in W2_PLAN["tasks"]]
    assert w2.case == W2_PLAN["case"]
    w3 = repair_plan(
        W3_PLAN, question=QUESTION, has_record=True, max_tasks=4, categories=CATEGORIES
    )
    assert w3.repairs == [] and w3.notes == []
    assert [task["op"] for task in w3.tasks] == ["retrieve", "retrieve", CHECK]


def test_12_each_repair_is_named_once_with_its_count_in_the_order_of_the_steps() -> None:
    repair = _repair(
        [
            {"op": "search", "query": "x", "category": "none"},
            _retrieve("a"),
            _retrieve("A"),
            _retrieve("b"),
            _retrieve("c"),
            _retrieve("d"),
            _check(),
        ],
        has_record=False,
        max_tasks=2,
    )
    assert repair.repairs == [
        "dropped_malformed:1",
        "dropped_repeated:1",
        "dropped_check_without_record:1",
        "cut_to_max_tasks:2",
    ]
    assert repair.notes == ["check_needs_record"]
    assert [task["query"] for task in repair.tasks] == ["a", "b"]


def test_12_a_plan_with_no_task_becomes_one_retrieval_of_the_question() -> None:
    repair = _repair([])
    assert _shape(repair) == [("t1", "retrieve", QUESTION, None)]
    assert repair.repairs == ["empty_plan:1"]


# --- test 13: the limits that stop a run ----------------------------------------------------------


def _state(*tasks: dict[str, Any], **counters: int) -> dict[str, Any]:
    return {
        "tasks": list(tasks),
        "counters": dict.fromkeys(COUNTER_NAMES, 0) | counters,
        "limits": LIMITS.as_dict(),
    }


def test_13_a_fresh_run_reaches_no_limit() -> None:
    state = fresh_state(
        run_id="run-1", session_id=None, trace_id=None, question="q", record_id=None, limits=LIMITS
    )
    assert limits_reached(state) == []
    assert limits_reached(_state(new_task("t1", "retrieve", query="q"))) == []


def test_13_max_rounds_is_named_at_the_limit_while_a_task_is_open() -> None:
    done = new_task("t1", "retrieve", query="a") | {"status": "done"}
    open_one = new_task("t2", "retrieve", query="b")
    assert limits_reached(_state(done, open_one, rounds=6)) == ["max_rounds"]
    assert limits_reached(_state(done, open_one, rounds=5)) == []


def test_13_max_rounds_is_not_named_when_no_task_is_left() -> None:
    # Ruling: a limit that stops nothing is not named, so the answer says nothing is missing.
    done = new_task("t1", "retrieve", query="a") | {"status": "done"}
    assert limits_reached(_state(done, rounds=6)) == []


@pytest.mark.parametrize(
    ("task", "named"),
    [
        (new_task("t2", "retrieve", query="b"), True),
        (new_task("t2", CHECK), False),
        (new_task("t2", LOOKUP, category="certificate_copies"), False),
    ],
    ids=["retrieval", "check", "lookup"],
)
def test_13_max_model_calls_when_only_the_answers_call_is_left_and_the_task_needs_one(
    task: dict[str, Any], named: bool
) -> None:
    done = new_task("t1", "retrieve", query="a") | {"status": "done"}
    assert limits_reached(_state(done, task, model_calls=9)) == (
        ["max_model_calls"] if named else []
    )
    assert limits_reached(_state(done, task, model_calls=8)) == []


def test_13_max_model_calls_when_a_task_holds_the_call_limit_error() -> None:
    refused = new_task("t1", "retrieve", query="a") | {"status": "done", "error": CALL_LIMIT_ERROR}
    lookup = new_task("t2", LOOKUP, category="certificate_copies")
    assert limits_reached(_state(refused, lookup, model_calls=1)) == ["max_model_calls"]
    assert limits_reached(_state(refused, model_calls=1)) == ["max_model_calls"]
    assert CALL_LIMIT_ERROR == "the model call limit was reached"


@pytest.mark.parametrize(
    ("task", "named"),
    [
        (new_task("t2", LOOKUP, category="certificate_copies"), True),
        (new_task("t2", CHECK), True),
        (new_task("t2", "retrieve", query="b"), False),
    ],
    ids=["lookup", "check", "retrieval"],
)
def test_13_max_tool_calls_when_the_next_task_is_a_tool_task_at_the_limit(
    task: dict[str, Any], named: bool
) -> None:
    done = new_task("t1", LOOKUP, category="urgent_passport") | {"status": "done"}
    assert limits_reached(_state(done, task, tool_calls=4)) == (["max_tool_calls"] if named else [])
    assert limits_reached(_state(done, task, tool_calls=3)) == []


def test_13_several_limits_are_named_in_a_fixed_order() -> None:
    refused = new_task("t1", "retrieve", query="a") | {"status": "done", "error": CALL_LIMIT_ERROR}
    check = new_task("t2", CHECK)
    state = _state(refused, check, rounds=6, model_calls=1, tool_calls=4)
    assert limits_reached(state) == ["max_rounds", "max_model_calls", "max_tool_calls"]
