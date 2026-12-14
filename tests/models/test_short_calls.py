"""The short-call wrapper, its transport, the call budget and the schema check (plan 05-02, Task 2).

The wrapper runs over ``ScriptedTransport``; the real transport runs against the model server
look-alike and the stand-in of ``tests/models/conftest.py``, on 127.0.0.1.
"""

from __future__ import annotations

import json

import pytest

from call_helpers import ScriptedTransport
from govrag.guard import carries_stand_in_marker
from govrag.llm import calls as calls_module
from govrag.llm.calls import (
    CALL_ENTRY_KEYS,
    CALL_OUTCOMES,
    CALL_STEPS,
    FAILURES,
    CallBudget,
    CallOutcome,
    ChatTransport,
    ModelUnavailable,
    Reply,
    ShortCalls,
    json_schema_format,
    recorded_model,
    schema_problem,
)
from govrag.llm.cost import CostMeter

MODEL = "google/gemma-4-26b-a4b-it"  # the model that the recorded chat reply names
# What a local model server reports as the model: the path of its model file. Built from parts,
# so that no home path stands in this file.
MODEL_FILE = "/".join(["", "Users", "reviewer", ".docker", "models", "0f3a", "model.gguf"])
CONFIGURED = "govrag/gemma-4-26b-a4b-it:q4_k_m"  # the settings' default chat model
COST = 0.00008512
CHAT_PATH = "/v1/chat/completions"
SENTINEL = "SENTINEL-reply-text-0042"
PROMPT_SENTINEL = "SENTINEL-prompt-text-0017"

SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["simple", "several_parts"]},
        "keep": {"type": "array", "items": {"type": "integer"}},
        "reason": {"type": "string", "maxLength": 80},
    },
    "required": ["kind", "keep", "reason"],
    "additionalProperties": False,
}
FITTING = {"kind": "simple", "keep": [1, 3], "reason": "Passages 1 and 3 answer it."}
TASKS_SCHEMA = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["retrieve", "lookup_department"]},
                    "query": {"type": "string"},
                },
                "required": ["op", "query"],
                "additionalProperties": False,
            },
        },
        "done": {"type": "boolean"},
    },
    "required": ["tasks", "done"],
    "additionalProperties": False,
}


def _calls(replies, *, limit: int = 10, telemetry=None, model_name: str = MODEL):
    transport = ScriptedTransport(replies)
    budget = CallBudget(limit)
    calls = ShortCalls(
        transport=transport, budget=budget, model_name=model_name, telemetry=telemetry
    )
    return calls, transport, budget


def _ask_json(calls: ShortCalls, step: str = "intent", **kwargs) -> CallOutcome:
    return calls.ask_json(step, "PROMPT", name=step, schema=SCHEMA, max_tokens=100, **kwargs)


def _events(memory) -> list[dict]:
    return [
        {"body": record.body, "severity": record.severity_text, **dict(record.attributes)}
        for record in memory.finished_logs()
    ]


def _chat_bodies(fake) -> list[dict]:
    return [request["body"] for request in fake.requests_to(CHAT_PATH)]


def test_the_closed_sets_of_the_contract() -> None:
    assert CALL_STEPS == ("intent", "plan", "grade", "synthesise")
    assert FAILURES == ("limit", "cut", "not_json", "schema", "check", "empty")
    assert CALL_ENTRY_KEYS == ("step", "model", "provider", "outcome", "cost_usd")
    assert CALL_OUTCOMES == ("ok", "invalid", "failed")


# --- 1 to 3: the schema check --------------------------------------------------------------------

FAULTS = {
    "missing key": (SCHEMA, {"kind": "simple", "keep": []}, "reason: required but missing"),
    "extra key": (
        SCHEMA,
        {**FITTING, SENTINEL: SENTINEL},
        "top level: holds a key that the schema does not allow",
    ),
    "wrong type": (SCHEMA, {**FITTING, "reason": [SENTINEL]}, "reason: not a string"),
    "boolean for an integer": (SCHEMA, {**FITTING, "keep": [True]}, "keep[0]: not an integer"),
    "outside the enum": (
        SCHEMA,
        {**FITTING, "kind": SENTINEL},
        "kind: not one of the allowed values",
    ),
    "over maxLength": (
        SCHEMA,
        {**FITTING, "reason": SENTINEL * 4},
        "reason: longer than 80 characters",
    ),
    "inside an array item": (SCHEMA, {**FITTING, "keep": [1, SENTINEL]}, "keep[1]: not an integer"),
    "not an object": (SCHEMA, [SENTINEL], "top level: not an object"),
    "inside an object in an array": (
        TASKS_SCHEMA,
        {"tasks": [{"op": "retrieve", "query": "q"}, {"op": SENTINEL, "query": "q"}], "done": True},
        "tasks[1].op: not one of the allowed values",
    ),
    "extra key in an object in an array": (
        TASKS_SCHEMA,
        {"tasks": [{"op": "retrieve", "query": "q", SENTINEL: 1}], "done": False},
        "tasks[0]: holds a key that the schema does not allow",
    ),
    "integer for a boolean": (
        TASKS_SCHEMA,
        {"tasks": [], "done": 1},
        "done: not a boolean",
    ),
}


def test_a_fitting_object_has_no_problem() -> None:
    assert schema_problem(FITTING, SCHEMA) is None
    assert schema_problem({**FITTING, "keep": [], "reason": "x" * 80}, SCHEMA) is None
    fitting_tasks = {"tasks": [{"op": "lookup_department", "query": ""}], "done": False}
    assert schema_problem(fitting_tasks, TASKS_SCHEMA) is None


@pytest.mark.parametrize(("schema", "value", "reason"), FAULTS.values(), ids=FAULTS.keys())
def test_each_fault_is_named_by_its_key_and_rule_and_never_by_a_value(
    schema: dict, value: object, reason: str
) -> None:
    assert schema_problem(value, schema) == reason
    assert SENTINEL not in reason


UNSUPPORTED = {
    "minItems": {
        **SCHEMA,
        "properties": {
            **SCHEMA["properties"],
            "keep": {"type": "array", "items": {"type": "integer"}, "minItems": 1},
        },
    },
    "anyOf": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
    "pattern": {
        **SCHEMA,
        "properties": {**SCHEMA["properties"], "reason": {"type": "string", "pattern": "^a"}},
    },
    # Inside the items of an array that the value leaves empty: the whole schema is checked.
    "minimum": {
        **SCHEMA,
        "properties": {
            **SCHEMA["properties"],
            "keep": {"type": "array", "items": {"type": "integer", "minimum": 1}},
        },
    },
}


@pytest.mark.parametrize(("keyword", "schema"), UNSUPPORTED.items(), ids=UNSUPPORTED.keys())
def test_a_keyword_outside_the_supported_ones_raises(keyword: str, schema: dict) -> None:
    with pytest.raises(ValueError, match=keyword):
        schema_problem({**FITTING, "keep": []}, schema)


def test_a_list_of_types_is_refused_with_value_error() -> None:
    nullable = {
        **SCHEMA,
        "properties": {**SCHEMA["properties"], "reason": {"type": ["string", "null"]}},
    }
    with pytest.raises(ValueError, match="type"):
        schema_problem(FITTING, nullable)


def test_the_reply_format_is_a_strict_json_schema() -> None:
    assert json_schema_format("intent", SCHEMA) == {
        "type": "json_schema",
        "json_schema": {"name": "intent", "strict": True, "schema": SCHEMA},
    }


# --- 4: the budget --------------------------------------------------------------------------------


def test_the_budget_counts_each_call_and_refuses_one_too_many() -> None:
    budget = CallBudget(3)
    assert (budget.limit, budget.used, budget.left) == (3, 0, 3)
    budget.take()
    assert (budget.used, budget.left) == (1, 2)
    budget.take()
    budget.take()
    assert (budget.used, budget.left) == (3, 0)
    with pytest.raises(RuntimeError):
        budget.take()
    assert (budget.used, budget.left) == (3, 0)


# --- 5 to 10: ask_json ----------------------------------------------------------------------------


def test_a_fitting_reply_is_returned_parsed_and_checked() -> None:
    calls, transport, budget = _calls([FITTING])
    outcome = _ask_json(calls)
    assert outcome == CallOutcome(ok=True, value=FITTING, calls=1)
    assert (budget.used, budget.left) == (1, 9)
    assert transport.sent == [
        {
            "prompt": "PROMPT",
            "max_tokens": 100,
            "response_format": json_schema_format("intent", SCHEMA),
        }
    ]


def test_a_reply_that_is_not_json_is_asked_once_more() -> None:
    calls, transport, budget = _calls(["not json", FITTING])
    assert _ask_json(calls) == CallOutcome(ok=True, value=FITTING, calls=2)
    first, second = transport.sent
    assert first == second
    assert budget.used == 2


def _rejecting_check(value: object) -> str:
    return "the plan names no task"


FAILED_TWICE = {
    "text": ("not json at all", {}, "not_json", None),
    "array": ("[1, 2]", {}, "not_json", None),
    "two objects": ('{"a": 1} {"b": 2}', {}, "not_json", None),
    "outside the schema": (
        {"kind": "other", "keep": [], "reason": "r"},
        {},
        "schema",
        "kind: not one of the allowed values",
    ),
    "cut at the cap": (
        Reply(text=json.dumps(FITTING), finish_reason="length"),
        {},
        "cut",
        None,
    ),
    "refused by the check": (
        FITTING,
        {"check": _rejecting_check},
        "check",
        "the plan names no task",
    ),
}


@pytest.mark.parametrize(
    ("reply", "options", "failure", "problem"), FAILED_TWICE.values(), ids=FAILED_TWICE.keys()
)
def test_each_kind_of_failed_reply_gives_its_failure_after_two_calls(
    reply: object, options: dict, failure: str, problem: str | None
) -> None:
    calls, transport, budget = _calls([reply, reply])
    outcome = _ask_json(calls, **options)
    assert outcome == CallOutcome(ok=False, failure=failure, problem=problem, calls=2)
    assert len(transport.sent) == 2
    assert budget.used == 2


def test_the_check_gets_the_parsed_object_and_its_reason_is_kept() -> None:
    seen = []

    def check(value: object) -> str | None:
        seen.append(value)
        return None if len(seen) == 2 else "first reply refused"

    calls, _, _ = _calls([FITTING, {**FITTING, "keep": [2]}])
    outcome = _ask_json(calls, check=check)
    assert outcome == CallOutcome(ok=True, value={**FITTING, "keep": [2]}, calls=2)
    assert seen == [FITTING, {**FITTING, "keep": [2]}]


def test_one_call_is_kept_back_for_the_answer() -> None:
    calls, transport, budget = _calls([FITTING], limit=2)
    budget.take()
    assert _ask_json(calls) == CallOutcome(ok=False, failure="limit", calls=0)
    assert (transport.sent, budget.used, calls.call_log) == ([], 1, [])
    assert _ask_json(calls, reserve=0) == CallOutcome(ok=True, value=FITTING, calls=1)
    assert budget.left == 0


def test_the_repeat_obeys_the_reserve_too() -> None:
    calls, transport, budget = _calls(["not json", FITTING], limit=2)
    assert _ask_json(calls, reserve=1) == CallOutcome(ok=False, failure="not_json", calls=1)
    assert len(transport.sent) == 1
    assert budget.left == 1


def test_an_unknown_step_or_an_unchecked_schema_sends_nothing() -> None:
    calls, transport, budget = _calls([FITTING, "text"])
    with pytest.raises(ValueError, match="step"):
        calls.ask_json("answer", "PROMPT", name="answer", schema=SCHEMA, max_tokens=100)
    with pytest.raises(ValueError, match="step"):
        calls.ask_text("intent_follow_up", "PROMPT", max_tokens=100)
    with pytest.raises(ValueError, match="minItems"):
        calls.ask_json(
            "plan", "PROMPT", name="plan", schema=UNSUPPORTED["minItems"], max_tokens=100
        )
    assert (transport.sent, budget.used, calls.call_log) == ([], 0, [])


# --- 11 to 13: ask_text ---------------------------------------------------------------------------


def _ask_text(calls: ShortCalls, **kwargs) -> CallOutcome:
    return calls.ask_text("synthesise", "PROMPT", max_tokens=500, **kwargs)


def test_a_text_reply_is_returned_as_it_is() -> None:
    calls, transport, _ = _calls(["The answer [1].\n"])
    assert _ask_text(calls) == CallOutcome(ok=True, value="The answer [1].\n", calls=1)
    assert transport.sent == [{"prompt": "PROMPT", "max_tokens": 500, "response_format": None}]


def test_a_blank_text_twice_is_empty() -> None:
    calls, _, _ = _calls(["  ", "\n"])
    assert _ask_text(calls) == CallOutcome(ok=False, failure="empty", calls=2)


def test_a_text_refused_by_the_check_twice_gives_check() -> None:
    calls, _, _ = _calls(["one", "two"])
    outcome = _ask_text(calls, check=lambda text: "no marker of this run")
    assert outcome == CallOutcome(
        ok=False, failure="check", problem="no marker of this run", calls=2
    )


def test_a_blank_text_then_a_good_one_is_ok() -> None:
    calls, transport, _ = _calls(["", "The answer [1]."])
    assert _ask_text(calls) == CallOutcome(ok=True, value="The answer [1].", calls=2)
    assert transport.sent[0] == transport.sent[1]


def test_a_text_cut_at_its_cap_is_accepted_and_marked() -> None:
    calls, _, _ = _calls([Reply(text="The answer is cut", finish_reason="length")])
    outcome = _ask_text(calls)
    assert outcome == CallOutcome(ok=True, value="The answer is cut", calls=1, cut=True)


def test_ask_text_needs_one_call_left_and_no_more() -> None:
    calls, transport, budget = _calls(["The answer.", "unused"], limit=1)
    assert _ask_text(calls) == CallOutcome(ok=True, value="The answer.", calls=1)
    assert _ask_text(calls) == CallOutcome(ok=False, failure="limit", calls=0)
    assert (len(transport.sent), budget.left) == (1, 0)


def test_a_blank_answer_with_no_call_left_is_not_repeated() -> None:
    calls, transport, _ = _calls(["", "unused"], limit=1)
    assert _ask_text(calls) == CallOutcome(ok=False, failure="empty", calls=1)
    assert len(transport.sent) == 1


# --- 14 and 15: errors that end the run -----------------------------------------------------------


@pytest.mark.parametrize("kind", ["json", "text"])
def test_a_model_unavailable_is_raised_again_counted_and_recorded(otel_memory, kind: str) -> None:
    error = ModelUnavailable("OpenAITimeoutError")
    calls, _, budget = _calls([error], telemetry=otel_memory.telemetry)
    with pytest.raises(ModelUnavailable) as excinfo:
        _ask_json(calls, step="grade") if kind == "json" else _ask_text(calls)
    assert excinfo.value is error
    assert excinfo.value.error_type == "OpenAITimeoutError"
    assert budget.used == 1
    (event,) = _events(otel_memory)
    assert event.pop("duration_ms") >= 0
    assert event == {
        "body": "model.call",
        "severity": "WARN",
        "step": "grade" if kind == "json" else "synthesise",
        "model": MODEL,
        "outcome": "failed",
        "error_type": "OpenAITimeoutError",
    }


def test_another_exception_of_the_transport_leaves_as_it_is_and_is_counted(otel_memory) -> None:
    error = KeyError("a programming error")
    calls, _, budget = _calls([error], telemetry=otel_memory.telemetry)
    with pytest.raises(KeyError) as excinfo:
        _ask_json(calls)
    assert excinfo.value is error
    assert budget.used == 1
    assert calls.call_log == []
    assert otel_memory.finished_logs() == []


# --- 16 to 18: telemetry --------------------------------------------------------------------------


def test_each_call_sends_one_model_call_event(otel_memory) -> None:
    replies = [
        Reply(text=json.dumps(FITTING), finish_reason="stop", model=MODEL, provider="DeepInfra"),
        Reply(text="not json", finish_reason="stop", cost=0.00002),
        Reply(
            text=json.dumps(FITTING),
            finish_reason="stop",
            model="a model name with spaces",
            provider="Deep Infra!",
            cost=0.00003,
        ),
    ]
    calls, _, _ = _calls(replies, telemetry=otel_memory.telemetry, model_name="configured/model")
    assert _ask_json(calls, step="intent").ok
    assert _ask_json(calls, step="plan").calls == 2
    events = _events(otel_memory)
    assert [event.pop("duration_ms") >= 0 for event in events] == [True] * 3
    assert events == [
        {
            "body": "model.call",
            "severity": "INFO",
            "step": "intent",
            "model": MODEL,
            "provider": "DeepInfra",
            "outcome": "ok",
        },
        {
            "body": "model.call",
            "severity": "WARN",
            "step": "plan",
            "model": "configured/model",
            "outcome": "invalid",
            "cost_usd": 0.00002,
        },
        {
            "body": "model.call",
            "severity": "INFO",
            "step": "plan",
            "model": "unlisted",
            "provider": "unlisted",
            "outcome": "ok",
            "cost_usd": 0.00003,
        },
    ]


def test_no_event_and_no_problem_holds_the_prompt_or_the_reply(otel_memory) -> None:
    replies = [
        {"kind": "simple", "keep": [], "reason": SENTINEL},
        f"not json {SENTINEL}",
        {**FITTING, SENTINEL: SENTINEL},
        f"The answer {SENTINEL}",
        ModelUnavailable("OpenAITimeoutError"),
    ]
    calls, _, _ = _calls(replies, telemetry=otel_memory.telemetry)
    prompt = f"Question: {PROMPT_SENTINEL}"
    kept = calls.ask_json("intent", prompt, name="intent", schema=SCHEMA, max_tokens=100)
    refused = calls.ask_json("plan", prompt, name="plan", schema=SCHEMA, max_tokens=100)
    answered = calls.ask_text("synthesise", prompt, max_tokens=500)
    with pytest.raises(ModelUnavailable) as excinfo:
        calls.ask_text("synthesise", prompt, max_tokens=500)
    assert kept.ok and answered.ok
    assert (refused.failure, refused.problem) == (
        "schema",
        "top level: holds a key that the schema does not allow",
    )
    exported = otel_memory.exported_text()
    assert "model.call" in exported
    for sentinel in (SENTINEL, PROMPT_SENTINEL):
        assert sentinel not in exported
        assert sentinel not in str(refused)
        assert sentinel not in str(excinfo.value) + repr(excinfo.value)


def test_stand_in_turns_true_with_the_first_marked_reply() -> None:
    marked = Reply(text=json.dumps(FITTING), model="govrag-dummy", stand_in=True)
    calls, _, _ = _calls([FITTING, marked, FITTING])
    assert calls.stand_in is False
    _ask_json(calls)
    assert calls.stand_in is False
    _ask_json(calls)
    assert calls.stand_in is True
    _ask_json(calls)
    assert calls.stand_in is True


# --- 19 to 25: the real transport -----------------------------------------------------------------

GRADE_LIKE = {
    "type": "object",
    "properties": {
        "decision": {"type": "array", "items": {"type": "integer"}},
        "reason": {"type": "string", "maxLength": 80},
    },
    "required": ["decision", "reason"],
    "additionalProperties": False,
}
GRADE_FORMAT = json_schema_format("grade", GRADE_LIKE)


def test_the_transport_sends_a_json_call_and_reads_the_reply(fake_server, server_settings) -> None:
    meter = CostMeter()
    reply = ChatTransport(server_settings, meter=meter).send(
        "PROMPT", max_tokens=100, response_format=GRADE_FORMAT
    )
    (body,) = _chat_bodies(fake_server)
    assert body["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert body["response_format"] == GRADE_FORMAT
    assert (body["max_tokens"], body["seed"]) == (100, 42)
    # Nothing that only a hosted service understands is sent.
    assert "provider" not in body
    content = fake_server.chat_reply["choices"][0]["message"]["content"]
    assert (reply.text, reply.finish_reason, reply.model, reply.provider, reply.stand_in) == (
        content,
        "stop",
        MODEL,
        "DeepInfra",
        False,
    )
    assert reply.cost == pytest.approx(COST)
    assert schema_problem(json.loads(reply.text), GRADE_LIKE) is None
    assert (meter.calls, meter.total_cost) == (1, pytest.approx(COST))


def test_a_text_call_sends_no_reply_format(fake_server, server_settings) -> None:
    reply = ChatTransport(server_settings, meter=CostMeter()).send(
        "PROMPT", max_tokens=500, response_format=None
    )
    (body,) = _chat_bodies(fake_server)
    assert "response_format" not in body
    assert (body["max_tokens"], body["seed"]) == (500, 42)
    assert (reply.provider, reply.finish_reason) == ("DeepInfra", "stop")


def test_one_model_is_built_per_cap(fake_server, server_settings, monkeypatch) -> None:
    built: list[int | None] = []
    real = calls_module.build_chat_model

    def counting(settings, **kwargs):
        built.append(kwargs.get("max_tokens"))
        return real(settings, **kwargs)

    monkeypatch.setattr(calls_module, "build_chat_model", counting)
    transport = ChatTransport(server_settings, meter=CostMeter())
    transport.send("a", max_tokens=100, response_format=None)
    transport.send("b", max_tokens=100, response_format=GRADE_FORMAT)
    transport.send("c", max_tokens=300, response_format=None)
    assert built == [100, 300]
    assert [body["max_tokens"] for body in _chat_bodies(fake_server)] == [100, 100, 300]


@pytest.mark.parametrize(
    ("finish_reason", "kept_text"), [("length", True), ("content_filter", False)]
)
def test_a_json_reply_the_client_raises_for_is_returned_and_metered_once(
    fake_server, server_settings, finish_reason: str, kept_text: bool
) -> None:
    cut = '{"decision": [3], "reason": "Passage 3 spec'
    choice = fake_server.chat_reply["choices"][0]
    choice["finish_reason"] = finish_reason
    choice["message"]["content"] = cut
    meter = CostMeter()
    reply = ChatTransport(server_settings, meter=meter).send(
        "PROMPT", max_tokens=16, response_format=GRADE_FORMAT
    )
    assert reply.finish_reason == finish_reason
    assert reply.text == (cut if kept_text else "")
    assert (reply.model, reply.provider, reply.stand_in) == (MODEL, "DeepInfra", False)
    assert reply.cost == pytest.approx(COST)
    # The client raised, so its cost callback did not run: the transport counted the call once.
    assert (meter.calls, meter.calls_without_cost) == (1, 0)
    assert meter.total_cost == pytest.approx(COST)


@pytest.mark.parametrize("finish_reason", ["stop", "length", "content_filter"])
def test_a_reply_that_names_a_model_file_is_read_as_the_configured_model(
    fake_server, server_settings, finish_reason: str
) -> None:
    # A reply that ends normally, and the two that the client raises for, are read in two places.
    fake_server.chat_reply["model"] = MODEL_FILE
    fake_server.chat_reply["choices"][0]["finish_reason"] = finish_reason
    reply = ChatTransport(server_settings, meter=CostMeter()).send(
        "PROMPT", max_tokens=16, response_format=GRADE_FORMAT
    )
    assert reply.finish_reason == finish_reason
    assert (reply.model, reply.provider, reply.stand_in) == (CONFIGURED, "DeepInfra", False)


@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_a_model_file_with_the_stand_in_marker_is_kept_and_the_reply_is_marked(
    fake_server, server_settings, finish_reason: str
) -> None:
    # The test profile lets a stand-in's reply through. The decision about it is taken on the
    # name as the reply reported it: a path that carries the marker is not replaced.
    marked = "/".join(["", "models", "govrag-dummy", "model.gguf"])
    fake_server.chat_reply["model"] = marked
    fake_server.chat_reply["choices"][0]["finish_reason"] = finish_reason
    reply = ChatTransport(server_settings, meter=CostMeter()).send(
        "PROMPT", max_tokens=16, response_format=GRADE_FORMAT
    )
    assert (reply.model, reply.stand_in) == (marked, True)


def test_a_text_reply_cut_at_its_cap_is_metered_once(fake_server, server_settings) -> None:
    fake_server.chat_reply["choices"][0]["finish_reason"] = "length"
    meter = CostMeter()
    reply = ChatTransport(server_settings, meter=meter).send(
        "PROMPT", max_tokens=16, response_format=None
    )
    assert reply.finish_reason == "length"
    assert (meter.calls, meter.total_cost) == (1, pytest.approx(COST))


def _unavailable(settings, response_format=GRADE_FORMAT) -> ModelUnavailable:
    with pytest.raises(ModelUnavailable) as excinfo:
        ChatTransport(settings, meter=CostMeter()).send(
            "PROMPT", max_tokens=100, response_format=response_format
        )
    error = excinfo.value
    # Nothing of the client's error is chained: it can hold a request, headers or a message.
    assert (error.__cause__, error.__context__) == (None, None)
    return error


def test_three_server_errors_end_the_run(fake_server, server_settings) -> None:
    fake_server.fail_next("chat", [500, 500, 500])
    assert _unavailable(server_settings).error_type == "OpenAIAPIError"
    # The client's own two retries, then the end.
    assert len(_chat_bodies(fake_server)) == 3


def test_a_closed_port_ends_the_run(server_settings, reload_settings, free_port) -> None:
    settings = reload_settings(GOVRAG_CHAT_BASE_URL=f"http://127.0.0.1:{free_port()}/v1")
    assert _unavailable(settings).error_type == "OpenAIConnectionError"


@pytest.mark.parametrize("response_format", [GRADE_FORMAT, None], ids=["json", "text"])
def test_a_refused_key_ends_the_run_and_shows_no_key(
    fake_server, server_settings, sentinel_key, response_format
) -> None:
    fake_server.fail_next("chat", [401])
    error = _unavailable(server_settings, response_format)
    assert error.error_type == "OpenAIAuthenticationError"
    for part in (sentinel_key, "SENTINEL", "0001"):
        assert part not in str(error) and part not in repr(error)


def test_the_stand_in_ends_a_dev_run(stand_in_url, reload_settings) -> None:
    settings = reload_settings(
        GOVRAG_PROFILE="dev",
        GOVRAG_CHAT_BACKEND="openai-compatible",
        GOVRAG_CHAT_BASE_URL=f"{stand_in_url}/v1",
    )
    assert _unavailable(settings, None).error_type == "StandInError"


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
def test_a_marked_reply_the_client_raised_for_ends_a_dev_run(
    fake_server, reload_settings, finish_reason: str
) -> None:
    # T-05-12: the origin check runs on a reply the client raised for, too. The settings are
    # built here, in the dev profile, where a stand-in's reply stops the run.
    settings = reload_settings(
        GOVRAG_PROFILE="dev",
        GOVRAG_CHAT_BACKEND="openai-compatible",
        GOVRAG_CHAT_BASE_URL=fake_server.base_url,
    )
    fake_server.chat_reply["model"] = "govrag-dummy"
    fake_server.chat_reply["choices"][0]["finish_reason"] = finish_reason
    meter = CostMeter()
    with pytest.raises(ModelUnavailable) as excinfo:
        ChatTransport(settings, meter=meter).send(
            "PROMPT", max_tokens=16, response_format=GRADE_FORMAT
        )
    assert excinfo.value.error_type == "StandInError"
    assert (excinfo.value.__cause__, excinfo.value.__context__) == (None, None)
    # As on the normal path, a refused reply reaches no meter.
    assert meter.calls == 0


def test_the_stand_in_answers_in_the_test_profile(stand_in_url, reload_settings) -> None:
    settings = reload_settings(
        GOVRAG_PROFILE="test",
        GOVRAG_CHAT_BACKEND="stand-in",
        GOVRAG_CHAT_BASE_URL=f"{stand_in_url}/v1",
    )
    meter = CostMeter()
    reply = ChatTransport(settings, meter=meter).send(
        "PROMPT", max_tokens=100, response_format=None
    )
    assert (reply.stand_in, reply.model, reply.cost) == (True, "govrag-dummy", None)
    assert (meter.calls, meter.calls_without_cost) == (1, 1)


def test_the_recorded_model(server_settings, reload_settings) -> None:
    assert recorded_model(server_settings) == CONFIGURED
    other = reload_settings(GOVRAG_CHAT_BACKEND="openai-compatible", GOVRAG_CHAT_MODEL="m/x")
    assert recorded_model(other) == "m/x"
    stand_in = reload_settings(GOVRAG_CHAT_BACKEND="stand-in")
    assert recorded_model(stand_in) == "govrag-dummy"


# --- 26: the scripted transport -------------------------------------------------------------------


def test_the_scripted_transport_plays_its_script() -> None:
    error = ModelUnavailable("OpenAITimeoutError")
    as_is = Reply(text="as it is", model="m", provider="p", cost=0.1)
    transport = ScriptedTransport([{"a": [1]}, "plain text", as_is, error])
    first = transport.send("p1", max_tokens=1, response_format=GRADE_FORMAT)
    assert (json.loads(first.text), first.finish_reason) == ({"a": [1]}, "stop")
    assert transport.send("p2", max_tokens=2, response_format=None).text == "plain text"
    assert transport.send("p3", max_tokens=3, response_format=None) is as_is
    with pytest.raises(ModelUnavailable) as excinfo:
        transport.send("p4", max_tokens=4, response_format=None)
    assert excinfo.value is error
    with pytest.raises(AssertionError, match="no reply for call 5"):
        transport.send("p5", max_tokens=5, response_format=None)
    assert [sent["prompt"] for sent in transport.sent] == ["p1", "p2", "p3", "p4", "p5"]
    assert transport.sent[0] == {"prompt": "p1", "max_tokens": 1, "response_format": GRADE_FORMAT}


# --- 27 to 29: the call log (S5-03) ---------------------------------------------------------------


def _entry(step: str, outcome: str, model=MODEL, provider="DeepInfra", cost=None) -> dict:
    return {
        "step": step,
        "model": model,
        "provider": provider,
        "outcome": outcome,
        "cost_usd": cost,
    }


def test_the_call_log_holds_one_entry_per_call_in_order() -> None:
    replies = [
        Reply(text=json.dumps(FITTING), model=MODEL, provider="DeepInfra", cost=0.00001),
        Reply(text="not json", model=MODEL, provider="DeepInfra", cost=0.00002),
        Reply(text=json.dumps(FITTING), model=MODEL, provider="Other", cost=0.00003),
        Reply(text="The answer [1].", model="other/model", provider="DeepInfra", cost=0.00004),
    ]
    calls, _, _ = _calls(replies)
    _ask_json(calls, step="intent")
    _ask_json(calls, step="grade")
    _ask_text(calls)
    log = calls.call_log
    assert log == [
        _entry("intent", "ok", cost=0.00001),
        _entry("grade", "invalid", cost=0.00002),
        _entry("grade", "ok", provider="Other", cost=0.00003),
        _entry("synthesise", "ok", model="other/model", cost=0.00004),
    ]
    assert [tuple(entry) for entry in log] == [CALL_ENTRY_KEYS] * 4


def test_the_call_log_keeps_the_names_as_they_came(otel_memory) -> None:
    replies = [
        Reply(text=json.dumps(FITTING)),
        Reply(text=json.dumps(FITTING), finish_reason="length", model=MODEL, cost=0.00005),
        Reply(text=json.dumps(FITTING), model="a model name with spaces", provider="Deep Infra!"),
    ]
    calls, _, _ = _calls(replies, telemetry=otel_memory.telemetry)
    _ask_json(calls, step="intent")
    assert _ask_json(calls, step="plan", reserve=8).failure == "cut"
    _ask_json(calls, step="grade")
    assert calls.call_log == [
        _entry("intent", "ok", model=None, provider=None),
        _entry("plan", "invalid", provider=None, cost=0.00005),
        _entry("grade", "ok", model="a model name with spaces", provider="Deep Infra!"),
    ]
    assert [event["model"] for event in _events(otel_memory)] == [MODEL, MODEL, "unlisted"]


def test_a_reply_that_names_a_model_file_reaches_the_log_and_the_event_as_the_configured_model(
    fake_server, server_settings, otel_memory
) -> None:
    # The path of a local model file is a home path: it must not reach the run record's calls,
    # the model.call event or anything else that leaves the process.
    fake_server.chat_reply["model"] = MODEL_FILE
    calls = ShortCalls(
        transport=ChatTransport(server_settings, meter=CostMeter()),
        budget=CallBudget(10),
        model_name=recorded_model(server_settings),
        telemetry=otel_memory.telemetry,
    )
    outcome = calls.ask_json("grade", "PROMPT", name="grade", schema=GRADE_LIKE, max_tokens=100)
    assert outcome.ok
    assert calls.call_log == [_entry("grade", "ok", model=CONFIGURED, cost=pytest.approx(COST))]
    (event,) = _events(otel_memory)
    assert (event["body"], event["step"], event["model"]) == ("model.call", "grade", CONFIGURED)
    assert MODEL_FILE not in json.dumps(calls.call_log) + otel_memory.exported_text()


def test_a_failed_call_leaves_its_entry_and_the_log_is_a_copy() -> None:
    marked = Reply(text=json.dumps(FITTING), model="govrag-dummy", stand_in=True)
    calls, _, _ = _calls([marked, ModelUnavailable("OpenAIAPIError")])
    _ask_json(calls, step="intent")
    with pytest.raises(ModelUnavailable):
        _ask_json(calls, step="grade")
    expected = [
        _entry("intent", "ok", model="govrag-dummy", provider=None),
        _entry("grade", "failed", model=None, provider=None),
    ]
    log = calls.call_log
    assert log == expected
    assert carries_stand_in_marker(log)
    log.append(_entry("plan", "ok"))
    log[0]["model"] = MODEL
    assert calls.call_log == expected
