"""The run reports its steps to the mock doctoral runtime (plan 06-04; D6-10).

Default suite. The runs are the walk-throughs of ``tests/agent_helpers.py`` through
``scripted_runner(..., reporter=...)``; the runtime is the real mock in a thread (``reporting``),
which counts the reports it gets. A list of each test keeps every call of ``on_step`` and
``on_simulated`` in order.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from agent_helpers import (
    CHECK_ITEM,
    EX3,
    EX5,
    W4_ANSWER,
    WALKTHROUGHS,
    intent_reply,
    lookup_item,
    plan_reply,
    reporting,
    retrieve_item,
    run_walkthrough,
    scripted_runner,
)
from govrag.agent.requirements import RequirementsTable
from govrag.agent.runner import RunRequest
from govrag.agent.state import NODES
from govrag.doctoral import KIND_OF_NODE, STEPS, StepReporter, incident_for

Calls = list[tuple[str, str]]


def _hooks(calls: Calls) -> dict[str, Any]:
    return {
        "on_step": lambda step: calls.append(("step", step["node"])),
        "on_simulated": lambda incident: calls.append(("simulated", incident["step"])),
    }


def _walk(name: str, reporter: Any = None, **options: Any) -> tuple[dict[str, Any], Calls]:
    """The walk-through's run and its calls of the two callbacks, in order."""
    calls: Calls = []
    walk = WALKTHROUGHS[name]
    runner = scripted_runner(walk.replies, reporter=reporter, **options)
    return run_walkthrough(runner, walk, **_hooks(calls)), calls


def _simulated(calls: Calls) -> list[str]:
    return [kind for what, kind in calls if what == "simulated"]


def test_the_reported_nodes_are_nodes_of_the_workflow() -> None:
    # A renamed node would otherwise end the reports without a test noticing.
    assert set(KIND_OF_NODE) <= set(NODES)
    assert set(KIND_OF_NODE.values()) == set(STEPS)


def test_w1_reports_route_retrieve_and_generate_each_right_after_its_step() -> None:
    with reporting() as (reporter, mock):
        record, calls = _walk("W1", reporter)
    assert calls == [
        ("step", "validate"),
        ("step", "analyse_intent"),
        ("simulated", "route"),
        ("step", "rag"),
        ("simulated", "retrieve"),
        ("step", "verify"),
        ("step", "synthesise"),
        ("simulated", "generate"),
    ]
    run_id = record["run_id"]
    assert record["simulated_events"] == [
        incident_for(run_id, kind) for kind in ("route", "retrieve", "generate")
    ]
    assert record["simulated_runtime"] == "reported"
    assert mock.reports == 3


def test_w3_reports_the_tool_once_after_its_step_and_retrieve_once_for_two_retrievals() -> None:
    with reporting() as (reporter, mock):
        record, calls = _walk("W3", reporter)
    assert _simulated(calls) == ["route", "retrieve", "tool", "generate"]
    assert calls[calls.index(("step", "execute_task")) + 1] == ("simulated", "tool")
    assert [event["step"] for event in record["simulated_events"]] == list(STEPS)
    assert mock.reports == 4


def test_a_run_without_a_reporter_and_a_run_that_ends_in_validate_report_nothing() -> None:
    with reporting() as (reporter, mock):
        plain, plain_calls = _walk("W1")
        invalid, _ = _walk("W0", reporter)
    assert (plain["simulated_events"], plain["simulated_runtime"]) == ([], "off")
    assert _simulated(plain_calls) == []
    assert (invalid["simulated_events"], invalid["simulated_runtime"]) == ([], "reported")
    assert mock.reports == 0


def test_a_tool_step_that_ran_no_tool_is_not_reported_and_the_next_one_is() -> None:
    # W-04-1: a check of a case that the requirements table has no rows for is refused (no tool
    # ran), and the lookup then runs one.
    plan = plan_reply(
        "nothing found, a check, a lookup",
        retrieve_item(EX5),
        CHECK_ITEM,
        lookup_item("certificate_copies"),
    )
    replies = (intent_reply("simple", "tool"), plan, W4_ANSWER)
    calls: Calls = []
    with reporting() as (reporter, _):
        record = scripted_runner(
            replies, reporter=reporter, requirements=RequirementsTable(rows=())
        ).run(RunRequest(EX3, record_id="R-01"), thread_id=uuid.uuid4().hex, **_hooks(calls))
    steps = [step for step in record["steps"] if step["node"] == "execute_task"]
    assert [step["outcome"] for step in steps] == ["refused", "ok"]
    first, second = (n for n, call in enumerate(calls) if call == ("step", "execute_task"))
    assert calls[first + 1] != ("simulated", "tool")
    assert calls[second + 1] == ("simulated", "tool")


def test_a_runtime_that_does_not_answer_changes_nothing_but_the_runtime_word(
    otel_memory, free_port
) -> None:
    reporter = StepReporter(free_port())  # nothing listens there
    try:
        down, calls = _walk("W1", reporter, telemetry=otel_memory.telemetry)
    finally:
        reporter.close()
    plain, _ = _walk("W1")

    def comparable(record: dict[str, Any]) -> dict[str, Any]:
        ignored = ("run_id", "trace_id", "simulated_events", "simulated_runtime", "steps")
        kept = {key: value for key, value in record.items() if key not in ignored}
        kept["steps"] = [
            {key: value for key, value in step.items() if key not in ("started_ms", "duration_ms")}
            for step in record["steps"]
        ]
        return kept

    assert comparable(down) == comparable(plain)
    assert (down["simulated_events"], down["simulated_runtime"]) == ([], "unreachable")
    assert _simulated(calls) == []
    # One warning, with an id and two closed words, and no text of the run.
    (warning,) = [r for r in otel_memory.finished_logs() if r.body == "doctoral.report_failed"]
    assert warning.severity_text == "WARN"
    assert dict(warning.attributes) == {
        "run_id": down["run_id"],
        "step": "route",
        "outcome": "unreachable",
    }


class _StandInReports:
    """Reports whose every incident has the given outcome."""

    status = "reported"
    failure = None

    def __init__(self, run_id: str, outcome: str) -> None:
        self._run_id, self._outcome = run_id, outcome
        self.events: list[dict[str, Any]] = []

    def report(self, node: str, headers: Any) -> dict[str, Any] | None:
        kind = KIND_OF_NODE.get(node)
        if kind is None:
            return None
        incident = {**incident_for(self._run_id, kind), "outcome": self._outcome}
        self.events.append(incident)
        return dict(incident)

    def take_failure(self) -> None:
        return None


class _StandInReporter:
    def __init__(self, outcome: str) -> None:
        self._outcome = outcome

    def for_run(self, run_id: str) -> _StandInReports:
        return _StandInReports(run_id, self._outcome)


@pytest.mark.parametrize("outcome", ["blocked", "redacted"])
def test_a_simulated_outcome_changes_nothing_of_the_run(outcome: str) -> None:
    # T-06-30: the runner reads nothing of an incident.
    plain, _ = _walk("W1")
    reported, calls = _walk("W1", _StandInReporter(outcome))
    assert _simulated(calls) == ["route", "retrieve", "generate"]
    for key in ("outcome", "answer", "citations", "route", "counters"):
        assert reported[key] == plain[key], key
    assert {event["outcome"] for event in reported["simulated_events"]} == {outcome}


def test_the_runtime_s_spans_join_the_run_s_trace(otel_memory) -> None:
    with reporting(otel_memory.telemetry) as (reporter, _):
        record, _ = _walk("W1", reporter, telemetry=otel_memory.telemetry)
        spans = otel_memory.finished_spans()
    incidents = [span for span in spans if span.name == "doctoral.incident"]
    assert len(incidents) == 3
    assert {f"{span.context.trace_id:032x}" for span in incidents} == {record["trace_id"]}
