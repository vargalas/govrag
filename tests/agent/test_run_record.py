"""The run record of D5-18 (plan 05-05, Task 2, tests 1 to 8).

Default suite. Each state is the merged updates of a run of the real main graph over the nodes of
plan 05-04, merged as the runner merges them, with the walk-through scripts, the stub retrieval
and the invented passages of tests/agent/test_agent_nodes.py. So no test opens a connection, and
the log and the short calls are the run's own.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from test_agent_nodes import (
    CAPS,
    EX1,
    LIMITS,
    RECORDS,
    REQUIREMENTS,
    RUN_ID,
    SESSION,
    TABLE,
    TOOLS,
    W1,
    W3,
    W5,
    StubRetrieve,
    intent_reply,
    request,
)

from call_helpers import ScriptedTransport
from govrag.agent.graph import build_agent_graph
from govrag.agent.nodes import AgentNodes
from govrag.agent.runrecord import RECORD_KEYS, RUNTIME_WORDS, build_record
from govrag.agent.state import BackendUnavailable, RunLog
from govrag.corpus.sources import ATTRIBUTION
from govrag.doctoral import SIMULATED_RUNTIME
from govrag.guard import StandInError, refuse_stand_in_output
from govrag.llm.calls import CALL_ENTRY_KEYS, CallBudget, ModelUnavailable, ShortCalls
from govrag.llm.cost import CostMeter

# The keys of D5-18 with this plan's additions, in the plan's order.
EXPECTED_KEYS = (
    "run_id",
    "session_id",
    "trace_id",
    "outcome",
    "route",
    "record_id",
    "standalone_question",
    "steps",
    "calls",
    "embeddings_reported",
    "plan",
    "tasks",
    "verification",
    "retrieved",
    "citations",
    "answer",
    "counters",
    "limits",
    "errors",
    "cost_usd",
    "calls_without_cost",
    "stand_in",
    "attribution",
    "simulated_events",
    "simulated_runtime",
)
NO_EMBEDDINGS: dict[str, Any] = {"pairs": [], "last_provider": None}


@dataclass
class Run:
    state: dict[str, Any]
    log: RunLog
    calls: ShortCalls
    failure: tuple[str, str] | None


def _run(replies: list[object], outputs: list[object], start: dict[str, Any]) -> Run:
    """One run of the main graph: each node's update merged into one dict without ``messages``,
    and the failure, as the runner takes them."""
    budget = CallBudget(LIMITS.max_model_calls)
    calls = ShortCalls(
        transport=ScriptedTransport(list(replies)), budget=budget, model_name="scripted-model"
    )
    log = RunLog(budget=budget, run_id=RUN_ID)
    nodes = AgentNodes(
        calls=calls,
        tools=TOOLS,
        records=RECORDS,
        table=TABLE,
        requirements=REQUIREMENTS,
        retrieve=StubRetrieve(list(outputs)),
        limits=LIMITS,
        caps=CAPS,
        log=log,
    )
    merged: dict[str, Any] = {}
    failure = None
    try:
        for update in build_agent_graph(nodes, checkpointer=None).stream(
            start, stream_mode="updates"
        ):
            for changes in update.values():
                merged.update({key: value for key, value in changes.items() if key != "messages"})
    except ModelUnavailable as error:
        failure = ("model_unavailable", error.error_type)
    except BackendUnavailable as error:
        failure = ("backend_unavailable", error.error_type)
    return Run(merged, log, calls, failure)


def _record(run: Run, **changes: Any) -> dict[str, Any]:
    """``build_record`` for the run: no cost, not a stand-in, its own calls, no embedding."""
    arguments: dict[str, Any] = {
        "log": run.log,
        "meter": CostMeter(),
        "stand_in": False,
        "calls": run.calls.call_log,
        "embeddings": NO_EMBEDDINGS,
        "failure": run.failure,
    }
    return build_record(run.state, **{**arguments, **changes})


def _messages_in(value: object) -> list[BaseMessage]:
    """Every message object anywhere in ``value``."""
    found: list[BaseMessage] = []
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, BaseMessage):
            found.append(item)
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list | tuple | set):
            pending.extend(item)
    return found


def test_1_a_finished_w1_run_gives_exactly_the_record_keys_in_order() -> None:
    assert RECORD_KEYS == EXPECTED_KEYS
    assert len(RECORD_KEYS) == len(set(RECORD_KEYS)) == 25
    assert RECORD_KEYS.index("calls") == RECORD_KEYS.index("steps") + 1
    assert RECORD_KEYS.index("embeddings_reported") == RECORD_KEYS.index("calls") + 1
    run = _run(W1.replies, W1.outputs, W1.start)
    assert run.failure is None
    record = _record(run)
    assert tuple(record) == RECORD_KEYS
    assert json.loads(json.dumps(record)) == record
    assert (record["run_id"], record["route"], record["outcome"]) == (RUN_ID, "simple", "answered")
    assert (record["session_id"], record["trace_id"], record["record_id"]) == (None, None, None)
    assert record["standalone_question"] == EX1
    assert [step["node"] for step in record["steps"]] == W1.nodes
    assert [entry["step"] for entry in record["calls"]] == ["intent", "grade", "synthesise"]
    assert record["answer"].startswith("Send your old passport [1].")
    assert [item["marker"] for item in record["citations"]] == ["[1]", "[2]"]
    assert record["verification"] == {
        "tasks": [{"task_id": "t1", "verdict": "supported"}],
        "limits_reached": [],
    }
    assert (record["plan"], record["errors"]) == (None, [])
    assert record["limits"] == LIMITS.as_dict()


def test_2_the_steps_and_the_counters_are_the_logs_not_the_states() -> None:
    run = _run(W1.replies, W1.outputs, W1.start)
    older = {
        **run.state,
        "steps": copy.deepcopy(run.state["steps"][:2]),
        "counters": dict.fromkeys(run.state["counters"], 0),
    }
    record = _record(Run(older, run.log, run.calls, None))
    assert record["steps"] == run.log.steps
    assert [step["node"] for step in record["steps"]] == W1.nodes
    assert record["counters"] == run.log.counters()
    assert record["counters"] == {
        "model_calls": 3,
        "tool_calls": 0,
        "rounds": 1,
        "nothing_relevant": 0,
        "citations_removed": 0,
    }
    # The record holds copies: changing it changes nothing of the log.
    record["steps"][0]["detail"]["changed"] = True
    assert "changed" not in run.log.steps[0]["detail"]


def test_3_a_failure_keeps_the_failed_step_and_the_entry_of_the_failed_call() -> None:
    replies = [intent_reply(), ModelUnavailable("OpenAITimeoutError")]
    run = _run(replies, W1.outputs, W1.start)
    assert run.failure == ("model_unavailable", "OpenAITimeoutError")
    record = _record(run, failure=("model_unavailable", "OpenAITimeoutError"))
    assert record["outcome"] == "model_unavailable"
    assert record["answer"] == ""
    assert record["errors"] == [{"node": "verify", "error_type": "OpenAITimeoutError"}]
    nodes = [step["node"] for step in record["steps"]]
    assert nodes == ["validate", "analyse_intent", "rag", "verify"]
    assert record["steps"][-1]["outcome"] == "failed"
    assert record["steps"][-1]["detail"]["error_type"] == "OpenAITimeoutError"
    assert record["calls"][-1] == {
        "step": "grade",
        "model": None,
        "provider": None,
        "outcome": "failed",
        "cost_usd": None,
    }
    assert len(record["calls"]) == record["counters"]["model_calls"] == 2
    assert json.loads(json.dumps(record)) == record
    # The failure decides over a state that went further: its outcome, and no answer.
    finished = _run(W1.replies, W1.outputs, W1.start)
    record = _record(finished, failure=("backend_unavailable", "OperationalError"))
    assert (record["outcome"], record["answer"]) == ("backend_unavailable", "")
    assert record["errors"] == [{"node": "synthesise", "error_type": "OperationalError"}]


def test_4_the_cost_as_reported_and_copies_of_the_calls_and_of_the_embedder_s_pairs() -> None:
    run = _run(W1.replies, W1.outputs, W1.start)
    meter = CostMeter()
    meter.add(cost=None)
    meter.add(cost=None)
    record = _record(run, meter=meter)
    assert (record["cost_usd"], record["calls_without_cost"]) == (None, 2)
    meter = CostMeter()
    for cost in (0.00002, 0.00003, None):
        meter.add(cost=cost)
    record = _record(run, meter=meter)
    assert record["cost_usd"] == pytest.approx(0.00005)
    assert record["calls_without_cost"] == 1
    assert (_record(run)["cost_usd"], _record(run)["calls_without_cost"]) == (None, 0)
    # calls and embeddings_reported are copies, with exactly their keys.
    calls = run.calls.call_log
    embeddings = {
        "pairs": [{"model": "baai/bge-m3", "system_fingerprint": None, "count": 3}],
        "last_provider": "DeepInfra",
    }
    given_calls = copy.deepcopy(calls)
    given_embeddings = copy.deepcopy(embeddings)
    record = _record(run, calls=given_calls, embeddings=given_embeddings)
    assert record["calls"] == calls
    assert all(tuple(entry) == CALL_ENTRY_KEYS for entry in record["calls"])
    assert record["embeddings_reported"] == embeddings
    assert tuple(record["embeddings_reported"]) == ("pairs", "last_provider")
    given_calls[0]["model"] = "changed"
    given_calls.append(dict(given_calls[0]))
    given_embeddings["pairs"][0]["count"] = 99
    given_embeddings["pairs"].append({"model": "x", "system_fingerprint": None, "count": 1})
    given_embeddings["last_provider"] = "changed"
    assert record["calls"] == calls
    assert record["embeddings_reported"] == embeddings


def test_5_the_attribution_goes_with_a_passage_and_the_simulated_events_are_empty() -> None:
    record = _record(_run(W1.replies, W1.outputs, W1.start))
    assert record["retrieved"]
    assert record["attribution"] == ATTRIBUTION
    nothing = _record(_run(W5.replies, W5.outputs, W5.start))
    assert (nothing["outcome"], nothing["retrieved"]) == ("not_enough_evidence", [])
    assert nothing["attribution"] is None
    assert record["simulated_events"] == [] == nothing["simulated_events"]
    assert record["simulated_events"] is not nothing["simulated_events"]


def test_6_stand_in_is_as_given_and_the_guard_reads_the_models_the_record_names() -> None:
    run = _run(W1.replies, W1.outputs, W1.start)
    assert _record(run, stand_in=True)["stand_in"] is True
    record = _record(run)
    assert record["stand_in"] is False
    assert "messages" not in record
    assert _messages_in(record) == []
    refuse_stand_in_output(record, what="a clean record")
    # S5-03: a call that names the stand-in model is found although stand_in is false.
    calls = run.calls.call_log
    calls[1]["model"] = "govrag-dummy"
    with pytest.raises(StandInError):
        refuse_stand_in_output(_record(run, calls=calls), what="a record")
    # S5-06: so is an embedder's pair that names it.
    embeddings = {
        "pairs": [{"model": "govrag-dummy", "system_fingerprint": None, "count": 1}],
        "last_provider": None,
    }
    marked = _record(run, embeddings=embeddings)
    assert marked["stand_in"] is False
    with pytest.raises(StandInError):
        refuse_stand_in_output(marked, what="a record")


def test_7_every_citation_of_a_w3_run_resolves_to_a_chunk_of_the_run_or_a_tool_result() -> None:
    record = _record(_run(W3.replies, W3.outputs, W3.start))
    assert record["outcome"] == "answered"
    retrieved = {item["chunk_id"] for item in record["retrieved"]}
    with_results = {task["task_id"] for task in record["tasks"] if task["tool_result"]}
    kinds = set()
    for citation in record["citations"]:
        if "chunk_id" in citation:
            assert citation["chunk_id"] in retrieved, citation
            kinds.add("passage")
        else:
            assert citation["task_id"] in with_results, citation
            kinds.add("tool")
    assert kinds == {"passage", "tool"}
    # The answer begins with the statement of the check, which cites it: [T1] comes first.
    assert [item["marker"] for item in record["citations"]] == ["[T1]", "[1]", "[2]"]


def test_8_the_record_of_an_invalid_request() -> None:
    run = _run([], [], request("   ", session_id="not-a-uuid"))
    record = _record(run)
    assert (record["route"], record["outcome"]) == ("invalid", "invalid_request")
    assert record["answer"] == "The question is empty."
    assert [step["node"] for step in record["steps"]] == ["validate"]
    assert record["session_id"] is None
    for key in ("tasks", "retrieved", "citations", "calls", "errors", "simulated_events"):
        assert record[key] == [], key
    assert record["embeddings_reported"] == {"pairs": [], "last_provider": None}
    assert (record["plan"], record["verification"], record["attribution"]) == (None, None, None)
    assert record["counters"]["model_calls"] == 0
    # A session id that is a UUID is kept, whatever else is wrong with the request.
    kept = _record(_run([], [], request("   ", session_id=SESSION)))
    assert kept["session_id"] == SESSION


def test_9_the_simulated_events_and_their_runtime_come_from_the_arguments_only() -> None:
    # Plan 06-04 (D6-10): the record has one source for them, the run's own reports.
    assert RUNTIME_WORDS == SIMULATED_RUNTIME
    run = _run(W1.replies, W1.outputs, W1.start)
    run.state["simulated_events"] = [{"step": "from-the-state"}]
    incident = {"run_id": RUN_ID, "step": "route", "simulated": True}
    record = _record(run, simulated_events=[incident], simulated_runtime="unreachable")
    assert record["simulated_events"] == [incident]
    assert record["simulated_events"][0] is not incident
    assert record["simulated_runtime"] == "unreachable"
    plain = _record(run)
    assert (plain["simulated_events"], plain["simulated_runtime"]) == ([], "off")
    with pytest.raises(ValueError):
        _record(run, simulated_runtime="made-up")
    assert json.loads(json.dumps(record)) == record
