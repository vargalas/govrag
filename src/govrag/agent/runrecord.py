"""The record of one run (D5-18): what the API returns, the command line prints, and Phase 7's
evaluation and Phase 6's load runs read.

``RECORD_KEYS`` gives its 25 keys in their order. This plan adds three to D5-18's list:
``record_id`` and ``standalone_question`` show what was asked of which fictitious record, and
``verification`` carries D5-10's list of tasks and reached limits. ``calls`` is added by the
ruling S5-03 and ``embeddings_reported`` by S5-06: with them, a payload of records holds the model
of every chat reply and every embedding reply, which is what ``refuse_stand_in_output`` reads.

``build_record`` takes the run's merged state and what the run's own objects know:

- ``steps`` and ``counters`` come from the run's log, not from the state, so a run that failed in a
  node keeps that node's failed step and its calls.
- ``calls`` is the short calls' ``call_log``: one entry per model call, in order, with exactly the
  five keys of ``CALL_ENTRY_KEYS``, the model and the provider as the reply named them.
- ``embeddings_reported`` is the run's resources' account of the embedder's replies: the pairs of
  model and system fingerprint with their counts, and the last provider.
- A failure gives its outcome, an empty answer, and one more error: the node of the log's last
  step and the error's type.
- ``cost_usd`` is the meter's total when at least one call reported a cost, else none.
- ``attribution`` is the corpus's line when ``retrieved`` holds a passage, else none.
- ``simulated_events`` and ``simulated_runtime`` are the run's reports to the mock doctoral runtime
  (plan 06-04, D6-10): the incidents it accepted, and ``reported``, ``unreachable`` or ``off``
  (no reporter). They are arguments, so the record has one source for them, not the state's.

The record is plain data: lists, mappings, texts, numbers, true, false and none, each a copy, so
``json.dumps`` takes it and changing it changes nothing of the run. It holds no message object
and no question text but the standalone question. This module imports no LangGraph.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from govrag.corpus.sources import ATTRIBUTION
from govrag.llm.calls import CALL_ENTRY_KEYS

if TYPE_CHECKING:
    from govrag.agent.state import RunLog
    from govrag.llm.cost import CostMeter

RECORD_KEYS = (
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
# The words of ``simulated_runtime``; govrag.doctoral holds the same three, which a test compares.
RUNTIME_WORDS = ("reported", "unreachable", "off")
# The keys of one pair of ``embeddings_reported`` (S5-06).
PAIR_KEYS = ("model", "system_fingerprint", "count")


def _copied(state: Mapping[str, Any], key: str, empty: Any = None) -> Any:
    """A deep copy of the state's value, or ``empty`` (a fresh one) when the key is unset."""
    value = state.get(key)
    if value is None:
        return copy.deepcopy(empty)
    return copy.deepcopy(value)


def embeddings_record(embeddings: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of the embedder's account with exactly the keys ``pairs`` and ``last_provider``."""
    pairs = [{key: pair.get(key) for key in PAIR_KEYS} for pair in embeddings.get("pairs") or []]
    return {"pairs": pairs, "last_provider": embeddings.get("last_provider")}


def build_record(
    state: Mapping[str, Any],
    *,
    log: RunLog,
    meter: CostMeter,
    stand_in: bool,
    calls: Sequence[Mapping[str, Any]],
    embeddings: Mapping[str, Any],
    failure: tuple[str, str] | None = None,
    simulated_events: Sequence[Mapping[str, Any]] = (),
    simulated_runtime: str = "off",
) -> dict[str, Any]:
    """The record of a run from its merged state (D5-18).

    ``failure`` is the outcome and the error type of a run that a node left with an exception:
    ``("model_unavailable", <type>)`` or ``("backend_unavailable", <type>)``.
    """
    if simulated_runtime not in RUNTIME_WORDS:
        raise ValueError("simulated_runtime must be reported, unreachable or off")
    steps = copy.deepcopy(log.steps)
    errors = _copied(state, "errors", [])
    outcome = state.get("outcome")
    answer = state.get("answer") or ""
    if failure is not None:
        outcome, error_type = failure
        errors.append({"node": steps[-1]["node"] if steps else None, "error_type": error_type})
        answer = ""
    retrieved = _copied(state, "retrieved", [])
    record = {
        "run_id": state.get("run_id"),
        "session_id": state.get("session_id"),
        "trace_id": state.get("trace_id"),
        "outcome": outcome,
        "route": state.get("route"),
        "record_id": _copied(state, "record_id"),
        "standalone_question": state.get("standalone_question"),
        "steps": steps,
        "calls": [{key: entry.get(key) for key in CALL_ENTRY_KEYS} for entry in calls],
        "embeddings_reported": embeddings_record(embeddings),
        "plan": _copied(state, "plan"),
        "tasks": _copied(state, "tasks", []),
        "verification": _copied(state, "verification"),
        "retrieved": retrieved,
        "citations": _copied(state, "citations", []),
        "answer": answer,
        "counters": log.counters(),
        "limits": _copied(state, "limits", {}),
        "errors": errors,
        "cost_usd": meter.total_cost if meter.calls > meter.calls_without_cost else None,
        "calls_without_cost": meter.calls_without_cost,
        "stand_in": bool(stand_in),
        "attribution": ATTRIBUTION if retrieved else None,
        "simulated_events": copy.deepcopy([dict(event) for event in simulated_events]),
        "simulated_runtime": simulated_runtime,
    }
    return {key: record[key] for key in RECORD_KEYS}
