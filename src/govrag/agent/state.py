"""The state of a workflow run, its task records, its limits and its step log (D5-04, D5-09, D5-16,
D5-18).

The state is one mapping with the 24 keys of ``STATE_KEYS``, keyed so that none collides with the
retrieval subgraph's (``query``, ``context``, ``passages``, ``status``, ``message``). ``messages``
is the conversation and the one key with a reducer; ``validate`` writes every other key afresh
with ``fresh_state``, so nothing of a session's earlier run reaches the next (D5-06).

``RunLog`` keeps the steps and the counters of one run. The runner owns it, so a step that failed
is not lost with the state: each node runs inside ``RunLog.step``, which times it, opens the span
``agent.<node>`` and appends the step record also when the node raises.

Nothing here imports LangGraph, LangChain, psycopg or an HTTP client.
"""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from govrag.telemetry import disabled

if TYPE_CHECKING:
    from govrag.config import Settings
    from govrag.llm.calls import CallBudget
    from govrag.telemetry import Telemetry

# The keys of D5-04, in its order.
STATE_KEYS: tuple[str, ...] = (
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
ROUTES = ("simple", "planned", "invalid")
OUTCOMES = (
    "answered",
    "partly_answered",
    "not_enough_evidence",
    "invalid_request",
    "answer_failed",
    "model_unavailable",
    "backend_unavailable",
)
STEP_OUTCOMES = ("ok", "fallback", "refused", "failed")
# The three kinds of task; the second and third are the tools' names (govrag.agent.tools).
OPS = ("retrieve", "lookup_department", "check_required_documents")
RETRIEVE, LOOKUP, CHECK = OPS
TOOL_OPS = (LOOKUP, CHECK)
NODES = ("validate", "analyse_intent", "plan", "rag", "execute_task", "verify", "synthesise")
TASK_STATUSES = ("open", "done", "failed")
# The run record's counters (D5-18): the model calls come from the run's CallBudget.
COUNTERS = ("model_calls", "tool_calls", "rounds", "nothing_relevant", "citations_removed")
# A task's error when its grade call was refused for the call limit, so that the verification
# names max_model_calls (S5-07, finding W4).
CALL_LIMIT_ERROR = "the model call limit was reached"

_SESSION_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class BackendUnavailable(Exception):
    """The database or the index cannot serve this run."""

    def __init__(self, error_type: str) -> None:
        super().__init__(f"the database or the index is unavailable ({error_type})")
        # The class name of the error as it was raised, for example OperationalError.
        self.error_type = error_type


@dataclass(frozen=True)
class Limits:
    """The limits of one run (D5-16); a round is one pass through verify."""

    max_question_chars: int
    max_tasks: int
    max_rounds: int
    max_model_calls: int
    max_tool_calls: int
    max_evidence: int
    max_task_attempts: int

    @classmethod
    def from_settings(cls, settings: Settings) -> Limits:
        return cls(
            max_question_chars=settings.agent_max_question_chars,
            max_tasks=settings.agent_max_tasks,
            max_rounds=settings.agent_max_rounds,
            max_model_calls=settings.agent_max_model_calls,
            max_tool_calls=settings.agent_max_tool_calls,
            max_evidence=settings.agent_max_evidence,
            max_task_attempts=settings.agent_max_task_attempts,
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "max_question_chars": self.max_question_chars,
            "max_tasks": self.max_tasks,
            "max_rounds": self.max_rounds,
            "max_model_calls": self.max_model_calls,
            "max_tool_calls": self.max_tool_calls,
            "max_evidence": self.max_evidence,
            "max_task_attempts": self.max_task_attempts,
        }


@dataclass(frozen=True)
class OutputCaps:
    """The output cap of each model call of the workflow, in tokens (D5-07)."""

    intent: int
    plan: int
    grade: int
    answer: int

    @classmethod
    def from_settings(cls, settings: Settings) -> OutputCaps:
        return cls(
            intent=settings.agent_intent_max_tokens,
            plan=settings.agent_plan_max_tokens,
            grade=settings.agent_grade_max_tokens,
            answer=settings.agent_answer_max_tokens,
        )


def new_task(
    task_id: str, op: str, *, query: str = "", category: str | None = None
) -> dict[str, Any]:
    """A task record of D5-09, open and not yet attempted."""
    if op not in OPS:
        raise ValueError(f"a task's op must be one of {', '.join(OPS)}")
    return {
        "task_id": task_id,
        "op": op,
        "query": query,
        "category": category,
        "status": "open",
        "attempts": 0,
        "retrieval": None,
        "evidence": [],
        "tool_input": None,
        "tool_result": None,
        "error": None,
    }


def fresh_state(
    *,
    run_id: str,
    session_id: str | None,
    trace_id: str | None,
    question: Any,
    record_id: Any,
    limits: Limits,
) -> dict[str, Any]:
    """Every key of ``STATE_KEYS`` but ``messages``: the run's input as given, empty lists, zeroed
    counters, the limits as a dict, ``answer`` as empty text and every other key as None."""
    state: dict[str, Any] = {
        "run_id": run_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "question": question,
        "standalone_question": None,
        "record_id": record_id,
        "record": None,
        "route": None,
        "intent": None,
        "plan": None,
        "tasks": [],
        "current_task": None,
        "retrieved": [],
        "tool_results": [],
        "counters": dict.fromkeys(COUNTERS, 0),
        "limits": limits.as_dict(),
        "errors": [],
        "verification": None,
        "outcome": None,
        "answer": "",
        "citations": [],
        "steps": [],
        "simulated_events": [],
    }
    return state


def open_task(state: Mapping[str, Any]) -> dict[str, Any] | None:
    """The first task whose status is ``open``, or None."""
    for task in state.get("tasks") or []:
        if task.get("status") == "open":
            return task
    return None


def limits_reached(state: Mapping[str, Any]) -> list[str]:
    """The names of the limits that stop the run now, in a fixed order.

    - ``max_rounds``: the rounds are at the limit while a task is still open. A limit that stops
      nothing is not named, so the answer does not say that something is missing.
    - ``max_model_calls``: only the answer's call is left and the next open task is a retrieval,
      which needs a call (a tool task needs none); or a task's grade call was refused for the
      limit (``CALL_LIMIT_ERROR``), whatever the next task is (S5-07, finding W4).
    - ``max_tool_calls``: the next open task is a tool task and the tool calls are at the limit.
    """
    counters = state["counters"]
    limits = state["limits"]
    task = open_task(state)
    reached = []
    if task is not None and counters["rounds"] >= limits["max_rounds"]:
        reached.append("max_rounds")
    answer_call_only = counters["model_calls"] >= limits["max_model_calls"] - 1
    refused = any(item.get("error") == CALL_LIMIT_ERROR for item in state.get("tasks") or [])
    if refused or (task is not None and task["op"] == RETRIEVE and answer_call_only):
        reached.append("max_model_calls")
    if (
        task is not None
        and task["op"] in TOOL_OPS
        and counters["tool_calls"] >= limits["max_tool_calls"]
    ):
        reached.append("max_tool_calls")
    return reached


def is_session_id(value: object) -> bool:
    """Whether ``value`` is a UUID in its canonical lower-case form (D5-06)."""
    return isinstance(value, str) and _SESSION_ID.fullmatch(value) is not None


def _error_type(error: BaseException) -> str:
    """The ``error_type`` of ``ModelUnavailable`` or ``BackendUnavailable``, else the class name.

    ``ModelUnavailable`` is looked up among the loaded modules: when ``govrag.llm.calls`` is not
    loaded, no error of it can have been raised, and this module does not load the model client.
    """
    calls = sys.modules.get("govrag.llm.calls")
    known: tuple[type[BaseException], ...] = (BackendUnavailable,)
    if calls is not None:
        known += (calls.ModelUnavailable,)
    if isinstance(error, known) and isinstance(error.error_type, str) and error.error_type:
        return error.error_type
    return type(error).__name__


@dataclass
class Step:
    """The open step of ``RunLog.step``: its outcome is ``ok`` unless the node sets another, and its
    detail holds closed words and counts only, never a question, a passage or an answer."""

    outcome: str = "ok"
    detail: dict[str, Any] = field(default_factory=dict)


class RunLog:
    """The steps and counters of one run. The runner owns it, so a failed step is not lost with the
    state. ``run_id`` is required: a step without its run's id belongs to no run (S5-07, I5)."""

    def __init__(
        self,
        *,
        budget: CallBudget,
        run_id: str,
        telemetry: Telemetry | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("a run log needs its run's id")
        self._budget = budget
        self._run_id = run_id
        self._telemetry = telemetry if telemetry is not None else disabled("agent")
        self._clock = clock
        self._begun = clock()
        self._counts = dict.fromkeys(COUNTERS[1:], 0)
        self.steps: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []

    @property
    def run_id(self) -> str:
        return self._run_id

    def count(self, name: str, amount: int = 1) -> None:
        """Add to ``tool_calls``, ``rounds``, ``nothing_relevant`` or ``citations_removed``."""
        if name not in self._counts:
            raise ValueError(f"the counter must be one of {', '.join(self._counts)}")
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ValueError("a count grows by a whole number of at least 0")
        self._counts[name] += amount

    def counters(self) -> dict[str, int]:
        """The five counters of the run record, the model calls from the run's budget."""
        return {"model_calls": self._budget.used, **self._counts}

    def _milliseconds(self, reading: float) -> float:
        return round((reading - self._begun) * 1000, 3)

    @contextmanager
    def step(self, node: str, *, task_id: str | None = None) -> Iterator[Step]:
        """Time one node, inside the span ``agent.<node>`` with ``run_id`` and ``step``.

        The step record is appended when the node ends, also when it raises: then its outcome is
        ``failed``, its detail gains ``error_type``, ``errors`` gains the node and the error type,
        and the error leaves.
        """
        if node not in NODES:
            raise ValueError(f"the node must be one of {', '.join(NODES)}")
        number = len(self.steps) + 1
        current = Step()
        with self._telemetry.span(f"agent.{node}", run_id=self._run_id, step=node) as span:
            begun = self._clock()
            try:
                yield current
            except BaseException as error:
                error_type = _error_type(error)
                current.outcome = "failed"
                current.detail = {**current.detail, "error_type": error_type}
                self.errors.append({"node": node, "error_type": error_type})
                raise
            finally:
                ended = self._clock()
                self.steps.append(
                    {
                        "n": number,
                        "node": node,
                        "task_id": task_id,
                        "started_ms": self._milliseconds(begun),
                        "duration_ms": round((ended - begun) * 1000, 3),
                        "outcome": current.outcome,
                        "detail": dict(current.detail),
                    }
                )
                span.set(outcome=current.outcome)
