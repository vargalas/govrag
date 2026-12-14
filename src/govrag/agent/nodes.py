"""The seven nodes of the workflow and its four decisions (D5-03 to D5-11, D5-15, D5-21).

The nodes are the methods of ``AgentNodes``: ``validate``, ``analyse_intent``, ``plan``, ``rag``,
``execute_task``, ``verify`` and ``synthesise``. The decisions are four functions of the state
alone, for the graph's conditional edges (D5-03):

- ``after_validate``: ``analyse_intent``, or ``end`` for an invalid request;
- ``after_intent``: ``rag`` for the simple route, ``plan`` for the planned one;
- ``next_task``: after the plan, ``rag`` for a retrieval and ``execute_task`` for a tool task;
- ``after_verify``: the next open task, or ``synthesise`` when no task is open or a limit stops
  the run.

A node reads the state and returns the keys it changed, with ``steps`` and ``counters`` from the
run's log. It never changes the state it was given, and it copies a task before it changes it, so
the checkpoints of earlier steps stay as they were. Each node runs inside ``RunLog.step``, which
opens the span ``agent.<node>`` and records the step also when the node raises. The model calls go
through ``ShortCalls`` only. A step's detail holds closed words and counts: never a question, a
passage, an answer or a field of a record.

This module holds no LangGraph import; the graph of plan 05-05 connects these functions. It
imports ``langchain_core.messages`` for the conversation, and nothing else of LangChain.
"""

from __future__ import annotations

import copy
import re
import time
import unicodedata
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

from govrag.agent.answer import (
    FIXED_ANSWER,
    LIMIT_NOTE,
    NOT_ENOUGH,
    NOTES,
    check_markers,
    check_summary,
    citations_for,
    select_evidence,
    tool_lines,
)
from govrag.agent.prompts import answer_prompt, grade_prompt, intent_prompt, plan_prompt
from govrag.agent.schemas import (
    CHECK_NOT_DONE,
    GRADE_SCHEMA,
    INTENT_FOLLOW_UP_SCHEMA,
    INTENT_SCHEMA,
    plan_schema,
    repair_plan,
    route_for,
    shorten,
)
from govrag.agent.state import (
    CALL_LIMIT_ERROR,
    CHECK,
    LOOKUP,
    RETRIEVE,
    TOOL_OPS,
    Limits,
    OutputCaps,
    RunLog,
    Step,
    fresh_state,
    is_session_id,
    limits_reached,
    new_task,
    open_task,
)
from govrag.agent.tools import resolve_requirements, run_tool
from govrag.rag.schemas import NOTHING_RELEVANT
from govrag.telemetry import disabled, milliseconds_since

if TYPE_CHECKING:
    from govrag.agent.lookup import DepartmentTable
    from govrag.agent.records import Record
    from govrag.agent.requirements import RequirementsTable
    from govrag.llm.calls import CallOutcome, ShortCalls
    from govrag.telemetry import Telemetry

# The fixed answers of an invalid request (D5-21), by the closed word of each check, in the order
# the checks run.
INVALID_ANSWERS = {
    "not_text": "The question must be text.",
    "blank_question": "The question is empty.",
    "too_long": "The question is longer than {limit} characters.",
    "control_characters": "The question holds control characters.",
    "unknown_record": "No fictitious record has this id.",
    "bad_session_id": "The session id is not a UUID.",
}
TOOL_LIMIT_ERROR = "the tool call limit was reached"
NO_REQUIREMENTS = "the requirements table has no rows for this case"
NOTHING_APPLIES = "no requirement applies to this record"
NO_RECORD = "the check needs a fictitious record"
NO_TOOL_RESULT = "the tool gave no result"
# The conversation keeps at most this many messages (D5-06).
MAX_MESSAGES = 10


def _refused(outcome: CallOutcome) -> bool:
    """Whether the wrapper refused the request for the call limit, so that nothing was sent."""
    return outcome.failure == "limit" and outcome.calls == 0


def _control_characters(text: str) -> bool:
    """A control character other than a line break (``\\n``, or ``\\r\\n``) and a tab."""
    return any(
        unicodedata.category(character) == "Cc" and character not in "\n\t"
        for character in text.replace("\r\n", "\n")
    )


def _invalid(
    question: object,
    record_id: object,
    session_id: object,
    *,
    limits: Limits,
    records: Mapping[str, Record],
) -> str | None:
    """The closed word of the first check that the request fails, or None (D5-21)."""
    if not isinstance(question, str):
        return "not_text"
    if not question.strip():
        return "blank_question"
    if len(question) > limits.max_question_chars:
        return "too_long"
    if _control_characters(question):
        return "control_characters"
    if record_id is not None and not (isinstance(record_id, str) and record_id in records):
        return "unknown_record"
    if session_id is not None and not is_session_id(session_id):
        return "bad_session_id"
    return None


def _earlier_question(messages: Sequence[Any]) -> str | None:
    """The content of the last human message of the conversation, or None."""
    for message in reversed(messages):
        if getattr(message, "type", None) == "human":
            content = message.content
            return content if isinstance(content, str) and content.strip() else None
    return None


def _standalone_check(value: Mapping[str, Any]) -> str | None:
    if not value["standalone_question"].strip():
        return "standalone_question is blank"
    return None


def _task(state: Mapping[str, Any], task_id: object) -> dict[str, Any]:
    for task in state.get("tasks") or []:
        if task["task_id"] == task_id:
            return task
    raise LookupError("the current task is not among the tasks")


def _replace(tasks: Sequence[Mapping[str, Any]], updated: dict[str, Any]) -> list[dict[str, Any]]:
    """The tasks with ``updated`` in the place of the task of its id; the others as they were."""
    return [updated if task["task_id"] == updated["task_id"] else task for task in tasks]


def _verdict(task: Mapping[str, Any]) -> str:
    """``supported``, ``unsupported``, ``failed`` or ``not_run`` (D5-10)."""
    if task["status"] == "done":
        return "supported" if task["evidence"] else "unsupported"
    if task["status"] == "failed" or task["attempts"] > 0:
        return "failed"
    return "not_run"


def _with_note(plan: Mapping[str, Any] | None, note: str) -> dict[str, Any]:
    """A copy of the plan whose notes hold ``note`` once."""
    base = dict(plan) if plan else {"case": "", "reason": None, "repairs": [], "notes": []}
    notes = list(base.get("notes") or [])
    if note not in notes:
        notes.append(note)
    return {**base, "notes": notes}


def _part(task: Mapping[str, Any]) -> str:
    """How the answer's prompt names a task without evidence."""
    if task["op"] == RETRIEVE:
        return task["query"]
    if task["category"]:
        return f"{task['op']} ({task['category']})"
    return task["op"]


def _begins_not_enough(text: str) -> bool:
    """Whether the text begins with "Not enough evidence", in any case and after emphasis."""
    return text.lstrip().lstrip("*_ ").lower().startswith(NOT_ENOUGH.lower())


def _after_statement(statement: str, text: str) -> str:
    """The statement of the document check, then the model's text. The statement answers what the
    check was asked, so a first paragraph of the text that begins with "Not enough evidence" is
    left out; the rest of the text stays."""
    if _begins_not_enough(text):
        parts = re.split(r"\n[ \t]*\n", text, maxsplit=1)
        text = parts[1].strip() if len(parts) > 1 else ""
    return f"{statement}\n\n{text}" if text else statement


def _marker_check(passages: int, tools: int) -> Callable[[str], str | None]:
    """The answer's check: a marker of this run, or the words "Not enough evidence" first."""

    def check(text: str) -> str | None:
        if _begins_not_enough(text):
            return None
        if check_markers(text, passages=passages, tools=tools).kept:
            return None
        return "no marker of this run"

    return check


def _fallback(step: Step, outcome: CallOutcome) -> None:
    """The step's outcome after a failed request: ``refused`` when the call limit kept it from
    being sent, ``fallback`` otherwise."""
    if _refused(outcome):
        step.outcome = "refused"
        step.detail["limit"] = "max_model_calls"
    else:
        step.outcome = "fallback"
        step.detail["fallback"] = outcome.failure


class AgentNodes:
    """The seven nodes of one run, over its calls, tools, data, retrieval, limits and log."""

    def __init__(
        self,
        *,
        calls: ShortCalls,
        tools: Mapping[str, Any],
        records: Mapping[str, Record],
        table: DepartmentTable,
        requirements: RequirementsTable,
        retrieve: Callable[[str], Mapping[str, Any]],
        limits: Limits,
        caps: OutputCaps,
        log: RunLog,
        telemetry: Telemetry | None = None,
    ) -> None:
        self._calls = calls
        self._tools = tools
        self._records = records
        self._table = table
        self._categories = tuple(table.categories)
        self._requirements = requirements
        self._retrieve = retrieve
        self._limits = limits
        self._caps = caps
        self._log = log
        self._telemetry = telemetry if telemetry is not None else disabled("agent")

    def _finish(self, changes: dict[str, Any]) -> dict[str, Any]:
        """The node's changes with the log's steps and counters, after the step was recorded."""
        return {
            **changes,
            "steps": copy.deepcopy(self._log.steps),
            "counters": self._log.counters(),
        }

    def _record(self, state: Mapping[str, Any]) -> Record | None:
        if state.get("record") is None:
            return None
        return self._records[state["record_id"]]

    # --- 1. validate (D5-21) --------------------------------------------------------------------

    def validate(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """Check the request and write every key but ``messages`` afresh (D5-04)."""
        question = state.get("question")
        record_id = state.get("record_id")
        session_id = state.get("session_id")
        with self._log.step("validate") as step:
            reason = _invalid(
                question, record_id, session_id, limits=self._limits, records=self._records
            )
            changes = fresh_state(
                run_id=state["run_id"],
                # A session id that is not a UUID is not kept (D5-06).
                session_id=session_id if is_session_id(session_id) else None,
                trace_id=state.get("trace_id"),
                question=question,
                record_id=record_id,
                limits=self._limits,
            )
            if reason is None:
                record = self._records[record_id] if record_id is not None else None
                changes["record"] = record.as_dict() if record is not None else None
            else:
                step.outcome = "refused"
                step.detail["reason"] = reason
                answer = INVALID_ANSWERS[reason].format(limit=self._limits.max_question_chars)
                changes.update(route="invalid", outcome="invalid_request", answer=answer)
        return self._finish(changes)

    # --- 2. analyse_intent (D5-08) --------------------------------------------------------------

    def analyse_intent(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """One intent call; the route; for the simple route, its one retrieval."""
        question = state["question"]
        has_record = state.get("record") is not None
        earlier = _earlier_question(state.get("messages") or [])
        with self._log.step("analyse_intent") as step:
            prompt = intent_prompt(question, earlier_question=earlier, has_record=has_record)
            if earlier is None:
                outcome = self._calls.ask_json(
                    "intent",
                    prompt,
                    name="intent",
                    schema=INTENT_SCHEMA,
                    max_tokens=self._caps.intent,
                )
            else:
                outcome = self._calls.ask_json(
                    "intent",
                    prompt,
                    name="intent_follow_up",
                    schema=INTENT_FOLLOW_UP_SCHEMA,
                    max_tokens=self._caps.intent,
                    check=_standalone_check,
                )
            if outcome.ok:
                value = outcome.value
                intent = {"kind": value["kind"], "needs": value["needs"], "reason": value["reason"]}
                standalone = question
                if earlier is not None:
                    limit = self._limits.max_question_chars
                    standalone = shorten(value["standalone_question"], limit)
            else:
                intent = {"kind": "simple", "needs": "retrieval", "reason": None}
                standalone = question
                _fallback(step, outcome)
            route = route_for(intent, has_record=has_record)
            step.detail["route"] = route
            if has_record:
                step.detail["reason"] = "record_attached"
            changes: dict[str, Any] = {
                "intent": intent,
                "standalone_question": standalone,
                "route": route,
            }
            if route == "simple":
                changes["tasks"] = [new_task("t1", RETRIEVE, query=standalone)]
                changes["plan"] = None
        return self._finish(changes)

    # --- 3. plan (D5-09) ------------------------------------------------------------------------

    def plan(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """One plan call, repaired by code; one retrieval of the question when the call fails."""
        question = state.get("standalone_question") or state["question"]
        record = self._record(state)
        max_tasks = self._limits.max_tasks
        with self._log.step("plan") as step:
            prompt = plan_prompt(question, record=record, table=self._table, max_tasks=max_tasks)
            outcome = self._calls.ask_json(
                "plan",
                prompt,
                name="plan",
                schema=plan_schema(self._categories),
                max_tokens=self._caps.plan,
            )
            if outcome.ok:
                repair = repair_plan(
                    outcome.value,
                    question=question,
                    has_record=record is not None,
                    max_tasks=max_tasks,
                    categories=self._categories,
                )
                plan = {
                    "case": repair.case,
                    "reason": outcome.value["reason"],
                    "repairs": list(repair.repairs),
                    "notes": list(repair.notes),
                }
                tasks = repair.tasks
                step.detail["repairs"] = list(repair.repairs)
            else:
                tasks = [new_task("t1", RETRIEVE, query=question)]
                notes = [CHECK_NOT_DONE] if record is not None else []
                plan = {"case": "", "reason": None, "repairs": [], "notes": notes}
                _fallback(step, outcome)
            step.detail["tasks"] = len(tasks)
        return self._finish({"plan": plan, "tasks": tasks})

    # --- 4. rag (D5-05) -------------------------------------------------------------------------

    def rag(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """The first open task's search, with its query and nothing else."""
        task = open_task(state)
        task_id = task["task_id"] if task is not None else None
        with self._log.step("rag", task_id=task_id) as step:
            if task is None or task["op"] != RETRIEVE:
                raise LookupError("rag runs for an open retrieval task only")
            output = self._retrieve(task["query"])
            status = output["status"]
            passages = [dict(item) for item in output.get("passages") or []]
            if status == NOTHING_RELEVANT:
                self._log.count("nothing_relevant")
            updated = {
                **task,
                "attempts": task["attempts"] + 1,
                "retrieval": {
                    "status": status,
                    "message": output.get("message", ""),
                    "chunk_ids": [item["chunk_id"] for item in passages],
                },
            }
            added = [{**item, "task_id": task_id, "kept": False} for item in passages]
            step.detail.update(status=status, passages=len(passages))
        return self._finish(
            {
                "tasks": _replace(state["tasks"], updated),
                "retrieved": [*(state.get("retrieved") or []), *added],
                "current_task": task_id,
            }
        )

    # --- 5. execute_task (D5-12 to D5-15) -------------------------------------------------------

    def execute_task(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """The first open task's tool, within the tool-call limit."""
        task = open_task(state)
        task_id = task["task_id"] if task is not None else None
        plan = state.get("plan")
        tool_results = list(state.get("tool_results") or [])
        with self._log.step("execute_task", task_id=task_id) as step:
            if task is None or task["op"] not in TOOL_OPS:
                raise LookupError("execute_task runs for an open tool task only")
            step.detail["tool"] = task["op"]
            updated = dict(task)
            if self._log.counters()["tool_calls"] >= self._limits.max_tool_calls:
                updated.update(status="failed", error=TOOL_LIMIT_ERROR)
                step.outcome = "refused"
                step.detail["limit"] = "max_tool_calls"
            elif task["op"] == LOOKUP:
                updated, tool_results = self._run(
                    task, {"category": task["category"]}, tool_results
                )
            elif task["tool_input"] is not None:
                # A retry runs the same arguments again.
                updated, tool_results = self._run(task, task["tool_input"], tool_results)
            else:
                arguments, error = self._arguments(state, step)
                if arguments is None:
                    updated.update(status="failed", error=error)
                else:
                    updated, tool_results = self._run(task, arguments, tool_results)
            changes: dict[str, Any] = {
                "tasks": _replace(state["tasks"], updated),
                "tool_results": tool_results,
                "current_task": task_id,
            }
            if task["op"] == CHECK and updated["status"] == "failed":
                changes["plan"] = _with_note(plan, CHECK_NOT_DONE)
        return self._finish(changes)

    def _arguments(
        self, state: Mapping[str, Any], step: Step
    ) -> tuple[dict[str, Any] | None, str | None]:
        """The check's arguments (D5-15): the rows of the requirements table for the record's
        case, resolved for the record by code, and the documents the record holds; or the error
        that fails the task. No model is asked and no passage is read."""
        record = self._record(state)
        if record is None:
            step.outcome = "refused"
            step.detail["reason"] = "no_record"
            return None, NO_RECORD
        rows = self._requirements.rows_of(record.case)
        if not rows:
            step.outcome = "refused"
            step.detail["reason"] = "no_requirements_for_case"
            return None, NO_REQUIREMENTS
        resolved, dropped_by_condition = resolve_requirements(
            [row.as_item() for row in rows],
            route=record.route,
            born_in=record.born_in,
            date_of_birth=record.date_of_birth,
        )
        step.detail.update(rows=len(rows), dropped_by_condition=dropped_by_condition)
        if not resolved:
            step.outcome = "refused"
            step.detail["reason"] = "nothing_applies"
            return None, NOTHING_APPLIES
        return {"supplied": list(record.documents), "requirements": resolved}, None

    def _run(
        self,
        task: Mapping[str, Any],
        arguments: Mapping[str, Any],
        tool_results: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """One tool run: one tool call counted, one ``tool.call`` event, the envelope in the task
        and a copy in ``tool_results``."""
        self._log.count("tool_calls")
        begun = time.perf_counter()
        envelope = run_tool(self._tools, task["op"], arguments)
        ok = envelope["status"] == "ok"
        fields: dict[str, Any] = {
            "run_id": self._log.run_id,
            "tool": task["op"],
            "outcome": "ok" if ok else "error",
            "duration_ms": milliseconds_since(begun),
        }
        if not ok:
            fields["error_type"] = "tool_error"
        self._telemetry.event("tool.call", level="info" if ok else "warn", **fields)
        updated = {
            **task,
            "tool_input": copy.deepcopy(dict(arguments)),
            "tool_result": envelope,
            "attempts": task["attempts"] + 1,
        }
        entry = {
            "task_id": task["task_id"],
            "tool": task["op"],
            "envelope": copy.deepcopy(envelope),
        }
        return updated, [*tool_results, entry]

    # --- 6. verify (D5-10) ----------------------------------------------------------------------

    def verify(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """The current task's result checked; one round; the verification record."""
        task_id = state.get("current_task")
        plan = state.get("plan")
        with self._log.step("verify", task_id=task_id) as step:
            task = _task(state, task_id)
            self._log.count("rounds")
            retrieved = list(state.get("retrieved") or [])
            if task["op"] == RETRIEVE:
                updated, retrieved = self._grade(task, retrieved, step)
            else:
                updated = self._judge(task, step)
            tasks = _replace(state["tasks"], updated)
            after = {**state, "tasks": tasks, "counters": self._log.counters()}
            verification = {
                "tasks": [
                    {"task_id": item["task_id"], "verdict": _verdict(item)} for item in tasks
                ],
                "limits_reached": limits_reached(after),
            }
            changes: dict[str, Any] = {
                "tasks": tasks,
                "retrieved": retrieved,
                "verification": verification,
            }
            if task["op"] == CHECK and updated["status"] == "failed":
                changes["plan"] = _with_note(plan, CHECK_NOT_DONE)
        return self._finish(changes)

    def _grade(
        self, task: Mapping[str, Any], retrieved: list[dict[str, Any]], step: Step
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """A retrieval's passages graded by one call; the kept ones become its evidence."""
        task_id = task["task_id"]
        passages = sorted(
            (item for item in retrieved if item.get("task_id") == task_id),
            key=lambda item: item.get("rank", 0),
        )
        retrieval = task.get("retrieval") or {}
        if retrieval.get("status") == NOTHING_RELEVANT or not passages:
            step.detail["kept"] = 0
            return {**task, "status": "done", "evidence": []}, retrieved
        outcome = self._calls.ask_json(
            "grade",
            grade_prompt(task["query"], passages),
            name="grade",
            schema=GRADE_SCHEMA,
            max_tokens=self._caps.grade,
        )
        error = None
        kept_ids: list[str] = []
        if outcome.ok:
            numbers = outcome.value["keep"]
            valid = sorted({number for number in numbers if 1 <= number <= len(passages)})
            dropped = sum(1 for number in numbers if not 1 <= number <= len(passages))
            kept_ids = [passages[number - 1]["chunk_id"] for number in valid]
            step.detail.update(kept=len(kept_ids), dropped=dropped)
        else:
            _fallback(step, outcome)
            if _refused(outcome):
                error = CALL_LIMIT_ERROR
            step.detail["kept"] = 0
        kept = set(kept_ids)
        marked = [
            {**item, "kept": True}
            if item.get("task_id") == task_id and item["chunk_id"] in kept
            else item
            for item in retrieved
        ]
        return {**task, "status": "done", "evidence": kept_ids, "error": error}, marked

    def _judge(self, task: Mapping[str, Any], step: Step) -> dict[str, Any]:
        """A tool task's envelope: done, open for one more attempt, or failed."""
        step.detail["tool"] = task["op"]
        if task["status"] == "failed":
            return dict(task)
        envelope = task.get("tool_result")
        if envelope is None:
            return {**task, "status": "failed", "error": task.get("error") or NO_TOOL_RESULT}
        if envelope["status"] == "ok":
            return {**task, "status": "done", "evidence": list(envelope["evidence"])}
        error = envelope.get("error") or {}
        if (
            error.get("retryable") is True
            and task["attempts"] < self._limits.max_task_attempts
            and self._log.counters()["tool_calls"] < self._limits.max_tool_calls
        ):
            step.detail["retry"] = True
            return {**task, "status": "open"}
        return {**task, "status": "failed", "error": error.get("description") or NO_TOOL_RESULT}

    # --- 7. synthesise (D5-11) ------------------------------------------------------------------

    def synthesise(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """The answer from the kept passages and the tool results, or the fixed answer.

        A document check that ran states its own result: code writes that statement and the answer
        begins with it (D5-15). The model's text follows, and is no more than the explanation.
        """
        tasks = state.get("tasks") or []
        plan = state.get("plan")
        question = state.get("standalone_question") or state["question"]
        with self._log.step("synthesise") as step:
            evidence = select_evidence(
                tasks, state.get("retrieved") or [], self._limits.max_evidence
            )
            lines, tool_tasks = tool_lines(tasks)
            statement = check_summary(tool_tasks)
            notes = list(dict.fromkeys(plan["notes"])) if plan else []
            reached = limits_reached({**state, "counters": self._log.counters()})
            step.detail.update(passages=len(evidence), tool_results=len(lines))
            citations: list[dict[str, Any]] = []
            if not evidence and not lines:
                answer, outcome = FIXED_ANSWER, "not_enough_evidence"
            else:
                prompt = answer_prompt(
                    question,
                    case=plan["case"] if plan else None,
                    passages=evidence,
                    tool_lines=lines,
                    without_evidence=[
                        _part(task) for task in tasks if _verdict(task) != "supported"
                    ],
                    check_stated=bool(statement),
                )
                # The statement cites the check, so a reply without a marker is accepted.
                reply = self._calls.ask_text(
                    "synthesise",
                    prompt,
                    max_tokens=self._caps.answer,
                    check=None if statement else _marker_check(len(evidence), len(lines)),
                )
                if reply.ok:
                    text = reply.value.strip()
                    marks = check_markers(
                        _after_statement(statement, text) if statement else text,
                        passages=len(evidence),
                        tools=len(lines),
                    )
                    self._log.count("citations_removed", marks.removed)
                    step.detail["removed"] = marks.removed
                    if reply.cut:
                        step.detail["cut"] = True
                    answer = marks.answer
                    citations = citations_for(marks.kept, evidence, tool_tasks)
                    if _begins_not_enough(answer):
                        outcome = "not_enough_evidence"
                    elif reached or notes or any(_verdict(task) != "supported" for task in tasks):
                        outcome = "partly_answered"
                    else:
                        outcome = "answered"
                elif statement:
                    # The check's result stands without the model's explanation.
                    marks = check_markers(statement, passages=len(evidence), tools=len(lines))
                    answer, outcome = marks.answer, "partly_answered"
                    citations = citations_for(marks.kept, evidence, tool_tasks)
                    _fallback(step, reply)
                else:
                    answer, outcome = "", "answer_failed"
                    _fallback(step, reply)
            changes: dict[str, Any] = {"outcome": outcome, "citations": citations}
            if outcome != "answer_failed":
                # The fixed sentences for the plan's notes and a reached limit, each once.
                sentences = [NOTES[note] for note in notes if note in NOTES]
                if reached:
                    sentences.append(NOTES[LIMIT_NOTE])
                if sentences:
                    answer = f"{answer}\n\n{' '.join(sentences)}"
                changes["messages"] = self._conversation(state, question, answer)
            changes["answer"] = answer
            step.detail["result"] = outcome
        return self._finish(changes)

    @staticmethod
    def _conversation(
        state: Mapping[str, Any], question: str, answer: str
    ) -> list[HumanMessage | AIMessage | RemoveMessage]:
        """The standalone question and the answer, after the removal of the oldest messages over
        ``MAX_MESSAGES``."""
        earlier = list(state.get("messages") or [])
        added = [
            HumanMessage(content=question, id=uuid.uuid4().hex),
            AIMessage(content=answer, id=uuid.uuid4().hex),
        ]
        over = max(len(earlier) + len(added) - MAX_MESSAGES, 0)
        removed = [RemoveMessage(id=message.id) for message in earlier[:over] if message.id]
        return [*removed, *added]


# --- the four decisions (D5-03) ------------------------------------------------------------------


def after_validate(state: Mapping[str, Any]) -> str:
    """``end`` for an invalid request, ``analyse_intent`` otherwise."""
    return "end" if state.get("route") == "invalid" else "analyse_intent"


def after_intent(state: Mapping[str, Any]) -> str:
    """``rag`` for the simple route, ``plan`` otherwise."""
    return "rag" if state.get("route") == "simple" else "plan"


def next_task(state: Mapping[str, Any]) -> str:
    """After the plan: ``execute_task`` for a tool task, ``rag`` for a retrieval."""
    task = open_task(state)
    return "execute_task" if task is not None and task["op"] in TOOL_OPS else "rag"


def after_verify(state: Mapping[str, Any]) -> str:
    """``synthesise`` when no task is open or a limit stops the run; the next open task's node
    otherwise."""
    task = open_task(state)
    if task is None or limits_reached(state):
        return "synthesise"
    return "execute_task" if task["op"] in TOOL_OPS else "rag"
