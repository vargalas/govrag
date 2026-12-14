"""The reply schemas of the workflow's decision calls, the route rule and the plan repairs (D5-07 to
D5-10; rulings P5-a and P5-b).

Every schema is strict: each property is required and no other key is allowed. Ruling P5-a: the
provider enforces a length limit by cutting the string, and a cut can end in a stray character, so
the only limited field is ``reason``, at 80 characters. The code shortens a field it shows, logs or
reuses with ``shorten``: the case to 80 characters, a query to 200 and a standalone question to the
question limit.

The order of each enum is part of the contract: the stand-in replies with an enum's first value
and with empty lists (D5-23), and those read as a simple question that needs retrieval, an empty
plan and no passage kept, so a stand-in run ends on the fixed answer.

Standard library and the workflow's own lists only: no LangGraph, LangChain or client.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from govrag.agent.state import CHECK, LOOKUP, OPS, RETRIEVE, new_task

KINDS = ("simple", "several_parts")
NEEDS = ("retrieval", "tool", "both")
NO_CATEGORY = "none"
REASON_CHARS = 80
CASE_CHARS = 80
QUERY_CHARS = 200
# The repairs of repair_plan, in the order they are applied.
REPAIRS = (
    "dropped_malformed",
    "dropped_repeated",
    "dropped_check_without_record",
    "inserted_retrieval",
    "cut_to_max_tasks",
    "empty_plan",
)
CHECK_NEEDS_RECORD = "check_needs_record"
CHECK_NOT_DONE = "check_not_done"


def _reason() -> dict[str, Any]:
    # The one limited field of every schema that has a reason (ruling P5-a).
    return {"type": "string", "maxLength": REASON_CHARS}


def _strict(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _choice(values: Sequence[str]) -> dict[str, Any]:
    return {"type": "string", "enum": list(values)}


INTENT_SCHEMA: dict[str, Any] = _strict(
    {"kind": _choice(KINDS), "needs": _choice(NEEDS), "reason": _reason()}
)
# Only when the conversation holds an earlier question (D5-08): strict mode makes every property
# required, so the follow-up has a schema of its own.
INTENT_FOLLOW_UP_SCHEMA: dict[str, Any] = _strict(
    {
        "kind": _choice(KINDS),
        "needs": _choice(NEEDS),
        "standalone_question": {"type": "string"},
        "reason": _reason(),
    }
)
GRADE_SCHEMA: dict[str, Any] = _strict(
    {"keep": {"type": "array", "items": {"type": "integer"}}, "reason": _reason()}
)


def plan_schema(categories: Sequence[str]) -> dict[str, Any]:
    """The plan's reply: the case, the tasks and a reason; a lookup names one of ``categories``."""
    task = _strict(
        {
            "op": _choice(OPS),
            "query": {"type": "string"},
            "category": _choice([NO_CATEGORY, *categories]),
        }
    )
    return _strict(
        {"case": {"type": "string"}, "tasks": {"type": "array", "items": task}, "reason": _reason()}
    )


def route_for(intent: Mapping[str, Any], *, has_record: bool) -> str:
    """``simple`` for a simple question that needs retrieval only and has no record; ``planned``
    otherwise (D5-08). A request with a record is always planned, also after the intent's
    fallback."""
    if has_record:
        return "planned"
    if intent.get("kind") == "simple" and intent.get("needs") == "retrieval":
        return "simple"
    return "planned"


def shorten(text: str, limit: int) -> str:
    """``text`` without its outer spaces, cut at a word boundary to at most ``limit`` characters.

    A single word longer than ``limit`` is cut at ``limit``.
    """
    text = text.strip()
    if len(text) <= limit:
        return text
    head = text[: limit + 1]
    cut = max(head.rfind(" "), head.rfind("\n"), head.rfind("\t"))
    if cut <= 0:
        return text[:limit].rstrip()
    return head[:cut].rstrip()


@dataclass(frozen=True)
class PlanRepair:
    """The repaired plan: the case, the tasks with their ids, the repairs as ``name:count`` and the
    notes for the answer."""

    case: str
    tasks: list[dict[str, Any]]
    repairs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class _Task:
    op: str
    query: str
    category: str | None


def _normalised(item: object, categories: frozenset[str]) -> _Task | None:
    """A task of the reply in its kept form, or None when it is malformed (ruling P5-b): an unknown
    op, a retrieval with a blank query, a lookup without a category of the table. The category is
    kept on a lookup only, and the query on a retrieval only."""
    if not isinstance(item, Mapping):
        return None
    op = item.get("op")
    query = item.get("query")
    category = item.get("category")
    if op == RETRIEVE:
        if not isinstance(query, str) or not query.strip():
            return None
        return _Task(RETRIEVE, shorten(query, QUERY_CHARS), None)
    if op == LOOKUP:
        if not isinstance(category, str) or category not in categories:
            return None
        return _Task(LOOKUP, "", category)
    if op == CHECK:
        return _Task(CHECK, "", None)
    return None


def _query_key(query: str) -> str:
    return " ".join(query.casefold().split())


def _cut(tasks: list[_Task], max_tasks: int, notes: list[str]) -> int:
    """Remove the last task that is neither the check nor the first task while the plan is too
    long; when only those two are left, the check goes, with the note ``check_not_done``."""
    removed = 0
    while len(tasks) > max_tasks:
        removable = [index for index, task in enumerate(tasks) if index and task.op != CHECK]
        checks = [index for index, task in enumerate(tasks) if task.op == CHECK]
        if removable:
            del tasks[removable[-1]]
        elif checks:
            del tasks[checks[-1]]
            notes.append(CHECK_NOT_DONE)
        else:  # the first task alone: it fits every limit of at least 1
            break
        removed += 1
    return removed


def repair_plan(
    reply: Mapping[str, Any],
    *,
    question: str,
    has_record: bool,
    max_tasks: int,
    categories: Sequence[str],
) -> PlanRepair:
    """The plan of a reply, repaired by code in six steps (D5-09; ruling P5-b), each named in
    ``repairs`` with the number of tasks it changed when it changed something:

    1. ``dropped_malformed``: an unknown op, a retrieval with a blank query, a lookup without a
       category of the table;
    2. ``dropped_repeated``: a query asked before (capitals and spacing aside), a category looked
       up before, a second check;
    3. ``dropped_check_without_record``: a check when no record is attached, with the note
       ``check_needs_record``;
    4. ``inserted_retrieval``: a retrieval of ``documents needed for <case>`` before a check that
       has none before it;
    5. ``cut_to_max_tasks``: the cut to ``max_tasks``, after the insert, so that the insert cannot
       push the plan over the limit and the check is the last task to go;
    6. ``empty_plan``: no task left becomes one retrieval of the question.

    Then the tasks get their ids ``t1``, ``t2``, … in order.
    """
    if max_tasks < 1:
        raise ValueError("a plan has room for at least one task")
    known = frozenset(categories)
    counts = dict.fromkeys(REPAIRS, 0)
    notes: list[str] = []
    raw_case = reply.get("case")
    case = shorten(raw_case, CASE_CHARS) if isinstance(raw_case, str) else ""
    raw_tasks = reply.get("tasks")

    tasks: list[_Task] = []
    for item in raw_tasks if isinstance(raw_tasks, list) else []:
        task = _normalised(item, known)
        if task is None:
            counts["dropped_malformed"] += 1
        else:
            tasks.append(task)

    queries: set[str] = set()
    looked_up: set[str | None] = set()
    unique: list[_Task] = []
    for task in tasks:
        if task.op == RETRIEVE:
            key = _query_key(task.query)
            repeated = key in queries
            queries.add(key)
        elif task.op == LOOKUP:
            repeated = task.category in looked_up
            looked_up.add(task.category)
        else:
            repeated = any(earlier.op == CHECK for earlier in unique)
        if repeated:
            counts["dropped_repeated"] += 1
        else:
            unique.append(task)
    tasks = unique

    if not has_record and any(task.op == CHECK for task in tasks):
        counts["dropped_check_without_record"] = sum(task.op == CHECK for task in tasks)
        tasks = [task for task in tasks if task.op != CHECK]
        notes.append(CHECK_NEEDS_RECORD)

    for index, task in enumerate(tasks):
        if task.op == CHECK and not any(earlier.op == RETRIEVE for earlier in tasks[:index]):
            subject = case or question
            tasks.insert(index, _Task(RETRIEVE, f"documents needed for {subject}", None))
            counts["inserted_retrieval"] += 1
            break

    counts["cut_to_max_tasks"] = _cut(tasks, max_tasks, notes)

    if not tasks:
        tasks = [_Task(RETRIEVE, question, None)]
        counts["empty_plan"] = 1

    return PlanRepair(
        case=case,
        tasks=[
            new_task(f"t{number}", task.op, query=task.query, category=task.category)
            for number, task in enumerate(tasks, start=1)
        ],
        repairs=[f"{name}:{count}" for name, count in counts.items() if count],
        notes=notes,
    )
