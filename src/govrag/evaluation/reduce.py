"""The line of a run file and the answer row, from a run record (plan 07-03; D7-06, D7-15, D7-19).

``reduce_record`` builds the line key by key from the list ``LINE_KEYS``: every object of the line
is made by naming its keys, so a key that Phase 5 or Phase 6 adds to the record later reaches no
run file until this module names it. No question, answer, passage text, title, address, message or
attribution is read, and a name that a reply gave (a model, a provider, a fingerprint) goes through
``safe_name``. ``answer_row`` is the one place where text is kept (D7-19).

Phase 5's forms, as the code of plan 05-05 has them, differ from the plan's text in one place: a
row of a lookup result has the four keys ``office``, ``how``, ``source_id`` and ``address``, and its
category stands on the result. A row is matched to the lookup table with the result's category
when it has none of its own.

The module imports the standard library and ``label`` of ``govrag.telemetry``. It reads no file
and no clock, and imports nothing of the workflow, the model clients or the API (D7-27).
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from govrag.telemetry import label

LINE_KEYS = (
    "id",
    "attempt",
    "segment",
    "start_s",
    "seconds",
    "http_status",
    "error",
    "run_id",
    "trace_id",
    "outcome",
    "route",
    "nodes",
    "steps",
    "calls",
    "call_timings",
    "counters",
    "limits",
    "limits_reached",
    "error_types",
    "tasks",
    "citations",
    "retrieved",
    "degraded",
    "repaired",
    "cost_usd",
    "calls_without_cost",
    "stand_in",
    "embeddings_reported",
    "simulated_runtime",
)
# The outcomes of a run that failed: counted as errors, never as wrong answers (D7-06).
ERROR_OUTCOMES = ("answer_failed", "model_unavailable", "backend_unavailable")
# The causes of a degraded run, in the order their words stand in (D7-06).
DEGRADED = ("fallback_step", "failed_call", "failed_task", "limit_reached")
# The names of the record's counters and limits that the line keeps, numbers only.
COUNTER_NAMES = ("model_calls", "tool_calls", "rounds", "nothing_relevant", "citations_removed")
LIMIT_NAMES = (
    "max_question_chars",
    "max_tasks",
    "max_rounds",
    "max_model_calls",
    "max_tool_calls",
    "max_evidence",
    "max_task_attempts",
)

MAX_NAME = 80
RETRIEVE = "retrieve"
LOOKUP = "lookup_department"
CHECK = "check_required_documents"
# What a name that is not safe text becomes: the word of ``label``, whatever it is.
UNLISTED = label("")
_REFUSAL = re.compile(r"[a-z_]{1,40}")
_CHUNK_ID = re.compile(r"(p[0-9]{2})-[0-9a-f]{12}")
_ROW_KEYS = ("category", "office", "how", "source_id", "address")


def safe_name(value: object) -> str | None:
    """None stays None; safe text of at most 80 characters stays; anything else is ``unlisted``.

    The stand-in's names are safe text and stay as they came, so every later check still sees them.
    """
    if value is None:
        return None
    if isinstance(value, str) and len(value) <= MAX_NAME and label(value) == value:
        return value
    return UNLISTED


def _number(value: object) -> int | float | None:
    """The value when it is a number that JSON can hold (not a flag, not NaN or infinite)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _numbers(source: object, names: Sequence[str]) -> dict[str, int | float]:
    found: dict[str, int | float] = {}
    if isinstance(source, Mapping):
        for name in names:
            number = _number(source.get(name))
            if number is not None:
                found[name] = number
    return found


def _items(value: object) -> list[Mapping[str, Any]]:
    """The mappings of a list; anything else gives none."""
    if not isinstance(value, list | tuple):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _names(value: object) -> list[str | None]:
    """The texts of a list, each through ``safe_name``; an item that is no text is left out."""
    if not isinstance(value, list | tuple):
        return []
    return [safe_name(item) for item in value if isinstance(item, str)]


def _once(values: Iterable[object]) -> list[str | None]:
    """The texts, each once, in the order they came, each through ``safe_name``."""
    found: list[str | None] = []
    for value in values:
        if isinstance(value, str):
            name = safe_name(value)
            if name not in found:
                found.append(name)
    return found


def _short(value: object) -> str | None:
    return value if isinstance(value, str) and len(value) <= MAX_NAME else None


def degraded(record: Mapping[str, Any]) -> list[str]:
    """The causes of a degraded run, as the words of ``DEGRADED`` in their order (D7-06)."""
    causes: set[str] = set()
    if any(step.get("outcome") == "fallback" for step in _items(record.get("steps"))):
        causes.add("fallback_step")
    if any(call.get("outcome") == "failed" for call in _items(record.get("calls"))):
        causes.add("failed_call")
    verification = record.get("verification")
    if isinstance(verification, Mapping):
        if any(task.get("verdict") == "failed" for task in _items(verification.get("tasks"))):
            causes.add("failed_task")
        reached = verification.get("limits_reached")
        if isinstance(reached, list | tuple) and reached:
            causes.add("limit_reached")
    return [word for word in DEGRADED if word in causes]


def repaired(record: Mapping[str, Any]) -> int:
    """The calls with the outcome ``invalid`` whose next call has the same step and is ``ok``.

    Phase 5 repeats a short call directly, so the repeat is the next entry (D7-06).
    """
    calls = _items(record.get("calls"))
    return sum(
        1
        for here, after in zip(calls, calls[1:], strict=False)
        if here.get("outcome") == "invalid"
        and after.get("outcome") == "ok"
        and after.get("step") == here.get("step")
    )


def error_kind(
    *, http_status: int | None, record: Mapping[str, Any] | None, failure: str | None
) -> str | None:
    """The failure word when one is given; else the record's outcome when it is an error; else
    ``http_<status>`` when the status is not 200; else None."""
    if failure is not None:
        return failure
    if isinstance(record, Mapping) and record.get("outcome") in ERROR_OUTCOMES:
        return str(record["outcome"])
    if http_status is not None and http_status != 200:
        return f"http_{http_status}"
    return None


def _row_index(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[Any, ...], int]:
    """The number of each row of the lookup table, counted from 1, by its five fields."""
    index: dict[tuple[Any, ...], int] = {}
    for number, row in enumerate(rows, start=1):
        if isinstance(row, Mapping):
            try:
                index.setdefault(tuple(row.get(name) for name in _ROW_KEYS), number)
            except TypeError:
                continue
    return index


def _row_number(row: Mapping[str, Any], category: object, index: dict[tuple[Any, ...], int]) -> int:
    """The row's number in the table, or 0 for a row the table does not hold."""
    key = (
        row.get("category", category),
        row.get("office"),
        row.get("how"),
        row.get("source_id"),
        row.get("address"),
    )
    try:
        return index.get(key, 0)
    except TypeError:
        return 0


def _page_of(chunk: str, source_of: Mapping[str, str]) -> str | None:
    """The page of a chunk: its source id among the run's passages; else the source id that its
    own id begins with, as the requirements table names chunks that a run need not have
    retrieved; none for a text that is no chunk id."""
    known = source_of.get(chunk)
    if known is not None:
        return known
    found = _CHUNK_ID.fullmatch(chunk)
    return found.group(1) if found else None


def _tool_line(
    task: Mapping[str, Any], source_of: Mapping[str, str], index: dict[tuple[Any, ...], int]
) -> dict[str, Any] | None:
    envelope = task.get("tool_result")
    if not isinstance(envelope, Mapping):
        return None
    tool: dict[str, Any] = {
        "status": safe_name(envelope.get("status")),
        "category": None,
        "rows": None,
        "complete": None,
        "satisfied": None,
        "missing": None,
        "conditional": None,
        "sources": [],
    }
    result = envelope.get("result")
    if envelope.get("status") != "ok" or not isinstance(result, Mapping):
        return tool
    evidence = envelope.get("evidence")
    if task.get("op") == LOOKUP:
        category = result.get("category")
        tool["category"] = safe_name(category)
        tool["rows"] = [_row_number(row, category, index) for row in _items(result.get("rows"))]
        tool["sources"] = _once(item.get("source_id") for item in _items(evidence))
    else:
        tool["complete"] = safe_name(result.get("complete"))
        tool["satisfied"] = [_names(item.get("any_of")) for item in _items(result.get("satisfied"))]
        tool["missing"] = [_names(item.get("any_of")) for item in _items(result.get("missing"))]
        tool["conditional"] = [
            {"any_of": _names(item.get("any_of")), "depends_on": _names(item.get("depends_on"))}
            for item in _items(result.get("conditional"))
        ]
        chunks = evidence if isinstance(evidence, list | tuple) else []
        tool["sources"] = _once(
            _page_of(chunk, source_of) for chunk in chunks if isinstance(chunk, str)
        )
    return tool


def _task_line(
    task: Mapping[str, Any],
    verdicts: Mapping[str | None, str | None],
    source_of: Mapping[str, str],
    index: dict[tuple[Any, ...], int],
) -> dict[str, Any]:
    op = task.get("op")
    task_id = safe_name(task.get("task_id"))
    retrieval = task.get("retrieval")
    searched = isinstance(retrieval, Mapping)
    return {
        "task_id": task_id,
        "op": safe_name(op),
        "category": safe_name(task.get("category")),
        "status": safe_name(task.get("status")),
        "attempts": _number(task.get("attempts")),
        "verdict": verdicts.get(task_id, "not_run"),
        "retrieval": safe_name(retrieval.get("status")) if searched else None,
        "chunk_ids": _names(retrieval.get("chunk_ids")) if searched else [],
        "kept": _names(task.get("evidence")) if op == RETRIEVE else [],
        "tool": _tool_line(task, source_of, index) if op in (LOOKUP, CHECK) else None,
    }


def _step_line(step: Mapping[str, Any]) -> dict[str, Any]:
    refusal = None
    detail = step.get("detail")
    if step.get("outcome") == "refused" and isinstance(detail, Mapping):
        reason = detail.get("reason")
        if isinstance(reason, str) and _REFUSAL.fullmatch(reason):
            refusal = reason
    return {
        "n": _number(step.get("n")),
        "node": safe_name(step.get("node")),
        "task_id": safe_name(step.get("task_id")),
        "duration_ms": _number(step.get("duration_ms")),
        "outcome": safe_name(step.get("outcome")),
        "refusal": refusal,
    }


def _call_line(call: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "step": safe_name(call.get("step")),
        "model": safe_name(call.get("model")),
        "provider": safe_name(call.get("provider")),
        "outcome": safe_name(call.get("outcome")),
        "cost_usd": _number(call.get("cost_usd")),
    }


def _timing_line(entry: object) -> dict[str, Any]:
    item: Mapping[str, Any] = entry if isinstance(entry, Mapping) else {}
    return {
        "step": safe_name(item.get("step")),
        "duration_ms": _number(item.get("duration_ms")),
        "prompt_tokens": _number(item.get("prompt_tokens")),
        "completion_tokens": _number(item.get("completion_tokens")),
        "server_prompt_ms": _number(item.get("server_prompt_ms")),
        "server_predicted_ms": _number(item.get("server_predicted_ms")),
        "cached_tokens": _number(item.get("cached_tokens")),
    }


def _citation_line(citation: Mapping[str, Any]) -> dict[str, Any]:
    if "task_id" in citation:
        return {
            "marker": _short(citation.get("marker")),
            "task_id": safe_name(citation.get("task_id")),
            "tool": safe_name(citation.get("tool")),
        }
    return {
        "marker": _short(citation.get("marker")),
        "chunk_id": safe_name(citation.get("chunk_id")),
        "source_id": safe_name(citation.get("source_id")),
    }


def _passage_line(passage: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "task_id": safe_name(passage.get("task_id")),
        "chunk_id": safe_name(passage.get("chunk_id")),
        "source_id": safe_name(passage.get("source_id")),
        "similarity": _number(passage.get("similarity")),
        "rank": _number(passage.get("rank")),
        "kept": bool(passage.get("kept")),
    }


def _embeddings_line(reported: object) -> dict[str, Any]:
    source: Mapping[str, Any] = reported if isinstance(reported, Mapping) else {}
    return {
        "pairs": [
            {
                "model": safe_name(pair.get("model")),
                "system_fingerprint": safe_name(pair.get("system_fingerprint")),
                "count": _number(pair.get("count")),
            }
            for pair in _items(source.get("pairs"))
        ],
        "last_provider": safe_name(source.get("last_provider")),
    }


def reduce_record(
    record: Mapping[str, Any] | None,
    *,
    question_id: str,
    attempt: int,
    segment: int,
    start_s: float,
    seconds: float,
    http_status: int | None,
    failure: str | None,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """One line of ids and numbers from a run record, or from none (no response, a bad body).

    ``rows`` is ``rows`` of the lookup table, read once by the caller. A record's key that the line
    reads and that is missing counts as null or empty (``call_timings`` and ``simulated_runtime``
    are not in the records of today).
    """
    found = isinstance(record, Mapping)
    body: Mapping[str, Any] = record if isinstance(record, Mapping) else {}
    index = _row_index(rows)
    steps = _items(body.get("steps"))
    calls = _items(body.get("calls"))
    passages = _items(body.get("retrieved"))
    verification = body.get("verification")
    verification = verification if isinstance(verification, Mapping) else {}
    source_of = {
        passage["chunk_id"]: passage["source_id"]
        for passage in passages
        if isinstance(passage.get("chunk_id"), str) and isinstance(passage.get("source_id"), str)
    }
    verdicts = {
        safe_name(item.get("task_id")): safe_name(item.get("verdict"))
        for item in _items(verification.get("tasks"))
    }
    timings = body.get("call_timings")
    reached = verification.get("limits_reached")
    return {
        "id": question_id,
        "attempt": attempt,
        "segment": segment,
        "start_s": round(start_s, 3),
        "seconds": round(seconds, 3),
        "http_status": http_status,
        "error": error_kind(
            http_status=http_status, record=body if found else None, failure=failure
        ),
        "run_id": safe_name(body.get("run_id")),
        "trace_id": safe_name(body.get("trace_id")),
        "outcome": safe_name(body.get("outcome")),
        "route": safe_name(body.get("route")),
        "nodes": [safe_name(step.get("node")) for step in steps],
        "steps": [_step_line(step) for step in steps],
        "calls": [_call_line(call) for call in calls],
        "call_timings": [_timing_line(entry) for entry in timings]
        if isinstance(timings, list | tuple)
        else None,
        "counters": _numbers(body.get("counters"), COUNTER_NAMES),
        "limits": _numbers(body.get("limits"), LIMIT_NAMES),
        "limits_reached": _names(reached),
        "error_types": [safe_name(item.get("error_type")) for item in _items(body.get("errors"))],
        "tasks": [
            _task_line(task, verdicts, source_of, index) for task in _items(body.get("tasks"))
        ],
        "citations": [_citation_line(item) for item in _items(body.get("citations"))],
        "retrieved": [_passage_line(passage) for passage in passages],
        "degraded": degraded(body),
        "repaired": repaired(body),
        "cost_usd": _number(body.get("cost_usd")),
        "calls_without_cost": _number(body.get("calls_without_cost")),
        "stand_in": bool(body.get("stand_in")),
        "embeddings_reported": _embeddings_line(body.get("embeddings_reported")),
        "simulated_runtime": safe_name(body.get("simulated_runtime")),
    }


def answer_row(record: Mapping[str, Any], *, question_id: str, attempt: int) -> dict[str, Any]:
    """The row of ``answers.jsonl``: the one place where text is kept (D7-19).

    The standalone question stands there too, because check 3 of E03 reads it.
    """
    return {
        "id": question_id,
        "attempt": attempt,
        "run_id": record.get("run_id"),
        "answer": record.get("answer"),
        "standalone_question": record.get("standalone_question"),
        "citations": copy.deepcopy(record.get("citations", [])),
        "attribution": record.get("attribution"),
    }
