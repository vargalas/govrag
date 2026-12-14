"""The table by step, from a stored trace or from the run record's own steps (plan 07-04, Task 3;
D7-16).

A trace document is reduced to span names and milliseconds; no id, attribute or status of a span is
kept. This module makes no request: the document is fetched by the pass runner, which hands it
over, or hands over nothing when no trace could be had. Without a trace the table is built from
the ``steps`` of the line and says so; the retrieval's three inner rows then stay null, since only
the trace has them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from govrag.evaluation.metrics import completed

NODES = ("validate", "analyse_intent", "plan", "rag", "execute_task", "verify", "synthesise")
INNER = ("rag.embed_query", "rag.search", "rag.select")
STEP_ROWS = (
    "validate",
    "analyse_intent",
    "plan",
    "rag",
    "rag.embed_query",
    "rag.search",
    "rag.select",
    "execute_task",
    "verify",
    "synthesise",
)
TOOL_CALL_STEP = "required_list"


def _items(value: Any) -> list[Mapping[str, Any]]:
    """The objects of a list, and nothing at all when ``value`` is not a list."""
    return [item for item in value if isinstance(item, Mapping)] if isinstance(value, list) else []


def _nanoseconds(value: Any) -> int | float | None:
    """A time of Tempo's form, text or number; None for anything else, a bool and NaN included."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                number = float(value)
            except ValueError:
                return None
            return number if math.isfinite(number) else None
    return None


def reduce_trace(document: Any) -> list[dict[str, Any]]:
    """``{"name", "ms"}`` per span of a Tempo trace, ordered by start (ties keep the listed order).

    The spans are read from ``batches`` or ``resourceSpans`` and under each of those from
    ``scopeSpans`` or ``instrumentationLibrarySpans``. A span's milliseconds are its end less its
    start, over 1,000,000. A span without a text name, without both times as numbers, or that ends
    before it starts is left out. A document of another form gives an empty list.
    """
    if not isinstance(document, Mapping):
        return []
    batches = document["batches"] if "batches" in document else document.get("resourceSpans")
    found: list[tuple[int | float, dict[str, Any]]] = []
    for batch in _items(batches):
        scopes = (
            batch["scopeSpans"]
            if "scopeSpans" in batch
            else batch.get("instrumentationLibrarySpans")
        )
        for scope in _items(scopes):
            for span in _items(scope.get("spans")):
                name = span.get("name")
                start = _nanoseconds(span.get("startTimeUnixNano"))
                end = _nanoseconds(span.get("endTimeUnixNano"))
                if not isinstance(name, str) or not name or start is None or end is None:
                    continue
                if end < start:
                    continue
                found.append((start, {"name": name, "ms": (end - start) / 1_000_000}))
    found.sort(key=lambda pair: pair[0])
    return [span for _, span in found]


def spans_entry(line: Mapping[str, Any], document: Any) -> dict[str, Any]:
    """One entry of a spans file: the line's ``id``, ``run_id`` and ``trace_id``, whether a trace
    with spans was found, and the spans. Without a document, ``found`` is false and ``spans`` is
    empty."""
    spans = reduce_trace(document) if document is not None else []
    return {
        "id": line.get("id"),
        "run_id": line.get("run_id"),
        "trace_id": line.get("trace_id"),
        "found": bool(spans),
        "spans": spans,
    }


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return value if math.isfinite(value) else None


def _trace_ms(entry: Mapping[str, Any] | None) -> dict[str, float] | None:
    """The milliseconds of each name of ``STEP_ROWS`` from a found trace that holds at least one
    span ``agent.<node>``; None when the entry cannot give them."""
    if not entry or not entry.get("found"):
        return None
    spans = entry.get("spans") or []
    named = {f"agent.{node}" for node in NODES}
    if not any(span.get("name") in named for span in spans):
        return None
    result: dict[str, float] = {}
    for row in STEP_ROWS:
        wanted = row if row in INNER else f"agent.{row}"
        result[row] = sum(
            _number(span.get("ms")) or 0 for span in spans if span.get("name") == wanted
        )
    return result


def _steps_ms(line: Mapping[str, Any]) -> dict[str, float | None]:
    """The milliseconds of each node, summed over the line's steps; the inner rows are null."""
    sums = dict.fromkeys(NODES, 0.0)
    for step in line.get("steps") or []:
        node = step.get("node")
        duration = _number(step.get("duration_ms"))
        if node in sums and duration is not None:
            sums[node] += duration
    return {row: sums.get(row) for row in STEP_ROWS}


def step_seconds(
    entry: Mapping[str, Any] | None, line: Mapping[str, Any]
) -> tuple[dict[str, float | None], str]:
    """The seconds of one run for each name of ``STEP_ROWS``, and the source.

    With an entry that was found and holds a span ``agent.<node>``, each node is the sum of its
    spans and each inner row the sum of the spans of that name: the source is ``trace``. Else each
    node is the sum of ``duration_ms`` over the line's steps of that node, the three inner rows
    are null, and the source is ``steps``.
    """
    from_trace = _trace_ms(entry)
    milliseconds: Mapping[str, float | None]
    if from_trace is not None:
        milliseconds, source = from_trace, "trace"
    else:
        milliseconds, source = _steps_ms(line), "steps"
    return {row: None if ms is None else ms / 1000 for row, ms in milliseconds.items()}, source


def method_check(entry: Mapping[str, Any] | None, line: Mapping[str, Any]) -> float | None:
    """The largest difference, in milliseconds, between a node's time from the trace and from the
    line's steps. Null without a trace. D7-16 expects a few milliseconds."""
    from_trace = _trace_ms(entry)
    if from_trace is None:
        return None
    from_steps = _steps_ms(line)
    return max(abs(from_trace[node] - (from_steps[node] or 0.0)) for node in NODES)


def _timed(line: Mapping[str, Any]) -> bool:
    timings = line.get("call_timings")
    return isinstance(timings, list) and len(timings) == len(line.get("calls") or [])


def _model_seconds(line: Mapping[str, Any]) -> tuple[float, float]:
    """The seconds of all the model calls of a timed line, and of those of the step
    ``required_list``."""
    every = of_the_tool = 0.0
    for call, stamp in zip(line["calls"], line["call_timings"], strict=True):
        seconds = (_number(stamp.get("duration_ms")) or 0) / 1000
        every += seconds
        if call.get("step") == TOOL_CALL_STEP:
            of_the_tool += seconds
    return every, of_the_tool


def step_table(
    lines: Sequence[Mapping[str, Any]], entries: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """The table by step over the completed lines, with ``entries`` (spans entries) by id.

    ``rows`` stand in the order of ``STEP_ROWS``. ``total_s`` is the sum of the seven nodes, and a
    share is a row's seconds over it; the inner rows are inside ``rag`` and are not added again, and
    one is null when no run had a trace. ``client_s`` is the sum of the lines' ``seconds``.
    ``model_calls_s``, its share of the nodes' time, and ``tool_s`` (``execute_task`` less the
    calls of the step ``required_list``: the tool's time without its model call) are worked out over
    the lines that have their ``call_timings``, and are null when no line has them.
    ``largest_difference_ms`` is the largest ``method_check`` of the pass, null without a trace.
    """
    totals: dict[str, float | None] = {row: 0.0 if row in NODES else None for row in STEP_ROWS}
    sources = {"trace": 0, "steps": 0}
    client = 0.0
    differences: list[float] = []
    timed: list[tuple[Mapping[str, Any], dict[str, float | None]]] = []
    for item in completed(lines):
        entry = entries.get(item["id"])
        seconds, source = step_seconds(entry, item)
        sources[source] += 1
        client += float(item["seconds"])
        for row, value in seconds.items():
            if value is not None:
                totals[row] = (totals[row] or 0.0) + value
        difference = method_check(entry, item)
        if difference is not None:
            differences.append(difference)
        if _timed(item):
            timed.append((item, seconds))
    total = sum(totals[node] or 0.0 for node in NODES)
    rows = [
        {
            "step": row,
            "seconds": totals[row],
            "share": None if totals[row] is None or total <= 0 else totals[row] / total,
        }
        for row in STEP_ROWS
    ]
    model_calls: float | None = None
    share: float | None = None
    tool: float | None = None
    if timed:
        spent = [_model_seconds(item) for item, _ in timed]
        model_calls = sum(every for every, _ in spent)
        node_total = sum(seconds[node] or 0.0 for _, seconds in timed for node in NODES)
        share = model_calls / node_total if node_total > 0 else None
        tool = sum(seconds["execute_task"] or 0.0 for _, seconds in timed) - sum(
            of_the_tool for _, of_the_tool in spent
        )
    return {
        "rows": rows,
        "total_s": total,
        "source": sources,
        "client_s": client,
        "model_calls_s": model_calls,
        "model_calls_share": share,
        "tool_s": tool,
        "largest_difference_ms": max(differences) if differences else None,
    }


def bottleneck(table: Mapping[str, Any]) -> dict[str, Any]:
    """The node with the most seconds among the seven, with its seconds and its share; a tie goes
    to the earlier node, and a table with no time names nothing."""
    nodes = [row for row in table.get("rows") or [] if row.get("step") in NODES]
    if not nodes or max(row["seconds"] or 0 for row in nodes) <= 0:
        return {"step": None, "seconds": None, "share": None}
    best = max(nodes, key=lambda row: row["seconds"] or 0)
    return {"step": best["step"], "seconds": best["seconds"], "share": best["share"]}
