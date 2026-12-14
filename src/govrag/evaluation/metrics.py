"""The arithmetic of a load pass over the lines of its run file (plan 07-04, Task 1; D7-12, S7-01).

Every function reads plain dicts of the form that plan 07-03 writes and imports only ``math``. No
figure is rounded here: rounding is for the tables. A file may hold two lines of one id, when a
pair or a request in flight was sent again; ``counted`` takes the last line of each id, and the
latency figures are worked out on the completed lines alone (an error stands in no percentile).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

METHOD = "nearest-rank"
TOOL_OPS = ("lookup_department", "check_required_documents")


def nearest_rank(values: Sequence[float], p: float) -> float:
    """The value at the position ``max(1, ceil(round(p * n / 100, 9)))`` of the sorted values,
    counted from 1. ``p`` is over 0 and at most 100; no values, or another ``p``, is an error."""
    if not values:
        raise ValueError("there is no value to rank")
    if not 0 < p <= 100:
        raise ValueError("p must be over 0 and at most 100")
    ordered = sorted(values)
    rank = max(1, math.ceil(round(p * len(ordered) / 100, 9)))
    return float(ordered[rank - 1])


def counted(lines: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The last line of each id, in the order the ids first appear."""
    last: dict[Any, dict[str, Any]] = {}
    for item in lines:
        last[item["id"]] = item  # type: ignore[assignment]
    return list(last.values())


def completed(lines: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The counted lines without an error."""
    return [item for item in counted(lines) if item.get("error") is None]


def latency(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``n``, the method, the lowest, the mean, the highest and p50, p95 and p99 of the completed
    lines' seconds. With none, ``n`` is 0 and the seven figures are null."""
    seconds = [float(item["seconds"]) for item in completed(lines)]
    if not seconds:
        return {
            "n": 0,
            "method": METHOD,
            "min_s": None,
            "mean_s": None,
            "max_s": None,
            "p50_s": None,
            "p95_s": None,
            "p99_s": None,
        }
    return {
        "n": len(seconds),
        "method": METHOD,
        "min_s": min(seconds),
        "mean_s": sum(seconds) / len(seconds),
        "max_s": max(seconds),
        "p50_s": nearest_rank(seconds, 50),
        "p95_s": nearest_rank(seconds, 95),
        "p99_s": nearest_rank(seconds, 99),
    }


def medians(
    lines: Sequence[Mapping[str, Any]], groups: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    """Per group of ``groups`` (id to group) the number of completed lines and their nearest-rank
    median. A group without a completed line has ``n`` 0 and a null median; a line whose id is in
    no group is left out."""
    found: dict[str, list[float]] = {name: [] for name in dict.fromkeys(groups.values())}
    for item in completed(lines):
        name = groups.get(item["id"])
        if name is not None:
            found[name].append(float(item["seconds"]))
    return {
        name: {"n": len(values), "median_s": nearest_rank(values, 50) if values else None}
        for name, values in found.items()
    }


def shape(line: Mapping[str, Any]) -> str:
    """What the record shows, not what the query was drawn as: ``invalid``, ``simple``,
    ``planned``, ``planned+<tool op>`` when a task has that op, and ``none`` without a route."""
    route = line.get("route")
    if route in ("invalid", "simple"):
        return str(route)
    if route == "planned":
        for task in line.get("tasks") or []:
            if task.get("op") in TOOL_OPS:
                return f"planned+{task['op']}"
        return "planned"
    return "none"


def running_seconds(lines: Sequence[Mapping[str, Any]]) -> float:
    """The sum, over the segments, of the largest ``start_s + seconds`` of the segment's lines.

    Every line counts, an error's and an earlier attempt's too: the pass was running. What lies
    between a stop and its resume is in no segment, so it is left out.
    """
    ends: dict[Any, float] = {}
    for item in lines:
        segment = item["segment"]
        ends[segment] = max(ends.get(segment, 0.0), float(item["start_s"]) + float(item["seconds"]))
    return sum(ends.values())


def throughput(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The completed queries, the running time, the queries per hour and per minute, and the number
    of segments. With a running time of 0 the two rates are null."""
    done = len(completed(lines))
    running = running_seconds(lines)
    return {
        "completed": done,
        "running_s": running,
        "per_hour": done / running * 3600 if running > 0 else None,
        "per_minute": done / running * 60 if running > 0 else None,
        "segments": len({item["segment"] for item in lines}),
    }


def errors_by_kind(lines: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """The counted lines that ended in an error, by its kind."""
    found: dict[str, int] = {}
    for item in counted(lines):
        kind = item.get("error")
        if kind is not None:
            found[kind] = found.get(kind, 0) + 1
    return found


def degraded_ids(lines: Sequence[Mapping[str, Any]]) -> list[str]:
    """The ids of the completed lines whose ``degraded`` is not empty."""
    return [item["id"] for item in completed(lines) if item.get("degraded")]


def repaired_calls(lines: Sequence[Mapping[str, Any]]) -> int:
    """The repaired calls of the counted lines."""
    return sum(item.get("repaired") or 0 for item in counted(lines))


def first_of_segment(lines: Sequence[Mapping[str, Any]], concurrency: int) -> list[str]:
    """For every segment after the first, the ids of the ``concurrency`` lines that started first.

    They met an empty queue, and the report marks them (D7-25).
    """
    ids: list[str] = []
    for segment in sorted({item["segment"] for item in lines if item["segment"] > 1}):
        members = sorted(
            (item for item in lines if item["segment"] == segment), key=lambda item: item["start_s"]
        )
        ids += [item["id"] for item in members[:concurrency]]
    return ids


def call_errors_by_type(lines: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """The entries of ``error_types`` over the counted lines, by type.

    A call that failed stands here with the type of its error, also in a run that went on and
    completed. With the client's repeats at 0, a 429 or a time limit of the provider is such an
    entry, and the report gives it by its kind (S7-01, items 4 and 5).
    """
    found: dict[str, int] = {}
    for item in counted(lines):
        for kind in item.get("error_types") or []:
            found[kind] = found.get(kind, 0) + 1
    return found


def cost_of(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The cost, the calls and the calls without a cost over every line of the file, earlier
    attempts included, since each was paid. The cost is null when no line has one."""
    costs = [item["cost_usd"] for item in lines if item.get("cost_usd") is not None]
    return {
        "cost_usd": sum(costs) if costs else None,
        "calls": sum(len(item.get("calls") or []) for item in lines),
        "calls_without_cost": sum(item.get("calls_without_cost") or 0 for item in lines),
    }


def replied(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Who answered, over every line: each pair of model and provider of the calls once with its
    number of calls; the embedding pairs summed by model and fingerprint; and the providers the
    embeddings named. All in the order of first appearance (S7-01, item 3)."""
    chat: dict[tuple[Any, Any], int] = {}
    pairs: dict[tuple[Any, Any], int] = {}
    providers: list[Any] = []
    for item in lines:
        for entry in item.get("calls") or []:
            key = (entry.get("model"), entry.get("provider"))
            if key != (None, None):
                chat[key] = chat.get(key, 0) + 1
        reported = item.get("embeddings_reported") or {}
        for pair in reported.get("pairs") or []:
            key = (pair.get("model"), pair.get("system_fingerprint"))
            pairs[key] = pairs.get(key, 0) + (pair.get("count") or 0)
        provider = reported.get("last_provider")
        if provider is not None and provider not in providers:
            providers.append(provider)
    return {
        "chat": [{"model": m, "provider": p, "calls": n} for (m, p), n in chat.items()],
        "embeddings": [
            {"model": m, "system_fingerprint": f, "count": n} for (m, f), n in pairs.items()
        ],
        "embedding_providers": providers,
    }


def pass_summary(
    lines: Sequence[Mapping[str, Any]], *, groups: Mapping[str, str], concurrency: int
) -> dict[str, Any]:
    """The thirteen figures of one pass. ``latency_without_degraded`` is null when no run is
    degraded; ``after_resume`` lists the first queries of every segment after the first."""
    kept = counted(lines)
    done = completed(lines)
    degraded = degraded_ids(lines)
    return {
        "queries": len(kept),
        "completed": len(done),
        "errors": len(kept) - len(done),
        "errors_by_kind": errors_by_kind(lines),
        "call_errors_by_type": call_errors_by_type(lines),
        "degraded": degraded,
        "repaired_calls": repaired_calls(lines),
        "latency": latency(lines),
        "latency_without_degraded": latency([i for i in done if not i.get("degraded")])
        if degraded
        else None,
        "medians": medians(lines, groups),
        "throughput": throughput(lines),
        "after_resume": first_of_segment(lines, concurrency),
        "cost_usd": cost_of(lines),
    }
