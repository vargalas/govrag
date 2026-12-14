"""The model calls of a pass: P, G, the wait, the spread of G, the bound of a call and the limit a
pass needs (plan 07-04, Task 2; D7-13, D7-15, D7-24).

A row is one call of one counted line: its seconds, its tokens and, where the reply carried them,
the server's own reading and writing times. The wait of a call is its duration less those two, the
queue at 4 at once. A reply of a hosted server holds no server times (S7-01, item 9), so there
``rates`` gives null and ``split`` puts every second under ``unknown_s``. No figure is rounded here
but the limit a pass needs, which is a whole number of hundreds of seconds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from govrag.evaluation.metrics import counted, nearest_rank

# A reply shorter than this says nothing about G: one short reply should not decide whether the
# latency figures count as disturbed (the planner's call, D7-24).
MIN_TOKENS_FOR_G = 20


def _seconds(milliseconds: float | None) -> float:
    return (milliseconds or 0) / 1000


def call_rows(lines: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per call of each counted line whose ``call_timings`` is a list as long as its
    ``calls``. ``wait_ms`` is the duration less the server's two times, 0 when that is negative,
    and null when a server time is null."""
    rows: list[dict[str, Any]] = []
    for item in counted(lines):
        calls = item.get("calls") or []
        stamps = item.get("call_timings")
        if not isinstance(stamps, list) or len(stamps) != len(calls):
            continue
        for entry, stamp in zip(calls, stamps, strict=True):
            duration = stamp.get("duration_ms")
            read = stamp.get("server_prompt_ms")
            write = stamp.get("server_predicted_ms")
            known = duration is not None and read is not None and write is not None
            rows.append(
                {
                    "id": item["id"],
                    "step": entry.get("step"),
                    "outcome": entry.get("outcome"),
                    "duration_ms": duration,
                    "prompt_tokens": stamp.get("prompt_tokens"),
                    "completion_tokens": stamp.get("completion_tokens"),
                    "cached_tokens": stamp.get("cached_tokens"),
                    "read_ms": read,
                    "write_ms": write,
                    "wait_ms": max(0, duration - read - write) if known else None,
                }
            )
    return rows


def lines_without_timings(lines: Sequence[Mapping[str, Any]]) -> list[str]:
    """The ids of the counted lines whose ``call_timings`` is null or of another length."""
    return [
        item["id"]
        for item in counted(lines)
        if not isinstance(item.get("call_timings"), list)
        or len(item["call_timings"]) != len(item.get("calls") or [])
    ]


def _has_server_times(row: Mapping[str, Any]) -> bool:
    return row.get("read_ms") is not None and row.get("write_ms") is not None


def _with_server_times(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in rows if _has_server_times(r)]


def rates(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """P and G over the rows that have both server times: P is the sum of the prompt tokens that
    were read (those not cached) over the sum of the reading seconds, G the sum of the written
    tokens over the sum of the writing seconds. Null where no row has them."""
    both = _with_server_times(rows)
    read_s = sum(_seconds(r["read_ms"]) for r in both)
    write_s = sum(_seconds(r["write_ms"]) for r in both)
    read_tokens = sum((r.get("prompt_tokens") or 0) - (r.get("cached_tokens") or 0) for r in both)
    written = sum(r.get("completion_tokens") or 0 for r in both)
    return {
        "calls": len(rows),
        "with_server_times": len(both),
        "P": read_tokens / read_s if read_s > 0 else None,
        "G": written / write_s if write_s > 0 else None,
    }


def by_step(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per step, in the order of first appearance: the calls, every row's seconds, the seconds of
    the parts that the rows have, and P and G."""
    result: dict[str, dict[str, Any]] = {}
    for step in dict.fromkeys(r.get("step") for r in rows):
        group = [r for r in rows if r.get("step") == step]
        found = rates(group)
        result[step] = {
            "calls": len(group),
            "seconds": sum(_seconds(r.get("duration_ms")) for r in group),
            "read_s": sum(_seconds(r.get("read_ms")) for r in group),
            "write_s": sum(_seconds(r.get("write_ms")) for r in group),
            "wait_s": sum(_seconds(r.get("wait_ms")) for r in group),
            "P": found["P"],
            "G": found["G"],
        }
    return result


def split(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The total seconds of the calls and the part of it spent reading, writing and waiting, with
    the calls that have no server times under ``unknown_s``, and each as a share of the total."""
    both = _with_server_times(rows)
    total = sum(_seconds(r.get("duration_ms")) for r in rows)
    parts = {
        "read": sum(_seconds(r["read_ms"]) for r in both),
        "write": sum(_seconds(r["write_ms"]) for r in both),
        "wait": sum(_seconds(r.get("wait_ms")) for r in both),
        "unknown": sum(_seconds(r.get("duration_ms")) for r in rows if not _has_server_times(r)),
    }
    result: dict[str, Any] = {"total_s": total}
    for name, seconds in parts.items():
        result[f"{name}_s"] = seconds
    for name, seconds in parts.items():
        result[f"{name}_share"] = seconds / total if total > 0 else None
    return result


def g_spread(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """G per call (written tokens over writing seconds) for the calls with server times and at
    least ``MIN_TOKENS_FOR_G`` written tokens: their number, median, 10th and 90th percentile,
    and the spread, the larger of ``median - low`` and ``high - median`` over the median."""
    values = [
        r["completion_tokens"] / _seconds(r["write_ms"])
        for r in rows
        if r.get("write_ms")
        and r.get("completion_tokens") is not None
        and r["completion_tokens"] >= MIN_TOKENS_FOR_G
    ]
    if not values:
        return {"calls": 0, "median": None, "low": None, "high": None, "spread": None}
    median, low, high = (nearest_rank(values, p) for p in (50, 10, 90))
    spread = max(median - low, high - median) / median if median > 0 else None
    return {"calls": len(values), "median": median, "low": low, "high": high, "spread": spread}


def bound_s(*, context: int, cap: int, P: float, G: float) -> float:
    """The longest one call can take: ``(context - cap) / P + cap / G`` seconds (D7-13)."""
    if not (isinstance(P, int | float) and P > 0 and isinstance(G, int | float) and G > 0):
        raise ValueError("P and G must be over 0")
    return (context - cap) / P + cap / G


def required_limit_s(concurrency: int, bound: float) -> int:
    """The time limit a pass needs: ``concurrency * bound * 1.25``, rounded to the nearest 100
    seconds with a half going up. D7-13 names 700 s and 2,700 s on the container check's figures
    (2,707 s unrounded for 4 at once); the package is configured with the rounded figure, so the
    preflight compares with it."""
    if concurrency < 1 or not bound > 0:
        raise ValueError("the concurrency must be at least 1 and the bound over 0")
    return int(math.floor(concurrency * bound * 1.25 / 100 + 0.5) * 100)
