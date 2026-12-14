"""Lines of a run file for the tests of the load analysis (plan 07-04).

A line is a plain dict of the form that plan 07-03 writes, with every key that the analysis reads
(``id``, ``attempt``, ``segment``, ``start_s``, ``seconds``, ``error``, ``route``, ``nodes``,
``steps``, ``calls``, ``call_timings``, ``tasks``, ``degraded``, ``repaired``, ``trace_id``,
``run_id``) and the four that the cost and the replies are worked out from (``error_types``,
``cost_usd``, ``calls_without_cost``, ``embeddings_reported``). This module imports nothing of
the package: the analysis reaches its lines as plain dicts.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

SIMPLE_NODES = ("validate", "analyse_intent", "rag", "verify", "synthesise")
TOOL_OPS = ("lookup_department", "check_required_documents")


def call(
    step: str,
    *,
    model: str | None = "chat-a",
    provider: str | None = None,
    outcome: str = "ok",
    cost_usd: float | None = None,
) -> dict[str, Any]:
    """An entry of ``calls``."""
    return {
        "step": step,
        "model": model,
        "provider": provider,
        "outcome": outcome,
        "cost_usd": cost_usd,
    }


def timing(
    step: str,
    duration_ms: float | None,
    *,
    prompt: float | None = None,
    completion: float | None = None,
    read_ms: float | None = None,
    write_ms: float | None = None,
    cached: float | None = None,
) -> dict[str, Any]:
    """An entry of ``call_timings``: the seven keys of D7-15."""
    return {
        "step": step,
        "duration_ms": duration_ms,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "server_prompt_ms": read_ms,
        "server_predicted_ms": write_ms,
        "cached_tokens": cached,
    }


def _nodes(route: str | None, ops: Sequence[str]) -> list[str]:
    if route is None:
        return []
    if route == "invalid":
        return ["validate"]
    if route == "simple":
        return list(SIMPLE_NODES)
    nodes = ["validate", "analyse_intent", "plan"]
    for op in ops or ("retrieve",):
        nodes += ["rag", "verify"] if op == "retrieve" else ["execute_task", "verify"]
    return [*nodes, "synthesise"]


def line(
    id: str,
    *,
    segment: int = 1,
    start_s: float,
    seconds: float,
    error: str | None = None,
    route: str | None = "simple",
    ops: Sequence[str] = (),
    degraded: Sequence[str] = (),
    repaired: int = 0,
    timings: Sequence[dict[str, Any]] | None = None,
    calls: Sequence[dict[str, Any]] = (),
    error_types: Sequence[str] = (),
    cost_usd: float | None = None,
    attempt: int = 1,
    steps: Sequence[tuple[str, float]] | None = None,
) -> dict[str, Any]:
    """One line with every key the analysis reads.

    ``steps`` is a list of ``(node, duration_ms)``; without it each node of the route takes 10 ms.
    ``timings`` None gives a null ``call_timings``.
    """
    pairs = list(steps) if steps is not None else [(node, 10.0) for node in _nodes(route, ops)]
    return {
        "id": id,
        "attempt": attempt,
        "segment": segment,
        "start_s": start_s,
        "seconds": seconds,
        "http_status": 200 if error is None else None,
        "error": error,
        "run_id": f"run-{id}",
        "trace_id": f"trace-{id}",
        "outcome": "answered" if error is None else None,
        "route": route,
        "nodes": [node for node, _ in pairs],
        "steps": [
            {
                "n": number,
                "node": node,
                "task_id": None,
                "duration_ms": duration_ms,
                "outcome": "ok",
                "refusal": None,
            }
            for number, (node, duration_ms) in enumerate(pairs, start=1)
        ],
        "calls": [dict(entry) for entry in calls],
        "call_timings": None if timings is None else [dict(entry) for entry in timings],
        "counters": {},
        "limits": {},
        "error_types": list(error_types),
        "tasks": [
            {
                "task_id": f"t{number}",
                "op": op,
                "category": None,
                "status": "done",
                "attempts": 1,
                "verdict": "supported",
                "retrieval": None,
                "chunk_ids": [],
                "kept": [],
                "tool": None,
            }
            for number, op in enumerate(ops, start=1)
        ],
        "degraded": list(degraded),
        "repaired": repaired,
        "cost_usd": cost_usd,
        "calls_without_cost": 0,
        "stand_in": False,
        "embeddings_reported": {"pairs": [], "last_provider": None},
    }


def fifty() -> list[dict[str, Any]]:
    """50 completed lines L01 to L50 whose seconds are 1 to 50 in a shuffled, fixed order, each
    starting when the one before ended."""
    order = list(range(1, 51))
    random.Random(20261213).shuffle(order)
    lines: list[dict[str, Any]] = []
    clock = 0.0
    for number, seconds in enumerate(order, start=1):
        lines.append(line(f"L{number:02d}", start_s=clock, seconds=float(seconds)))
        clock += seconds
    return lines
