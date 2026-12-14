"""Lines of the shapes of Phase 5's walk-throughs W0 to W6, for the tests of the checks (07-02).

A line is what plan 07-03 writes for one finished request; the answer row is the line of
``answers.jsonl`` with the same id. Each ``line_w`` function returns a fresh ``(line, answer_row)``
pair that a test may change. The nodes, the calls and the counters are those of the table of the
walk-throughs in 05-05-PLAN.md. Chunk ids have the form ``p01-`` and twelve hexadecimal digits.
The answers hold made-up sentences with the marker of each citation; no real answer is copied.
"""

from __future__ import annotations

from typing import Any

FIXED_ANSWERS = {"unknown_record": "fixed text A", "blank_question": "fixed text B"}
CHECK_R01 = {
    "status": "ok",
    "category": None,
    "rows": [],
    "complete": "no",
    "satisfied": [["birth_or_adoption_certificate"], ["printed_photos"]],
    "missing": [
        [
            "parent_uk_birth_certificate",
            "parent_registration_or_naturalisation_certificate",
            "parent_british_passport",
            "parent_immigration_status_evidence",
        ],
        ["countersignatory_part"],
    ],
    "conditional": [
        {"any_of": ["parents_marriage_certificate"], "depends_on": ["parent_document_is_fathers"]}
    ],
    "sources": ["p01"],
}
LOOKUP_ROW_7 = {
    "status": "ok",
    "category": "paper_form_or_application_check",
    "rows": [7],
    "complete": None,
    "satisfied": [],
    "missing": [],
    "conditional": [],
    "sources": ["p14"],
}


def chunk_id(source_id: str, number: int = 1) -> str:
    return f"{source_id}-{number:012x}"


def step(n: int, node: str, task_id: str | None = None, *, outcome: str = "ok") -> dict[str, Any]:
    refusal = "unknown_record" if outcome == "refused" else None
    return {
        "n": n,
        "node": node,
        "task_id": task_id,
        "duration_ms": 10 * n,
        "outcome": outcome,
        "refusal": refusal,
    }


def call(kind: str, outcome: str = "ok") -> dict[str, Any]:
    return {
        "step": kind,
        "model": "test-model",
        "provider": None,
        "outcome": outcome,
        "cost_usd": None,
    }


def search_task(
    task_id: str, source_id: str | None, *, verdict: str = "supported"
) -> dict[str, Any]:
    chunks = [chunk_id(source_id)] if source_id else []
    return {
        "task_id": task_id,
        "op": "search",
        "category": None,
        "status": "done",
        "attempts": 1,
        "verdict": verdict,
        "retrieval": "ok" if chunks else "nothing_relevant",
        "chunk_ids": chunks,
        "kept": chunks,
        "tool": None,
    }


def tool_task(task_id: str, op: str, tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "op": op,
        "category": tool["category"],
        "status": "done",
        "attempts": 1,
        "verdict": "supported",
        "retrieval": None,
        "chunk_ids": [],
        "kept": [],
        "tool": tool,
    }


def passage(task_id: str, source_id: str, *, kept: bool = True) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "chunk_id": chunk_id(source_id),
        "source_id": source_id,
        "similarity": 0.7,
        "rank": 1,
        "kept": kept,
    }


def passage_citation(marker: int, source_id: str) -> dict[str, Any]:
    return {"marker": f"[{marker}]", "chunk_id": chunk_id(source_id), "source_id": source_id}


def tool_citation(marker: int, task_id: str, op: str) -> dict[str, Any]:
    return {"marker": f"[T{marker}]", "task_id": task_id, "tool": op}


def planned_steps(searches: int, tools: int = 0) -> list[dict[str, Any]]:
    """The steps of a planned run with ``searches`` searches and ``tools`` tool tasks."""
    pairs = [("rag", f"s{n}") for n in range(1, searches + 1)]
    pairs += [("execute_task", f"x{n}") for n in range(1, tools + 1)]
    nodes = ["validate", "analyse_intent", "plan"]
    task_ids: list[str | None] = [None, None, None]
    for node, task_id in pairs:
        nodes += [node, "verify"]
        task_ids += [task_id, task_id]
    nodes.append("synthesise")
    task_ids.append(None)
    return [
        step(n, node, task)
        for n, (node, task) in enumerate(zip(nodes, task_ids, strict=True), start=1)
    ]


def _line(
    outcome: str,
    route: str,
    steps: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    retrieved: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    *,
    tool_calls: int = 0,
    rounds: int = 0,
    nothing_relevant: int = 0,
) -> dict[str, Any]:
    return {
        "id": "Q1",
        "error": None,
        "outcome": outcome,
        "route": route,
        "nodes": [s["node"] for s in steps],
        "steps": steps,
        "calls": calls,
        "counters": {
            "model_calls": len(calls),
            "tool_calls": tool_calls,
            "rounds": rounds,
            "nothing_relevant": nothing_relevant,
            "citations_removed": 0,
        },
        "tasks": tasks,
        "citations": citations,
        "retrieved": retrieved,
        "degraded": [],
        "repaired": 0,
    }


def _row(answer: str, citations: list[dict[str, Any]], standalone: str = "") -> dict[str, Any]:
    return {
        "id": "Q1",
        "attempt": 1,
        "run_id": "0123456789abcdef0123456789abcdef",
        "answer": answer,
        "standalone_question": standalone,
        "citations": [dict(c) for c in citations],
        "attribution": None,
    }


def _simple(answer: str, standalone: str) -> tuple[dict[str, Any], dict[str, Any]]:
    steps = [
        step(1, "validate"),
        step(2, "analyse_intent"),
        step(3, "rag", "t1"),
        step(4, "verify", "t1"),
        step(5, "synthesise"),
    ]
    calls = [call("intent"), call("grade"), call("synthesise")]
    citations = [passage_citation(1, "p02")]
    line = _line(
        "answered",
        "simple",
        steps,
        calls,
        [search_task("t1", "p02")],
        [passage("t1", "p02")],
        citations,
        rounds=1,
    )
    return line, _row(answer, citations, standalone)


def line_w0() -> tuple[dict[str, Any], dict[str, Any]]:
    """Invalid: one step, ``validate``, refused with the reason ``unknown_record``."""
    steps = [step(1, "validate", outcome="refused")]
    line = _line("invalid_request", "invalid", steps, [], [], [], [])
    return line, _row(FIXED_ANSWERS["unknown_record"], [])


def line_w1() -> tuple[dict[str, Any], dict[str, Any]]:
    """Simple: three calls, one citation into p02."""
    return _simple("You need your old passport [1].", "What do I need to renew an adult passport?")


def line_w2() -> tuple[dict[str, Any], dict[str, Any]]:
    """Planned, three searches."""
    steps = planned_steps(3)
    calls = [call("intent"), call("plan"), call("grade"), call("grade"), call("grade")]
    calls.append(call("synthesise"))
    tasks = [search_task("s1", "p02"), search_task("s2", "p03"), search_task("s3", "p10")]
    retrieved = [passage("s1", "p02"), passage("s2", "p03"), passage("s3", "p10")]
    citations = [passage_citation(1, "p02"), passage_citation(2, "p03")]
    line = _line("answered", "planned", steps, calls, tasks, retrieved, citations, rounds=3)
    return line, _row("Send your old passport [1] and your photos [2].", citations)


def line_w3() -> tuple[dict[str, Any], dict[str, Any]]:
    """Planned: two searches and the check of R-01, with a marker to the tool's task."""
    steps = planned_steps(2, 1)
    calls = [call("intent"), call("plan"), call("grade"), call("grade")]
    calls += [call("required_list"), call("synthesise")]
    tasks = [
        search_task("s1", "p01"),
        search_task("s2", "p05"),
        tool_task("x1", "check_required_documents", dict(CHECK_R01)),
    ]
    retrieved = [passage("s1", "p01"), passage("s2", "p05")]
    citations = [passage_citation(1, "p01"), tool_citation(1, "x1", "check_required_documents")]
    line = _line(
        "answered", "planned", steps, calls, tasks, retrieved, citations, tool_calls=1, rounds=3
    )
    return line, _row("A parent's document and a countersignatory are missing [1] [T1].", citations)


def line_w4() -> tuple[dict[str, Any], dict[str, Any]]:
    """Planned: the lookup of row 7 first, then one search."""
    nodes = ["validate", "analyse_intent", "plan", "execute_task", "verify", "rag", "verify"]
    task_ids = [None, None, None, "x1", "x1", "s1", "s1"]
    steps = [
        step(n, node, task)
        for n, (node, task) in enumerate(zip(nodes, task_ids, strict=True), start=1)
    ]
    steps.append(step(len(steps) + 1, "synthesise"))
    calls = [call("intent"), call("plan"), call("grade"), call("synthesise")]
    tasks = [
        tool_task("x1", "lookup_department", dict(LOOKUP_ROW_7)),
        search_task("s1", "p14"),
    ]
    citations = [tool_citation(1, "x1", "lookup_department"), passage_citation(1, "p14")]
    line = _line(
        "answered",
        "planned",
        steps,
        calls,
        tasks,
        [passage("s1", "p14")],
        citations,
        tool_calls=1,
        rounds=2,
    )
    return line, _row("The Post Office checks the form [T1] for a fee [1].", citations)


def line_w5() -> tuple[dict[str, Any], dict[str, Any]]:
    """Simple, ``not_enough_evidence``: one call, nothing retrieved above the floor, no citation."""
    steps = [
        step(1, "validate"),
        step(2, "analyse_intent"),
        step(3, "rag", "t1"),
        step(4, "verify", "t1"),
        step(5, "synthesise"),
    ]
    line = _line(
        "not_enough_evidence",
        "simple",
        steps,
        [call("intent")],
        [search_task("t1", None, verdict="unsupported")],
        [],
        [],
        rounds=1,
        nothing_relevant=1,
    )
    return line, _row("Not enough evidence. The guidance does not cover this.", [])


def line_w6() -> tuple[dict[str, Any], dict[str, Any]]:
    """As W1, with a standalone question: a follow-up in the session of an earlier question."""
    return _simple(
        "A child passport needs the child's photos [1].",
        "What do I need for a child passport?",
    )
