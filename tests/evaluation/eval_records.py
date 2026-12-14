"""Whole run records of Phase 5's form, hand-made, for the tests of the evaluation writers (07-03).

One function for each shape of the walk-throughs W0, W1, W3, W4 and W5, each returning a fresh dict
with the keys of Phase 5's record, in its order. The inner forms are those of the code of plan 05-05
(``state.py``, ``nodes.py``, ``tools.py``, ``answer.py``): a lookup result row has four keys, and
its category stands on the result, not on the row.

Every text field holds a sentinel word of its own (``SENTINELS``), so a test can look for each of
them in a dumped line. The lookup rows' ``office``, ``how`` and ``address`` are read from the table.
The records are in the hosted form: each call names a provider and a cost. ``package_form`` gives
the form the package's runs have: no provider, no cost, and the package's two model names.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ROWS: list[dict[str, str]] = json.loads(
    (ROOT / "data" / "lookup" / "departments.json").read_text(encoding="utf-8")
)["rows"]

HOSTED_CHAT = "vendor/hosted-chat"
HOSTED_EMBED = "vendor/hosted-embed"
PACKAGE_CHAT = "chat-a"
PACKAGE_EMBED = "embed-a"

SENTINELS: dict[str, str] = {
    "standalone_question": "zzstandalonequestion",
    "answer": "zzanswertext",
    "query": "zzsearchquery",
    "message": "zzretrievalmessage",
    "plan_case": "zzplancase",
    "plan_reason": "zzplanreason",
    "plan_note": "zzplannote",
    "citation_title": "zzcitationtitle",
    "citation_address": "zzcitationaddress",
    "passage_title": "zzpassagetitle",
    "passage_address": "zzpassageaddress",
    "passage_part": "zzpassagepart",
    "passage_heading": "zzpassageheading",
    "passage_text": "zzpassagetext",
    "attribution": "zzattributionline",
    "detail": "zzstepdetail",
    "tool_error": "zztoolerrortext",
}

LIMITS = {
    "max_question_chars": 500,
    "max_tasks": 4,
    "max_rounds": 8,
    "max_model_calls": 12,
    "max_tool_calls": 4,
    "max_evidence": 8,
    "max_task_attempts": 2,
}


def all_sentinels() -> list[str]:
    """Every text a line must not hold: the sentinels and the table's office, how and address."""
    words = list(SENTINELS.values())
    words += [row["office"] for row in ROWS] + [row["how"] for row in ROWS]
    words += sorted({row["address"] for row in ROWS})
    return words


def chunk(source_id: str, number: int) -> str:
    """A chunk id of the form the index gives: the source id, a hyphen and 12 hexadecimal digits."""
    return f"{source_id}-{number:012x}"


def _counters(**counts: int) -> dict[str, int]:
    base = {
        "model_calls": 0,
        "tool_calls": 0,
        "rounds": 0,
        "nothing_relevant": 0,
        "citations_removed": 0,
    }
    base.update(counts)
    return base


def _step(
    n: int,
    node: str,
    outcome: str = "ok",
    *,
    task_id: str | None = None,
    detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "n": n,
        "node": node,
        "task_id": task_id,
        "started_ms": 100.0 * n,
        "duration_ms": 10.5 * n,
        "outcome": outcome,
        "detail": {"note": SENTINELS["detail"]} if detail is None else detail,
    }


def _steps(*nodes: tuple[str, str | None]) -> list[dict[str, Any]]:
    return [_step(n, node, task_id=task_id) for n, (node, task_id) in enumerate(nodes, start=1)]


def _call(step: str, *, outcome: str = "ok", model: str | None = HOSTED_CHAT) -> dict[str, Any]:
    return {
        "step": step,
        "model": model,
        "provider": "HostA" if model else None,
        "outcome": outcome,
        "cost_usd": 0.0001 if outcome != "failed" else None,
    }


def _passage(
    chunk_id: str, source_id: str, *, rank: int, task_id: str, kept: bool, similarity: float
) -> dict[str, Any]:
    return {
        "similarity": similarity,
        "source_id": source_id,
        "chunk_id": chunk_id,
        "title": SENTINELS["passage_title"],
        "address": SENTINELS["passage_address"],
        "part": SENTINELS["passage_part"],
        "heading": SENTINELS["passage_heading"],
        "text": SENTINELS["passage_text"],
        "rank": rank,
        "task_id": task_id,
        "kept": kept,
    }


def _citation(marker: str, chunk_id: str, source_id: str) -> dict[str, Any]:
    return {
        "marker": marker,
        "chunk_id": chunk_id,
        "source_id": source_id,
        "title": SENTINELS["citation_title"],
        "address": SENTINELS["citation_address"],
    }


def _search(task_id: str, found: list[str], kept: list[str], status: str = "found") -> dict:
    return {
        "task_id": task_id,
        "op": "retrieve",
        "query": SENTINELS["query"],
        "category": None,
        "status": "done",
        "attempts": 1,
        "retrieval": {"status": status, "message": SENTINELS["message"], "chunk_ids": found},
        "evidence": kept,
        "tool_input": None,
        "tool_result": None,
        "error": None,
    }


def _verification(*verdicts: tuple[str, str]) -> dict[str, Any]:
    return {
        "tasks": [{"task_id": task_id, "verdict": verdict} for task_id, verdict in verdicts],
        "limits_reached": [],
    }


def _pairs(count: int) -> dict[str, Any]:
    pair = {"model": HOSTED_EMBED, "system_fingerprint": None, "count": count}
    return {"pairs": [pair] if count else [], "last_provider": "HostE" if count else None}


def _record(**changes: Any) -> dict[str, Any]:
    """The 24 keys of Phase 5's record in its order, for a run that did nothing, with changes."""
    record: dict[str, Any] = {
        "run_id": "0123456789abcdef0123456789abcdef",
        "session_id": None,
        "trace_id": "fedcba9876543210fedcba9876543210",
        "outcome": "answered",
        "route": "simple",
        "record_id": None,
        "standalone_question": SENTINELS["standalone_question"],
        "steps": [],
        "calls": [],
        "embeddings_reported": _pairs(0),
        "plan": None,
        "tasks": [],
        "verification": None,
        "retrieved": [],
        "citations": [],
        "answer": SENTINELS["answer"],
        "counters": _counters(),
        "limits": dict(LIMITS),
        "errors": [],
        "cost_usd": None,
        "calls_without_cost": 0,
        "stand_in": False,
        "attribution": None,
        "simulated_events": [],
    }
    record.update(changes)
    return record


def record_w0() -> dict[str, Any]:
    """An invalid request: one refused step with the closed word ``unknown_record``."""
    step = _step(1, "validate", "refused", detail={"reason": "unknown_record"})
    return _record(
        outcome="invalid_request",
        route="invalid",
        record_id="R-99",
        standalone_question=None,
        steps=[step],
        answer=SENTINELS["answer"],
    )


def record_w1() -> dict[str, Any]:
    """A simple question: one search, one kept passage, three calls."""
    c1, c2 = chunk("p02", 1), chunk("p02", 2)
    return _record(
        steps=_steps(
            ("validate", None),
            ("analyse_intent", None),
            ("rag", "t1"),
            ("verify", "t1"),
            ("synthesise", None),
        ),
        calls=[_call("intent"), _call("grade"), _call("synthesise")],
        embeddings_reported=_pairs(1),
        tasks=[_search("t1", [c1, c2], [c1])],
        verification=_verification(("t1", "supported")),
        retrieved=[
            _passage(c1, "p02", rank=1, task_id="t1", kept=True, similarity=0.81),
            _passage(c2, "p02", rank=2, task_id="t1", kept=False, similarity=0.64),
        ],
        citations=[_citation("[1]", c1, "p02")],
        answer=f"{SENTINELS['answer']} [1]",
        counters=_counters(model_calls=3, rounds=1),
        cost_usd=0.00032,
        attribution=SENTINELS["attribution"],
    )


def record_w3() -> dict[str, Any]:
    """Two searches and the check of R-01: the envelope has satisfied, missing and conditional."""
    c1, c2, c3, c4 = (chunk("p01", 1), chunk("p01", 2), chunk("p01", 3), chunk("p03", 4))
    result = {
        "complete": "no",
        "satisfied": [
            {
                "any_of": ["child_birth_certificate"],
                "supplied": "child_birth_certificate",
                "chunk_id": c1,
            },
            {
                "any_of": ["parent_uk_passport", "parent_uk_birth_certificate"],
                "supplied": "parent_uk_passport",
                "chunk_id": c1,
            },
        ],
        "missing": [{"any_of": ["countersignatory_part"], "chunk_id": c3}],
        "conditional": [
            {
                "any_of": ["parents_marriage_certificate"],
                "depends_on": ["parents_married"],
                "chunk_id": c2,
            }
        ],
    }
    check = {
        "task_id": "t3",
        "op": "check_required_documents",
        "query": "",
        "category": None,
        "status": "done",
        "attempts": 1,
        "retrieval": None,
        "evidence": [c1, c2, c3],
        "tool_input": {"supplied": ["child_birth_certificate", "parent_uk_passport"]},
        "tool_result": {
            "status": "ok",
            "result": result,
            "evidence": [c1, c2, c3],
            "error": None,
            "synthetic": True,
        },
        "error": None,
    }
    return _record(
        route="planned",
        record_id="R-01",
        steps=_steps(
            ("validate", None),
            ("analyse_intent", None),
            ("plan", None),
            ("rag", "t1"),
            ("verify", "t1"),
            ("rag", "t2"),
            ("verify", "t2"),
            ("execute_task", "t3"),
            ("verify", "t3"),
            ("synthesise", None),
        ),
        calls=[
            _call("intent"),
            _call("plan"),
            _call("grade"),
            _call("grade"),
            _call("required_list"),
            _call("synthesise"),
        ],
        embeddings_reported=_pairs(2),
        plan={
            "case": SENTINELS["plan_case"],
            "reason": SENTINELS["plan_reason"],
            "repairs": [],
            "notes": [SENTINELS["plan_note"]],
        },
        tasks=[_search("t1", [c1, c4], [c1, c2]), _search("t2", [c3], [c3]), check],
        verification=_verification(("t1", "supported"), ("t2", "supported"), ("t3", "supported")),
        retrieved=[
            _passage(c1, "p01", rank=1, task_id="t1", kept=True, similarity=0.77),
            _passage(c2, "p01", rank=2, task_id="t1", kept=True, similarity=0.7),
            _passage(c4, "p03", rank=3, task_id="t1", kept=False, similarity=0.6),
            _passage(c3, "p01", rank=1, task_id="t2", kept=True, similarity=0.72),
        ],
        citations=[
            _citation("[1]", c1, "p01"),
            {"marker": "[T1]", "task_id": "t3", "tool": "check_required_documents"},
        ],
        answer=f"{SENTINELS['answer']} [1] [T1]",
        counters=_counters(model_calls=6, tool_calls=1, rounds=3),
        cost_usd=0.00071,
        attribution=SENTINELS["attribution"],
    )


def record_w4() -> dict[str, Any]:
    """The lookup of ``paper_form_or_application_check`` (the table's row 7) and one search."""
    row = ROWS[6]
    c1 = chunk("p01", 5)
    rows = [{key: row[key] for key in ("office", "how", "source_id", "address")}]
    evidence = [{"source_id": row["source_id"], "address": row["address"]}]
    lookup = {
        "task_id": "t1",
        "op": "lookup_department",
        "query": "",
        "category": row["category"],
        "status": "done",
        "attempts": 1,
        "retrieval": None,
        "evidence": evidence,
        "tool_input": {"category": row["category"]},
        "tool_result": {
            "status": "ok",
            "result": {"category": row["category"], "rows": rows},
            "evidence": evidence,
            "error": None,
            "synthetic": True,
        },
        "error": None,
    }
    return _record(
        route="planned",
        steps=_steps(
            ("validate", None),
            ("analyse_intent", None),
            ("plan", None),
            ("execute_task", "t1"),
            ("verify", "t1"),
            ("rag", "t2"),
            ("verify", "t2"),
            ("synthesise", None),
        ),
        calls=[_call("intent"), _call("plan"), _call("grade"), _call("synthesise")],
        embeddings_reported=_pairs(1),
        plan={
            "case": SENTINELS["plan_case"],
            "reason": SENTINELS["plan_reason"],
            "repairs": [],
            "notes": [],
        },
        tasks=[lookup, _search("t2", [c1], [c1])],
        verification=_verification(("t1", "supported"), ("t2", "supported")),
        retrieved=[_passage(c1, "p01", rank=1, task_id="t2", kept=True, similarity=0.75)],
        citations=[
            {"marker": "[T1]", "task_id": "t1", "tool": "lookup_department"},
            _citation("[1]", c1, "p01"),
        ],
        answer=f"{SENTINELS['answer']} [T1] [1]",
        counters=_counters(model_calls=4, tool_calls=1, rounds=2),
        cost_usd=0.00045,
        attribution=SENTINELS["attribution"],
    )


def record_w5() -> dict[str, Any]:
    """A question the pages do not answer: nothing relevant, one call, no evidence."""
    return _record(
        outcome="not_enough_evidence",
        steps=_steps(
            ("validate", None),
            ("analyse_intent", None),
            ("rag", "t1"),
            ("verify", "t1"),
            ("synthesise", None),
        ),
        calls=[_call("intent")],
        embeddings_reported=_pairs(1),
        tasks=[_search("t1", [], [], status="nothing_relevant")],
        verification=_verification(("t1", "unsupported")),
        answer=f"Not enough evidence. {SENTINELS['answer']}",
        counters=_counters(model_calls=1, rounds=1, nothing_relevant=1),
        cost_usd=0.00011,
    )


def package_form(record: dict[str, Any]) -> dict[str, Any]:
    """A copy as the package's runs would give it: no provider, no cost, the package's models."""
    form = copy.deepcopy(record)
    for call in form["calls"]:
        call["provider"] = None
        call["cost_usd"] = None
        if call["model"] is not None:
            call["model"] = PACKAGE_CHAT
    form["cost_usd"] = None
    form["calls_without_cost"] = len(form["calls"])
    for pair in form["embeddings_reported"]["pairs"]:
        pair["model"] = PACKAGE_EMBED
    form["embeddings_reported"]["last_provider"] = None
    return form
