"""Hand-written run records for the interface's tests (plan 06-06, Task 2).

Each function returns a fresh, full record with the 26 keys of ``RECORD_KEYS``, shaped like a
walk-through of 05-05 and 06-CONTEXT (UI-W0 to UI-W6) and written from the record notes of 05-04
and 05-05: the 24 keys of ``govrag.agent.runrecord``, then ``simulated_runtime`` (06-04) and
``call_timings`` (06-10). Nothing here imports the agent, the retrieval, the database or the model
client; plan 06-08 compares these records with the ones the built workflow writes.

The hostile run uses the names ``x.example`` and ``evil.example`` only.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from govrag.corpus.sources import ATTRIBUTION
from govrag.doctoral import incident_for

RECORD_KEYS = (
    "run_id",
    "session_id",
    "trace_id",
    "outcome",
    "route",
    "record_id",
    "standalone_question",
    "steps",
    "calls",
    "embeddings_reported",
    "plan",
    "tasks",
    "verification",
    "retrieved",
    "citations",
    "answer",
    "counters",
    "limits",
    "errors",
    "cost_usd",
    "calls_without_cost",
    "stand_in",
    "attribution",
    "simulated_events",
    "simulated_runtime",
    "call_timings",
)
STEP_KEYS = ("n", "node", "task_id", "started_ms", "duration_ms", "outcome", "detail")
TASK_KEYS = (
    "task_id",
    "op",
    "query",
    "category",
    "status",
    "attempts",
    "retrieval",
    "evidence",
    "tool_input",
    "tool_result",
    "error",
)
PASSAGE_KEYS = (
    "similarity",
    "source_id",
    "chunk_id",
    "title",
    "address",
    "part",
    "heading",
    "text",
    "rank",
    "task_id",
    "kept",
)
CALL_KEYS = ("step", "model", "provider", "outcome", "cost_usd")
CALL_TIMING_KEYS = (
    "step",
    "duration_ms",
    "prompt_tokens",
    "completion_tokens",
    "server_prompt_ms",
    "server_predicted_ms",
    "cached_tokens",
)
INCIDENT_KEYS = ("run_id", "step", "scenario", "policy_label", "outcome", "simulated")

CHAT_MODEL = "google/gemma-4-26b-a4b-it"
EMBED_MODEL = "baai/bge-m3"
PROVIDER = "deepinfra"
STAND_IN_MODEL = "govrag-dummy"
LIMITS = {
    "max_question_chars": 1000,
    "max_tasks": 4,
    "max_rounds": 6,
    "max_model_calls": 10,
    "max_tool_calls": 4,
    "max_evidence": 6,
    "max_task_attempts": 2,
}
COUNTERS = ("model_calls", "tool_calls", "rounds", "nothing_relevant", "citations_removed")
FIXED_ANSWER = "Not enough evidence. The guidance in this corpus does not cover this question."
LIMIT_NOTE = "A limit of this run was reached, so some parts were not looked up."
TOO_LONG = "The question is longer than 1000 characters."
FAILURES = ("answer_failed", "model_unavailable", "backend_unavailable")
ERROR_TYPES = {"model_unavailable": "APIConnectionError", "backend_unavailable": "OperationalError"}
GOV = "https://www.gov.uk"

# The hostile run: each text field holds a made-up word of its own and a hostile piece, in turn.
HOSTILE_PIECES = (
    "[1]: https://evil.example/a",
    "![a](https://evil.example/p.png)",
    "<script>alert(1)</script>",
    "https://evil.example/x",
)
HOSTILE_ADDRESSES = (
    "javascript:alert(1)",
    "https://evil.example/a",
    "https://www.gov.uk.evil.example/a",
)
_HOSTILE_FIELDS = (
    "standalone",
    "answer",
    "case",
    "planreason",
    "embedmodel",
    "fingerprint",
    "embedprovider",
    "attribution",
    "queryone",
    "querytwo",
    "querythree",
    "category",
    "messageone",
    "messagetwo",
    "supplied",
    "anyof",
    "dependson",
    "satisfied",
    "missing",
    *(f"{field}{letter}" for field in ("title", "part", "heading", "text") for letter in "abcde"),
    "citetitlea",
    "citetitleb",
    "citetitlec",
    "callmodel",
    "callprovider",
    "scenario",
    "policy",
    "incidentoutcome",
)
SENTINELS = tuple(f"zq{field}xv" for field in _HOSTILE_FIELDS)

_QUESTIONS: dict[str, str] = {}
Say = Callable[[str, Any], Any]


def _hex(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()[:32]


def _session(name: str) -> str:
    digits = _hex(f"session:{name}")
    return f"{digits[:8]}-{digits[8:12]}-4{digits[13:16]}-a{digits[17:20]}-{digits[20:]}"


def _plain(field: str, default: Any) -> Any:
    return default


def _hostile(field: str, default: Any) -> str:
    index = _HOSTILE_FIELDS.index(field)
    return f"{SENTINELS[index]} {HOSTILE_PIECES[index % len(HOSTILE_PIECES)]}"


def _steps(*rows: tuple[str, str | None, float, str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    clock = 0.0
    for n, (node, task_id, duration_ms, outcome, detail) in enumerate(rows, start=1):
        steps.append(
            {
                "n": n,
                "node": node,
                "task_id": task_id,
                "started_ms": round(clock, 1),
                "duration_ms": float(duration_ms),
                "outcome": outcome,
                "detail": dict(detail),
            }
        )
        clock += duration_ms + 3.0
    return steps


def _passage(
    source_id: str,
    title: str,
    address: str,
    part: str | None,
    heading: str,
    text: str,
    *,
    similarity: float,
    rank: int,
    task_id: str,
    kept: bool,
) -> dict[str, Any]:
    return {
        "similarity": similarity,
        "source_id": source_id,
        "chunk_id": f"{source_id}-{_hex(f'{source_id}:{rank}:{task_id}:{similarity}')[:12]}",
        "title": title,
        "address": address,
        "part": part,
        "heading": heading,
        "text": text,
        "rank": rank,
        "task_id": task_id,
        "kept": kept,
    }


def _task(
    task_id: str,
    op: str,
    query: str | None,
    *,
    category: str | None = None,
    status: str = "done",
    attempts: int = 1,
    passages: Sequence[Mapping[str, Any]] | None = None,
    message: str = "",
    tool_input: Any = None,
    tool_result: Any = None,
    error: str | None = None,
) -> dict[str, Any]:
    retrieval = None
    evidence: list[str] = []
    if passages is not None:
        retrieval = {
            "status": "found" if passages else "nothing_relevant",
            "message": message,
            "chunk_ids": [passage["chunk_id"] for passage in passages],
        }
        evidence = [passage["chunk_id"] for passage in passages if passage["kept"]]
    if isinstance(tool_result, Mapping):
        evidence = list(tool_result.get("evidence") or [])
    return {
        "task_id": task_id,
        "op": op,
        "query": query,
        "category": category,
        "status": status,
        "attempts": attempts,
        "retrieval": retrieval,
        "evidence": evidence,
        "tool_input": tool_input,
        "tool_result": tool_result,
        "error": error,
    }


def _call(
    step: str,
    cost: float | None,
    *,
    model: Any = CHAT_MODEL,
    provider: Any = PROVIDER,
    outcome: str = "ok",
) -> dict[str, Any]:
    return {
        "step": step,
        "model": model,
        "provider": provider,
        "outcome": outcome,
        "cost_usd": cost,
    }


def _timings(calls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "step": call["step"],
            "duration_ms": 700.0 + 110.0 * n,
            "prompt_tokens": 900 + 40 * n,
            "completion_tokens": 60 + 15 * n,
            "server_prompt_ms": None,
            "server_predicted_ms": None,
            "cached_tokens": None,
        }
        for n, call in enumerate(calls)
        if call["outcome"] != "failed"
    ]


def _cite(marker: str, passage: Mapping[str, Any], say: Say = _plain, field: str = "") -> dict:
    return {
        "marker": marker,
        "chunk_id": passage["chunk_id"],
        "source_id": passage["source_id"],
        "title": say(field, passage["title"]) if field else passage["title"],
        "address": passage["address"],
    }


def _counters(model_calls: int = 0, tool_calls: int = 0, rounds: int = 0) -> dict[str, int]:
    return dict(zip(COUNTERS, (model_calls, tool_calls, rounds, 0, 0), strict=True))


def _record(name: str, question: str, *, kinds: Sequence[str] = (), **values: Any) -> dict:
    """A full record in the order of ``RECORD_KEYS``; ``kinds`` are the steps of the incidents."""
    run_id = _hex(f"run:{name}")
    calls = values.get("calls", [])
    costs = [call["cost_usd"] for call in calls]
    record: dict[str, Any] = {
        "run_id": run_id,
        "session_id": _session(name),
        "trace_id": _hex(f"trace:{name}"),
        "outcome": "answered",
        "route": "simple",
        "record_id": None,
        "standalone_question": None,
        "steps": [],
        "calls": calls,
        "embeddings_reported": {"pairs": [], "last_provider": None},
        "plan": None,
        "tasks": [],
        "verification": None,
        "retrieved": [],
        "citations": [],
        "answer": "",
        "counters": _counters(model_calls=len(calls)),
        "limits": dict(LIMITS),
        "errors": [],
        "cost_usd": round(float(sum(cost for cost in costs if cost is not None)), 6),
        "calls_without_cost": sum(1 for cost in costs if cost is None),
        "stand_in": False,
        "attribution": None,
        "simulated_events": [incident_for(run_id, kind) for kind in kinds],
        "simulated_runtime": "reported",
        "call_timings": _timings(calls),
    }
    unknown = set(values) - set(record)
    if unknown:
        raise KeyError(f"not keys of a record: {sorted(unknown)}")
    record.update(values)
    if record["retrieved"] and "attribution" not in values:
        record["attribution"] = ATTRIBUTION
    _QUESTIONS[run_id] = question
    return {key: record[key] for key in RECORD_KEYS}


def _embeddings(
    count: int, model: Any = EMBED_MODEL, fingerprint: Any = None, provider: Any = PROVIDER
) -> dict[str, Any]:
    pairs = [{"model": model, "system_fingerprint": fingerprint, "count": count}] if count else []
    return {"pairs": pairs, "last_provider": provider if count else None}


def question_of(record: object) -> str:
    """The question that was asked in the run of ``record``, as the page held it."""
    if not isinstance(record, Mapping):
        return ""
    run_id = record.get("run_id")
    return _QUESTIONS.get(run_id, "") if isinstance(run_id, str) else ""


# --- the simple route: W1, W6 and their variants ----------------------------------------------

W1_QUESTION = "What do I need to renew an adult passport?"
W1_NODES = ("validate", "analyse_intent", "rag", "verify", "synthesise")
_CALL_OF_NODE = {
    "analyse_intent": "intent",
    "plan": "plan",
    "verify": "grade",
    "synthesise": "synthesise",
}
_KIND_OF_NODE = {
    "analyse_intent": "route",
    "rag": "retrieve",
    "execute_task": "tool",
    "synthesise": "generate",
}


def _w1_passages() -> list[dict[str, Any]]:
    return [
        _passage(
            "p02",
            "Renew or replace your adult passport",
            f"{GOV}/renew-adult-passport/renew",
            "Renew",
            "What you need",
            "You need your old passport and a new photo of yourself.",
            similarity=0.82,
            rank=1,
            task_id="t1",
            kept=True,
        ),
        _passage(
            "p07",
            "Get a passport photo",
            f"{GOV}/photos-for-passports/rules-for-digital-photos",
            "Digital photos",
            "Rules for digital photos",
            "A digital photo must be clear, in focus and taken in the last month.",
            similarity=0.74,
            rank=2,
            task_id="t1",
            kept=True,
        ),
        _passage(
            "p02",
            "Renew or replace your adult passport",
            f"{GOV}/renew-adult-passport",
            "Overview",
            "How long it takes",
            "Allow up to 3 weeks when you renew from the UK.",
            similarity=0.69,
            rank=3,
            task_id="t1",
            kept=False,
        ),
        _passage(
            "p09",
            "Passport fees",
            f"{GOV}/passport-fees",
            None,
            "Fees in the UK",
            "The fee depends on how you apply.",
            similarity=0.58,
            rank=4,
            task_id="t1",
            kept=False,
        ),
    ]


def _simple(
    name: str,
    question: str,
    standalone: str,
    answer: str,
    *,
    failure: tuple[str, str] | None = None,
    **values: Any,
) -> dict[str, Any]:
    """A W1-shaped run; ``failure`` is the node and the outcome of a run that failed."""
    passages = _w1_passages()
    rows: list[tuple[str, str | None, float, str, dict[str, Any]]] = [
        ("validate", None, 2, "ok", {}),
        ("analyse_intent", None, 820, "ok", {"route": "simple"}),
        ("rag", "t1", 410, "ok", {"status": "found", "passages": 4}),
        ("verify", "t1", 1310, "ok", {"kept": 2, "dropped": 2}),
        ("synthesise", None, 2900, "ok", {"passages": 2, "tool_results": 0, "result": "answered"}),
    ]
    calls = [_call("intent", 0.00021), _call("grade", 0.00034), _call("synthesise", 0.00052)]
    outcome = "answered"
    errors: list[dict[str, Any]] = []
    citations = [_cite("[1]", passages[0]), _cite("[2]", passages[1])]
    if failure is not None:
        node, outcome = failure
        at = W1_NODES.index(node)
        if outcome == "answer_failed":
            if node != "synthesise":
                raise ValueError("an answer fails at the node synthesise only")
            rows[at] = (
                "synthesise",
                None,
                5100,
                "fallback",
                {"passages": 2, "tool_results": 0, "fallback": "check", "result": "answer_failed"},
            )
            calls = calls[:2] + [
                _call("synthesise", 0.00049, outcome="invalid"),
                _call("synthesise", 0.00051, outcome="invalid"),
            ]
        else:
            error_type = ERROR_TYPES[outcome]
            rows = rows[:at] + [(node, rows[at][1], 240, "failed", {"error_type": error_type})]
            calls = [
                call
                for call in calls
                if call["step"] in {_CALL_OF_NODE.get(row[0]) for row in rows[:at]}
            ]
            if outcome == "model_unavailable" and node in _CALL_OF_NODE:
                calls.append(
                    _call(_CALL_OF_NODE[node], None, model=None, provider=None, outcome="failed")
                )
            errors = [{"node": node, "error_type": error_type}]
        answer, citations = "", []
    steps = _steps(*rows)
    ran = [step["node"] for step in steps if step["outcome"] != "failed"]
    retrieved = passages if "rag" in ran else []
    if "verify" not in ran:
        for passage in retrieved:
            passage["kept"] = False
    task = _task(
        "t1",
        "retrieve",
        standalone,
        passages=retrieved if "rag" in ran else None,
        message="Found 4 passages." if "rag" in ran else "",
    )
    fields: dict[str, Any] = {
        "outcome": outcome,
        "route": "simple",
        "standalone_question": standalone if "analyse_intent" in ran else None,
        "steps": steps,
        "calls": calls,
        "embeddings_reported": _embeddings(1 if "rag" in ran else 0),
        "tasks": [task] if "analyse_intent" in ran else [],
        "verification": (
            {"tasks": [{"task_id": "t1", "verdict": "supported"}], "limits_reached": []}
            if "verify" in ran
            else None
        ),
        "retrieved": retrieved,
        "citations": citations,
        "answer": answer,
        "counters": _counters(model_calls=len(calls), rounds=1 if "rag" in ran else 0),
        "errors": errors,
    }
    kinds = [_KIND_OF_NODE[node] for node in ran if node in _KIND_OF_NODE]
    fields.update(values)
    return _record(name, question, kinds=fields.pop("kinds", kinds), **fields)


W1_ANSWER = (
    "To renew an adult passport, you need your old passport [1] and a new photo that meets "
    "the rules [2].\n\n- Renew online or with a paper form [1].\n- **Check the photo rules** "
    "before you take it [2]."
)


def w1() -> dict[str, Any]:
    """UI-W1: simple, answered, two cited passages and three incidents. The question was asked
    with extra white space; the rewritten question is the same words."""
    return _simple("w1", f"  {W1_QUESTION}\n", W1_QUESTION, W1_ANSWER)


def w6() -> dict[str, Any]:
    """UI-W6: a follow-up that the intent analysis rewrote into a question of its own."""
    return _simple(
        "w6",
        "And how long does that take?",
        "How long does it take to renew an adult passport?",
        "Allow up to 3 weeks when you renew from the UK [1].",
    )


def failed(node: str = "synthesise", outcome: str = "answer_failed") -> dict[str, Any]:
    """A W1-shaped run that ended at ``node`` with ``outcome``: a raised error for
    ``model_unavailable`` and ``backend_unavailable`` (the step ``failed``, an entry of
    ``errors``), a failed answer check for ``answer_failed`` (the step ``fallback``, no error)."""
    if outcome not in FAILURES:
        raise ValueError(f"the outcome must be one of {', '.join(FAILURES)}")
    return _simple(
        f"failed:{node}:{outcome}", W1_QUESTION, W1_QUESTION, "", failure=(node, outcome)
    )


def mock_down(*, stopped: bool = False) -> dict[str, Any]:
    """W1 with the simulated runtime unreachable: no incident, or with ``stopped`` the one it
    sent before it stopped answering."""
    name = "mock_down:stopped" if stopped else "mock_down"
    return _simple(
        name,
        W1_QUESTION,
        W1_QUESTION,
        W1_ANSWER,
        simulated_runtime="unreachable",
        kinds=("route",) if stopped else (),
    )


def reports_off() -> dict[str, Any]:
    """W1 with the reports to the simulated runtime turned off."""
    return _simple(
        "reports_off", W1_QUESTION, W1_QUESTION, W1_ANSWER, simulated_runtime="off", kinds=()
    )


# --- not enough evidence and an invalid request: W5 and W0 ----------------------------------

W5_QUESTION = "What is the fee for a Hungarian visa?"


def _w5(name: str, *, stand_in: bool) -> dict[str, Any]:
    passages = [
        _passage(
            "p09",
            "Passport fees",
            f"{GOV}/passport-fees",
            None,
            "Fees in the UK",
            "The fee for a UK passport depends on how you apply.",
            similarity=0.61,
            rank=1,
            task_id="t1",
            kept=False,
        ),
        _passage(
            "p11",
            "Get a passport urgently",
            f"{GOV}/get-a-passport-urgently",
            None,
            "Fast Track fees",
            "The fee for the 1 week Fast Track service is higher.",
            similarity=0.55,
            rank=2,
            task_id="t1",
            kept=False,
        ),
        _passage(
            "p10",
            "About our services - HM Passport Office",
            f"{GOV}/about-our-services",
            None,
            "Who we are",
            "HM Passport Office issues British passports.",
            similarity=0.49,
            rank=3,
            task_id="t1",
            kept=False,
        ),
    ]
    model, provider, costs = (
        (STAND_IN_MODEL, None, (None, None))
        if stand_in
        else (CHAT_MODEL, PROVIDER, (0.00019, 0.00031))
    )
    calls = [
        _call("intent", costs[0], model=model, provider=provider),
        _call("grade", costs[1], model=model, provider=provider),
    ]
    steps = _steps(
        ("validate", None, 2, "ok", {}),
        ("analyse_intent", None, 790, "ok", {"route": "simple"}),
        ("rag", "t1", 380, "ok", {"status": "found", "passages": 3}),
        ("verify", "t1", 1240, "ok", {"kept": 0, "dropped": 3}),
        (
            "synthesise",
            None,
            1,
            "ok",
            {"passages": 0, "tool_results": 0, "result": "not_enough_evidence"},
        ),
    )
    return _record(
        name,
        W5_QUESTION,
        kinds=("route", "retrieve", "generate"),
        outcome="not_enough_evidence",
        standalone_question=W5_QUESTION,
        steps=steps,
        calls=calls,
        embeddings_reported=_embeddings(1, model=STAND_IN_MODEL if stand_in else EMBED_MODEL),
        tasks=[
            _task("t1", "retrieve", W5_QUESTION, passages=passages, message="Found 3 passages.")
        ],
        verification={"tasks": [{"task_id": "t1", "verdict": "unsupported"}], "limits_reached": []},
        retrieved=passages,
        answer=FIXED_ANSWER,
        counters=_counters(model_calls=2, rounds=1),
        stand_in=stand_in,
    )


def w5() -> dict[str, Any]:
    """UI-W5: not enough evidence; passages were retrieved and none was kept."""
    return _w5("w5", stand_in=False)


def stand_in() -> dict[str, Any]:
    """W5 answered by the stand-in model."""
    return _w5("stand_in", stand_in=True)


def w0() -> dict[str, Any]:
    """UI-W0: a question that is too long; the request check refuses it."""
    return _record(
        "w0",
        "How long does a passport take? " * 40,
        outcome="invalid_request",
        route="invalid",
        steps=_steps(("validate", None, 1, "refused", {"reason": "too_long"})),
        answer=TOO_LONG,
    )


# --- the planned route: W3, a partly answered run and the hostile run ------------------------

W3_QUESTION = (
    "This application has a birth certificate and two photos. "
    "Is it complete for a first adult passport?"
)
CHECK = "check_required_documents"


def _planned(name: str, say: Say, addresses: Sequence[str] | None = None) -> dict[str, Any]:
    """The W3 run; ``say`` gives each text field its value, and ``addresses`` replace the
    addresses of the three cited passages."""
    rows = [
        (
            "p01",
            "Getting your first adult passport",
            "what-documents-you-need-to-apply",
            "What documents you need to apply",
            "Documents you need",
            "Send your original birth or adoption certificate.",
            0.86,
            1,
            "t1",
            True,
        ),
        (
            "p01",
            "Getting your first adult passport",
            "apply-by-post",
            "Apply with a paper form",
            "Who must sign your form",
            "Someone who has known you for 2 years must countersign your form and one photo.",
            0.79,
            2,
            "t1",
            True,
        ),
        (
            "p05",
            "Countersigning passport applications and photos",
            "when-to-sign-what-to-do",
            "When you must get a signature and who can sign",
            "Who can countersign",
            "The person who countersigns must work in an accepted occupation.",
            0.71,
            3,
            "t1",
            False,
        ),
        (
            "p07",
            "Get a passport photo",
            "photo-requirements",
            "Printed photos",
            "Printed photo rules",
            "Send 2 identical printed photos.",
            0.83,
            1,
            "t2",
            True,
        ),
        (
            "p07",
            "Get a passport photo",
            "rules-for-digital-photos",
            "Digital photos",
            "Digital photo rules",
            "A digital photo must be taken in the last month.",
            0.66,
            2,
            "t2",
            False,
        ),
    ]
    pages = {
        "p01": "apply-first-adult-passport",
        "p05": "countersigning-passport-applications",
        "p07": "photos-for-passports",
    }
    passages = []
    for letter, (source, title, slug, part, heading, text, similarity, rank, task, kept) in zip(
        "abcde", rows, strict=True
    ):
        passages.append(
            _passage(
                source,
                say(f"title{letter}", title),
                f"{GOV}/{pages[source]}/{slug}",
                say(f"part{letter}", part),
                say(f"heading{letter}", heading),
                say(f"text{letter}", text),
                similarity=similarity,
                rank=rank,
                task_id=task,
                kept=kept,
            )
        )
    cited = [passages[0], passages[1], passages[3]]
    for passage, address in zip(cited, addresses or (), strict=False):
        passage["address"] = address
    c1, c2, c4 = (passage["chunk_id"] for passage in cited)
    envelope = {
        "status": "ok",
        "result": {
            "complete": "no",
            "satisfied": [
                say("satisfied", "birth_or_adoption_certificate"),
                "printed_photos",
            ],
            "missing": [say("missing", "countersignature")],
            "conditional": [],
        },
        "evidence": [c1, c4, c2],
        "error": None,
        "synthetic": True,
    }
    tool_input = {
        "supplied": [say("supplied", "birth_or_adoption_certificate"), "printed_photos"],
        "requirements": [
            {
                "any_of": [say("anyof", "birth_or_adoption_certificate")],
                "chunk_id": c1,
                "depends_on": say("dependson", None),
            },
            {"any_of": ["printed_photos"], "chunk_id": c4, "depends_on": None},
            {"any_of": ["countersignature"], "chunk_id": c2, "depends_on": None},
        ],
    }
    tasks = [
        _task(
            "t1",
            "retrieve",
            say("queryone", "documents needed for a first adult passport by paper form"),
            category=say("category", None),
            passages=passages[:3],
            message=say("messageone", "Found 3 passages."),
        ),
        _task(
            "t2",
            "retrieve",
            say("querytwo", "rules for printed passport photos"),
            passages=passages[3:],
            message=say("messagetwo", "Found 2 passages."),
        ),
        _task(
            "t3",
            CHECK,
            say("querythree", "required documents for this application"),
            tool_input=tool_input,
            tool_result=envelope,
        ),
    ]
    model, provider = say("callmodel", CHAT_MODEL), say("callprovider", PROVIDER)
    costs = (
        ("intent", 0.00022),
        ("plan", 0.00041),
        ("grade", 0.00030),
        ("grade", 0.00027),
        ("required_list", 0.00038),
        ("synthesise", 0.00055),
    )
    calls = [_call(step, cost, model=model, provider=provider) for step, cost in costs]
    steps = _steps(
        ("validate", None, 2, "ok", {}),
        ("analyse_intent", None, 830, "ok", {"route": "planned", "reason": "record_attached"}),
        ("plan", None, 1640, "ok", {"tasks": 3}),
        ("rag", "t1", 420, "ok", {"status": "found", "passages": 3}),
        ("verify", "t1", 1310, "ok", {"kept": 2, "dropped": 1}),
        ("rag", "t2", 360, "ok", {"status": "found", "passages": 2}),
        ("verify", "t2", 1120, "ok", {"kept": 1, "dropped": 1}),
        (
            "execute_task",
            "t3",
            1930,
            "ok",
            {"tool": CHECK, "drawn": 3, "dropped": 0, "dropped_by_condition": 0},
        ),
        ("verify", "t3", 1, "ok", {"tool": CHECK}),
        ("synthesise", None, 3240, "ok", {"passages": 3, "tool_results": 1, "result": "answered"}),
    )
    run_id = _hex(f"run:{name}")
    incidents = []
    for kind in ("route", "retrieve", "tool", "generate"):
        incident = incident_for(run_id, kind)
        incident["scenario"] = say("scenario", incident["scenario"])
        incident["policy_label"] = say("policy", incident["policy_label"])
        incident["outcome"] = say("incidentoutcome", incident["outcome"])
        incidents.append(incident)
    answer = (
        "The application is not complete [T1]. It has the birth certificate [1] and the two "
        "printed photos [3], but a paper form also needs a countersignature [2].\n\n"
        "- **Missing:** a countersignature on the form and on one photo [2]."
    )
    return _record(
        name,
        W3_QUESTION,
        route="planned",
        record_id="R-01",
        standalone_question=say("standalone", W3_QUESTION),
        steps=steps,
        calls=calls,
        embeddings_reported=_embeddings(
            2,
            model=say("embedmodel", EMBED_MODEL),
            fingerprint=say("fingerprint", None),
            provider=say("embedprovider", PROVIDER),
        ),
        plan={
            "case": say("case", "first_adult_passport"),
            "reason": say("planreason", "The application's documents are checked."),
            "repairs": [],
            "notes": [],
        },
        tasks=tasks,
        verification={
            "tasks": [{"task_id": task, "verdict": "supported"} for task in ("t1", "t2", "t3")],
            "limits_reached": [],
        },
        retrieved=passages,
        citations=[
            _cite("[1]", passages[0], say, "citetitlea"),
            _cite("[2]", passages[1], say, "citetitleb"),
            _cite("[3]", passages[3], say, "citetitlec"),
            {"marker": "[T1]", "task_id": "t3", "tool": CHECK},
        ],
        answer=say("answer", answer),
        counters=_counters(model_calls=6, tool_calls=1, rounds=3),
        attribution=say("attribution", ATTRIBUTION),
        simulated_events=incidents,
    )


def w3() -> dict[str, Any]:
    """UI-W3: planned, with R-01; two retrievals, the document check and its cited result."""
    return _planned("w3", _plain)


def hostile() -> dict[str, Any]:
    """A W3-shaped run whose every text field holds a sentinel and a hostile piece; the closed
    words (nodes, outcomes, statuses, ops, verdicts, ids and markers) stay valid."""
    return _planned("hostile", _hostile, HOSTILE_ADDRESSES)


W2_QUESTION = (
    "My daughter is 12 and needs her first passport. The surname she uses is not the one on her "
    "birth certificate. What do I send, and how long does it take?"
)


def partly() -> dict[str, Any]:
    """A planned run that reached ``max_rounds``: t1 supported, t2 without evidence and t3 not
    run."""
    passages = [
        _passage(
            "p03",
            "Get a passport for your child",
            f"{GOV}/get-a-child-passport/first-child-passport",
            "Apply for a first child passport",
            "Documents to send",
            "Send your child's full birth certificate.",
            similarity=0.84,
            rank=1,
            task_id="t1",
            kept=True,
        ),
        _passage(
            "p04",
            "Change your name or personal details on your passport",
            f"{GOV}/changing-passport-information/how-it-works",
            "How it works",
            "Names in your passport",
            "Your passport must show the name you use.",
            similarity=0.63,
            rank=1,
            task_id="t2",
            kept=False,
        ),
    ]
    steps = _steps(
        ("validate", None, 2, "ok", {}),
        ("analyse_intent", None, 860, "ok", {"route": "planned"}),
        ("plan", None, 1720, "ok", {"tasks": 3}),
        ("rag", "t1", 400, "ok", {"status": "found", "passages": 1}),
        ("verify", "t1", 1180, "ok", {"kept": 1, "dropped": 0}),
        ("rag", "t2", 390, "ok", {"status": "found", "passages": 1}),
        ("verify", "t2", 1090, "ok", {"kept": 0, "dropped": 1}),
        (
            "synthesise",
            None,
            2700,
            "ok",
            {"passages": 1, "tool_results": 0, "result": "partly_answered"},
        ),
    )
    calls = [
        _call(step, cost)
        for step, cost in (
            ("intent", 0.00023),
            ("plan", 0.00044),
            ("grade", 0.00029),
            ("grade", 0.00028),
            ("synthesise", 0.00047),
        )
    ]
    return _record(
        "partly",
        W2_QUESTION,
        kinds=("route", "retrieve", "generate"),
        outcome="partly_answered",
        route="planned",
        standalone_question=W2_QUESTION,
        steps=steps,
        calls=calls,
        embeddings_reported=_embeddings(2),
        plan={
            "case": "first_child_passport",
            "reason": "Three parts to look up.",
            "repairs": [],
            "notes": [],
        },
        tasks=[
            _task(
                "t1",
                "retrieve",
                "documents for a first child passport",
                passages=passages[:1],
                message="Found 1 passage.",
            ),
            _task(
                "t2",
                "retrieve",
                "a child's surname differs from the birth certificate",
                passages=passages[1:],
                message="Found 1 passage.",
            ),
            _task(
                "t3", "retrieve", "how long a first child passport takes", status="open", attempts=0
            ),
        ],
        verification={
            "tasks": [
                {"task_id": "t1", "verdict": "supported"},
                {"task_id": "t2", "verdict": "unsupported"},
                {"task_id": "t3", "verdict": "not_run"},
            ],
            "limits_reached": ["max_rounds"],
        },
        retrieved=passages,
        citations=[_cite("[1]", passages[0])],
        answer=f"For a first child passport, send the child's full birth certificate [1].\n\n"
        f"{LIMIT_NOTE}",
        counters=_counters(model_calls=5, rounds=2),
        limits={**LIMITS, "max_rounds": 2},
    )
