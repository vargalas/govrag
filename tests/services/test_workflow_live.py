"""The live gate of Phase 5 (plan 05-07, Task 2; D5-02, D5-25; rulings S5-03, S5-06, S5-07).

The gate is fourteen runs of the workflow through the local model server (Docker Model Runner on
127.0.0.1, with the runner route's two models loaded) and the real index in the default schema:
twelve through ``govrag ask --json`` and two through the API, in one session. Its two tests are
marked ``live`` and read the same runs. Run the file once, only through dotenvx, with the record's
path in front (S5-07, finding B1). The command, from the repository's folder, is
``dotenvx run -q -f .env -- uv run pytest -m live tests/services/test_workflow_live.py -q``,
with ``WORKFLOW_RUNS_FILE=<the file of the runs>`` in front of it.

The rehearsal is marked ``docker``. It goes the gate's way with the stand-in models in a scratch
schema and calls no model server of the project. Its path must lie outside the repository, and its
writer refuses
the stand-in's records, so nothing is written. Its command is
``dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_workflow_live.py -q``,
with ``WORKFLOW_RUNS_FILE="$(mktemp -d)/runs.json"`` in front of it.

The writer's test has no marker: it runs in the default suite, with no service and no model call.

The questions are read from docs/PROBLEM.md by their numbers and from the floor probe by their
ids; the follow-up is W6's. None of them goes into the record, which holds ids, closed words,
numbers and the names that the replies reported. The lines shown with the capture off hold the
same. A test file imports nothing from another test file: ``show`` and the bar are this file's
own.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from embedding_helpers import TEST_MODEL
from govrag.config import Settings
from govrag.guard import StandInError, refuse_stand_in_output
from govrag.llm.calls import CALL_ENTRY_KEYS
from govrag.telemetry import UNLISTED, label
from otel_helpers import serving
from secret_env import SecretEnv
from workflow_db_helpers import chunk_question, prepare_index, stand_in_chat, stand_in_models

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus"
PROBLEM = ROOT / "docs" / "PROBLEM.md"
PROBE = ROOT / "tests" / "fixtures" / "retrieval" / "floor-probe.json"
CONFTEST = ROOT / "tests" / "conftest.py"
EXAMPLE_QUESTION = re.compile(r'^\*\*([1-5])\. [^*]+\*\* "(.+)"$')
# The variable that names the file of the runs (S5-07, finding B1). It starts with none of the
# prefixes that tests/conftest.py removes, so it reaches the test process.
RUNS_FILE_VARIABLE = "WORKFLOW_RUNS_FILE"
BLANK = "   "  # W0
FOLLOW_UP = "And for a child?"  # W6
TIMEOUT_S = 600
NAME_MAX = 80
GATE_BOUND_USD = 0.02  # the bar's point 8: the cost that replies report, if any, stays under it
NEAR_BAR = 5  # the bar's point 6: of ex5 and n2 to n6
NEAR_IDS = ("ex5", "n2", "n3", "n4", "n5", "n6")
GATE_IDS = (
    "w0",
    "ex1",
    "ex2",
    "ex3",
    "r02",
    "ex4",
    "ex5",
    "n2",
    "n3",
    "n4",
    "n5",
    "n6",
    "c1",
    "c2",
)
TEXT_KEYS = frozenset({"question", "query", "answer", "text", "case", "reason", "message", "label"})
FAILED_OUTCOMES = ("model_unavailable", "backend_unavailable", "answer_failed")
UNAVAILABLE = ("model_unavailable", "backend_unavailable")
RETRIEVE = "retrieve"
CHECK = "check_required_documents"
LOOKUP = "lookup_department"
STAND_IN_RECORD = "a record of these runs was made with the stand-in models (stand_in is true)"
# R-01's and R-02's expected results (plan 05-01; walk-throughs W3 and W3b), as sets of groups.
R01_MISSING = {
    frozenset(
        {
            "parent_uk_birth_certificate",
            "parent_registration_or_naturalisation_certificate",
            "parent_british_passport",
            "parent_immigration_status_evidence",
        }
    ),
    frozenset({"countersignatory_part"}),
}
R01_CONDITIONAL = {frozenset({"parents_marriage_certificate"})}
R02_MISSING = {frozenset({"countersignatory_part"})}
# The named expectations of the walk-throughs (plan 05-07). A miss starts the miss protocol.
EXPECTATIONS = (
    "ex1.cites_p02",
    "ex1.calls",
    "ex2.keeps_p03",
    "ex2.keeps_p10",
    "ex2.answered",
    "ex3.check",
    "r02.check",
    "ex4.category",
    "ex4.keeps_p01",
    "ex4.answered",
    "c2.rewritten",
    "c2.keeps_p03",
    "c2.answered",
    "all.no_fallback",
)
# The expectations still missed after the second round of the miss protocol: the name, then the
# date and one sentence on what the model did, in this project's words and ids. It must name
# exactly the missed expectations (S5-07, finding W6), so a point of the bar can never stand here.
KNOWN_MISSES: dict[str, tuple[str, str]] = {
    "ex3.check": (
        "2026-12-13",
        "The required list split the parent's document group into a group of three types and one "
        "of one, and the route's search kept a booklet passage only, so countersignatory_part was "
        "not drawn.",
    ),
    "ex4.keeps_p01": (
        "2026-12-13",
        "The plan held two lookups, certificate_copies and passport_advice_and_complaints, and no "
        "retrieval, so no passage of p01 was kept.",
    ),
}

Run = Callable[..., subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class Spec:
    """One run: its id, ``ask`` or ``api``, its question and record; ``follow_up`` for an API run
    that goes on in the session of the API run before it."""

    run_id: str
    via: str
    question: str
    record_id: str | None = None
    follow_up: bool = False


@dataclass(frozen=True)
class Made:
    """The runs as made: their entries and their records."""

    entries: list[dict[str, Any]]
    records: list[dict[str, Any]]


@dataclass(frozen=True)
class Gate:
    made: Made
    verdict: dict[str, Any]
    written: dict[str, Any]


def show(capsys: pytest.CaptureFixture[str] | None, title: str, lines: Sequence[str]) -> None:
    if capsys is None:
        return
    with capsys.disabled():
        print(f"\n--- {title}")
        for line in lines:
            print(line)


# --- The questions -----------------------------------------------------------------------------


def example_questions() -> dict[int, str]:
    """The five example questions of docs/PROBLEM.md, by their numbers."""
    found: dict[int, str] = {}
    for line in PROBLEM.read_text(encoding="utf-8").splitlines():
        match = EXAMPLE_QUESTION.match(line)
        if match:
            found[int(match.group(1))] = match.group(2)
    assert sorted(found) == [1, 2, 3, 4, 5]
    return found


def gate_specs() -> list[Spec]:
    """The fourteen runs of the gate, in their order: the command's first, then the API's."""
    examples = example_questions()
    probe = json.loads(PROBE.read_text(encoding="utf-8"))
    near = {item["id"]: item["question"] for item in probe["near"]}
    assert [item["id"] for item in probe["near"] if item.get("example") == 5] == ["n1"]
    assert near["n1"] == examples[5]
    return [
        Spec("w0", "ask", BLANK),
        Spec("ex1", "ask", examples[1]),
        Spec("ex2", "ask", examples[2]),
        Spec("ex3", "ask", examples[3], record_id="R-01"),
        Spec("r02", "ask", examples[3], record_id="R-02"),
        Spec("ex4", "ask", examples[4]),
        Spec("ex5", "ask", examples[5]),
        *(Spec(run_id, "ask", near[run_id]) for run_id in ("n2", "n3", "n4", "n5", "n6")),
        Spec("c1", "api", examples[1]),
        Spec("c2", "api", FOLLOW_UP, follow_up=True),
    ]


# --- A run's entry, drawn from its record ------------------------------------------------------


def task_entry(task: Mapping[str, Any]) -> dict[str, Any]:
    """A task as ids: a retrieval's status and chunk ids, or a tool's status and result."""
    op = task.get("op")
    entry: dict[str, Any] = {"task_id": task.get("task_id"), "op": op, "status": task.get("status")}
    if op == RETRIEVE:
        retrieval = task.get("retrieval") or {}
        entry["retrieval"] = retrieval.get("status")
        entry["retrieved"] = list(retrieval.get("chunk_ids") or [])
        entry["kept"] = list(task.get("evidence") or [])
        return entry
    envelope = task.get("tool_result") or {}
    result = envelope.get("result") or {}
    entry["tool_status"] = envelope.get("status")
    if op == CHECK:
        entry["complete"] = result.get("complete")
        for key in ("missing", "conditional", "satisfied"):
            entry[key] = [list(item["any_of"]) for item in result.get(key) or []]
        entry["evidence"] = [str(chunk) for chunk in envelope.get("evidence") or []]
    else:
        entry["category"] = result.get("category")
        entry["rows"] = len(result["rows"]) if "rows" in result else None
        entry["evidence"] = [item["source_id"] for item in envelope.get("evidence") or []]
    return entry


def entry_of(spec: Spec, record: Mapping[str, Any]) -> dict[str, Any]:
    """The run's entry of the file of the runs, with the names as the replies reported them."""
    counters = record.get("counters") or {}
    steps = record.get("steps") or []
    plan = record.get("plan") or {}
    verification = record.get("verification") or {}
    embeddings = record.get("embeddings_reported") or {}
    entry: dict[str, Any] = {
        "id": spec.run_id,
        "via": spec.via,
        "record_id": record.get("record_id"),
        "route": record.get("route"),
        "outcome": record.get("outcome"),
        "nodes": [step.get("node") for step in steps],
        "model_calls": counters.get("model_calls", 0),
        "tool_calls": counters.get("tool_calls", 0),
        "rounds": counters.get("rounds", 0),
        "nothing_relevant": counters.get("nothing_relevant", 0),
        "citations_removed": counters.get("citations_removed", 0),
        "fallbacks": [step.get("node") for step in steps if step.get("outcome") == "fallback"],
        "limits_reached": list(verification.get("limits_reached") or []),
        "repairs": list(plan.get("repairs") or []),
        "tasks": [task_entry(task) for task in record.get("tasks") or []],
        "calls": [
            {key: call.get(key) for key in CALL_ENTRY_KEYS} for call in record.get("calls") or []
        ],
        "embeddings_reported": {
            "pairs": [
                {
                    "model": pair.get("model"),
                    "system_fingerprint": pair.get("system_fingerprint"),
                    "count": pair.get("count"),
                }
                for pair in embeddings.get("pairs") or []
            ],
            "last_provider": embeddings.get("last_provider"),
        },
        "cited": [
            citation.get("chunk_id") or citation.get("task_id")
            for citation in record.get("citations") or []
        ],
        "cost_usd": record.get("cost_usd"),
        "calls_without_cost": record.get("calls_without_cost"),
        "stand_in": record.get("stand_in"),
    }
    if spec.follow_up:
        standalone = record.get("standalone_question")
        entry["rewritten"] = (
            isinstance(standalone, str) and standalone.strip() != spec.question.strip()
        )
    return entry


def text_problems(payload: Any) -> list[str]:
    """A key that names text, or a string longer than 80 characters, anywhere in the payload."""
    problems: list[str] = []
    if isinstance(payload, Mapping):
        problems += [f"the key {key!r}" for key in payload if key in TEXT_KEYS]
        for item in payload.values():
            problems += text_problems(item)
    elif isinstance(payload, list):
        for item in payload:
            problems += text_problems(item)
    elif isinstance(payload, str) and len(payload) > NAME_MAX:
        problems.append(f"a string of {len(payload)} characters")
    return problems


# --- Making the runs ---------------------------------------------------------------------------


def run_line(entry: Mapping[str, Any]) -> str:
    cost = entry.get("cost_usd")
    shown = "none" if cost is None else f"${cost:.8f}"
    return (
        f"{entry['id']} | route {entry['route']} | {entry['outcome']} | model calls "
        f"{entry['model_calls']} | tool calls {entry['tool_calls']} | cost {shown}"
    )


def _ask(run_govrag: Run, spec: Spec, env: SecretEnv) -> dict[str, Any]:
    record_args = ["--record", spec.record_id] if spec.record_id else []
    result = run_govrag(["ask", "--json", *record_args, spec.question], env=env, timeout=TIMEOUT_S)
    lines = result.stdout.splitlines()
    assert result.returncode in (0, 1) and len(lines) == 1, (
        f"govrag ask of {spec.run_id} ended with {result.returncode} and {len(lines)} lines"
    )
    record = json.loads(lines[0])
    assert (result.returncode == 1) is (record.get("outcome") in UNAVAILABLE), spec.run_id
    return record


def make_runs(
    specs: Sequence[Spec],
    *,
    run_govrag: Run,
    govrag_bin: Path,
    env: SecretEnv,
    port: int,
    capsys: pytest.CaptureFixture[str] | None = None,
) -> Made:
    """Make the runs: those through ``ask`` one process each, then those through the API on one
    server that this function starts on ``port`` and stops."""
    made: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for spec in specs:
        if spec.via == "ask":
            record = _ask(run_govrag, spec, env)
            made[spec.run_id] = (entry_of(spec, record), record)
            show(capsys, "run", [run_line(made[spec.run_id][0])])
    api_specs = [spec for spec in specs if spec.via == "api"]
    if api_specs:
        with serving(govrag_bin, ["api", "serve", "--port", str(port)], env, port):
            base = f"http://127.0.0.1:{port}"
            with httpx.Client(base_url=base, timeout=TIMEOUT_S, trust_env=False) as client:
                session = None
                for spec in api_specs:
                    body: dict[str, Any] = {"question": spec.question}
                    if spec.record_id:
                        body["record_id"] = spec.record_id
                    if spec.follow_up:
                        body["session_id"] = session
                    response = client.post("/v1/runs", json=body)
                    assert response.status_code in (200, 503), (spec.run_id, response.status_code)
                    record = response.json()
                    session = record["session_id"]
                    made[spec.run_id] = (entry_of(spec, record), record)
                    show(capsys, "run", [run_line(made[spec.run_id][0])])
    ordered = [made[spec.run_id] for spec in specs]
    return Made(
        entries=[entry for entry, _ in ordered],
        records=[record for _, record in ordered],
    )


# --- The bar, the near-corpus count and the expectations (D5-25) --------------------------------


def _tasks(entry: Mapping[str, Any], op: str) -> list[Mapping[str, Any]]:
    return [task for task in entry["tasks"] if task["op"] == op]


def _kept(entry: Mapping[str, Any]) -> list[str]:
    return [chunk for task in _tasks(entry, RETRIEVE) for chunk in task["kept"]]


def _groups(groups: Sequence[Sequence[str]]) -> set[frozenset[str]]:
    return {frozenset(group) for group in groups}


def _citations_resolve(entry: Mapping[str, Any]) -> bool:
    chunks = {chunk for task in _tasks(entry, RETRIEVE) for chunk in task["retrieved"]}
    tools = {
        task["task_id"]
        for task in entry["tasks"]
        if task["op"] in (CHECK, LOOKUP) and task.get("tool_status") is not None
    }
    return all(cited in chunks or cited in tools for cited in entry["cited"])


def bar_points(runs: Mapping[str, Mapping[str, Any]]) -> dict[int, bool]:
    """Whether each of the bar's eight points holds."""
    w0, ex1, ex2 = runs["w0"], runs["ex1"], runs["ex2"]
    retrievals = _tasks(ex2, RETRIEVE)
    near = [run_id for run_id in NEAR_IDS if runs[run_id]["outcome"] == "not_enough_evidence"]
    return {
        1: all(
            run["outcome"] is not None
            and run["outcome"] not in FAILED_OUTCOMES
            and run["stand_in"] is False
            for run in runs.values()
        ),
        2: w0["outcome"] == "invalid_request"
        and w0["model_calls"] == 0
        and not any(task.get("retrieved") for task in w0["tasks"])
        and not w0["embeddings_reported"]["pairs"],
        3: ex1["route"] == "simple"
        and ex2["route"] == "planned"
        and {ex1["outcome"], ex2["outcome"]} <= {"answered", "partly_answered"}
        and bool(retrievals)
        and all(task["retrieval"] in ("found", "nothing_relevant") for task in retrievals),
        4: any(
            task["tool_status"] == "ok" and task["complete"] is not None
            for task in _tasks(runs["ex3"], CHECK)
        )
        and any(
            task["tool_status"] == "ok" and task["category"] is not None
            for task in _tasks(runs["ex4"], LOOKUP)
        ),
        5: runs["ex5"]["outcome"] == "not_enough_evidence",
        6: len(near) >= NEAR_BAR,
        7: all(_citations_resolve(run) for run in runs.values()),
        8: sum(run["cost_usd"] or 0.0 for run in runs.values()) <= GATE_BOUND_USD,
    }


def at_fault(point: int, runs: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The ids of the runs that a failed point of the bar is about."""
    if point == 1:
        return [
            run_id
            for run_id, run in runs.items()
            if run["outcome"] in (None, *FAILED_OUTCOMES) or run["stand_in"] is not False
        ]
    if point == 7:
        return [run_id for run_id, run in runs.items() if not _citations_resolve(run)]
    if point == 6:
        return [run_id for run_id in NEAR_IDS if runs[run_id]["outcome"] != "not_enough_evidence"]
    return {2: ["w0"], 3: ["ex1", "ex2"], 4: ["ex3", "ex4"], 5: ["ex5"]}.get(point, list(runs))


def expectations(runs: Mapping[str, Mapping[str, Any]]) -> dict[str, bool]:
    """Whether each named expectation was met."""

    def keeps(run_id: str, source: str) -> bool:
        return any(chunk.startswith(f"{source}-") for chunk in _kept(runs[run_id]))

    def check(run_id: str, missing: set[frozenset[str]], conditional: set[frozenset[str]]) -> bool:
        return any(
            task["complete"] == "no"
            and _groups(task["missing"]) == missing
            and _groups(task["conditional"]) == conditional
            for task in _tasks(runs[run_id], CHECK)
        )

    met = {
        "ex1.cites_p02": any(
            isinstance(cited, str) and cited.startswith("p02-") for cited in runs["ex1"]["cited"]
        ),
        "ex1.calls": runs["ex1"]["model_calls"] <= 4,
        "ex2.keeps_p03": keeps("ex2", "p03"),
        "ex2.keeps_p10": keeps("ex2", "p10"),
        "ex2.answered": runs["ex2"]["outcome"] == "answered",
        "ex3.check": check("ex3", R01_MISSING, R01_CONDITIONAL),
        "r02.check": check("r02", R02_MISSING, set()),
        "ex4.category": any(
            task["category"] == "certificate_copies" and task["rows"] == 4
            for task in _tasks(runs["ex4"], LOOKUP)
        ),
        "ex4.keeps_p01": keeps("ex4", "p01"),
        "ex4.answered": runs["ex4"]["outcome"] == "answered",
        "c2.rewritten": runs["c2"].get("rewritten") is True,
        "c2.keeps_p03": keeps("c2", "p03"),
        "c2.answered": runs["c2"]["outcome"] == "answered",
        "all.no_fallback": not any(run["fallbacks"] for run in runs.values()),
    }
    assert tuple(met) == EXPECTATIONS
    return met


def judge(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The bar, the near-corpus count and the expectations, from the runs' entries alone."""
    runs = {entry["id"]: entry for entry in entries}
    failed = [point for point, held in bar_points(runs).items() if not held]
    met = expectations(runs)
    near = [run_id for run_id in NEAR_IDS if runs[run_id]["outcome"] == "not_enough_evidence"]
    return {
        "bar": {"held": not failed, "failed": failed},
        "near_corpus": {
            "of": len(NEAR_IDS),
            "not_enough_evidence": len(near),
            "misses": [
                {"id": run_id, "kept": _kept(runs[run_id])}
                for run_id in NEAR_IDS
                if run_id not in near
            ],
        },
        "expectations": {
            "met": [name for name, ok in met.items() if ok],
            "missed": [name for name, ok in met.items() if not ok],
        },
    }


# --- The file of the runs (S5-03, S5-06, S5-07 finding B1) -------------------------------------


def runs_file_path() -> Path:
    """The path that ``WORKFLOW_RUNS_FILE`` names; the test fails in one line without it."""
    value = os.environ.get(RUNS_FILE_VARIABLE, "")
    if not value.strip():
        pytest.fail(
            f"{RUNS_FILE_VARIABLE} is not set: put {RUNS_FILE_VARIABLE}=<the file of the runs> "
            "in front of the command",
            pytrace=False,
        )
    return Path(value).expanduser().resolve()


def configured() -> dict[str, Any]:
    """What a run of the gate is configured with: the defaults of ``Settings``, since the
    environment of the gate sets none of these. No provider is pinned: both names are none."""
    fields = Settings.model_fields
    return {
        "chat_model": fields["chat_model"].default,
        "chat_provider": None,
        "embedding_model": fields["embed_model"].default,
        "embed_provider": None,
        "min_similarity": fields["rag_min_similarity"].default,
    }


def record_runs(
    path: Path,
    entries: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    verdict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the payload, hand it to ``write_runs_file`` with the records, and read the file back:
    it must equal what the writer wrote, the whole of it (S5-08, warning 3)."""
    names = configured()
    limits = next((dict(record["limits"]) for record in records if record.get("limits")), {})
    payload: dict[str, Any] = {
        "format": 1,
        "date": date.today().isoformat(),
        "chat_model": names["chat_model"],
        "chat_provider": names["chat_provider"],
        "embedding_model": names["embedding_model"],
        "embed_provider": names["embed_provider"],
        "min_similarity": names["min_similarity"],
        "limits": limits,
        "runs": [json.loads(json.dumps(entry)) for entry in entries],
        **json.loads(json.dumps(dict(verdict or {}))),
        "cost_usd": round(sum(entry.get("cost_usd") or 0.0 for entry in entries), 10),
    }
    written = write_runs_file(path, payload, records)
    read_back = json.loads(Path(path).read_text(encoding="utf-8"))
    assert read_back == written, "the file of the runs does not read back as it was written"
    return written


def _name(value: Any) -> Any:
    """A reported name as the file holds it: none stays none, safe text of at most 80 characters
    stays as it came, anything else is ``unlisted``."""
    if value is None:
        return None
    if isinstance(value, str) and len(value) <= NAME_MAX and label(value) == value:
        return value
    return UNLISTED


def _first_none(items: Sequence[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Sorted by each name in turn, a missing name first."""
    return sorted(items, key=lambda item: [(value is not None, value or "") for value in item])


def _named(run: Mapping[str, Any]) -> dict[str, Any]:
    """A run with each reported name written by ``_name``."""
    calls = [
        {**call, "model": _name(call.get("model")), "provider": _name(call.get("provider"))}
        for call in run.get("calls") or []
    ]
    embeddings = run.get("embeddings_reported") or {}
    pairs = [
        {
            "model": _name(pair.get("model")),
            "system_fingerprint": _name(pair.get("system_fingerprint")),
            "count": pair.get("count"),
        }
        for pair in embeddings.get("pairs") or []
    ]
    reported = {"pairs": pairs, "last_provider": _name(embeddings.get("last_provider"))}
    return {**run, "calls": calls, "embeddings_reported": reported}


def reported_pairs(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each pair of model and provider among the calls that got a reply, with its count."""
    counts = Counter(
        (call["model"], call["provider"])
        for run in runs
        for call in run["calls"]
        if call["outcome"] != "failed"
    )
    return [
        {"model": model, "provider": provider, "count": counts[(model, provider)]}
        for model, provider in _first_none(list(counts))
    ]


def reported_embeddings(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The embedders' pairs added up over the runs, and the providers they named last."""
    counts: Counter[tuple[Any, Any]] = Counter()
    providers = set()
    for run in runs:
        pairs = run["embeddings_reported"]["pairs"]
        for pair in pairs:
            counts[(pair["model"], pair["system_fingerprint"])] += pair["count"]
        if pairs:
            providers.add(run["embeddings_reported"]["last_provider"])
    return {
        "pairs": [
            {
                "model": model,
                "system_fingerprint": fingerprint,
                "count": counts[(model, fingerprint)],
            }
            for model, fingerprint in _first_none(list(counts))
        ],
        "last_providers": [item[0] for item in _first_none([(name,) for name in providers])],
    }


def write_runs_file(
    path: Path, payload: Mapping[str, Any], records: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Write the file of the runs and return what was written. Two checks come first, in this
    order: a record with ``stand_in`` true is refused, then ``refuse_stand_in_output`` reads the
    whole payload, whose calls and embedders' pairs name what every reply reported. Only then is
    each name written by ``_name`` and are ``reported`` and ``reported_embeddings`` drawn."""
    if any(record.get("stand_in") is True for record in records):
        raise StandInError(STAND_IN_RECORD)
    refuse_stand_in_output(payload, what="the file of the live gate's runs")
    runs = [_named(run) for run in payload["runs"]]
    head = ("format", "date", "chat_model", "chat_provider", "embedding_model", "embed_provider")
    written: dict[str, Any] = {key: payload[key] for key in head}
    written["reported"] = reported_pairs(runs)
    written["reported_embeddings"] = reported_embeddings(runs)
    for key, value in payload.items():
        if key not in written:
            written[key] = runs if key == "runs" else value
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(written, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return written


# --- Task 2, tests 11 and 12: the live gate ------------------------------------------------------

_GATE: dict[str, Any] = {}


def gate_runs(
    *,
    run_govrag: Run,
    govrag_bin: Path,
    env: SecretEnv,
    port: int,
    capsys: pytest.CaptureFixture[str],
) -> Gate:
    """The gate's one way to its runs, made once for both live tests. A failure is kept as well,
    so the second test fails at once and makes no call."""
    if "error" in _GATE:
        pytest.fail(
            f"the gate's runs could not be made or recorded ({_GATE['error']}); none is made again",
            pytrace=False,
        )
    if "gate" not in _GATE:
        try:
            path = runs_file_path()
            made = make_runs(
                gate_specs(),
                run_govrag=run_govrag,
                govrag_bin=govrag_bin,
                env=env,
                port=port,
                capsys=capsys,
            )
            verdict = judge(made.entries)
            written = record_runs(path, made.entries, made.records, verdict)
        except BaseException as error:
            _GATE["error"] = type(error).__name__
            raise
        _GATE["gate"] = Gate(made=made, verdict=verdict, written=written)
    return _GATE["gate"]


def _gate_env(docker_env: SecretEnv, live_env: SecretEnv) -> SecretEnv:
    return docker_env | live_env | {"GOVRAG_CORPUS_DIR": str(CORPUS)}


@pytest.mark.live
@pytest.mark.usefixtures("services_up")
def test_the_bar(
    run_govrag: Run,
    govrag_bin: Path,
    docker_env: SecretEnv,
    live_env: SecretEnv,
    free_port: Callable[[], int],
    capsys: pytest.CaptureFixture[str],
) -> None:
    gate = gate_runs(
        run_govrag=run_govrag,
        govrag_bin=govrag_bin,
        env=_gate_env(docker_env, live_env),
        port=free_port(),
        capsys=capsys,
    )
    written = gate.written
    lines = [run_line(entry) for entry in written["runs"]]
    lines.append(f"sum: ${written['cost_usd']:.8f} (the bar's bound ${GATE_BOUND_USD:.2f})")
    lines += [
        f"chat replies: model {pair['model']} | provider {pair['provider']} | {pair['count']} calls"
        for pair in written["reported"]
    ]
    embeddings = written["reported_embeddings"]
    lines += [
        f"embedding replies: model {pair['model']} | system fingerprint "
        f"{pair['system_fingerprint']} | {pair['count']} replies"
        for pair in embeddings["pairs"]
    ]
    lines.append(f"embedders named last: {', '.join(map(str, embeddings['last_providers']))}")
    show(capsys, "the live gate of Phase 5", lines)
    failed = written["bar"]["failed"]
    runs = {entry["id"]: entry for entry in written["runs"]}
    for point in failed:
        shown = [json.dumps(runs[run_id]) for run_id in at_fault(point, runs)]
        show(capsys, f"the bar's point {point} failed: the runs at fault", shown)
    assert failed == []


@pytest.mark.live
@pytest.mark.usefixtures("services_up")
def test_the_expectations(
    run_govrag: Run,
    govrag_bin: Path,
    docker_env: SecretEnv,
    live_env: SecretEnv,
    free_port: Callable[[], int],
    capsys: pytest.CaptureFixture[str],
) -> None:
    gate = gate_runs(
        run_govrag=run_govrag,
        govrag_bin=govrag_bin,
        env=_gate_env(docker_env, live_env),
        port=free_port(),
        capsys=capsys,
    )
    found = gate.verdict["expectations"]
    show(
        capsys,
        "the expectations",
        [f"met: {', '.join(found['met'])}", f"missed: {', '.join(found['missed']) or 'none'}"],
    )
    assert [name for name in KNOWN_MISSES if name not in EXPECTATIONS] == []
    assert sorted(KNOWN_MISSES) == sorted(found["missed"])


# --- Task 2, test 14: the rehearsal with the stand-in -------------------------------------------


@pytest.mark.docker
@pytest.mark.usefixtures("services_up")
def test_the_rehearsal_reaches_the_writer_which_refuses_the_stand_in(
    run_govrag: Run,
    govrag_bin: Path,
    embedder_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = runs_file_path()
    if path == ROOT or ROOT in path.parents:
        pytest.fail(
            f"{RUNS_FILE_VARIABLE} names a path inside the repository: the rehearsal needs one "
            'outside it, such as "$(mktemp -d)/runs.json"',
            pytrace=False,
        )
    question = chunk_question(prepare_index(run_govrag, embedder_env, corpus_dir)).embedding_text
    specs = [
        Spec("a1", "ask", question),
        Spec("w0", "ask", BLANK),
        Spec("c1", "api", question),
        Spec("c2", "api", FOLLOW_UP, follow_up=True),
    ]
    with stand_in_models() as url:
        made = make_runs(
            specs,
            run_govrag=run_govrag,
            govrag_bin=govrag_bin,
            env=embedder_env | stand_in_chat(url),
            port=free_port(),
            capsys=capsys,
        )
    module = sys.modules[__name__]
    real_writer = module.write_runs_file
    kept: list[tuple[Any, ...]] = []

    def wrapper(*args: Any) -> dict[str, Any]:
        kept.append(args)
        return real_writer(*args)

    monkeypatch.setattr(module, "write_runs_file", wrapper)
    with pytest.raises(StandInError) as refused:
        record_runs(path, made.entries, made.records)
    # The writer was reached once, with the variable's path, and its first check refused.
    assert [args[0] for args in kept] == [path]
    assert str(refused.value) == STAND_IN_RECORD
    assert any(entry.frame.code.raw is real_writer.__code__ for entry in refused.traceback)
    assert not path.exists()
    reached = [record for record in made.records if record["counters"]["model_calls"] > 0]
    assert len(reached) == 3 and all(record["stand_in"] is True for record in reached)
    # What the writer was given: the runs made and parsed, ids only, and the stand-in's names.
    payload = kept[0][1]
    assert [run["id"] for run in payload["runs"]] == ["a1", "w0", "c1", "c2"]
    assert text_problems(payload) == []
    runs = [run for run in payload["runs"] if run["model_calls"] > 0]
    assert [run["id"] for run in runs] == ["a1", "c1", "c2"]
    assert all(run["calls"] for run in runs)
    assert {call["model"] for run in runs for call in run["calls"]} == {"govrag-dummy"}
    pairs = [pair for run in runs for pair in run["embeddings_reported"]["pairs"]]
    assert pairs and {pair["model"] for pair in pairs} == {TEST_MODEL} == {"govrag-test-embedder"}
    assert payload["runs"][3]["rewritten"] is True
    assert payload["cost_usd"] == sum(run["cost_usd"] or 0.0 for run in payload["runs"])


# --- Task 2, test 15: the writer, the judge and the variable, in the default suite --------------


def _call(model: Any, provider: Any, *, step: str = "intent", outcome: str = "ok") -> dict:
    return {
        "step": step,
        "model": model,
        "provider": provider,
        "outcome": outcome,
        "cost_usd": 1e-5,
    }


def _hand_made_run(run_id: str, *, calls: list[dict], pairs: list[dict], last: Any) -> dict:
    return {
        "id": run_id,
        "via": "ask",
        "route": "simple",
        "outcome": "answered",
        "model_calls": len(calls),
        "tasks": [],
        "calls": calls,
        "embeddings_reported": {"pairs": pairs, "last_provider": last},
        "cited": [],
        "cost_usd": 3e-5,
        "stand_in": False,
    }


def _hand_made_payload(runs: list[dict]) -> dict[str, Any]:
    return {
        "format": 1,
        "date": "2026-12-13",
        **{key: value for key, value in configured().items() if key != "min_similarity"},
        "min_similarity": 0.58,
        "limits": {},
        "runs": runs,
        "cost_usd": 6e-5,
    }


CHUNKS = {
    source: f"{source}-{index:012x}"
    for index, source in enumerate(["p01", "p02", "p03", "p05", "p10", "p12"], start=1)
}


def _retrieval(task_id: str, source: str | None, status: str = "found") -> dict[str, Any]:
    chunks = [CHUNKS[source]] if source else []
    return {
        "task_id": task_id,
        "op": RETRIEVE,
        "status": "done",
        "retrieval": status,
        "retrieved": chunks,
        "kept": chunks,
    }


def _check(groups: set[frozenset[str]], conditional: set[frozenset[str]]) -> dict[str, Any]:
    return {
        "task_id": "t2",
        "op": CHECK,
        "status": "done",
        "tool_status": "ok",
        "complete": "no",
        "missing": [sorted(group) for group in groups],
        "conditional": [sorted(group) for group in conditional],
        "satisfied": [],
        "evidence": [CHUNKS["p01"]],
    }


def _gate_entry(run_id: str, route: str, outcome: str, tasks: list[dict], **more: Any) -> dict:
    cited = [chunk for task in tasks for chunk in task.get("kept", [])]
    cited += [task["task_id"] for task in tasks if task["op"] in (CHECK, LOOKUP)]
    entry = {
        "id": run_id,
        "route": route,
        "outcome": outcome,
        "model_calls": 0 if route == "invalid" else 3,
        "tool_calls": sum(task["op"] in (CHECK, LOOKUP) for task in tasks),
        "tasks": tasks,
        "fallbacks": [],
        "cited": cited if outcome == "answered" else [],
        "embeddings_reported": {"pairs": [], "last_provider": None},
        "cost_usd": None if route == "invalid" else 0.0004,
        "stand_in": False,
    }
    return entry | more


def _hand_made_gate() -> list[dict[str, Any]]:
    """Fourteen entries that hold the bar and meet every expectation."""
    lookup = {
        "task_id": "t1",
        "op": LOOKUP,
        "status": "done",
        "tool_status": "ok",
        "category": "certificate_copies",
        "rows": 4,
        "evidence": ["p12"],
    }
    near = [
        _gate_entry(
            run_id, "simple", "not_enough_evidence", [_retrieval("t1", None, "nothing_relevant")]
        )
        for run_id in NEAR_IDS
    ]
    return [
        _gate_entry("w0", "invalid", "invalid_request", []),
        _gate_entry("ex1", "simple", "answered", [_retrieval("t1", "p02")]),
        _gate_entry(
            "ex2", "planned", "answered", [_retrieval("t1", "p03"), _retrieval("t2", "p10")]
        ),
        _gate_entry(
            "ex3",
            "planned",
            "answered",
            [_retrieval("t1", "p01"), _check(R01_MISSING, R01_CONDITIONAL)],
        ),
        _gate_entry(
            "r02", "planned", "answered", [_retrieval("t1", "p01"), _check(R02_MISSING, set())]
        ),
        _gate_entry("ex4", "planned", "answered", [lookup, _retrieval("t2", "p01")]),
        *near,
        _gate_entry("c1", "simple", "answered", [_retrieval("t1", "p02")]),
        _gate_entry("c2", "simple", "answered", [_retrieval("t1", "p03")], rewritten=True),
    ]


def _changed(entries: list[dict], run_id: str, **changes: Any) -> list[dict]:
    return [entry | changes if entry["id"] == run_id else entry for entry in entries]


def test_the_writer_refuses_a_stand_in_and_writes_ids_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The gate's fourteen runs, read without a model call.
    assert tuple(spec.run_id for spec in gate_specs()) == GATE_IDS
    # The judge over hand-made entries (S5-08, warning 2): a defect fails here, before any live run.
    gate = _hand_made_gate()
    verdict = judge(gate)
    assert verdict["bar"] == {"held": True, "failed": []}
    assert verdict["near_corpus"] == {"of": 6, "not_enough_evidence": 6, "misses": []}
    assert verdict["expectations"] == {"met": list(EXPECTATIONS), "missed": []}
    answered_ex5 = _changed(gate, "ex5", outcome="answered")
    answered_ex5 = _changed(answered_ex5, "n2", outcome="answered")
    verdict = judge(answered_ex5)
    assert verdict["bar"] == {"held": False, "failed": [5, 6]}
    assert verdict["near_corpus"]["misses"] == [{"id": "ex5", "kept": []}, {"id": "n2", "kept": []}]
    assert judge(_changed(gate, "w0", model_calls=1))["bar"]["failed"] == [2]
    assert judge(_changed(gate, "ex2", route="simple"))["bar"]["failed"] == [3]
    assert judge(_changed(gate, "ex1", cited=[CHUNKS["p05"]]))["bar"]["failed"] == [7]
    assert judge(_changed(gate, "c1", cost_usd=0.03))["bar"]["failed"] == [8]
    assert judge(_changed(gate, "n3", stand_in=True))["bar"]["failed"] == [1]
    no_lookup = _changed(gate, "ex4", tasks=[_retrieval("t2", "p01")], cited=[CHUNKS["p01"]])
    assert judge(no_lookup)["bar"]["failed"] == [4]
    r02_conditional = [_retrieval("t1", "p01"), _check(R02_MISSING, R01_CONDITIONAL)]
    missed = judge(_changed(gate, "r02", tasks=r02_conditional))["expectations"]["missed"]
    assert missed == ["r02.check"]
    missed = judge(_changed(gate, "c2", rewritten=False, fallbacks=["analyse_intent"]))
    assert missed["expectations"]["missed"] == ["c2.rewritten", "all.no_fallback"]
    assert at_fault(6, {entry["id"]: entry for entry in answered_ex5}) == ["ex5", "n2"]

    # The writer's second check alone: every stand_in is false, and a stand-in is named once.
    real_model, real_provider = "govrag/gemma-4-26b-a4b-it:q4_k_m", "made-up-provider"
    embedder, embedder_provider = "govrag/bge-m3:q8_0", "made-up-provider"
    records = [{"stand_in": False}, {"stand_in": False}]

    def payload_with(model: str, pair_model: str, fingerprint: str | None) -> dict[str, Any]:
        first = _hand_made_run(
            "ex1",
            calls=[_call(model, real_provider), _call(real_model, real_provider, step="grade")],
            pairs=[{"model": pair_model, "system_fingerprint": fingerprint, "count": 2}],
            last=embedder_provider,
        )
        second = _hand_made_run("w0", calls=[], pairs=[], last=None)
        return _hand_made_payload([first, second])

    for case in (
        payload_with("govrag-dummy", embedder, None),
        payload_with(real_model, "govrag-dummy", None),
        payload_with(real_model, embedder, "dummy-llm"),
    ):
        target = tmp_path / "refused" / "runs.json"
        with pytest.raises(StandInError) as refused:
            write_runs_file(target, case, records)
        assert str(refused.value) != STAND_IN_RECORD
        assert not target.exists()

    # Clean names: the file is written, in a folder that the writer creates.
    clean = payload_with(real_model, embedder, None)
    clean["runs"][0]["calls"] += [
        _call(real_model, "Made Up Provider", step="synthesise"),
        _call(None, None, step="grade", outcome="failed"),
        _call(real_model, None, step="plan", outcome="invalid"),
    ]
    clean["runs"][0]["model_calls"] = 5
    target = tmp_path / "made" / "here" / "runs.json"
    written = write_runs_file(target, clean, records)
    assert json.loads(target.read_text(encoding="utf-8")) == written
    calls = written["runs"][0]["calls"]
    assert [call["provider"] for call in calls] == [
        real_provider,
        real_provider,
        UNLISTED,
        None,
        None,
    ]
    assert written["reported"] == [
        {"model": real_model, "provider": None, "count": 1},
        {"model": real_model, "provider": real_provider, "count": 2},
        {"model": real_model, "provider": UNLISTED, "count": 1},
    ]
    assert written["reported_embeddings"] == {
        "pairs": [{"model": embedder, "system_fingerprint": None, "count": 2}],
        "last_providers": [embedder_provider],
    }
    assert list(written)[:8] == [
        "format",
        "date",
        "chat_model",
        "chat_provider",
        "embedding_model",
        "embed_provider",
        "reported",
        "reported_embeddings",
    ]
    assert text_problems(written) == []

    # Clean names and one record's stand_in true: the first check refuses.
    target = tmp_path / "first" / "runs.json"
    with pytest.raises(StandInError) as refused:
        write_runs_file(target, clean, [{"stand_in": False}, {"stand_in": True}])
    assert str(refused.value) == STAND_IN_RECORD
    assert not target.exists()

    # record_runs reads the whole file back (S5-08, warning 3): a changed file fails it.
    entries = [entry | {"calls": [], "via": "ask"} for entry in _hand_made_gate()]
    target = tmp_path / "record" / "runs.json"
    kept_records = [{"stand_in": False, "limits": {"max_tasks": 4}}]
    written = record_runs(target, entries, kept_records, judge(entries))
    assert written["limits"] == {"max_tasks": 4}
    assert written["bar"] == {"held": True, "failed": []}
    assert [run["id"] for run in written["runs"]] == list(GATE_IDS)
    module = sys.modules[__name__]
    real_writer = module.write_runs_file

    def tampering(path: Path, payload: dict, kept: Sequence[Mapping]) -> dict[str, Any]:
        result = real_writer(path, payload, kept)
        changed = json.loads(Path(path).read_text(encoding="utf-8"))
        changed["runs"][1]["outcome"] = "partly_answered"
        Path(path).write_text(json.dumps(changed), encoding="utf-8")
        return result

    monkeypatch.setattr(module, "write_runs_file", tampering)
    with pytest.raises(AssertionError, match="does not read back"):
        record_runs(tmp_path / "tampered" / "runs.json", entries, [{"stand_in": False}])
    monkeypatch.undo()

    # The variable (S5-07, finding B1): not removed by the fences, and read from the environment.
    tree = ast.parse(CONFTEST.read_text(encoding="utf-8"))
    (prefixes,) = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(target, "id", None) == "CLEARED_PREFIXES" for target in node.targets)
    ]
    assert RUNS_FILE_VARIABLE == "WORKFLOW_RUNS_FILE"
    assert "GOVRAG_" in prefixes
    assert not RUNS_FILE_VARIABLE.startswith(tuple(prefixes))
    monkeypatch.setenv(RUNS_FILE_VARIABLE, str(tmp_path / "named.json"))
    assert runs_file_path() == (tmp_path / "named.json").resolve()
    monkeypatch.delenv(RUNS_FILE_VARIABLE)
    with pytest.raises(pytest.fail.Exception) as unset:
        runs_file_path()
    assert RUNS_FILE_VARIABLE in str(unset.value)
