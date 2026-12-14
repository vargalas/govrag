"""The functional evaluation and the load run of GovRAG's API (PwC items 10 and 11).

It is not part of GovRAG: a script for the person who runs the project. Both commands talk to a
running API (``govrag api serve``) on 127.0.0.1 and to nothing else; a URL with another host is
refused before a request is made.

    uv run --no-sync python scripts/evaluate.py functional --api http://127.0.0.1:8000
    uv run --no-sync python scripts/evaluate.py functional --rejudge
    uv run --no-sync python scripts/evaluate.py load --api http://127.0.0.1:8000 --concurrency 4

``functional`` sends the questions of data/evaluation/questions.json once each, one after the
other. Every question has a fresh session id; the two questions of the set's one session share
theirs, so that the follow-up has its conversation. The four checks of govrag.evaluation.checks
judge each reply. A fact that only a reading can settle is listed in functional.md and waits for a
mark in marks.json; ``--rejudge`` judges the saved answers again with the marks and sends nothing.

``load`` sends the warm-up queries of data/evaluation/load-queries.json, which are not counted,
and then its queries through a pool of workers, each with a fresh session id. It reports the
latency and the throughput with govrag.evaluation.metrics, and the time of each workflow step
from the run records' own steps.

Both print the cost of the runs as the run records give it. Nothing here reads a key.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from govrag.evaluation import checks, marks, metrics, reduce, sets, traces
from govrag.guard import StandInError, refuse_stand_in_output

LOOPBACK = "127.0.0.1"
# What one request may take: a run makes up to ten model calls, each bounded by its own timeout.
REQUEST_LIMIT_S = 600.0
MAX_WORKERS = 16
SET_DIR = "data/evaluation"
LOOKUP_FILE = Path("data/lookup/departments.json")
FUNCTIONAL_DIR = "docs/evidence/evaluation"
LOAD_DIR = "docs/evidence/load"
MARKS_FILE = "marks.json"
SMOKE_QUERIES = 2


class UsageError(Exception):
    """A command line the script refuses; the exit code is 2."""


class RunError(Exception):
    """A run that cannot go on; the exit code is 1."""


# --- the API ------------------------------------------------------------------------------------


def api_url(text: str) -> str:
    """``http://127.0.0.1:<port>``, or a ``UsageError``: no other host, scheme or path is used."""
    parts = urlsplit(text)
    try:
        port = parts.port
    except ValueError:
        port = None
    if (
        parts.scheme != "http"
        or parts.hostname != LOOPBACK
        or port is None
        or parts.username
        or parts.password
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise UsageError(f"the API must be given as http://{LOOPBACK}:<port>")
    return f"http://{LOOPBACK}:{port}"


def open_client(url: str, workers: int) -> httpx.Client:
    """One client for all threads. No proxy from the environment, no redirect, and no kept
    connection: the API closes the connection after a plain 500, and a request must not meet it."""
    return httpx.Client(
        base_url=url,
        trust_env=False,
        follow_redirects=False,
        timeout=httpx.Timeout(REQUEST_LIMIT_S, connect=10.0),
        limits=httpx.Limits(max_connections=workers, max_keepalive_connections=0),
    )


def check_ready(client: httpx.Client) -> None:
    try:
        response = client.get("/ready", timeout=10.0)
        ready = response.status_code == 200 and response.json().get("status") == "ready"
    except (httpx.HTTPError, ValueError, AttributeError):
        ready = False
    if not ready:
        raise RunError("the API is not ready: GET /ready did not answer 200 ready")


def ask(
    client: httpx.Client, body: Mapping[str, Any]
) -> tuple[int | None, dict[str, Any] | None, str | None, float]:
    """One ``POST /v1/runs``: the status, the record, a failure word and the seconds.

    A 200 or a 503 whose body is a run record gives the record; any other body is ``bad_body``.
    A request that ran out of time is ``client_timeout``, a connection that failed ``connection``.
    """
    started = time.monotonic()
    status: int | None = None
    record: dict[str, Any] | None = None
    failure: str | None = None
    try:
        response = client.post("/v1/runs", json=dict(body))
        status = response.status_code
        if status in (200, 503):
            try:
                data = response.json()
            except ValueError:
                data = None
            if isinstance(data, dict) and "outcome" in data and "run_id" in data:
                record = data
            else:
                failure = "bad_body"
    except httpx.TimeoutException:
        failure = "client_timeout"
    except httpx.TransportError:
        failure = "connection"
    return status, record, failure, time.monotonic() - started


def department_rows() -> list[dict[str, Any]]:
    try:
        return json.loads(LOOKUP_FILE.read_text(encoding="utf-8"))["rows"]
    except (OSError, ValueError, KeyError):
        raise RunError(
            f"cannot read {LOOKUP_FILE}: run the script from the repository root"
        ) from None


def send(
    client: httpx.Client,
    rows: Sequence[Mapping[str, Any]],
    *,
    question_id: str,
    text: str,
    record_id: str | None,
    session_id: str,
    clock0: float,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """One request, reduced to the line of govrag.evaluation and the answer row (none without a
    record). ``clock0`` is the monotonic time the run began; ``start_s`` counts from it."""
    body: dict[str, Any] = {"question": text, "session_id": session_id}
    if record_id is not None:
        body["record_id"] = record_id
    start_s = time.monotonic() - clock0
    status, record, failure, seconds = ask(client, body)
    line = reduce.reduce_record(
        record,
        question_id=question_id,
        attempt=1,
        segment=1,
        start_s=start_s,
        seconds=seconds,
        http_status=status,
        failure=failure,
        rows=rows,
    )
    row = reduce.answer_row(record, question_id=question_id, attempt=1) if record else None
    return line, row


def what_happened(line: Mapping[str, Any]) -> str:
    return f"error {line['error']}" if line["error"] else str(line["outcome"])


# --- writing ------------------------------------------------------------------------------------


def today() -> str:
    return datetime.now(UTC).date().isoformat()


def write_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """A stand-in's output is never written as a result (govrag.guard); this runs first."""
    refuse_stand_in_output(payload, what=path.name)
    write_file(path, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def seconds_text(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def cost_text(cost: float | None) -> str:
    return "not reported by the run records" if cost is None else f"${cost:.4f}"


def replied_lines(replied: Mapping[str, Any]) -> list[str]:
    """The models and providers that answered, from the calls of the run records."""
    found = [
        f"- Chat model that replied: `{item['model']}`"
        + (f" via `{item['provider']}`" if item["provider"] else "")
        + f" ({item['calls']} calls)."
        for item in replied["chat"]
    ]
    for item in replied["embeddings"]:
        providers = ", ".join(f"`{name}`" for name in replied["embedding_providers"])
        via = f" via {providers}" if providers else ""
        found.append(f"- Embedding model that replied: `{item['model']}`{via} ({item['count']}).")
    return found or ["- No call named a model."]


# --- the functional evaluation ------------------------------------------------------------------


def fixed_answers(line: Mapping[str, Any]) -> dict[str, str]:
    """The workflow's fixed answers to an invalid request, with the limit of the run filled in."""
    from govrag.agent.nodes import INVALID_ANSWERS

    limit = (line.get("limits") or {}).get("max_question_chars")
    return {
        reason: text if limit is None else text.replace("{limit}", str(limit))
        for reason, text in INVALID_ANSWERS.items()
    }


def cited(line: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The sources an answer cites: a passage by its source id, a tool result by its tool."""
    found: list[dict[str, Any]] = []
    for citation in line.get("citations") or []:
        if "source_id" in citation:
            found.append({"marker": citation.get("marker"), "source_id": citation["source_id"]})
        else:
            found.append({"marker": citation.get("marker"), "tool": citation.get("tool")})
    return found


def judge(
    entry: Mapping[str, Any],
    line: Mapping[str, Any],
    answer: str | None,
    standalone: str | None,
    marks_data: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The four checks of one question, and what the evidence file keeps of it."""
    # assess reads the counter model_calls of every line, also of a request that got no record.
    patched = {**line, "counters": {**dict.fromkeys(reduce.COUNTER_NAMES, 0), **line["counters"]}}
    row = None if line["error"] else {"answer": answer or "", "standalone_question": standalone}
    result = checks.assess(entry, patched, row, fixed_answers=fixed_answers(line), marks=marks_data)
    return {
        "id": entry["id"],
        "type": entry["type"],
        "label": entry["label"],
        "seen": entry["seen"],
        "route": line["route"],
        "outcome": line["outcome"],
        "error": line["error"],
        "seconds": line["seconds"],
        "checks": result["checks"],
        "facts": result["facts"],
        "nodes": result["nodes"],
        "passed_function": result["passed_function"],
        "passed": result["passed"],
        "degraded": result["degraded"],
        "model_calls": result["model_calls"],
        "answer": answer,
        "standalone_question": standalone,
        "answer_id": marks.answer_id(answer) if answer is not None else None,
        "cited": cited(line),
        "line": dict(line),  # what --rejudge reads: ids and numbers only
    }


def check_cell(check: Mapping[str, Any]) -> str:
    if not check["applies"]:
        return "-"
    return {True: "pass", False: "fail", None: "to read"}[check["passed"]]


def facts_to_read(
    results: Sequence[Mapping[str, Any]], entries: Mapping[str, Mapping[str, Any]]
) -> list[tuple[str, str, str]]:
    """The question id, the fact id and what the reader has to find in the answer."""
    found: list[tuple[str, str, str]] = []
    for result in results:
        facts = {fact["id"]: fact for fact in entries[result["id"]]["facts"]}
        for fact in result["facts"]:
            if fact["result"] == "to_read":
                spec = facts[fact["id"]]
                what = spec["sentence"] if spec["kind"] == "read" else " / ".join(spec["any_of"])
                found.append((result["id"], fact["id"], what))
    return found


def summarise(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    lines = [result["line"] for result in results]
    completed = [result for result in results if result["error"] is None]
    return {
        "questions": len(results),
        "completed": len(completed),
        "errors": len(results) - len(completed),
        "passed_function": sum(1 for r in results if r["passed_function"] is True),
        "passed": sum(1 for r in results if r["passed"] is True),
        "open": sum(1 for r in results if r["passed"] is None),
        "facts_to_read": sum(1 for r in results for f in r["facts"] if f["result"] == "to_read"),
        "latency": metrics.latency(lines),
        "cost": metrics.cost_of(lines),
        "replied": metrics.replied(lines),
    }


def functional_md(
    date: str,
    summary: Mapping[str, Any],
    results: Sequence[Mapping[str, Any]],
    entries: Mapping[str, Mapping[str, Any]],
) -> str:
    total = summary["questions"]
    cost = summary["cost"]
    text = [
        "# Functional evaluation",
        "",
        f"Date: {date} (UTC). The {total} questions of `data/evaluation/questions.json`, each sent "
        "once to the running API, one at a time, in the order of the file. Every question has a "
        "fresh session id; the two questions of the set's one session share theirs. Each reply "
        "is judged by the four checks of `govrag.evaluation.checks` against what the set expects "
        "(`data/evaluation/rubric.md`).",
        "",
        *replied_lines(summary["replied"]),
        f"- Cost of the {total} runs, from their records: {cost_text(cost['cost_usd'])} "
        f"({cost['calls']} model calls, {cost['calls_without_cost']} without a cost).",
        "",
        f"**Passed by the functions alone: {summary['passed_function']} of {total}. "
        f"Passed with the readings so far: {summary['passed']} of {total}; "
        f"{summary['open']} questions wait for a reading "
        f"({summary['facts_to_read']} facts to read). Errors: {summary['errors']}.**",
        "",
        "| Question | Type | Route taken | Outcome | Seconds | Answer | Sources | Route check "
        "| Tool | Passed |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        passed = {True: "pass", False: "fail", None: "open"}[result["passed"]]
        cells = [
            result["id"],
            result["type"],
            str(result["route"] or "-"),
            what_happened(result),
            seconds_text(result["seconds"]),
            *(check_cell(result["checks"][name]) for name in checks.CHECKS),
            passed,
        ]
        text.append("| " + " | ".join(cells) + " |")
    pending = facts_to_read(results, entries)
    text += ["", "## Facts to read", ""]
    if pending:
        text += [
            "A function cannot settle these facts. Read the answer of each question in "
            "`functional.json`, then give each fact the mark `met` or `not met`, with a one-line "
            "`why`, in `marks.json` beside it (the file names the answer each mark is for). "
            "Then run `uv run --no-sync python scripts/evaluate.py functional --rejudge`.",
            "",
            *(f"- {question} {fact}: {what}" for question, fact, what in pending),
        ]
    else:
        text.append("None: every fact is settled.")
    return "\n".join(text) + "\n"


def write_marks_template(path: Path, results: Sequence[Mapping[str, Any]], date: str) -> bool:
    """``marks.json`` with a null mark for every fact to read, unless the file exists."""
    if path.exists():
        return False
    needs = {
        result["id"]: [f["id"] for f in result["facts"] if f["result"] == "to_read"]
        for result in results
    }
    needs = {question: facts for question, facts in needs.items() if facts}
    if not needs:
        return False
    answer_ids = {result["id"]: result["answer_id"] for result in results if result["id"] in needs}
    template = marks.template(needs, answer_ids, marker="session", date=date)
    write_file(path, json.dumps(template, indent=2) + "\n")
    return True


def questions_by_id(questions: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {entry["id"]: entry for entry in questions["questions"]}


def run_questions(
    client: httpx.Client, questions: Mapping[str, Any], marks_data: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    """Each question once, in the file's order, judged as its reply comes."""
    rows = department_rows()
    entries = questions["questions"]
    clock0 = time.monotonic()
    results: list[dict[str, Any]] = []
    for unit in sets.units(questions):
        session_id = str(uuid.uuid4())  # fresh per question; a session's questions share it
        for entry in unit:
            line, row = send(
                client,
                rows,
                question_id=entry["id"],
                text=entry["question"],
                record_id=entry["record_id"],
                session_id=session_id,
                clock0=clock0,
            )
            answer = row["answer"] if row else None
            standalone = row["standalone_question"] if row else None
            results.append(judge(entry, line, answer, standalone, marks_data))
            print(
                f"{entry['id']} {len(results)}/{len(entries)} {what_happened(line)} "
                f"{line['seconds']:.1f} s",
                flush=True,
            )
    return results


def read_saved(path: Path) -> dict[str, Any]:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved["questions"], list):
            raise ValueError("questions")
    except (OSError, ValueError, KeyError, TypeError):
        raise RunError(f"{path} cannot be read: run `functional --api URL` first") from None
    return saved


def functional(args: argparse.Namespace) -> int:
    set_dir, out = Path(args.set_dir), Path(args.out)
    questions = sets.load_questions(set_dir / sets.QUESTIONS_FILE)
    entries = questions_by_id(questions)
    marks_path = Path(args.marks) if args.marks else out / MARKS_FILE
    marks_data = marks.load_marks(marks_path, complete=False) if marks_path.exists() else None
    if args.rejudge:
        saved = read_saved(out / "functional.json")
        date = saved["date"]
        results = [
            judge(
                entries[item["id"]],
                item["line"],
                item["answer"],
                item["standalone_question"],
                marks_data,
            )
            for item in saved["questions"]
        ]
    else:
        if not args.api:
            raise UsageError("functional needs --api URL, or --rejudge")
        client = open_client(api_url(args.api), 1)
        with client:
            check_ready(client)
            date = today()
            results = run_questions(client, questions, marks_data)
    summary = summarise(results)
    saved_file = {"format": 1, "date": date, "summary": summary, "questions": results}
    write_json(out / "functional.json", saved_file)
    write_file(out / "functional.md", functional_md(date, summary, results, entries))
    written = [out / "functional.json", out / "functional.md"]
    if not args.rejudge and write_marks_template(marks_path, results, date):
        written.append(marks_path)
    total = summary["questions"]
    print(
        f"functional: {total} questions, {summary['completed']} completed, "
        f"{summary['errors']} errors; passed by the functions {summary['passed_function']}, "
        f"with the readings {summary['passed']}, open {summary['open']} "
        f"({summary['facts_to_read']} facts to read)"
    )
    cost = summary["cost"]
    print(
        f"cost: {cost_text(cost['cost_usd'])} for the {total} runs "
        f"({cost['calls']} model calls, {cost['calls_without_cost']} without a cost)"
    )
    print("wrote " + ", ".join(str(path) for path in written))
    return 0


# --- the load run -------------------------------------------------------------------------------


def step_rows(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The seconds of each workflow step over the completed lines, from their own steps, with the
    largest share first."""
    table = traces.step_table(lines, {})
    rows = [row for row in table["rows"] if row["step"] in traces.NODES]
    rows.sort(key=lambda row: row["seconds"] or 0.0, reverse=True)
    return {
        "rows": rows,
        "bottleneck": traces.bottleneck(table),
        "nodes_s": table["total_s"],
        "client_s": table["client_s"],
    }


def load_md(date: str, data: Mapping[str, Any]) -> str:
    latency, through, steps = data["latency"], data["throughput"], data["steps"]
    cost, warm_cost = data["cost"], data["warmup_cost"]
    errors = json.dumps(data["errors_by_kind"]) if data["errors_by_kind"] else "none"
    failed = json.dumps(data["call_errors_by_type"]) if data["call_errors_by_type"] else "none"
    text = [
        "# Load run",
        "",
        f"Date: {date} (UTC). The {data['queries']} queries of "
        f"`data/evaluation/load-queries.json`, sent through {data['concurrency']} workers at "
        f"once, after {len(data['warmup'])} warm-up queries that are not counted. Every query "
        "has a fresh session id, so no run sees the conversation of another.",
        "",
        "| Queries | Completed | Errors | Mean (s) | p50 (s) | p95 (s) | Max (s) "
        "| Queries per minute |",
        "|---|---|---|---|---|---|---|---|",
        f"| {data['queries']} | {data['completed']} | {data['errors']} "
        f"| {seconds_text(latency['mean_s'])} | {seconds_text(latency['p50_s'])} "
        f"| {seconds_text(latency['p95_s'])} | {seconds_text(latency['max_s'])} "
        f"| {seconds_text(through['per_minute'])} |",
        "",
        f"- Percentiles are the nearest rank over the {latency['n']} completed queries. Queries "
        "per minute are the completed queries over the time the run was running, from the first "
        f"request to the last reply ({seconds_text(through['running_s'])} s).",
        f"- Errors by kind: {errors}.",
        f"- Model calls that failed inside a run, by error type: {failed}.",
        f"- Degraded runs: {len(data['degraded'])}.",
        *replied_lines(data["replied"]),
        f"- Cost, from the run records: {cost_text(cost['cost_usd'])} for the "
        f"{data['queries']} queries ({cost['calls']} model calls, {cost['calls_without_cost']} "
        f"without a cost), and {cost_text(warm_cost['cost_usd'])} for the warm-up queries.",
        "",
        "## Time per workflow step",
        "",
        "The seconds each node of the workflow took, added over the completed queries, from the "
        "`steps` of their run records. The retrieval's inner steps are inside `rag`. Largest "
        "share first.",
        "",
        "| Step | Seconds | Share |",
        "|---|---|---|",
    ]
    for row in steps["rows"]:
        share = "-" if row["share"] is None else f"{row['share'] * 100:.1f} %"
        text.append(f"| {row['step']} | {seconds_text(row['seconds'])} | {share} |")
    top = steps["bottleneck"]
    if top["step"] is None:
        text += ["", "No step took any time."]
    else:
        text += [
            "",
            f"The bottleneck is `{top['step']}`: {seconds_text(top['seconds'])} s, "
            f"{top['share'] * 100:.1f} % of the time inside the nodes. The nodes took "
            f"{seconds_text(steps['nodes_s'])} s of the {seconds_text(steps['client_s'])} s the "
            "client measured for these queries.",
        ]
    text += [
        "",
        "## Median by type of query",
        "",
        "| Type | Queries | Median (s) |",
        "|---|---|---|",
    ]
    for kind, item in data["medians_by_type"].items():
        text.append(f"| {kind} | {item['n']} | {seconds_text(item['median_s'])} |")
    return "\n".join(text) + "\n"


def run_pass(
    client: httpx.Client,
    rows: Sequence[Mapping[str, Any]],
    queries: Sequence[Mapping[str, Any]],
    workers: int,
    *,
    label: str,
) -> list[dict[str, Any]]:
    """The queries through a pool of workers; the lines come back in the order of the file."""
    clock0 = time.monotonic()
    lock = threading.Lock()
    done = 0

    def work(query: Mapping[str, Any]) -> dict[str, Any]:
        nonlocal done
        line, _ = send(
            client,
            rows,
            question_id=query["id"],
            text=query["query"],
            record_id=query["record_id"],
            session_id=str(uuid.uuid4()),
            clock0=clock0,
        )
        with lock:
            done += 1
            print(
                f"{label} {query['id']} {done}/{len(queries)} {what_happened(line)} "
                f"{line['seconds']:.1f} s",
                flush=True,
            )
        return line

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(work, queries))


def load(args: argparse.Namespace) -> int:
    if not 1 <= args.concurrency <= MAX_WORKERS:
        raise UsageError(f"--concurrency must be from 1 to {MAX_WORKERS}")
    set_dir, out = Path(args.set_dir), Path(args.out)
    queries = sets.load_queries(set_dir / sets.QUERIES_FILE)
    rows = department_rows()
    client = open_client(api_url(args.api), args.concurrency)
    with client:
        check_ready(client)
        date = today()
        warm_queries = queries["warmup"][:SMOKE_QUERIES] if args.smoke else queries["warmup"]
        warmup = run_pass(client, rows, warm_queries, 1, label="warm-up")
        warm_cost = metrics.cost_of(warmup)
        if args.smoke:
            print(f"smoke check: {len(warmup)} queries, cost {cost_text(warm_cost['cost_usd'])}")
            return 1 if any(line["error"] for line in warmup) else 0
        lines = run_pass(client, rows, queries["queries"], args.concurrency, label="load")
    groups = {query["id"]: query["type"] for query in queries["queries"]}
    summary = metrics.pass_summary(lines, groups=groups, concurrency=args.concurrency)
    data = {
        "format": 1,
        "date": date,
        "concurrency": args.concurrency,
        "queries": summary["queries"],
        "completed": summary["completed"],
        "errors": summary["errors"],
        "errors_by_kind": summary["errors_by_kind"],
        "call_errors_by_type": summary["call_errors_by_type"],
        "degraded": summary["degraded"],
        "latency": summary["latency"],
        "throughput": summary["throughput"],
        "medians_by_type": summary["medians"],
        "steps": step_rows(lines),
        "cost": summary["cost_usd"],
        "warmup_cost": warm_cost,
        "replied": metrics.replied([*warmup, *lines]),
        "results": [
            {
                "id": line["id"],
                "type": groups[line["id"]],
                "route": line["route"],
                "outcome": line["outcome"],
                "error": line["error"],
                "start_s": line["start_s"],
                "seconds": line["seconds"],
                "cost_usd": line["cost_usd"],
            }
            for line in lines
        ],
        "warmup": [
            {
                "id": line["id"],
                "outcome": line["outcome"],
                "error": line["error"],
                "seconds": line["seconds"],
            }
            for line in warmup
        ],
    }
    write_json(out / "load.json", data)
    write_file(out / "load.md", load_md(date, data))
    latency, through, top = data["latency"], data["throughput"], data["steps"]["bottleneck"]
    print(
        f"load: {data['queries']} queries, {data['completed']} completed, {data['errors']} errors; "
        f"p50 {seconds_text(latency['p50_s'])} s, p95 {seconds_text(latency['p95_s'])} s, "
        f"max {seconds_text(latency['max_s'])} s; {seconds_text(through['per_minute'])} queries "
        "per minute"
    )
    if top["step"] is not None:
        print(f"bottleneck: {top['step']}, {top['share'] * 100:.1f} % of the time inside the nodes")
    cost = data["cost"]
    print(
        f"cost: {cost_text(cost['cost_usd'])} for the {data['queries']} queries "
        f"({cost['calls']} model calls, {cost['calls_without_cost']} without a cost), "
        f"{cost_text(warm_cost['cost_usd'])} for the warm-up queries"
    )
    print(f"wrote {out / 'load.json'}, {out / 'load.md'}")
    return 0


# --- the command line ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate.py",
        description="The functional evaluation and the load run of GovRAG's API on 127.0.0.1.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    first = commands.add_parser(
        "functional", help="send the question set once and judge the replies"
    )
    first.add_argument("--api", metavar="URL", help=f"the API: http://{LOOPBACK}:<port>")
    first.add_argument(
        "--rejudge",
        action="store_true",
        help="judge the saved answers again with the marks; sends nothing",
    )
    first.add_argument("--marks", metavar="FILE", help="the marks file (default: <out>/marks.json)")
    first.add_argument(
        "--set-dir", default=SET_DIR, metavar="DIR", help="the set (default: %(default)s)"
    )
    first.add_argument(
        "--out", default=FUNCTIONAL_DIR, metavar="DIR", help="(default: %(default)s)"
    )
    first.set_defaults(func=functional)

    second = commands.add_parser("load", help="send the load queries through a pool of workers")
    second.add_argument("--api", metavar="URL", required=True, help=f"http://{LOOPBACK}:<port>")
    second.add_argument(
        "--concurrency", type=int, default=4, metavar="N", help="workers (default: 4)"
    )
    second.add_argument(
        "--smoke",
        action="store_true",
        help=f"send the first {SMOKE_QUERIES} warm-up queries only, print the cost, write nothing",
    )
    second.add_argument(
        "--set-dir", default=SET_DIR, metavar="DIR", help="the set (default: %(default)s)"
    )
    second.add_argument("--out", default=LOAD_DIR, metavar="DIR", help="(default: %(default)s)")
    second.set_defaults(func=load)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except UsageError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (RunError, sets.SetError, marks.MarksError, StandInError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
