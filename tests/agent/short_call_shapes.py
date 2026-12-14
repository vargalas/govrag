"""Send each call shape of the workflow once through the wrapper (plan 05-04, Task 3; D5-07, D5-25).

A script, not a test file. Run it with the project's interpreter:
    uv run python tests/agent/short_call_shapes.py

It loads the settings and builds a cost meter, a ``ChatTransport``, a budget of 12 calls and
``ShortCalls``, then sends five requests with the workflow's own prompts and schemas:

- ``intent``: example 1 of docs/PROBLEM.md;
- ``intent_follow_up``: "And for a child?" after example 1;
- ``plan``: example 3, with R-01's facts and the table's categories;
- ``grade``: example 1, with two passages of p02 and one of p01 that does not answer it;
- ``answer``: example 1, with the two passages of p02.

The passages are cut from the stored page files at their headings, each to its first 250 words.
It prints one JSON line per shape with flags and counts only, never a prompt or a reply:
``shape``, ``ok``, ``failure``, ``calls``; ``problem``, the wrapper's own short reason, when the
shape is not ``ok``; ``markers`` and ``cut`` for the answer. It exits with 0, or with 1 after
printing the class name of an error that stopped it.

The rehearsal in tests/agent/test_short_call_shapes.py runs it against the stand-in;
tests/services/test_short_calls_live.py runs it once against the local model server.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from govrag.agent.answer import check_markers
from govrag.agent.lookup import load_departments
from govrag.agent.prompts import answer_prompt, grade_prompt, intent_prompt, plan_prompt
from govrag.agent.records import load_records
from govrag.agent.schemas import GRADE_SCHEMA, INTENT_FOLLOW_UP_SCHEMA, INTENT_SCHEMA, plan_schema
from govrag.agent.state import Limits, OutputCaps
from govrag.config import load_settings
from govrag.corpus.snapshot import ManifestEntry, load_snapshot
from govrag.ingestion.plan import chunk_id
from govrag.llm.calls import CallBudget, CallOutcome, ChatTransport, ShortCalls, recorded_model
from govrag.llm.cost import CostMeter

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CALL_LIMIT = 12
WORDS = 250
EXAMPLE_1 = "What do I need to renew an adult passport?"
EXAMPLE_3 = (
    "This application has a birth certificate and two photos. Is it complete for a first adult "
    "passport?"
)
FOLLOW_UP = "And for a child?"


def first_words(lines: Sequence[str], limit: int) -> str:
    """The lines, cut after their first ``limit`` words."""
    kept: list[str] = []
    count = 0
    for line in lines:
        words = line.split()
        if count + len(words) > limit:
            kept.append(" ".join(words[: limit - count]))
            break
        kept.append(line)
        count += len(words)
    return "\n".join(kept).strip()


def cut(entry: ManifestEntry, lines: Sequence[str], start: str, end: str | None) -> dict[str, Any]:
    """The passage from the heading ``start`` to the heading ``end``, or to the end of the page,
    with the title, part, heading and address that a retrieved passage has."""
    first = lines.index(start)
    last = lines.index(end, first) if end is not None else len(lines)
    text = first_words(lines[first:last], WORDS)
    part_title = next(
        line[2:].strip() for line in reversed(lines[: first + 1]) if line.startswith("# ")
    )
    titles = [part.title for part in entry.parts]
    index = titles.index(part_title)
    address = entry.address if index == 0 else f"{entry.address}/{entry.parts[index].slug}"
    return {
        "rank": 0,
        "similarity": 0.0,
        "source_id": entry.source_id,
        "chunk_id": chunk_id(entry.source_id, text),
        "title": entry.title,
        "address": address,
        "part": part_title,
        "heading": "" if start.startswith("# ") else start.lstrip("#").strip(),
        "text": text,
    }


def ranked(passages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(passage) | {"rank": rank} for rank, passage in enumerate(passages, start=1)]


def passages() -> dict[str, dict[str, Any]]:
    snapshot = load_snapshot(DATA / "corpus")
    entries = {entry.source_id: entry for entry in snapshot.entries}
    p01, p02 = entries["p01"], entries["p02"]
    lines_01, lines_02 = snapshot.lines_of(p01), snapshot.lines_of(p02)
    return {
        "p02_documents": cut(
            p02, lines_02, "## Supporting documents", "## Renew using a paper application form"
        ),
        "p02_paper": cut(
            p02, lines_02, "## Renew using a paper application form", "## Unexpired visas"
        ),
        "p01_after": cut(p01, lines_01, "# After you apply", None),
    }


def standalone_check(value: Mapping[str, Any]) -> str | None:
    """The intent node's own check of a follow-up: the standalone question is not blank."""
    if not value["standalone_question"].strip():
        return "standalone_question is blank"
    return None


def shape_line(name: str, outcome: CallOutcome, **extra: Any) -> str:
    line: dict[str, Any] = {
        "shape": name,
        "ok": outcome.ok,
        "failure": outcome.failure,
        "calls": outcome.calls,
    }
    if not outcome.ok:
        line["problem"] = outcome.problem
    return json.dumps(line | extra)


def send_shapes(calls: ShortCalls, caps: OutputCaps, limits: Limits) -> None:
    table = load_departments(DATA / "lookup" / "departments.json")
    record = load_records(DATA / "records")["R-01"]
    cut_passages = passages()
    renewal = [cut_passages["p02_documents"], cut_passages["p02_paper"]]

    outcome = calls.ask_json(
        "intent",
        intent_prompt(EXAMPLE_1, earlier_question=None, has_record=False),
        name="intent",
        schema=INTENT_SCHEMA,
        max_tokens=caps.intent,
    )
    print(shape_line("intent", outcome), flush=True)

    outcome = calls.ask_json(
        "intent",
        intent_prompt(FOLLOW_UP, earlier_question=EXAMPLE_1, has_record=False),
        name="intent_follow_up",
        schema=INTENT_FOLLOW_UP_SCHEMA,
        max_tokens=caps.intent,
        check=standalone_check,
    )
    print(shape_line("intent_follow_up", outcome), flush=True)

    outcome = calls.ask_json(
        "plan",
        plan_prompt(EXAMPLE_3, record=record, table=table, max_tasks=limits.max_tasks),
        name="plan",
        schema=plan_schema(tuple(table.categories)),
        max_tokens=caps.plan,
    )
    print(shape_line("plan", outcome), flush=True)

    graded = ranked([*renewal, cut_passages["p01_after"]])
    outcome = calls.ask_json(
        "grade",
        grade_prompt(EXAMPLE_1, graded),
        name="grade",
        schema=GRADE_SCHEMA,
        max_tokens=caps.grade,
    )
    print(shape_line("grade", outcome), flush=True)

    shown = ranked(renewal)
    outcome = calls.ask_text(
        "synthesise",
        answer_prompt(EXAMPLE_1, case=None, passages=shown, tool_lines=[], without_evidence=[]),
        max_tokens=caps.answer,
    )
    markers = 0
    if outcome.ok:
        markers = len(check_markers(outcome.value, passages=len(shown), tools=0).kept)
    print(shape_line("answer", outcome, markers=markers, cut=outcome.cut), flush=True)


def main() -> int:
    try:
        settings = load_settings()
    except Exception as error:
        print(type(error).__name__, flush=True)
        return 1
    try:
        calls = ShortCalls(
            transport=ChatTransport(settings, meter=CostMeter()),
            budget=CallBudget(CALL_LIMIT),
            model_name=recorded_model(settings),
        )
        send_shapes(calls, OutputCaps.from_settings(settings), Limits.from_settings(settings))
    except Exception as error:
        print(type(error).__name__, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
