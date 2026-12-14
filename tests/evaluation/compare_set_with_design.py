"""Compare the set files with the design file they were drawn from (plan 07-01, Task 2).

Usage: ``uv run python tests/evaluation/compare_set_with_design.py <path of the design file>``

It reads the design file it is given, and ``data/evaluation/`` relative to the working directory:
``questions.json``, ``load-queries.json`` and ``freeze.json``. It is a script, not a test: pytest
does not collect it, and the design file is kept outside Git, so no test of the suite can read it.

It compares the 15 questions with their record ids, the quotes of each question, the columns Type,
Seen, Outcome and Record of the table of the functional set, the 50 rows of the load table and the
5 rows of the warm-up. A question whose id stands in ``reworded`` of the freeze file is left out of
the comparison of question texts, and is counted.

When all is equal it prints one line and exits 0. On a difference it prints one line for each id
and field, never a text, and exits 1. Without an argument it prints its usage and exits 2.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

DATA = Path("data/evaluation")
USAGE = "usage: uv run python tests/evaluation/compare_set_with_design.py <path of the design file>"
TYPE_WORDS = {
    "one fact": "one_fact",
    "several parts": "several_parts",
    "not answerable": "not_answerable",
    "department lookup": "department_lookup",
    "document check": "document_check",
    "invalid input": "invalid_input",
}
QUERY_TYPES = {
    "simple": ("simple", None),
    "check": ("check", None),
    "lookup": ("lookup", None),
    "several parts": ("several_parts", None),
    "not answerable, far": ("not_answerable", "far"),
    "not answerable, near": ("not_answerable", "near"),
}
QUOTE_LINE = re.compile(r'^\s+- quote \((p\d\d)\): "(.*)"\s*$', re.M)
QUESTION_LINE = re.compile(r'^- Question: "(.*?)"(.*)$', re.M)
RECORD_WORDS = re.compile(r"sent with the record id `([^`]+)`")


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _table(lines: list[str], heading: str) -> list[list[str]]:
    """The body rows of the first table after the first line that starts with the heading."""
    start = next((i for i, line in enumerate(lines) if line.startswith(heading)), None)
    rows: list[list[str]] = []
    for line in lines[start + 1 :] if start is not None else []:
        if line.startswith("|"):
            rows.append(_cells(line))
        elif rows:
            break
    return rows[2:]


def _sections(lines: list[str]) -> dict[str, str]:
    """The text of each ``### E..`` section, up to the next heading of any level."""
    found: dict[str, list[str]] = {}
    current = None
    for line in lines:
        heading = re.match(r"^### (E\d\d): ", line)
        if heading:
            current = heading.group(1)
            found[current] = []
        elif line.startswith("#"):
            current = None
        elif current:
            found[current].append(line)
    return {key: "\n".join(body) for key, body in found.items()}


def _record(cell: str) -> str | None:
    match = re.search(r"R-\d\d", cell)
    return match.group(0) if match else None


def _questions(design: list[str], entries: dict, reworded: set[str]) -> tuple[list[str], int]:
    problems: list[str] = []
    sections = _sections(design)
    table = {row[0]: row for row in _table(design, "## The functional set")}
    if set(sections) != set(entries):
        problems.append("set: the ids of the questions")
    quotes_seen = 0
    for qid, text in sections.items():
        entry = entries.get(qid)
        row = table.get(qid)
        asked = QUESTION_LINE.search(text)
        if entry is None or row is None or asked is None:
            problems.append(f"{qid}: entry, table row or question line")
            continue
        if qid not in reworded and entry["question"] != asked.group(1):
            problems.append(f"{qid}: question")
        record = RECORD_WORDS.search(asked.group(2))
        if entry["record_id"] != (record.group(1) if record else None):
            problems.append(f"{qid}: record_id")
        quotes = sorted(QUOTE_LINE.findall(text))
        quotes_seen += len(quotes)
        held = [(q["source_id"], q["text"]) for f in entry["facts"] for q in f.get("quotes", [])]
        if quotes != sorted(held):
            problems.append(f"{qid}: quotes")
        if TYPE_WORDS.get(row[1]) != entry["type"]:
            problems.append(f"{qid}: type")
        if ("seen_record" if row[3] == "seen record" else "new") != entry["seen"]:
            problems.append(f"{qid}: seen")
        if row[4] != entry["expect"]["outcome"]:
            problems.append(f"{qid}: outcome")
        if _record(row[9]) != entry["record_id"]:
            problems.append(f"{qid}: record")
    return problems, quotes_seen


def _rows(design: list[str], heading: str, held: list[dict], *, load: bool) -> list[str]:
    """Compare a table of the design with the list of the load file; ``load`` for the 50 queries."""
    problems: list[str] = []
    rows = _table(design, heading)
    if [row[0] for row in rows] != [item["id"] for item in held]:
        problems.append(f"{heading[4:]}: the ids or their order")
    by_id = {item["id"]: item for item in held}
    for row in rows:
        item = by_id.get(row[0])
        if item is None:
            continue
        kind, label = QUERY_TYPES[row[2 if load else 1]]
        record_at, query_at = (4, 5) if load else (2, 3)
        checks = [
            ("type", item["type"] == kind),
            ("record", item["record_id"] == (None if row[record_at] == "none" else row[record_at])),
            ("query", item["query"] == row[query_at]),
        ]
        if load:
            checks += [
                ("block", item["block"] == int(row[1])),
                ("label", item["label"] == label),
                ("drawn_from", item["drawn_from"] == row[3]),
            ]
        problems += [f"{row[0]}: {field}" for field, same in checks if not same]
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(USAGE)
        return 2
    try:
        design = Path(argv[1]).read_text(encoding="utf-8").split("\n")
        questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
        queries = json.loads((DATA / "load-queries.json").read_text(encoding="utf-8"))
        freeze = json.loads((DATA / "freeze.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("cannot read the design file or a set file")
        return 1
    entries = {entry["id"]: entry for entry in questions["questions"]}
    reworded = set(freeze["reworded"]) & set(entries)
    problems, quotes = _questions(design, entries, reworded)
    problems += _rows(design, "### The 50 queries", queries["queries"], load=True)
    problems += _rows(design, "### The warm-up", queries["warmup"], load=False)
    if problems:
        print("\n".join(problems))
        return 1
    print(
        f"the set files equal the design: {len(entries)} questions, {quotes} quotes, "
        f"{len(queries['queries'])} queries, {len(queries['warmup'])} warm-up queries, "
        f"{len(reworded)} reworded"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
