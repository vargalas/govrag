"""The evidence cap, the tool results as lines, the marker check, the citations and the fixed
sentences of the answer (D5-11, D5-15).

- ``select_evidence`` spreads the cap over the tasks: each retrieval task's best kept passage
  first, then the next ones task by task in turn, so no page crowds out the others.
- ``tool_lines`` writes each tool result as one line of fixed words and the vocabulary's
  descriptions, so the answer call reads no envelope and no id it could repeat.
- ``check_summary`` states the result of the document check in the same words, by code, and cites
  its marker: the answer begins with it, whatever a model makes of the tool line (D5-15).
- ``check_markers`` removes each marker that names no passage and no tool result of this run;
  ``citations_for`` resolves the markers that stay.
- ``FIXED_ANSWER`` is the answer without evidence, and ``NOTES`` the sentences that code adds to
  an answer, so they do not depend on the model.

Standard library and the workflow's own lists only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from govrag.agent.state import CHECK, LOOKUP, RETRIEVE
from govrag.agent.vocabulary import CONDITIONS, IF_APPLICABLE, describe

NOT_ENOUGH = "Not enough evidence"
FIXED_ANSWER = f"{NOT_ENOUGH}. The guidance in this corpus does not cover this question."
NOTES: Mapping[str, str] = {
    "check_needs_record": (
        "A completeness check needs a fictitious record, and no record was attached."
    ),
    "check_not_done": "The completeness check could not be done for this application.",
    "limit_reached": "A limit of this run was reached, so some parts were not looked up.",
}
LIMIT_NOTE = "limit_reached"

# A marker: square brackets around passage numbers or T and a tool result's number, divided by
# commas, such as [2], [T1] or [1, 3]. Anything else in brackets, such as [sic], is not one.
_MARKER = re.compile(r"(?P<space> ?)\[(?P<body>\s*T?\d+(?:\s*,\s*T?\d+)*\s*)\]")
_CONDITION_TEXT = {**dict(CONDITIONS), IF_APPLICABLE: "it applies in the applicant's circumstances"}


def select_evidence(
    tasks: Sequence[Mapping[str, Any]], retrieved: Sequence[Mapping[str, Any]], cap: int
) -> list[dict[str, Any]]:
    """At most ``cap`` kept passages: for each retrieval task in order its kept passage of the
    lowest rank, then task by task in turn each task's next kept passage by rank. A chunk that two
    tasks kept appears once, at its first place. The passages are copies."""
    queues: list[list[Mapping[str, Any]]] = []
    for task in tasks:
        if task.get("op") != RETRIEVE:
            continue
        kept = [
            passage
            for passage in retrieved
            if passage.get("task_id") == task.get("task_id") and passage.get("kept") is True
        ]
        queues.append(sorted(kept, key=lambda passage: passage.get("rank", 0)))
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    while len(chosen) < cap and any(queues):
        for queue in queues:
            while queue:
                passage = queue.pop(0)
                if passage["chunk_id"] not in seen:
                    seen.add(passage["chunk_id"])
                    chosen.append(dict(passage))
                    break
            if len(chosen) >= cap:
                break
    return chosen


def _group(type_ids: Sequence[str]) -> str:
    return " or ".join(describe(type_id) for type_id in type_ids)


def _groups(items: Sequence[Mapping[str, Any]]) -> str:
    return "; ".join(_group(item["any_of"]) for item in items) or "none"


def _conditional(items: Sequence[Mapping[str, Any]]) -> str:
    shown = [
        f"{_group(item['any_of'])} (only if "
        f"{' and '.join(_CONDITION_TEXT[code] for code in item['depends_on'])})"
        for item in items
    ]
    return "; ".join(shown) or "none"


def _lookup_line(result: Mapping[str, Any]) -> str:
    return "; ".join(
        f"{row['office']}: {row['how']} ({row['source_id']})" for row in result["rows"]
    )


def _check_line(result: Mapping[str, Any]) -> str:
    return (
        f"complete: {result['complete']}. "
        f"Missing: {_groups(result['missing'])}. "
        f"Depends on a condition: {_conditional(result['conditional'])}. "
        f"Supplied: {_groups(result['satisfied'])}."
    )


def tool_lines(
    tasks: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    """One line for each tool task whose tool ran and gave ``ok``, as ``<tool>: <result>``, and the
    task of each line, in task order; these are [T1] to [Tm] of the answer."""
    lines: list[str] = []
    shown: list[dict[str, Any]] = []
    for task in tasks:
        envelope = task.get("tool_result")
        if task.get("op") not in (LOOKUP, CHECK) or not envelope:
            continue
        if envelope.get("status") != "ok" or task.get("status") == "failed":
            continue
        result = envelope["result"]
        text = _lookup_line(result) if task["op"] == LOOKUP else _check_line(result)
        lines.append(f"{task['op']}: {text}")
        shown.append(dict(task))
    return lines, shown


_HEADLINES = {
    "yes": "The fictitious application record is complete and nothing is missing",
    "no": "The fictitious application record is not complete",
    "depends": (
        "The fictitious application record is complete as far as the check can tell,"
        " but a document may still be needed under a condition"
    ),
}


def _bullets(items: Sequence[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _one_of(type_ids: Sequence[str]) -> str:
    """A requirement as the description of its one type, or ``one of:`` and the descriptions of
    its types after semicolons, since a description holds commas."""
    if len(type_ids) == 1:
        return describe(type_ids[0])
    return "one of: " + "; ".join(describe(type_id) for type_id in type_ids)


def _statement(result: Mapping[str, Any], marker: str) -> str:
    blocks = [f"{_HEADLINES[result['complete']]} {marker}."]
    held = [describe(item["supplied"]) for item in result["satisfied"]]
    blocks.append(
        f"It holds:\n{_bullets(held)}" if held else "It holds none of the required documents."
    )
    if result["missing"]:
        missing = [_one_of(item["any_of"]) for item in result["missing"]]
        blocks.append(f"Missing:\n{_bullets(missing)}")
    if result["conditional"]:
        conditional = [
            f"{_one_of(item['any_of'])}, only if "
            f"{' and '.join(_CONDITION_TEXT[code] for code in item['depends_on'])}"
            for item in result["conditional"]
        ]
        blocks.append(f"Needed only under a condition:\n{_bullets(conditional)}")
    return "\n\n".join(blocks)


def check_summary(tool_tasks: Sequence[Mapping[str, Any]]) -> str:
    """The statement of the first document check among ``tool_tasks``, which are the tasks of
    [T1] to [Tm] that ``tool_lines`` gives; the empty text when none is a check.

    The statement is written by code from the result and the vocabulary's descriptions: whether
    the fictitious record is complete, what it holds, each missing requirement (a requirement of
    several types as ``one of:`` and its types) and each that is needed only under a condition,
    with the condition in the words of ``CONDITIONS``. Its first line ends with the marker of
    the check, so the answer cites the result whatever the model writes.
    """
    for number, task in enumerate(tool_tasks, start=1):
        if task.get("op") == CHECK:
            return _statement(task["tool_result"]["result"], f"[T{number}]")
    return ""


@dataclass(frozen=True)
class MarkerCheck:
    """The answer with the markers of nothing in this run removed, the markers kept (each once, in
    the order of first use) and the number of entries removed."""

    answer: str
    kept: list[str]
    removed: int


def _valid(entry: str, *, passages: int, tools: int) -> bool:
    if entry.startswith("T"):
        return 1 <= int(entry[1:]) <= tools
    return 1 <= int(entry) <= passages


def _canonical(entry: str) -> str:
    return f"T{int(entry[1:])}" if entry.startswith("T") else str(int(entry))


def check_markers(answer: str, *, passages: int, tools: int) -> MarkerCheck:
    """Remove each marker entry that names no passage from 1 to ``passages`` and no tool result
    from T1 to T``tools``, and count it. Brackets left empty go with one space before them; a
    marker whose entries all stay is left as it is."""
    kept: list[str] = []
    removed = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal removed
        entries = [entry.strip() for entry in match.group("body").split(",")]
        valid = [entry for entry in entries if _valid(entry, passages=passages, tools=tools)]
        removed += len(entries) - len(valid)
        for entry in valid:
            marker = f"[{_canonical(entry)}]"
            if marker not in kept:
                kept.append(marker)
        if len(valid) == len(entries):
            return match.group(0)
        if not valid:
            return ""
        return f"{match.group('space')}[{', '.join(valid)}]"

    return MarkerCheck(answer=_MARKER.sub(replace, answer), kept=kept, removed=removed)


def citations_for(
    kept_markers: Sequence[str],
    evidence: Sequence[Mapping[str, Any]],
    tool_tasks: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Each kept marker once, in the order of first use: a passage with its chunk id, source id,
    title and address; a tool result with its task id and tool."""
    citations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for marker in kept_markers:
        if marker in seen:
            continue
        seen.add(marker)
        entry = marker.strip("[]")
        if entry.startswith("T"):
            task = tool_tasks[int(entry[1:]) - 1]
            citations.append({"marker": marker, "task_id": task["task_id"], "tool": task["op"]})
        else:
            passage = evidence[int(entry) - 1]
            citations.append(
                {
                    "marker": marker,
                    "chunk_id": passage["chunk_id"],
                    "source_id": passage["source_id"],
                    "title": passage["title"],
                    "address": passage["address"],
                }
            )
    return citations
