"""The rubric file of the functional evaluation (data/evaluation/rubric.md).

Default suite. The marking rules stand in one file: four headings and 17 rule lines. A section is
the text from its ``## `` heading to the next ``## `` heading or the end of the file.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUBRIC = ROOT / "data" / "evaluation" / "rubric.md"

RUBRIC_HEADINGS = (
    "## The four checks",
    "## Runs that do not pass",
    "## The matching rule",
    "## The marks by reading",
)
RUBRIC_RULE_COUNTS = (4, 3, 6, 4)


def _sections(text: str) -> dict[str, str]:
    """Every ``## `` section of a Markdown text, by its heading line."""
    found: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.split("\n"):
        if line.startswith("## "):
            current = line.rstrip()
            found.setdefault(current, [])
        elif current is not None:
            found[current].append(line)
    return {heading: "\n".join(body) for heading, body in found.items()}


def _rule_lines(text: str) -> list[str]:
    """The rule lines of a section: a digit and a full stop, or a dash, at the start of a line."""
    return [line for line in text.split("\n") if re.match(r"(\d\. |- )", line)]


def test_the_rubric_file_has_its_four_headings_and_17_rule_lines() -> None:
    rubric = RUBRIC.read_text(encoding="utf-8")
    assert rubric.startswith("# The rubric of the functional evaluation\n")
    assert rubric.endswith("\n")
    sections = _sections(rubric)
    assert tuple(sections) == RUBRIC_HEADINGS
    counts = tuple(len(_rule_lines(sections[heading])) for heading in RUBRIC_HEADINGS)
    assert counts == RUBRIC_RULE_COUNTS
    assert sum(counts) == 17
