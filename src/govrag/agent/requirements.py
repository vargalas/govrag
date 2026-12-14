"""The requirements table, ``data/lookup/requirements.json`` (D5-15).

The table is hand-made by this project from the text of the stored GOV.UK pages and labelled
synthetic: it is not an official list. The document check reads it, so the list of required
documents is the same for every run and no model is asked for it. The file is ``{"format": 1,
"synthetic": true, "note": ..., "rows": [...]}``. A row is one requirement of one case, with
exactly five keys:

- ``case``: one of the cases of the vocabulary; the table holds rows of ``first_adult_passport``
  only, and another case has no row (``RequirementsTable.rows_of`` gives an empty tuple);
- ``any_of``: the document types of which any one satisfies the requirement;
- ``only_if``: the condition codes that must all hold for the requirement to apply, or none;
- ``chunk_id``: the chunk of the passage that states the requirement;
- ``quote``: a short quote of that passage, so that a reader can check the row.

The loader checks the shape of the file against the closed lists of ``vocabulary.py``. That each
chunk is one that the chunker cuts from the corpus, and holds its quote, is proved by
``tests/agent/test_requirements_table.py``: a chunk id is a hash of the chunk's text, so a change
of a page changes the id, and the test then names the row.

An error names the file and the number of the row; it never quotes a value of the file.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from govrag.agent.vocabulary import CASES, CONDITION_CODES, TYPE_IDS

FORMAT = 1
TOP_KEYS = ("format", "synthetic", "note", "rows")
ROW_KEYS = ("case", "any_of", "only_if", "chunk_id", "quote")
QUOTE_MAX = 200
# A chunk id of the index: the page's source id, a hyphen and 12 hex digits (ingestion/plan.py).
_CHUNK_ID = re.compile(r"p[0-9]{2}-[0-9a-f]{12}")


class RequirementsTableError(ValueError):
    """The requirements table is missing or breaks a rule."""


@dataclass(frozen=True)
class RequirementRow:
    """One requirement of one case, and the passage that states it."""

    case: str
    any_of: tuple[str, ...]
    only_if: tuple[str, ...]
    chunk_id: str
    quote: str

    def as_item(self) -> dict[str, Any]:
        """The row as ``resolve_requirements`` reads an item: new lists, so the row stays as it
        is."""
        return {
            "any_of": list(self.any_of),
            "only_if": list(self.only_if),
            "chunk_id": self.chunk_id,
        }


@dataclass(frozen=True)
class RequirementsTable:
    """The rows of the file, in its order."""

    rows: tuple[RequirementRow, ...]

    def rows_of(self, case: str) -> tuple[RequirementRow, ...]:
        """Every row of ``case``, in the table's order; empty for a case that has no row, and
        ``KeyError`` for a name that is no case of the vocabulary."""
        if not isinstance(case, str) or case not in CASES:
            raise KeyError("not a case of the workflow")
        return tuple(row for row in self.rows if row.case == case)


def load_requirements(path: Path) -> RequirementsTable:
    """The table of ``path``; ``RequirementsTableError`` when it is missing or breaks a rule."""
    path = Path(path)
    name = path.name
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise RequirementsTableError(f"there is no requirements table at {path}") from None
    except (OSError, UnicodeDecodeError):
        raise RequirementsTableError(f"{name} cannot be read as UTF-8 text") from None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        raise RequirementsTableError(f"{name} is not valid JSON") from None
    if not isinstance(data, dict):
        raise RequirementsTableError(f"{name} must be a JSON object")
    if type(data.get("format")) is not int or data["format"] != FORMAT:
        raise RequirementsTableError(f"{name}: the format must be {FORMAT}")
    if data.get("synthetic") is not True:
        raise RequirementsTableError(f"{name}: the table must be labelled synthetic: true")
    if set(data) != set(TOP_KEYS):
        raise RequirementsTableError(f"{name}: the keys must be exactly {', '.join(TOP_KEYS)}")
    if not _text(data["note"]):
        raise RequirementsTableError(f"{name}: the note must not be blank")
    entries = data["rows"]
    if not isinstance(entries, list) or not entries:
        raise RequirementsTableError(f"{name}: the rows must be a non-empty list")
    rows = tuple(_row(name, number, entry) for number, entry in enumerate(entries, start=1))
    return RequirementsTable(rows=rows)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _closed_list(value: object, allowed: tuple[str, ...]) -> tuple[str, ...] | None:
    """The words of a list of allowed words, or None for anything else."""
    if not isinstance(value, list):
        return None
    if not all(isinstance(word, str) and word in allowed for word in value):
        return None
    return tuple(value)


def _row(name: str, number: int, entry: object) -> RequirementRow:
    def refuse(rule: str) -> RequirementsTableError:
        return RequirementsTableError(f"{name}, row {number}: {rule}")

    if not isinstance(entry, dict) or set(entry) != set(ROW_KEYS):
        raise refuse(f"the row must have exactly the keys {', '.join(ROW_KEYS)}")
    case, any_of, only_if, chunk_id, quote = (entry[key] for key in ROW_KEYS)
    if not isinstance(case, str) or case not in CASES:
        raise refuse("the case is not one of the cases of the workflow")
    types = _closed_list(any_of, TYPE_IDS)
    if not types:
        raise refuse("any_of must list document types of the vocabulary, at least one")
    if len(set(types)) != len(types):
        raise refuse("a document type is listed twice")
    codes = _closed_list(only_if, CONDITION_CODES)
    if codes is None:
        raise refuse("only_if must list condition codes of the workflow")
    if len(set(codes)) != len(codes):
        raise refuse("a condition code is listed twice")
    if not isinstance(chunk_id, str) or not _CHUNK_ID.fullmatch(chunk_id):
        raise refuse("the chunk id must be p, two digits, a hyphen and 12 lower-case hex digits")
    if not _text(quote):
        raise refuse("the quote must not be blank")
    if len(quote) > QUOTE_MAX:
        raise refuse(f"the quote must be at most {QUOTE_MAX} characters")
    return RequirementRow(case=case, any_of=types, only_if=codes, chunk_id=chunk_id, quote=quote)
