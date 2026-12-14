"""The department table, ``data/lookup/departments.json`` (D5-13; docs/DATA_SOURCES.md).

The table is hand-made by this project from the text of the stored GOV.UK pages and labelled
synthetic: it is not an official directory. The file is ``{"format": 1, "synthetic": true,
"note": ..., "categories": {<category id>: <plain description>, ...}, "rows": [...]}``. Each row
holds a category, the office or service, one sentence on how it is reached, and the source id
and address of the page that names it. Rows from different parts of the UK share a category, so
a category can have several rows; every category has at least one.

No text of the table holds a contact detail: the stored pages hold service telephone numbers,
postal addresses and a mailbox, and none of them is copied. The loader refuses an ``@``, three
digits in a row and a PO Box in the note, a category's description, an office and a ``how``.

An error names the file, the rule, and the number of the row or category it concerns; it never
quotes the row.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

FORMAT = 1
TOP_KEYS = ("format", "synthetic", "note", "categories", "rows")
ROW_KEYS = ("category", "office", "how", "source_id", "address")
_CATEGORY = re.compile(r"[a-z][a-z_]*")
_SOURCE_ID = re.compile(r"p[0-9]{2}")
# https://www.gov.uk and one or more path segments of lower-case letters, digits and hyphens, as
# the addresses of the corpus (govrag.corpus.sources): no query, no fragment, no other site.
_ADDRESS = re.compile(r"https://www\.gov\.uk(?:/[a-z0-9-]+)+")
_CONTACT = re.compile(r"@|\d{3}|\bP\.?\s*O\.?\s*Box\b", re.IGNORECASE)
_CONTACT_RULE = "holds an @, three digits in a row or a PO Box, which looks like a contact detail"


class DepartmentTableError(ValueError):
    """The department table is missing or breaks a rule."""


@dataclass(frozen=True)
class DepartmentRow:
    """One office or service for one category of request, and the page that names it."""

    category: str
    office: str
    how: str
    source_id: str
    address: str


@dataclass(frozen=True)
class DepartmentTable:
    """The categories, id to plain description in the file's order, and the rows in order."""

    categories: Mapping[str, str]
    rows: tuple[DepartmentRow, ...]

    def rows_of(self, category: str) -> tuple[DepartmentRow, ...]:
        """Every row of ``category``, in the table's order; ``KeyError`` for an unknown one."""
        if not isinstance(category, str) or category not in self.categories:
            raise KeyError("not a category of the department table")
        return tuple(row for row in self.rows if row.category == category)


def load_departments(path: Path) -> DepartmentTable:
    """The table of ``path``; ``DepartmentTableError`` when it is missing or breaks a rule."""
    path = Path(path)
    name = path.name
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise DepartmentTableError(f"there is no department table at {path}") from None
    except (OSError, UnicodeDecodeError):
        raise DepartmentTableError(f"{name} cannot be read as UTF-8 text") from None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        raise DepartmentTableError(f"{name} is not valid JSON") from None
    if not isinstance(data, dict):
        raise DepartmentTableError(f"{name} must be a JSON object")
    if type(data.get("format")) is not int or data["format"] != FORMAT:
        raise DepartmentTableError(f"{name}: the format must be {FORMAT}")
    if data.get("synthetic") is not True:
        raise DepartmentTableError(f"{name}: the table must be labelled synthetic: true")
    if set(data) != set(TOP_KEYS):
        raise DepartmentTableError(f"{name}: the keys must be exactly {', '.join(TOP_KEYS)}")
    note = data["note"]
    if not _text(note):
        raise DepartmentTableError(f"{name}: the note must not be blank")
    if _CONTACT.search(note):
        raise DepartmentTableError(f"{name}: the note {_CONTACT_RULE}")
    categories = _categories(name, data["categories"])
    entries = data["rows"]
    if not isinstance(entries, list) or not entries:
        raise DepartmentTableError(f"{name}: the rows must be a non-empty list")
    rows = tuple(
        _row(name, number, entry, categories) for number, entry in enumerate(entries, start=1)
    )
    for number, category in enumerate(categories, start=1):
        if not any(row.category == category for row in rows):
            raise DepartmentTableError(f"{name}, category {number}: the category has no row")
    return DepartmentTable(categories=MappingProxyType(categories), rows=rows)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _categories(name: str, value: object) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        raise DepartmentTableError(
            f"{name}: the categories must be a non-empty object of ids and descriptions"
        )
    for number, (category, description) in enumerate(value.items(), start=1):
        if not _CATEGORY.fullmatch(category):
            raise DepartmentTableError(
                f"{name}, category {number}: the id must be lower-case letters and underscores"
            )
        if not _text(description):
            raise DepartmentTableError(
                f"{name}, category {number}: the description must not be blank"
            )
        if _CONTACT.search(description):
            raise DepartmentTableError(
                f"{name}, category {number}: the description {_CONTACT_RULE}"
            )
    return dict(value)


def _row(name: str, number: int, entry: object, categories: Mapping[str, str]) -> DepartmentRow:
    def refuse(rule: str) -> DepartmentTableError:
        return DepartmentTableError(f"{name}, row {number}: {rule}")

    if not isinstance(entry, dict) or set(entry) != set(ROW_KEYS):
        raise refuse(f"the row must have exactly the keys {', '.join(ROW_KEYS)}")
    category, office, how, source_id, address = (entry[key] for key in ROW_KEYS)
    if not isinstance(category, str) or category not in categories:
        raise refuse("the category is not one of the table's categories")
    if not _text(office):
        raise refuse("the office must not be blank")
    if not _text(how) or not how.endswith("."):
        raise refuse("how must be one sentence that ends with a full stop")
    if _CONTACT.search(office) or _CONTACT.search(how):
        raise refuse(f"the office or how {_CONTACT_RULE}")
    if not isinstance(source_id, str) or not _SOURCE_ID.fullmatch(source_id):
        raise refuse("the source id must be p and two digits")
    if not isinstance(address, str) or not _ADDRESS.fullmatch(address):
        raise refuse("the address must be a page address that starts with https://www.gov.uk/")
    return DepartmentRow(
        category=category, office=office, how=how, source_id=source_id, address=address
    )
