"""The marks by reading: which facts need one, the file's form, the lookup of a mark (plan 07-02).

D7-07: the key facts that a function cannot settle are marked by reading, by the session, against
the rubric. No model is a judge. The marks go into ``marks.json``::

    {"format": 1, "marker": "session", "date": "2026-12-14", "read_by": null,
     "marks": [{"id": "E03", "fact": "K3", "answer_id": "0123456789abcdef", "mark": "met",
                "why": "one line"}, ...]}

``marker`` and ``read_by`` are role words (``session``, ``owner``, ``verifier``), never a name;
``read_by`` is null until the owner or the verifier has read the marks. A mark is used only for the
answer whose id it carries, so a mark never moves to another answer.

Standard library only. A refusal is a ``MarksError`` of the form ``marks: <question id>: <fact
id>: <what is wrong>``, built from ids, key names and fixed words, so no ``why`` text reaches it.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MARK_VALUES = ("met", "not met")
FORMAT = 1
MAX_WHY = 200

_TOP_KEYS = ("format", "marker", "date", "read_by", "marks")
_MARK_KEYS = ("id", "fact", "answer_id", "mark", "why")
_ROLE = re.compile(r"[a-z]{1,20}")
_QUESTION_ID = re.compile(r"[A-Z][0-9]{1,2}")
_FACT_ID = re.compile(r"[A-Z][0-9]")
_ANSWER_ID = re.compile(r"[0-9a-f]{16}")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,40}")


class MarksError(ValueError):
    """A marks file that is refused. The message names ids and fields, never a ``why``."""


def _fail(question: str, fact: str, what: str) -> MarksError:
    return MarksError(f"marks: {question}: {fact}: {what}")


def _name(value: Any) -> str:
    return value if isinstance(value, str) and _NAME.fullmatch(value) else "?"


def answer_id(answer: str) -> str:
    """The first 16 hexadecimal digits of the SHA-256 of the answer's UTF-8 bytes."""
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()[:16]


def needed(facts: Sequence[Mapping[str, Any]]) -> list[str]:
    """The ids of the facts whose result is ``to_read``, in order."""
    return [fact["id"] for fact in facts if fact["result"] == "to_read"]


def _role(value: Any, field: str, *, null: bool = False) -> None:
    if value is None and null:
        return
    if not isinstance(value, str) or not _ROLE.fullmatch(value):
        raise _fail("-", "-", f"{field} is not a role word")


def template(
    needs: Mapping[str, Sequence[str]],
    answer_ids: Mapping[str, str],
    *,
    marker: str,
    date: str,
) -> dict[str, Any]:
    """The marks file with one entry per fact to read, ``mark`` and ``why`` null."""
    _role(marker, "marker")
    return {
        "format": FORMAT,
        "marker": marker,
        "date": date,
        "read_by": None,
        "marks": [
            {
                "id": question,
                "fact": fact,
                "answer_id": answer_ids[question],
                "mark": None,
                "why": None,
            }
            for question, facts in needs.items()
            for fact in facts
        ],
    }


def _exact(obj: Any, keys: Sequence[str], question: str, fact: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise _fail(question, fact, "is not an object")
    for key in obj:
        if key not in keys:
            raise _fail(question, fact, f"unknown key {_name(key)}")
    for key in keys:
        if key not in obj:
            raise _fail(question, fact, f"missing key {key}")
    return obj


def _check_entry(entry: Any, complete: bool, seen: set[tuple[str, str]]) -> None:
    ids = (
        (_name(entry.get("id")), _name(entry.get("fact")))
        if isinstance(entry, dict)
        else ("?", "?")
    )
    question, fact = ids
    entry = _exact(entry, _MARK_KEYS, question, fact)
    if not isinstance(entry["id"], str) or not _QUESTION_ID.fullmatch(entry["id"]):
        raise _fail(question, fact, "id has the wrong form")
    if not isinstance(entry["fact"], str) or not _FACT_ID.fullmatch(entry["fact"]):
        raise _fail(question, fact, "fact has the wrong form")
    if (entry["id"], entry["fact"]) in seen:
        raise _fail(question, fact, "the fact is marked twice")
    seen.add((entry["id"], entry["fact"]))
    if not isinstance(entry["answer_id"], str) or not _ANSWER_ID.fullmatch(entry["answer_id"]):
        raise _fail(question, fact, "answer_id is not 16 hexadecimal digits")
    mark, why = entry["mark"], entry["why"]
    if mark is None:
        if complete:
            raise _fail(question, fact, "mark is null")
    elif mark not in MARK_VALUES:
        raise _fail(question, fact, "mark is not one of the two values")
    if why is not None and (
        not isinstance(why, str) or not why or len(why) > MAX_WHY or "\n" in why or "\r" in why
    ):
        raise _fail(question, fact, f"why is not one line of 1 to {MAX_WHY} characters")
    if mark is not None and why is None:
        raise _fail(question, fact, "why is missing")


def load_marks(path: Path, *, complete: bool) -> dict[str, Any]:
    """Read the marks file at ``path`` and nothing else. With ``complete`` a null mark is refused;
    without it a template that is partly filled is read."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        raise _fail("-", "-", "the file cannot be read") from None
    except ValueError:
        raise _fail("-", "-", "the file is not valid JSON") from None
    data = _exact(data, _TOP_KEYS, "-", "-")
    if data["format"] != FORMAT or isinstance(data["format"], bool):
        raise _fail("-", "-", "format must be 1")
    _role(data["marker"], "marker")
    _role(data["read_by"], "read_by", null=True)
    try:
        if not isinstance(data["date"], str) or not _DATE.fullmatch(data["date"]):
            raise ValueError
        datetime.date.fromisoformat(data["date"])
    except ValueError:
        raise _fail("-", "-", "date is not an ISO date") from None
    if not isinstance(data["marks"], list):
        raise _fail("-", "-", "marks is not a list")
    seen: set[tuple[str, str]] = set()
    for entry in data["marks"]:
        _check_entry(entry, complete, seen)
    return data


def mark_of(
    marks: Mapping[str, Any] | None, question_id: str, fact_id: str, answer_id: str
) -> str | None:
    """``met`` or ``not met`` for the fact of the question, when the mark was given for the answer
    with this id; else none."""
    if marks is None:
        return None
    for entry in marks["marks"]:
        if (
            entry["id"] == question_id
            and entry["fact"] == fact_id
            and entry["answer_id"] == answer_id
        ):
            return entry["mark"] if entry["mark"] in MARK_VALUES else None
    return None
