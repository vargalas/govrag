"""The functional set and the load file: their loaders and the run units (plan 07-01; D7-05, D7-27).

Standard library only. Nothing here imports LangGraph, a model client or the agent, and no path is
found through this module's own location: every path is an argument, and the defaults are relative
to the working directory, since the package runs this code from an installed wheel (06.1).

A refusal is a ``SetError`` of the form ``<file name>: <id>: <field>: <what is wrong>``. It is built
from the file's name, ids, key names and fixed words only, so no question, query, quote or answer
can reach a log through it.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

TYPES = (
    "one_fact",
    "several_parts",
    "not_answerable",
    "department_lookup",
    "document_check",
    "invalid_input",
)
TYPE_COUNTS = {
    "one_fact": 5,
    "several_parts": 3,
    "not_answerable": 2,
    "department_lookup": 2,
    "document_check": 2,
    "invalid_input": 1,
}
FACT_KINDS = ("strings", "read", "not", "begins", "fixed_answer")
LOAD_TYPES = ("simple", "check", "lookup", "several_parts", "not_answerable", "invalid")
LOAD_MIX = (
    "simple",
    "check",
    "simple",
    "lookup",
    "simple",
    "several_parts",
    "simple",
    "check",
    "not_answerable",
    "simple",
)
DEFAULT_DIR = Path("data/evaluation")  # relative to the working directory
QUESTIONS_FILE, QUERIES_FILE, FREEZE_FILE = "questions.json", "load-queries.json", "freeze.json"

OUTCOMES = ("answered", "partly_answered", "not_enough_evidence", "invalid_request")
ROUTES = ("simple", "planned", "invalid")
SEEN = ("new", "seen_record")
FORMAT = 1

_TOP_KEYS = ("format", "corpus_hash", "questions")
_ENTRY_KEYS = (
    "id",
    "type",
    "label",
    "seen",
    "question",
    "record_id",
    "session",
    "expect",
    "sources",
    "facts",
)
_EXPECT_KEYS = (
    "outcome",
    "routes",
    "searches",
    "tool",
    "model_calls",
    "verification",
    "standalone",
    "citations",
)
_EXPECT_OPTIONAL = ("tool_optional",)  # a key that only some entries have
_FACT_KEYS = {
    "strings": ("id", "kind", "any_of", "quotes"),
    "read": ("id", "kind", "sentence", "quotes"),
    "not": ("id", "kind", "any_of"),
    "begins": ("id", "kind", "with"),
    "fixed_answer": ("id", "kind", "reason"),
}
_TOOL_KEYS = {
    "lookup_department": ("op", "category", "rows"),
    "check_required_documents": ("op", "complete", "satisfied", "missing", "conditional"),
}
_QUERIES_KEYS = ("format", "mix", "queries", "warmup", "smoke")
_QUERY_KEYS = ("id", "block", "type", "label", "drawn_from", "record_id", "query")
_WARMUP_KEYS = ("id", "type", "record_id", "query")
_FREEZE_KEYS = ("format", "state", "frozen_on", "files", "dry_run", "reworded")

_ID = re.compile(r"[A-Z][0-9]{1,2}")
_FACT_ID = re.compile(r"[A-Z][0-9]")
_SOURCE_ID = re.compile(r"p[0-9]{2}")
_RECORD_ID = re.compile(r"R-[0-9]{2}")
_SESSION = re.compile(r"[a-z0-9-]{1,20}")
_WORD = re.compile(r"[a-z_]{1,40}")
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,40}")
_HASH = re.compile(r"[0-9a-f]{64}")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class SetError(ValueError):
    """A set, load or freeze file that a loader refuses. The message names no text of the file."""


def _fail(file: str, who: str, field: str, what: str) -> SetError:
    return SetError(f"{file}: {who}: {field}: {what}")


def _name(value: Any) -> str:
    """A key name or an id from a file, shown only when it looks like one."""
    return value if isinstance(value, str) and _NAME.fullmatch(value) else "?"


def _read(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        raise _fail(path.name, "-", "file", "cannot be read") from None
    try:
        return json.loads(text)
    except ValueError:
        raise _fail(path.name, "-", "file", "is not valid JSON") from None


def _exact(obj: Any, keys: Sequence[str], file: str, who: str, prefix: str = "") -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise _fail(file, who, prefix.rstrip(".") or "object", "is not an object")
    for key in obj:
        if key not in keys:
            raise _fail(file, who, f"{prefix}{_name(key)}", "unknown key")
    for key in keys:
        if key not in obj:
            raise _fail(file, who, f"{prefix}{key}", "missing")
    return obj


def _text(
    value: Any,
    file: str,
    who: str,
    field: str,
    *,
    pattern: re.Pattern[str] | None = None,
    null: bool = False,
) -> None:
    if value is None and null:
        return
    if not isinstance(value, str) or not value:
        raise _fail(file, who, field, "must be a non-empty string" + (" or null" if null else ""))
    if pattern is not None and not pattern.fullmatch(value):
        raise _fail(file, who, field, "has the wrong form")


def _number(value: Any, file: str, who: str, field: str, low: int, high: int | None = None) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < low
        or (high is not None and value > high)
    ):
        raise _fail(file, who, field, "is not a whole number in range")


def _list(
    value: Any, file: str, who: str, field: str, *, low: int = 0, high: int | None = None
) -> list[Any]:
    if not isinstance(value, list) or len(value) < low or (high is not None and len(value) > high):
        raise _fail(file, who, field, "is not a list of the allowed length")
    return value


def _texts(value: Any, file: str, who: str, field: str, *, low: int = 0) -> None:
    for item in _list(value, file, who, field, low=low):
        _text(item, file, who, field)


def _check_tool(tool: Any, file: str, who: str) -> None:
    if tool is None:
        return
    op = tool.get("op") if isinstance(tool, dict) else None
    if not isinstance(op, str) or op not in _TOOL_KEYS:
        raise _fail(file, who, "expect.tool.op", "unknown operation")
    _exact(tool, _TOOL_KEYS[op], file, who, "expect.tool.")
    if op == "lookup_department":
        _text(tool["category"], file, who, "expect.tool.category", pattern=_WORD)
        for row in _list(tool["rows"], file, who, "expect.tool.rows", low=1):
            _number(row, file, who, "expect.tool.rows", 1)
        return
    if tool["complete"] not in ("yes", "no"):
        raise _fail(file, who, "expect.tool.complete", "is not yes or no")
    for field in ("satisfied", "missing"):
        for group in _list(tool[field], file, who, f"expect.tool.{field}"):
            _texts(group, file, who, f"expect.tool.{field}", low=1)
    for item in _list(tool["conditional"], file, who, "expect.tool.conditional"):
        item = _exact(item, ("any_of", "depends_on"), file, who, "expect.tool.conditional.")
        _texts(item["any_of"], file, who, "expect.tool.conditional.any_of", low=1)
        _texts(item["depends_on"], file, who, "expect.tool.conditional.depends_on", low=1)


def _check_optional_tool(expect: dict[str, Any], file: str, who: str) -> None:
    """``tool_optional``: a lookup that the plan may run, and that the path accepts, beside no
    expected tool."""
    optional = _exact(
        expect["tool_optional"], ("op", "category"), file, who, "expect.tool_optional."
    )
    if optional["op"] != "lookup_department":
        raise _fail(file, who, "expect.tool_optional.op", "unknown operation")
    _text(optional["category"], file, who, "expect.tool_optional.category", pattern=_WORD)
    if expect["tool"] is not None:
        raise _fail(file, who, "expect.tool_optional", "is given beside a tool")


def _check_expect(expect: Any, file: str, who: str) -> None:
    named = [key for key in _EXPECT_OPTIONAL if isinstance(expect, dict) and key in expect]
    expect = _exact(expect, (*_EXPECT_KEYS, *named), file, who, "expect.")
    if expect["outcome"] not in OUTCOMES:
        raise _fail(file, who, "expect.outcome", "is not one of the four outcomes")
    for route in _list(expect["routes"], file, who, "expect.routes", low=1):
        if route not in ROUTES:
            raise _fail(file, who, "expect.routes", "holds an unknown route")
    _number(expect["searches"], file, who, "expect.searches", 0, 3)
    for calls in _list(expect["model_calls"], file, who, "expect.model_calls", low=1):
        _number(calls, file, who, "expect.model_calls", 0)
    verification = expect["verification"]
    if isinstance(verification, dict):
        _exact(verification, ("supported", "unsupported"), file, who, "expect.verification.")
        for key in ("supported", "unsupported"):
            _number(verification[key], file, who, f"expect.verification.{key}", 0)
    elif verification not in (None, "all_supported"):
        raise _fail(file, who, "expect.verification", "has the wrong form")
    standalone = expect["standalone"]
    if standalone is not None:
        _exact(standalone, ("differs", "holds"), file, who, "expect.standalone.")
        if not isinstance(standalone["differs"], bool):
            raise _fail(file, who, "expect.standalone.differs", "is not true or false")
        _texts(standalone["holds"], file, who, "expect.standalone.holds")
    if expect["citations"] not in (None, "none"):
        raise _fail(file, who, "expect.citations", "is not null or none")
    _check_tool(expect["tool"], file, who)
    if named:
        _check_optional_tool(expect, file, who)


def _check_quotes(quotes: Any, file: str, who: str, prefix: str) -> None:
    for quote in _list(quotes, file, who, f"{prefix}quotes"):
        quote = _exact(quote, ("source_id", "text"), file, who, f"{prefix}quotes.")
        _text(quote["source_id"], file, who, f"{prefix}quotes.source_id", pattern=_SOURCE_ID)
        _text(quote["text"], file, who, f"{prefix}quotes.text")


def _check_fact(fact: Any, file: str, who: str, seen: set[str]) -> None:
    fact_id = _name(fact.get("id")) if isinstance(fact, dict) else "?"
    prefix = f"facts.{fact_id}."
    if not isinstance(fact, dict) or fact.get("kind") not in FACT_KINDS:
        raise _fail(file, who, f"facts.{fact_id}.kind", "is not a known kind")
    fact = _exact(fact, _FACT_KEYS[fact["kind"]], file, who, prefix)
    _text(fact["id"], file, who, f"{prefix}id", pattern=_FACT_ID)
    if fact["id"] in seen:
        raise _fail(file, who, f"{prefix}id", "duplicate")
    seen.add(fact["id"])
    kind = fact["kind"]
    if kind in ("strings", "not"):
        _texts(fact["any_of"], file, who, f"{prefix}any_of", low=1)
    if kind in ("strings", "read"):
        _check_quotes(fact["quotes"], file, who, prefix)
    if kind == "read":
        _text(fact["sentence"], file, who, f"{prefix}sentence")
    elif kind == "begins":
        _text(fact["with"], file, who, f"{prefix}with")
    elif kind == "fixed_answer":
        _text(fact["reason"], file, who, f"{prefix}reason", pattern=_WORD)


def _who(entry: Any, index: int) -> str:
    entry_id = entry.get("id") if isinstance(entry, dict) else None
    if isinstance(entry_id, str) and _ID.fullmatch(entry_id):
        return entry_id
    return f"#{index + 1}"


def _check_entry(
    entry: Any, index: int, file: str, ids: set[str], sessions: dict[str, int]
) -> None:
    who = _who(entry, index)
    entry = _exact(entry, _ENTRY_KEYS, file, who)
    _text(entry["id"], file, who, "id", pattern=_ID)
    if entry["id"] in ids:
        raise _fail(file, who, "id", "duplicate")
    ids.add(entry["id"])
    if entry["type"] not in TYPES:
        raise _fail(file, who, "type", "is not one of the six types")
    _text(entry["label"], file, who, "label")
    if entry["seen"] not in SEEN:
        raise _fail(file, who, "seen", "is not new or seen_record")
    _text(entry["question"], file, who, "question")
    _text(entry["record_id"], file, who, "record_id", pattern=_RECORD_ID, null=True)
    session = entry["session"]
    _text(session, file, who, "session", pattern=_SESSION, null=True)
    if session is not None:
        if session in sessions and sessions[session] != index - 1:
            raise _fail(file, who, "session", "is shared by entries that do not stand together")
        sessions[session] = index
    _check_expect(entry["expect"], file, who)
    for group in _list(entry["sources"], file, who, "sources"):
        for source_id in _list(group, file, who, "sources", low=1):
            _text(source_id, file, who, "sources", pattern=_SOURCE_ID)
    fact_ids: set[str] = set()
    for fact in _list(entry["facts"], file, who, "facts", low=1, high=4):
        _check_fact(fact, file, who, fact_ids)


def load_questions(path: Path) -> dict[str, Any]:
    """The functional set's object, checked. The counts by type are not the loader's rule."""
    file = path.name
    data = _exact(_read(path), _TOP_KEYS, file, "-")
    if data["format"] != FORMAT or isinstance(data["format"], bool):
        raise _fail(file, "-", "format", "must be 1")
    _text(data["corpus_hash"], file, "-", "corpus_hash", pattern=_HASH)
    ids: set[str] = set()
    sessions: dict[str, int] = {}
    for index, entry in enumerate(_list(data["questions"], file, "-", "questions", low=1)):
        _check_entry(entry, index, file, ids, sessions)
    return data


def units(questions: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    """The entries in file order; consecutive entries of one session form one unit."""
    grouped: list[list[dict[str, Any]]] = []
    previous: str | None = None
    for entry in questions["questions"]:
        session = entry["session"]
        if session is not None and grouped and session == previous:
            grouped[-1].append(entry)
        else:
            grouped.append([entry])
        previous = session
    return grouped


def _check_query(row: Any, keys: Sequence[str], file: str, ids: set[str]) -> dict[str, Any]:
    who = _name(row.get("id")) if isinstance(row, dict) else "?"
    row = _exact(row, keys, file, who)
    _text(row["id"], file, who, "id", pattern=_ID)
    if row["id"] in ids:
        raise _fail(file, who, "id", "duplicate")
    ids.add(row["id"])
    if row["type"] not in LOAD_TYPES:
        raise _fail(file, who, "type", "is not a load type")
    _text(row["record_id"], file, who, "record_id", pattern=_RECORD_ID, null=True)
    _text(row["query"], file, who, "query")
    if "block" in row:
        _number(row["block"], file, who, "block", 1)
        _text(row["label"], file, who, "label", null=True)
        _text(row["drawn_from"], file, who, "drawn_from", pattern=_ID, null=True)
    return row


def load_queries(path: Path) -> dict[str, Any]:
    """The load file's object, checked: whole blocks of the mix, each equal to it by position."""
    file = path.name
    data = _exact(_read(path), _QUERIES_KEYS, file, "-")
    if data["format"] != FORMAT or isinstance(data["format"], bool):
        raise _fail(file, "-", "format", "must be 1")
    mix = _list(data["mix"], file, "-", "mix", low=1)
    for kind in mix:
        if kind not in LOAD_TYPES:
            raise _fail(file, "-", "mix", "holds an unknown load type")
    ids: set[str] = set()
    queries = _list(data["queries"], file, "-", "queries", low=1)
    if len(queries) % len(mix):
        raise _fail(file, "-", "queries", "do not form whole blocks of the mix")
    for index, row in enumerate(queries):
        row = _check_query(row, _QUERY_KEYS, file, ids)
        if row["block"] != index // len(mix) + 1:
            raise _fail(file, row["id"], "block", "is not the number of its place")
        if row["type"] != mix[index % len(mix)]:
            raise _fail(file, row["id"], "type", "differs from the mix at its position")
    warmup_ids: list[str] = []
    for row in _list(data["warmup"], file, "-", "warmup"):
        warmup_ids.append(_check_query(row, _WARMUP_KEYS, file, ids)["id"])
    smoke = _list(data["smoke"], file, "-", "smoke")
    listed = [item for item in smoke if isinstance(item, str)]
    if (
        len(listed) != len(smoke)
        or len(set(listed)) != len(listed)
        or not set(listed) <= set(warmup_ids)
    ):
        raise _fail(file, "-", "smoke", "is not a list of different warm-up ids")
    return data


def block(queries: Mapping[str, Any], number: int) -> list[dict[str, Any]]:
    """The queries of one block, in file order."""
    return [row for row in queries["queries"] if row["block"] == number]


def file_sha256(path: Path) -> str:
    """The SHA-256 of a file's bytes, as hexadecimal digits."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_freeze(path: Path) -> dict[str, Any]:
    """The freeze file's object, checked."""
    file = path.name
    data = _exact(_read(path), _FREEZE_KEYS, file, "-")
    if data["format"] != FORMAT or isinstance(data["format"], bool):
        raise _fail(file, "-", "format", "must be 1")
    if data["state"] not in ("open", "frozen"):
        raise _fail(file, "-", "state", "is not open or frozen")
    if data["frozen_on"] is not None:
        _text(data["frozen_on"], file, "-", "frozen_on", pattern=_DATE)
        try:
            datetime.date.fromisoformat(data["frozen_on"])
        except ValueError:
            raise _fail(file, "-", "frozen_on", "is not a date") from None
    files = _exact(data["files"], (QUESTIONS_FILE, QUERIES_FILE), file, "-", "files.")
    for name, digest in files.items():
        _text(digest, file, "-", f"files.{name}", pattern=_HASH)
    if data["dry_run"] is not None and not isinstance(data["dry_run"], dict):
        raise _fail(file, "-", "dry_run", "is not null or an object")
    for item in _list(data["reworded"], file, "-", "reworded"):
        _text(item, file, "-", "reworded", pattern=_ID)
    return data


def check_freeze(directory: Path, *, need_frozen: bool) -> dict[str, Any]:
    """The freeze file's object, when both set files equal their recorded checksums.

    With ``need_frozen`` a set whose state is still ``open`` is refused too: a recorded run starts
    only on a frozen set (D7-05).
    """
    freeze = load_freeze(directory / FREEZE_FILE)
    for name, recorded in freeze["files"].items():
        try:
            actual = file_sha256(directory / name)
        except OSError:
            raise _fail(FREEZE_FILE, name, "file", "cannot be read") from None
        if actual != recorded:
            raise SetError(f"{FREEZE_FILE}: {name} differs from its recorded checksum")
    if need_frozen and freeze["state"] != "frozen":
        raise _fail(FREEZE_FILE, "-", "state", "the set is not frozen")
    return freeze
