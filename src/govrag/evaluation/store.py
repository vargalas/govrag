"""The writers of the evaluation files and the reading of a run file (plan 07-03).

Every writer applies the acceptance rule of ``accept`` first, and the ids-only rule where the file
holds ids, and does so before a folder or a file is created: a refused payload leaves nothing
behind (D7-14, D7-19). No function takes a switch that turns a check off.

- A result is appended as one line, in one ``os.write`` on a file opened with ``O_APPEND``, followed
  by one ``os.fsync``. A stop loses at most the requests in flight (D7-25).
- A JSON file is written beside its place, in the same directory, and then renamed with
  ``os.replace``. The temporary file is never made in the system's temporary folder: in the package
  the evidence folder is a bind mount, another file system, and a rename across the two fails.
- ``read_lines`` drops a torn last line and says so; every complete line must be a JSON object.

A refusal or a ``StoreError`` names a closed word, a key's name or a line number, never a value.
The module imports ``govrag.guard``, the acceptance rule and the standard library.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from govrag.evaluation.accept import Policy, Refused, accept, check_place
from govrag.guard import refuse_stand_in_output

# The keys that Phase 5's file of runs already keeps out, and no string over 80 characters (D7-19).
FORBIDDEN_KEYS = frozenset(
    {"question", "query", "answer", "text", "case", "reason", "message", "label"}
)
MAX_STRING = 80
WHAT_LINE = "a run file"
WHAT_ANSWERS = "the answers file"
WHAT_JSON = "an evidence file"


class StoreError(Exception):
    """A file of the evaluation is not what it should be; the text names a line or a key at most."""


def _walk(payload: object) -> Iterator[tuple[str, object, object]]:
    """Every key and every string of the payload at any depth, as ``("key", key, value)`` and
    ``("string", the key it stands under, the string)``."""
    stack: list[tuple[object, object]] = [(payload, "payload")]
    while stack:
        value, owner = stack.pop()
        if isinstance(value, Mapping):
            for key, child in value.items():
                yield "key", key, child
                stack.append((child, key))
        elif isinstance(value, list | tuple):
            stack.extend((child, owner) for child in value)
        elif isinstance(value, str):
            yield "string", owner, value


def check_ids_only(payload: object) -> None:
    """Refuse a key of ``FORBIDDEN_KEYS`` at any depth (``forbidden_key``), then a string, or a
    key, of more than 80 characters (``long_string``). The refusal names the key; never a value."""
    for kind, name, _ in _walk(payload):
        if kind == "key" and isinstance(name, str) and name in FORBIDDEN_KEYS:
            raise Refused("forbidden_key", name)
    for kind, name, value in _walk(payload):
        if kind == "string" and isinstance(value, str) and len(value) > MAX_STRING:
            raise Refused("long_string", name)
        if kind == "key" and isinstance(name, str) and len(name) > MAX_STRING:
            raise Refused("long_string", name)


def _encode(row: Mapping[str, Any]) -> bytes:
    text = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return text.encode("utf-8") + b"\n"


def _append(path: Path, row: Mapping[str, Any]) -> None:
    """One ``os.write`` of the whole line and one ``os.fsync``. The line is encoded first, so a
    value that JSON cannot hold leaves nothing behind."""
    data = _encode(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(descriptor, view) :]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def append_line(path: Path, line: Mapping[str, Any], policy: Policy) -> None:
    """Append a line of a run file: the place, the acceptance rule and the ids-only rule first."""
    path = Path(path)
    check_place(path, policy)
    accept(line, policy, what=WHAT_LINE)
    check_ids_only(line)
    _append(path, line)


def append_answer(path: Path, row: Mapping[str, Any], policy: Policy) -> None:
    """Append a row of the answers file. An answer is text, so the ids-only rule is not applied."""
    path = Path(path)
    check_place(path, policy)
    accept(row, policy, what=WHAT_ANSWERS)
    _append(path, row)


def write_json(
    path: Path, payload: Mapping[str, Any], policy: Policy | None, *, ids_only: bool
) -> None:
    """Write a JSON file beside its place and rename it into it.

    With a policy: the place and the acceptance rule. Without one: ``refuse_stand_in_output``
    alone (the manifest, whose command lines are longer than 80 characters). With ``ids_only``:
    the ids-only rule too. All of them run before anything is created.
    """
    path = Path(path)
    if policy is not None:
        check_place(path, policy)
        accept(payload, policy, what=WHAT_JSON)
    else:
        refuse_stand_in_output(payload, what=WHAT_JSON)
    if ids_only:
        check_ids_only(payload)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _reject_constant(name: str) -> None:
    raise ValueError(name)


def _parse_line(raw: bytes, number: int) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except ValueError:
        raise StoreError(f"line {number} is not a JSON object") from None
    if not isinstance(value, dict):
        raise StoreError(f"line {number} is not a JSON object")
    return value


def read_lines(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """The complete lines of a run file, and whether a torn last line was dropped.

    Bytes after the last line end are a torn line. Every complete line must be a JSON object;
    another raises ``StoreError`` with its number. A missing file gives no lines.
    """
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return [], False
    end = data.rfind(b"\n")
    complete = data[: end + 1].split(b"\n")[:-1]
    lines = [_parse_line(raw, number) for number, raw in enumerate(complete, start=1)]
    return lines, len(data) > end + 1


def prepare_resume(path: Path) -> bool:
    """Cut a torn last line off the file and sync it; true when something was cut.

    Without this the next appended line would be glued to the torn one (D7-25).
    """
    try:
        with open(path, "r+b") as handle:
            data = handle.read()
            keep = data.rfind(b"\n") + 1
            if keep == len(data):
                return False
            handle.truncate(keep)
            handle.flush()
            os.fsync(handle.fileno())
    except FileNotFoundError:
        return False
    return True


def latest(lines: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The last line of each id: when an id was sent again, the later line counts."""
    return {line["id"]: line for line in lines}  # the same objects, not copies


def pending(units: Sequence[Sequence[str]], lines: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    """The units, in order, in which an id has no line. An error's line is a line: an error is not
    sent again. A unit of two (the pair of one session) is sent again together."""
    done = {line["id"] for line in lines}
    return [list(unit) for unit in units if any(question_id not in done for question_id in unit)]


def next_attempt(lines: Sequence[Mapping[str, Any]], question_id: str) -> int:
    """The attempt of the next line of this id: 1 for the first, one more for each line before."""
    return 1 + sum(1 for line in lines if line["id"] == question_id)
