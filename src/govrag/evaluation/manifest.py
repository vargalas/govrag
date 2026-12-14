"""The manifest's runs and their events (plan 07-03; D7-19, D7-25; S7-01, items 2, 3 and 7).

A manifest file records what ran and every start, stop and resume of it::

    {"format": 1, "kind": "load", "stamp": {...},
     "runs": {"pass-1": {"route": "development", "file": "pass-1.jsonl", "concurrency": 1,
                         "set_sha256": "...", "command": "...",
                         "events": [{"event": "start", "at": "...", "segment": 1, "done": 0},
                                    {"event": "resume", "at": "...", "segment": 2, "done": 23,
                                     "torn_line_dropped": true, "stopped_after": "L23"},
                                    {"event": "end", "at": "...", "segment": 2, "done": 50}]}}}

Every change reads the file, changes the object and writes it through
``write_json(path, payload, None, ids_only=False)``: beside its place and renamed, with the
stand-in refusal on the whole payload and no ids-only rule, since a command line is longer than 80
characters. A stop writes nothing, because the machine may be gone; the next resume names it, by
``stopped_after`` and by the missing ``end`` of the segment before it.

The module holds no knowledge of a run's content: the stamp is an object it is given. It takes the
time as an argument (``utc_now()`` is what callers pass).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from govrag.evaluation.reduce import safe_name
from govrag.evaluation.store import StoreError, write_json

FORMAT = 1
KINDS = ("evaluation", "load")
EVENTS = (
    "start",
    "resume",
    "end",
    "rerun",
    "warmup_sent",
    "warmup_skipped",
    "gate_stopped",
    "cost_cap_reached",
    "stand_in_stopped",
)
# Why a question may be sent again after its recorded run: S7-01, item 7 allows no other reason.
RERUN_REASONS = ("harness_defect", "outside_failure")
# The four events that carry a segment, ids or a reason have a function of their own.
PLAIN_EVENTS = tuple(event for event in EVENTS if event not in ("start", "resume", "end", "rerun"))
# What a run is resumed as: a resume that changes one of these is another run.
SAME_ON_RESUME = ("route", "file", "concurrency", "set_sha256")
# The keys of a run that the manifest's own functions write.
RESERVED = ("events", "cost_usd", "calls", "calls_without_cost", "replied")


def utc_now() -> str:
    """The time in the form of the manifest: ``2026-12-14T08:00:00Z``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"the kind must be one of {', '.join(KINDS)}")


def read_manifest(path: Path, kind: str) -> dict[str, Any]:
    """The manifest of a kind; a missing file gives an empty one. Another kind: ``StoreError``."""
    _check_kind(kind)
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return {"format": FORMAT, "kind": kind, "stamp": {}, "runs": {}}
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise StoreError("the manifest cannot be read") from None
    if not (
        isinstance(data, dict)
        and data.get("format") == FORMAT
        and isinstance(data.get("stamp"), dict)
        and isinstance(data.get("runs"), dict)
    ):
        raise StoreError("the manifest cannot be read")
    if data.get("kind") != kind:
        raise StoreError("the manifest is of another kind")
    return data


def _update(path: Path, kind: str, change: Callable[[dict[str, Any]], None]) -> None:
    """Read, change and write. A change that raises leaves the file as it was."""
    data = read_manifest(path, kind)
    change(data)
    write_json(path, data, None, ids_only=False)


def _run(data: Mapping[str, Any], run: str) -> dict[str, Any]:
    found = data["runs"].get(run)
    if not isinstance(found, dict) or not isinstance(found.get("events"), list):
        raise StoreError(f"the manifest has no run {safe_name(run)}")
    return found


def _segment(entry: Mapping[str, Any]) -> int:
    """The number of the run's current segment: its starts and resumes so far."""
    return sum(1 for event in entry["events"] if event.get("event") in ("start", "resume"))


def _is_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return not isinstance(value, float) or math.isfinite(value)


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_safe(value: object) -> bool:
    return isinstance(value, str) and safe_name(value) == value


def set_stamp(path: Path, kind: str, stamp: Mapping[str, Any]) -> None:
    """Replace the stamp and keep the runs. A stamp that names a stand-in raises ``StandInError``
    and leaves the file as it was."""
    if not isinstance(stamp, Mapping):
        raise ValueError("the stamp must be an object")

    def change(data: dict[str, Any]) -> None:
        data["stamp"] = dict(stamp)

    _update(path, kind, change)


def open_segment(
    path: Path,
    kind: str,
    run: str,
    *,
    meta: Mapping[str, Any],
    lines: Sequence[Mapping[str, Any]],
    torn: bool,
    now: str,
) -> int:
    """Add ``start`` (segment 1) to a run without events, or ``resume`` with the next segment to a
    run that has some, and return the segment's number.

    ``done`` is the number of ids with a line, ``stopped_after`` the id of the file's last line and
    ``torn_line_dropped`` what ``read_lines`` said. The run keeps the ``meta`` of its first start;
    a resume whose route, file, concurrency or set checksum differs is a ``StoreError``: a run is
    resumed as what it was.
    """
    reserved = [key for key in RESERVED if key in meta]
    if reserved:
        raise ValueError(f"the meta of a run cannot hold {', '.join(reserved)}")
    segment = 0

    def change(data: dict[str, Any]) -> None:
        nonlocal segment
        entry = data["runs"].get(run)
        if entry is None:
            entry = {**meta, "events": []}
            data["runs"][run] = entry
        entry = _run(data, run)
        segment = _segment(entry) + 1
        done = len({line.get("id") for line in lines})
        if not entry["events"]:
            entry["events"].append({"event": "start", "at": now, "segment": segment, "done": done})
            return
        for key in SAME_ON_RESUME:
            if meta.get(key) != entry.get(key):
                raise StoreError(f"a resume changes {key}")
        entry["events"].append(
            {
                "event": "resume",
                "at": now,
                "segment": segment,
                "done": done,
                "torn_line_dropped": bool(torn),
                "stopped_after": lines[-1].get("id") if lines else None,
            }
        )

    _update(path, kind, change)
    return segment


def close_run(path: Path, kind: str, run: str, *, done: int, now: str) -> None:
    """Add ``end`` to the run, with the segment that closed it."""

    def change(data: dict[str, Any]) -> None:
        entry = _run(data, run)
        entry["events"].append(
            {"event": "end", "at": now, "segment": _segment(entry), "done": done}
        )

    _update(path, kind, change)


def record_event(
    path: Path, kind: str, run: str, event: str, *, now: str, **numbers: object
) -> None:
    """Add one of the plain events (``warmup_sent``, ``warmup_skipped``, ``gate_stopped``,
    ``cost_cap_reached``, ``stand_in_stopped``) with ``at`` and the numbers it is given.

    An event outside ``EVENTS``, or one that has a function of its own, is a ``ValueError``, and so
    is a name that is not safe text, a name ``at``, or a value that is not a number or none.
    """
    if event not in PLAIN_EVENTS:
        raise ValueError(f"the event must be one of {', '.join(PLAIN_EVENTS)}")
    for name, value in numbers.items():
        if name == "at" or not _is_safe(name):
            raise ValueError("an event's numbers need names of their own that are safe text")
        if value is not None and not _is_number(value):
            raise ValueError("an event holds numbers only")
    row = {"event": event, "at": now, **numbers}

    def change(data: dict[str, Any]) -> None:
        _run(data, run)["events"].append(row)

    _update(path, kind, change)


def record_rerun(
    path: Path,
    kind: str,
    run: str,
    *,
    ids: Sequence[str],
    reason: str,
    note: str,
    now: str,
) -> None:
    """Add ``rerun`` with the ids that were sent again, one of ``RERUN_REASONS`` and a note.

    The first lines of those ids stay in the run file. The note is safe text of at most 80
    characters; S7-01, item 7 allows no other re-run and wants its reason in the evidence.
    """
    if reason not in RERUN_REASONS:
        raise ValueError(f"the reason must be one of {', '.join(RERUN_REASONS)}")
    if not isinstance(ids, list | tuple) or not ids or not all(_is_safe(item) for item in ids):
        raise ValueError("a rerun needs the ids it sent again, each safe text")
    if not _is_safe(note):
        raise ValueError("the note must be safe text of at most 80 characters")
    row = {"event": "rerun", "at": now, "ids": list(ids), "reason": reason, "note": note}

    def change(data: dict[str, Any]) -> None:
        _run(data, run)["events"].append(row)

    _update(path, kind, change)


def set_result(
    path: Path,
    kind: str,
    run: str,
    *,
    cost_usd: float | None,
    calls: int,
    calls_without_cost: int,
    replied: Mapping[str, Any],
) -> None:
    """Write into the run what it cost and who replied (S7-01, items 2 and 3); the events stay.

    ``replied`` is an object of names and counts that the summary works out from the lines.
    """
    if cost_usd is not None and not (_is_number(cost_usd) and cost_usd >= 0):
        raise ValueError("the cost must be a number that is not negative, or none")
    if not (_is_count(calls) and _is_count(calls_without_cost)):
        raise ValueError("the counts must be whole numbers that are not negative")
    if not isinstance(replied, Mapping):
        raise ValueError("replied must be an object")

    def change(data: dict[str, Any]) -> None:
        entry = _run(data, run)
        entry["cost_usd"] = cost_usd
        entry["calls"] = calls
        entry["calls_without_cost"] = calls_without_cost
        entry["replied"] = dict(replied)

    _update(path, kind, change)
