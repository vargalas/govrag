"""The manifest's runs and their events (plan 07-03, Task 3, tests 24 and 25).

Default suite. ``now`` is always given, so no test reads the clock but the one of ``utc_now``.
The lines handed to ``open_segment`` are the smallest that it reads: an object with an ``id``.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from govrag.evaluation import manifest
from govrag.evaluation.store import StoreError
from govrag.guard import StandInError

T0, T1, T2 = "2026-12-14T08:00:00Z", "2026-12-14T09:30:00Z", "2026-12-14T11:45:00Z"
COMMAND = "govrag load run --concurrency 1 --file load-50.json --out docs/evidence/load " + "x" * 80
META: dict[str, Any] = {
    "route": "development",
    "file": "pass-1.jsonl",
    "concurrency": 1,
    "set_sha256": "ab" * 32,
    "command": COMMAND,
}
META_4 = {**META, "file": "pass-4.jsonl", "concurrency": 4}


def lines_of(count: int) -> list[dict[str, Any]]:
    return [{"id": f"L{number:02d}"} for number in range(1, count + 1)]


def run_of(path: Path, kind: str = "load", run: str = "pass-1") -> dict[str, Any]:
    return manifest.read_manifest(path, kind)["runs"][run]


def start(path: Path, run: str = "pass-1", meta: dict[str, Any] | None = None) -> int:
    return manifest.open_segment(path, "load", run, meta=meta or META, lines=[], torn=False, now=T0)


# --- test 24 -----------------------------------------------------------------------------------


def test_24_a_missing_file_gives_the_empty_manifest_of_the_kind(tmp_path: Path) -> None:
    for kind in manifest.KINDS:
        empty = manifest.read_manifest(tmp_path / "none.json", kind)
        assert empty == {"format": 1, "kind": kind, "stamp": {}, "runs": {}}
    assert manifest.KINDS == ("evaluation", "load")
    assert not (tmp_path / "none.json").exists()


def test_24_the_first_segment_returns_1_and_writes_the_run_with_its_meta_and_a_start(
    tmp_path: Path,
) -> None:
    path = tmp_path / "out" / "manifest.json"
    assert start(path) == 1
    data = json.loads(path.read_text(encoding="utf-8"))
    assert (data["format"], data["kind"], data["stamp"]) == (1, "load", {})
    run = data["runs"]["pass-1"]
    for key, value in META.items():
        assert run[key] == value
    assert run["events"] == [{"event": "start", "at": T0, "segment": 1, "done": 0}]
    assert path.read_text(encoding="utf-8").endswith("}\n")
    assert [item.name for item in path.parent.iterdir()] == ["manifest.json"]


def test_24_a_resume_returns_2_and_names_the_stop_by_its_last_line_and_its_torn_line(
    tmp_path: Path,
) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    segment = manifest.open_segment(
        path, "load", "pass-1", meta=META, lines=lines_of(23), torn=True, now=T1
    )
    assert segment == 2
    events = run_of(path)["events"]
    assert events[0] == {"event": "start", "at": T0, "segment": 1, "done": 0}
    assert events[1] == {
        "event": "resume",
        "at": T1,
        "segment": 2,
        "done": 23,
        "torn_line_dropped": True,
        "stopped_after": "L23",
    }
    # the stop wrote nothing: the first segment has no end event, and the resume names that
    assert [event["event"] for event in events] == ["start", "resume"]


def test_24_the_end_of_a_run_is_an_event_of_the_segment_that_closed_it(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    manifest.open_segment(path, "load", "pass-1", meta=META, lines=lines_of(23), torn=False, now=T1)
    manifest.close_run(path, "load", "pass-1", done=50, now=T2)
    assert run_of(path)["events"][-1] == {"event": "end", "at": T2, "segment": 2, "done": 50}
    assert (
        manifest.open_segment(
            path, "load", "pass-1", meta=META, lines=lines_of(50), torn=False, now=T2
        )
        == 3
    )


def test_24_done_counts_the_ids_with_a_line_once_each(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    lines = [{"id": "E01"}, {"id": "E02"}, {"id": "E02"}, {"id": "E03"}]
    manifest.open_segment(path, "load", "pass-1", meta=META, lines=lines, torn=False, now=T1)
    resume = run_of(path)["events"][-1]
    assert resume["done"] == 3 and resume["stopped_after"] == "E03"
    assert resume["torn_line_dropped"] is False


def test_24_a_resume_without_a_line_names_no_stop_line(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    manifest.open_segment(path, "load", "pass-1", meta=META, lines=[], torn=True, now=T1)
    resume = run_of(path)["events"][-1]
    assert resume["done"] == 0 and resume["stopped_after"] is None
    assert resume["torn_line_dropped"] is True


def test_24_a_second_run_stands_beside_the_first(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    manifest.open_segment(path, "load", "pass-1", meta=META, lines=lines_of(5), torn=False, now=T1)
    assert start(path, "pass-4", META_4) == 1
    data = manifest.read_manifest(path, "load")
    assert list(data["runs"]) == ["pass-1", "pass-4"]
    assert [event["event"] for event in data["runs"]["pass-1"]["events"]] == ["start", "resume"]
    assert data["runs"]["pass-4"]["concurrency"] == 4
    assert data["runs"]["pass-4"]["file"] == "pass-4.jsonl"


@pytest.mark.parametrize("key", ["route", "file", "concurrency", "set_sha256"])
def test_24_a_resume_with_another_route_file_concurrency_or_set_is_refused(
    key: str, tmp_path: Path
) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    before = path.read_bytes()
    with pytest.raises(StoreError) as error:
        manifest.open_segment(
            path,
            "load",
            "pass-1",
            meta={**META, key: "zzother"},
            lines=lines_of(23),
            torn=False,
            now=T1,
        )
    assert key in str(error.value) and "zzother" not in str(error.value)
    assert path.read_bytes() == before


def test_24_the_meta_of_the_first_start_stays_and_the_command_may_change(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    meta = {**META, "command": "govrag load run --resume"}
    manifest.open_segment(path, "load", "pass-1", meta=meta, lines=lines_of(3), torn=False, now=T1)
    assert run_of(path)["command"] == COMMAND
    with pytest.raises(StoreError):
        manifest.open_segment(
            path, "load", "pass-1", meta={"route": "package"}, lines=[], torn=False, now=T1
        )


def test_24_the_stamp_is_kept_with_the_runs_and_the_runs_with_the_stamp(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    manifest.set_stamp(path, "load", {"profile": "development", "chat_model": "vendor/hosted-chat"})
    data = manifest.read_manifest(path, "load")
    assert data["stamp"] == {"profile": "development", "chat_model": "vendor/hosted-chat"}
    assert list(data["runs"]) == ["pass-1"] and len(data["runs"]["pass-1"]["events"]) == 1
    manifest.open_segment(path, "load", "pass-1", meta=META, lines=lines_of(2), torn=False, now=T1)
    assert manifest.read_manifest(path, "load")["stamp"]["profile"] == "development"
    manifest.set_stamp(path, "load", {"profile": "package"})
    assert manifest.read_manifest(path, "load")["stamp"] == {"profile": "package"}


def test_24_a_stamp_that_holds_a_marked_model_raises_and_leaves_the_file_as_it_was(
    tmp_path: Path,
) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    manifest.set_stamp(path, "load", {"chat_model": "vendor/hosted-chat"})
    before = path.read_bytes()
    with pytest.raises(StandInError):
        manifest.set_stamp(path, "load", {"chat_model": "govrag-dummy"})
    assert path.read_bytes() == before
    assert list(tmp_path.glob(".*")) == []
    fresh = tmp_path / "fresh.json"
    with pytest.raises(StandInError):
        manifest.set_stamp(fresh, "load", {"fingerprint": "dummy-llm"})
    assert not fresh.exists()


def test_24_a_run_whose_command_names_a_stand_in_is_refused_and_a_long_command_is_not(
    tmp_path: Path,
) -> None:
    path = tmp_path / "manifest.json"
    assert len(COMMAND) > 80
    start(path)
    other = tmp_path / "other.json"
    with pytest.raises(StandInError):
        start(other, "pass-1", {**META, "command": "run govrag-dummy"})
    assert not other.exists()


def test_24_the_manifest_of_the_other_kind_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    with pytest.raises(StoreError):
        manifest.read_manifest(path, "evaluation")
    with pytest.raises(StoreError):
        manifest.open_segment(path, "evaluation", "pass-1", meta=META, lines=[], torn=False, now=T1)
    with pytest.raises(ValueError):
        manifest.read_manifest(path, "other")


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[1]",
        '{"format": 2, "kind": "load", "stamp": {}, "runs": {}}',
        '{"format": 1, "kind": "load", "stamp": [], "runs": {}}',
        '{"format": 1, "kind": "load", "stamp": {}, "runs": []}',
    ],
)
def test_24_a_file_that_is_no_manifest_is_refused_without_showing_it(
    content: str, tmp_path: Path
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(StoreError) as error:
        manifest.read_manifest(path, "load")
    assert "not json" not in str(error.value)


# --- test 25 -----------------------------------------------------------------------------------

FREE_EVENTS = (
    "warmup_sent",
    "warmup_skipped",
    "gate_stopped",
    "cost_cap_reached",
    "stand_in_stopped",
)


@pytest.mark.parametrize("event", FREE_EVENTS)
def test_25_an_event_is_added_with_the_time_and_the_numbers_it_is_given(
    event: str, tmp_path: Path
) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    manifest.record_event(
        path, "load", "pass-1", event, now=T1, question_number=7, cost_usd=0.98, errors=None
    )
    assert run_of(path)["events"][-1] == {
        "event": event,
        "at": T1,
        "question_number": 7,
        "cost_usd": 0.98,
        "errors": None,
    }
    manifest.record_event(path, "load", "pass-1", event, now=T2)
    assert run_of(path)["events"][-1] == {"event": event, "at": T2}
    assert len(run_of(path)["events"]) == 3


def test_25_the_events_by_their_names() -> None:
    assert manifest.EVENTS == (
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
    assert manifest.RERUN_REASONS == ("harness_defect", "outside_failure")


@pytest.mark.parametrize("event", ["explosion", "", "START", "start", "resume", "end", "rerun"])
def test_25_an_event_that_has_a_function_of_its_own_or_none_is_a_value_error(
    event: str, tmp_path: Path
) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        manifest.record_event(path, "load", "pass-1", event, now=T1)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "numbers",
    [{"note": "text"}, {"count": math.nan}, {"count": math.inf}, {"count": [1]}, {"at": 5}],
)
def test_25_a_value_that_is_no_number_is_a_value_error(
    numbers: dict[str, Any], tmp_path: Path
) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        manifest.record_event(path, "load", "pass-1", "gate_stopped", now=T1, **numbers)
    assert path.read_bytes() == before


def test_25_an_event_of_a_run_that_does_not_exist_is_a_store_error(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    with pytest.raises(StoreError):
        manifest.record_event(path, "load", "pass-9", "warmup_sent", now=T1)
    with pytest.raises(StoreError):
        manifest.close_run(path, "load", "pass-9", done=1, now=T1)
    with pytest.raises(StoreError):
        manifest.set_result(
            path, "load", "pass-9", cost_usd=0.0, calls=0, calls_without_cost=0, replied={}
        )
    with pytest.raises(ValueError):
        manifest.record_event(path, "other", "pass-1", "warmup_sent", now=T1)


def test_25_a_rerun_is_added_with_its_ids_its_reason_and_its_note(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    manifest.record_rerun(
        path,
        "load",
        "pass-1",
        ids=["L03", "L04"],
        reason="outside_failure",
        note="provider_down_for_ten_minutes",
        now=T1,
    )
    assert run_of(path)["events"][-1] == {
        "event": "rerun",
        "at": T1,
        "ids": ["L03", "L04"],
        "reason": "outside_failure",
        "note": "provider_down_for_ten_minutes",
    }
    manifest.record_rerun(
        path, "load", "pass-1", ids=["L05"], reason="harness_defect", note="a" * 80, now=T2
    )
    assert run_of(path)["events"][-1]["reason"] == "harness_defect"


@pytest.mark.parametrize(
    "arguments",
    [
        {"ids": ["L03"], "reason": "prompt_changed", "note": "fine"},
        {"ids": ["L03"], "reason": "", "note": "fine"},
        {"ids": [], "reason": "harness_defect", "note": "fine"},
        {"ids": ["L03"], "reason": "harness_defect", "note": "has spaces"},
        {"ids": ["L03"], "reason": "harness_defect", "note": "a" * 81},
        {"ids": ["L03"], "reason": "harness_defect", "note": ""},
        {"ids": ["L03"], "reason": "harness_defect", "note": 5},
        {"ids": ["L03", "has space"], "reason": "harness_defect", "note": "fine"},
        {"ids": "L03", "reason": "harness_defect", "note": "fine"},
    ],
)
def test_25_a_rerun_with_a_bad_reason_ids_or_note_is_a_value_error(
    arguments: dict[str, Any], tmp_path: Path
) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        manifest.record_rerun(path, "load", "pass-1", now=T1, **arguments)
    assert path.read_bytes() == before


def test_25_the_result_of_a_run_is_written_into_it_and_its_events_are_kept(
    tmp_path: Path,
) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    manifest.open_segment(path, "load", "pass-1", meta=META, lines=lines_of(4), torn=False, now=T1)
    events = run_of(path)["events"]
    manifest.set_result(
        path,
        "load",
        "pass-1",
        cost_usd=0.1234,
        calls=187,
        calls_without_cost=2,
        replied={"vendor/hosted-chat": 185, "unlisted": 2},
    )
    run = run_of(path)
    assert run["cost_usd"] == 0.1234 and run["calls"] == 187 and run["calls_without_cost"] == 2
    assert run["replied"] == {"vendor/hosted-chat": 185, "unlisted": 2}
    assert run["events"] == events and run["route"] == "development"
    manifest.set_result(
        path, "load", "pass-1", cost_usd=None, calls=0, calls_without_cost=0, replied={}
    )
    assert run_of(path)["cost_usd"] is None and run_of(path)["replied"] == {}


@pytest.mark.parametrize(
    "arguments",
    [
        {"cost_usd": "free", "calls": 1, "calls_without_cost": 0, "replied": {}},
        {"cost_usd": math.nan, "calls": 1, "calls_without_cost": 0, "replied": {}},
        {"cost_usd": -1.0, "calls": 1, "calls_without_cost": 0, "replied": {}},
        {"cost_usd": 0.1, "calls": -1, "calls_without_cost": 0, "replied": {}},
        {"cost_usd": 0.1, "calls": 1.5, "calls_without_cost": 0, "replied": {}},
        {"cost_usd": 0.1, "calls": 1, "calls_without_cost": "none", "replied": {}},
        {"cost_usd": 0.1, "calls": 1, "calls_without_cost": 0, "replied": ["a"]},
    ],
)
def test_25_a_result_that_is_not_numbers_and_an_object_is_a_value_error(
    arguments: dict[str, Any], tmp_path: Path
) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        manifest.set_result(path, "load", "pass-1", **arguments)
    assert path.read_bytes() == before


def test_25_a_result_that_names_a_stand_in_is_refused_and_the_file_stays(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    start(path)
    before = path.read_bytes()
    with pytest.raises(StandInError):
        manifest.set_result(
            path,
            "load",
            "pass-1",
            cost_usd=0.0,
            calls=1,
            calls_without_cost=0,
            replied={"govrag-dummy": 1},
        )
    assert path.read_bytes() == before


def test_25_utc_now_has_the_form_of_the_manifests_times() -> None:
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", manifest.utc_now())
