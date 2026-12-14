"""The writers of the evaluation files (plan 07-03, Task 2, tests 17 to 20).

Default suite. Every file a test writes is under ``tmp_path``. The lines are ``reduce_record`` of
the records of ``eval_records``. A refusal is held to the rule that it names a closed word or a key,
and never a value of the payload.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from eval_records import ROWS, SENTINELS, package_form, record_w1, record_w3

from govrag.evaluation import store
from govrag.evaluation.accept import Policy, Refused
from govrag.evaluation.reduce import answer_row, reduce_record
from govrag.guard import StandInError

PACKAGE = Policy("package", "chat-a", "embed-a")
DEVELOPMENT = Policy("development")
REHEARSAL = Policy("rehearsal")


def line_of(record: dict[str, Any], question_id: str = "E01", **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "question_id": question_id,
        "attempt": 1,
        "segment": 1,
        "start_s": 0.0,
        "seconds": 1.0,
        "http_status": 200,
        "failure": None,
        "rows": ROWS,
    }
    arguments.update(changes)
    return reduce_record(record, **arguments)


def leftovers(folder: Path) -> list[Path]:
    return sorted(folder.rglob("*")) if folder.exists() else []


# --- test 17 -----------------------------------------------------------------------------------


def test_17_a_good_line_is_written_as_one_compact_line_and_read_back(tmp_path: Path) -> None:
    path = tmp_path / "new" / "run" / "pass-1.jsonl"
    line = line_of(package_form(record_w3()))
    store.append_line(path, line, PACKAGE)
    raw = path.read_bytes()
    assert raw.endswith(b"\n") and raw.count(b"\n") == 1
    assert raw.startswith(b'{"id":"E01","attempt":1,')
    lines, torn = store.read_lines(path)
    assert lines == [line] and torn is False
    store.append_line(path, line_of(package_form(record_w1()), "E02"), PACKAGE)
    assert [item["id"] for item in store.read_lines(path)[0]] == ["E01", "E02"]


def test_17_a_hosted_line_is_written_on_the_development_route(tmp_path: Path) -> None:
    path = tmp_path / "pass-1.jsonl"
    store.append_line(path, line_of(record_w1()), DEVELOPMENT)
    assert store.read_lines(path)[0][0]["calls"][0]["provider"] == "HostA"


def _stand_in(line: dict[str, Any]) -> None:
    line["stand_in"] = True


def _marked_model(line: dict[str, Any]) -> None:
    line["calls"][0]["model"] = "govrag-dummy"


def _provider(line: dict[str, Any]) -> None:
    line["calls"][0]["provider"] = "HostA"


def _deep_key(line: dict[str, Any]) -> None:
    line["extra"] = {"a": {"b": {"answer": "zzvalue"}}}


def _long_string(line: dict[str, Any]) -> None:
    line["padding"] = "x" * 81


def _key_in_a_list(line: dict[str, Any]) -> None:
    line["extra"] = [{"fine": 1}, {"label": "zzvalue"}]


REFUSALS: dict[
    str, tuple[Policy, Callable[[dict[str, Any]], None], type[Exception], str | None]
] = {
    "stand_in": (DEVELOPMENT, _stand_in, Refused, "stand_in"),
    "marked_model": (DEVELOPMENT, _marked_model, StandInError, None),
    "provider_on_package": (PACKAGE, _provider, Refused, "provider_named"),
    "key_three_levels_deep": (DEVELOPMENT, _deep_key, Refused, "forbidden_key"),
    "string_of_81": (DEVELOPMENT, _long_string, Refused, "long_string"),
    "key_in_a_list": (DEVELOPMENT, _key_in_a_list, Refused, "forbidden_key"),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_17_a_refused_line_writes_nothing_and_leaves_no_file_or_folder(
    case: str, tmp_path: Path
) -> None:
    policy, change, error_type, kind = REFUSALS[case]
    line = line_of(package_form(record_w1()))
    change(line)
    path = tmp_path / "new" / "run" / "pass-1.jsonl"
    with pytest.raises(error_type) as error:
        store.append_line(path, line, policy)
    assert not path.exists()
    assert not (tmp_path / "new").exists()
    assert leftovers(tmp_path) == []
    if kind is not None:
        assert error.value.kind == kind  # type: ignore[attr-defined]
    assert "zzvalue" not in str(error.value)
    assert "x" * 20 not in str(error.value)


def test_17_a_refusal_names_the_key_and_never_the_value(tmp_path: Path) -> None:
    line = line_of(package_form(record_w1()))
    _deep_key(line)
    with pytest.raises(Refused) as deep:
        store.append_line(tmp_path / "a.jsonl", line, DEVELOPMENT)
    assert "answer" in str(deep.value) and deep.value.name == "answer"
    line = line_of(package_form(record_w1()))
    _long_string(line)
    with pytest.raises(Refused) as long:
        store.append_line(tmp_path / "a.jsonl", line, DEVELOPMENT)
    assert "padding" in str(long.value) and long.value.name == "padding"


def test_17_a_rehearsal_line_under_docs_evidence_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "docs" / "evidence" / "load" / "pass-1.jsonl"
    with pytest.raises(Refused) as error:
        store.append_line(path, line_of(record_w1()), REHEARSAL)
    assert error.value.kind == "rehearsal_in_evidence"
    assert not (tmp_path / "docs").exists()
    store.append_line(tmp_path / "rehearsal" / "pass-1.jsonl", line_of(record_w1()), REHEARSAL)


def test_17_a_line_that_json_cannot_hold_writes_nothing(tmp_path: Path) -> None:
    line = line_of(package_form(record_w1()))
    line["seconds"] = float("nan")
    path = tmp_path / "new" / "pass-1.jsonl"
    with pytest.raises(ValueError):
        store.append_line(path, line, PACKAGE)
    assert leftovers(tmp_path) == []


def test_17_the_check_of_ids_only_by_its_own_rule() -> None:
    assert store.FORBIDDEN_KEYS == frozenset(
        {"question", "query", "answer", "text", "case", "reason", "message", "label"}
    )
    assert store.MAX_STRING == 80
    store.check_ids_only({"a": ["x" * 80, {"b": 1, "c": None, "d": 1.5, "e": True}], "f": []})
    for key in sorted(store.FORBIDDEN_KEYS):
        with pytest.raises(Refused) as error:
            store.check_ids_only({"outer": [{"inner": {key: "zzvalue"}}]})
        assert error.value.kind == "forbidden_key" and key in str(error.value)
        assert "zzvalue" not in str(error.value)
    with pytest.raises(Refused) as error:
        store.check_ids_only({"outer": {"names": ["fine", "x" * 81]}})
    assert error.value.kind == "long_string" and error.value.name == "names"
    with pytest.raises(Refused) as error:
        store.check_ids_only({"a long key that is a sentence": "x" * 81})
    assert error.value.name == "unlisted"


def test_17_the_reduced_line_of_every_record_passes_the_check_of_ids_only() -> None:
    for make in (record_w1, record_w3):
        store.check_ids_only(line_of(make()))


# --- test 18 -----------------------------------------------------------------------------------


def test_18_an_answer_row_with_a_long_answer_is_written(tmp_path: Path) -> None:
    record = record_w1()
    record["answer"] = SENTINELS["answer"] + " " + "word " * 200
    row = answer_row(record, question_id="E01", attempt=1)
    path = tmp_path / "answers.jsonl"
    store.append_answer(path, row, DEVELOPMENT)
    assert store.read_lines(path)[0] == [row]
    assert len(row["answer"]) > store.MAX_STRING


def test_18_a_row_of_a_marked_payload_writes_nothing_and_leaves_no_file(tmp_path: Path) -> None:
    record = record_w1()
    record["answer"] = "this answer names govrag-dummy"
    row = answer_row(record, question_id="E01", attempt=1)
    path = tmp_path / "new" / "answers.jsonl"
    with pytest.raises(StandInError) as error:
        store.append_answer(path, row, DEVELOPMENT)
    assert leftovers(tmp_path) == []
    assert "this answer" not in str(error.value)
    row = answer_row(record_w1(), question_id="E01", attempt=1)
    row["stand_in"] = True
    with pytest.raises(Refused) as flag:
        store.append_answer(path, row, DEVELOPMENT)
    assert flag.value.kind == "stand_in"
    assert leftovers(tmp_path) == []


def test_18_a_row_under_docs_evidence_with_the_rehearsal_policy_writes_nothing(
    tmp_path: Path,
) -> None:
    row = answer_row(record_w1(), question_id="E01", attempt=1)
    path = tmp_path / "docs" / "evidence" / "evaluation" / "answers.jsonl"
    with pytest.raises(Refused) as error:
        store.append_answer(path, row, REHEARSAL)
    assert error.value.kind == "rehearsal_in_evidence"
    assert leftovers(tmp_path) == []
    store.append_answer(path, row, DEVELOPMENT)
    assert path.exists()


# --- test 19 -----------------------------------------------------------------------------------


def test_19_the_temporary_file_stands_in_the_targets_own_directory_and_none_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "out" / "summary.json"
    seen: list[tuple[Path, Path]] = []
    real = os.replace

    def spy(source: Any, destination: Any) -> None:
        seen.append((Path(source), Path(destination)))
        real(source, destination)

    monkeypatch.setattr(os, "replace", spy)
    store.write_json(target, {"n": 1, "name": "café"}, DEVELOPMENT, ids_only=True)
    assert seen == [(target.parent / ".summary.json.tmp", target)]
    assert [item.name for item in target.parent.iterdir()] == ["summary.json"]
    text = target.read_text(encoding="utf-8")
    assert text == '{\n  "n": 1,\n  "name": "café"\n}\n'


def test_19_a_refused_payload_leaves_neither_the_target_nor_a_temporary_file(
    tmp_path: Path,
) -> None:
    target = tmp_path / "out" / "summary.json"
    marked = {"calls": [{"model": "govrag-dummy"}]}
    with pytest.raises(StandInError):
        store.write_json(target, marked, DEVELOPMENT, ids_only=False)
    with pytest.raises(Refused):
        store.write_json(target, {"stand_in": True}, DEVELOPMENT, ids_only=False)
    with pytest.raises(Refused):
        store.write_json(target, {"calls": [{"provider": "HostA"}]}, PACKAGE, ids_only=False)
    assert not target.exists()
    assert list(tmp_path.rglob("*.tmp")) == []


def test_19_when_the_target_exists_a_refusal_leaves_its_old_content(tmp_path: Path) -> None:
    target = tmp_path / "summary.json"
    store.write_json(target, {"n": 1}, DEVELOPMENT, ids_only=True)
    before = target.read_bytes()
    with pytest.raises(StandInError):
        store.write_json(target, {"model": "govrag-dummy"}, DEVELOPMENT, ids_only=True)
    with pytest.raises(Refused):
        store.write_json(target, {"answer": "zzvalue"}, DEVELOPMENT, ids_only=True)
    assert target.read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == [] and not list(tmp_path.glob(".*"))


def test_19_with_ids_only_a_forbidden_key_is_refused_and_without_it_the_key_is_allowed(
    tmp_path: Path,
) -> None:
    payload = {"command": "x" * 200, "reason": "zzvalue"}
    with pytest.raises(Refused) as error:
        store.write_json(tmp_path / "a.json", payload, None, ids_only=True)
    assert error.value.kind == "forbidden_key" and "zzvalue" not in str(error.value)
    store.write_json(tmp_path / "a.json", payload, None, ids_only=False)
    assert json.loads((tmp_path / "a.json").read_text(encoding="utf-8")) == payload


def test_19_without_a_policy_a_marked_payload_still_raises_the_stand_in_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(StandInError):
        store.write_json(tmp_path / "a.json", {"x": ["dummy-llm"]}, None, ids_only=False)
    assert leftovers(tmp_path) == []
    store.write_json(tmp_path / "a.json", {"stand_in": True}, None, ids_only=False)
    assert json.loads((tmp_path / "a.json").read_text(encoding="utf-8")) == {"stand_in": True}


def test_19_a_rehearsal_cannot_write_a_json_file_under_docs_evidence(tmp_path: Path) -> None:
    target = tmp_path / "docs" / "evidence" / "load" / "summary.json"
    with pytest.raises(Refused) as error:
        store.write_json(target, {"n": 1}, REHEARSAL, ids_only=True)
    assert error.value.kind == "rehearsal_in_evidence"
    assert leftovers(tmp_path) == []


def test_19_a_failed_rename_removes_the_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(source: Any, destination: Any) -> None:
        raise OSError("the rename failed")

    monkeypatch.setattr(os, "replace", refuse)
    target = tmp_path / "summary.json"
    with pytest.raises(OSError, match="the rename failed"):
        store.write_json(target, {"n": 1}, None, ids_only=False)
    assert leftovers(tmp_path) == []


def test_19_a_number_that_json_cannot_hold_leaves_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        store.write_json(tmp_path / "a.json", {"x": float("inf")}, None, ids_only=False)
    assert leftovers(tmp_path) == []


def test_19_the_writer_never_uses_the_systems_temporary_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("the system's temporary folder was used")

    for name in ("mkstemp", "mkdtemp", "gettempdir", "NamedTemporaryFile", "TemporaryDirectory"):
        monkeypatch.setattr(tempfile, name, forbidden)
    store.write_json(tmp_path / "a.json", {"n": 1}, DEVELOPMENT, ids_only=True)
    store.append_line(tmp_path / "a.jsonl", line_of(record_w1()), DEVELOPMENT)
    assert (tmp_path / "a.json").exists() and (tmp_path / "a.jsonl").exists()


# --- test 20 -----------------------------------------------------------------------------------


def test_20_one_line_is_one_write_and_one_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.jsonl"
    events: list[tuple[str, int, bytes]] = []
    real_write, real_fsync = os.write, os.fsync

    def counting_write(fd: int, data: Any) -> int:
        events.append(("write", os.fstat(fd).st_ino, bytes(data)))
        return real_write(fd, data)

    def counting_fsync(fd: int) -> None:
        events.append(("fsync", os.fstat(fd).st_ino, b""))
        real_fsync(fd)

    monkeypatch.setattr(os, "write", counting_write)
    monkeypatch.setattr(os, "fsync", counting_fsync)
    line = line_of(package_form(record_w1()))
    store.append_line(path, line, PACKAGE)
    monkeypatch.undo()
    inode = path.stat().st_ino
    mine = [(kind, data) for kind, ino, data in events if ino == inode]
    assert [kind for kind, _ in mine] == ["write", "fsync"]
    written = mine[0][1]
    assert written.endswith(b"\n") and written.count(b"\n") == 1
    assert json.loads(written) == line
    assert path.read_bytes() == written


def test_20_an_answer_row_is_one_write_and_one_sync_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "answers.jsonl"
    events: list[tuple[str, int]] = []
    real_write, real_fsync = os.write, os.fsync

    def counting_write(fd: int, data: Any) -> int:
        events.append(("write", os.fstat(fd).st_ino))
        return real_write(fd, data)

    def counting_fsync(fd: int) -> None:
        events.append(("fsync", os.fstat(fd).st_ino))
        real_fsync(fd)

    monkeypatch.setattr(os, "write", counting_write)
    monkeypatch.setattr(os, "fsync", counting_fsync)
    store.append_answer(path, answer_row(record_w1(), question_id="E01", attempt=1), DEVELOPMENT)
    monkeypatch.undo()
    inode = path.stat().st_ino
    assert [kind for kind, ino in events if ino == inode] == ["write", "fsync"]


def test_20_lines_are_appended_not_replaced(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    for number in range(3):
        store.append_line(path, line_of(record_w1(), f"L{number:02d}"), DEVELOPMENT)
    assert [item["id"] for item in store.read_lines(path)[0]] == ["L00", "L01", "L02"]
    assert copy.deepcopy(path.read_bytes()).count(b"\n") == 3


# --- test 21: the torn line and the resume -----------------------------------------------------


def error_line(question_id: str, **changes: Any) -> dict[str, Any]:
    """The line of a request that got no response: small, valid and an error (D7-14)."""
    return line_of(
        None, question_id, failure="client_timeout", http_status=None, seconds=0.5, **changes
    )


def write_numbered(path: Path, count: int, *, first: int = 1) -> None:
    for number in range(first, first + count):
        store.append_line(path, error_line(f"L{number:02d}"), DEVELOPMENT)


def test_21_a_torn_24th_line_is_dropped_by_the_reading_and_cut_off_by_the_resume(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pass-1.jsonl"
    write_numbered(path, 23)
    with path.open("ab") as handle:
        handle.write(b'{"id":"L24","attempt":1,"segm')
    lines, torn = store.read_lines(path)
    assert len(lines) == 23 and torn is True
    assert store.prepare_resume(path) is True
    raw = path.read_bytes()
    assert raw.endswith(b"\n") and raw.count(b"\n") == 23
    assert store.read_lines(path) == (lines, False)
    assert store.prepare_resume(path) is False
    store.append_line(path, error_line("L24"), DEVELOPMENT)
    lines, torn = store.read_lines(path)
    assert [item["id"] for item in lines] == [f"L{number:02d}" for number in range(1, 25)]
    assert torn is False


def test_21_a_file_with_a_torn_line_only_is_cut_to_nothing(tmp_path: Path) -> None:
    path = tmp_path / "pass-1.jsonl"
    path.write_bytes(b'{"id":"L01","att')
    assert store.read_lines(path) == ([], True)
    assert store.prepare_resume(path) is True
    assert path.read_bytes() == b""
    assert store.read_lines(path) == ([], False)


def test_21_a_missing_file_and_an_empty_file_have_no_lines_and_nothing_to_cut(
    tmp_path: Path,
) -> None:
    assert store.read_lines(tmp_path / "none.jsonl") == ([], False)
    assert store.prepare_resume(tmp_path / "none.jsonl") is False
    assert not (tmp_path / "none.jsonl").exists()
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    assert store.read_lines(empty) == ([], False)
    assert store.prepare_resume(empty) is False


@pytest.mark.parametrize(
    ("bad", "number"),
    [
        (b"[1, 2]", 2),
        (b'{"id": "L02"', 2),
        (b"", 2),
        (b"not json zzsecret", 2),
        (b'{"id": NaN}', 2),
        (b"\xff\xfe", 2),
        (b'"a string"', 2),
    ],
)
def test_21_a_middle_line_that_is_not_a_json_object_raises_with_its_number(
    bad: bytes, number: int, tmp_path: Path
) -> None:
    path = tmp_path / "pass-1.jsonl"
    good = b'{"id":"L01"}\n'
    path.write_bytes(good + bad + b"\n" + good)
    with pytest.raises(store.StoreError) as error:
        store.read_lines(path)
    assert f"line {number} " in str(error.value)
    assert "zzsecret" not in str(error.value)


def test_21_the_lines_come_back_in_file_order_with_their_content(tmp_path: Path) -> None:
    path = tmp_path / "pass-1.jsonl"
    store.append_line(path, line_of(record_w1(), "L01"), DEVELOPMENT)
    store.append_line(path, error_line("L02"), DEVELOPMENT)
    lines, torn = store.read_lines(path)
    assert [item["id"] for item in lines] == ["L01", "L02"] and torn is False
    assert lines[0] == line_of(record_w1(), "L01") and lines[1]["error"] == "client_timeout"


# --- tests 22 and 23: what is pending ----------------------------------------------------------

UNITS = [[f"L{number:02d}"] for number in range(1, 51)]


def test_22_with_lines_for_the_first_23_the_27_others_are_pending() -> None:
    lines = [error_line(f"L{number:02d}") for number in range(1, 24)]
    rest = store.pending(UNITS, lines)
    assert len(rest) == 27 and rest[0] == ["L24"] and rest[-1] == ["L50"]


def test_22_after_a_stop_at_four_at_once_the_gaps_are_pending_in_order() -> None:
    done = [*range(1, 21), 22, 24]
    lines = [error_line(f"L{number:02d}") for number in done]
    rest = store.pending(UNITS, lines)
    assert [unit[0] for unit in rest] == ["L21", "L23", *[f"L{n:02d}" for n in range(25, 51)]]


def test_22_a_pair_is_pending_together_until_its_second_request_has_a_line() -> None:
    units = [["E01"], ["E02", "E03"], ["E04"]]
    lines = [error_line("E01"), error_line("E02")]
    assert store.pending(units, lines) == [["E02", "E03"], ["E04"]]
    assert store.next_attempt(lines, "E02") == 2
    assert store.next_attempt(lines, "E03") == 1
    assert store.next_attempt(lines, "E09") == 1
    lines.append(error_line("E02", attempt=2))
    lines.append(error_line("E03"))
    assert store.pending(units, lines) == [["E04"]]
    assert store.latest(lines)["E02"]["attempt"] == 2
    assert store.latest(lines)["E03"]["attempt"] == 1
    assert list(store.latest(lines)) == ["E01", "E02", "E03"]


def test_22_the_later_line_of_an_id_counts() -> None:
    first = error_line("E02")
    second = line_of(record_w1(), "E02", attempt=2)
    assert store.latest([first, second])["E02"] is second
    assert store.latest([]) == {}
    assert store.next_attempt([first, second], "E02") == 3


def test_22_pending_returns_new_lists_and_leaves_its_arguments_alone() -> None:
    units = [["E01"], ["E02", "E03"]]
    lines = [error_line("E01")]
    before = copy.deepcopy((units, lines))
    rest = store.pending(units, lines)
    rest[0].append("changed")
    assert (units, lines) == before
    assert store.pending([], lines) == []
    assert store.pending(units, []) == [["E01"], ["E02", "E03"]]


def test_23_a_line_with_the_error_client_timeout_counts_as_done() -> None:
    line = error_line("L01")
    assert line["error"] == "client_timeout" and line["http_status"] is None
    assert store.pending([["L01"], ["L02"]], [line]) == [["L02"]]


def test_23_every_error_kind_counts_as_done(tmp_path: Path) -> None:
    path = tmp_path / "pass-1.jsonl"
    kinds = {"L01": "connection", "L02": "bad_body", "L03": "client_timeout"}
    for question_id, failure in kinds.items():
        store.append_line(
            path,
            line_of(None, question_id, failure=failure, http_status=None),
            DEVELOPMENT,
        )
    store.append_line(path, line_of(None, "L04", http_status=503), DEVELOPMENT)
    record = record_w1()
    record["outcome"] = "model_unavailable"
    store.append_line(path, line_of(record, "L05", http_status=503), DEVELOPMENT)
    lines, _ = store.read_lines(path)
    assert [item["error"] for item in lines] == [
        "connection",
        "bad_body",
        "client_timeout",
        "http_503",
        "model_unavailable",
    ]
    assert store.pending([[f"L{n:02d}"] for n in range(1, 7)], lines) == [["L06"]]
