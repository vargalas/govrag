"""The marks by reading and the result of one question (plan 07-02, Task 3, tests 22 to 25).

D7-07 and D7-08, default suite. A mark is tied to the answer it was given for, a result holds ids
and closed words only, and each question has two results: the function's, and the one with the
reading.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from eval_lines import FIXED_ANSWERS, line_w0, line_w1, line_w3, line_w5

from govrag.evaluation.checks import CHECKS, assess
from govrag.evaluation.marks import (
    MARK_VALUES,
    MarksError,
    answer_id,
    load_marks,
    mark_of,
    needed,
    template,
)

RESULT_KEYS = {
    "id",
    "type",
    "label",
    "seen",
    "error",
    "degraded",
    "repaired",
    "outcome",
    "route",
    "model_calls",
    "facts",
    "checks",
    "nodes",
    "passed_function",
    "passed",
}
WHY = "the answer says so in other words"


def make_entry(**changes: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": "Q1",
        "type": "one_fact",
        "label": "plain",
        "seen": "new",
        "question": "What do I need to renew an adult passport?",
        "record_id": None,
        "session": None,
        "expect": {
            "outcome": "answered",
            "routes": ["simple"],
            "searches": 1,
            "tool": None,
            "model_calls": [3],
            "verification": None,
            "standalone": None,
            "citations": None,
        },
        "sources": [["p02"]],
        "facts": [
            {"id": "K1", "kind": "strings", "any_of": ["old passport"], "quotes": []},
            {"id": "K2", "kind": "read", "sentence": "the answer names a document", "quotes": []},
        ],
    }
    entry["expect"].update(changes.pop("expect", {}))
    entry.update(changes)
    return entry


def make_marks(*marks: tuple[str, str, str, str]) -> dict[str, Any]:
    """Marks of the file's form: (question id, fact id, answer, mark)."""
    return {
        "format": 1,
        "marker": "session",
        "date": "2026-12-14",
        "read_by": None,
        "marks": [
            {"id": q, "fact": f, "answer_id": answer_id(a), "mark": m, "why": WHY}
            for q, f, a, m in marks
        ],
    }


def write(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "marks.json"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def assess_w1(marks: dict[str, Any] | None = None, **changes: Any) -> dict[str, Any]:
    line, row = line_w1()
    return assess(make_entry(**changes), line, row, fixed_answers=FIXED_ANSWERS, marks=marks)


# --- test 22: the answer's id and the facts to read --------------------------------------------


def test_answer_id_is_16_hex_digits_of_the_answer_and_changes_with_one_character() -> None:
    first = answer_id("You need your old passport [1].")
    assert re.fullmatch(r"[0-9a-f]{16}", first)
    assert answer_id("You need your old passport [1].") == first
    assert answer_id("You need your old passport [2].") != first
    assert answer_id("") != first


def test_needed_gives_the_ids_of_the_facts_to_read_in_order() -> None:
    facts = [
        {"id": "K1", "kind": "strings", "result": "to_read"},
        {"id": "N1", "kind": "not", "result": "absent"},
        {"id": "K2", "kind": "read", "result": "to_read"},
        {"id": "K3", "kind": "strings", "result": "met_by_function"},
    ]
    assert needed(facts) == ["K1", "K2"]
    assert needed([]) == []
    error_line, _ = line_w1()
    error_line["error"] = "http_500"
    result = assess(make_entry(), error_line, None, fixed_answers=FIXED_ANSWERS)
    assert needed(result["facts"]) == []


# --- test 23: the marks file -------------------------------------------------------------------


def test_the_template_has_one_entry_per_fact_to_read_and_loads_as_a_partial_file(
    tmp_path: Path,
) -> None:
    data = template(
        {"E03": ["K3"], "E04": ["K1", "K2"]},
        {"E03": answer_id("a"), "E04": answer_id("b")},
        marker="session",
        date="2026-12-14",
    )
    assert data["format"] == 1 and data["marker"] == "session" and data["read_by"] is None
    assert [(m["id"], m["fact"]) for m in data["marks"]] == [
        ("E03", "K3"),
        ("E04", "K1"),
        ("E04", "K2"),
    ]
    assert all(m["mark"] is None and m["why"] is None for m in data["marks"])
    path = write(tmp_path, data)
    assert load_marks(path, complete=False) == data
    with pytest.raises(MarksError) as caught:
        load_marks(path, complete=True)
    assert "E03" in str(caught.value) and "K3" in str(caught.value)
    assert MARK_VALUES == ("met", "not met")


def one_mark(**changes: Any) -> dict[str, Any]:
    data = make_marks(("E03", "K3", "an answer", "met"))
    data["marks"][0].update(changes)
    return data


def _refusals() -> Iterator[tuple[str, dict[str, Any], str]]:
    yield "a mark outside the two", one_mark(mark="maybe"), "mark"
    twice = make_marks(("E03", "K3", "an answer", "met"), ("E03", "K3", "an answer", "not met"))
    yield "two marks for one fact", twice, "twice"
    yield "a why of two lines", one_mark(why="line one\nline two"), "why"
    yield "a why over 200 characters", one_mark(why="x" * 201), "why"
    yield "a mark with no why", one_mark(why=None), "why"
    missing = one_mark()
    del missing["marks"][0]["answer_id"]
    yield "a missing key", missing, "answer_id"
    yield "a bad answer id", one_mark(answer_id="not-an-id"), "answer_id"
    extra = one_mark()
    extra["marks"][0]["comment"] = "x"
    yield "an unknown key", extra, "comment"


@pytest.mark.parametrize(
    ("data", "word"),
    [pytest.param(data, word, id=name) for name, data, word in _refusals()],
)
def test_load_marks_refuses_by_ids_and_never_quotes_a_why(
    tmp_path: Path, data: dict[str, Any], word: str
) -> None:
    with pytest.raises(MarksError) as caught:
        load_marks(write(tmp_path, data), complete=True)
    message = str(caught.value)
    assert "E03" in message and "K3" in message and word in message
    assert "line one" not in message and "xxxxxxxx" not in message and WHY not in message


@pytest.mark.parametrize("marker", ["Session", "session one", "a-name", "", "x" * 21, 7])
def test_the_marker_is_a_role_word_and_never_a_name(tmp_path: Path, marker: Any) -> None:
    data = one_mark()
    data["marker"] = marker
    with pytest.raises(MarksError, match="marker"):
        load_marks(write(tmp_path, data), complete=True)
    for role in ("session", "owner", "verifier"):
        data["marker"] = role
        assert load_marks(write(tmp_path, data), complete=True)["marker"] == role
    data["read_by"] = "A Name"
    with pytest.raises(MarksError, match="read_by"):
        load_marks(write(tmp_path, data), complete=True)
    data["read_by"] = "verifier"
    assert load_marks(write(tmp_path, data), complete=True)["read_by"] == "verifier"


def test_load_marks_refuses_a_file_that_is_not_the_form(tmp_path: Path) -> None:
    bad_format = one_mark()
    bad_format["format"] = 2
    for data in (bad_format, {"format": 1}, [], {**one_mark(), "date": "tomorrow"}):
        with pytest.raises(MarksError):
            load_marks(write(tmp_path, data), complete=True)  # type: ignore[arg-type]
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(MarksError):
        load_marks(broken, complete=True)
    with pytest.raises(MarksError):
        load_marks(tmp_path / "missing.json", complete=True)


def test_mark_of_finds_a_mark_only_for_the_answer_it_was_given_for() -> None:
    marks = make_marks(("E03", "K3", "answer one", "met"), ("E03", "K2", "answer one", "not met"))
    one = answer_id("answer one")
    assert mark_of(marks, "E03", "K3", one) == "met"
    assert mark_of(marks, "E03", "K2", one) == "not met"
    assert mark_of(marks, "E03", "K3", answer_id("answer two")) is None
    assert mark_of(marks, "E04", "K3", one) is None
    assert mark_of(marks, "E03", "K9", one) is None
    assert mark_of(None, "E03", "K3", one) is None
    unmarked = template({"E03": ["K3"]}, {"E03": one}, marker="session", date="2026-12-14")
    assert mark_of(unmarked, "E03", "K3", one) is None


# --- test 24: assess with the reading ----------------------------------------------------------


def test_assess_without_marks_leaves_a_read_fact_to_the_reading() -> None:
    result = assess_w1()
    assert result["passed_function"] is True and result["passed"] is None
    assert [(f["id"], f["result"]) for f in result["facts"]] == [
        ("K1", "met_by_function"),
        ("K2", "to_read"),
    ]
    assert result["checks"]["answer"]["passed_function"] is True
    assert result["checks"]["answer"]["passed"] is None


def test_assess_with_a_mark_met_or_not_met() -> None:
    _, row = line_w1()
    met = assess_w1(make_marks(("Q1", "K2", row["answer"], "met")))
    assert met["passed_function"] is True and met["passed"] is True
    assert [(f["id"], f["result"]) for f in met["facts"]] == [
        ("K1", "met_by_function"),
        ("K2", "met_by_reading"),
    ]
    not_met = assess_w1(make_marks(("Q1", "K2", row["answer"], "not met")))
    assert not_met["passed_function"] is True and not_met["passed"] is False
    assert [f["result"] for f in not_met["facts"]] == ["met_by_function", "not_met"]


def test_assess_does_not_use_a_mark_given_for_another_answer() -> None:
    marks = make_marks(("Q1", "K2", "another answer", "met"))
    result = assess_w1(marks)
    assert result["passed"] is None
    assert result["facts"][1]["result"] == "to_read"
    elsewhere = make_marks(("Q9", "K2", line_w1()[1]["answer"], "met"))
    assert assess_w1(elsewhere)["passed"] is None


def test_a_strings_fact_the_function_missed_and_the_reading_met() -> None:
    _, row = line_w1()
    entry_facts = [{"id": "K1", "kind": "strings", "any_of": ["expired passport"], "quotes": []}]
    plain = assess_w1(facts=entry_facts)
    assert plain["passed_function"] is False and plain["passed"] is None
    marked = assess_w1(make_marks(("Q1", "K1", row["answer"], "met")), facts=entry_facts)
    assert marked["passed_function"] is False and marked["passed"] is True
    assert marked["facts"][0]["result"] == "met_by_reading"
    refused = assess_w1(make_marks(("Q1", "K1", row["answer"], "not met")), facts=entry_facts)
    assert refused["passed_function"] is False and refused["passed"] is False


# --- test 25: the whole object -----------------------------------------------------------------


def _walk(value: Any) -> Iterator[tuple[str | None, Any]]:
    """Every key (or none, for a list item) and value at any depth."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield None, item
            yield from _walk(item)


def test_the_result_has_fifteen_keys_holds_no_text_and_serialises() -> None:
    line, row = line_w1()
    entry = make_entry()
    result = assess(entry, line, row, fixed_answers=FIXED_ANSWERS)
    assert set(result) == RESULT_KEYS and len(result) == 15
    assert tuple(result["checks"]) == CHECKS
    json.dumps(result)
    walked = list(_walk(result))
    strings = [value for _, value in walked if isinstance(value, str)]
    assert row["answer"] not in strings and entry["question"] not in strings
    assert not [s for s in strings if row["answer"] in s or entry["question"] in s]
    keys = {key for key, _ in walked if key is not None}
    assert not keys & {"question", "text", "why"}
    # `answer` is the name of check 1, and only that: its value is a result, never the text
    assert [v for k, v in walked if k == "answer"] == [result["checks"]["answer"]]
    assert isinstance(result["checks"]["answer"], dict)
    assert result["id"] == "Q1" and result["type"] == "one_fact" and result["label"] == "plain"
    assert result["seen"] == "new" and result["error"] is None
    assert result["outcome"] == "answered" and result["route"] == "simple"
    assert result["model_calls"] == 3 and result["degraded"] == [] and result["repaired"] == 0


def test_the_view_per_node_and_the_checks_are_part_of_the_result() -> None:
    line, row = line_w3()
    tool = {
        "op": "check_required_documents",
        "complete": "no",
        "satisfied": [["birth_or_adoption_certificate"], ["printed_photos"]],
        "missing": [
            [
                "parent_uk_birth_certificate",
                "parent_registration_or_naturalisation_certificate",
                "parent_british_passport",
                "parent_immigration_status_evidence",
            ],
            ["countersignatory_part"],
        ],
        "conditional": [
            {
                "any_of": ["parents_marriage_certificate"],
                "depends_on": ["parent_document_is_fathers"],
            }
        ],
    }
    entry = make_entry(
        expect={"routes": ["planned"], "searches": 2, "tool": tool, "model_calls": [6, 5]},
        sources=[["p01", "p05", "p08"]],
        facts=[{"id": "K2", "kind": "strings", "any_of": ["countersignatory"], "quotes": []}],
    )
    row["answer"] = "A parent's document and the countersignatory are missing [1] [T1]."
    result = assess(entry, line, row, fixed_answers=FIXED_ANSWERS)
    assert result["passed_function"] is True and result["passed"] is True
    assert all(result["checks"][name]["applies"] for name in CHECKS)
    assert result["nodes"] == dict.fromkeys(result["nodes"], True) and len(result["nodes"]) == 6
    assert result["model_calls"] == 6


def test_an_error_line_fails_both_results_and_has_no_facts() -> None:
    line, _ = line_w1()
    line["error"] = "client_timeout"
    result = assess(make_entry(), line, None, fixed_answers=FIXED_ANSWERS)
    assert result["passed_function"] is False and result["passed"] is False
    assert result["facts"] == [] and result["error"] == "client_timeout"
    assert result["checks"]["answer"]["items"] == [{"item": "not_error", "ok": False}]
    assert result["checks"]["tool"] == {"applies": False, "passed": None, "items": []}


def test_a_completed_line_without_an_answer_row_is_a_key_error() -> None:
    line, _ = line_w1()
    with pytest.raises(KeyError):
        assess(make_entry(), line, None, fixed_answers=FIXED_ANSWERS)


def test_a_failed_check_3_gives_passed_false_while_a_mark_is_missing() -> None:
    line, row = line_w1()
    line["outcome"] = "partly_answered"
    result = assess(make_entry(), line, row, fixed_answers=FIXED_ANSWERS)
    assert result["checks"]["answer"]["passed"] is None
    assert result["checks"]["route"]["passed"] is False
    assert result["passed"] is False and result["passed_function"] is False
    line, row = line_w1()
    line["degraded"] = ["failed_call"]
    degraded = assess(
        make_entry(facts=make_entry()["facts"][:1]), line, row, fixed_answers=FIXED_ANSWERS
    )
    assert degraded["passed"] is False and degraded["degraded"] == ["failed_call"]


def test_a_question_with_no_evidence_passes_on_the_function_alone() -> None:
    entry = make_entry(
        expect={"outcome": "not_enough_evidence", "model_calls": [1], "citations": "none"},
        sources=[],
        facts=[{"id": "C1", "kind": "begins", "with": "Not enough evidence"}],
    )
    line, row = line_w5()
    result = assess(entry, line, row, fixed_answers=FIXED_ANSWERS)
    assert result["passed_function"] is True and result["passed"] is True
    assert result["checks"]["sources"]["applies"] is False
    line["degraded"] = ["fallback_step"]
    assert assess(entry, line, row, fixed_answers=FIXED_ANSWERS)["passed"] is False


def test_the_invalid_request_passes_with_the_fixed_message() -> None:
    entry = make_entry(
        expect={
            "outcome": "invalid_request",
            "routes": ["invalid"],
            "searches": 0,
            "citations": "none",
        },
        sources=[],
        facts=[{"id": "C2", "kind": "fixed_answer", "reason": "unknown_record"}],
    )
    line, row = line_w0()
    result = assess(entry, line, row, fixed_answers=FIXED_ANSWERS)
    assert result["passed_function"] is True and result["passed"] is True
    assert result["model_calls"] == 0
