"""The evidence cap, the tool lines, the marker check, the citations and the fixed sentences
(plan 05-04, Task 1, tests 20 to 24).

Default suite (D5-11, D5-15). The passages and their chunk ids are invented. R-01's check result
is the one the real tool gives for the rows of the requirements table.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from govrag.agent.answer import (
    FIXED_ANSWER,
    NOT_ENOUGH,
    NOTES,
    MarkerCheck,
    check_markers,
    citations_for,
    select_evidence,
    tool_lines,
)
from govrag.agent.lookup import load_departments
from govrag.agent.records import load_records
from govrag.agent.requirements import load_requirements
from govrag.agent.state import new_task
from govrag.agent.tools import CHECK, LOOKUP, build_tools, resolve_requirements, run_tool
from govrag.agent.vocabulary import describe

ROOT = Path(__file__).resolve().parents[2]
TABLE = load_departments(ROOT / "data" / "lookup" / "departments.json")
TOOLS = build_tools(TABLE)
RECORDS = load_records(ROOT / "data" / "records")
REQUIREMENTS = load_requirements(ROOT / "data" / "lookup" / "requirements.json")


def _passage(task_id: str, rank: int, chunk_id: str, *, kept: bool) -> dict[str, Any]:
    return {
        "rank": rank,
        "similarity": 0.9 - rank / 100,
        "source_id": chunk_id[:3],
        "chunk_id": chunk_id,
        "title": f"Made-up title of {chunk_id}",
        "address": f"https://www.gov.uk/made-up-{chunk_id}",
        "part": "",
        "heading": "",
        "text": f"Made-up text of {chunk_id}.",
        "task_id": task_id,
        "kept": kept,
    }


def _chunk(task_id: str, rank: int) -> str:
    page = {"t1": "p01", "t2": "p02", "t3": "p03"}[task_id]
    return f"{page}-{rank:012x}"


def _retrievals(kept: dict[str, int], *, extra: int = 2) -> list[dict[str, Any]]:
    """The passages of each task: ``kept[task]`` kept ones of ranks 1 to n, then ``extra`` more."""
    retrieved = []
    for task_id, count in kept.items():
        for rank in range(1, count + extra + 1):
            retrieved.append(_passage(task_id, rank, _chunk(task_id, rank), kept=rank <= count))
    return retrieved


def _done(task_id: str, op: str = "retrieve") -> dict[str, Any]:
    if op == "retrieve":
        return new_task(task_id, op, query=f"query of {task_id}") | {"status": "done"}
    return new_task(task_id, op, category="certificate_copies") | {"status": "done"}


# --- test 20: the evidence cap --------------------------------------------------------------------


def test_20_each_tasks_best_passage_first_then_the_next_ones_in_turn() -> None:
    tasks = [_done("t1"), _done("t2"), _done("t3")]
    retrieved = _retrievals({"t1": 3, "t2": 1, "t3": 4})
    random.Random(5).shuffle(retrieved)  # the order of the list does not matter, the ranks do
    chosen = select_evidence(tasks, retrieved, 6)
    assert [(item["task_id"], item["rank"]) for item in chosen] == [
        ("t1", 1),
        ("t2", 1),
        ("t3", 1),
        ("t1", 2),
        ("t3", 2),
        ("t1", 3),
    ]
    assert all(item["kept"] for item in chosen)
    assert select_evidence(tasks, retrieved, 2) == chosen[:2]
    everything = select_evidence(tasks, retrieved, 20)
    assert len(everything) == 8
    assert [(item["task_id"], item["rank"]) for item in everything][6:] == [("t3", 3), ("t3", 4)]


def test_20_a_chunk_kept_by_two_tasks_appears_once_at_its_first_place() -> None:
    shared = "p02-00000000000f"
    retrieved = [
        _passage("t1", 1, shared, kept=True),
        _passage("t1", 2, "p01-000000000002", kept=True),
        _passage("t2", 1, shared, kept=True),
        _passage("t2", 2, "p02-000000000002", kept=True),
    ]
    chosen = select_evidence([_done("t1"), _done("t2")], retrieved, 6)
    assert [item["chunk_id"] for item in chosen] == [
        shared,
        "p02-000000000002",
        "p01-000000000002",
    ]
    assert chosen[0]["task_id"] == "t1"


def test_20_passages_not_kept_and_tasks_that_are_not_retrievals_give_nothing() -> None:
    retrieved = [
        _passage("t1", 1, "p01-000000000001", kept=False),
        _passage("t2", 1, "p02-000000000001", kept=True),
    ]
    tasks = [_done("t1"), _done("t2", LOOKUP)]
    assert select_evidence(tasks, retrieved, 6) == []
    assert select_evidence([], retrieved, 6) == []
    # The chosen passages are copies: changing one changes nothing of the run's list.
    chosen = select_evidence([_done("t2")], retrieved, 6)
    chosen[0]["kept"] = "changed"
    assert retrieved[1]["kept"] is True


# --- test 21: the tool lines ----------------------------------------------------------------------


def _lookup_task(task_id: str = "t1") -> dict[str, Any]:
    arguments = {"category": "certificate_copies"}
    envelope = run_tool(TOOLS, LOOKUP, arguments)
    return _done(task_id, LOOKUP) | {"tool_input": arguments, "tool_result": envelope}


def _check_task(record_id: str, task_id: str = "t3") -> dict[str, Any]:
    record = RECORDS[record_id]
    resolved, _ = resolve_requirements(
        [row.as_item() for row in REQUIREMENTS.rows_of(record.case)],
        route=record.route,
        born_in=record.born_in,
        date_of_birth=record.date_of_birth,
    )
    arguments = {"supplied": list(record.documents), "requirements": resolved}
    envelope = run_tool(TOOLS, CHECK, arguments)
    assert envelope["status"] == "ok"
    return new_task(task_id, CHECK) | {
        "status": "done",
        "tool_input": arguments,
        "tool_result": envelope,
    }


def _group(*type_ids: str) -> str:
    return " or ".join(describe(type_id) for type_id in type_ids)


def test_21_a_lookup_result_is_one_line_with_its_offices_and_source_ids() -> None:
    task = _lookup_task()
    lines, tasks = tool_lines([_done("t2"), task])
    assert tasks == [task]
    (line,) = lines
    assert "\n" not in line
    rows = task["tool_result"]["result"]["rows"]
    assert len(rows) == 4
    assert line == "lookup_department: " + "; ".join(
        f"{row['office']}: {row['how']} ({row['source_id']})" for row in rows
    )


def test_21_r01s_check_result_is_one_line_in_the_vocabularys_words() -> None:
    task = _check_task("R-01")
    lines, tasks = tool_lines([_done("t1"), _done("t2"), task])
    assert tasks == [task]
    (line,) = lines
    parent_group = _group(
        "parent_uk_birth_certificate",
        "parent_registration_or_naturalisation_certificate",
        "parent_british_passport",
        "parent_immigration_status_evidence",
    )
    assert line == (
        "check_required_documents: complete: no. "
        f"Missing: {parent_group}; {_group('countersignatory_part')}. "
        f"Depends on a condition: {_group('parents_marriage_certificate')} (only if the parent's "
        "document that is sent relates to the applicant's father). "
        f"Supplied: {_group('birth_or_adoption_certificate')}; {_group('printed_photos')}."
    )


def test_21_r03s_complete_check_says_yes_and_none_missing() -> None:
    (line,), _ = tool_lines([_check_task("R-03")])
    assert line.startswith("check_required_documents: complete: yes. Missing: none. ")
    assert "Depends on a condition: none." in line


def test_21_a_failed_tool_task_gives_no_line() -> None:
    failed = new_task("t1", CHECK) | {
        "status": "failed",
        "error": "the requirements table has no rows for this case",
    }
    error = run_tool(TOOLS, LOOKUP, {"category": "not_a_category"})
    assert error["status"] == "error"
    refused = _done("t2", LOOKUP) | {"status": "failed", "tool_result": error}
    lookup = _lookup_task("t3")
    lines, tasks = tool_lines([failed, refused, lookup, _done("t4")])
    assert tasks == [lookup]
    assert len(lines) == 1


# --- test 22: the marker check --------------------------------------------------------------------


def test_22_valid_markers_are_kept_as_they_are() -> None:
    answer = "Send the old passport [1]. Ask the office [T1]. Photos too [1, 3]."
    check = check_markers(answer, passages=5, tools=1)
    assert check == MarkerCheck(answer=answer, kept=["[1]", "[T1]", "[3]"], removed=0)


def test_22_markers_of_nothing_in_this_run_are_removed_and_counted() -> None:
    answer = "It costs this [7]. The office [T2]. Both [1, 9]. A quote [sic] stays, and [] too."
    check = check_markers(answer, passages=5, tools=1)
    assert check.answer == "It costs this. The office. Both [1]. A quote [sic] stays, and [] too."
    assert check.kept == ["[1]"]
    assert check.removed == 3


def test_22_more_marker_forms() -> None:
    check = check_markers("A [0]. B [T0]. C [2,T1]. D [ 2 ]. E [T1, T1].", passages=2, tools=1)
    assert check.answer == "A. B. C [2,T1]. D [ 2 ]. E [T1, T1]."
    assert check.kept == ["[2]", "[T1]"]
    assert check.removed == 2
    none = check_markers("No marker at all.", passages=0, tools=0)
    assert none == MarkerCheck(answer="No marker at all.", kept=[], removed=0)
    mixed = check_markers("Rows [T1, 4, T3].", passages=0, tools=1)
    assert (mixed.answer, mixed.kept, mixed.removed) == ("Rows [T1].", ["[T1]"], 2)


# --- test 23: the citations -----------------------------------------------------------------------


def test_23_each_kept_marker_is_cited_once_in_the_order_of_first_use() -> None:
    evidence = [
        _passage("t1", 1, "p01-000000000001", kept=True),
        _passage("t1", 2, "p01-000000000002", kept=True),
        _passage("t2", 1, "p02-000000000001", kept=True),
    ]
    lookup = _lookup_task("t3")
    citations = citations_for(["[3]", "[T1]", "[1]", "[3]"], evidence, [lookup])
    assert citations == [
        {
            "marker": "[3]",
            "chunk_id": "p02-000000000001",
            "source_id": "p02",
            "title": "Made-up title of p02-000000000001",
            "address": "https://www.gov.uk/made-up-p02-000000000001",
        },
        {"marker": "[T1]", "task_id": "t3", "tool": LOOKUP},
        {
            "marker": "[1]",
            "chunk_id": "p01-000000000001",
            "source_id": "p01",
            "title": "Made-up title of p01-000000000001",
            "address": "https://www.gov.uk/made-up-p01-000000000001",
        },
    ]
    assert citations_for([], evidence, [lookup]) == []


# --- test 24: the fixed sentences -----------------------------------------------------------------


def test_24_the_fixed_answer_begins_with_not_enough_evidence() -> None:
    assert NOT_ENOUGH == "Not enough evidence"
    assert FIXED_ANSWER == (
        "Not enough evidence. The guidance in this corpus does not cover this question."
    )
    assert FIXED_ANSWER.startswith(NOT_ENOUGH)


def test_24_each_note_is_one_plain_sentence() -> None:
    assert set(NOTES) == {"check_needs_record", "check_not_done", "limit_reached"}
    for name, sentence in NOTES.items():
        assert sentence[0].isupper(), name
        assert sentence.endswith("."), name
        assert sentence.count(".") == 1, name
        assert "\n" not in sentence and "[" not in sentence, name
        assert len(sentence) <= 120, name
