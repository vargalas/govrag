"""The statement of the document check that code writes (``answer.check_summary``).

Default suite. The statement of a check result is written by code, from the result and the words
of the vocabulary, so the answer does not depend on what a model makes of the tool line: it says
whether the fictitious record is complete, what it holds, what is missing and what is needed only
under a condition, and cites the result's marker. The results are those of the committed records
under the committed requirements table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from govrag.agent.answer import check_markers, check_summary, tool_lines
from govrag.agent.lookup import load_departments
from govrag.agent.records import load_records
from govrag.agent.requirements import load_requirements
from govrag.agent.state import new_task
from govrag.agent.tools import CHECK, LOOKUP, build_tools, resolve_requirements, run_tool

ROOT = Path(__file__).resolve().parents[2]
TOOLS = build_tools(load_departments(ROOT / "data" / "lookup" / "departments.json"))
RECORDS = load_records(ROOT / "data" / "records")
TABLE = load_requirements(ROOT / "data" / "lookup" / "requirements.json")

BIRTH = (
    "the applicant's full birth certificate or adoption certificate"
    " (for a child passport, the child's)"
)
PHOTOS = "2 identical printed passport photos"
COUNTERSIGNATORY = (
    "the countersignatory's part: section 10 of the form filled in, and one photo signed and dated"
)
PARENT_GROUP = (
    "one of: a parent's full UK birth certificate;"
    " a parent's Home Office certificate of registration or naturalisation;"
    " a British passport of a parent that was valid when the applicant was born,"
    " or that passport's number;"
    " evidence of a parent's immigration status in the UK when the applicant was born,"
    " such as a foreign passport of a parent that was valid then"
)
MARRIAGE = "the parents' marriage certificate"
FATHERS = "the parent's document that is sent relates to the applicant's father"

R01 = f"""The fictitious application record is not complete [T1].

It holds:
- {BIRTH}
- {PHOTOS}

Missing:
- {PARENT_GROUP}
- {COUNTERSIGNATORY}

Needed only under a condition:
- {MARRIAGE}, only if {FATHERS}"""

R02 = f"""The fictitious application record is not complete [T1].

It holds:
- {BIRTH}
- {PHOTOS}

Missing:
- {COUNTERSIGNATORY}"""

R03 = f"""The fictitious application record is complete and nothing is missing [T1].

It holds:
- {BIRTH}
- {PHOTOS}
- {COUNTERSIGNATORY}"""


def check_task(record_id: str, task_id: str = "t3") -> dict[str, Any]:
    """The check task of a committed record: its table rows resolved for it, then the tool."""
    record = RECORDS[record_id]
    resolved, _ = resolve_requirements(
        [row.as_item() for row in TABLE.rows_of(record.case)],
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


def lookup_task(task_id: str = "t1") -> dict[str, Any]:
    arguments = {"category": "certificate_copies"}
    envelope = run_tool(TOOLS, LOOKUP, arguments)
    assert envelope["status"] == "ok"
    return new_task(task_id, LOOKUP, category="certificate_copies") | {
        "status": "done",
        "tool_input": arguments,
        "tool_result": envelope,
    }


def summary_of(*tasks: dict[str, Any]) -> str:
    _, shown = tool_lines(list(tasks))
    return check_summary(shown)


def test_r01_is_not_complete_and_names_what_is_missing_and_what_depends_on_the_father() -> None:
    assert summary_of(check_task("R-01")) == R01


def test_r02_lacks_only_the_countersignatorys_part() -> None:
    assert summary_of(check_task("R-02")) == R02


def test_r03_is_complete_and_names_the_three_documents_it_holds() -> None:
    assert summary_of(check_task("R-03")) == R03


def test_r03_says_nothing_is_missing_and_names_no_document_of_a_parent() -> None:
    text = summary_of(check_task("R-03"))
    assert "complete and nothing is missing" in text
    for held in (BIRTH, PHOTOS, COUNTERSIGNATORY):
        assert f"- {held}" in text
    assert "Missing" not in text and "condition" not in text
    assert "parent" not in text


def test_r01_names_the_parent_documents_the_countersignatory_and_the_marriage_certificate() -> None:
    text = summary_of(check_task("R-01"))
    missing = text.split("Missing:\n")[1].split("\n\n")[0].splitlines()
    assert missing == [f"- {PARENT_GROUP}", f"- {COUNTERSIGNATORY}"]
    assert "countersignatory" in text and "section 10" in text
    conditional = text.split("Needed only under a condition:\n")[1].splitlines()
    assert conditional == [f"- {MARRIAGE}, only if {FATHERS}"]
    assert "marriage certificate" in text


def test_the_summary_cites_the_marker_of_the_check_and_that_marker_stays() -> None:
    text = summary_of(check_task("R-01"))
    assert text.splitlines()[0].endswith(" [T1].")
    marks = check_markers(text, passages=0, tools=1)
    assert (marks.answer, marks.kept, marks.removed) == (text, ["[T1]"], 0)


def test_the_marker_is_the_checks_place_among_the_tool_lines() -> None:
    text = summary_of(lookup_task(), check_task("R-03", "t2"))
    assert text.splitlines()[0] == (
        "The fictitious application record is complete and nothing is missing [T2]."
    )
    failed = new_task("t3", CHECK) | {"status": "failed", "error": "the check needs a record"}
    assert summary_of(failed, check_task("R-03")).splitlines()[0].endswith(" [T1].")


def test_no_check_among_the_tool_results_gives_no_summary() -> None:
    assert summary_of() == ""
    assert summary_of(lookup_task()) == ""
    assert check_summary([]) == ""


def _result(complete: str, **parts: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"satisfied": [], "missing": [], "conditional": []}
    task = new_task("t1", CHECK) | {
        "status": "done",
        "tool_result": {
            "status": "ok",
            "result": {"complete": complete, **base, **parts},
            "evidence": [],
            "error": None,
            "synthetic": True,
        },
    }
    return task


def test_a_result_that_depends_on_a_condition_says_so_and_names_the_condition() -> None:
    task = _result(
        "depends",
        satisfied=[
            {
                "any_of": ["printed_photos"],
                "supplied": "printed_photos",
                "chunk_id": "p01-2412143fc97a",
            }
        ],
        conditional=[
            {
                "any_of": ["court_orders"],
                "depends_on": ["applies_only_in_some_circumstances"],
                "chunk_id": "p03-aaaaaaaaaaaa",
            },
            {
                "any_of": ["parents_marriage_certificate"],
                "depends_on": ["born_after_1982", "parent_document_is_fathers"],
                "chunk_id": "p01-7d5d31bb4fb2",
            },
        ],
    )
    text = check_summary([task])
    assert text.splitlines()[0] == (
        "The fictitious application record is complete as far as the check can tell,"
        " but a document may still be needed under a condition [T1]."
    )
    lines = text.split("Needed only under a condition:\n")[1].splitlines()
    assert lines == [
        "- any court orders about the child, only if it applies in the applicant's circumstances",
        f"- {MARRIAGE}, only if the applicant was born on or after 1 January 1983 and {FATHERS}",
    ]


def test_a_record_that_holds_none_of_the_required_documents_says_so() -> None:
    task = _result(
        "no",
        missing=[{"any_of": ["printed_photos"], "chunk_id": "p01-2412143fc97a"}],
    )
    assert check_summary([task]) == (
        "The fictitious application record is not complete [T1].\n\n"
        "It holds none of the required documents.\n\n"
        f"Missing:\n- {PHOTOS}"
    )
