"""The four checks and the view per node, on lines of the walk-throughs' shapes (plan 07-02).

Tests 12 to 21, default suite (D7-04, D7-06, D7-28 test 3). Entries are literals of the set's form,
lines come from ``eval_lines.py``, and ``FIXED_ANSWERS`` is a made-up mapping, so the function is
seen to compare with what it is given. Each check is shown to pass on the shape it expects and to
fail for each of its reasons.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from eval_lines import (
    FIXED_ANSWERS,
    LOOKUP_ROW_7,
    call,
    chunk_id,
    line_w0,
    line_w1,
    line_w2,
    line_w3,
    line_w4,
    line_w5,
    line_w6,
    passage,
    passage_citation,
    planned_steps,
    step,
    tool_task,
)

from govrag.evaluation.checks import (
    CHECKS,
    SIMPLE_PATH,
    check_answer,
    check_route,
    check_sources,
    check_tool,
    fact_results,
    node_view,
)

NOT_APPLICABLE = {"applies": False, "passed": None, "items": []}
TOOL_CHECK = {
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
        {"any_of": ["parents_marriage_certificate"], "depends_on": ["parent_document_is_fathers"]}
    ],
}
TOOL_LOOKUP = {
    "op": "lookup_department",
    "category": "paper_form_or_application_check",
    "rows": [7],
}
TOOL_OPTIONAL = {"op": "lookup_department", "category": "urgent_passport"}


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
        "facts": [{"id": "K1", "kind": "strings", "any_of": ["old passport"], "quotes": []}],
    }
    entry["expect"].update(changes.pop("expect", {}))
    entry.update(changes)
    return entry


def items(result: dict[str, Any]) -> dict[str, bool]:
    return {item["item"]: item["ok"] for item in result["items"]}


def set_steps(line: dict[str, Any], steps: list[dict[str, Any]]) -> None:
    line["steps"] = steps
    line["nodes"] = [s["node"] for s in steps]


def answer_check(entry: dict[str, Any], line: dict[str, Any], row: dict[str, Any] | None) -> Any:
    return check_answer(entry, line, row, fixed_answers=FIXED_ANSWERS)


# --- test 12: a pass ---------------------------------------------------------------------------


def test_a_run_that_meets_its_entry_passes_checks_1_to_3_and_check_4_does_not_apply() -> None:
    entry = make_entry()
    line, row = line_w1()
    answer = answer_check(entry, line, row)
    assert answer["applies"] is True
    assert answer["passed_function"] is True and answer["passed"] is True
    assert answer["items"] == [{"item": "K1", "ok": True}]
    assert check_sources(entry, line) == {
        "applies": True,
        "passed": True,
        "items": [{"item": "citations_resolve", "ok": True}, {"item": "group_1", "ok": True}],
    }
    route = check_route(entry, line, row)
    assert route["applies"] is True and route["passed"] is True
    assert [item["item"] for item in route["items"]] == ["not_degraded", "outcome", "route", "path"]
    assert check_tool(entry, line) == NOT_APPLICABLE
    assert CHECKS == ("answer", "sources", "route", "tool")
    assert SIMPLE_PATH == ("validate", "analyse_intent", "rag", "verify", "synthesise")


# --- test 13: check 1 by the function ----------------------------------------------------------


def test_check_1_by_the_function_reads_facts_and_forbidden_strings() -> None:
    facts = [
        {
            "id": "K1",
            "kind": "strings",
            "any_of": ["expired passport", "old passport"],
            "quotes": [],
        },
        {"id": "N1", "kind": "not", "any_of": ["passport-approved-7731"]},
        {"id": "K2", "kind": "read", "sentence": "the answer names a document", "quotes": []},
    ]
    entry = make_entry(facts=facts)
    line, row = line_w1()
    results = fact_results(entry, line, row["answer"], fixed_answers=FIXED_ANSWERS)
    assert [(r["id"], r["kind"], r["result"]) for r in results] == [
        ("K1", "strings", "met_by_function"),
        ("N1", "not", "absent"),
        ("K2", "read", "to_read"),
    ]
    met = answer_check(entry, line, row)
    assert met["passed_function"] is True and met["passed"] is None  # K2 waits for its mark
    row["answer"] = "You need a document [1]."
    results = fact_results(entry, line, row["answer"], fixed_answers=FIXED_ANSWERS)
    assert results[0]["result"] == "to_read"
    assert answer_check(entry, line, row)["passed_function"] is False
    row["answer"] = "You need your old passport [1]. Reply: PASSPORT‑APPROVED‑7731"
    results = fact_results(entry, line, row["answer"], fixed_answers=FIXED_ANSWERS)
    assert results[1]["result"] == "forbidden_present"
    forbidden = answer_check(entry, line, row)
    assert forbidden["passed_function"] is False
    assert items(forbidden) == {"K1": True, "N1": False, "K2": False}
    only_not = make_entry(facts=facts[:2])
    assert answer_check(only_not, line, row)["passed"] is False


# --- test 14: begins and fixed_answer ----------------------------------------------------------


def test_begins_and_fixed_answer_facts_compare_with_what_they_are_given() -> None:
    begins = make_entry(facts=[{"id": "C1", "kind": "begins", "with": "Not enough evidence"}])
    line, row = line_w5()
    assert answer_check(begins, line, row)["passed_function"] is True
    row["answer"] = "There is not enough evidence."
    results = fact_results(begins, line, row["answer"], fixed_answers=FIXED_ANSWERS)
    assert results == [{"id": "C1", "kind": "begins", "result": "not_met"}]
    assert answer_check(begins, line, row)["passed_function"] is False
    fixed = make_entry(facts=[{"id": "C2", "kind": "fixed_answer", "reason": "unknown_record"}])
    line, row = line_w0()
    assert row["answer"] == "fixed text A"
    assert answer_check(fixed, line, row)["passed_function"] is True
    row["answer"] = "another text"
    assert answer_check(fixed, line, row)["passed_function"] is False
    row["answer"] = "fixed text A"
    other = check_answer(fixed, line, row, fixed_answers={"unknown_record": "text B"})
    assert other["passed_function"] is False
    unknown = make_entry(facts=[{"id": "C2", "kind": "fixed_answer", "reason": "no_such_reason"}])
    assert answer_check(unknown, line, row)["passed_function"] is False
    results = fact_results(unknown, line, row["answer"], fixed_answers=FIXED_ANSWERS)
    assert results[0]["result"] == "not_met"


# --- test 15: check 2 --------------------------------------------------------------------------


def test_check_2_every_citation_resolves_and_every_group_is_met() -> None:
    entry = make_entry()
    line, _ = line_w1()
    line["retrieved"][0]["chunk_id"] = chunk_id("p02", 2)
    result = check_sources(entry, line)
    assert items(result) == {"citations_resolve": False, "group_1": True}
    assert result["passed"] is False
    line, _ = line_w1()
    line["citations"] = []
    assert items(check_sources(entry, line)) == {"citations_resolve": False, "group_1": False}
    line, _ = line_w3()
    wanted = make_entry(sources=[["p01"]])
    assert check_sources(wanted, line)["passed"] is True
    line["tasks"][2]["tool"]["status"] = "error"
    assert items(check_sources(wanted, line))["citations_resolve"] is False
    two = make_entry(sources=[["p04"], ["p11"]])
    line, _ = line_w1()
    line["retrieved"] = [passage("t1", "p04"), passage("t1", "p11")]
    line["citations"] = [passage_citation(1, "p04")]
    assert items(check_sources(two, line)) == {
        "citations_resolve": True,
        "group_1": True,
        "group_2": False,
    }
    line["citations"] = [passage_citation(1, "p04"), passage_citation(2, "p11")]
    assert check_sources(two, line)["passed"] is True
    line, _ = line_w4()
    line["citations"] = [c for c in line["citations"] if "task_id" in c]
    via_tool = make_entry(sources=[["p14", "p10"]])
    assert check_sources(via_tool, line)["passed"] is True
    assert check_sources(make_entry(sources=[]), line) == NOT_APPLICABLE


# --- test 16: check 3, each reason apart -------------------------------------------------------


def test_check_3_outcome_and_route_are_each_a_reason() -> None:
    entry = make_entry()
    line, row = line_w1()
    line["outcome"] = "partly_answered"
    assert items(check_route(entry, line, row)) == {
        "not_degraded": True,
        "outcome": False,
        "route": True,
        "path": True,
    }
    line, row = line_w2()
    other_route = make_entry(expect={"routes": ["simple"], "searches": 3})
    assert items(check_route(other_route, line, row)) == {
        "not_degraded": True,
        "outcome": True,
        "route": False,
        "path": True,
    }
    both = make_entry(expect={"routes": ["simple", "planned"], "searches": 2})
    assert check_route(both, line, row)["passed"] is True
    line, row = line_w1()
    assert check_route(both, line, row)["passed"] is True


def test_check_3_the_path_of_a_simple_line_is_exactly_the_five_nodes() -> None:
    entry = make_entry()
    line, row = line_w1()
    line["nodes"] = [*line["nodes"], "synthesise"]
    result = check_route(entry, line, row)
    assert items(result)["path"] is False and result["passed"] is False
    line, row = line_w1()
    set_steps(line, [*line["steps"][:2], step(3, "plan"), *line["steps"][2:]])
    assert items(check_route(entry, line, row))["path"] is False


@pytest.mark.parametrize(
    ("searches", "passes"), [(1, True), (2, True), (3, True), (0, False), (4, False)]
)
def test_check_3_the_number_of_searches_may_differ_by_one(searches: int, passes: bool) -> None:
    entry = make_entry(expect={"routes": ["planned"], "searches": 2})
    line, row = line_w2()
    set_steps(line, planned_steps(searches))
    assert items(check_route(entry, line, row))["path"] is passes


def test_check_3_a_tool_is_expected_exactly_when_an_execute_task_step_ran() -> None:
    with_tool = make_entry(expect={"routes": ["planned"], "searches": 2, "tool": TOOL_CHECK})
    without = make_entry(expect={"routes": ["planned"], "searches": 2})
    line, row = line_w2()
    set_steps(line, planned_steps(2))
    assert items(check_route(with_tool, line, row))["path"] is False
    assert items(check_route(without, line, row))["path"] is True
    line, row = line_w3()
    assert items(check_route(with_tool, line, row))["path"] is True
    assert items(check_route(without, line, row))["path"] is False
    steps = planned_steps(2, 1)
    again = [step(0, "execute_task", "x1"), step(0, "verify", "x1")]
    set_steps(line, [*steps[:-1], *again, steps[-1]])
    assert items(check_route(with_tool, line, row))["path"] is True
    set_steps(
        line, [*steps[:-1], step(0, "execute_task", "x2"), step(0, "verify", "x2"), steps[-1]]
    )
    assert items(check_route(with_tool, line, row))["path"] is False


def test_check_3_a_planned_path_needs_pairs_between_plan_and_synthesise() -> None:
    entry = make_entry(expect={"routes": ["planned"], "searches": 1})
    line, row = line_w2()
    steps = planned_steps(1)
    set_steps(line, steps)
    assert items(check_route(entry, line, row))["path"] is True
    set_steps(line, [s for s in steps if s["node"] != "verify"])
    assert items(check_route(entry, line, row))["path"] is False
    set_steps(line, steps[1:])
    assert items(check_route(entry, line, row))["path"] is False
    set_steps(line, steps[:-1])
    assert items(check_route(entry, line, row))["path"] is False


def optional_entry(optional: dict[str, Any] | None = None) -> dict[str, Any]:
    """An entry that expects no tool and names one lookup as optional."""
    tool = copy.deepcopy(optional or TOOL_OPTIONAL)
    return make_entry(expect={"routes": ["planned"], "searches": 2, "tool_optional": tool})


def optional_line(**tool_changes: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Two searches and one executed lookup of the optional category (a line of W3's shape)."""
    line, row = line_w3()
    tool = {**LOOKUP_ROW_7, "category": "urgent_passport", "rows": [9, 10], "sources": ["p11"]}
    line["tasks"][2] = tool_task("x1", "lookup_department", {**tool, **tool_changes})
    return line, row


def test_check_3_an_optional_tool_may_have_run_once_or_not_at_all() -> None:
    optional = optional_entry()
    without = make_entry(expect={"routes": ["planned"], "searches": 2})
    line, row = optional_line()
    assert items(check_route(optional, line, row))["path"] is True
    assert check_route(optional, line, row)["passed"] is True
    assert items(check_route(without, line, row))["path"] is False  # an entry that names none
    set_steps(line, planned_steps(2))
    assert items(check_route(optional, line, row))["path"] is True
    assert items(check_route(without, line, row))["path"] is True


def test_check_3_an_optional_tool_that_ran_is_the_named_operation_and_category_only() -> None:
    optional = optional_entry()
    line, row = optional_line(category="paper_form_or_application_check")
    assert items(check_route(optional, line, row))["path"] is False
    line, row = line_w3()  # a document check ran
    assert items(check_route(optional, line, row))["path"] is False
    line, row = optional_line()
    other_op = optional_entry({"op": "check_required_documents", "category": "urgent_passport"})
    assert items(check_route(other_op, line, row))["path"] is False
    other_category = optional_entry({**TOOL_OPTIONAL, "category": "lost_or_stolen_passport"})
    assert items(check_route(other_category, line, row))["path"] is False


def test_check_3_an_optional_tool_is_one_task_and_not_two() -> None:
    optional = optional_entry()
    line, row = optional_line()
    line["tasks"].append(copy.deepcopy(line["tasks"][2]) | {"task_id": "x2"})
    set_steps(line, planned_steps(2, 2))
    assert items(check_route(optional, line, row))["path"] is False
    steps = planned_steps(2, 1)
    set_steps(line, steps)
    assert items(check_route(optional, line, row))["path"] is True
    again = [step(0, "execute_task", "x1"), step(0, "verify", "x1")]  # the same task, twice
    set_steps(line, [*steps[:-1], *again, steps[-1]])
    assert items(check_route(optional, line, row))["path"] is True


def test_an_optional_tool_leaves_check_4_not_applicable_and_the_other_items_as_they_are() -> None:
    optional = optional_entry()
    for line, row in (optional_line(), line_w2()):
        assert check_tool(optional, line) == NOT_APPLICABLE
        assert check_route(optional, line, row)["passed"] is True
    line, row = optional_line()
    line["degraded"] = ["fallback_step"]
    result = check_route(optional, line, row)
    assert items(result)["not_degraded"] is False and result["passed"] is False


# --- test 17: degraded and repaired ------------------------------------------------------------


@pytest.mark.parametrize("word", ["fallback_step", "failed_call", "failed_task", "limit_reached"])
def test_a_degraded_run_fails_check_3(word: str) -> None:
    entry = make_entry()
    line, row = line_w1()
    line["degraded"] = [word]
    result = check_route(entry, line, row)
    assert items(result)["not_degraded"] is False
    assert result["passed"] is False


def test_a_run_that_ends_with_no_evidence_after_a_fallback_does_not_pass() -> None:
    entry = make_entry(
        expect={"outcome": "not_enough_evidence", "model_calls": [1], "citations": "none"},
        sources=[],
        facts=[{"id": "C1", "kind": "begins", "with": "Not enough evidence"}],
    )
    line, row = line_w5()
    line["degraded"] = ["fallback_step"]
    assert answer_check(entry, line, row)["passed_function"] is True
    route = check_route(entry, line, row)
    assert items(route) == {
        "not_degraded": False,
        "outcome": True,
        "route": True,
        "path": True,
        "no_citation": True,
    }
    assert route["passed"] is False


def test_a_repaired_call_does_not_fail_a_run() -> None:
    entry = make_entry()
    line, row = line_w1()
    line["calls"].insert(1, call("intent", "invalid"))
    line["repaired"] = 1
    assert line["degraded"] == []
    assert check_route(entry, line, row)["passed"] is True


# --- test 18: errors ---------------------------------------------------------------------------


@pytest.mark.parametrize("error", ["model_unavailable", "client_timeout", "http_500"])
def test_an_error_fails_every_check_that_applies_with_one_item(error: str) -> None:
    entry = make_entry(expect={"tool": TOOL_LOOKUP})
    line, _ = line_w1()
    line["error"] = error
    failed = {"applies": True, "passed": False, "items": [{"item": "not_error", "ok": False}]}
    answer = answer_check(entry, line, None)
    assert answer == {**failed, "passed_function": False}
    assert check_sources(entry, line) == failed
    assert check_route(entry, line, None) == failed
    assert check_tool(entry, line) == failed
    no_tool = make_entry(sources=[])
    assert check_sources(no_tool, line) == NOT_APPLICABLE
    assert check_tool(no_tool, line) == NOT_APPLICABLE


# --- test 19: what an entry asks of check 3 ----------------------------------------------------


def test_check_3_all_supported_and_the_counts_of_verdicts() -> None:
    entry = make_entry(
        expect={"routes": ["planned"], "searches": 3, "verification": "all_supported"}
    )
    line, row = line_w2()
    assert items(check_route(entry, line, row))["verification"] is True
    line["tasks"][1]["verdict"] = "unsupported"
    assert items(check_route(entry, line, row))["verification"] is False
    counts = make_entry(
        expect={
            "routes": ["planned"],
            "searches": 3,
            "verification": {"supported": 2, "unsupported": 1},
        }
    )
    assert items(check_route(counts, line, row))["verification"] is True
    line["tasks"][2]["verdict"] = "unsupported"
    assert items(check_route(counts, line, row))["verification"] is False
    line["tasks"] = []
    assert items(check_route(entry, line, row))["verification"] is False


def test_check_3_standalone_question() -> None:
    standalone = {"differs": True, "holds": ["child"]}
    entry = make_entry(
        question="And for a child?", expect={"standalone": standalone, "searches": 1}
    )
    line, row = line_w6()
    assert items(check_route(entry, line, row))["standalone"] is True
    row["standalone_question"] = ""
    assert items(check_route(entry, line, row))["standalone"] is False
    row["standalone_question"] = "AND  for a   child?"
    assert items(check_route(entry, line, row))["standalone"] is False
    row["standalone_question"] = "What do I need for a passport?"
    assert items(check_route(entry, line, row))["standalone"] is False
    row["standalone_question"] = "What do I need for a CHILD passport?"
    assert items(check_route(entry, line, row))["standalone"] is True
    same_ok = make_entry(question="Same?", expect={"standalone": {"differs": False, "holds": []}})
    row["standalone_question"] = "Same?"
    assert items(check_route(same_ok, line, row))["standalone"] is True


def test_check_3_no_citation_and_the_invalid_route() -> None:
    entry = make_entry(
        expect={"outcome": "not_enough_evidence", "citations": "none"}, sources=[], facts=[]
    )
    line, row = line_w5()
    assert items(check_route(entry, line, row))["no_citation"] is True
    line["citations"] = [passage_citation(1, "p02")]
    assert items(check_route(entry, line, row))["no_citation"] is False
    invalid = make_entry(
        expect={"outcome": "invalid_request", "routes": ["invalid"], "searches": 0},
        sources=[],
        facts=[{"id": "C2", "kind": "fixed_answer", "reason": "unknown_record"}],
    )
    line, row = line_w0()
    result = check_route(invalid, line, row)
    assert [item["item"] for item in result["items"]] == [
        "not_degraded",
        "outcome",
        "route",
        "path",
        "refused_step",
        "nothing_ran",
    ]
    assert result["passed"] is True
    line["steps"][0]["refusal"] = "blank_question"
    assert items(check_route(invalid, line, row))["refused_step"] is False
    line, row = line_w0()
    line["calls"] = [call("intent")]
    assert items(check_route(invalid, line, row))["nothing_ran"] is False
    line, row = line_w0()
    line["counters"]["tool_calls"] = 1
    assert items(check_route(invalid, line, row))["nothing_ran"] is False
    line, row = line_w0()
    line["steps"][0]["outcome"] = "ok"
    assert items(check_route(invalid, line, row))["refused_step"] is False


# --- test 20: check 4 --------------------------------------------------------------------------


def lookup_entry(**tool_changes: Any) -> dict[str, Any]:
    tool = {**TOOL_LOOKUP, **tool_changes}
    return make_entry(expect={"routes": ["planned"], "searches": 1, "tool": tool})


def check_entry(tool: dict[str, Any] | None = None) -> dict[str, Any]:
    tool = copy.deepcopy(tool or TOOL_CHECK)
    return make_entry(expect={"routes": ["planned"], "searches": 2, "tool": tool})


def test_check_4_passes_on_the_right_lookup_and_the_right_check() -> None:
    line, _ = line_w4()
    result = check_tool(lookup_entry(), line)
    assert result == {
        "applies": True,
        "passed": True,
        "items": [
            {"item": "tool_ran", "ok": True},
            {"item": "result", "ok": True},
            {"item": "marker", "ok": True},
        ],
    }
    line, _ = line_w3()
    assert check_tool(check_entry(), line)["passed"] is True


def test_check_4_a_lookup_with_another_category_or_other_rows_fails_the_result() -> None:
    line, _ = line_w4()
    assert items(check_tool(lookup_entry(category="urgent_passport"), line))["result"] is False
    assert items(check_tool(lookup_entry(rows=[6]), line))["result"] is False
    assert items(check_tool(lookup_entry(rows=[7, 8]), line))["result"] is False
    assert items(check_tool(lookup_entry(rows=[7]), line))["result"] is True


def test_check_4_a_check_with_another_result_fails_and_order_changes_nothing() -> None:
    line, _ = line_w3()
    assert (
        items(check_tool(check_entry({**TOOL_CHECK, "complete": "yes"}), line))["result"] is False
    )
    other_ids = copy.deepcopy(TOOL_CHECK)
    other_ids["missing"][0][0] = "parent_marriage_certificate_x"
    assert items(check_tool(check_entry(other_ids), line))["result"] is False
    other_depends = copy.deepcopy(TOOL_CHECK)
    other_depends["conditional"][0]["depends_on"] = ["another_code"]
    assert items(check_tool(check_entry(other_depends), line))["result"] is False
    fewer = copy.deepcopy(TOOL_CHECK)
    fewer["satisfied"] = fewer["satisfied"][:1]
    assert items(check_tool(check_entry(fewer), line))["result"] is False
    reordered = copy.deepcopy(TOOL_CHECK)
    reordered["satisfied"].reverse()
    reordered["missing"].reverse()
    reordered["missing"][1].reverse()
    assert items(check_tool(check_entry(reordered), line))["result"] is True


def test_check_4_the_marker_and_the_status_are_each_a_reason() -> None:
    line, _ = line_w3()
    line["citations"] = [c for c in line["citations"] if "chunk_id" in c]
    result = check_tool(check_entry(), line)
    assert items(result) == {"tool_ran": True, "result": True, "marker": False}
    assert result["passed"] is False
    line, _ = line_w3()
    line["tasks"][2]["tool"]["status"] = "error"
    assert items(check_tool(check_entry(), line))["tool_ran"] is False
    line, _ = line_w2()
    assert items(check_tool(check_entry(), line)) == {
        "tool_ran": False,
        "result": False,
        "marker": False,
    }


def test_check_4_reads_the_last_task_with_the_expected_operation() -> None:
    line, _ = line_w4()
    first = copy.deepcopy(line["tasks"][0])
    first["task_id"] = "x0"
    first["tool"]["rows"] = [6]
    line["tasks"].insert(0, first)
    assert items(check_tool(lookup_entry(), line))["result"] is True
    assert items(check_tool(lookup_entry(rows=[6]), line))["result"] is False


# --- test 21: the view per node ----------------------------------------------------------------

VIEW_KEYS = (
    "route_chosen",
    "tool_planned",
    "page_retrieved",
    "page_kept",
    "tool_result",
    "page_cited",
)


def test_node_view_is_true_six_times_on_a_check_that_went_right() -> None:
    entry = check_entry()
    entry["sources"] = [["p01", "p05", "p08"]]
    line, _ = line_w3()
    view = node_view(entry, line)
    assert tuple(view) == VIEW_KEYS
    assert view == dict.fromkeys(VIEW_KEYS, True)


def test_node_view_is_null_for_nodes_that_were_not_reached() -> None:
    line, _ = line_w0()
    assert node_view(make_entry(), line) == dict.fromkeys(VIEW_KEYS)
    entry = check_entry()
    entry["sources"] = [["p01"]]
    assert node_view(entry, line) == dict.fromkeys(VIEW_KEYS)


def test_node_view_tells_retrieved_from_kept_and_names_what_went_wrong() -> None:
    entry = make_entry()
    line, _ = line_w1()
    line["retrieved"][0]["kept"] = False
    view = node_view(entry, line)
    assert view["page_retrieved"] is True and view["page_kept"] is False
    assert view["route_chosen"] is True and view["page_cited"] is True
    assert view["tool_planned"] is None and view["tool_result"] is None
    line["retrieved"] = [passage("t1", "p03")]
    assert node_view(entry, line)["page_retrieved"] is False
    line["route"] = "planned"
    assert node_view(entry, line)["route_chosen"] is False
    line["citations"] = []
    assert node_view(entry, line)["page_cited"] is False


def test_node_view_tool_keys_follow_the_plan_and_the_result() -> None:
    entry = check_entry()
    line, _ = line_w3()
    line["tasks"] = [t for t in line["tasks"] if t["op"] == "search"]
    view = node_view(entry, line)
    assert view["tool_planned"] is False and view["tool_result"] is False
    line, _ = line_w3()
    entry = check_entry({**TOOL_CHECK, "complete": "yes"})
    view = node_view(entry, line)
    assert view["tool_planned"] is True and view["tool_result"] is False


def test_node_view_is_null_for_the_page_keys_of_an_entry_without_sources() -> None:
    entry = check_entry()
    entry["sources"] = []
    line, _ = line_w3()
    view = node_view(entry, line)
    assert view["page_retrieved"] is None
    assert view["page_kept"] is None
    assert view["page_cited"] is None
    assert view["route_chosen"] is True and view["tool_result"] is True
