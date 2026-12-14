"""The table by step from a stored trace (plan 07-04, Task 3, tests 15 to 19).

Default suite. ``TRACE`` is the hand-made trace of a run of the shape W1, read from the test's own
folder tree; nothing is fetched.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from load_lines import call, line, timing

from govrag.evaluation.traces import (
    INNER,
    NODES,
    STEP_ROWS,
    bottleneck,
    method_check,
    reduce_trace,
    spans_entry,
    step_seconds,
    step_table,
)

TRACE_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "evaluation" / "trace-w1.json"
TRACE = json.loads(TRACE_PATH.read_text(encoding="utf-8"))

STARTED = [
    ("POST /v1/runs", 2000),
    ("agent.run", 1990),
    ("agent.validate", 1),
    ("agent.analyse_intent", 400),
    ("model.call", 395),
    ("agent.rag", 120),
    ("rag.embed_query", 100),
    ("rag.search", 3),
    ("rag.select", 1),
    ("agent.verify", 600),
    ("model.call", 590),
    ("agent.synthesise", 860),
    ("model.call", 850),
]
W1_STEPS = [
    ("validate", 1.0),
    ("analyse_intent", 400.0),
    ("rag", 120.0),
    ("verify", 600.0),
    ("synthesise", 860.0),
]
CHECK_STEPS = [
    ("validate", 2.0),
    ("analyse_intent", 300.0),
    ("plan", 200.0),
    ("execute_task", 1500.0),
    ("verify", 500.0),
    ("synthesise", 900.0),
]


def w1(id_: str, seconds: float = 2.0, *, steps: Any = None) -> dict[str, Any]:
    """A completed line of the shape W1 whose steps match the stored trace, with its timings."""
    return line(
        id_,
        start_s=0,
        seconds=seconds,
        steps=W1_STEPS if steps is None else steps,
        calls=[call("intent"), call("grade"), call("synthesise")],
        timings=[timing("intent", 395.0), timing("grade", 590.0), timing("synthesise", 850.0)],
    )


def check(id_: str, seconds: float = 4.0) -> dict[str, Any]:
    """A completed line of a check of required documents, with its timings."""
    return line(
        id_,
        start_s=0,
        seconds=seconds,
        route="planned",
        ops=("check_required_documents",),
        steps=CHECK_STEPS,
        calls=[call("intent"), call("plan"), call("required_list"), call("synthesise")],
        timings=[
            timing("intent", 280.0),
            timing("plan", 180.0),
            timing("required_list", 1200.0),
            timing("synthesise", 880.0),
        ],
    )


def variant(top: str, inner: str, *, numbers: bool) -> dict[str, Any]:
    """The stored trace under another name of the two levels, and with numbers for the times."""
    batches = copy.deepcopy(TRACE["batches"])
    for batch in batches:
        batch[inner] = batch.pop("scopeSpans")
        for scope in batch[inner]:
            for span in scope["spans"]:
                if numbers:
                    span["startTimeUnixNano"] = int(span["startTimeUnixNano"])
                    span["endTimeUnixNano"] = int(span["endTimeUnixNano"])
    return {top: batches}


# --- test 15 -----------------------------------------------------------------------------------


def test_15_the_constants_name_the_seven_nodes_and_the_three_inner_rows() -> None:
    assert NODES == (
        "validate",
        "analyse_intent",
        "plan",
        "rag",
        "execute_task",
        "verify",
        "synthesise",
    )
    assert INNER == ("rag.embed_query", "rag.search", "rag.select")
    assert STEP_ROWS == (
        "validate",
        "analyse_intent",
        "plan",
        "rag",
        "rag.embed_query",
        "rag.search",
        "rag.select",
        "execute_task",
        "verify",
        "synthesise",
    )


def test_15_the_stored_trace_gives_13_spans_in_the_order_they_started() -> None:
    spans = reduce_trace(TRACE)
    assert [(span["name"], span["ms"]) for span in spans] == STARTED
    assert all(tuple(span) == ("name", "ms") for span in spans)
    assert [span["ms"] for span in spans if span["name"] == "agent.verify"] == [600]


def test_15_the_stored_file_does_not_list_its_spans_in_the_order_they_started() -> None:
    raw = TRACE["batches"][0]["scopeSpans"][0]["spans"]
    starts = [int(span["startTimeUnixNano"]) for span in raw]
    assert len(raw) == 13 and starts != sorted(starts)


@pytest.mark.parametrize("top", ["batches", "resourceSpans"])
@pytest.mark.parametrize("inner", ["scopeSpans", "instrumentationLibrarySpans"])
@pytest.mark.parametrize("numbers", [False, True])
def test_15_the_other_names_of_the_levels_and_numbers_for_the_times_give_the_same_list(
    top: str, inner: str, numbers: bool
) -> None:
    assert reduce_trace(variant(top, inner, numbers=numbers)) == reduce_trace(TRACE)


@pytest.mark.parametrize(
    "document",
    [
        {},
        {"batches": []},
        {"batches": [{}]},
        {"batches": [{"scopeSpans": []}]},
        {"batches": [{"scopeSpans": [{"spans": []}]}]},
        {"batches": [{"scopeSpans": [{}]}]},
        {"resourceSpans": None},
        {"batches": "text"},
        [],
        None,
        "text",
    ],
)
def test_15_a_document_without_spans_gives_an_empty_list(document: Any) -> None:
    assert reduce_trace(document) == []


def test_15_a_span_without_a_name_or_without_both_times_is_left_out() -> None:
    def span(name: Any, start: Any, end: Any) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for key, value in (("name", name), ("startTimeUnixNano", start), ("endTimeUnixNano", end)):
            if value is not None:
                found[key] = value
        return found

    spans = [
        span(None, "1", "2"),
        span("", "1", "2"),
        span(5, "1", "2"),
        span("no_end", "1", None),
        span("no_start", None, "2"),
        span("text", "soon", "5"),
        span("bool", True, 5),
        span("backwards", "9", "2"),
        "not a span",
        None,
        7,
        span("good", "1000000", "3500000"),
    ]
    document = {"batches": [{"scopeSpans": [{"spans": spans}]}]}
    assert reduce_trace(document) == [{"name": "good", "ms": 2.5}]


def test_15_spans_that_started_together_stay_in_the_order_they_were_listed() -> None:
    spans = [{"name": name, "startTimeUnixNano": "50", "endTimeUnixNano": "60"} for name in "cab"]
    spans.append({"name": "first", "startTimeUnixNano": "10", "endTimeUnixNano": "20"})
    found = reduce_trace({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]})
    assert [span["name"] for span in found] == ["first", "c", "a", "b"]


def test_15_every_resource_and_scope_is_read() -> None:
    def scope(name: str, start: int) -> dict[str, Any]:
        item = {"name": name, "startTimeUnixNano": start, "endTimeUnixNano": start + 5_000_000}
        return {"spans": [item]}

    document = {
        "batches": [
            {"scopeSpans": [scope("b", 300), scope("a", 100)]},
            {"instrumentationLibrarySpans": [scope("c", 200)]},
        ]
    }
    found = reduce_trace(document)
    assert [(span["name"], span["ms"]) for span in found] == [("a", 5), ("c", 5), ("b", 5)]


# --- test 16 -----------------------------------------------------------------------------------


def test_16_an_entry_has_the_lines_three_ids_found_and_the_13_spans() -> None:
    item = w1("L01")
    entry = spans_entry(item, TRACE)
    assert tuple(entry) == ("id", "run_id", "trace_id", "found", "spans")
    assert entry["id"] == "L01"
    assert entry["run_id"] == item["run_id"] and entry["trace_id"] == item["trace_id"]
    assert entry["found"] is True
    assert len(entry["spans"]) == 13 and entry["spans"] == reduce_trace(TRACE)


@pytest.mark.parametrize("document", [None, {}, {"batches": []}])
def test_16_without_a_document_or_without_spans_it_is_not_found_and_holds_no_span(
    document: Any,
) -> None:
    entry = spans_entry(w1("L02"), document)
    assert entry["found"] is False and entry["spans"] == []
    assert (entry["id"], tuple(entry)) == ("L02", ("id", "run_id", "trace_id", "found", "spans"))


def test_16_the_entry_holds_no_span_id_and_no_attribute() -> None:
    entry = spans_entry(w1("L01"), TRACE)
    dumped = json.dumps(entry)
    assert json.loads(dumped) == entry
    assert all(tuple(span) == ("name", "ms") for span in entry["spans"])
    foreign = set()
    for batch in TRACE["batches"]:
        foreign |= {a["value"]["stringValue"] for a in batch["resource"]["attributes"]}
        for scope in batch["scopeSpans"]:
            for span in scope["spans"]:
                foreign |= {span["traceId"], span["spanId"], span["parentSpanId"]}
                foreign |= {a["value"]["stringValue"] for a in span["attributes"]}
    foreign.discard("")
    assert len(foreign) > 13
    assert [text for text in foreign if f'"{text}"' in dumped] == []
    for word in ("spanId", "parentSpanId", "traceId", "attributes", "resource", "status"):
        assert word not in dumped
    assert "fixture-run-0001" not in dumped and "govrag-api" not in dumped


# --- test 17 -----------------------------------------------------------------------------------


def test_17_with_the_trace_each_row_is_the_sum_of_its_spans() -> None:
    item = w1("L01")
    seconds, source = step_seconds(spans_entry(item, TRACE), item)
    assert source == "trace" and list(seconds) == list(STEP_ROWS)
    assert seconds == {
        "validate": 0.001,
        "analyse_intent": 0.4,
        "plan": 0,
        "rag": 0.12,
        "rag.embed_query": 0.1,
        "rag.search": 0.003,
        "rag.select": 0.001,
        "execute_task": 0,
        "verify": 0.6,
        "synthesise": 0.86,
    }


def test_17_without_an_entry_the_rows_are_the_sums_of_the_steps_by_node() -> None:
    steps = [
        ("validate", 1.0),
        ("analyse_intent", 400.0),
        ("rag", 70.0),
        ("rag", 50.0),
        ("verify", 300.0),
        ("verify", 300.0),
        ("synthesise", 860.0),
    ]
    item = w1("L01", steps=steps)
    seconds, source = step_seconds(None, item)
    assert source == "steps" and list(seconds) == list(STEP_ROWS)
    assert seconds["rag"] == pytest.approx(0.12) and seconds["verify"] == pytest.approx(0.6)
    assert seconds["plan"] == 0 and seconds["execute_task"] == 0
    assert [seconds[row] for row in INNER] == [None, None, None]
    assert seconds["synthesise"] == pytest.approx(0.86)


@pytest.mark.parametrize(
    "entry",
    [
        {"found": False, "spans": []},
        {"found": False, "spans": reduce_trace(TRACE)},
        {"found": True, "spans": []},
        {"found": True, "spans": [{"name": "model.call", "ms": 395.0}]},
    ],
)
def test_17_an_entry_that_was_not_found_or_has_no_node_span_gives_the_steps(
    entry: dict[str, Any],
) -> None:
    item = w1("L01")
    seconds, source = step_seconds(entry, item)
    assert source == "steps" and seconds["verify"] == pytest.approx(0.6)
    assert seconds["rag.search"] is None


def test_17_a_step_without_a_duration_adds_nothing_and_a_node_that_did_not_run_is_0() -> None:
    steps = [("verify", None), ("verify", 100.0), ("unknown_node", 5.0)]
    seconds, source = step_seconds(None, w1("L01", steps=steps))
    assert source == "steps" and seconds["verify"] == pytest.approx(0.1)
    assert sum(value for key, value in seconds.items() if key in NODES) == pytest.approx(0.1)


# --- test 18 -----------------------------------------------------------------------------------


def test_18_the_table_of_three_completed_lines_two_with_the_trace_and_one_without() -> None:
    a, b, c = w1("L01", 2.0), w1("L02", 2.1), check("L03", 4.0)
    failed = line("L04", start_s=0, seconds=99.0, error="client_timeout", route=None)
    failed["steps"] = [{"n": 1, "node": "synthesise", "duration_ms": 90000.0}]
    entries = {
        "L01": spans_entry(a, TRACE),
        "L02": spans_entry(b, TRACE),
        "L04": spans_entry(failed, TRACE),
    }
    table = step_table([a, b, c, failed], entries)
    assert tuple(table) == (
        "rows",
        "total_s",
        "source",
        "client_s",
        "model_calls_s",
        "model_calls_share",
        "tool_s",
        "largest_difference_ms",
    )
    assert [row["step"] for row in table["rows"]] == list(STEP_ROWS)
    assert all(tuple(row) == ("step", "seconds", "share") for row in table["rows"])
    rows = {row["step"]: row for row in table["rows"]}
    assert table["total_s"] == pytest.approx(7.364)
    assert sum(rows[node]["share"] for node in NODES) == pytest.approx(1.0)
    assert rows["validate"]["seconds"] == pytest.approx(0.004)
    assert rows["analyse_intent"]["seconds"] == pytest.approx(1.1)
    assert rows["plan"]["seconds"] == pytest.approx(0.2)
    assert rows["rag"]["seconds"] == pytest.approx(0.24)
    assert rows["execute_task"]["seconds"] == pytest.approx(1.5)
    assert rows["verify"]["seconds"] == pytest.approx(1.7)
    assert rows["synthesise"]["seconds"] == pytest.approx(2.62)
    assert rows["synthesise"]["share"] == pytest.approx(2.62 / 7.364)
    assert table["source"] == {"trace": 2, "steps": 1}
    assert table["client_s"] == pytest.approx(8.1)
    assert table["model_calls_s"] == pytest.approx(6.21)
    assert table["model_calls_share"] == pytest.approx(6.21 / 7.364)
    assert table["tool_s"] == pytest.approx(0.3)
    assert 0 <= table["largest_difference_ms"] < 5
    json.dumps(table, allow_nan=False)


def test_18_the_inner_rows_have_the_share_of_the_same_total_and_are_not_added_to_it() -> None:
    a, b, c = w1("L01"), w1("L02"), check("L03")
    entries = {"L01": spans_entry(a, TRACE), "L02": spans_entry(b, TRACE)}
    rows = {row["step"]: row for row in step_table([a, b, c], entries)["rows"]}
    assert rows["rag.embed_query"]["seconds"] == pytest.approx(0.2)
    assert rows["rag.search"]["seconds"] == pytest.approx(0.006)
    assert rows["rag.select"]["seconds"] == pytest.approx(0.002)
    assert rows["rag.embed_query"]["share"] == pytest.approx(0.2 / 7.364)
    assert sum(rows[node]["share"] for node in NODES) == pytest.approx(1.0)


def test_18_the_bottleneck_names_the_node_with_the_most_seconds_and_its_share() -> None:
    a, b, c = w1("L01"), w1("L02"), check("L03")
    entries = {"L01": spans_entry(a, TRACE), "L02": spans_entry(b, TRACE)}
    found = bottleneck(step_table([a, b, c], entries))
    assert tuple(found) == ("step", "seconds", "share")
    assert found["step"] == "synthesise"
    assert found["seconds"] == pytest.approx(2.62)
    assert found["share"] == pytest.approx(2.62 / 7.364)


def test_18_the_bottleneck_is_a_node_never_an_inner_row_and_a_tie_goes_to_the_earlier_node() -> (
    None
):
    table = {
        "rows": [
            {"step": "validate", "seconds": 1.0, "share": 0.25},
            {"step": "analyse_intent", "seconds": 1.0, "share": 0.25},
            {"step": "rag", "seconds": 2.0, "share": 0.5},
            {"step": "rag.embed_query", "seconds": 9.0, "share": 2.25},
        ]
    }
    assert bottleneck(table) == {"step": "rag", "seconds": 2.0, "share": 0.5}
    tied = {"rows": table["rows"][:2]}
    assert bottleneck(tied)["step"] == "validate"


def test_18_an_error_line_and_an_earlier_attempt_stand_in_no_figure() -> None:
    first = line("E01", start_s=0, seconds=500.0, error="client_timeout", route=None)
    later = w1("E01", 2.0)
    later["attempt"] = 2
    table = step_table([first, later], {})
    assert table["source"] == {"trace": 0, "steps": 1} and table["client_s"] == 2.0
    assert table["total_s"] == pytest.approx(1.981)


def test_18_without_a_trace_the_three_inner_rows_are_null_and_the_difference_is_null() -> None:
    table = step_table([w1("L01"), w1("L02")], {})
    rows = {row["step"]: row for row in table["rows"]}
    assert [rows[name]["seconds"] for name in INNER] == [None, None, None]
    assert [rows[name]["share"] for name in INNER] == [None, None, None]
    assert table["source"] == {"trace": 0, "steps": 2}
    assert table["largest_difference_ms"] is None
    assert rows["verify"]["seconds"] == pytest.approx(1.2)


def test_18_without_timings_the_model_call_figures_and_the_tool_time_are_null() -> None:
    plain = line("L01", start_s=0, seconds=3.0, steps=CHECK_STEPS)
    table = step_table([plain], {})
    assert table["model_calls_s"] is None and table["model_calls_share"] is None
    assert table["tool_s"] is None
    assert table["total_s"] == pytest.approx(3.402)


def test_18_the_tool_time_and_the_model_call_share_are_over_the_lines_that_have_timings() -> None:
    plain = line("L01", start_s=0, seconds=3.0, steps=CHECK_STEPS)
    table = step_table([plain, check("L02")], {})
    assert table["tool_s"] == pytest.approx(0.3)
    assert table["model_calls_s"] == pytest.approx(2.54)
    assert table["model_calls_share"] == pytest.approx(2.54 / 3.402)
    assert table["total_s"] == pytest.approx(2 * 3.402)


def test_18_no_lines_give_rows_with_no_time_and_a_null_bottleneck() -> None:
    table = step_table([], {})
    assert [row["step"] for row in table["rows"]] == list(STEP_ROWS)
    assert table["total_s"] == 0 and table["client_s"] == 0
    assert table["source"] == {"trace": 0, "steps": 0}
    assert all(row["share"] is None for row in table["rows"])
    assert bottleneck(table) == {"step": None, "seconds": None, "share": None}
    assert bottleneck({"rows": []}) == {"step": None, "seconds": None, "share": None}


def test_18_nothing_is_changed_in_the_lines_or_the_entries() -> None:
    lines = [w1("L01"), check("L03")]
    entries = {"L01": spans_entry(lines[0], TRACE)}
    before = copy.deepcopy((lines, entries))
    step_table(lines, entries)
    method_check(entries["L01"], lines[0])
    assert (lines, entries) == before


# --- test 19 -----------------------------------------------------------------------------------


def test_19_the_stored_trace_and_steps_of_the_same_milliseconds_differ_by_less_than_5() -> None:
    item = w1("L01")
    found = method_check(spans_entry(item, TRACE), item)
    assert found is not None and found < 5


def test_19_one_step_40_ms_longer_gives_40() -> None:
    longer = [("verify", 640.0) if node == "verify" else (node, ms) for node, ms in W1_STEPS]
    item = w1("L01", steps=longer)
    assert method_check(spans_entry(item, TRACE), item) == 40


def test_19_the_difference_is_the_largest_of_the_nodes_and_has_no_sign() -> None:
    steps = [
        ("validate", 8.0),
        ("analyse_intent", 380.0),
        ("rag", 120.0),
        ("verify", 600.0),
        ("synthesise", 860.0),
    ]
    item = w1("L01", steps=steps)
    assert method_check(spans_entry(item, TRACE), item) == 20


@pytest.mark.parametrize("document", [None, {}, {"batches": []}])
def test_19_without_a_trace_it_is_null(document: Any) -> None:
    item = w1("L01")
    assert method_check(spans_entry(item, document), item) is None
    assert method_check(None, item) is None
