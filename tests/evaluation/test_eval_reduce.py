"""The reduction of a run record to a line of ids (plan 07-03, Task 1, tests 1 to 11).

Default suite. The records are the hand-made ones of ``eval_records``: whole records of Phase 5's
form with a sentinel word in every text field. Nothing is sent anywhere and no file is written.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from typing import Any

import pytest
from eval_records import (
    ROWS,
    SENTINELS,
    all_sentinels,
    chunk,
    record_w0,
    record_w1,
    record_w3,
    record_w4,
    record_w5,
)

from govrag.evaluation.reduce import (
    DEGRADED,
    ERROR_OUTCOMES,
    LINE_KEYS,
    answer_row,
    degraded,
    error_kind,
    reduce_record,
    repaired,
    safe_name,
)

SHAPES: dict[str, Callable[[], dict[str, Any]]] = {
    "w0": record_w0,
    "w1": record_w1,
    "w3": record_w3,
    "w4": record_w4,
    "w5": record_w5,
}
TOOL_KEYS = (
    "status",
    "category",
    "rows",
    "complete",
    "satisfied",
    "missing",
    "conditional",
    "sources",
)
TIMING_KEYS = (
    "step",
    "duration_ms",
    "prompt_tokens",
    "completion_tokens",
    "server_prompt_ms",
    "server_predicted_ms",
    "cached_tokens",
)


def reduce(record: Any, **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "question_id": "E01",
        "attempt": 1,
        "segment": 1,
        "start_s": 0.0,
        "seconds": 1.5,
        "http_status": 200,
        "failure": None,
        "rows": ROWS,
    }
    arguments.update(changes)
    return reduce_record(record, **arguments)


def task_of(line: dict[str, Any], task_id: str) -> dict[str, Any]:
    return next(task for task in line["tasks"] if task["task_id"] == task_id)


# --- test 1 ------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", list(SHAPES))
def test_1_the_line_has_the_29_keys_in_order_and_no_text_of_the_record(shape: str) -> None:
    record = SHAPES[shape]()
    line = reduce(record)
    assert len(LINE_KEYS) == 29
    assert tuple(line) == LINE_KEYS
    dumped = json.dumps(line, ensure_ascii=False, allow_nan=False)
    for word in all_sentinels():
        assert word not in dumped


def test_1_the_sentinels_stand_in_the_records_so_the_check_has_something_to_find() -> None:
    dumped = " ".join(json.dumps(make()) for make in SHAPES.values())
    for word in SENTINELS.values():
        if word != SENTINELS["tool_error"]:
            assert word in dumped, word
    for row in ROWS[6:7]:
        assert row["office"] in json.dumps(record_w4())


def test_1_the_fixtures_hold_no_key_that_phase_5_does_not_know() -> None:
    from govrag.agent.runrecord import RECORD_KEYS

    for make in SHAPES.values():
        assert set(make()) <= set(RECORD_KEYS)
        assert list(make()) == [key for key in RECORD_KEYS if key in make()]


def test_1_the_reduction_changes_nothing_of_the_record_and_shares_nothing_with_it() -> None:
    record = record_w3()
    before = copy.deepcopy(record)
    line = reduce(record)
    assert record == before
    line["tasks"][0]["chunk_ids"].append("changed")
    line["calls"][0]["model"] = "changed"
    line["embeddings_reported"]["pairs"][0]["count"] = 99
    assert record == before


# --- test 2 ------------------------------------------------------------------------------------

EXTRA = "zzextrakey"


def _add(path: Callable[[dict[str, Any]], dict[str, Any]]) -> Callable[[dict[str, Any]], None]:
    def put(record: dict[str, Any]) -> None:
        path(record)[EXTRA] = "zzextravalue"

    return put


PLACES: dict[str, Callable[[dict[str, Any]], None]] = {
    "record": _add(lambda r: r),
    "step": _add(lambda r: r["steps"][0]),
    "step_detail": _add(lambda r: r["steps"][0]["detail"]),
    "call": _add(lambda r: r["calls"][0]),
    "task": _add(lambda r: r["tasks"][0]),
    "retrieval": _add(lambda r: r["tasks"][0]["retrieval"]),
    "envelope": _add(lambda r: r["tasks"][2]["tool_result"]),
    "tool_result": _add(lambda r: r["tasks"][2]["tool_result"]["result"]),
    "satisfied_item": _add(lambda r: r["tasks"][2]["tool_result"]["result"]["satisfied"][0]),
    "conditional_item": _add(lambda r: r["tasks"][2]["tool_result"]["result"]["conditional"][0]),
    "citation": _add(lambda r: r["citations"][0]),
    "tool_citation": _add(lambda r: r["citations"][1]),
    "passage": _add(lambda r: r["retrieved"][0]),
    "verification": _add(lambda r: r["verification"]),
    "verification_task": _add(lambda r: r["verification"]["tasks"][0]),
    "embeddings": _add(lambda r: r["embeddings_reported"]),
    "pair": _add(lambda r: r["embeddings_reported"]["pairs"][0]),
    "counters": _add(lambda r: r["counters"]),
    "limits": _add(lambda r: r["limits"]),
    "error": _add(lambda r: r["errors"][0]),
    "plan": _add(lambda r: r["plan"]),
}


@pytest.mark.parametrize("place", list(PLACES))
def test_2_a_key_that_is_added_to_the_record_does_not_reach_the_line(place: str) -> None:
    base = record_w3()
    base["errors"] = [{"node": "rag", "error_type": "SomeError"}]
    changed = copy.deepcopy(base)
    PLACES[place](changed)
    line = reduce(changed)
    assert line == reduce(base)
    dumped = json.dumps(line)
    assert EXTRA not in dumped
    assert "zzextravalue" not in dumped


def test_2_a_key_added_to_a_lookup_row_and_to_a_lookup_evidence_entry_does_not_reach_the_line() -> (
    None
):
    base = record_w4()
    changed = copy.deepcopy(base)
    changed["tasks"][0]["tool_result"]["result"]["rows"][0][EXTRA] = "zzextravalue"
    changed["tasks"][0]["tool_result"]["evidence"][0][EXTRA] = "zzextravalue"
    assert reduce(changed) == reduce(base)


# --- test 3 ------------------------------------------------------------------------------------

STEP_KEYS = ("n", "node", "task_id", "duration_ms", "outcome", "refusal")


def test_3_a_refused_step_gives_its_closed_word() -> None:
    line = reduce(record_w0())
    assert [step["refusal"] for step in line["steps"]] == ["unknown_record"]
    assert tuple(line["steps"][0]) == STEP_KEYS
    assert line["nodes"] == ["validate"]


def test_3_the_steps_of_a_run_keep_their_numbers_nodes_tasks_and_milliseconds() -> None:
    record = record_w1()
    line = reduce(record)
    assert line["nodes"] == [step["node"] for step in record["steps"]]
    for step, original in zip(line["steps"], record["steps"], strict=True):
        assert tuple(step) == STEP_KEYS
        assert step["n"] == original["n"]
        assert step["task_id"] == original["task_id"]
        assert step["duration_ms"] == original["duration_ms"]
        assert step["outcome"] == original["outcome"]
        assert step["refusal"] is None


def test_3_a_step_that_is_not_refused_has_no_refusal_whatever_its_detail_says() -> None:
    record = record_w1()
    record["steps"][1]["detail"]["reason"] = "unknown_record"
    assert reduce(record)["steps"][1]["refusal"] is None


@pytest.mark.parametrize(
    "reason",
    ["Not a closed word", "has spaces", "x" * 41, "UPPER", "with-hyphen", "digit1", "", None, 5],
)
def test_3_a_reason_that_is_not_a_closed_word_gives_no_refusal(reason: object) -> None:
    record = record_w0()
    record["steps"][0]["detail"]["reason"] = reason
    assert reduce(record)["steps"][0]["refusal"] is None


@pytest.mark.parametrize("reason", ["a", "a" * 40, "no_kept_passage", "_"])
def test_3_a_closed_word_of_one_to_forty_letters_and_underscores_is_kept(reason: str) -> None:
    record = record_w0()
    record["steps"][0]["detail"]["reason"] = reason
    assert reduce(record)["steps"][0]["refusal"] == reason


# --- test 4 ------------------------------------------------------------------------------------


def test_4_the_tasks_of_a_search_have_their_verdict_retrieval_chunks_and_kept_passages() -> None:
    line = reduce(record_w1())
    task = line["tasks"][0]
    assert tuple(task) == (
        "task_id",
        "op",
        "category",
        "status",
        "attempts",
        "verdict",
        "retrieval",
        "chunk_ids",
        "kept",
        "tool",
    )
    assert task["verdict"] == "supported"
    assert task["retrieval"] == "found"
    assert task["chunk_ids"] == [chunk("p02", 1), chunk("p02", 2)]
    assert task["kept"] == [chunk("p02", 1)]
    assert task["tool"] is None
    assert (task["op"], task["status"], task["attempts"], task["category"]) == (
        "retrieve",
        "done",
        1,
        None,
    )


def test_4_a_search_that_found_nothing_has_the_status_and_no_chunk() -> None:
    task = reduce(record_w5())["tasks"][0]
    assert (task["retrieval"], task["chunk_ids"], task["kept"]) == ("nothing_relevant", [], [])
    assert task["verdict"] == "unsupported"


def test_4_the_lookup_of_w4_has_its_category_its_row_number_and_its_source() -> None:
    line = reduce(record_w4())
    lookup = task_of(line, "t1")
    assert lookup["op"] == "lookup_department"
    assert lookup["category"] == "paper_form_or_application_check"
    assert lookup["kept"] == []
    assert lookup["retrieval"] is None and lookup["chunk_ids"] == []
    assert lookup["tool"] == {
        "status": "ok",
        "category": "paper_form_or_application_check",
        "rows": [7],
        "complete": None,
        "satisfied": None,
        "missing": None,
        "conditional": None,
        "sources": ["p14"],
    }
    assert tuple(lookup["tool"]) == TOOL_KEYS
    assert task_of(line, "t2")["tool"] is None


def test_4_a_lookup_with_several_rows_numbers_each_and_names_its_source_once() -> None:
    record = record_w4()
    certificates = [row for row in ROWS if row["category"] == "certificate_copies"]
    numbers = [number for number, row in enumerate(ROWS, start=1) if row in certificates]
    result = record["tasks"][0]["tool_result"]
    result["result"] = {
        "category": "certificate_copies",
        "rows": [
            {key: row[key] for key in ("office", "how", "source_id", "address")}
            for row in certificates
        ],
    }
    result["evidence"] = [{"source_id": "p12", "address": certificates[0]["address"]}]
    tool = task_of(reduce(record), "t1")["tool"]
    assert tool["rows"] == numbers == [2, 3, 4, 5]
    assert tool["sources"] == ["p12"]


def test_4_a_row_that_carries_its_own_category_is_matched_the_same_way() -> None:
    record = record_w4()
    record["tasks"][0]["tool_result"]["result"]["rows"] = [dict(ROWS[6]), dict(ROWS[0])]
    assert task_of(reduce(record), "t1")["tool"]["rows"] == [7, 1]


def test_4_a_result_row_that_the_table_does_not_hold_gives_the_row_0() -> None:
    record = record_w4()
    row = record["tasks"][0]["tool_result"]["result"]["rows"][0]
    row["office"] = "An office that the table does not hold"
    assert task_of(reduce(record), "t1")["tool"]["rows"] == [0]
    record = record_w4()
    record["tasks"][0]["tool_result"]["result"]["category"] = "certificate_copies"
    assert task_of(reduce(record), "t1")["tool"]["rows"] == [0]


def test_4_the_check_of_w3_has_its_groups_as_type_ids_and_its_sources_through_retrieved() -> None:
    check = task_of(reduce(record_w3()), "t3")
    assert check["op"] == "check_required_documents"
    assert check["kept"] == [] and check["chunk_ids"] == [] and check["retrieval"] is None
    assert check["tool"] == {
        "status": "ok",
        "category": None,
        "rows": None,
        "complete": "no",
        "satisfied": [
            ["child_birth_certificate"],
            ["parent_uk_passport", "parent_uk_birth_certificate"],
        ],
        "missing": [["countersignatory_part"]],
        "conditional": [
            {"any_of": ["parents_marriage_certificate"], "depends_on": ["parents_married"]}
        ],
        "sources": ["p01"],
    }
    assert tuple(check["tool"]) == TOOL_KEYS


def test_4_the_sources_of_a_check_follow_the_order_of_its_evidence() -> None:
    record = record_w3()
    envelope = record["tasks"][2]["tool_result"]
    envelope["evidence"] = [chunk("p03", 4), chunk("p01", 1), chunk("p03", 4)]
    assert task_of(reduce(record), "t3")["tool"]["sources"] == ["p03", "p01"]


def test_4_a_chunk_that_the_run_did_not_retrieve_gives_the_page_of_its_own_id() -> None:
    # The requirements table names chunks that a run need not have retrieved.
    record = record_w3()
    envelope = record["tasks"][2]["tool_result"]
    envelope["evidence"] = [chunk("p03", 4), chunk("p09", 9), "not-a-chunk-id", 7, chunk("p09", 8)]
    assert task_of(reduce(record), "t3")["tool"]["sources"] == ["p03", "p09"]


@pytest.mark.parametrize("task_id", ["t1", "t3"])
def test_4_an_error_envelope_gives_a_tool_with_its_status_and_nothing_else(task_id: str) -> None:
    record = record_w4() if task_id == "t1" else record_w3()
    task = next(item for item in record["tasks"] if item["task_id"] == task_id)
    task["status"] = "failed"
    task["evidence"] = []
    task["tool_result"] = {
        "status": "error",
        "result": None,
        "evidence": [],
        "error": {"description": SENTINELS["tool_error"], "retryable": False},
        "synthetic": True,
    }
    line = reduce(record)
    tool = task_of(line, task_id)["tool"]
    assert tool["status"] == "error"
    assert tuple(tool) == TOOL_KEYS
    assert all(tool[key] in (None, []) for key in TOOL_KEYS if key != "status")
    assert SENTINELS["tool_error"] not in json.dumps(line)


def test_4_a_tool_task_without_an_envelope_has_no_tool() -> None:
    record = record_w3()
    record["tasks"][2]["tool_result"] = None
    assert task_of(reduce(record), "t3")["tool"] is None


def test_4_the_verdicts_are_the_verifications_and_a_missing_verification_gives_not_run() -> None:
    record = record_w3()
    record["verification"]["tasks"][1]["verdict"] = "unsupported"
    line = reduce(record)
    assert [task["verdict"] for task in line["tasks"]] == ["supported", "unsupported", "supported"]
    record["verification"] = None
    assert [task["verdict"] for task in reduce(record)["tasks"]] == ["not_run"] * 3
    record = record_w1()
    record["verification"]["tasks"] = []
    assert reduce(record)["tasks"][0]["verdict"] == "not_run"


def test_4_the_citations_and_passages_keep_ids_and_numbers_only() -> None:
    line = reduce(record_w3())
    assert line["citations"] == [
        {"marker": "[1]", "chunk_id": chunk("p01", 1), "source_id": "p01"},
        {"marker": "[T1]", "task_id": "t3", "tool": "check_required_documents"},
    ]
    first = line["retrieved"][0]
    assert first == {
        "task_id": "t1",
        "chunk_id": chunk("p01", 1),
        "source_id": "p01",
        "similarity": 0.77,
        "rank": 1,
        "kept": True,
    }
    assert [item["kept"] for item in line["retrieved"]] == [True, True, False, True]


# --- test 5 ------------------------------------------------------------------------------------


def _fallback(record: dict[str, Any]) -> None:
    record["steps"][3]["outcome"] = "fallback"


def _failed_call(record: dict[str, Any]) -> None:
    record["calls"][1]["outcome"] = "failed"


def _failed_task(record: dict[str, Any]) -> None:
    record["verification"]["tasks"][0]["verdict"] = "failed"


def _limit(record: dict[str, Any]) -> None:
    record["verification"]["limits_reached"] = ["max_rounds"]


CAUSES = {
    "fallback_step": _fallback,
    "failed_call": _failed_call,
    "failed_task": _failed_task,
    "limit_reached": _limit,
}


def test_5_a_clean_run_is_not_degraded() -> None:
    assert degraded(record_w1()) == []
    assert reduce(record_w1())["degraded"] == []


@pytest.mark.parametrize("word", list(CAUSES))
def test_5_each_cause_gives_its_own_word(word: str) -> None:
    record = record_w1()
    CAUSES[word](record)
    assert degraded(record) == [word]
    assert reduce(record)["degraded"] == [word]


def test_5_all_four_causes_give_the_four_words_in_the_order_of_the_constant() -> None:
    record = record_w1()
    for cause in reversed(list(CAUSES.values())):
        cause(record)
    assert degraded(record) == list(DEGRADED)
    assert DEGRADED == ("fallback_step", "failed_call", "failed_task", "limit_reached")
    assert reduce(record)["degraded"] == list(DEGRADED)


def test_5_a_record_without_a_verification_or_steps_is_not_degraded() -> None:
    record = record_w1()
    record["verification"] = None
    record["steps"] = []
    assert degraded(record) == []


# --- test 6 ------------------------------------------------------------------------------------


def _calls(*pairs: tuple[str, str]) -> dict[str, Any]:
    record = record_w1()
    record["calls"] = [
        {"step": step, "model": "m", "provider": None, "outcome": outcome, "cost_usd": None}
        for step, outcome in pairs
    ]
    return record


@pytest.mark.parametrize(
    ("calls", "count"),
    [
        ((("intent", "ok"), ("grade", "invalid"), ("grade", "ok"), ("synthesise", "ok")), 1),
        ((("grade", "invalid"), ("grade", "invalid")), 0),
        ((("grade", "invalid"), ("synthesise", "ok")), 0),
        ((("grade", "invalid"), ("grade", "invalid"), ("grade", "ok")), 1),
        ((("grade", "invalid"), ("grade", "failed")), 0),
        ((("grade", "invalid"),), 0),
        ((), 0),
        ((("grade", "invalid"), ("grade", "ok"), ("plan", "invalid"), ("plan", "ok")), 2),
    ],
)
def test_6_a_repaired_call_is_an_invalid_one_followed_by_an_ok_one_of_the_same_step(
    calls: tuple[tuple[str, str], ...], count: int
) -> None:
    record = _calls(*calls)
    assert repaired(record) == count
    assert reduce(record)["repaired"] == count


# --- test 7 ------------------------------------------------------------------------------------


def test_7_a_failure_word_wins_over_a_record_and_a_status() -> None:
    record = {"outcome": "model_unavailable"}
    assert error_kind(http_status=None, record=None, failure="client_timeout") == "client_timeout"
    assert error_kind(http_status=200, record=record, failure="bad_body") == "bad_body"
    assert error_kind(http_status=None, record=None, failure="connection") == "connection"


def test_7_the_outcome_of_a_failed_run_is_the_error_whatever_the_status() -> None:
    assert ERROR_OUTCOMES == ("answer_failed", "model_unavailable", "backend_unavailable")
    kind = error_kind(http_status=503, record={"outcome": "model_unavailable"}, failure=None)
    assert kind == "model_unavailable"
    kind = error_kind(http_status=200, record={"outcome": "answer_failed"}, failure=None)
    assert kind == "answer_failed"
    kind = error_kind(http_status=200, record={"outcome": "backend_unavailable"}, failure=None)
    assert kind == "backend_unavailable"


def test_7_a_status_other_than_200_without_a_failed_outcome_is_http_and_the_number() -> None:
    assert error_kind(http_status=500, record=None, failure=None) == "http_500"
    assert error_kind(http_status=409, record=None, failure=None) == "http_409"
    assert error_kind(http_status=422, record={"outcome": "answered"}, failure=None) == "http_422"


def test_7_an_answered_record_with_the_status_200_is_no_error() -> None:
    assert error_kind(http_status=200, record={"outcome": "answered"}, failure=None) is None
    assert error_kind(http_status=200, record={"outcome": "invalid_request"}, failure=None) is None
    assert error_kind(http_status=200, record=None, failure=None) is None
    assert error_kind(http_status=None, record=None, failure=None) is None


def test_7_the_line_holds_the_error_kind() -> None:
    assert reduce(record_w1())["error"] is None
    record = record_w1()
    record["outcome"] = "model_unavailable"
    assert reduce(record, http_status=503)["error"] == "model_unavailable"
    assert reduce(None, http_status=500)["error"] == "http_500"
    assert reduce(record_w1(), failure="bad_body")["error"] == "bad_body"


# --- test 8 ------------------------------------------------------------------------------------


def test_8_no_record_gives_a_line_of_nulls_empty_lists_and_the_given_numbers() -> None:
    line = reduce_record(
        None,
        question_id="L07",
        attempt=2,
        segment=3,
        start_s=12.34567,
        seconds=1800.0004,
        http_status=None,
        failure="client_timeout",
        rows=ROWS,
    )
    assert tuple(line) == LINE_KEYS
    assert (line["id"], line["attempt"], line["segment"]) == ("L07", 2, 3)
    assert (line["start_s"], line["seconds"]) == (12.346, 1800.0)
    assert line["http_status"] is None
    assert line["error"] == "client_timeout"
    for key in (
        "run_id",
        "trace_id",
        "outcome",
        "route",
        "cost_usd",
        "calls_without_cost",
        "call_timings",
        "simulated_runtime",
    ):
        assert line[key] is None, key
    for key in (
        "nodes",
        "steps",
        "calls",
        "limits_reached",
        "error_types",
        "tasks",
        "citations",
        "retrieved",
        "degraded",
    ):
        assert line[key] == [], key
    assert line["counters"] == {} and line["limits"] == {}
    assert line["stand_in"] is False
    assert line["repaired"] == 0
    assert line["embeddings_reported"] == {"pairs": [], "last_provider": None}
    json.dumps(line, allow_nan=False)


def test_8_a_body_that_is_not_a_record_is_taken_for_no_record() -> None:
    assert reduce(["not", "a", "record"], http_status=200, failure="bad_body") == reduce(
        None, http_status=200, failure="bad_body"
    )


# --- test 9 ------------------------------------------------------------------------------------


def _timing(step: str) -> dict[str, Any]:
    return {
        "step": step,
        "duration_ms": 1500.5,
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "server_prompt_ms": 800.0,
        "server_predicted_ms": 600.0,
        "cached_tokens": 0,
    }


def test_9_a_record_with_call_timings_gives_one_entry_each_with_the_seven_keys_only() -> None:
    record = record_w1()
    record["call_timings"] = [_timing("intent"), _timing("grade"), _timing("synthesise")]
    record["call_timings"][0]["zzextra"] = "zzextravalue"
    record["call_timings"][1]["server_prompt_ms"] = None
    record["call_timings"][2]["cached_tokens"] = "many"
    line = reduce(record)
    assert [tuple(entry) for entry in line["call_timings"]] == [TIMING_KEYS] * 3
    assert line["call_timings"][0] == _timing("intent")
    assert line["call_timings"][1]["server_prompt_ms"] is None
    assert line["call_timings"][2]["cached_tokens"] is None
    assert "zzextra" not in json.dumps(line)


def test_9_a_failed_call_has_its_milliseconds_and_nothing_else() -> None:
    record = record_w1()
    record["call_timings"] = [{"step": "grade", "duration_ms": 900.25}]
    entry = reduce(record)["call_timings"][0]
    assert tuple(entry) == TIMING_KEYS
    assert entry["step"] == "grade" and entry["duration_ms"] == 900.25
    assert all(entry[key] is None for key in TIMING_KEYS[2:])


def test_9_a_record_without_the_key_gives_null_and_one_with_none_gives_null() -> None:
    record = record_w1()
    assert "call_timings" not in record
    assert reduce(record)["call_timings"] is None
    record["call_timings"] = None
    assert reduce(record)["call_timings"] is None


def test_9_a_list_of_another_length_than_calls_is_carried_as_it_is() -> None:
    record = record_w1()
    record["call_timings"] = [_timing("intent")]
    assert len(record["calls"]) == 3
    assert len(reduce(record)["call_timings"]) == 1
    record["call_timings"] = []
    assert reduce(record)["call_timings"] == []


def test_9_a_number_that_is_not_finite_becomes_null_so_the_line_can_be_written() -> None:
    record = record_w1()
    record["call_timings"] = [_timing("intent")]
    record["call_timings"][0]["duration_ms"] = math.nan
    record["cost_usd"] = math.inf
    line = reduce(record, seconds=2.0)
    assert line["call_timings"][0]["duration_ms"] is None
    assert line["cost_usd"] is None
    json.dumps(line, allow_nan=False)


# --- test 10 -----------------------------------------------------------------------------------


def test_10_a_model_name_that_is_not_safe_text_becomes_unlisted() -> None:
    record = record_w1()
    record["calls"][0]["model"] = "has a space"
    record["calls"][1]["model"] = "m" * 81
    record["calls"][2]["model"] = "m" * 80
    record["embeddings_reported"]["pairs"][0]["model"] = "embed model"
    record["embeddings_reported"]["last_provider"] = "Host\nA"
    line = reduce(record)
    assert [call["model"] for call in line["calls"]] == ["unlisted", "unlisted", "m" * 80]
    assert line["embeddings_reported"]["pairs"][0]["model"] == "unlisted"
    assert line["embeddings_reported"]["last_provider"] == "unlisted"


def test_10_the_stand_ins_names_stay_as_they_came_and_none_stays_none() -> None:
    record = record_w1()
    record["calls"][0]["model"] = "govrag-dummy"
    record["calls"][1]["model"] = None
    record["calls"][1]["provider"] = None
    record["embeddings_reported"]["pairs"][0]["system_fingerprint"] = "dummy-llm"
    line = reduce(record)
    assert line["calls"][0]["model"] == "govrag-dummy"
    assert line["calls"][1]["model"] is None and line["calls"][1]["provider"] is None
    assert line["embeddings_reported"]["pairs"][0]["system_fingerprint"] == "dummy-llm"
    assert line["embeddings_reported"]["pairs"][0]["model"] == "vendor/hosted-embed"


def test_10_safe_name_by_its_rule() -> None:
    assert safe_name(None) is None
    assert safe_name("vendor/model-1.5:free@x+y") == "vendor/model-1.5:free@x+y"
    assert safe_name("a" * 80) == "a" * 80
    for value in (
        "a" * 81,
        "with space",
        "",
        "tab\tname",
        "new\nline",
        5,
        1.5,
        True,
        ["a"],
        {"a": 1},
    ):
        assert safe_name(value) == "unlisted"


def test_10_the_calls_of_a_line_have_their_five_keys_and_a_cost_that_is_a_number_or_null() -> None:
    record = record_w1()
    record["calls"][2]["cost_usd"] = None
    line = reduce(record)
    assert [tuple(call) for call in line["calls"]] == [
        ("step", "model", "provider", "outcome", "cost_usd")
    ] * 3
    assert [call["cost_usd"] for call in line["calls"]] == [0.0001, 0.0001, None]
    assert line["cost_usd"] == 0.00032 and line["calls_without_cost"] == 0
    assert line["stand_in"] is False


def test_10_the_flag_of_a_stand_in_reaches_the_line() -> None:
    record = record_w1()
    record["stand_in"] = True
    assert reduce(record)["stand_in"] is True


def test_10_the_simulated_runtime_is_the_records_word_through_safe_name_or_null() -> None:
    record = record_w1()
    assert reduce(record)["simulated_runtime"] is None
    record["simulated_runtime"] = "reported"
    assert reduce(record)["simulated_runtime"] == "reported"
    record["simulated_runtime"] = "not a word at all"
    assert reduce(record)["simulated_runtime"] == "unlisted"


def test_10_counters_and_limits_hold_numbers_only_under_the_names_of_the_list() -> None:
    record = record_w3()
    record["counters"]["model_calls"] = "six"
    line = reduce(record)
    assert "model_calls" not in line["counters"]
    assert line["counters"] == {
        "tool_calls": 1,
        "rounds": 3,
        "nothing_relevant": 0,
        "citations_removed": 0,
    }
    assert line["limits"]["max_rounds"] == 8 and len(line["limits"]) == 7


def test_10_the_error_types_the_reached_limits_and_the_rounding_of_the_times() -> None:
    record = record_w1()
    record["errors"] = [
        {"node": "rag", "error_type": "TimeoutError"},
        {"node": "x", "error_type": "bad type"},
    ]
    record["verification"]["limits_reached"] = ["max_rounds", "max_model_calls"]
    line = reduce(record, start_s=1.23456, seconds=9.87654)
    assert line["error_types"] == ["TimeoutError", "unlisted"]
    assert line["limits_reached"] == ["max_rounds", "max_model_calls"]
    assert (line["start_s"], line["seconds"]) == (1.235, 9.877)
    record["verification"] = None
    assert reduce(record)["limits_reached"] == []


# --- test 11 -----------------------------------------------------------------------------------


def test_11_the_answer_row_has_its_seven_keys_and_the_text_of_the_record() -> None:
    record = record_w1()
    row = answer_row(record, question_id="E01", attempt=1)
    assert tuple(row) == (
        "id",
        "attempt",
        "run_id",
        "answer",
        "standalone_question",
        "citations",
        "attribution",
    )
    assert row["id"] == "E01" and row["attempt"] == 1
    assert row["run_id"] == record["run_id"]
    assert row["answer"] == record["answer"]
    assert row["standalone_question"] == record["standalone_question"]
    assert row["citations"] == record["citations"]
    assert row["attribution"] == record["attribution"]
    row["citations"][0]["title"] = "changed"
    assert record["citations"][0]["title"] == SENTINELS["citation_title"]
