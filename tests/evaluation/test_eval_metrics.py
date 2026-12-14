"""The latency, the throughput and the errors of a pass (plan 07-04, Task 1, tests 1 to 9).

Default suite. The lines are plain dicts built by ``load_lines``; nothing is sent anywhere.
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any

import pytest
from load_lines import call, fifty, line

from govrag.evaluation.metrics import (
    call_errors_by_type,
    completed,
    cost_of,
    counted,
    degraded_ids,
    errors_by_kind,
    first_of_segment,
    latency,
    medians,
    nearest_rank,
    pass_summary,
    repaired_calls,
    replied,
    running_seconds,
    shape,
    throughput,
)

LATENCY_KEYS = ("n", "method", "min_s", "mean_s", "max_s", "p50_s", "p95_s", "p99_s")
SUMMARY_KEYS = (
    "queries",
    "completed",
    "errors",
    "errors_by_kind",
    "call_errors_by_type",
    "degraded",
    "repaired_calls",
    "latency",
    "latency_without_degraded",
    "medians",
    "throughput",
    "after_resume",
    "cost_usd",
)


def shuffled(values: list[float], seed: int = 3) -> list[float]:
    copy_of = list(values)
    random.Random(seed).shuffle(copy_of)
    return copy_of


# --- test 1 ------------------------------------------------------------------------------------


def test_1_the_nearest_rank_of_fifty_values_is_the_25th_the_48th_and_the_50th() -> None:
    values = shuffled([float(n) for n in range(1, 51)])
    before = list(values)
    assert nearest_rank(values, 50) == 25
    assert nearest_rank(values, 95) == 48
    assert nearest_rank(values, 99) == 50
    assert nearest_rank(values, 100) == 50
    assert values == before


def test_1_one_value_is_every_percentile_and_twenty_values_give_the_10th_19th_and_20th() -> None:
    for p in (1, 50, 95, 99, 100):
        assert nearest_rank([7.5], p) == 7.5
    values = shuffled([float(n) for n in range(1, 21)])
    assert nearest_rank(values, 50) == 10
    assert nearest_rank(values, 95) == 19
    assert nearest_rank(values, 99) == 20


def test_1_the_rounding_guard_keeps_a_whole_position_whole() -> None:
    values = [float(n) for n in range(1, 101)]
    for p in range(1, 101):
        assert nearest_rank(values, p) == p
    # 0.07 * 100 is 7.000000000000001: without the guard the rank would move from 7 to 8
    assert 0.07 * 100 > 7
    assert nearest_rank(values, 0.07 * 100) == 7


@pytest.mark.parametrize(("values", "p"), [([], 50), ([1.0], 0), ([1.0], 101), ([1.0], -5)])
def test_1_no_values_and_a_percentile_outside_the_range_raise(
    values: list[float], p: float
) -> None:
    with pytest.raises(ValueError):
        nearest_rank(values, p)


# --- test 2 ------------------------------------------------------------------------------------


def test_2_the_latency_of_fifty_lines() -> None:
    result = latency(fifty())
    assert tuple(result) == LATENCY_KEYS
    assert result == {
        "n": 50,
        "method": "nearest-rank",
        "min_s": 1,
        "mean_s": 25.5,
        "max_s": 50,
        "p50_s": 25,
        "p95_s": 48,
        "p99_s": 50,
    }


def test_2_errors_stand_in_no_figure_and_n_is_the_number_of_completed_lines() -> None:
    lines = fifty()
    seconds = {item["id"]: item["seconds"] for item in lines}
    for number, kind in ((3, "client_timeout"), (9, "http_500"), (20, "model_unavailable")):
        lines[number]["error"] = kind
        lines[number]["seconds"] = 9999.0
    result = latency(lines)
    assert result["n"] == 47
    assert result["max_s"] < 9999
    kept = sorted(seconds[item["id"]] for item in lines if item["error"] is None)
    assert result["min_s"] == kept[0] and result["max_s"] == kept[-1]
    assert (
        result["p50_s"] == kept[23] and result["p95_s"] == kept[44] and result["p99_s"] == kept[46]
    )
    assert result["mean_s"] == pytest.approx(sum(kept) / 47)


def test_2_without_a_completed_line_n_is_0_and_the_seven_figures_are_null() -> None:
    empty = {"n": 0, "method": "nearest-rank", **dict.fromkeys(LATENCY_KEYS[2:])}
    assert latency([]) == empty
    assert latency([line("L01", start_s=0, seconds=5, error="connection", route=None)]) == empty


def test_2_a_figure_is_not_rounded() -> None:
    lines = [line(f"L{n}", start_s=0, seconds=s) for n, s in enumerate((1.1, 2.2, 4.4), start=1)]
    mean = latency(lines)["mean_s"]
    assert mean == pytest.approx(7.7 / 3, rel=1e-12)
    assert mean != round(mean, 3) and mean != round(mean, 9)


# --- test 3 ------------------------------------------------------------------------------------


def test_3_the_later_line_of_an_id_counts_and_the_ids_keep_the_order_of_their_first_lines() -> None:
    lines = [
        line("E01", start_s=0, seconds=1),
        line("E02", start_s=1, seconds=2, error="client_timeout"),
        line("E03", start_s=3, seconds=3),
        line("E02", start_s=6, seconds=4, attempt=2),
    ]
    result = counted(lines)
    assert [item["id"] for item in result] == ["E01", "E02", "E03"]
    assert result[1] is lines[3] and result[1]["attempt"] == 2
    assert [item["id"] for item in completed(lines)] == ["E01", "E02", "E03"]
    assert [item["id"] for item in completed(lines[:3])] == ["E01", "E03"]
    assert counted([]) == [] and completed([]) == []


# --- test 4 ------------------------------------------------------------------------------------


def test_4_each_type_has_its_n_and_its_nearest_rank_median() -> None:
    lines = [
        line("L01", start_s=0, seconds=10),
        line("L02", start_s=10, seconds=30),
        line("L03", start_s=40, seconds=20),
        line("L04", start_s=60, seconds=100),
        line("L05", start_s=160, seconds=5, error="http_503"),
        line("L06", start_s=165, seconds=7, error="client_timeout"),
    ]
    groups = {"L01": "simple", "L02": "simple", "L03": "simple", "L04": "check", "L05": "check"}
    groups["L07"] = "invalid"
    result = medians(lines, groups)
    assert result == {
        "simple": {"n": 3, "median_s": 20},
        "check": {"n": 1, "median_s": 100},
        "invalid": {"n": 0, "median_s": None},
    }
    assert list(result) == ["simple", "check", "invalid"]


def test_4_a_line_with_no_group_is_left_out_and_two_lines_give_the_lower_of_the_two() -> None:
    lines = [line("L01", start_s=0, seconds=10), line("L02", start_s=10, seconds=40)]
    assert medians(lines, {"L01": "simple", "L02": "simple"})["simple"]["median_s"] == 10
    assert medians(lines, {"L01": "simple"}) == {"simple": {"n": 1, "median_s": 10}}
    assert medians(lines, {}) == {}


# --- test 5 ------------------------------------------------------------------------------------


def test_5_the_shape_is_what_the_record_shows() -> None:
    def make(**changes: Any) -> dict[str, Any]:
        return line("L01", start_s=0, seconds=1, **changes)

    assert shape(make(route="invalid")) == "invalid"
    assert shape(make(route="simple")) == "simple"
    assert shape(make(route="planned", ops=("retrieve", "retrieve"))) == "planned"
    assert shape(make(route="planned", ops=("lookup_department", "retrieve"))) == (
        "planned+lookup_department"
    )
    assert shape(make(route="planned", ops=("retrieve", "check_required_documents"))) == (
        "planned+check_required_documents"
    )
    assert shape(make(route=None, error="client_timeout")) == "none"
    assert shape(make(route="simple", ops=("check_required_documents",))) == "simple"


# --- test 6 ------------------------------------------------------------------------------------


def test_6_one_segment_runs_until_its_last_response() -> None:
    lines = [
        line("L01", start_s=0, seconds=10),
        line("L02", start_s=10, seconds=20),
        line("L03", start_s=30, seconds=5),
    ]
    assert running_seconds(lines) == 35
    result = throughput(lines)
    assert result["completed"] == 3 and result["running_s"] == 35 and result["segments"] == 1
    assert result["per_hour"] == pytest.approx(3 / 35 * 3600)
    assert result["per_minute"] == pytest.approx(3 / 35 * 60)
    assert tuple(result) == ("completed", "running_s", "per_hour", "per_minute", "segments")


def test_6_the_time_between_a_stop_and_its_resume_is_left_out() -> None:
    lines = [
        line("L01", start_s=0, seconds=10),
        line("L02", start_s=10, seconds=20),
        line("L03", start_s=30, seconds=5),
        line("L04", segment=2, start_s=0, seconds=15),
        line("L05", segment=2, start_s=15, seconds=25),
    ]
    assert running_seconds(lines) == 75
    result = throughput(lines)
    assert result["completed"] == 5 and result["segments"] == 2 and result["running_s"] == 75
    assert result["per_hour"] == pytest.approx(5 / 75 * 3600)


def test_6_an_errors_line_adds_to_the_running_time_and_not_to_the_completed_queries() -> None:
    lines = [
        line("L01", start_s=0, seconds=10),
        line("L02", start_s=10, seconds=90, error="client_timeout", route=None),
    ]
    result = throughput(lines)
    assert result["completed"] == 1 and result["running_s"] == 100
    assert result["per_hour"] == pytest.approx(36)


def test_6_four_at_once_run_as_long_as_the_slowest() -> None:
    lines = [line(f"L0{n}", start_s=0, seconds=100 * n) for n in range(1, 5)]
    assert running_seconds(lines) == 400
    assert throughput(lines)["per_hour"] == pytest.approx(4 / 400 * 3600)


def test_6_an_earlier_attempt_was_running_too() -> None:
    lines = [
        line("E02", start_s=0, seconds=500, error="client_timeout", route=None),
        line("E02", start_s=500, seconds=20, attempt=2),
    ]
    assert running_seconds(lines) == 520
    assert throughput(lines)["completed"] == 1


def test_6_no_lines_give_a_running_time_of_0_and_null_rates() -> None:
    assert running_seconds([]) == 0
    assert throughput([]) == {
        "completed": 0,
        "running_s": 0,
        "per_hour": None,
        "per_minute": None,
        "segments": 0,
    }


# --- test 7 ------------------------------------------------------------------------------------


def test_7_a_call_that_failed_stands_by_its_error_type_also_in_a_completed_run() -> None:
    lines = [
        line("L01", start_s=0, seconds=5, error_types=["RateLimitError"]),
        line("L02", start_s=5, seconds=5, error="http_500", error_types=["RateLimitError"]),
        line("L03", start_s=10, seconds=5, error="client_timeout", error_types=["APITimeoutError"]),
        line("L04", start_s=15, seconds=5, error_types=[]),
        line("L05", start_s=20, seconds=5, error="connection", error_types=["RateLimitError"]),
        line("L05", start_s=25, seconds=5, attempt=2),
    ]
    assert call_errors_by_type(lines) == {"RateLimitError": 2, "APITimeoutError": 1}
    assert errors_by_kind(lines) == {"http_500": 1, "client_timeout": 1}
    assert errors_by_kind([]) == {} and call_errors_by_type([]) == {}


def test_7_the_cost_is_summed_over_every_line_an_earlier_attempt_included() -> None:
    first = [call("intent", cost_usd=0.001), call("grade", cost_usd=0.002), call("grade")]
    lines = [
        line("L01", start_s=0, seconds=5, cost_usd=0.003, calls=first),
        line("L02", start_s=5, seconds=5, error="client_timeout", route=None, cost_usd=0.002),
        line("L02", start_s=10, seconds=5, attempt=2, cost_usd=0.004, calls=first[:1]),
        line("L03", start_s=15, seconds=5, cost_usd=None, calls=first[2:]),
    ]
    lines[0]["calls_without_cost"] = 1
    lines[3]["calls_without_cost"] = 1
    result = cost_of(lines)
    assert tuple(result) == ("cost_usd", "calls", "calls_without_cost")
    assert result["cost_usd"] == pytest.approx(0.009)
    assert result["calls"] == 5 and result["calls_without_cost"] == 2


def test_7_the_cost_is_null_when_no_line_has_one_as_on_the_packages_route() -> None:
    lines = [line("L01", start_s=0, seconds=5, calls=[call("intent")])]
    assert cost_of(lines) == {"cost_usd": None, "calls": 1, "calls_without_cost": 0}
    assert cost_of([]) == {"cost_usd": None, "calls": 0, "calls_without_cost": 0}


def test_7_who_replied_is_each_pair_once_with_its_calls_in_the_order_of_first_appearance() -> None:
    a = [call("intent", model="m1", provider="p1"), call("grade", model="m1", provider="p1")]
    b = [call("grade", model="m1", provider="p2"), call("intent", model=None, outcome="failed")]
    c = [call("synthesise", model="m2", provider="p1")]
    lines = [
        line("L01", start_s=0, seconds=5, calls=a),
        line("L02", start_s=5, seconds=5, calls=[*b, *c]),
        line("L02", start_s=10, seconds=5, attempt=2, calls=a[:1]),
    ]
    lines[0]["embeddings_reported"] = {
        "pairs": [{"model": "e1", "system_fingerprint": None, "count": 2}],
        "last_provider": "q1",
    }
    lines[1]["embeddings_reported"] = {
        "pairs": [
            {"model": "e1", "system_fingerprint": None, "count": 3},
            {"model": "e1", "system_fingerprint": "fp", "count": 1},
        ],
        "last_provider": "q1",
    }
    lines[2]["embeddings_reported"] = {"pairs": [], "last_provider": "q2"}
    result = replied(lines)
    assert tuple(result) == ("chat", "embeddings", "embedding_providers")
    assert result["chat"] == [
        {"model": "m1", "provider": "p1", "calls": 3},
        {"model": "m1", "provider": "p2", "calls": 1},
        {"model": "m2", "provider": "p1", "calls": 1},
    ]
    assert result["embeddings"] == [
        {"model": "e1", "system_fingerprint": None, "count": 5},
        {"model": "e1", "system_fingerprint": "fp", "count": 1},
    ]
    assert result["embedding_providers"] == ["q1", "q2"]
    assert replied([]) == {"chat": [], "embeddings": [], "embedding_providers": []}


def test_7_the_degraded_runs_the_repaired_calls_and_the_latency_without_the_degraded() -> None:
    lines = fifty()
    assert degraded_ids(lines) == [] and repaired_calls(lines) == 0
    assert pass_summary(lines, groups={}, concurrency=1)["latency_without_degraded"] is None
    lines[4]["degraded"] = ["fallback_step"]
    lines[11]["degraded"] = ["failed_call", "limit_reached"]
    lines[11]["repaired"] = 2
    lines[12]["repaired"] = 1
    lines[30]["degraded"] = ["failed_task"]
    lines[30]["error"] = "http_500"
    assert degraded_ids(lines) == [lines[4]["id"], lines[11]["id"]]
    assert repaired_calls(lines) == 3
    summary = pass_summary(lines, groups={}, concurrency=1)
    assert summary["degraded"] == [lines[4]["id"], lines[11]["id"]]
    assert summary["latency"]["n"] == 49
    without = summary["latency_without_degraded"]
    assert without["n"] == 47
    rest = sorted(item["seconds"] for item in completed(lines) if not item["degraded"])
    assert without["max_s"] == rest[-1] and without["p50_s"] == rest[23]


# --- test 8 ------------------------------------------------------------------------------------


def test_8_the_first_queries_after_a_resume_are_the_ones_that_started_first() -> None:
    lines = [line(f"A{n}", start_s=float(n), seconds=3.0) for n in range(3)]
    starts = [5.0, 0.0, 9.0, 2.0, 7.0, 1.0]
    lines += [
        line(f"B{n}", segment=2, start_s=start, seconds=3.0) for n, start in enumerate(starts)
    ]
    assert first_of_segment(lines, 4) == ["B1", "B5", "B3", "B0"]
    assert first_of_segment(lines[:3], 4) == []
    assert first_of_segment(lines, 1) == ["B1"]
    lines += [line(f"C{n}", segment=3, start_s=float(n), seconds=1.0) for n in range(2)]
    assert first_of_segment(lines, 4) == ["B1", "B5", "B3", "B0", "C0", "C1"]
    assert first_of_segment([], 4) == []


# --- test 9 ------------------------------------------------------------------------------------


def test_9_the_summary_of_a_pass_has_its_thirteen_keys_and_json_accepts_it() -> None:
    lines = fifty()
    groups = {item["id"]: "simple" if n % 2 else "check" for n, item in enumerate(lines)}
    lines.append(line("L51", start_s=1275, seconds=3, error="client_timeout", route=None))
    summary = pass_summary(lines, groups=groups, concurrency=4)
    assert tuple(summary) == SUMMARY_KEYS
    json.dumps(summary, allow_nan=False)
    assert summary["queries"] == 51 and summary["completed"] == 50 and summary["errors"] == 1
    assert summary["errors_by_kind"] == {"client_timeout": 1}
    assert summary["latency"]["n"] == 50 and summary["throughput"]["completed"] == 50
    assert summary["after_resume"] == [] and summary["cost_usd"]["cost_usd"] is None
    assert set(summary["medians"]) == {"simple", "check"}


def test_9_nothing_is_changed_in_the_lines_that_the_functions_read() -> None:
    lines = fifty()
    lines[3]["degraded"] = ["failed_call"]
    lines.append(line("L51", segment=2, start_s=0, seconds=3, error="connection", route=None))
    before = copy.deepcopy(lines)
    pass_summary(lines, groups={"L01": "x"}, concurrency=2)
    replied(lines)
    assert lines == before
