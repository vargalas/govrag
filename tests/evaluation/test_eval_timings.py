"""The model calls: P, G, the wait, the spread, the bound and the limit (plan 07-04, Task 2, tests
10 to 14).

Default suite. The rows are built from lines of ``load_lines`` or written out as dicts.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from load_lines import call, line, timing

from govrag.evaluation.timings import (
    MIN_TOKENS_FOR_G,
    bound_s,
    by_step,
    call_rows,
    g_spread,
    lines_without_timings,
    rates,
    required_limit_s,
    split,
)

ROW_KEYS = (
    "id",
    "step",
    "outcome",
    "duration_ms",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "read_ms",
    "write_ms",
    "wait_ms",
)


def row(
    step: str = "grade",
    duration_ms: float = 1000.0,
    *,
    prompt: float | None = 100,
    completion: float | None = 50,
    cached: float | None = 0,
    read_ms: float | None = None,
    write_ms: float | None = None,
) -> dict[str, Any]:
    """A row of ``call_rows`` written out."""
    known = read_ms is not None and write_ms is not None
    wait = max(0.0, duration_ms - read_ms - write_ms) if known else None  # type: ignore[operator]
    return {
        "id": "L01",
        "step": step,
        "outcome": "ok",
        "duration_ms": duration_ms,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "read_ms": read_ms,
        "write_ms": write_ms,
        "wait_ms": wait,
    }


# --- test 10 -----------------------------------------------------------------------------------


def test_10_a_line_with_three_calls_and_three_timings_gives_three_rows_with_their_wait() -> None:
    timings = [
        timing("intent", 5000.0, prompt=200, completion=30, read_ms=3000.0, write_ms=1500.0),
        timing("grade", 2000.0, prompt=100, completion=20, read_ms=1200.0, write_ms=600.0),
        timing("synthesise", 9000.0, prompt=800, completion=300, read_ms=5000.0, write_ms=3500.0),
    ]
    calls = [call("intent"), call("grade", outcome="invalid"), call("synthesise")]
    rows = call_rows([line("L01", start_s=0, seconds=20, calls=calls, timings=timings)])
    assert [tuple(item) for item in rows] == [ROW_KEYS] * 3
    assert [item["id"] for item in rows] == ["L01"] * 3
    assert [item["step"] for item in rows] == ["intent", "grade", "synthesise"]
    assert [item["outcome"] for item in rows] == ["ok", "invalid", "ok"]
    assert [item["wait_ms"] for item in rows] == [500.0, 200.0, 500.0]
    assert rows[0]["read_ms"] == 3000.0 and rows[0]["write_ms"] == 1500.0
    assert (rows[2]["prompt_tokens"], rows[2]["completion_tokens"]) == (800, 300)


def test_10_a_call_without_server_times_has_null_read_write_and_wait() -> None:
    timings = [timing("intent", 4000.0, prompt=100, completion=20, cached=0)]
    rows = call_rows([line("L01", start_s=0, seconds=5, calls=[call("intent")], timings=timings)])
    assert rows[0]["duration_ms"] == 4000.0 and rows[0]["prompt_tokens"] == 100
    assert rows[0]["read_ms"] is None and rows[0]["write_ms"] is None
    assert rows[0]["wait_ms"] is None


def test_10_a_failed_call_has_its_duration_only_and_a_negative_wait_is_0() -> None:
    timings = [timing("grade", 900.0), timing("plan", 1000.0, read_ms=800.0, write_ms=400.0)]
    calls = [call("grade", model=None, outcome="failed"), call("plan")]
    rows = call_rows([line("L01", start_s=0, seconds=5, calls=calls, timings=timings)])
    failed = rows[0]
    assert failed["outcome"] == "failed" and failed["duration_ms"] == 900.0
    assert all(failed[key] is None for key in ROW_KEYS[4:])
    assert rows[1]["wait_ms"] == 0


def test_10_a_line_without_timings_or_with_another_number_gives_no_row_and_is_named() -> None:
    three = [call("intent"), call("grade"), call("synthesise")]
    good = line("L01", start_s=0, seconds=5, calls=three[:1], timings=[timing("intent", 100.0)])
    null = line("L02", start_s=5, seconds=5, calls=three, timings=None)
    short = line("L03", start_s=10, seconds=5, calls=three, timings=[timing("intent", 1.0)] * 2)
    lines = [good, null, short]
    assert len(call_rows(lines)) == 1
    assert lines_without_timings(lines) == ["L02", "L03"]
    assert lines_without_timings([good]) == []
    assert call_rows([]) == [] and lines_without_timings([]) == []


def test_10_only_the_counted_line_of_an_id_gives_rows_and_nothing_is_changed() -> None:
    first = line("E02", start_s=0, seconds=5, calls=[call("intent")], timings=[timing("a", 1.0)])
    later = line(
        "E02",
        start_s=5,
        seconds=5,
        attempt=2,
        calls=[call("intent"), call("grade")],
        timings=[timing("intent", 2.0), timing("grade", 3.0)],
    )
    before = copy.deepcopy([first, later])
    rows = call_rows([first, later])
    assert [item["duration_ms"] for item in rows] == [2.0, 3.0]
    assert [first, later] == before


# --- test 11 -----------------------------------------------------------------------------------


def test_11_p_and_g_are_the_tokens_over_the_server_seconds() -> None:
    rows = [row(prompt=1910, completion=417, read_ms=100_000.0, write_ms=100_000.0)]
    found = rates(rows)
    assert found["calls"] == 1 and found["with_server_times"] == 1
    assert found["P"] == pytest.approx(19.1) and found["G"] == pytest.approx(4.17)
    assert tuple(found) == ("calls", "with_server_times", "P", "G")


def test_11_the_cached_tokens_are_not_read_so_p_falls() -> None:
    rows = [row(prompt=1910, completion=417, cached=200, read_ms=100_000.0, write_ms=100_000.0)]
    assert rates(rows)["P"] == pytest.approx(17.1)
    assert rates(rows)["G"] == pytest.approx(4.17)


def test_11_the_rates_sum_over_the_rows_that_have_both_server_times() -> None:
    rows = [
        row(prompt=1000, completion=100, read_ms=50_000.0, write_ms=25_000.0),
        row(prompt=1000, completion=300, read_ms=50_000.0, write_ms=25_000.0),
        row(prompt=5000, completion=500),
    ]
    found = rates(rows)
    assert found["calls"] == 3 and found["with_server_times"] == 2
    assert found["P"] == pytest.approx(2000 / 100) and found["G"] == pytest.approx(400 / 50)


def test_11_rows_without_server_times_give_null_rates() -> None:
    rows = [row(prompt=100, completion=20), row(prompt=300, completion=40)]
    assert rates(rows) == {"calls": 2, "with_server_times": 0, "P": None, "G": None}
    assert rates([]) == {"calls": 0, "with_server_times": 0, "P": None, "G": None}


# --- test 12 -----------------------------------------------------------------------------------


def test_12_by_step_sums_per_step_in_the_order_of_first_appearance() -> None:
    rows = [
        row("intent", 10_000.0, prompt=200, completion=20, read_ms=6000.0, write_ms=2000.0),
        row("grade", 4000.0, prompt=400, completion=40, read_ms=2000.0, write_ms=1000.0),
        row("grade", 6000.0, prompt=600, completion=60, read_ms=3000.0, write_ms=2000.0),
        row("synthesise", 8000.0),
    ]
    result = by_step(rows)
    assert list(result) == ["intent", "grade", "synthesise"]
    grade = result["grade"]
    assert tuple(grade) == ("calls", "seconds", "read_s", "write_s", "wait_s", "P", "G")
    assert grade["calls"] == 2 and grade["seconds"] == 10.0
    assert (grade["read_s"], grade["write_s"], grade["wait_s"]) == (5.0, 3.0, 2.0)
    assert grade["P"] == pytest.approx(1000 / 5) and grade["G"] == pytest.approx(100 / 3)
    hosted = result["synthesise"]
    assert hosted["seconds"] == 8.0 and hosted["P"] is None and hosted["G"] is None
    assert (hosted["read_s"], hosted["write_s"], hosted["wait_s"]) == (0, 0, 0)


def test_12_the_split_of_400_seconds_into_reading_writing_and_waiting() -> None:
    rows = [
        row(duration_ms=100_000.0, read_ms=40_000.0, write_ms=20_000.0),
        row(duration_ms=300_000.0, read_ms=20_000.0, write_ms=20_000.0),
    ]
    result = split(rows)
    assert tuple(result) == (
        "total_s",
        "read_s",
        "write_s",
        "wait_s",
        "unknown_s",
        "read_share",
        "write_share",
        "wait_share",
        "unknown_share",
    )
    assert result["total_s"] == 400 and result["read_s"] == 60 and result["write_s"] == 40
    assert result["wait_s"] == 300 and result["unknown_s"] == 0
    assert result["read_share"] == pytest.approx(0.15)
    assert result["write_share"] == pytest.approx(0.10)
    assert result["wait_share"] == pytest.approx(0.75)


def test_12_a_call_without_server_times_stands_under_unknown_and_the_shares_add_up_to_1() -> None:
    rows = [
        row(duration_ms=100_000.0, read_ms=40_000.0, write_ms=20_000.0),
        row(duration_ms=100_000.0),
    ]
    result = split(rows)
    assert result["total_s"] == 200 and result["unknown_s"] == 100
    assert result["read_s"] == 40 and result["write_s"] == 20 and result["wait_s"] == 40
    shares = [result[f"{name}_share"] for name in ("read", "write", "wait", "unknown")]
    assert sum(shares) == pytest.approx(1.0)
    assert shares[3] == pytest.approx(0.5)


def test_12_on_the_hosted_route_every_second_is_unknown() -> None:
    result = split([row(duration_ms=2000.0), row(duration_ms=3000.0)])
    assert result["unknown_s"] == 5 and result["unknown_share"] == pytest.approx(1.0)
    assert result["read_s"] == 0 and result["read_share"] == 0
    empty = split([])
    assert empty["total_s"] == 0 and empty["read_share"] is None and empty["unknown_share"] is None


# --- test 13 -----------------------------------------------------------------------------------


def g_row(g: float, completion: int = 100) -> dict[str, Any]:
    write_ms = completion / g * 1000
    return row(completion=completion, read_ms=1000.0, write_ms=write_ms)


def test_13_the_spread_of_g_is_the_larger_side_over_the_median() -> None:
    rows = [g_row(4.0) for _ in range(8)] + [g_row(3.0), g_row(5.0)]
    result = g_spread(rows)
    assert tuple(result) == ("calls", "median", "low", "high", "spread")
    assert result["calls"] == 10
    assert result["median"] == pytest.approx(4.0) and result["low"] == pytest.approx(3.0)
    assert result["high"] == pytest.approx(4.0)
    assert result["spread"] == pytest.approx(0.25)


def test_13_a_call_of_19_written_tokens_is_left_out_and_20_is_kept() -> None:
    assert MIN_TOKENS_FOR_G == 20
    rows = [g_row(4.0)] * 3 + [g_row(1.0, completion=19), g_row(1.0, completion=20)]
    result = g_spread(rows)
    assert result["calls"] == 4
    assert g_spread([g_row(1.0, completion=19)])["calls"] == 0


def test_13_without_a_call_that_counts_the_figures_are_null() -> None:
    nothing = {"calls": 0, "median": None, "low": None, "high": None, "spread": None}
    assert g_spread([]) == nothing
    assert g_spread([row(completion=100)]) == nothing
    assert g_spread([row(completion=5, read_ms=1.0, write_ms=1.0)]) == nothing


# --- test 14 -----------------------------------------------------------------------------------


def test_14_the_bound_and_the_limits_on_the_container_checks_figures() -> None:
    bound = bound_s(context=8192, cap=600, P=19.10, G=4.17)
    assert bound == pytest.approx(541.4, abs=0.1)
    assert required_limit_s(1, bound) == 700
    assert required_limit_s(4, bound) == 2700
    assert isinstance(required_limit_s(4, bound), int)


def test_14_slower_figures_need_a_longer_limit() -> None:
    bound = bound_s(context=8192, cap=600, P=15, G=3.5)
    assert required_limit_s(4, bound) == 3400


def test_14_a_half_of_a_hundred_goes_up() -> None:
    assert required_limit_s(1, 40) == 100
    assert required_limit_s(1, 120) == 200
    assert required_limit_s(2, 100) == 300


@pytest.mark.parametrize(("p", "g"), [(0, 4.17), (19.1, 0), (-1, 4.17), (19.1, -2), (None, 4.17)])
def test_14_a_rate_of_0_or_less_raises(p: Any, g: Any) -> None:
    with pytest.raises(ValueError):
        bound_s(context=8192, cap=600, P=p, G=g)


@pytest.mark.parametrize(("concurrency", "bound"), [(0, 500.0), (-1, 500.0), (1, 0), (1, -5.0)])
def test_14_a_limit_needs_a_concurrency_and_a_bound_over_0(concurrency: int, bound: float) -> None:
    with pytest.raises(ValueError):
        required_limit_s(concurrency, bound)
