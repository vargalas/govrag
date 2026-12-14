"""The fixed names of the two summary files and of the package check (plan 07-04, Task 3, test 20).

Default suite. The three tuples are held here as literals, in the order of the plan's context
section "The fixed names": a change of a name or of its place is a change of what the README cites.
"""

from __future__ import annotations

import json

import pytest

from govrag.evaluation.summary import (
    EVALUATION_NAMES,
    LOAD_NAMES,
    PACKAGE_CHECK_NAMES,
    build,
)

EXPECTED_EVALUATION = (
    "route",
    "date",
    "chat_model",
    "chat_provider",
    "chat_precision",
    "embed_model",
    "embed_provider",
    "questions",
    "completed",
    "errors",
    "degraded",
    "repaired_calls",
    "reworded",
    "reruns",
    "passed_function",
    "passed_with_reading",
    "new_questions",
    "new_passed_function",
    "new_passed_with_reading",
    "e14_passed_function",
    "e14_passed_with_reading",
    "answer_applies",
    "answer_passed_function",
    "answer_passed_with_reading",
    "sources_applies",
    "sources_passed",
    "route_applies",
    "route_passed",
    "tool_applies",
    "tool_passed",
    "facts",
    "facts_met_by_function",
    "facts_met_by_reading",
    "facts_not_met",
    "facts_to_read",
    "marks_by",
    "marks_read_by",
    "model_calls",
    "seconds_total",
    "seconds_median",
    "cost_usd",
    "not_measured",
)

EXPECTED_LOAD = (
    "route",
    "date",
    "chat_model",
    "chat_provider",
    "chat_precision",
    "embed_model",
    "embed_provider",
    "queries_per_pass",
    "pass_1_ran",
    "pass_1_queries",
    "pass_1_completed",
    "pass_1_errors",
    "pass_1_degraded",
    "pass_1_repaired_calls",
    "pass_1_p50_s",
    "pass_1_p95_s",
    "pass_1_p99_s",
    "pass_1_min_s",
    "pass_1_mean_s",
    "pass_1_max_s",
    "pass_1_per_hour",
    "pass_1_per_minute",
    "pass_1_running_s",
    "pass_1_stops",
    "pass_1_cost_usd",
    "pass_4_ran",
    "pass_4_queries",
    "pass_4_completed",
    "pass_4_errors",
    "pass_4_degraded",
    "pass_4_repaired_calls",
    "pass_4_p50_s",
    "pass_4_p95_s",
    "pass_4_p99_s",
    "pass_4_min_s",
    "pass_4_mean_s",
    "pass_4_max_s",
    "pass_4_per_hour",
    "pass_4_per_minute",
    "pass_4_running_s",
    "pass_4_stops",
    "pass_4_cost_usd",
    "bottleneck_step",
    "bottleneck_share",
    "model_calls_share",
    "grade_calls_share",
    "synthesise_calls_share",
    "optimisation_1_name",
    "optimisation_1_label",
    "optimisation_1_before",
    "optimisation_1_after",
    "optimisation_1_unit",
    "optimisation_1_source",
    "optimisation_2_name",
    "optimisation_2_label",
    "optimisation_2_threshold",
    "optimisation_2_queries",
    "optimisation_2_mean_before_s",
    "optimisation_2_mean_after_s",
    "optimisation_2_p50_before_s",
    "optimisation_2_p50_after_s",
    "optimisation_2_model_calls_before",
    "optimisation_2_model_calls_after",
    "optimisation_2_outcomes_changed",
    "optimisation_2_cost_usd",
    "cost_usd_total",
    "not_measured",
)

EXPECTED_PACKAGE_CHECK = (
    "route",
    "date",
    "chat_model",
    "embed_model",
    "questions",
    "completed",
    "errors",
    "passed_function",
    "model_calls",
    "seconds_total",
    "seconds_median",
    "seconds_max",
    "prompt_tokens_per_s",
    "written_tokens_per_s",
    "reading_share",
    "writing_share",
    "waiting_share",
    "call_limit_s",
    "required_limit_s",
    "llm_peak_memory_gib",
    "embed_peak_memory_gib",
    "embedding_lowest_cosine",
    "embedding_largest_change",
    "embedding_floor_crossings",
    "not_measured",
)

ALL = (
    ("EVALUATION_NAMES", EVALUATION_NAMES, EXPECTED_EVALUATION, 42),
    ("LOAD_NAMES", LOAD_NAMES, EXPECTED_LOAD, 67),
    ("PACKAGE_CHECK_NAMES", PACKAGE_CHECK_NAMES, EXPECTED_PACKAGE_CHECK, 25),
)


# --- test 20 -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("label", "names", "expected", "count"), ALL)
def test_20_each_tuple_has_its_names_in_the_order_of_the_plan(
    label: str, names: tuple[str, ...], expected: tuple[str, ...], count: int
) -> None:
    assert isinstance(names, tuple) and len(expected) == count, label
    assert names == expected


@pytest.mark.parametrize(("label", "names", "expected", "count"), ALL)
def test_20_no_name_stands_twice_in_a_tuple(
    label: str, names: tuple[str, ...], expected: tuple[str, ...], count: int
) -> None:
    assert len(set(names)) == len(names) == count, label


@pytest.mark.parametrize(("label", "names", "expected", "count"), ALL)
def test_20_every_name_is_plain_lower_case_text(
    label: str, names: tuple[str, ...], expected: tuple[str, ...], count: int
) -> None:
    assert all(name.isascii() and name == name.lower() and " " not in name for name in names)


def test_20_every_pass_1_name_has_its_pass_4_twin_directly_after_the_17() -> None:
    first = [(index, name) for index, name in enumerate(LOAD_NAMES) if name.startswith("pass_1_")]
    assert len(first) == 17
    for index, name in first:
        twin = "pass_4_" + name.removeprefix("pass_1_")
        assert LOAD_NAMES[index + 17] == twin
    assert [n for n in LOAD_NAMES if n.startswith("pass_4_")] == [
        "pass_4_" + n.removeprefix("pass_1_") for _, n in first
    ]


def test_20_build_gives_every_name_in_order_the_value_given_and_null_elsewhere() -> None:
    result = build(LOAD_NAMES, {"route": "development"})
    assert list(result) == list(LOAD_NAMES) and len(result) == 67
    assert result["route"] == "development"
    assert [value for name, value in result.items() if name != "route"] == [None] * 66
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(("label", "names", "expected", "count"), ALL)
def test_20_build_without_values_gives_nothing_measured_for_each_tuple(
    label: str, names: tuple[str, ...], expected: tuple[str, ...], count: int
) -> None:
    result = build(names, {})
    assert list(result) == list(expected) and set(result.values()) == {None}


def test_20_values_keep_their_type_and_the_order_follows_the_names_not_the_values() -> None:
    values = {
        "not_measured": ["server_times"],
        "cost_usd": 0.0123,
        "questions": 50,
        "date": "2026-12-13",
        "route": "package",
        "marks_by": {"function": 40, "reading": 10},
    }
    result = build(EVALUATION_NAMES, values)
    assert list(result) == list(EVALUATION_NAMES)
    assert {name: result[name] for name in values} == values
    assert result["not_measured"] == ["server_times"]
    json.dumps(result, allow_nan=False)


def test_20_a_value_under_an_unknown_name_raises_value_error() -> None:
    with pytest.raises(ValueError):
        build(LOAD_NAMES, {"route": "development", "pass_2_ran": True})
    with pytest.raises(ValueError):
        build(PACKAGE_CHECK_NAMES, {"questions": 3, "seconds_p50": 1.0})
    with pytest.raises(ValueError):
        build(EVALUATION_NAMES, {"optimisation_1_name": "x"})


def test_20_the_same_value_is_known_to_one_tuple_and_not_to_another() -> None:
    assert build(PACKAGE_CHECK_NAMES, {"required_limit_s": 700})["required_limit_s"] == 700
    with pytest.raises(ValueError):
        build(EVALUATION_NAMES, {"required_limit_s": 700})


def test_20_a_name_given_twice_in_the_names_raises_value_error() -> None:
    with pytest.raises(ValueError):
        build(("route", "date", "route"), {})


def test_20_build_does_not_change_the_values_it_is_given() -> None:
    values = {"not_measured": ["traces"], "route": "development"}
    result = build(LOAD_NAMES, values)
    assert values == {"not_measured": ["traces"], "route": "development"}
    assert result["not_measured"] == ["traces"]
