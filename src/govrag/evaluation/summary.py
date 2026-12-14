"""The fixed names of the two summary files and of the package check (plan 07-04, Task 3; D7-20).

Every figure the README cites has a name here, and the figures of a summary file stand under
exactly these names, in this order. The 17 figures of a pass stand under ``pass_1_`` and, directly
after them, under ``pass_4_``. A figure that was not measured is null: the statement of what
was not measured is never dropped (D7-26). Phase 8 fills the README's placeholders from these
objects and copies nothing by hand, and plan 07-06 works every figure out again from the run files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

EVALUATION_NAMES: tuple[str, ...] = (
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

LOAD_NAMES: tuple[str, ...] = (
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

PACKAGE_CHECK_NAMES: tuple[str, ...] = (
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


def build(names: Sequence[str], values: Mapping[str, Any]) -> dict[str, Any]:
    """An object with every name of ``names``, in its order. A name without a value is null: the
    figure was not measured. A value under a name that is not in ``names``, or a name given twice
    in ``names``, is a ``ValueError``."""
    if len(set(names)) != len(names):
        raise ValueError("a name stands twice in the names")
    known = set(names)
    for name in values:
        if name not in known:
            raise ValueError(f"a value stands under an unknown name: {name}")
    return {name: values.get(name) for name in names}
