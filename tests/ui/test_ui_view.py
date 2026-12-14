"""A run's display (plan 06-06, Task 2; D6-04, D6-07, D6-08, D6-10).

Tests 13 to 27, default suite. The records are the hand-written runs of ``tests/ui_runs.py``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

import pytest

import ui_runs
from govrag.corpus.sources import ATTRIBUTION, LICENCE_URL, is_corpus_address
from govrag.ui.view import (
    KIND_OF_NODE,
    NODE_WORDS,
    OUTCOME_WORDS,
    ROUTE_WORDS,
    RUNTIME_SILENT,
    RUNTIME_STOPPED,
    SIMULATED_NOTE,
    STAND_IN,
    STEP_OUTCOME_WORDS,
    SYNTHETIC,
    Caption,
    Json,
    Link,
    Markdown,
    Notice,
    Section,
    Simulated,
    Table,
    Text,
    answer_blocks,
    answer_markdown,
    attribution_blocks,
    licence_link,
    run_blocks,
    sections,
    simulated_line,
    source_blocks,
    step_blocks,
    step_line,
    summary_line,
    walk,
)
from ui_runs import HOSTILE_PIECES, RECORD_KEYS, SENTINELS, question_of

TITLES = (
    "Steps",
    "Plan and tasks",
    "Retrieved passages",
    "Model calls",
    "Limits",
    "Simulated compliance runtime",
    "Run record",
)
DETAILS = "Details"
SECONDS = re.compile(r" · [0-9]+\.[0-9] s$")


def kinds(blocks: Iterable[object]) -> list[str]:
    return [type(block).__name__ for block in blocks]


def section(record: Mapping[str, Any], title: str) -> Section:
    (found,) = [item for item in sections(record) if item.title == title]
    return found


def tables(blocks: Iterable[object]) -> list[Table]:
    return [block for block in walk(blocks) if isinstance(block, Table)]


# --- test 13: step lines ------------------------------------------------------------------------

W3_LINES = [
    "Request check: the request is valid · 0.0 s",
    "Intent analysis: a plan is needed · 0.8 s",
    "Planning: the tasks are set · 1.6 s",
    "Retrieval: passages retrieved (t1) · 0.4 s",
    "Verification: the evidence is checked (t1) · 1.3 s",
    "Retrieval: passages retrieved (t2) · 0.4 s",
    "Verification: the evidence is checked (t2) · 1.1 s",
    "Tool: document check (t3) · 1.9 s",
    "Verification: the evidence is checked (t3) · 0.0 s",
    "Synthesis: the answer is written · 3.2 s",
]


def test_13_the_step_lines_of_w3_in_order() -> None:
    lines = [step_line(step) for step in ui_runs.w3()["steps"]]
    assert lines == W3_LINES
    assert all(SECONDS.search(line) for line in lines)
    assert lines[1].startswith("Intent analysis: a plan is needed")
    assert "Tool: document check" in lines[7]


@pytest.mark.parametrize(
    ("step", "line"),
    [
        (
            {
                "node": "verify",
                "task_id": "t1",
                "duration_ms": 1300.0,
                "outcome": "fallback",
                "detail": {"fallback": "not_json"},
            },
            "Verification: the evidence is checked, fell back after a failed model call (t1)"
            " · 1.3 s",
        ),
        (
            {
                "node": "verify",
                "task_id": "t2",
                "duration_ms": 0.2,
                "outcome": "refused",
                "detail": {"limit": "max_model_calls"},
            },
            "Verification: refused, the limit max_model_calls was reached (t2) · 0.0 s",
        ),
        (
            {
                "node": "rag",
                "task_id": "t1",
                "duration_ms": 240.0,
                "outcome": "failed",
                "detail": {"error_type": "OperationalError"},
            },
            "Retrieval: failed with OperationalError (t1) · 0.2 s",
        ),
        (
            {
                "node": "execute_task",
                "task_id": "t3",
                "duration_ms": 4.0,
                "outcome": "refused",
                "detail": {"tool": "check_required_documents", "reason": "no_record"},
            },
            "Tool: document check, refused, no record is attached (t3) · 0.0 s",
        ),
        (
            {
                "node": "analyse_intent",
                "duration_ms": 810.0,
                "outcome": "ok",
                "detail": {"route": "simple"},
            },
            "Intent analysis: a simple question · 0.8 s",
        ),
        (
            {
                "node": "execute_task",
                "task_id": "t4",
                "duration_ms": 12.0,
                "outcome": "ok",
                "detail": {"tool": "lookup_department"},
            },
            "Tool: department lookup (t4) · 0.0 s",
        ),
        ({"node": "reflect", "duration_ms": 500.0, "outcome": "ok"}, "reflect: done · 0.5 s"),
        ({"node": "plan", "outcome": "ok"}, "Planning: the tasks are set"),
        ({"node": "plan", "outcome": "ok", "duration_ms": True}, "Planning: the tasks are set"),
        ({"node": "plan", "outcome": "ok", "duration_ms": -5}, "Planning: the tasks are set"),
    ],
)
def test_13_other_outcomes_and_nodes_say_so_in_words(step: dict[str, Any], line: str) -> None:
    assert step_line(step) == line


def test_13_a_refused_request_and_a_failed_answer_say_why() -> None:
    assert step_line(ui_runs.w0()["steps"][0]) == (
        "Request check: the request is not valid, the question is too long · 0.0 s"
    )
    assert step_line(ui_runs.failed("synthesise", "answer_failed")["steps"][-1]) == (
        "Synthesis: no answer was written, fell back after a failed model call · 5.1 s"
    )


def test_13_every_node_and_step_outcome_has_words() -> None:
    nodes = ("validate", "analyse_intent", "plan", "rag", "execute_task", "verify", "synthesise")
    assert tuple(NODE_WORDS) == nodes
    assert tuple(STEP_OUTCOME_WORDS) == ("ok", "fallback", "refused", "failed")
    assert set(KIND_OF_NODE) <= set(nodes)
    assert set(KIND_OF_NODE.values()) == {"route", "retrieve", "tool", "generate"}


# --- test 14: steps and their incidents -----------------------------------------------------------


def test_14_w1_puts_each_incident_under_the_first_step_of_its_kind() -> None:
    record = ui_runs.w1()
    blocks = step_blocks(record["steps"], record["simulated_events"])
    assert kinds(blocks) == [
        "Text",
        "Text",
        "Simulated",
        "Text",
        "Simulated",
        "Text",
        "Text",
        "Simulated",
    ]
    assert [block.body for block in blocks if isinstance(block, Text)] == [
        step_line(step) for step in record["steps"]
    ]


def test_14_w3_puts_retrieve_under_the_first_retrieval_and_tool_under_the_tool() -> None:
    record = ui_runs.w3()
    blocks = list(step_blocks(record["steps"], record["simulated_events"]))
    lines = [getattr(block, "body", None) for block in blocks]
    first = lines.index("Retrieval: passages retrieved (t1) · 0.4 s")
    second = lines.index("Retrieval: passages retrieved (t2) · 0.4 s")
    tool = lines.index("Tool: document check (t3) · 1.9 s")
    retrieve, tool_incident = record["simulated_events"][1], record["simulated_events"][2]
    assert blocks[first + 1] == Simulated(simulated_line(retrieve), SIMULATED_NOTE)
    assert not isinstance(blocks[second + 1], Simulated)
    assert blocks[tool + 1] == Simulated(simulated_line(tool_incident), SIMULATED_NOTE)
    assert sum(isinstance(block, Simulated) for block in blocks) == 4


def test_14_in_the_middle_of_a_stream_and_with_an_incident_of_no_step_shown() -> None:
    record = ui_runs.w1()
    steps, incidents = record["steps"], record["simulated_events"]
    assert kinds(step_blocks(steps[:2], incidents[:1])) == ["Text", "Text", "Simulated"]
    late = step_blocks(steps[:2], incidents)
    assert kinds(late) == ["Text", "Text", "Simulated", "Simulated", "Simulated"]
    assert [block.line for block in late if isinstance(block, Simulated)] == [
        simulated_line(incident) for incident in incidents
    ]
    assert kinds(step_blocks([], incidents[:1])) == ["Simulated"]


# --- test 15: the simulated label -----------------------------------------------------------------


@pytest.mark.parametrize("run", [ui_runs.w1, ui_runs.w3, ui_runs.w5])
def test_15_every_simulated_block_has_the_note_and_the_incidents_fields(run: Any) -> None:
    record = run()
    shown = [block for block in walk(run_blocks(record, "")) if isinstance(block, Simulated)]
    # Once under the step that reported it, in Details, and once in the section of the runtime.
    assert len(shown) == 2 * len(record["simulated_events"]) > 0
    for block, incident in zip(shown, record["simulated_events"] * 2, strict=True):
        assert block.note == SIMULATED_NOTE
        for field in ("step", "scenario", "policy_label", "outcome"):
            assert incident[field] in block.line


# --- test 16: the answer per outcome --------------------------------------------------------------


def test_16_answered_is_the_answers_markdown_alone() -> None:
    record = ui_runs.w1()
    assert answer_blocks(record, question_of(record)) == (
        Markdown(answer_markdown(record["answer"])),
    )


def test_16_partly_answered_names_the_unsupported_tasks_and_the_limits_reached() -> None:
    record = ui_runs.partly()
    blocks = answer_blocks(record, question_of(record))
    assert blocks == (
        Notice("warning", "Partly answered"),
        Text(
            "Not supported: t2 (no supporting evidence), t3 (not run). Limits reached: max_rounds."
        ),
        Markdown(answer_markdown(record["answer"])),
    )


def test_16_not_enough_evidence_and_an_invalid_request() -> None:
    record = ui_runs.w5()
    assert answer_blocks(record, question_of(record)) == (
        Notice("info", "Not enough evidence"),
        Markdown(answer_markdown(ui_runs.FIXED_ANSWER)),
    )
    record = ui_runs.w0()
    blocks = answer_blocks(record, question_of(record))
    assert blocks == (Notice("warning", "Invalid request"), Text(ui_runs.TOO_LONG))
    assert not any(isinstance(block, Markdown) for block in blocks)


@pytest.mark.parametrize(
    ("node", "outcome", "words", "error_type"),
    [
        ("synthesise", "answer_failed", "The answer failed", None),
        ("analyse_intent", "model_unavailable", "The model is unavailable", "APIConnectionError"),
        ("rag", "backend_unavailable", "The database is unavailable", "OperationalError"),
        ("verify", "model_unavailable", "The model is unavailable", "APIConnectionError"),
    ],
)
def test_16_a_failure_is_an_error_notice_and_no_markdown(
    node: str, outcome: str, words: str, error_type: str | None
) -> None:
    record = ui_runs.failed(node, outcome)
    blocks = answer_blocks(record, question_of(record))
    expected = [Notice("error", words)]
    if error_type is not None:
        expected.append(Text(f"Error type: {error_type}"))
    assert list(blocks) == expected


def test_16_all_seven_outcomes_have_words() -> None:
    from govrag.agent.state import OUTCOMES

    assert (
        set(OUTCOME_WORDS)
        == set(OUTCOMES)
        == {
            "answered",
            "partly_answered",
            "not_enough_evidence",
            "invalid_request",
            "answer_failed",
            "model_unavailable",
            "backend_unavailable",
        }
    )
    assert all(re.search("[a-z]", words) for words in OUTCOME_WORDS.values())
    assert tuple(ROUTE_WORDS) == ("simple", "planned", "invalid")


# --- test 17: the rewritten question -------------------------------------------------------------


def test_17_a_rewritten_question_is_shown_and_the_same_words_are_not() -> None:
    record = ui_runs.w6()
    blocks = answer_blocks(record, question_of(record))
    assert blocks[0] == Text("Understood as: How long does it take to renew an adult passport?")
    record = ui_runs.w1()
    assert question_of(record) != record["standalone_question"]
    assert not any(
        isinstance(block, Text) and block.body.startswith("Understood as")
        for block in answer_blocks(record, question_of(record))
    )


# --- test 18: the stand-in banner ----------------------------------------------------------------


def test_18_a_stand_in_answer_carries_the_banner_first() -> None:
    record = ui_runs.stand_in()
    assert answer_blocks(record, question_of(record))[0] == Notice("warning", STAND_IN)
    assert run_blocks(record, question_of(record))[0] == Notice("warning", STAND_IN)
    record = ui_runs.w1()
    assert Notice("warning", STAND_IN) not in answer_blocks(record, question_of(record))


# --- tests 19 to 21: the sources ------------------------------------------------------------------


def test_19_each_cited_passage_and_the_attribution_once_at_the_end() -> None:
    record = ui_runs.w1()
    one, two = record["retrieved"][0], record["retrieved"][1]
    assert source_blocks(record) == (
        Text("[1] Renew or replace your adult passport · Renew · What you need"),
        Link("Open the page on GOV.UK", one["address"]),
        Section("Passage text", (Text(one["text"]),)),
        Text("[2] Get a passport photo · Digital photos · Rules for digital photos"),
        Link("Open the page on GOV.UK", two["address"]),
        Section("Passage text", (Text(two["text"]),)),
        Text(ATTRIBUTION),
        Link("Open Government Licence v3.0", LICENCE_URL),
    )
    assert attribution_blocks() == (Text(ATTRIBUTION), licence_link())


def test_20_a_cited_tool_result_shows_its_input_and_result_as_json() -> None:
    record = ui_runs.w3()
    blocks = list(source_blocks(record))
    at = blocks.index(Text("[T1] Tool: document check"))
    task = record["tasks"][2]
    assert blocks[at + 1] == Caption(SYNTHETIC)
    assert blocks[at + 2] == Section(
        "Input and result", (Json(task["tool_input"]), Json(task["tool_result"]))
    )
    assert blocks[-2:] == [Text(ATTRIBUTION), licence_link()]
    assert sum(block == Text(ATTRIBUTION) for block in blocks) == 1


@pytest.mark.parametrize("run", [ui_runs.w0, ui_runs.w5])
def test_21_a_run_with_no_citation_has_no_source_and_no_attribution(run: Any) -> None:
    assert source_blocks(run()) == ()


# --- test 22: the summary line ----------------------------------------------------------------


def test_22_the_summary_line() -> None:
    record = ui_runs.w3()
    assert summary_line(record, seconds=12.34) == (
        "Route: planned · Outcome: answered · 10 steps · 6 model calls · 1 tool call · "
        "3 rounds · 12.3 s · $0.0021"
    )
    assert summary_line(record) == (
        "Route: planned · Outcome: answered · 10 steps · 6 model calls · 1 tool call · "
        "3 rounds · 10.9 s · $0.0021"
    )
    assert summary_line(ui_runs.w0()) == (
        "Route: invalid · Outcome: invalid request · 1 step · 0 model calls · 0 tool calls · "
        "0 rounds · 0.0 s · $0.0000"
    )
    record = ui_runs.w1()
    record["cost_usd"] = None
    assert summary_line(record, seconds=4.0).endswith(" · 4.0 s · cost not reported")
    assert summary_line(record).startswith("Route: simple · Outcome: answered · 5 steps · ")


# --- test 23: the seven sections ------------------------------------------------------------------


def test_23_seven_folded_sections_in_order() -> None:
    for run in (ui_runs.w0, ui_runs.w1, ui_runs.w3, ui_runs.w5, ui_runs.partly):
        found = sections(run())
        assert tuple(item.title for item in found) == TITLES
        assert all(item.expanded is False for item in found)


def test_23_the_sections_of_w3() -> None:
    record = ui_runs.w3()
    (steps,) = tables(section(record, "Steps").blocks)
    assert len(steps.rows) == 10
    assert [row[1] for row in steps.rows] == [step["node"] for step in record["steps"]]
    plan = section(record, "Plan and tasks").blocks
    assert plan[0] == Caption(SYNTHETIC)
    assert Text("Case: first_adult_passport") in plan
    (tasks,) = tables(plan)
    assert [row[0] for row in tasks.rows] == ["t1", "t2", "t3"]
    passages = section(record, "Retrieved passages").blocks
    (table,) = tables(passages)
    assert len(table.rows) == 5
    kept = table.columns.index("kept")
    assert [row[kept] for row in table.rows] == [p["kept"] for p in record["retrieved"]]
    assert passages[-2:] == attribution_blocks()
    (calls,) = tables(section(record, "Model calls").blocks)
    assert len(calls.rows) == 6
    limits = section(record, "Limits").blocks
    (counters,) = tables(limits)
    assert counters.rows == (
        ("model_calls", 6, 10),
        ("tool_calls", 1, 4),
        ("rounds", 3, 6),
        ("nothing_relevant", 0, None),
        ("citations_removed", 0, None),
    )
    assert Text("No limit was reached") in limits
    assert section(record, "Run record").blocks == (Json(record),)


def test_23_the_passages_of_w5_and_w0_and_the_limits_of_partly() -> None:
    record = ui_runs.w5()
    passages = section(record, "Retrieved passages").blocks
    (table,) = tables(passages)
    kept = table.columns.index("kept")
    assert [row[kept] for row in table.rows] == [False, False, False]
    assert passages[-2:] == attribution_blocks()
    passages = section(ui_runs.w0(), "Retrieved passages").blocks
    assert all(not table.rows for table in tables(passages))
    assert Text(ATTRIBUTION) not in passages
    limits = section(ui_runs.partly(), "Limits").blocks
    assert Text("Limits reached: max_rounds") in limits


def test_23_every_table_cell_is_a_plain_value_and_every_row_is_full() -> None:
    for run in (ui_runs.w0, ui_runs.w1, ui_runs.w3, ui_runs.w5, ui_runs.partly, ui_runs.hostile):
        for table in tables(sections(run())):
            assert all(isinstance(column, str) for column in table.columns)
            for row in table.rows:
                assert len(row) == len(table.columns)
                assert all(isinstance(cell, (str, int, float, bool, type(None))) for cell in row)


# --- test 24: the blocks of a run -----------------------------------------------------------------


def test_24_the_answer_then_one_details_section_that_holds_all_the_rest_in_order() -> None:
    record = ui_runs.w1()
    question = question_of(record)
    details = Section(
        DETAILS,
        (
            *source_blocks(record),
            Text(summary_line(record)),
            *step_blocks(record["steps"], record["simulated_events"]),
            *sections(record),
        ),
    )
    assert run_blocks(record, question) == (*answer_blocks(record, question), details)
    assert details.expanded is False
    inner = run_blocks(record, question, seconds=3.0)[-1].blocks
    assert inner[len(source_blocks(record))] == Text(summary_line(record, seconds=3))


@pytest.mark.parametrize(
    "run",
    [ui_runs.w0, ui_runs.w1, ui_runs.w3, ui_runs.w5, ui_runs.partly, ui_runs.stand_in],
)
def test_24_outside_details_there_are_the_answer_blocks_and_nothing_else(run: Any) -> None:
    record = run()
    question = question_of(record)
    *visible, details = run_blocks(record, question)
    assert tuple(visible) == answer_blocks(record, question)
    assert all(isinstance(block, (Text, Markdown, Notice)) for block in visible)
    assert isinstance(details, Section) and details.title == DETAILS and not details.expanded
    # The sources, the licence line, the summary line, the step lines and the seven sections are
    # in Details, in that order, and in no other place.
    sources = source_blocks(record)
    steps = step_blocks(record["steps"], record["simulated_events"])
    assert details.blocks == (*sources, Text(summary_line(record)), *steps, *sections(record))
    if Text(ATTRIBUTION) in sources:
        assert sources[-2:] == attribution_blocks()
    outside = list(walk(visible))
    lines = {step_line(step) for step in record["steps"]}
    assert Text(summary_line(record)) not in outside
    assert not any(isinstance(block, Text) and block.body in lines for block in outside)
    assert not any(block in outside for block in sources)
    assert not any(
        isinstance(block, (Link, Caption, Json, Table, Section, Simulated)) for block in outside
    )


def test_24_the_runtime_notice_stands_in_details_after_the_summary_line_before_the_steps() -> None:
    record = ui_runs.mock_down()
    *visible, details = run_blocks(record, question_of(record))
    notice = Notice("warning", RUNTIME_SILENT)
    assert notice not in visible
    at = details.blocks.index(Text(summary_line(record)))
    assert details.blocks[at + 1] == notice
    steps = step_blocks(record["steps"], record["simulated_events"])
    assert details.blocks[at + 2 : at + 2 + len(steps)] == steps


# --- test 25: the simulated runtime --------------------------------------------------------------


def runtime(record: Mapping[str, Any]) -> tuple[object, ...]:
    return section(record, "Simulated compliance runtime").blocks


def details_notices(record: Mapping[str, Any]) -> list[Notice]:
    """The notices among the blocks of Details itself, not those inside its seven sections."""
    *_, details = run_blocks(record, "")
    return [block for block in details.blocks if isinstance(block, Notice)]


def test_25_the_runtime_in_section_six_and_in_the_run() -> None:
    assert kinds(runtime(ui_runs.w1())) == ["Simulated"] * 3
    assert details_notices(ui_runs.w1()) == []
    down = ui_runs.mock_down()
    assert runtime(down) == (Notice("warning", RUNTIME_SILENT),)
    assert details_notices(down) == [Notice("warning", RUNTIME_SILENT)]
    stopped = ui_runs.mock_down(stopped=True)
    (incident,) = stopped["simulated_events"]
    assert runtime(stopped) == (
        Notice("warning", RUNTIME_STOPPED),
        Simulated(simulated_line(incident), SIMULATED_NOTE),
    )
    assert details_notices(stopped) == [Notice("warning", RUNTIME_STOPPED)]
    assert runtime(ui_runs.reports_off()) == (Text("Reports to the simulated runtime are off"),)
    assert runtime(ui_runs.w0()) == (Text("Nothing was reported for this run"),)
    assert RUNTIME_SILENT.startswith("Compliance unavailable")
    assert RUNTIME_STOPPED.startswith("Compliance unavailable")


# --- test 26: the hostile run ---------------------------------------------------------------------


def hostile_texts(record: Mapping[str, Any]) -> list[str]:
    """The text fields of the hostile run that a model, the corpus or a service filled."""
    plan, tasks, check = record["plan"], record["tasks"], record["tasks"][2]
    pair = record["embeddings_reported"]["pairs"][0]
    requirement = check["tool_input"]["requirements"][0]
    texts = [
        record["standalone_question"],
        record["answer"],
        plan["case"],
        plan["reason"],
        record["attribution"],
        pair["model"],
        pair["system_fingerprint"],
        record["embeddings_reported"]["last_provider"],
        tasks[0]["category"],
        tasks[0]["retrieval"]["message"],
        tasks[1]["retrieval"]["message"],
        check["tool_input"]["supplied"][0],
        requirement["any_of"][0],
        requirement["depends_on"],
        check["tool_result"]["result"]["satisfied"][0],
        check["tool_result"]["result"]["missing"][0],
    ]
    texts += [task["query"] for task in tasks]
    for passage in record["retrieved"]:
        texts += [passage[key] for key in ("title", "part", "heading", "text")]
    texts += [citation["title"] for citation in record["citations"] if "chunk_id" in citation]
    for call in record["calls"]:
        texts += [call["model"], call["provider"]]
    for incident in record["simulated_events"]:
        texts += [incident[key] for key in ("scenario", "policy_label", "outcome")]
    return texts


def shown_text(block: object) -> str:
    if isinstance(block, Text):
        return block.body
    if isinstance(block, Simulated):
        return block.line
    if isinstance(block, Table):
        return " ".join(str(cell) for row in block.rows for cell in row)
    if isinstance(block, Json):
        return json.dumps(block.value)
    return ""


def test_26_every_text_field_of_the_hostile_run_holds_a_sentinel_and_a_piece() -> None:
    texts = hostile_texts(ui_runs.hostile())
    assert all(isinstance(text, str) for text in texts)
    assert {sentinel for sentinel in SENTINELS if any(sentinel in text for text in texts)} == set(
        SENTINELS
    )
    for text in texts:
        assert any(sentinel in text for sentinel in SENTINELS), text
        assert any(piece in text for piece in HOSTILE_PIECES), text


def test_26_hostile_text_reaches_plain_blocks_only_and_links_are_the_corpus_or_the_licence() -> (
    None
):
    record = ui_runs.hostile()
    blocks = [
        *walk(run_blocks(record, question_of(record))),
        *walk(step_blocks(record["steps"], record["simulated_events"])),
    ]
    assert [block for block in blocks if isinstance(block, Markdown)] == [
        Markdown(answer_markdown(record["answer"]))
    ]
    fixed = [
        *(block.body for block in blocks if isinstance(block, (Caption, Notice))),
        *(block.title for block in blocks if isinstance(block, Section)),
        *(block.label for block in blocks if isinstance(block, Link)),
        *(block.note for block in blocks if isinstance(block, Simulated)),
    ]
    assert fixed
    assert not [text for text in fixed if any(sentinel in text for sentinel in SENTINELS)]
    plain = " ".join(shown_text(block) for block in blocks)
    assert [sentinel for sentinel in SENTINELS if sentinel not in plain] == []
    links = [block for block in blocks if isinstance(block, Link)]
    assert all(is_corpus_address(link.url) or link.url == LICENCE_URL for link in links)
    assert not [link for link in links if link.label == "Open the page on GOV.UK"]
    for address in ui_runs.HOSTILE_ADDRESSES:
        assert not any(isinstance(block, Link) and block.url == address for block in blocks)


# --- test 27: a broken record ---------------------------------------------------------------------

ODD = ["text", "", 7, -1, 1.5, math.nan, math.inf, True, None, [], {}, [1, "a", None], {"a": [1]}]
LISTS = ("steps", "calls", "tasks", "retrieved", "citations", "simulated_events", "call_timings")
MAPPINGS = ("plan", "verification", "counters", "limits", "embeddings_reported")


def draws(record: object) -> None:
    """The record's blocks and step blocks are made, every table cell is a plain value and the
    seven sections are there."""
    steps = record.get("steps") if isinstance(record, Mapping) else record
    incidents = record.get("simulated_events") if isinstance(record, Mapping) else record
    blocks = list(walk(run_blocks(record, "a question"))) + list(step_blocks(steps, incidents))
    for table in tables(blocks):
        for row in table.rows:
            assert len(row) == len(table.columns)
            assert all(isinstance(cell, (str, int, float, bool, type(None))) for cell in row)
    assert tuple(item.title for item in sections(record)) == TITLES
    summary_line(record)


def without(key: str) -> dict[str, Any]:
    record = ui_runs.w1()
    del record[key]
    return record


def test_27_an_empty_record_a_text_of_steps_and_each_key_missing() -> None:
    for record in ({}, {"steps": "text"}, *(without(key) for key in RECORD_KEYS)):
        draws(record)
    for value in ("text", None, 7, [1, 2], [{"node": "plan"}]):
        draws(value)


@pytest.mark.parametrize("key", RECORD_KEYS)
def test_27_each_key_with_a_value_of_another_type(key: str) -> None:
    for value in ODD:
        for run in (ui_runs.w1, ui_runs.w3):
            record = run()
            record[key] = value
            draws(record)


@pytest.mark.parametrize("key", LISTS)
def test_27_odd_entries_and_odd_fields_inside_a_list(key: str) -> None:
    for value in ODD:
        record = ui_runs.w3()
        record[key] = [value, *record[key]]
        draws(record)
    for field in ui_runs.w3()[key][0]:
        for value in ODD:
            record = ui_runs.w3()
            record[key][0][field] = value
            draws(record)


@pytest.mark.parametrize("key", MAPPINGS)
def test_27_odd_fields_inside_a_mapping(key: str) -> None:
    for field in ui_runs.w3()[key]:
        for value in ODD:
            record = ui_runs.w3()
            record[key][field] = value
            draws(record)


def test_27_odd_fields_inside_a_tool_task_and_its_envelope() -> None:
    for value in ODD:
        record = ui_runs.w3()
        record["tasks"][2]["tool_result"]["synthetic"] = value
        record["tasks"][2]["tool_result"]["result"] = value
        record["tasks"][2]["retrieval"] = value
        record["steps"][1]["detail"]["route"] = value
        record["steps"][7]["detail"]["tool"] = value
        record["verification"]["tasks"] = [value]
        record["citations"][3]["tool"] = value
        draws(record)
