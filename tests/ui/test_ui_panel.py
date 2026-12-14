"""The side panel, the links and the messages (plan 06-06, Task 3; D6-05, D6-06, D6-11, D6-13).

Tests 28 to 37, default suite. The examples are read from docs/PROBLEM.md, the records from
data/records/, the dashboards' ids from their files and D6-13's sentences from 06-CONTEXT.md. A
10-network address is assembled at run time, so none is written in a file.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from govrag.corpus.sources import load_sources
from govrag.ui.view import (
    ACTIVE_MARKS,
    API_DOWN,
    BUSY,
    EMPTY_STATE,
    ENDED_EARLY,
    EXAMPLES,
    FICTITIOUS,
    OUTCOME_WORDS,
    RUNTIME_SILENT,
    RUNTIME_STOPPED,
    STAND_IN,
    STEP_OUTCOME_WORDS,
    STILL_RUNNING,
    Caption,
    Example,
    Link,
    Notice,
    Table,
    Text,
    dashboard_links,
    error_event_blocks,
    grafana_base,
    readiness_blocks,
    record_blocks,
    record_choices,
    session_cost,
)

ROOT = Path(__file__).resolve().parents[2]
DASHBOARDS = ROOT / "observability" / "grafana" / "dashboards"
FALLBACK = "http://127.0.0.1:13000"


def problem_questions() -> list[str]:
    """The quoted question of each example of the section "Example questions"."""
    text = (ROOT / "docs" / "PROBLEM.md").read_text(encoding="utf-8")
    section = text.split("## Example questions", 1)[1].split("\n## ", 1)[0]
    return re.findall(r'^\*\*[0-9]+\. [^*]+\*\* "([^"]+)"$', section, flags=re.M)


# --- test 28: the examples ------------------------------------------------------------------------


def test_28_the_five_examples_of_the_problem_word_for_word() -> None:
    questions = problem_questions()
    assert len(questions) == 5
    assert [example.number for example in EXAMPLES] == [1, 2, 3, 4, 5]
    assert [example.question for example in EXAMPLES] == questions
    assert [example.record_id for example in EXAMPLES] == [None, None, "R-01", None, None]
    assert all(isinstance(example, Example) for example in EXAMPLES)
    for example in EXAMPLES:
        assert not any(mark in example.question.lower() for mark in ACTIVE_MARKS)


# --- test 29: the record chooser ---------------------------------------------------------------


def test_29_the_three_records_give_their_ids() -> None:
    from govrag.agent.records import load_records

    records = load_records(ROOT / "data" / "records")
    assert record_choices([records[key].as_dict() for key in sorted(records)]) == (
        "R-01",
        "R-02",
        "R-03",
    )


@pytest.mark.parametrize(
    "entry",
    [
        "R-01",
        ["R-01"],
        None,
        {},
        {"label": "no id"},
        {"record_id": "R-1"},
        {"record_id": "R-001"},
        {"record_id": "r-01"},
        {"record_id": "R-01\n"},
        {"record_id": "R-0١"},
        {"record_id": 1},
        {"record_id": None},
    ],
)
def test_29_entries_without_a_good_id_are_left_out(entry: object) -> None:
    assert record_choices([entry, {"record_id": "R-02"}]) == ("R-02",)


@pytest.mark.parametrize("records", [[], (), "R-01", None, {"record_id": "R-01"}, 7])
def test_29_no_list_or_an_empty_one_gives_no_choice(records: object) -> None:
    assert record_choices(records) == ()


def test_29_each_id_is_offered_once_in_its_order() -> None:
    entries = [{"record_id": "R-03"}, {"record_id": "R-01"}, {"record_id": "R-03"}]
    assert record_choices(entries) == ("R-03", "R-01")


# --- test 30: a record's fields ------------------------------------------------------------------


def test_30_the_fields_of_r01_under_the_fictitious_label() -> None:
    from govrag.agent.records import load_records

    record = load_records(ROOT / "data" / "records")["R-01"].as_dict()
    blocks = record_blocks(record)
    assert blocks[0] == Caption(FICTITIOUS)
    (table,) = [block for block in blocks if isinstance(block, Table)]
    cells = [cell for row in table.rows for cell in row]
    for value in (
        record["label"],
        "first_adult_passport",
        "paper",
        "uk",
        "1990-05-14",
        "birth_or_adoption_certificate, printed_photos",
    ):
        assert value in cells
    assert all(isinstance(cell, (str, type(None))) for cell in cells)


def test_30_hostile_fields_stay_out_of_the_caption_and_odd_values_draw() -> None:
    hostile = "zqrecordxv <script>alert(1)</script> https://evil.example/x"
    record = {
        "record_id": "R-09",
        "label": hostile,
        "case": hostile,
        "route": hostile,
        "born_in": hostile,
        "date_of_birth": hostile,
        "documents": [hostile, 7],
    }
    blocks = record_blocks(record)
    assert [block.body for block in blocks if isinstance(block, Caption)] == [FICTITIOUS]
    assert not [block for block in blocks if isinstance(block, (Notice, Link))]
    assert record_blocks("R-01") == ()
    assert record_blocks(None) == ()
    for value in (None, 7, [], {}, ["a", None]):
        assert record_blocks({key: value for key in record})[0] == Caption(FICTITIOUS)


# --- test 31: the base address of Grafana ---------------------------------------------------------


def test_31_an_override_wins_whatever_the_header_says() -> None:
    for header in ("127.0.0.1:8501", "localhost:8501", "evil.example", None, ""):
        assert grafana_base(header, "http://127.0.0.1:3999") == "http://127.0.0.1:3999"


def test_31_the_pages_own_host_with_the_port_13000() -> None:
    assert grafana_base("127.0.0.1:8501", None) == "http://127.0.0.1:13000"
    assert grafana_base("127.0.0.1", None) == "http://127.0.0.1:13000"
    assert grafana_base("localhost:8501", None) == "http://localhost:13000"
    assert grafana_base("LocalHost:8501", "") == "http://localhost:13000"
    vpn = ".".join(str(part) for part in (10, 0, 0, 2))
    assert grafana_base(f"{vpn}:8501", None) == f"http://{vpn}:13000"


@pytest.mark.parametrize(
    "header",
    [
        "evil.example:8501",
        "evil.example",
        "a@127.0.0.1:8501",
        "127.0.0.1/x:8501",
        "127.0.0.1 :8501",
        "127.0.0.1:8501 ",
        "999.1.1.1:8501",
        "127.0.0.1:",
        "127.0.0.1:123456",
        "127.0.0.1:85a1",
        "1.2.3:8501",
        "[::1]:8501",
        "::1",
        "",
        None,
        7,
    ],
)
def test_31_anything_else_gives_the_loopback_address(header: object) -> None:
    assert grafana_base(header, None) == FALLBACK


# --- test 32: the dashboard links -----------------------------------------------------------------


def test_32_three_links_to_the_three_dashboards() -> None:
    uids = {
        name: json.loads((DASHBOARDS / f"{name}.json").read_text(encoding="utf-8"))["uid"]
        for name in ("rag-logs", "rag-telemetry", "doctoral-mock")
    }
    base = "http://127.0.0.1:13000"
    assert dashboard_links(base) == (
        Link("Logs", f"{base}/d/{uids['rag-logs']}"),
        Link("Telemetry", f"{base}/d/{uids['rag-telemetry']}"),
        Link("Simulated incidents", f"{base}/d/{uids['doctoral-mock']}"),
    )
    assert dashboard_links(base + "/") == dashboard_links(base)


# --- test 33: the session's cost ------------------------------------------------------------------


def test_33_the_sessions_cost() -> None:
    assert session_cost([]) == "This session: no run yet"
    assert session_cost(None) == "This session: no run yet"
    costs = [{"cost_usd": 0.0011}, {"cost_usd": 0.0021}, {"cost_usd": 0.001}]
    assert session_cost(costs) == "This session: $0.0042 in 3 runs"
    assert session_cost(costs[:1]) == "This session: $0.0011 in 1 run"
    mixed = [{"cost_usd": 0.0011}, {"cost_usd": None}, {"cost_usd": 0.0021}]
    assert session_cost(mixed) == "This session: $0.0032 in 3 runs (1 without a reported cost)"
    odd = [{"cost_usd": float("nan")}, {}, {"cost_usd": True}, {"cost_usd": "0.5"}]
    assert session_cost(odd) == "This session: $0.0000 in 4 runs (4 without a reported cost)"


# --- test 34: the empty state ---------------------------------------------------------------------


def test_34_the_two_lines_of_the_empty_state() -> None:
    pages = len(load_sources(ROOT / "data" / "corpus"))
    assert pages == 16
    first, second = EMPTY_STATE
    assert "UK passport applications" in first
    assert f"{pages} GOV.UK pages" in first
    assert second == "The compliance runtime on this page is a simulation."


# --- test 35: the messages ---------------------------------------------------------------------


def test_35_the_messages_of_d6_13_word_for_word() -> None:
    assert API_DOWN.format(address="127.0.0.1:8000") == (
        "The API does not answer at 127.0.0.1:8000. Start it with `govrag api serve`."
    )
    # The sentences of decision D6-13, written here because the planning files are not delivered.
    assert BUSY == "A question is still running in this conversation"
    assert ENDED_EARLY == "The run's stream ended early"
    assert STILL_RUNNING == (
        "The last question is still running on the server, and its answer will not appear here. "
        "Ask again in a moment, or start a new conversation."
    )


def test_35_every_state_has_words_and_not_colour_alone() -> None:
    notices = [
        STAND_IN,
        RUNTIME_SILENT,
        RUNTIME_STOPPED,
        *(block.body for block in error_event_blocks({}) if isinstance(block, Notice)),
        *(
            block.body
            for state in ("ready", "not_ready", "down")
            for block in readiness_blocks(state, {"database": "failed"})
            if isinstance(block, (Notice, Caption))
        ),
    ]
    words = [
        API_DOWN,
        BUSY,
        ENDED_EARLY,
        STILL_RUNNING,
        *OUTCOME_WORDS.values(),
        *STEP_OUTCOME_WORDS.values(),
        *notices,
    ]
    assert len(notices) >= 6
    assert all(re.search("[A-Za-z]", text) for text in words)


# --- test 36: an error event of the stream --------------------------------------------------------


def test_36_an_unreadable_payload_shows_its_detail_as_text() -> None:
    assert error_event_blocks({"error": "UnreadablePayload", "detail": "made-up words"}) == (
        Notice("error", "The API could not use this request"),
        Text("made-up words"),
    )


@pytest.mark.parametrize(
    "data",
    [
        {"error": "internal"},
        {},
        {"error": "Other", "detail": "zqdetailxv <script>alert(1)</script>"},
        {"error": ["UnreadablePayload"], "detail": "zqdetailxv"},
        "UnreadablePayload",
        None,
    ],
)
def test_36_anything_else_is_an_internal_error_without_the_events_text(data: object) -> None:
    assert error_event_blocks(data) == (Notice("error", "The API reported an internal error"),)


# --- test 37: the API's readiness ----------------------------------------------------------------

CHECKS_OK = {"database": "ok", "index": "ok", "chat_models": "ok", "embed_models": "ok"}


def test_37_the_readiness_of_the_api() -> None:
    assert readiness_blocks("ready", CHECKS_OK) == (Caption("The API is ready"),)
    blocks = readiness_blocks("not_ready", {**CHECKS_OK, "database": "failed"})
    assert blocks[0].body == "The backend is unavailable"
    assert isinstance(blocks[0], Notice)
    assert blocks[1] == Text("Failed checks: database")
    blocks = readiness_blocks("not_ready", {**CHECKS_OK, "chat_models": "failed"})
    assert blocks == (Notice("warning", "The API is not ready"), Text("Failed checks: chat_models"))
    assert readiness_blocks("down", {}) == (Notice("error", "The API does not answer"),)
    assert readiness_blocks("unknown", {}) == ()
    assert readiness_blocks("not_ready", None) == (Notice("warning", "The API is not ready"),)


def test_37_the_view_still_imports_no_streamlit() -> None:
    source = (ROOT / "src" / "govrag" / "ui" / "view.py").read_text(encoding="utf-8")
    imported = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert imported
    assert not [name for name in imported if name.split(".")[0] == "streamlit"]
