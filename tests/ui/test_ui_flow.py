"""Asking a question (plan 06-07, Task 2; tests 11 to 27): the run step by step, each failure,
one question at a time and the stream that a thread of its own reads, through AppTest and the fake
API.

The page's replaceable function, for tests 22 and 23, is ``show_new``, which draws the lines of one
new event in the script run. A test that makes it stop the script run, or fail, leaves a run that
the reader goes on with, as a page that lost its connection does. AppTest never stops its script
thread, though a real one raises ``StopException`` at its next access of the session state; the
tests that need that stop make it themselves, in ``_settle`` (see ``stops_at_the_first_access``).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.runtime.scriptrunner_utils.exceptions import StopException

from govrag.corpus.sources import ATTRIBUTION, LICENCE_URL
from govrag.ui import app
from govrag.ui.client import BODY_DETAIL
from govrag.ui.view import (
    API_DOWN,
    BUSY,
    ENDED_EARLY,
    EXAMPLES,
    INTERNAL_ERROR,
    RUNTIME_SILENT,
    SIMULATED_NOTE,
    STILL_RUNNING,
    SYNTHETIC,
    UNREADABLE,
    answer_markdown,
    session_cost,
    step_blocks,
    summary_line,
)
from ui_fake_api import KEEPALIVE, error_frame, frames_for, simulated_frame, step_frame
from ui_runs import TOO_LONG, mock_down, question_of, w0, w1, w3

APP = Path(__file__).resolve().parents[2] / "src" / "govrag" / "ui" / "app.py"
UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
BADGE = ":orange-badge[SIMULATED]"
SHOWN = ("text", "markdown", "caption")
ALERTS = ("error", "warning", "info")


def posts(fake) -> list:
    return [r for r in fake.requests if r.method == "POST" and r.path == "/v1/runs/stream"]


def ask(at, question: str):
    return at.chat_input[0].set_value(question).run()


def button(block, label: str):
    return next(item for item in block.button if item.label == label)


def values(block, *kinds: str) -> list[str]:
    return [node.value for node in block if node.type in kinds]


def sequence(block) -> list[tuple[str, str]]:
    return [(node.type, node.value) for node in block if node.type in SHOWN]


def details_of(message):
    """The one Details fold of a finished answer."""
    (details,) = [item for item in message.expander if item.label == "Details"]
    return details


def steps_drawn(message, record) -> list[tuple[str, str]]:
    """What Details draws for the run's step lines: they follow the sources and the summary line,
    whose seconds the page measures for itself."""
    shown = sequence(details_of(message))
    summary = masked(summary_line(record, seconds=0))
    at = next(n for n, (_, value) in enumerate(shown) if masked(value) == summary)
    count = len(elements_of(step_blocks(record["steps"], record["simulated_events"])))
    return shown[at + 1 : at + 1 + count]


def elements_of(blocks) -> list[tuple[str, str]]:
    drawn = []
    for block in blocks:
        if type(block).__name__ == "Text":
            drawn.append(("text", block.body))
        else:
            drawn += [("markdown", BADGE), ("text", block.line), ("caption", block.note)]
    return drawn


def masked(text: str) -> str:
    """A text without the page's own time, which differs from one run to the next."""
    return re.sub(r"\d+\.\d s", "T s", text)


def main_errors(at) -> list[str]:
    return [alert.value for alert in at.main.error]


def stops_the_script_run(*args, **kwargs):
    """A ``show_new`` that ends the script run, as a dropped page connection does."""
    st.stop()


def finish(at) -> None:
    """Let the reader that a test left running end its run, so that no thread outlives the test."""
    assert at.session_state["reader"].done.wait(15)


def stops_at_the_first_access(settle):
    """A ``_settle`` that does what a stopped script thread does at its first access of the session
    state: the first time it raises ``StopException`` before it has written anything. AppTest never
    stops its script thread, so a test has to make the stop."""
    calls: list[int] = []

    def stopped_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise StopException
        return settle(*args, **kwargs)

    return stopped_once


def stops_after_the_entry(settle):
    """A ``_settle`` that a stop cuts off after the entry of the history was written and before the
    question was cleared: the first time it does all it does, puts the question back as it was, and
    raises ``StopException``."""
    calls: list[int] = []

    def cut_off(ending, data, pending, live, seconds, **kwargs):
        calls.append(1)
        settle(ending, data, pending, live, seconds, **kwargs)
        if len(calls) == 1:
            state = st.session_state
            state["pending"], state["live"], state["streaming"] = pending, live, True
            raise StopException

    return cut_off


# --- 11: a run shaped like W1 -------------------------------------------------------------------


def test_11_a_w1_run_is_shown_step_by_step_and_then_answered(ui_page, fake) -> None:
    record = w1()
    question = question_of(record)
    fake.next_stream(*frames_for(record))
    at = ui_page().run()
    ask(at, question)
    assert len(at.exception) == 0
    (post,) = posts(fake)
    assert set(post.json) == {"question", "session_id"}
    assert post.json["question"] == question
    assert UUID.fullmatch(post.json["session_id"])
    user, assistant = at.chat_message
    # Streamlit's st.text strips the white space around its text; the request kept it.
    assert [text.value for text in user.text] == [question.strip()]
    assert len(assistant.status) == 0
    steps = elements_of(step_blocks(record["steps"], record["simulated_events"]))
    drawn = steps_drawn(assistant, record)
    assert drawn == steps
    assert [kind for kind, _ in drawn].count("text") == 5 + 3
    assert [value for _, value in drawn].count(BADGE) == 3
    assert [value for _, value in drawn].count(SIMULATED_NOTE) == 3
    assert answer_markdown(record["answer"]) in [item.value for item in assistant.markdown]
    # The sources, the licence line and the summary line are in Details, and none is outside it.
    details = details_of(assistant)
    links = [item.proto.url for item in details.link_button]
    assert len(assistant.link_button) == len(details.link_button)
    assert len([address for address in links if address != LICENCE_URL]) == 2
    for citation in record["citations"]:
        assert citation["address"] in links
    texts = values(details, "text")
    assert ATTRIBUTION in texts
    assert masked(summary_line(record, seconds=0)) in [masked(text) for text in texts]
    chat = at.chat_input[0]
    assert chat.proto.disabled is False
    assert chat.proto.value == "" and chat.proto.set_value is False


# --- 12: a run shaped like W3, with a chosen record -----------------------------------------------


def test_12_a_w3_run_with_a_chosen_record_shows_the_tool_result(ui_page, fake) -> None:
    record = w3()
    at = ui_page().run()
    at.sidebar.selectbox[0].select("R-01").run()
    fake.next_stream(*frames_for(record))
    ask(at, question_of(record))
    assert len(at.exception) == 0
    (post,) = posts(fake)
    assert post.json["record_id"] == "R-01"
    _, assistant = at.chat_message
    assert len(assistant.status) == 0
    steps = elements_of(step_blocks(record["steps"], record["simulated_events"]))
    drawn = steps_drawn(assistant, record)
    assert drawn == steps
    assert [kind for kind, _ in drawn].count("text") == 10 + 4
    assert [value for _, value in drawn].count(BADGE) == 4
    details = details_of(assistant)
    assert "[T1] Tool: document check" in values(details, "text")
    assert SYNTHETIC in values(details, "caption")
    (shown,) = [item for item in details.expander if item.label == "Input and result"]
    assert len(shown.json) == 2


# --- 13: the examples ---------------------------------------------------------------------------


def test_13_an_example_in_the_empty_state_sends_its_question(ui_page, fake) -> None:
    fake.next_stream(*frames_for(w1()))
    at = ui_page().run()
    button(at.main, EXAMPLES[0].question).click().run()
    assert len(at.exception) == 0
    (post,) = posts(fake)
    assert post.json["question"] == EXAMPLES[0].question
    assert "record_id" not in post.json
    assert len(at.chat_message) == 2


def test_13_examples_of_the_panel_choose_a_record_that_stays_until_changed(ui_page, fake) -> None:
    at = ui_page().run()
    fake.next_stream(*frames_for(w1()))
    button(at.sidebar, EXAMPLES[0].question).click().run()
    assert "record_id" not in posts(fake)[-1].json
    fake.next_stream(*frames_for(w3()))
    button(at.sidebar, EXAMPLES[2].question).click().run()
    assert posts(fake)[-1].json["question"] == EXAMPLES[2].question
    assert posts(fake)[-1].json["record_id"] == "R-01"
    assert at.sidebar.selectbox[0].value == "R-01"
    fake.next_stream(*frames_for(w1()))
    ask(at, "A typed question")
    assert posts(fake)[-1].json == {
        "question": "A typed question",
        "session_id": posts(fake)[0].json["session_id"],
        "record_id": "R-01",
    }
    at.sidebar.selectbox[0].select(None).run()
    fake.next_stream(*frames_for(w1()))
    ask(at, "Another typed question")
    assert "record_id" not in posts(fake)[-1].json
    assert len(at.exception) == 0


def test_13_example_three_still_chooses_its_record_when_the_records_cannot_be_loaded(
    ui_page, fake
) -> None:
    fake.records_reply = (500, {"detail": "no records"})
    fake.next_stream(*frames_for(w3()))
    at = ui_page().run()
    button(at.main, EXAMPLES[2].question).click().run()
    assert len(at.exception) == 0
    assert posts(fake)[-1].json["record_id"] == "R-01"
    assert at.sidebar.selectbox[0].value == "R-01"


# --- 14: two questions in a row -----------------------------------------------------------------


def test_14_two_questions_share_a_session_and_every_details_fold_is_collapsed(
    ui_page, fake
) -> None:
    at = ui_page().run()
    for question in ("First question", "Second question"):
        fake.next_stream(*frames_for(w1()))
        ask(at, question)
    first, second = posts(fake)
    assert first.json["session_id"] == second.json["session_id"]
    assert len(at.chat_message) == 4
    assert len(at.status) == 0
    assert [item.proto.expanded for item in at.expander if item.label == "Details"] == [False] * 2
    assert len(at.exception) == 0


# --- 15: a request that is not valid ------------------------------------------------------------


def test_15_an_invalid_request_shows_the_apis_message_and_no_sources(ui_page, fake) -> None:
    record = w0()
    fake.next_stream(*frames_for(record))
    at = ui_page().run()
    ask(at, question_of(record))
    assert len(at.exception) == 0
    _, assistant = at.chat_message
    assert "Invalid request" in [alert.value for alert in assistant.warning]
    assert TOO_LONG in values(assistant, "text")
    assert BADGE not in values(assistant, "markdown")
    assert ATTRIBUTION not in values(assistant, "text")
    assert len(assistant.link_button) == 0


# --- 16 to 20: the failures ---------------------------------------------------------------------


def test_16_the_api_down_puts_the_question_back_and_adds_no_entry(ui_page, dead_url) -> None:
    at = ui_page(api_url=dead_url).run()
    ask(at, "Will anyone answer?")
    assert len(at.exception) == 0
    address = dead_url.removeprefix("http://")
    assert API_DOWN.format(address=address) in main_errors(at)
    chat = at.chat_input[0]
    assert chat.proto.value == "Will anyone answer?" and chat.proto.set_value is True
    widgets = [*at.button, *at.selectbox, *at.chat_input]
    assert widgets and all(item.proto.disabled is False for item in widgets)
    assert len(at.chat_message) == 0
    assert at.session_state["history"] == []
    assert [item.label for item in at.main.button] == [e.question for e in EXAMPLES]


def test_17_a_refused_request_shows_its_status_and_the_one_detail_the_client_kept(
    ui_page, fake
) -> None:
    at = ui_page().run()
    fake.next_stream(status=422, body={"detail": BODY_DETAIL})
    ask(at, "A question")
    _, assistant = at.chat_message
    assert "The API refused the request" in [alert.value for alert in assistant.error]
    assert "Status: 422" in values(assistant, "text")
    assert BODY_DETAIL in values(assistant, "text")
    fake.next_stream(status=500, body={"detail": "zqsecretxv"})
    ask(at, "Another question")
    _, assistant = at.chat_message[2], at.chat_message[3]
    assert "The API refused the request" in [alert.value for alert in assistant.error]
    assert "Status: 500" in values(assistant, "text")
    page = [*values(at.main, *SHOWN, *ALERTS), *values(at.sidebar, *SHOWN, *ALERTS)]
    assert not [text for text in page if "zqsecretxv" in text]
    assert len(at.exception) == 0


def test_18_a_busy_session_puts_the_question_back_until_the_next_question(ui_page, fake) -> None:
    at = ui_page().run()
    fake.next_stream(status=409, body={"detail": "busy"})
    ask(at, "A busy question")
    assert BUSY in main_errors(at)
    chat = at.chat_input[0]
    assert chat.proto.value == "A busy question" and chat.proto.set_value is True
    assert chat.proto.disabled is False
    assert len(at.chat_message) == 0 and at.session_state["history"] == []
    fake.next_stream(*frames_for(w1()))
    ask(at, "A question that runs")
    assert BUSY not in main_errors(at)
    assert len(at.chat_message) == 2
    assert len(at.exception) == 0


def test_19_a_stream_that_ends_early_keeps_what_it_showed_and_the_run_id(ui_page, fake) -> None:
    record = w1()
    steps, incident = record["steps"][:2], record["simulated_events"][0]
    fake.next_stream(step_frame(steps[0]), step_frame(steps[1]), simulated_frame(incident))
    at = ui_page().run()
    ask(at, "A long question")
    assert len(at.exception) == 0
    _, assistant = at.chat_message
    (status,) = assistant.status
    assert status.label == "Steps before it ended"
    assert sequence(status) == elements_of(step_blocks(steps, [incident]))
    assert ENDED_EARLY in [alert.value for alert in assistant.error]
    assert f"Run id: {incident['run_id']}" in values(assistant, "text")
    fake.next_stream(step_frame(steps[0]), step_frame(steps[1]))
    ask(at, "A second long question")
    _, assistant = at.chat_message[2], at.chat_message[3]
    assert ENDED_EARLY in [alert.value for alert in assistant.error]
    assert not [text for text in values(assistant, "text") if text.startswith("Run id")]


def test_20_an_error_event_shows_its_own_words(ui_page, fake) -> None:
    at = ui_page().run()
    fake.next_stream(error_frame({"error": "UnreadablePayload", "detail": "a made-up detail"}))
    ask(at, "A question")
    _, assistant = at.chat_message
    assert UNREADABLE in [alert.value for alert in assistant.error]
    assert "a made-up detail" in values(assistant, "text")
    fake.next_stream(error_frame({"error": "internal"}))
    ask(at, "Another question")
    _, assistant = at.chat_message[2], at.chat_message[3]
    assert INTERNAL_ERROR in [alert.value for alert in assistant.error]
    assert len(at.exception) == 0


def _ends_early(fake) -> None:
    fake.next_stream(step_frame(w1()["steps"][0]))


def _errs(fake) -> None:
    fake.next_stream(error_frame({"error": "internal"}))


def _is_refused(fake) -> None:
    fake.next_stream(status=422, body={"detail": BODY_DETAIL})


FAILURES = {"stream_ended": _ends_early, "api_error": _errs, "refused": _is_refused}


@pytest.mark.parametrize("ending", list(FAILURES))
def test_20_the_newest_question_without_a_record_offers_ask_again_and_a_new_conversation(
    ending, ui_page, fake
) -> None:
    at = ui_page().run()
    FAILURES[ending](fake)
    ask(at, "A question that fails")
    assert at.session_state["history"][-1]["ending"] == ending
    _, assistant = at.chat_message
    assert [item.label for item in assistant.button] == [app.ASK_AGAIN, app.NEW_CONVERSATION]
    assert [item.proto.disabled for item in assistant.button] == [False, False]
    fake.next_stream(*frames_for(w1()))
    button(assistant, app.ASK_AGAIN).click().run()
    assert len(at.exception) == 0
    assert [post.json["question"] for post in posts(fake)] == ["A question that fails"] * 2
    assert at.session_state["history"][-1]["ending"] == "result"
    # The failed question is not the newest entry any more: it offers nothing now.
    assert [item for message in at.chat_message for item in message.button] == []


def test_20_a_new_conversation_under_a_failed_question_brings_back_the_examples(
    ui_page, fake
) -> None:
    at = ui_page().run()
    _ends_early(fake)
    ask(at, "A question that fails")
    old = at.session_state["session_id"]
    button(at.chat_message[1], app.NEW_CONVERSATION).click().run()
    assert len(at.exception) == 0
    assert len(at.chat_message) == 0 and at.session_state["history"] == []
    assert [item.label for item in at.main.button] == [e.question for e in EXAMPLES]
    assert at.session_state["session_id"] != old
    assert len(posts(fake)) == 1


def test_20_an_answered_question_offers_no_retry(ui_page, fake) -> None:
    at = ui_page().run()
    fake.next_stream(*frames_for(w1()))
    ask(at, "A question that is answered")
    assert [item for message in at.chat_message for item in message.button] == []


# --- 21: keep-alives ----------------------------------------------------------------------------


def _listing(at) -> list[tuple[str, str]]:
    return [(kind, masked(text)) for kind, text in sequence(at.main)] + [
        (alert.type, alert.value) for alert in [*at.main.error, *at.main.warning, *at.main.info]
    ]


def test_21_keep_alives_between_the_frames_add_no_line(ui_page, fake) -> None:
    record = w1()
    question = question_of(record)
    frames = frames_for(record)
    fake.next_stream(*frames)
    plain = ui_page().run()
    ask(plain, question)
    fake.next_stream(KEEPALIVE, *[part for frame in frames for part in (frame, KEEPALIVE)])
    padded = ui_page().run()
    ask(padded, question)
    assert len(plain.exception) == 0 and len(padded.exception) == 0
    assert _listing(padded) == _listing(plain)
    assert len(padded.chat_message) == 2


# --- 22 and 23: one question at a time, and the closed stream -----------------------------------


def test_22_every_widget_is_disabled_while_a_run_streams(ui_page, fake, monkeypatch) -> None:
    frames = frames_for(w1())
    fake.next_stream(*frames[:1], 1.5, *frames[1:])  # the run is still on when the script run ends
    monkeypatch.setattr(app, "show_new", stops_the_script_run)
    at = ui_page().run()
    ask(at, "A question")
    assert len(at.exception) == 0
    assert at.chat_input[0].proto.disabled is True
    assert len(at.sidebar.button) == 6
    assert all(item.proto.disabled for item in at.sidebar.button)
    assert at.sidebar.selectbox[0].proto.disabled is True
    assert len(at.main.button) == 0
    assert at.session_state["streaming"] is True
    finish(at)


def test_22_the_retry_buttons_are_disabled_while_a_run_streams(ui_page, fake, monkeypatch) -> None:
    at = ui_page().run()
    _ends_early(fake)
    ask(at, "A question that fails")
    frames = frames_for(w1())
    fake.next_stream(*frames[:1], 1.5, *frames[1:])
    monkeypatch.setattr(app, "show_new", stops_the_script_run)
    button(at.chat_message[1], app.ASK_AGAIN).click().run()
    assert len(at.exception) == 0
    assert at.session_state["streaming"] is True
    assert [item.proto.disabled for item in at.chat_message[1].button] == [True, True]
    finish(at)


def test_22_every_call_of_a_widget_passes_disabled() -> None:
    tree = ast.parse(APP.read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "st"
        and node.func.attr in {"chat_input", "button", "selectbox"}
    ]
    assert {call.func.attr for call in calls} == {"chat_input", "button", "selectbox"}
    for call in calls:
        assert "disabled" in {keyword.arg for keyword in call.keywords}, ast.dump(call)[:80]


def test_23_the_reader_reads_the_stream_to_its_end_and_closes_it_whatever_ends_the_script_run(
    ui_page, fake, monkeypatch
) -> None:
    frames = frames_for(w1())
    fake.next_stream(*frames[:3], *([0.2, KEEPALIVE] * 10), *frames[3:])  # two seconds to go
    drawn: list[int] = []
    original = app.show_new

    def fails_after_the_first(*args, **kwargs):
        drawn.append(1)
        if len(drawn) > 1:
            raise RuntimeError("the drawing failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(app, "show_new", fails_after_the_first)
    at = ui_page().run()
    ask(at, "A question")
    assert len(at.exception) == 1
    assert fake.stream_played.wait(8)  # the stream went on to its last frame
    assert fake.stream_closed.wait(2)
    reader = at.session_state["reader"]
    assert reader.done.wait(2) and reader.ending == "result"


def test_23_a_run_goes_on_when_its_script_run_stops_mid_stream(ui_page, fake, monkeypatch) -> None:
    record = w1()
    frames = frames_for(record)
    fake.next_stream(*frames[:3], *([0.2, KEEPALIVE] * 10), *frames[3:])  # two seconds to go
    drawn: list[int] = []
    original = app.show_new

    def stops_the_second_time(*args, **kwargs):
        drawn.append(1)
        if len(drawn) == 2:
            st.stop()
        return original(*args, **kwargs)

    monkeypatch.setattr(app, "show_new", stops_the_second_time)
    at = ui_page().run()
    ask(at, question_of(record))
    assert len(at.exception) == 0
    assert at.session_state["streaming"] is True and at.session_state["history"] == []
    at.run()  # the page that lost its connection asks for a script run again
    assert len(at.exception) == 0
    (entry,) = at.session_state["history"]
    assert entry["ending"] == "result" and entry["record"]["run_id"] == record["run_id"]
    assert at.session_state["streaming"] is False and at.session_state["pending"] is None
    (post,) = posts(fake)
    assert post.json["question"] == question_of(record)
    _, assistant = at.chat_message
    assert answer_markdown(record["answer"]) in [item.value for item in assistant.markdown]
    assert fake.stream_played.is_set() and fake.stream_closed.wait(2)


def test_23_a_tap_on_an_example_while_a_question_is_pending_changes_nothing(
    ui_page, fake, monkeypatch
) -> None:
    at = ui_page().run()
    stale = button(at.main, EXAMPLES[2].question)  # still drawn by the idle page, as on a phone
    pending = app.Pending("A question", None)
    at.session_state["pending"] = pending
    frames = frames_for(w1())
    fake.next_stream(*frames[:1], 1.5, *frames[1:])
    monkeypatch.setattr(app, "show_new", stops_the_script_run)
    stale.click().run()
    assert len(at.exception) == 0
    assert at.session_state["pending"] is pending
    assert at.session_state["record_choice"] is None
    (post,) = posts(fake)
    assert post.json["question"] == "A question" and "record_id" not in post.json
    finish(at)


def test_23_a_script_run_stopped_in_the_settling_leaves_it_to_the_next_one(
    ui_page, fake, monkeypatch
) -> None:
    # A stop that came after the run's last step is first met by the settling, at its first access
    # of the session state. The script run that was stopped there must not keep the settling.
    record = w1()
    fake.next_stream(*frames_for(record))
    monkeypatch.setattr(app, "_settle", stops_at_the_first_access(app._settle))
    at = ui_page().run()
    ask(at, question_of(record))
    assert len(at.exception) == 0
    assert at.session_state["history"] == [] and at.session_state["pending"] is not None
    at.run(timeout=10)  # the page that came back asks for a script run
    assert len(at.exception) == 0
    (entry,) = at.session_state["history"]
    assert entry["ending"] == "result" and entry["record"]["run_id"] == record["run_id"]
    assert at.session_state["reader"] is None and at.session_state["pending"] is None
    assert len(posts(fake)) == 1


def test_23_a_settling_cut_off_after_its_entry_adds_no_second_entry(
    ui_page, fake, monkeypatch
) -> None:
    record = w1()
    fake.next_stream(*frames_for(record))
    monkeypatch.setattr(app, "_settle", stops_after_the_entry(app._settle))
    at = ui_page().run()
    ask(at, question_of(record))
    assert len(at.exception) == 0
    assert len(at.session_state["history"]) == 1 and at.session_state["pending"] is not None
    at.run(timeout=10)
    assert len(at.exception) == 0
    (entry,) = at.session_state["history"]
    assert entry["ending"] == "result" and entry["record"]["run_id"] == record["run_id"]
    assert at.session_state["reader"] is None and at.session_state["pending"] is None
    assert at.session_state["streaming"] is False and at.session_state["live"] is None
    assert len(posts(fake)) == 1


def test_23_a_reader_that_a_script_run_left_behind_is_not_taken_up_by_the_next_question(
    ui_page, fake, monkeypatch
) -> None:
    # A script run that was stopped after the settling and before it cleared the reader.
    readers = []
    real = app.RunReader

    def recording(*args, **kwargs):
        readers.append(real(*args, **kwargs))
        return readers[-1]

    monkeypatch.setattr(app, "RunReader", recording)
    attached = []  # the reader that each question was given when its script run began
    answer = app._answer

    def recording_answer(runtime, client, pending, reader):
        attached.append((pending.question, reader))
        return answer(runtime, client, pending, reader)

    monkeypatch.setattr(app, "_answer", recording_answer)
    at = ui_page().run()
    fake.next_stream(*frames_for(w1()))
    ask(at, "The first question")
    (left_behind,) = readers
    assert left_behind.done.is_set() and at.session_state["reader"] is None
    at.session_state["reader"] = left_behind
    fake.next_stream(*frames_for(w1()))
    at.chat_input[0].set_value("The second question").run(timeout=10)
    assert len(at.exception) == 0
    assert len(readers) == 2 and readers[1] is not left_behind
    assert [reader for question, reader in attached if question == "The second question"][0] is None
    assert [post.json["question"] for post in posts(fake)] == [
        "The first question",
        "The second question",
    ]
    first, second = at.session_state["history"]
    assert [first["question"], second["question"]] == ["The first question", "The second question"]
    assert second["ending"] == "result" and at.session_state["reader"] is None
    assert at.session_state["pending"] is None


@pytest.mark.parametrize(
    ("ending", "data"),
    [("result", {"run_id": "r"}), ("api_down", "The API is down")],  # an entry; a notice
)
def test_23_the_settling_clears_the_pending_question_last(monkeypatch, ending, data) -> None:
    # A stop can cut a settling off at any write, and one that was cut off must leave the question
    # pending, for the next script run to settle again. A question that was cleared first, while
    # its reader was not settled yet, would let the next question take that reader up.
    written: list[str] = []

    class Recording(dict):
        def __setitem__(self, key, value):
            written.append(key)
            super().__setitem__(key, value)

    pending = app.Pending("A question", None)
    live = {"steps": [], "incidents": []}
    state = Recording(
        history=[],
        pending=pending,
        live=live,
        streaming=True,
        cut_off=False,
        notice=None,
        restore=None,
    )
    monkeypatch.setattr(st, "session_state", state)
    app._settle(ending, data, pending, live, 1.0, run_key="a run")
    assert written[-1] == "pending" and state["pending"] is None
    assert state["live"] is None and state["streaming"] is False


# --- 24: a new conversation ---------------------------------------------------------------------


def test_24_a_new_conversation_empties_the_chat_and_changes_the_session(ui_page, fake) -> None:
    at = ui_page().run()
    fake.next_stream(*frames_for(w1()))
    ask(at, "First question")
    old = posts(fake)[0].json["session_id"]
    seen = len(fake.requests)
    button(at.sidebar, "New conversation").click().run()
    assert len(at.exception) == 0
    assert len(at.chat_message) == 0
    assert [item.label for item in at.main.button] == [e.question for e in EXAMPLES]
    fake.next_stream(*frames_for(w1()))
    ask(at, "Second question")
    new = posts(fake)[1].json["session_id"]
    assert UUID.fullmatch(new) and new != old
    assert not [r for r in fake.requests[seen:] if isinstance(r.json, dict) and old in str(r.json)]


# --- 25: a run that was cut off -----------------------------------------------------------------


def test_25_a_run_that_was_cut_off_is_kept_and_the_next_409_says_so(ui_page, fake) -> None:
    record = w1()
    steps, incident = record["steps"][:2], record["simulated_events"][0]
    at = ui_page()
    at.session_state["streaming"] = True
    at.session_state["live"] = {
        "question": "A question that was cut off",
        "record_id": None,
        "steps": steps,
        "incidents": [incident],
    }
    at.run()
    assert len(at.exception) == 0
    user, assistant = at.chat_message
    assert [text.value for text in user.text] == ["A question that was cut off"]
    (status,) = assistant.status
    assert status.label == "Steps before it ended"
    assert sequence(status) == elements_of(step_blocks(steps, [incident]))
    assert ENDED_EARLY in [alert.value for alert in assistant.error]
    assert f"Run id: {incident['run_id']}" in values(assistant, "text")
    assert at.session_state["streaming"] is False
    fake.next_stream(status=409, body={"detail": "busy"})
    ask(at, "Asked too soon")
    assert STILL_RUNNING in main_errors(at) and BUSY not in main_errors(at)
    fake.next_stream(*frames_for(w1()))
    ask(at, "Asked again")
    fake.next_stream(status=409, body={"detail": "busy"})
    ask(at, "Asked once more")
    assert BUSY in main_errors(at) and STILL_RUNNING not in main_errors(at)


# --- 26 and 27: the mock down, and the session's cost -------------------------------------------


def test_26_a_runtime_that_does_not_answer_shows_the_answer_and_one_notice(ui_page, fake) -> None:
    record = mock_down()
    fake.next_stream(*frames_for(record))
    at = ui_page().run()
    ask(at, question_of(record))
    assert len(at.exception) == 0
    _, assistant = at.chat_message
    assert answer_markdown(record["answer"]) in [item.value for item in assistant.markdown]
    # The one notice is in Details, not beside the answer; the folded section of the runtime, also
    # in Details, repeats it.
    details = details_of(assistant)
    notices = [child for child in details.children.values() if child.type == "warning"]
    assert [alert.value for alert in notices] == [RUNTIME_SILENT]
    assert len(assistant.warning) == len(details.warning) == 2
    assert BADGE not in values(assistant, "markdown")


def test_27_the_session_cost_is_the_sum_of_the_costs_of_its_runs(ui_page, fake) -> None:
    first, second = w1(), w3()
    at = ui_page().run()
    for record in (first, second):
        fake.next_stream(*frames_for(record))
        ask(at, question_of(record))
    words = session_cost([first, second])
    assert words in [item.value for item in at.sidebar.caption]
    assert f"${first['cost_usd'] + second['cost_usd']:.4f} in 2 runs" in words
