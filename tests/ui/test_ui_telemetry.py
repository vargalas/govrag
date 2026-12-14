"""The page's own telemetry (plan 06-07, Task 3; tests 28 to 33; D6-12): one span ``ui.ask``, one
event ``ui.question`` and one value of the histogram ``govrag.ui.question.duration`` per question,
under the log rule, with the telemetry kept in memory.
"""

from __future__ import annotations

import pytest

from govrag.ui import app
from govrag.ui.client import BODY_DETAIL
from ui_fake_api import error_frame, frames_for, simulated_frame, step_frame
from ui_runs import SENTINELS, hostile, question_of, w1

HISTOGRAM = "govrag.ui.question.duration"
PAGE_FIELDS = {"run_id", "outcome", "route", "steps", "duration_ms"}


def ask(at, question: str):
    return at.chat_input[0].set_value(question).run()


def posts(fake) -> list:
    return [r for r in fake.requests if r.method == "POST" and r.path == "/v1/runs/stream"]


def events(memory) -> list:
    return [log for log in memory.finished_logs() if log.body == "ui.question"]


def fields_of(log) -> dict:
    return {name: value for name, value in dict(log.attributes).items() if name != "event.name"}


def metric(memory, name: str):
    data = memory.reader.get_metrics_data()
    for resource in data.resource_metrics if data else []:
        for scope in resource.scope_metrics:
            for found in scope.metrics:
                if found.name == name:
                    return found
    raise AssertionError(f"no metric named {name}")


# --- 28: one span per question ------------------------------------------------------------------


def test_28_each_question_is_one_span_that_the_apis_request_joins(ui_page, fake, ui_memory) -> None:
    at = ui_page().run()
    for question in ("First question", "Second question"):
        fake.next_stream(*frames_for(w1()))
        ask(at, question)
    spans = ui_memory.finished_spans()
    assert [span.name for span in spans] == ["ui.ask", "ui.ask"]
    sent = [request.headers["traceparent"].split("-") for request in posts(fake)]
    assert len(sent) == 2
    for span, parts in zip(spans, sent, strict=True):
        assert parts[1] == f"{span.context.trace_id:032x}"
        assert parts[2] == f"{span.context.span_id:016x}"
        assert span.parent is None
    assert spans[0].context.trace_id != spans[1].context.trace_id


# --- 29: one event per question -----------------------------------------------------------------


def test_29_a_question_with_a_record_is_one_info_event_with_five_fields(
    ui_page, fake, ui_memory
) -> None:
    record = w1()
    fake.next_stream(*frames_for(record))
    at = ui_page().run()
    ask(at, question_of(record))
    (event,) = events(ui_memory)
    fields = fields_of(event)
    assert fields.pop("duration_ms") >= 0
    assert fields == {
        "run_id": record["run_id"],
        "outcome": "answered",
        "route": "simple",
        "steps": 5,
    }
    assert event.severity_text == "INFO"
    (span,) = ui_memory.finished_spans()
    assert event.trace_id == span.context.trace_id


# --- 30: the endings without a record -----------------------------------------------------------


def _api_down(ui_page, fake, dead_url):
    return ui_page(api_url=dead_url).run()


def _busy(ui_page, fake, dead_url):
    fake.next_stream(status=409, body={"detail": "busy"})
    return ui_page().run()


def _refused(ui_page, fake, dead_url):
    fake.next_stream(status=422, body={"detail": BODY_DETAIL})
    return ui_page().run()


def _ended_early(ui_page, fake, dead_url):
    fake.next_stream(step_frame(w1()["steps"][0]))
    return ui_page().run()


def _api_error(ui_page, fake, dead_url):
    fake.next_stream(error_frame({"error": "internal"}))
    return ui_page().run()


ENDINGS = {
    "api_down": _api_down,
    "session_busy": _busy,
    "refused": _refused,
    "stream_ended": _ended_early,
    "api_error": _api_error,
}


@pytest.mark.parametrize("outcome", list(ENDINGS))
def test_30_a_question_without_a_record_is_one_warn_event(
    outcome, ui_page, fake, ui_memory, dead_url
) -> None:
    at = ENDINGS[outcome](ui_page, fake, dead_url)
    ask(at, "A question")
    (event,) = events(ui_memory)
    fields = fields_of(event)
    assert fields.pop("duration_ms") >= 0
    assert fields == {"outcome": outcome}
    assert event.severity_text == "WARN"
    assert outcome in app.ENDINGS


def test_30_an_early_end_carries_the_run_id_that_an_incident_gave(
    ui_page, fake, ui_memory, dead_url
) -> None:
    record = w1()
    incident = record["simulated_events"][0]
    fake.next_stream(
        step_frame(record["steps"][0]), step_frame(record["steps"][1]), simulated_frame(incident)
    )
    at = ui_page().run()
    ask(at, "A question")
    (event,) = events(ui_memory)
    fields = fields_of(event)
    assert fields.pop("duration_ms") >= 0
    assert fields == {"outcome": "stream_ended", "run_id": incident["run_id"]}
    assert event.severity_text == "WARN"


# --- 31: the histogram --------------------------------------------------------------------------


def test_31_the_histogram_has_one_value_per_question_labelled_by_outcome(
    ui_page, fake, ui_memory
) -> None:
    at = ui_page().run()
    fake.next_stream(*frames_for(w1()))
    ask(at, "A question")
    fake.next_stream(status=409, body={"detail": "busy"})
    ask(at, "A busy question")
    found = metric(ui_memory, HISTOGRAM)
    assert found.unit == "ms"
    points = list(found.data.data_points)
    assert all(set(point.attributes) == {"outcome"} for point in points)
    assert {point.attributes["outcome"]: point.count for point in points} == {
        "answered": 1,
        "session_busy": 1,
    }
    assert all(point.sum >= 0 for point in points)


# --- 32: the log rule ---------------------------------------------------------------------------


def test_32_nothing_of_a_question_an_answer_or_a_record_is_sent(ui_page, fake, ui_memory) -> None:
    record = hostile()
    asked = f"zqquestionxv {question_of(record)}"
    fake.next_stream(*frames_for(record))
    at = ui_page().run()
    at.sidebar.selectbox[0].select("R-01").run()
    ask(at, asked)
    assert len(at.exception) == 0
    sent = ui_memory.exported_text()
    # The control: the text holds what may be sent, so that its silence about the rest means it.
    for allowed in ("ui.ask", "ui.question", HISTOGRAM, record["run_id"]):
        assert allowed in sent
    chosen = fake.records[0]
    secrets = [
        *SENTINELS,
        "zqquestionxv",
        "evil.example",
        asked,
        question_of(record),
        record["answer"],
        chosen["label"],
        chosen["date_of_birth"],
        chosen["case"],
        *(passage["text"] for passage in record["retrieved"]),
    ]
    for secret in secrets:
        assert secret not in sent, secret
    words = {
        word
        for text in (record["answer"], *(p["text"] for p in record["retrieved"]))
        for word in text.split()
        if len(word) >= 8
    }
    assert words
    assert not [word for word in words if word in sent]


# --- 33: built once per process -----------------------------------------------------------------


def test_33_the_client_and_the_histogram_are_built_once_per_process(
    ui_page, fake, monkeypatch
) -> None:
    built: list[str] = []
    original = app.shared

    def counting(name, build):
        def counted():
            built.append(name)
            return build()

        return original(name, counted)

    monkeypatch.setattr(app, "shared", counting)
    first, second = ui_page().run(), ui_page().run()
    for page in (first, second):
        fake.next_stream(*frames_for(w1()))
        ask(page, "A question")
    assert sorted(built) == ["client", "histogram"]
    fake.next_stream(*frames_for(w1()))
    ask(first, "Another question")
    assert sorted(built) == ["client", "histogram"]
