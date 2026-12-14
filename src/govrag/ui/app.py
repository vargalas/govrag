"""The page: the Streamlit script that ``govrag ui serve`` runs (D6-04 to D6-13, D6-15).

Streamlit runs the file as ``__main__``, and so does AppTest; its last lines import this module by
its full name and call ``main``, so that a test can replace a function of ``govrag.ui.app``.
Importing the module runs nothing. The page works only in a process that the command configured,
where its options and its telemetry hold.

This module holds layout and session state only. A text of the model, the corpus or the API
reaches the page through a block of ``govrag.ui.view`` and through ``draw``, which is the only
function that turns a block into a Streamlit element. No HTML goes in, except the one static script
at the end of the side panel (``govrag.ui.theme.DARK_FIRST_SCRIPT``), which holds no such text.

The session's state, keys of ``st.session_state``:

- ``session_id``: one UUID per browser session; "New conversation" makes another.
- ``history``: the finished questions, oldest first, each a dict with ``question``,
  ``record_id``, ``run`` (the key of the reader that made it, none for a run that was found cut
  off), ``ending`` (``result``, ``refused``, ``stream_ended`` or ``api_error``), ``seconds``,
  ``record`` (the run record of a ``result``), ``steps`` and ``incidents`` (what a run showed
  before it ended early) and ``failure`` (a refusal's status and detail, or the data of an error
  event).
- ``pending``: the question that this script run sends, or none; set by a widget's callback only,
  and never while a question is pending.
- ``reader``: the ``RunReader`` of the pending question, or none. A thread of its own reads the
  run's stream, so a script run that stops or reruns meanwhile (a page that lost its connection
  does both) loses nothing: the next script run takes the reader up again, and settles the
  question if the script run before it was cut off in the settling.
- ``live``: while a run streams: its ``question``, ``record_id``, ``steps`` and ``incidents``,
  filled by the reader.
- ``streaming``: true from just before the reader starts until its end was handled.
- ``cut_off``: true after a run was found cut off, until a run brings its result.
- ``notice``: the sentence of the last question that left no entry in the history, or none.
- ``restore``: a question to put back into the input at the start of the next script run.
- ``record_choice``: none, or the id of the chosen fictitious record.
- ``draft``: the chat input's text.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import streamlit as st

from govrag.telemetry import UNLISTED, Telemetry, label, milliseconds_since
from govrag.ui import view
from govrag.ui.client import (
    ApiClient,
    ApiDown,
    ApiRefused,
    SessionBusy,
    StreamEnded,
    StreamEvent,
    new_session_id,
)
from govrag.ui.runtime import NotConfigured, UiRuntime, current, shared
from govrag.ui.theme import DARK_FIRST_SCRIPT
from govrag.ui.view import Block

TITLE = "GovRAG: UK passport questions (prototype)"
# The specification, sections 2 and 4: the page says that GovRAG is a prototype and not an
# official service, and asks users not to type real personal data. It stands under the title,
# outside the empty state (S6-01, point 11; the session's call).
NOTICE = "A prototype, not an official service. Please do not type real personal data."
NOT_CONFIGURED = "Start this page with `govrag ui serve`."

INPUT_KEY = "draft"
# The page's own telemetry (D6-12): one span, one event and one histogram value per question.
ASK_SPAN = "ui.ask"
QUESTION_EVENT = "ui.question"
QUESTION_HISTOGRAM = "govrag.ui.question.duration"
# How a question that got no record ended; a record gives its own outcome.
ENDINGS = ("api_down", "session_busy", "refused", "stream_ended", "api_error")
PLACEHOLDER = "Ask a question about UK passport applications"
RECORD_LABEL = "Applicant record (synthetic)"
RECORDS_UNAVAILABLE = "The records could not be loaded"
EXAMPLES_CAPTION = "Example questions"
DASHBOARDS_CAPTION = "Dashboards"
THEME_CAPTION = "Light or dark: the \u22ee menu, top right."
NEW_CONVERSATION = "New conversation"
ASK_AGAIN = "Ask again"
STEPS_BEFORE_END = "Steps before it ended"
REFUSED = "The API refused the request"
WORKING = "Working on the answer"


@dataclass(frozen=True)
class Pending:
    """A question that a widget's callback set and that this script run sends."""

    question: str
    record_id: str | None


# --- the drawing of blocks ------------------------------------------------------------------------


def draw(blocks: Iterable[Block]) -> None:
    """One Streamlit element for each block, as D6-07 and D6-15 say; anything else is refused.

    Plain text goes to ``st.text`` and tables to ``st.dataframe``, which read no Markdown. The
    Markdown of a ``Markdown`` block is the view's own, made by ``answer_markdown``.
    """
    for block in blocks:
        match block:
            case view.Text(body=body):
                st.text(body)
            case view.Markdown(body=body):
                st.markdown(body)
            case view.Caption(body=body):
                st.caption(body)
            case view.Notice(kind=kind, body=body):
                {"info": st.info, "warning": st.warning}.get(kind, st.error)(body)
            case view.Link(label=name, url=url):
                st.link_button(name, url)
            case view.Table(columns=columns, rows=rows):
                records = [dict(zip(columns, row, strict=True)) for row in rows]
                st.dataframe(records, hide_index=True)
            case view.Json(value=value):
                st.json(value, expanded=False)
            case view.Simulated(line=line, note=note):
                st.badge("SIMULATED", color="orange")
                st.text(line)
                st.caption(note)
            case view.Section(title=title, blocks=inner, expanded=expanded):
                with st.expander(title, expanded=expanded):
                    draw(inner)
            case _:
                raise TypeError(f"not a block of govrag.ui.view: {type(block).__name__}")


def host_header() -> str | None:
    """The Host of the browser's request, or none (AppTest has none)."""
    host = st.context.headers.get("Host")
    return host if isinstance(host, str) else None


# --- the session's state --------------------------------------------------------------------------


def _first_values() -> dict[str, Any]:
    return {
        "history": [],
        "pending": None,
        "reader": None,
        "live": None,
        "streaming": False,
        "cut_off": False,
        "notice": None,
        "restore": None,
        "record_choice": None,
    }


def _start_state() -> None:
    state = st.session_state
    if "session_id" not in state:
        state["session_id"] = new_session_id()
    for key, value in _first_values().items():
        if key not in state:
            state[key] = value


# --- the callbacks, and what a script run does first ----------------------------------------------
# A widget's callback runs before the script, so it is the one place that sets ``pending``.


def _ask(question: str) -> None:
    """Make the question pending, unless one is: a button that a run left drawn does nothing."""
    state = st.session_state
    if state["pending"] is not None:
        return
    state["pending"] = Pending(question, state["record_choice"])
    state["notice"] = None


def _on_input() -> None:
    text = st.session_state.get(INPUT_KEY)
    if isinstance(text, str) and text:
        _ask(text)


def _on_example(example: view.Example) -> None:
    """An example's button: example 3 also chooses its record."""
    if st.session_state["pending"] is not None:
        return  # a button that a run left drawn: it changes neither the question nor the record
    if example.record_id is not None:
        st.session_state["record_choice"] = example.record_id
    _ask(example.question)


def _on_new_conversation() -> None:
    """A new session id and an empty chat; the API's old thread is left to its own limit."""
    state = st.session_state
    state["session_id"] = new_session_id()
    for key, value in _first_values().items():
        if key != "record_choice":
            state[key] = value


def _recover() -> None:
    """Step 3: ``streaming`` still true at the start, with no reader to go on with it, means the
    last run ended inside a stream. The reader is read first: it is cleared last, when a question
    is settled."""
    state = st.session_state
    if state["reader"] is not None or not state["streaming"]:
        return
    live = state["live"] if isinstance(state["live"], Mapping) else {}
    state["history"].append(
        {
            "question": live.get("question", ""),
            "record_id": live.get("record_id"),
            "ending": "stream_ended",
            "steps": list(live.get("steps") or []),
            "incidents": list(live.get("incidents") or []),
            "seconds": None,
        }
    )
    state["streaming"], state["live"], state["pending"], state["cut_off"] = False, None, None, True


def _restore() -> None:
    """Step 4: a question to put back goes into the input before the input is created."""
    state = st.session_state
    if state["restore"] is not None:
        state[INPUT_KEY] = state["restore"]
        state["restore"] = None


# --- the side panel -------------------------------------------------------------------------------


def _records(client: ApiClient) -> list[dict[str, Any]] | None:
    """The fictitious records, or none when the API cannot give them."""
    try:
        return client.records()
    except ApiDown:
        return None


def _chooser(records: list[dict[str, Any]] | None, busy: bool) -> None:
    """The record chooser and, under it, the fields of the chosen record."""
    state = st.session_state
    options: list[str | None] = [None, *(view.record_choices(records) if records else ())]
    chosen = state["record_choice"]
    if chosen is not None and chosen not in options:
        if records is None:
            options.append(chosen)  # the list is not loaded: what was chosen stays chosen
        else:
            state["record_choice"] = None
    chosen = st.selectbox(RECORD_LABEL, options, key="record_choice", disabled=busy)
    if records is None:
        draw((view.Caption(RECORDS_UNAVAILABLE),))
    elif chosen is not None:
        found = next((r for r in records if r.get("record_id") == chosen), None)
        draw(view.record_blocks(found))


def _run_records(history: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [e["record"] for e in history if isinstance(e.get("record"), Mapping)]


def _side_panel(runtime: UiRuntime, client: ApiClient, busy: bool) -> None:
    with st.sidebar:
        ready = client.ready()
        draw(view.readiness_blocks(ready.state, ready.checks))
        _chooser(_records(client), busy)
        st.caption(EXAMPLES_CAPTION)
        for example in view.EXAMPLES:
            st.button(
                example.question,
                key=f"panel_example_{example.number}",
                on_click=_on_example,
                args=(example,),
                disabled=busy,
            )
        st.button(
            NEW_CONVERSATION, key="new_conversation", on_click=_on_new_conversation, disabled=busy
        )
        st.caption(DASHBOARDS_CAPTION)
        draw(view.dashboard_links(view.grafana_base(host_header(), runtime.grafana_url)))
        st.caption(view.session_cost(_run_records(st.session_state["history"])))
        st.caption(THEME_CAPTION)
        # The page's one script, and a static one: it makes dark the first choice (see
        # govrag.ui.theme). No text of a model, the corpus or the API reaches HTML. The frame is as
        # high as its own document, 8 px (the body's margin): shorter, and a browser that shows
        # scrollbars draws one; "content" would leave it 150 px high.
        st.iframe(DARK_FIRST_SCRIPT, height=8)


# --- the chat -------------------------------------------------------------------------------------


def _incident_run_id(incidents: object) -> str | None:
    """The run id that a simulated incident carried, when one did."""
    for incident in incidents if isinstance(incidents, list) else ():
        run_id = incident.get("run_id") if isinstance(incident, Mapping) else None
        if isinstance(run_id, str) and run_id:
            return run_id
    return None


def _failure_blocks(entry: Mapping[str, Any]) -> tuple[Block, ...]:
    """What a question that got no record shows: its own sentence, never a library's text."""
    ending = entry.get("ending")
    failure = entry.get("failure")
    if ending == "api_error":
        return view.error_event_blocks(failure)
    if ending == "refused":
        failure = failure if isinstance(failure, Mapping) else {}
        blocks: list[Block] = [view.Notice("error", REFUSED)]
        blocks.append(view.Text(f"Status: {failure.get('status')}"))
        detail = failure.get("detail")
        if isinstance(detail, str) and detail:
            blocks.append(view.Text(detail))
        return tuple(blocks)
    blocks = [view.Notice("error", view.ENDED_EARLY)]
    run_id = _incident_run_id(entry.get("incidents"))
    if run_id is not None:
        blocks.append(view.Text(f"Run id: {run_id}"))
    return tuple(blocks)


def _steps(label: str, state: str, blocks: tuple[Block, ...], *, expanded: bool) -> None:
    """The steps of a run in a status block; none when the run showed no step."""
    if blocks:
        with st.status(label, expanded=expanded, state=state):
            draw(blocks)


def _retry(question: str, *, busy: bool) -> None:
    """Under the newest question that left no record: ask it again, or begin a new conversation."""
    with st.container(horizontal=True):
        st.button(ASK_AGAIN, key="ask_again", on_click=_ask, args=(question,), disabled=busy)
        st.button(NEW_CONVERSATION, key="restart", on_click=_on_new_conversation, disabled=busy)


def _entry(entry: Mapping[str, Any], *, newest: bool, busy: bool) -> None:
    """A finished question: the user's message, then the run or the failure."""
    question = entry.get("question")
    question = question if isinstance(question, str) else ""
    with st.chat_message("user"):
        draw((view.Text(question),))
    with st.chat_message("assistant"):
        record = entry.get("record")
        if entry.get("ending") == "result" and isinstance(record, Mapping):
            draw(view.run_blocks(record, question, seconds=entry.get("seconds")))
        else:
            steps = view.step_blocks(entry.get("steps"), entry.get("incidents"))
            _steps(STEPS_BEFORE_END, "error", steps, expanded=newest)
            draw(_failure_blocks(entry))
            if newest:
                _retry(question, busy=busy)


def _history(entries: list[Mapping[str, Any]], *, busy: bool) -> None:
    for index, entry in enumerate(entries):
        _entry(entry, newest=index == len(entries) - 1, busy=busy)


def _empty_state(*, busy: bool) -> None:
    """One line on what GovRAG answers, the five examples, one line on the simulation.

    All of it is one block. The browser keeps the elements of the last run until a run replaces
    them one by one, so a running answer that replaced only the first two of seven elements left
    four buttons under it, and a tap on one reran the script. A block is replaced whole.
    """
    with st.container():
        st.markdown(view.EMPTY_STATE[0])
        for example in view.EXAMPLES:
            st.button(
                example.question,
                key=f"empty_example_{example.number}",
                on_click=_on_example,
                args=(example,),
                disabled=busy,
            )
        st.caption(view.EMPTY_STATE[1])


# --- a question -----------------------------------------------------------------------------------


def show_new(
    steps: tuple[Mapping[str, Any], ...], incidents: tuple[Mapping[str, Any], ...]
) -> None:
    """Draw the lines of one new event of the stream, under the lines already drawn."""
    draw(view.step_blocks(steps, incidents))


def _settle(
    ending: str,
    data: Any,
    pending: Pending,
    live: dict[str, Any],
    seconds: float,
    *,
    run_key: str,
) -> None:
    """Keep what the question left. The API down and a busy session leave a sentence and the
    question for the input; every other ending leaves an entry of the history.

    A stop or a rerun can cut a script run off at any access of the session state, so this can be
    called again for the same question, with the same ``run_key``. The entry carries the key and
    is added once. The question is cleared last: a settling that stopped half way leaves it
    pending, and the next script run does it again.
    """
    state = st.session_state
    if ending in ("api_down", "session_busy"):
        state["notice"] = data
        state["restore"] = pending.question
    else:
        entry: dict[str, Any] = {
            "question": pending.question,
            "record_id": pending.record_id,
            "run": run_key,
            "ending": ending,
            "seconds": seconds,
        }
        if ending == "result":
            entry["record"] = data
            state["cut_off"] = False
        else:
            entry["steps"], entry["incidents"] = live["steps"], live["incidents"]
            if ending in ("refused", "api_error"):
                entry["failure"] = data
        history = state["history"]
        if not history or history[-1].get("run") != run_key:
            history.append(entry)
    state["streaming"], state["live"], state["pending"] = False, None, None


def _closed(value: object, words: Mapping[str, str]) -> str:
    """A word of a closed set, or ``unlisted``: a value from the API never becomes a free label."""
    return value if isinstance(value, str) and value in words else UNLISTED


def _id(value: object) -> str | None:
    """An identifier that the log rule accepts, or none."""
    found = label(value) if isinstance(value, str) else UNLISTED
    return None if found == UNLISTED else found


def _report(
    telemetry: Telemetry,
    histogram: Any,
    ending: str,
    data: Any,
    live: dict[str, Any],
    milliseconds: float,
) -> None:
    """The question's one event and one histogram value: ids, outcomes, counts and durations."""
    if ending == "result":
        record = data if isinstance(data, Mapping) else {}
        steps = record.get("steps")
        outcome = _closed(record.get("outcome"), view.OUTCOME_WORDS)
        extra: dict[str, Any] = {
            "run_id": _id(record.get("run_id")),
            "route": _closed(record.get("route"), view.ROUTE_WORDS),
            "steps": len(steps) if isinstance(steps, list) else 0,
        }
        level = "info"
    else:
        outcome = ending
        extra = {"run_id": _id(_incident_run_id(live["incidents"]))}
        level = "warn"
    telemetry.event(QUESTION_EVENT, level=level, outcome=outcome, duration_ms=milliseconds, **extra)
    histogram.record(milliseconds, outcome=outcome)


class RunReader:
    """The run of one question, read on a thread of its own.

    Streamlit stops a script run when the page's connection drops, and reruns it when the page
    comes back, when a widget is touched or when the script asks for it. A stream that a script run
    read would be closed with it, and the answer lost, though the API goes on with the run. So the
    thread reads the stream whatever happens to the script runs, and a script run only draws what
    the reader has so far, taking it up again from ``st.session_state`` when it starts. The thread
    never touches ``st``.

    A script run settles the question under ``lock``, and ``settled`` is set only when the settling
    is complete. A script run that a stop or a rerun cuts off inside it (it raises at its first
    access of the session state) leaves the flag down, and the next one settles. Nothing claims the
    settling for good, so that it is never lost.
    """

    def __init__(self, pending: Pending) -> None:
        self.pending = pending
        self.live: dict[str, Any] = {
            "question": pending.question,
            "record_id": pending.record_id,
            "steps": [],
            "incidents": [],
        }
        self.events: list[tuple[str, dict[str, Any]]] = []  # ("step" or "simulated", data)
        self.done = threading.Event()
        self.ending = "stream_ended"
        self.data: Any = None
        self.milliseconds = 0.0
        self.key = uuid.uuid4().hex  # the entry that this run leaves in the history carries it
        self.lock = threading.Lock()
        self.settled = False

    def start(
        self,
        client: ApiClient,
        telemetry: Telemetry,
        histogram: Any,
        session_id: str,
        cut_off: bool,
    ) -> None:
        """Begin reading. The session's values are given, for the thread must not read ``st``."""
        threading.Thread(
            target=self._read,
            args=(client, telemetry, histogram, session_id, cut_off),
            name="govrag-run-reader",
            daemon=True,
        ).start()

    def _read(
        self,
        client: ApiClient,
        telemetry: Telemetry,
        histogram: Any,
        session_id: str,
        cut_off: bool,
    ) -> None:
        ending, data, milliseconds = "stream_ended", None, 0.0
        events = None
        try:
            begun = time.perf_counter()
            # The context of OpenTelemetry belongs to a thread: the span is opened, and its header
            # taken, here, so that the API's request still joins it.
            with telemetry.span(ASK_SPAN):
                events = client.ask(
                    self.pending.question,
                    session_id=session_id,
                    record_id=self.pending.record_id,
                    headers=telemetry.trace_headers(),
                )
                ending, data = self._outcome(events, cut_off)
                milliseconds = milliseconds_since(begun)
                _report(telemetry, histogram, ending, data, self.live, milliseconds)
        finally:
            # Whatever escapes, the script runs must not wait for ever: the ending stands as far as
            # it was read (``stream_ended`` before that), and the exception goes on to the
            # thread's hook, which logs it.
            self.ending, self.data, self.milliseconds = ending, data, milliseconds
            try:
                if events is not None:
                    events.close()
            finally:
                self.done.set()

    def _outcome(self, events: Iterator[StreamEvent], cut_off: bool) -> tuple[str, Any]:
        """Keep each step and incident as it arrives; say how the question ended, and what it left:
        the record, a failure's data or a sentence."""
        try:
            for event in events:
                if event.kind == "step":
                    self.live["steps"].append(event.data)
                    self.events.append(("step", event.data))
                elif event.kind == "simulated":
                    self.live["incidents"].append(event.data)
                    self.events.append(("simulated", event.data))
                elif event.kind == "result":
                    return "result", event.data
                else:
                    return "api_error", event.data
        except ApiDown as error:
            return "api_down", view.API_DOWN.format(address=error.address)
        except SessionBusy:
            return "session_busy", view.STILL_RUNNING if cut_off else view.BUSY
        except ApiRefused as error:
            return "refused", {"status": error.status, "detail": error.detail}
        except StreamEnded:
            return "stream_ended", None
        return "stream_ended", None


def _answer(
    runtime: UiRuntime, client: ApiClient, pending: Pending, reader: RunReader | None
) -> None:
    """Step 10: the pending question is shown, run and settled; then the page is drawn at rest.

    A question that has no reader gets one. A script run that finds one, after a stop, a rerun or
    a reconnect, takes it up: it draws all its events again, from the first, and goes on with it.
    """
    state = st.session_state
    if reader is None:
        telemetry = runtime.telemetry
        histogram = shared(
            "histogram",
            lambda: telemetry.histogram(
                QUESTION_HISTOGRAM,
                unit="ms",
                description="Time from a question to the end of its run, by outcome",
            ),
        )
        reader = RunReader(pending)
        reader.start(client, telemetry, histogram, state["session_id"], state["cut_off"])
        state["reader"], state["live"], state["streaming"] = reader, reader.live, True
    with st.chat_message("user"):
        draw((view.Text(reader.pending.question),))
    with st.chat_message("assistant"), st.status(WORKING, expanded=True):
        drawn, finished = 0, False
        while not finished:
            # Whether the run is over is read before its events: nothing is added after the end.
            finished = reader.done.wait(0.1)
            count = len(reader.events)
            for kind, data in reader.events[drawn:count]:
                if kind == "step":
                    show_new((data,), ())
                else:
                    show_new((), (data,))
            drawn = count
    # The lock is let go when a stop or a rerun raises inside it, and the flag stays down: the
    # next script run does the settling again.
    with reader.lock:
        if not reader.settled:
            seconds = reader.milliseconds / 1000
            _settle(
                reader.ending, reader.data, reader.pending, reader.live, seconds, run_key=reader.key
            )
            reader.settled = True
    state["reader"] = None
    st.rerun()


def main() -> None:
    st.set_page_config(page_title=TITLE, layout="centered")
    try:
        runtime = current()
    except NotConfigured:
        st.error(NOT_CONFIGURED)
        st.stop()
    st.title(TITLE)
    st.caption(NOTICE)
    _start_state()
    _recover()
    _restore()
    state = st.session_state
    # The reader is read before the pending question. A script run that overlaps this one may
    # settle the question meanwhile: it clears ``pending`` at the end of the settling and the
    # reader after that, so a pending question with no reader here is a new one, never one that was
    # settled as this run began. A reader that is settled counts as none: the script run that was
    # to clear it was cut off first, and the next question must not take it up.
    reader = state["reader"]
    if reader is not None and reader.settled:
        reader = state["reader"] = None
    pending = state["pending"]
    busy = pending is not None
    client = shared("client", lambda: ApiClient(runtime.api_url))
    _side_panel(runtime, client, busy)
    st.chat_input(PLACEHOLDER, key=INPUT_KEY, disabled=busy, on_submit=_on_input)
    _history(state["history"], busy=busy)
    if state["notice"]:
        draw((view.Notice("error", state["notice"]),))
    if not state["history"] and not busy:
        _empty_state(busy=busy)
    if pending is not None:
        _answer(runtime, client, pending, reader)


if __name__ == "__main__":
    from govrag.ui import app as page

    page.main()
