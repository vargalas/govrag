"""The page at rest (plan 06-07, Task 1; tests 1 to 10): the empty state, the side panel and the
drawing of a stored run, through AppTest and the fake API.

Streamlit 1.68's AppTest shows what these tests read: a status block is a ``Status`` with a
``label``, a ``state`` and its children in page order; a link button is a ``LinkButton`` whose
label is its ``value`` and whose address is ``proto.url``; ``st.badge`` is a Markdown element with
the body ``:orange-badge[SIMULATED]``; a chat input of the main area sits in ``at.bottom``, and
``at.chat_input`` finds it. A run that ends in ``st.rerun()`` is followed inside ``run()``.
"""

from __future__ import annotations

import ast
import re
import unicodedata
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from govrag.corpus.sources import ATTRIBUTION, LICENCE_URL, is_corpus_address
from govrag.ui import app, runtime
from govrag.ui.theme import DARK_FIRST_SCRIPT
from govrag.ui.view import (
    API_READY,
    API_SILENT,
    BACKEND_DOWN,
    EMPTY_STATE,
    EXAMPLES,
    FICTITIOUS,
    NO_RUN_YET,
    SECTION_TITLES,
    SIMULATED_NOTE,
    SYNTHETIC,
    Caption,
    Section,
    Simulated,
    Text,
    answer_markdown,
    dashboard_links,
    sections,
    source_blocks,
    step_blocks,
    summary_line,
)
from ui_runs import SENTINELS, hostile, question_of, w3

APP = Path(__file__).resolve().parents[2] / "src" / "govrag" / "ui" / "app.py"
BADGE = ":orange-badge[SIMULATED]"
LOCAL_GRAFANA = "http://127.0.0.1:13000"
SHOWN = ("text", "markdown", "caption")
DETAILS = "Details"


def sequence(block) -> list[tuple[str, str]]:
    """The text, Markdown and caption elements of a block, in the page's order."""
    return [(node.type, node.value) for node in block if node.type in SHOWN]


def elements_of(blocks) -> list[tuple[str, str]]:
    """What the view's step blocks are drawn as: plain text, and a badge, a line and a note."""
    drawn = []
    for block in blocks:
        if isinstance(block, Text):
            drawn.append(("text", block.body))
        elif isinstance(block, Simulated):
            drawn += [("markdown", BADGE), ("text", block.line), ("caption", block.note)]
    return drawn


def shown_by(blocks) -> list[tuple[str, str]]:
    """The text and caption elements that the page draws for these blocks, in order: a fold, such
    as the passage text, is read block by block."""
    drawn = []
    for block in blocks:
        if isinstance(block, Text):
            drawn.append(("text", block.body))
        elif isinstance(block, Caption):
            drawn.append(("caption", block.body))
        elif isinstance(block, Section):
            drawn += shown_by(block.blocks)
    return drawn


def seeded(ui_page, *records, seconds: float = 1.5) -> AppTest:
    """The page with finished questions in its history, one per record."""
    at = ui_page()
    at.session_state["history"] = [
        {
            "question": question_of(record),
            "record_id": None,
            "ending": "result",
            "record": record,
            "seconds": seconds,
        }
        for record in records
    ]
    return at.run()


# --- 1: no runtime ------------------------------------------------------------------------------


def test_01_without_a_runtime_the_page_shows_not_configured_and_nothing_else() -> None:
    runtime.reset()
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert [element.value for element in at.error] == [app.NOT_CONFIGURED]
    assert len(at.exception) == 0
    for found in (at.title, at.caption, at.chat_input, at.button, at.selectbox, at.markdown):
        assert len(found) == 0
    assert len(at.sidebar) == 0


# --- 2: the empty state -------------------------------------------------------------------------


def test_02_the_empty_state_has_two_lines_and_the_five_examples(ui_page) -> None:
    at = ui_page().run()
    assert len(at.exception) == 0
    assert [title.value for title in at.title] == [app.TITLE]
    assert app.NOTICE in [caption.value for caption in at.main.caption]
    shown = [value for _, value in sequence(at.main)]
    for line in EMPTY_STATE:
        assert line in shown
    assert [button.label for button in at.main.button] == [e.question for e in EXAMPLES]
    assert [button.proto.disabled for button in at.main.button] == [False] * 5
    # The two lines stand around the five buttons.
    order = [
        node.label if node.type == "button" else node.value
        for node in at.main
        if node.type in (*SHOWN, "button")
    ]
    assert order.index(EMPTY_STATE[0]) < order.index(EXAMPLES[0].question)
    assert order.index(EXAMPLES[4].question) < order.index(EMPTY_STATE[1])
    (chat_input,) = at.chat_input
    assert chat_input.proto.disabled is False
    assert len(at.chat_message) == 0


def test_02_the_empty_state_is_one_block_that_the_first_message_replaces_whole(ui_page) -> None:
    at = ui_page().run()
    # The browser keeps the elements of the last run until a run replaces them one by one, so a
    # running answer replaces a block whole and leaves no button of the empty state under it.
    # Streamlit 1.68 calls the block that st.container makes a flex_container.
    assert [child.type for child in at.main.children.values()] == [
        "title",
        "caption",
        "flex_container",
    ]
    (empty,) = [child for child in at.main.children.values() if child.type == "flex_container"]
    assert [button.label for button in empty.button] == [e.question for e in EXAMPLES]
    assert [value for _, value in sequence(empty)] == list(EMPTY_STATE)


# --- 3: the side panel --------------------------------------------------------------------------


def test_03_the_side_panel_holds_the_chooser_the_examples_and_the_session(ui_page) -> None:
    at = ui_page().run()
    side = at.sidebar
    assert API_READY in [caption.value for caption in side.caption]
    (chooser,) = side.selectbox
    assert chooser.label == "Applicant record (synthetic)"
    assert chooser.options == ["None", "R-01", "R-02", "R-03"]
    assert chooser.value is None
    assert [button.label for button in side.button] == [
        *(e.question for e in EXAMPLES),
        "New conversation",
    ]
    assert NO_RUN_YET in [caption.value for caption in side.caption]
    assert len(at.exception) == 0


def test_03_the_side_panel_ends_with_the_light_or_dark_note_and_the_one_static_script(
    ui_page,
) -> None:
    at = ui_page().run()
    assert len(at.exception) == 0
    assert app.THEME_CAPTION == "Light or dark: the \u22ee menu, top right."
    panel = list(at.sidebar)
    # After the cost caption, the note; after the note, the frame of the dark-first script.
    assert [(node.type, getattr(node, "value", None)) for node in panel[-3:]] == [
        ("caption", NO_RUN_YET),
        ("caption", app.THEME_CAPTION),
        ("iframe", None),
    ]
    assert panel[-1].proto.srcdoc == DARK_FIRST_SCRIPT
    # It is the only frame of the page: the main area holds none.
    assert [node for node in panel if node.type == "iframe"] == [panel[-1]]
    assert [node for node in at.main if node.type == "iframe"] == []


# --- 4: the dashboard links ---------------------------------------------------------------------


def _dashboards(at: AppTest) -> list[tuple[str, str]]:
    return [(link.value, link.proto.url) for link in at.sidebar.link_button]


def _links(base: str) -> list[tuple[str, str]]:
    return [(link.label, link.url) for link in dashboard_links(base)]


def test_04_the_links_follow_the_host_of_the_page_and_the_override(ui_page, monkeypatch) -> None:
    at = ui_page().run()
    assert _dashboards(at) == _links(LOCAL_GRAFANA)
    assert len(_dashboards(at)) == 3
    host = ".".join(("10", "9", "8", "7"))  # an address of the 10 network, put together at run time
    monkeypatch.setattr(app, "host_header", lambda: f"{host}:8501")
    assert _dashboards(ui_page().run()) == _links(f"http://{host}:13000")
    override = "http://127.0.0.1:19999"
    assert _dashboards(ui_page(grafana_url=override).run()) == _links(override)


# --- 5: the chosen record -----------------------------------------------------------------------


def test_05_choosing_a_record_shows_its_fields_and_none_removes_them(ui_page, fake) -> None:
    at = ui_page().run()
    assert len(at.sidebar.dataframe) == 0
    at.sidebar.selectbox[0].select("R-02").run()
    assert len(at.exception) == 0
    assert FICTITIOUS in [caption.value for caption in at.sidebar.caption]
    (table,) = at.sidebar.dataframe
    fields = dict(zip(table.value["field"], table.value["value"], strict=True))
    record = fake.records[1]
    assert fields["Record"] == "R-02"
    assert fields["Label"] == record["label"]
    assert fields["Date of birth"] == record["date_of_birth"]
    at.sidebar.selectbox[0].select(None).run()
    assert FICTITIOUS not in [caption.value for caption in at.sidebar.caption]
    assert len(at.sidebar.dataframe) == 0


# --- 6: a finished run --------------------------------------------------------------------------


def test_06_a_finished_run_is_drawn_block_by_block(ui_page) -> None:
    record = w3()
    at = seeded(ui_page, record)
    assert len(at.exception) == 0
    user, assistant = at.chat_message
    assert [text.value for text in user.text] == [question_of(record)]
    assert len(assistant.status) == 0
    assert answer_markdown(record["answer"]) in [item.value for item in assistant.markdown]
    # Everything else is in Details, in this order: the sources, the licence line, the summary line,
    # the step lines with their incidents, and the seven folded sections.
    (details,) = [item for item in assistant.expander if item.label == DETAILS]
    steps = elements_of(step_blocks(record["steps"], record["simulated_events"]))
    lines = [*shown_by(source_blocks(record)), ("text", summary_line(record, seconds=1.5)), *steps]
    assert sequence(details)[: len(lines)] == lines
    assert sum(1 for kind, value in steps if kind == "markdown" and value == BADGE) == 4
    assert sum(1 for kind, value in steps if kind == "caption" and value == SIMULATED_NOTE) == 4
    assert len(record["steps"]) == 10 and len(steps) == 10 + 4 * 3
    # A link button for each cited passage, and the cited tool result with its label.
    passage_addresses = [c["address"] for c in record["citations"] if "chunk_id" in c]
    assert passage_addresses
    links = [button.proto.url for button in details.link_button]
    for address in passage_addresses:
        assert address in links
    assert SYNTHETIC in [caption.value for caption in details.caption]
    assert "[T1] Tool: document check" in [text.value for text in details.text]
    assert len(details.json) >= 2
    # The licence line has its button after the sources, and both stand again inside "Retrieved
    # passages".
    (passages,) = [item for item in details.expander if item.label == "Retrieved passages"]
    assert ATTRIBUTION in [text.value for text in passages.text]
    assert LICENCE_URL in [button.proto.url for button in passages.link_button]
    assert links.count(LICENCE_URL) == 2
    # The seven sections, all folded.
    folded = [item for item in details.expander if item.label in SECTION_TITLES]
    assert [item.label for item in folded] == [section.title for section in sections(record)]
    assert len(folded) == 7
    assert all(item.proto.expanded is False for item in assistant.expander)


def test_06_a_finished_answer_is_the_answer_and_one_collapsed_details_fold(ui_page) -> None:
    record = w3()
    at = seeded(ui_page, record)
    assert len(at.exception) == 0
    _, assistant = at.chat_message
    assert len(assistant.status) == 0
    # The message has one fold at its top level, Details, collapsed, and it comes last.
    top = list(assistant.children.values())
    assert [child.label for child in top if child.type == "expander"] == [DETAILS]
    details = top[-1]
    assert details.type == "expander" and details.label == DETAILS
    assert details.proto.expanded is False
    # Details holds the sources, the licence line with its button, the summary line, the step lines
    # and the seven folded sections.
    assert [item.label for item in details.expander if item.label in SECTION_TITLES] == list(
        SECTION_TITLES
    )
    assert len(details.dataframe) == 5
    assert sum(1 for button in details.link_button if button.proto.url == LICENCE_URL) == 2
    # Nothing of that is outside it: no source line, no "Open the page on GOV.UK", no licence line
    # and no summary line. The message holds the answer blocks, here the answer alone.
    outside = [node for child in top if child is not details for node in child]
    assert [(node.type, getattr(node, "value", None)) for node in outside] == [
        ("markdown", answer_markdown(record["answer"]))
    ]


# --- 7: a hostile run ---------------------------------------------------------------------------


def test_07_a_hostile_run_shows_nothing_active(ui_page) -> None:
    record = hostile()
    at = seeded(ui_page, record)
    assert len(at.exception) == 0
    answer = answer_markdown(record["answer"])
    assert answer in [item.value for item in at.markdown]
    for item in [*at.markdown, *at.caption]:
        assert item.value in (answer, BADGE) or not any(s in item.value for s in SENTINELS), (
            item.value
        )
    for alert in [*at.info, *at.warning, *at.error]:
        assert not any(sentinel in alert.value for sentinel in SENTINELS)
    dashboards = {link.url for link in dashboard_links(LOCAL_GRAFANA)}
    addresses = [button.proto.url for button in at.link_button]
    assert addresses
    for address in addresses:
        assert is_corpus_address(address) or address in dashboards or address == LICENCE_URL
    assert len(at.html) == 0


# --- 8: the one way of model text onto the page, and the one static script ---------------------


def test_08_the_page_holds_no_html_no_write_and_one_static_frame() -> None:
    source = APP.read_text()
    tree = ast.parse(source)
    keywords = {
        kw.arg for node in ast.walk(tree) if isinstance(node, ast.Call) for kw in node.keywords
    }
    assert "unsafe_allow_html" not in keywords
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not attributes & {"write", "unsafe_allow_html", "html"}
    # The one frame is the dark-first script, a constant of govrag.ui.theme that holds no model
    # text, in ``st.iframe``: ``st.html`` and the deprecated ``streamlit.components.v1`` are not
    # used. The frame is 8 px high, the height of its own document (the body's margin): a shorter
    # one shows a scrollbar in a browser that has them, and "content" leaves 150 px of gap.
    frame_calls = [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "st.iframe"
    ]
    assert frame_calls == ["st.iframe(DARK_FIRST_SCRIPT, height=8)"]
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported |= {f"{node.module}.{alias.name}" for alias in node.names}
    assert not {name for name in imported if "components" in name}
    assert "govrag.ui.theme.DARK_FIRST_SCRIPT" in imported
    code = [line.strip() for line in source.splitlines() if not line.lstrip().startswith("#")]
    for word in ("unsafe_allow_html", "st.html(", "st.write(", "components"):
        assert not [line for line in code if word in line], word
    assert [line for line in code if "iframe" in line] == [
        "st.iframe(DARK_FIRST_SCRIPT, height=8)",
    ]


# --- 9: what cannot be loaded -------------------------------------------------------------------


def test_09_records_that_cannot_be_loaded_leave_the_chooser_with_none(ui_page, fake) -> None:
    fake.records_reply = (500, {"detail": "boom"})
    at = ui_page().run()
    assert len(at.exception) == 0
    assert at.sidebar.selectbox[0].options == ["None"]
    assert "The records could not be loaded" in [c.value for c in at.sidebar.caption]
    assert len(at.main.button) == 5


def test_09_a_failed_database_check_says_that_the_backend_is_unavailable(ui_page, fake) -> None:
    checks = {"database": "failed", "index": "ok", "chat_models": "ok", "embed_models": "ok"}
    fake.ready = (503, {"status": "not_ready", "checks": checks})
    at = ui_page().run()
    assert len(at.exception) == 0
    assert BACKEND_DOWN in [alert.value for alert in at.sidebar.error]
    assert "Failed checks: database" in [text.value for text in at.sidebar.text]


def test_09_an_api_that_does_not_answer_still_leaves_the_empty_state(ui_page, dead_url) -> None:
    at = ui_page(api_url=dead_url).run()
    assert len(at.exception) == 0
    assert API_SILENT in [alert.value for alert in at.sidebar.error]
    assert at.sidebar.selectbox[0].options == ["None"]
    assert "The records could not be loaded" in [c.value for c in at.sidebar.caption]
    assert [button.label for button in at.main.button] == [e.question for e in EXAMPLES]


# --- 10: draw, the page's layout and its labels -------------------------------------------------


def test_10_draw_raises_type_error_for_a_value_that_is_no_block() -> None:
    with pytest.raises(TypeError):
        app.draw(["not a block"])
    with pytest.raises(TypeError):
        app.draw([42])


def test_10_the_page_is_centred_and_has_its_title(ui_page, monkeypatch) -> None:
    calls: list[dict] = []
    original = st.set_page_config

    def recording(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(st, "set_page_config", recording)
    ui_page().run()
    assert len(calls) == 1
    assert calls[0]["layout"] == "centered"
    assert calls[0]["page_title"] == app.TITLE


def test_10_no_label_holds_a_material_icon_or_an_emoji() -> None:
    tree = ast.parse(APP.read_text())
    strings = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert strings
    for text in strings:
        assert ":material" not in text, text
        assert not re.search(r":[A-Za-z0-9_+-]+:", text), text
        symbols = [ch for ch in text if unicodedata.category(ch) == "So" or ord(ch) >= 0x1F000]
        assert not symbols, text
