"""A Content API reply to the text of one page (plan 04-02, Task 2; D4-03, D4-04).

Tests 23 to 31, default suite. Every reply is invented, through tests/corpus_helpers.py: no text of
a published page stands here. ``SENTINEL`` stands in a reply wherever a test checks that an error
or a shape line holds no value of the reply. Characters that an editor could change on saving are
written as escapes.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable
from typing import Any

import pytest

from corpus_helpers import body_reply, guide_reply, start_page_reply
from govrag.corpus.html_text import HtmlTextError
from govrag.corpus.pages import (
    CONVERTED_KEYS,
    IGNORED_KEYS,
    PageShapeError,
    Part,
    page_from_reply,
    shape_of,
)

PATH = "/made-up-answer"
WHERE = f"{PATH} (schema answer, document type answer)"
GUIDE_PATH = "/made-up-guide"
GUIDE_WHERE = f"{GUIDE_PATH} (schema guide, document type guide)"
START_PATH = "/made-up-start"
TITLE = "Made-up title"
SENTINEL = "sentinel-page-text"


def _answer(details: Any, **top: Any) -> dict[str, Any]:
    """A reply of the schema ``answer`` at ``PATH`` with the given ``details``."""
    reply = body_reply(PATH, TITLE, "<p>Made-up text.</p>")
    reply["details"] = details
    reply.update(top)
    return reply


def _part(slug: str = "made-up-part", title: str = "Made-up part", **changes: Any) -> dict:
    part: dict[str, Any] = {"slug": slug, "title": title, "body": "<p>Made-up part text.</p>"}
    part.update(changes)
    return part


# --- tests 23 to 25: the three shapes ------------------------------------------------------------


def test_23_a_guide_gives_its_part_line_then_the_lines_of_each_part_in_order() -> None:
    reply = guide_reply(
        GUIDE_PATH,
        "  Made-up\n café guide ",
        [
            (
                "made-up-first",
                " Made-up first\tpart ",
                "<p>First made-up text.</p><ul><li>made-up item</li></ul>",
            ),
            (
                "made-up-second",
                "Made-up second part",
                "<h2>Made-up heading</h2><p>Second text.</p>",
            ),
        ],
    )
    page = page_from_reply(reply, path=GUIDE_PATH)
    assert page.lines == (
        "# Made-up first part",
        "First made-up text.",
        "- made-up item",
        "# Made-up second part",
        "## Made-up heading",
        "Second text.",
    )
    assert page.parts == (
        Part("made-up-first", "Made-up first part"),
        Part("made-up-second", "Made-up second part"),
    )
    assert page.title == "Made-up café guide"
    assert unicodedata.is_normalized("NFC", page.title)


def test_23_a_part_body_may_be_a_list_of_content_types_like_details_body() -> None:
    body = [
        {"content_type": "text/govspeak", "content": f"{SENTINEL} govspeak"},
        {"content_type": "text/html", "content": "<p>From the HTML entry.</p>"},
    ]
    reply = guide_reply(GUIDE_PATH, TITLE, [("made-up-part", "Made-up part", body)])
    assert page_from_reply(reply, path=GUIDE_PATH).lines == (
        "# Made-up part",
        "From the HTML entry.",
    )


def test_24_a_body_gives_its_lines_and_no_part() -> None:
    reply = body_reply(PATH, TITLE, "<p>Made-up one.</p><h3>Made-up two</h3><p>Made-up three.</p>")
    page = page_from_reply(reply, path=PATH)
    assert page.lines == ("Made-up one.", "### Made-up two", "Made-up three.")
    assert page.parts == ()
    assert [line for line in page.lines if line.startswith("# ")] == []
    assert page.title == TITLE


def test_24_a_body_as_a_list_of_content_types_gives_its_text_html_entry() -> None:
    body = [
        {"content_type": "text/govspeak", "content": f"## {SENTINEL}"},
        {"content_type": "text/html", "content": "<p>From the HTML entry.</p>"},
    ]
    page = page_from_reply(body_reply(PATH, TITLE, body), path=PATH)
    assert page.lines == ("From the HTML entry.",)
    assert page.parts == ()


def test_25_a_start_page_gives_its_introduction_more_information_then_other_ways_to_apply() -> None:
    reply = start_page_reply(
        START_PATH,
        TITLE,
        "<p>Made-up introduction.</p>",
        "<h2>Made-up before you start</h2><p>Made-up more.</p>",
        "<p>Made-up other way.</p>",
    )
    assert page_from_reply(reply, path=START_PATH).lines == (
        "Made-up introduction.",
        "## Made-up before you start",
        "Made-up more.",
        "## Other ways to apply",
        "Made-up other way.",
    )


@pytest.mark.parametrize("other_ways", [None, "", "<p> </p>"], ids=["no-key", "empty", "no-line"])
def test_25_without_other_ways_to_apply_there_is_no_such_heading(other_ways: Any) -> None:
    reply = start_page_reply(
        START_PATH, TITLE, "<p>Made-up introduction.</p>", "<p>Made-up more.</p>", other_ways
    )
    assert page_from_reply(reply, path=START_PATH).lines == (
        "Made-up introduction.",
        "Made-up more.",
    )


def test_25_a_start_page_without_an_introduction_starts_with_more_information() -> None:
    reply = start_page_reply(
        START_PATH, TITLE, None, "<p>Made-up more.</p>", "<p>Made-up other way.</p>"
    )
    assert page_from_reply(reply, path=START_PATH).lines == (
        "Made-up more.",
        "## Other ways to apply",
        "Made-up other way.",
    )


# --- tests 26 and 27: the closed rules -----------------------------------------------------------

UNKNOWN_MARKUP: dict[str, Any] = {
    "string": f"<p>{SENTINEL}</p>",
    "list": ["made-up plain", f"<div class='made-up'>{SENTINEL}</div>"],
    "object": {"inner": {"deeper": f"<span>{SENTINEL}</span>"}},
    "list-of-objects": [{"made_up": f"<br>{SENTINEL}"}],
}


@pytest.mark.parametrize("name", list(UNKNOWN_MARKUP))
def test_26_another_key_with_markup_refuses_the_page_by_path_schema_and_key(name: str) -> None:
    reply = body_reply(PATH, TITLE, "<p>Made-up kept.</p>")
    reply["details"]["extra_notes"] = UNKNOWN_MARKUP[name]
    with pytest.raises(PageShapeError) as caught:
        page_from_reply(reply, path=PATH)
    message = str(caught.value)
    assert message == f"{WHERE}: details holds markup under keys that no rule converts: extra_notes"
    assert SENTINEL not in message


REPLIES_OF_EVERY_SHAPE: dict[str, Callable[[], dict[str, Any]]] = {
    "guide": lambda: guide_reply(PATH, TITLE, [("made-up-part", "Made-up part", "<p>x</p>")]),
    "body": lambda: body_reply(PATH, TITLE, "<p>Made-up text.</p>"),
    "start-page": lambda: start_page_reply(PATH, TITLE, "<p>x</p>", None, None),
    "no-text": lambda: _answer({}),
}


@pytest.mark.parametrize("shape", list(REPLIES_OF_EVERY_SHAPE))
def test_26_the_check_runs_on_every_reply_before_the_text_and_names_the_keys_in_order(
    shape: str,
) -> None:
    reply = REPLIES_OF_EVERY_SHAPE[shape]()
    reply["details"]["zeta_notes"] = f"<p>{SENTINEL}</p>"
    reply["details"]["alpha_notes"] = f"<b>{SENTINEL}</b>"
    with pytest.raises(PageShapeError) as caught:
        page_from_reply(reply, path=PATH)
    message = str(caught.value)
    assert message.startswith(f"{PATH} (schema ")
    assert message.endswith(
        "details holds markup under keys that no rule converts: alpha_notes, zeta_notes"
    )
    assert SENTINEL not in message


def test_26_a_name_that_is_not_lower_case_letters_digits_and_underscores_is_not_shown() -> None:
    reply = body_reply(PATH, TITLE, "<p>Made-up kept.</p>")
    reply["schema_name"] = f"{SENTINEL} Schema"
    reply["details"][f"{SENTINEL} key"] = "<p>made-up</p>"
    reply["details"]["Capital_Key"] = "<p>made-up</p>"
    with pytest.raises(PageShapeError) as caught:
        page_from_reply(reply, path=PATH)
    assert str(caught.value) == (
        f"{PATH} (schema (not shown), document type answer): details holds markup under keys "
        "that no rule converts: 2 keys whose names are not shown"
    )


def test_26_a_part_with_another_key_with_markup_refuses_the_page() -> None:
    reply = guide_reply(GUIDE_PATH, TITLE, [("made-up-part", "Made-up part", "<p>x</p>")])
    reply["details"]["parts"][0]["summary"] = f"<p>{SENTINEL}</p>"
    reply["details"]["parts"][0]["position"] = 1
    with pytest.raises(PageShapeError) as caught:
        page_from_reply(reply, path=GUIDE_PATH)
    assert str(caught.value) == (
        f"{GUIDE_WHERE}: details.parts[0] holds markup under keys that no rule converts: summary"
    )


def test_27_the_two_lists_as_built() -> None:
    assert CONVERTED_KEYS == (
        "parts",
        "body",
        "introductory_paragraph",
        "more_information",
        "other_ways_to_apply",
    )
    assert IGNORED_KEYS == ("headings",)


def test_27_an_ignored_key_with_markup_and_keys_without_markup_are_skipped() -> None:
    plain = {
        "headings": f"<ol><li><a href='#made-up'>{SENTINEL}</a></li></ol>",
        "made_up_date": "2026-01-02T03:04:05.000+00:00",
        "made_up_labels": ["made-up plain one", "made-up plain two"],
        "made_up_object": {"inner": "made-up plain", "deeper": {"list": ["made-up plain"]}},
        "made_up_comparison": "a < b and c > d",
        "made_up_number": 3,
        "made_up_flag": True,
        "made_up_nothing": None,
    }
    for reply, path, lines in (
        (body_reply(PATH, TITLE, "<p>Made-up kept.</p>"), PATH, ("Made-up kept.",)),
        (
            guide_reply(GUIDE_PATH, TITLE, [("made-up-part", "Made-up part", "<p>Kept.</p>")]),
            GUIDE_PATH,
            ("# Made-up part", "Kept."),
        ),
    ):
        reply["details"].update(plain)
        assert page_from_reply(reply, path=path).lines == lines


# --- tests 28 and 29: what is refused ------------------------------------------------------------


def _without_details() -> dict[str, Any]:
    reply = body_reply(PATH, TITLE, "<p>Made-up text.</p>")
    del reply["details"]
    return reply


NO_BODY: dict[str, Callable[[], dict[str, Any]]] = {
    "no-details": _without_details,
    "details-not-an-object": lambda: _answer([f"<p>{SENTINEL}</p>"]),
    "empty-details": lambda: _answer({}),
    "empty-parts": lambda: _answer({"parts": []}),
    "empty-body": lambda: _answer({"body": ""}),
    "empty-body-list": lambda: _answer({"body": []}),
    "body-without-a-line": lambda: _answer(
        {"body": f"<p> </p><img src='made-up.png' alt='{SENTINEL}'>"}
    ),
    "start-page-without-a-line": lambda: _answer(
        {"introductory_paragraph": "<p> </p>", "more_information": ""}
    ),
    "part-without-a-line": lambda: _answer(
        {"parts": [_part("made-up-a"), _part("made-up-b", body=f"<script>{SENTINEL}</script>")]}
    ),
    "part-without-body": lambda: _answer({"parts": [{"slug": "made-up-a", "title": "A"}]}),
    "part-with-an-empty-body": lambda: _answer({"parts": [_part(body="")]}),
}


@pytest.mark.parametrize("name", list(NO_BODY))
def test_28_a_reply_without_text_has_no_body(name: str) -> None:
    with pytest.raises(PageShapeError) as caught:
        page_from_reply(NO_BODY[name](), path=PATH)
    message = str(caught.value)
    assert message.startswith(f"{WHERE}: ")
    assert "has no body" in message
    assert SENTINEL not in message


# Each case: a reply at PATH of the schema answer, and the rule the message names after WHERE.
REFUSED: dict[str, tuple[Callable[[], dict[str, Any]], str]] = {
    "parts-and-body": (
        lambda: _answer({"parts": [_part()], "body": f"<p>{SENTINEL}</p>"}),
        "details holds parts and body, and a page is read in one shape only",
    ),
    "body-and-a-start-page-key": (
        lambda: _answer({"body": "<p>x</p>", "introductory_paragraph": f"<p>{SENTINEL}</p>"}),
        "details holds body and the keys of a start page, and a page is read in one shape only",
    ),
    "parts-and-a-start-page-key": (
        lambda: _answer({"parts": [_part()], "other_ways_to_apply": f"<p>{SENTINEL}</p>"}),
        "details holds parts and the keys of a start page, and a page is read in one shape only",
    ),
    "part-without-a-slug": (
        lambda: _answer({"parts": [{"title": "A", "body": "<p>x</p>"}]}),
        "details.parts[0].slug is missing or is not lower-case letters, digits and hyphens",
    ),
    "slug-with-a-capital-letter": (
        lambda: _answer({"parts": [_part("Made-up-part")]}),
        "details.parts[0].slug is missing or is not lower-case letters, digits and hyphens",
    ),
    "slug-with-a-space": (
        lambda: _answer({"parts": [_part("made up")]}),
        "details.parts[0].slug is missing or is not lower-case letters, digits and hyphens",
    ),
    "two-parts-with-one-slug": (
        lambda: _answer({"parts": [_part("made-up-a"), _part("made-up-a", "Made-up other")]}),
        "details.parts[1].slug repeats the slug of an earlier part",
    ),
    "missing-title": (
        lambda: {
            key: value for key, value in _answer({"body": "<p>x</p>"}).items() if key != "title"
        },
        "title is missing or blank",
    ),
    "blank-title": (
        lambda: _answer({"body": "<p>x</p>"}, title=" \n ​ "),
        "title is missing or blank",
    ),
    "title-that-is-not-text": (
        lambda: _answer({"body": "<p>x</p>"}, title=["Made-up"]),
        "title is missing or blank",
    ),
    "title-with-markup": (
        lambda: _answer({"body": "<p>x</p>"}, title=f"<b>{SENTINEL}</b>"),
        "title holds markup",
    ),
    "part-without-a-title": (
        lambda: _answer({"parts": [{"slug": "made-up-a", "body": "<p>x</p>"}]}),
        "details.parts[0].title is missing or blank",
    ),
    "part-with-a-blank-title": (
        lambda: _answer({"parts": [_part(title="  ")]}),
        "details.parts[0].title is missing or blank",
    ),
    "part-title-with-markup": (
        lambda: _answer({"parts": [_part(title=f"<i>{SENTINEL}</i>")]}),
        "details.parts[0].title holds markup",
    ),
    "part-that-is-not-an-object": (
        lambda: _answer({"parts": [f"<p>{SENTINEL}</p>"]}),
        "details.parts[0] is not an object",
    ),
    "parts-that-are-not-a-list": (
        lambda: _answer({"parts": f"<p>{SENTINEL}</p>"}),
        "details.parts is not a list of parts",
    ),
    "base-path-of-another-page": (
        lambda: _answer({"body": "<p>x</p>"}, base_path="/made-up-other"),
        "base_path is not the path of the page",
    ),
    "base-path-missing": (
        lambda: {
            key: value for key, value in _answer({"body": "<p>x</p>"}).items() if key != "base_path"
        },
        "base_path is not the path of the page",
    ),
    "body-list-without-html": (
        lambda: _answer({"body": [{"content_type": "text/govspeak", "content": SENTINEL}]}),
        "details.body is not a list of content types with exactly one text/html entry",
    ),
    "body-list-with-two-html-entries": (
        lambda: _answer(
            {
                "body": [
                    {"content_type": "text/html", "content": "<p>x</p>"},
                    {"content_type": "text/html", "content": f"<p>{SENTINEL}</p>"},
                ]
            }
        ),
        "details.body is not a list of content types with exactly one text/html entry",
    ),
    "body-of-another-type": (
        lambda: _answer({"body": {"html": f"<p>{SENTINEL}</p>"}}),
        "details.body is neither HTML nor a list of content types",
    ),
    "start-page-key-of-another-type": (
        lambda: _answer({"more_information": 7}),
        "details.more_information is neither HTML nor a list of content types",
    ),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_29_a_reply_of_a_shape_the_rules_do_not_know_is_refused(name: str) -> None:
    build, rule = REFUSED[name]
    with pytest.raises(PageShapeError) as caught:
        page_from_reply(build(), path=PATH)
    message = str(caught.value)
    assert message == f"{WHERE}: {rule}"
    assert SENTINEL not in message


def test_29_a_reply_that_is_not_an_object_is_refused() -> None:
    with pytest.raises(PageShapeError) as caught:
        page_from_reply([SENTINEL], path=PATH)
    assert str(caught.value) == f"{PATH}: the reply is not a JSON object"


def test_29_a_line_that_starts_with_the_part_mark_is_refused_with_its_key_and_no_text() -> None:
    for reply, key in (
        (_answer({"body": f"<p># {SENTINEL}</p>"}), "details.body"),
        (_answer({"parts": [_part(body=f"<p># {SENTINEL}</p>")]}), "details.parts[0].body"),
        (_answer({"other_ways_to_apply": f"<p># {SENTINEL}</p>"}), "details.other_ways_to_apply"),
    ):
        with pytest.raises(HtmlTextError) as caught:
            page_from_reply(reply, path=PATH)
        message = str(caught.value)
        assert message.startswith(f"{WHERE}: {key}: ")
        assert SENTINEL not in message


# --- test 30: the two dates ----------------------------------------------------------------------

DATE_TIMES = (
    "2026-01-02T03:04:05.000+00:00",
    "2026-01-02T03:04:05Z",
    "2026-01-02T03:04:05+01:00",
    "2026-01-02T03:04:05.123456789-05:30",
)
NOT_DATE_TIMES = (
    "2026-01-02",
    "2026-01-02T03:04",
    "2026-01-02T03:04:05",
    "2026-01-02 03:04:05Z",
    "20260102T030405Z",
    "2026-13-02T03:04:05Z",
    "２０２６-01-02T03:04:05Z",
    SENTINEL,
    "",
    20260102,
    None,
    ["2026-01-02T03:04:05Z"],
    {"at": "2026-01-02T03:04:05Z"},
)


@pytest.mark.parametrize("value", DATE_TIMES)
def test_30_a_date_time_string_is_kept_as_it_is(value: str) -> None:
    reply = body_reply(PATH, TITLE, "<p>x</p>")
    reply["public_updated_at"] = value
    reply["updated_at"] = "2026-12-01T00:00:00.000+00:00"
    page = page_from_reply(reply, path=PATH)
    assert page.public_updated_at == value
    assert page.updated_at == "2026-12-01T00:00:00.000+00:00"


@pytest.mark.parametrize("value", NOT_DATE_TIMES)
def test_30_anything_else_is_none(value: Any) -> None:
    reply = body_reply(PATH, TITLE, "<p>x</p>")
    reply["public_updated_at"] = value
    reply["updated_at"] = value
    page = page_from_reply(reply, path=PATH)
    assert page.public_updated_at is None
    assert page.updated_at is None


def test_30_missing_dates_are_none() -> None:
    reply = body_reply(PATH, TITLE, "<p>x</p>")
    del reply["public_updated_at"]
    del reply["updated_at"]
    page = page_from_reply(reply, path=PATH)
    assert (page.public_updated_at, page.updated_at) == (None, None)


# --- test 31: the shape of a reply ---------------------------------------------------------------


def test_31_shape_of_names_the_schema_the_document_type_and_the_details_keys_only() -> None:
    reply = guide_reply(
        GUIDE_PATH,
        f"{SENTINEL} title",
        [("made-up-part", f"{SENTINEL} part", f"<p>{SENTINEL}</p>")],
    )
    reply["description"] = SENTINEL
    reply["details"].update(
        {
            "zeta_key": SENTINEL,
            "headings": f"<p>{SENTINEL}</p>",
            "alpha_key": [SENTINEL],
            "made_up_number": 7,
        }
    )
    text = shape_of(reply)
    assert text == (
        "schema guide, document type guide, details keys: "
        "alpha_key, headings, made_up_number, parts, zeta_key"
    )
    assert SENTINEL not in text


def test_31_a_name_that_is_not_safe_is_not_shown() -> None:
    reply = body_reply(PATH, TITLE, "<p>x</p>")
    reply["schema_name"] = f"{SENTINEL} Schema"
    del reply["document_type"]
    reply["details"][f"{SENTINEL}-key"] = "made-up plain"
    reply["details"]["Capital_Key"] = "made-up plain"
    reply["details"]["k" * 65] = "made-up plain"
    text = shape_of(reply)
    assert text == (
        "schema (not shown), document type (none), details keys: "
        "body, 3 keys whose names are not shown"
    )
    assert SENTINEL not in text


def test_31_a_reply_without_details_or_that_is_not_an_object() -> None:
    reply = body_reply(PATH, TITLE, "<p>x</p>")
    del reply["details"]
    assert shape_of(reply) == "schema answer, document type answer, details keys: (none)"
    reply["details"] = [SENTINEL]
    assert shape_of(reply) == "schema answer, document type answer, details keys: (not an object)"
    reply["details"] = {}
    assert shape_of(reply) == "schema answer, document type answer, details keys: (none)"
    assert shape_of([SENTINEL]) == "not a JSON object"
