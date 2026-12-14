"""HTML to the lines of a page text (plan 04-02, Task 1; D4-04, D4-32, D4-34).

Tests 8 to 22, default suite. Every fixture is hand-written and invented: no text of a published
page stands here. Characters that an editor could change on saving (no-break space, U+2028,
zero-width space, byte order mark, decomposed letters) are written as escapes.
"""

from __future__ import annotations

import ast
import re
import sys
import unicodedata
from pathlib import Path

import pytest

from govrag.corpus.html_text import HtmlTextError, html_to_lines

ROOT = Path(__file__).resolve().parents[2]
HTML_TEXT = ROOT / "src" / "govrag" / "corpus" / "html_text.py"

# --- fixtures, one per test; test 21 joins them -------------------------------------------------

PARAGRAPHS = (
    "<p>First   made-up\n  paragraph\twith\r\nbreaks.</p>"
    "<p>Second made-up paragraph</p>"
    "<p>Pies &amp; peas cost &pound;5 &#8211; or &#x20AC;6 &lt; 7.</p>"
)
PARAGRAPH_LINES = [
    "First made-up paragraph with breaks.",
    "Second made-up paragraph",
    "Pies & peas cost £5 – or €6 < 7.",
]

HEADINGS = (
    "<h1>Made-up level one</h1><h2>Made-up level two</h2><h3>Made-up level three</h3>"
    "<h4>Made-up level four</h4><h5>Made-up level five</h5><h6>Made-up level six</h6>"
    "<h2>  </h2><h3><span></span><img src='made-up.png' alt='made-up-alt'></h3>"
    "<p>after the headings</p>"
)
HEADING_LINES = [
    "## Made-up level one",
    "## Made-up level two",
    "### Made-up level three",
    "### Made-up level four",
    "### Made-up level five",
    "### Made-up level six",
    "after the headings",
]

LISTS = (
    "<ul><li>a</li><li>b<ul><li>c</li></ul></li></ul>"
    "<ol><li>one</li><li>two<ol><li>three</li></ol></li></ol>"
    "<ul><li><p>made-up first</p><p>made-up second</p></li></ul>"
    "<ul><li>top<ul><li>middle<ol><li>deep</li></ol>middle again</li></ul>top again</li>"
    "<li>next</li></ul>"
    "<ul>\n  <li>\n    <p>spaced</p>\n  </li>\n  <li>out</li>\n</ul>"
    "<ul><li><ul><li>only nested</li></ul></li></ul>"
)
LIST_LINES = [
    "- a",
    "- b",
    "  - c",
    "- one",
    "- two",
    "  - three",
    "- made-up first made-up second",
    "- top",
    "  - middle",
    "    - deep",
    "  - middle again",
    "- top again",
    "- next",
    "- spaced",
    "- out",
    "  - only nested",
]

TABLE = (
    "<table><caption>Made-up fees</caption>"
    "<thead><tr><th></th><th>Apply online</th><th>Apply by paper form</th></tr></thead>"
    "<tbody>"
    "<tr><td>Made-up adult item</td><td>£10</td><td>£12.50</td></tr>"
    "<tr><td><p>Made-up</p><p>two paragraphs</p></td><td>made-up<br>break</td>"
    "<td><ul><li>x</li><li>y</li></ul></td></tr>"
    "<tr><td></td><td> </td><td><img src='made-up.png' alt='made-up-alt'></td></tr>"
    "</tbody></table>"
    "<table>\n<thead>\n<tr>\n<th>left</th>\n<th>right</th>\n</tr>\n</thead>\n"
    "<tbody>\n<tr>\n<td>1</td>\n<td>2</td>\n</tr>\n</tbody>\n</table>"
)
TABLE_LINES = [
    "Made-up fees",
    "| Apply online | Apply by paper form",
    "Made-up adult item | £10 | £12.50",
    "Made-up two paragraphs | made-up break | x y",
    "left | right",
    "1 | 2",
]

LINKS = (
    '<p>Read the <a href="https://example.invalid/made-up-target" title="made-up-title">'
    "made-up guidance</a> first.</p>"
    '<p><a href="https://example.invalid/made-up-image-link">'
    '<img src="made-up-picture.png" alt="made-up-alt"></a></p>'
    '<p><abbr title="made-up-expansion">MUA</abbr> and '
    '<span class="made-up-class" data-x="made-up-data">text</span></p>'
)
LINK_LINES = ["Read the made-up guidance first.", "MUA and text"]
ATTRIBUTE_VALUES = (
    "example.invalid",
    "made-up-target",
    "made-up-title",
    "made-up-image-link",
    "made-up-picture",
    "made-up-alt",
    "made-up-expansion",
    "made-up-class",
    "made-up-data",
)

# Every dropped fragment holds the word "dropped"; nothing else in the fixtures does.
DROPPED = {
    "img": '<img src="made-up.png" alt="dropped alt">',
    "figure": (
        '<figure><img src="made-up.png" alt=""><figcaption>dropped caption</figcaption></figure>'
    ),
    "script": '<script>document.write("<p>dropped script</p> &amp;");</script>',
    "script-self-closed": '<script src="made-up.js"/>dropped self-closed script</script>',
    "style": "<style>p::after { content: 'dropped style'; }</style>",
    "nav": '<nav><ul><li><a href="#made-up">dropped nav</a><li>dropped item</ul></nav>',
    "svg": (
        '<svg viewBox="0 0 10 10"><title>dropped svg title</title>'
        '<text x="0" y="5">dropped svg text</text><path d="M0 0"/></svg>'
    ),
    "iframe": '<iframe src="made-up.html">dropped iframe</iframe>',
    "noscript": "<noscript><p>dropped noscript</p></noscript>",
    "template": "<template><p>dropped template</p></template>",
    "title": "<title>dropped title</title>",
    "contents-list": (
        '<div class="gem-c-contents-list"><h2>dropped contents</h2>'
        '<ol><li><a href="#made-up">dropped part</a></li></ol></div>'
    ),
    "contents-list-token": '<ul class="made-up app-c-contents-list__list"><li>dropped</li></ul>',
    "role-navigation": (
        '<div role="navigation"><p>dropped role</p><div><p>dropped nested</p></div>'
        "<ul><li>dropped open item<li>dropped second</ul></div>"
    ),
}

CALL_OUTS = {
    "call-to-action": (
        '<div class="call-to-action"><p>Made-up call to action.</p></div>',
        "Made-up call to action.",
    ),
    "application-notice": (
        '<div role="note" aria-label="Information" class="application-notice info-notice">'
        "<p>Made-up notice.</p></div>",
        "Made-up notice.",
    ),
    "warning-text": (
        '<div class="gem-c-warning-text govuk-warning-text">'
        '<strong class="govuk-warning-text__text">Made-up warning.</strong></div>',
        "Made-up warning.",
    ),
}

ADDRESS = (
    '<div class="address"><p class="adr">Made-up Office<br>Example Road<br />Exampletown</p></div>'
    "<address>Second Office<br>Second Road<br>Secondtown</address>"
)
ADDRESS_LINES = ["Made-up Office Example Road Exampletown", "Second Office Second Road Secondtown"]
# Eleven digits in three groups, built from parts so that no telephone-shaped text stands here.
NUMBER = " ".join(("0" * 4, "1" * 3, "2" * 4))
HOURS = "Monday to Friday, 9am to 5pm"
CONTACT = f'<div class="contact"><p>Made-up advice line<br>Telephone: {NUMBER}<br>{HOURS}</p></div>'
CONTACT_LINES = [f"Made-up advice line Telephone: {NUMBER} {HOURS}"]

DECOMPOSED = "Café naïve"
UNICODE = f"<p>{DECOMPOSED} made​-up ﻿word</p><p>﻿​</p>"
UNICODE_LINES = ["Café naïve made-up word"]

OMITTED = (
    "<div><p>a<p>b</div>"
    "<div><ul><li>c<li>d</ul></div>"
    "<div><ul><li>e<ul><li>f<li>g</ul><li>h</ul></div>"
    "<div><dl><dt>i<dd>j</dl></div>"
    "<div><table><tr><td>k<td>l<tr><td>m<td>n</table></div>"
    "<div>o<p>p</div>"
)
OMITTED_LINES = [
    "a",
    "b",
    "- c",
    "- d",
    "- e",
    "  - f",
    "  - g",
    "- h",
    "i",
    "j",
    "k | l",
    "m | n",
    "o",
    "p",
]

DEFINITIONS = (
    "<dl><dt>Made-up term</dt><dd>Made-up description.</dd>"
    "<dt>Second term</dt><dd><p>Second description.</p></dd></dl>"
    "<blockquote><p>First quoted paragraph.</p><p>Second quoted paragraph.</p></blockquote>"
    "<pre>  made-up   preformatted\n    text\n</pre>"
)
DEFINITION_LINES = [
    "Made-up term",
    "Made-up description.",
    "Second term",
    "Second description.",
    "First quoted paragraph.",
    "Second quoted paragraph.",
    "made-up preformatted text",
]

# Test 18's paragraph raises, so it is the one fixture that test 21 leaves out.
EVERYTHING = "".join(
    f"<div>{fragment}</div>"
    for fragment in (
        PARAGRAPHS,
        HEADINGS,
        LISTS,
        TABLE,
        LINKS,
        *DROPPED.values(),
        *(html for html, _ in CALL_OUTS.values()),
        ADDRESS,
        CONTACT,
        UNICODE,
        OMITTED,
        DEFINITIONS,
    )
)
EVERYTHING_LINES = [
    *PARAGRAPH_LINES,
    *HEADING_LINES,
    *LIST_LINES,
    *TABLE_LINES,
    *LINK_LINES,
    *(line for _, line in CALL_OUTS.values()),
    *ADDRESS_LINES,
    *CONTACT_LINES,
    *UNICODE_LINES,
    *OMITTED_LINES,
    *DEFINITION_LINES,
]


# --- tests 8 to 20 -------------------------------------------------------------------------------


def test_8_a_paragraph_is_one_line_with_whitespace_collapsed_and_references_decoded() -> None:
    assert html_to_lines(PARAGRAPHS) == PARAGRAPH_LINES


def test_9_h1_and_h2_give_two_marks_h3_to_h6_three_and_an_empty_heading_nothing() -> None:
    assert html_to_lines(HEADINGS) == HEADING_LINES


def test_10_lists_give_one_line_per_item_with_two_spaces_per_level() -> None:
    assert html_to_lines("<ul><li>a</li><li>b<ul><li>c</li></ul></li></ul>") == [
        "- a",
        "- b",
        "  - c",
    ]
    assert html_to_lines("<ol><li>a</li><li>b<ol><li>c</li></ol></li></ol>") == [
        "- a",
        "- b",
        "  - c",
    ]
    assert html_to_lines("<ul><li><p>made-up first</p><p>made-up second</p></li></ul>") == [
        "- made-up first made-up second"
    ]
    assert html_to_lines(LISTS) == LIST_LINES


def test_11_a_table_gives_one_line_per_row_with_its_cells_joined() -> None:
    assert html_to_lines(TABLE) == TABLE_LINES


def test_12_a_link_keeps_its_text_and_no_attribute_value_reaches_the_result() -> None:
    lines = html_to_lines(LINKS)
    assert lines == LINK_LINES
    text = "\n".join(lines)
    for value in ATTRIBUTE_VALUES:
        assert value not in text


@pytest.mark.parametrize("name", list(DROPPED))
def test_13_a_dropped_element_takes_everything_inside_it(name: str) -> None:
    html = f"<p>kept before</p>{DROPPED[name]}<p>kept after</p>"
    assert html_to_lines(html) == ["kept before", "kept after"]


def test_13_a_dropped_element_inside_a_line_separates_nothing_more_than_its_kind() -> None:
    # An image or a script inside a paragraph is cut out of it; a navigation block ends the line.
    assert html_to_lines('<p>kept <img src="made-up.png" alt="dropped"> words</p>') == [
        "kept words"
    ]
    assert html_to_lines("<p>kept<script>dropped()</script> words</p>") == ["kept words"]
    assert html_to_lines("<div>kept before<nav><p>dropped</p></nav>kept after</div>") == [
        "kept before",
        "kept after",
    ]


# A dropped element inside an open paragraph, item or cell: no tag inside it may close it early
# and let its text out. iframe and noscript are read as raw text, as a browser reads them.
INSIDE_OPEN_ELEMENTS = {
    "iframe-in-paragraph": (
        '<p>kept <iframe src="made-up.html"><p>dropped</p></iframe> words</p>',
        ["kept words"],
    ),
    "noscript-in-paragraph": (
        "<p>kept before<noscript><p>dropped</p></noscript><p>kept after",
        ["kept before", "kept after"],
    ),
    "svg-in-item": (
        "<ul><li>kept<svg><li>dropped</li></svg> item</li></ul>",
        ["- kept item"],
    ),
    "svg-in-cell": (
        "<table><tr><td>kept<svg><caption>dropped</caption></svg> cell</td><td>next</td></tr>"
        "</table>",
        ["kept cell | next"],
    ),
    "end-tag-in-iframe": (
        '<div>kept before <iframe src="made-up.html"></div>dropped</iframe> kept after</div>',
        ["kept before kept after"],
    ),
    "end-tag-in-noscript": (
        "<div>kept before <noscript></div><p>dropped</p></noscript> kept after</div>",
        ["kept before kept after"],
    ),
}


@pytest.mark.parametrize("name", list(INSIDE_OPEN_ELEMENTS))
def test_13_no_tag_inside_a_dropped_element_lets_its_text_out(name: str) -> None:
    html, lines = INSIDE_OPEN_ELEMENTS[name]
    assert html_to_lines(html) == lines


def test_13_a_self_closed_iframe_or_noscript_is_empty_and_drops_nothing_after_it() -> None:
    # <script/> is read as HTML reads it (DROPPED["script-self-closed"]); a self-closed iframe or
    # noscript is read as an empty element, so that the words after it are never lost.
    assert html_to_lines('<p>kept <iframe src="made-up.html"/> words</p><p>after</p>') == [
        "kept words",
        "after",
    ]
    assert html_to_lines("<p>kept <noscript/> words</p><p>after</p>") == ["kept words", "after"]


@pytest.mark.parametrize("name", list(CALL_OUTS))
def test_14_a_call_out_keeps_its_text(name: str) -> None:
    html, line = CALL_OUTS[name]
    assert html_to_lines(f"<p>before</p>{html}<p>after</p>") == ["before", line, "after"]


def test_15_br_gives_a_space_and_published_contact_details_stay_word_for_word() -> None:
    assert html_to_lines(ADDRESS) == ADDRESS_LINES
    assert len(NUMBER.replace(" ", "")) == 11
    assert html_to_lines(CONTACT) == CONTACT_LINES


def test_16_text_comes_out_in_nfc_without_zero_width_space_or_byte_order_mark() -> None:
    assert not unicodedata.is_normalized("NFC", DECOMPOSED)
    lines = html_to_lines(UNICODE)
    assert lines == UNICODE_LINES
    assert all(unicodedata.is_normalized("NFC", line) for line in lines)


def _assert_clean(line: str) -> None:
    assert line, "an empty line"
    assert "\t" not in line, line
    assert line == line.rstrip(), line
    if line.startswith(" "):
        assert re.match(r"(?:  )+- \S", line), line


def test_17_no_line_is_empty_padded_or_holds_a_tab() -> None:
    html = (
        "\t<p>\t lead and trail  </p>\n<ul>\n<li>  item\t</li>\n"
        "<li><ul><li>\tnested </li></ul></li></ul><p> </p>\n"
    )
    assert html_to_lines(html) == ["lead and trail", "- item", "  - nested"]
    for line in html_to_lines(html + EVERYTHING):
        _assert_clean(line)


def test_18_a_line_that_starts_with_the_part_mark_is_refused_without_its_text() -> None:
    for html in (
        "<p># made-up-secret heading</p>",
        "<p># made-up-secret</p>",
        "<p><span>#</span> made-up-secret</p>",
        "<table><tr><td># made-up-secret</td><td>cell</td></tr></table>",
    ):
        with pytest.raises(HtmlTextError) as caught:
            html_to_lines(html)
        assert "made-up-secret" not in str(caught.value)
    # Only the mark and a space at the start: a hash elsewhere, or without the space, is text.
    assert html_to_lines("<p>#made-up and # here</p><h2># heading</h2>") == [
        "#made-up and # here",
        "## # heading",
    ]


def test_19_omitted_end_tags_still_give_the_lines() -> None:
    assert html_to_lines("<p>a<p>b") == ["a", "b"]
    assert html_to_lines("<ul><li>a<li>b</ul>") == ["- a", "- b"]
    assert html_to_lines(OMITTED) == OMITTED_LINES


def test_20_definition_list_block_quote_and_pre() -> None:
    assert html_to_lines(DEFINITIONS) == DEFINITION_LINES


# --- tests 21 and 22 -----------------------------------------------------------------------------


def test_21_nothing_but_text_is_left() -> None:
    assert html_to_lines("") == []
    lines = html_to_lines(EVERYTHING)
    assert lines == EVERYTHING_LINES
    for line in lines:
        assert not re.search(r"<[a-zA-Z/][^>]*>", line), line
        assert not re.search(r"&[a-z]+;", line), line
    text = "\n".join(lines)
    assert "dropped" not in text
    for value in ATTRIBUTE_VALUES:
        assert value not in text


def test_22_the_converter_imports_the_standard_library_only() -> None:
    imported: list[str] = []
    for node in ast.walk(ast.parse(HTML_TEXT.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append("." * node.level + (node.module or ""))
    assert "html.parser" in imported
    outside = [
        name
        for name in imported
        if name != "__future__" and name.split(".")[0] not in sys.stdlib_module_names
    ]
    assert outside == []
