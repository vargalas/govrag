"""The safe answer text of the view (plan 06-06, Task 1; D6-07 and S6-01, point 1).

Tests 1 to 11, default suite. ``bare`` and ``split_code`` read the Markdown that Streamlit would
receive: ``split_code`` takes out the code spans by CommonMark's rule, and ``bare`` returns the
ASCII punctuation that is left once every pair of a backslash and the character after it is
removed. Outside the code spans, the only punctuation that may stay unescaped is GovRAG's own
Markdown: a bullet's ``- `` at the start of a line and the ``**`` around bold.

Streamlit 1.68 turns an address, a ``www.`` name, an e-mail address, ``:streamlit:`` and
``:material_<name>:`` into a link or a picture after the Markdown is parsed, also when their
punctuation was escaped. A word that holds one of ``ACTIVE_MARKS`` is therefore shown as a code
span, which no such transform reads. The hostile texts use the names ``x.example`` and
``evil.example`` only.
"""

from __future__ import annotations

import json
import random
import string
import subprocess
import sys
import time

import pytest

from govrag.ui.view import (
    ACTIVE_MARKS,
    Bold,
    Bullets,
    Code,
    Paragraph,
    Plain,
    answer_markdown,
    answer_parts,
    code_span,
    escape,
)

PUNCTUATION = frozenset(string.punctuation)
CORE = ("govrag.agent", "govrag.rag", "govrag.db", "govrag.llm")


# --- reading the Markdown back ------------------------------------------------------------------


def bare(body: str) -> list[str]:
    """The ASCII punctuation of ``body`` after every pair of a backslash and the character after
    it is removed. A backslash with nothing after it stays, and is found."""
    found: list[str] = []
    index = 0
    while index < len(body):
        if body[index] == "\\" and index + 1 < len(body):
            index += 2
            continue
        if body[index] in PUNCTUATION:
            found.append(body[index])
        index += 1
    return found


def _read_span(content: str) -> str:
    """A code span's content as CommonMark shows it: one space off each end when both ends hold
    one and the content is not all spaces."""
    if len(content) >= 2 and content[0] == " " and content[-1] == " " and content.strip(" "):
        return content[1:-1]
    return content


def split_code(line: str) -> tuple[str, list[str]]:
    """One line of Markdown without its code spans, and each code span's content as shown.

    An escaped character is kept as its pair. A run of backticks opens a code span that ends at
    the next run of exactly as many backticks on the line; without one, the backticks stay as
    text, so ``bare`` finds them. Inside a code span a backslash escapes nothing.
    """
    outside: list[str] = []
    spans: list[str] = []
    index = 0
    end = len(line)
    while index < end:
        char = line[index]
        if char == "\\" and index + 1 < end and line[index + 1] in PUNCTUATION:
            outside.append(line[index : index + 2])
            index += 2
            continue
        if char != "`":
            outside.append(char)
            index += 1
            continue
        stop = index
        while stop < end and line[stop] == "`":
            stop += 1
        size = stop - index
        probe = stop
        close = -1
        while probe < end:
            if line[probe] != "`":
                probe += 1
                continue
            after = probe
            while after < end and line[after] == "`":
                after += 1
            if after - probe == size:
                close = probe
                break
            probe = after
        if close < 0:
            outside.append(line[index:stop])
            index = stop
            continue
        spans.append(_read_span(line[stop:close]))
        outside.append(" ")
        index = close + size
    return "".join(outside), spans


def outside_code(body: str) -> str:
    """The Markdown without its code spans, line by line."""
    return "\n".join(split_code(line)[0] for line in body.split("\n"))


def code_spans(body: str) -> list[str]:
    """The content of every code span of the Markdown, as shown."""
    return [span for line in body.split("\n") for span in split_code(line)[1]]


def loose_punctuation(body: str) -> list[str]:
    """The unescaped punctuation outside code spans that is not GovRAG's own Markdown.

    A bullet's ``- `` at the start of a line is GovRAG's; so is every ``*`` that is left, since
    the model's are escaped: they must come four to a line, as ``**`` around each bold piece.
    """
    left: list[str] = []
    for line in body.split("\n"):
        text = line[2:] if line.startswith("- ") else line
        found = bare(split_code(text)[0])
        assert found.count("*") % 4 == 0, line
        left += [char for char in found if char != "*"]
    return left


def unescape(body: str) -> str:
    """The text again: each pair of a backslash and a character becomes the character."""
    out: list[str] = []
    index = 0
    while index < len(body):
        if body[index] == "\\" and index + 1 < len(body):
            out.append(body[index + 1])
            index += 2
            continue
        out.append(body[index])
        index += 1
    return "".join(out)


def marked(word: str) -> bool:
    return any(mark in word.lower() for mark in ACTIVE_MARKS)


# --- test 1: escape -------------------------------------------------------------------------------


def test_1_every_ascii_punctuation_character_gets_a_backslash() -> None:
    text = "a" + string.punctuation + "b " + string.punctuation[::-1]
    escaped = escape(text)
    assert bare(escaped) == []
    assert unescape(escaped) == text
    assert escaped.count("\\") == 2 * len(string.punctuation) + 2  # each, and the two backslashes


def test_1_letters_digits_spaces_and_other_letters_are_unchanged() -> None:
    text = "Renew 2 passports in 3 weeks: no; Résumé ßtraße Ελλάδα 日本 — “quoted” «x» ½"
    expected = "".join("\\" + char if char in PUNCTUATION else char for char in text)
    assert escape(text) == expected
    plain = "Renew 2 passports in 3 weeks Résumé ßtraße Ελλάδα 日本 — “quoted” «x» ½"
    assert escape(plain) == plain


def test_1_a_tab_becomes_a_space_control_characters_go_and_a_line_break_stays() -> None:
    assert escape("a\tb") == "a b"
    assert escape("a\x00b\x07c\x1bd\x7fe\x85f\x1fg") == "abcdefg"
    assert escape("a\nb") == "a\nb"
    assert escape("a\r\nb") == "a\nb"


# --- test 2: code_span ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word", "span"),
    [
        ("https://x.example/a", "`https://x.example/a`"),
        ("a``b", "```a``b```"),
        ("`a", "`` `a ``"),
        ("a`", "`` a` ``"),
        ("``", "``` `` ```"),
        ("a`b`c", "``a`b`c``"),
    ],
)
def test_2_a_code_span_holds_the_word_whole(word: str, span: str) -> None:
    assert code_span(word) == span
    outside, spans = split_code(span)
    assert spans == [word]
    assert outside.strip() == ""


# --- test 3: paragraphs and bullet lists ----------------------------------------------------------


def test_3_two_paragraphs_divided_by_a_blank_line() -> None:
    assert answer_parts("First line.\nSecond line.\n\nAnother paragraph.") == (
        Paragraph(((Plain("First line."),), (Plain("Second line."),))),
        Paragraph(((Plain("Another paragraph."),),)),
    )
    assert answer_markdown("First line.\nSecond line.\n\nAnother paragraph.") == (
        "First line\\.\nSecond line\\.\n\nAnother paragraph\\."
    )


def test_3_dash_star_and_number_lines_are_one_list_the_number_kept_as_text() -> None:
    parts = answer_parts("- one\n* two\n1. three")
    assert parts == (Bullets(((Plain("one"),), (Plain("two"),), (Plain("1. three"),))),)
    assert answer_markdown("- one\n* two\n1. three") == "- one\n- two\n- 1\\. three"


def test_3_leading_spaces_and_a_leading_tab_are_read_as_none() -> None:
    assert answer_parts("    indented line") == answer_parts("indented line")
    assert answer_parts("\t- item") == answer_parts("- item")
    assert answer_parts("  12. item") == (Bullets(((Plain("12. item"),),)),)
    # The text of a bullet starts at its first character: spaces after the dash are not kept,
    # which would make an indented code block inside the list item.
    assert answer_markdown("-      x") == "- x"


def test_3_a_paragraph_after_a_list_and_a_list_after_a_paragraph_are_parts_of_their_own() -> None:
    parts = answer_parts("Before.\n- one\n- two\nAfter the list.")
    assert parts == (
        Paragraph(((Plain("Before."),),)),
        Bullets(((Plain("one"),), (Plain("two"),))),
        Paragraph(((Plain("After the list."),),)),
    )
    assert answer_markdown("Before.\n- one\n- two\nAfter the list.") == (
        "Before\\.\n\n- one\n- two\n\nAfter the list\\."
    )


def test_3_lines_that_are_not_bullets_by_the_rule() -> None:
    for line in ("-x", "*x*", "1.5 x", "1.", "-", "*"):
        (part,) = answer_parts(line)
        assert isinstance(part, Paragraph), line


# --- test 4: bold ---------------------------------------------------------------------------------


def test_4_two_words_between_double_stars_are_one_bold_piece() -> None:
    assert answer_parts("**two words**") == (Paragraph(((Bold((Plain("two words"),)),),)),)
    assert answer_markdown("**two words**") == "**two words**"
    assert answer_markdown("Send **both** photos.") == "Send **both** photos\\."


@pytest.mark.parametrize(
    ("text", "markdown"),
    [
        ("**open", "\\*\\*open"),
        ("** spaced **", "\\*\\* spaced \\*\\*"),
        ("**a*b**", "\\*\\*a\\*b\\*\\*"),
        ("**open\nclose**", "\\*\\*open\nclose\\*\\*"),
    ],
)
def test_4_other_stars_are_plain_text_with_every_star_escaped(text: str, markdown: str) -> None:
    assert answer_markdown(text) == markdown
    assert bare(answer_markdown(text)) == []


# --- test 5: the hostile cases of D6-07 ----------------------------------------------------------

# Each hostile text, and the words of it that stand in a code span.
HOSTILE = {
    "[1]: https://x.example/a": ["https://x.example/a"],
    "<https://x.example/a>": ["<https://x.example/a>"],
    "[a](https://x.example/a)": ["[a](https://x.example/a)"],
    "![a](https://x.example/a)": ["![a](https://x.example/a)"],
    "https://x.example/a": ["https://x.example/a"],
    "$x$": [],
    ":red[x]": [],
    ":material/home:": [":material/home:"],
    "<script>alert(1)</script>": [],
    "&amp;": [],
}


@pytest.mark.parametrize("hostile", list(HOSTILE))
def test_5_a_hostile_answer_is_text_outside_its_code_spans(hostile: str) -> None:
    for text in (hostile, f"Before {hostile} after.", f"- Before {hostile} after"):
        markdown = answer_markdown(text)
        assert loose_punctuation(markdown) == [], markdown
        assert code_spans(markdown) == HOSTILE[hostile], markdown
    alone = answer_markdown(hostile)
    assert bare(outside_code(alone)) == []
    for pair in ("](", "<", "&"):
        assert pair not in outside_code(alone).replace("\\" + pair[0], "")


# --- test 6: the words that Streamlit makes active after escaping ---------------------------------

# Each word as given, and as its code span shows it. Control characters are dropped before the
# text is cut into words, so a dropped character cannot join two words into an address.
ACTIVE_WORDS = {
    "https://x.example/a": "https://x.example/a",
    "http://x.example": "http://x.example",
    "www.x.example": "www.x.example",
    "WWW.X.EXAMPLE": "WWW.X.EXAMPLE",
    "a@x.example": "a@x.example",
    ":streamlit:": ":streamlit:",
    "(https://x.example/a).": "(https://x.example/a).",
    ":material/home:": ":material/home:",
    ":material_home:": ":material_home:",
    "www\x00.x.example": "www.x.example",
    "https:\x1f//x.example": "https://x.example",
}


def test_6_the_marks_are_the_sessions_four_and_the_two_material_forms() -> None:
    assert ACTIVE_MARKS == ("://", "www.", "@", ":streamlit:", ":material/", ":material_")


@pytest.mark.parametrize("word", list(ACTIVE_WORDS))
def test_6_a_word_with_a_mark_stands_whole_in_a_code_span(word: str) -> None:
    shown = ACTIVE_WORDS[word]
    for text in (f"See {word} now.", f"- See {word} now", f"**See {word} now**"):
        markdown = answer_markdown(text)
        assert code_spans(markdown) == [shown], markdown
        assert loose_punctuation(markdown) == [], markdown


def test_6_the_parts_hold_the_word_as_a_code_piece_also_inside_bold() -> None:
    assert answer_parts("See https://x.example/a now.") == (
        Paragraph(((Plain("See "), Code("https://x.example/a"), Plain(" now.")),)),
    )
    assert answer_parts("- **See a@x.example**") == (
        Bullets(((Bold((Plain("See "), Code("a@x.example"))),),)),
    )


@pytest.mark.parametrize("word", ["passport.", "3:15", "e-mail", "www", "material", "a:b/c"])
def test_6_a_word_without_a_mark_stands_in_none(word: str) -> None:
    for text in (f"See {word} now.", f"- See {word} now", f"**See {word} now**"):
        markdown = answer_markdown(text)
        assert code_spans(markdown) == [], markdown
        assert loose_punctuation(markdown) == [], markdown


# --- test 7: lines that Markdown would read as structure ----------------------------------------


@pytest.mark.parametrize(
    "line",
    ["# heading", "> quote", "---", "===", "| a | b |", "    indented", "```", "1) item", "+ item"],
)
def test_7_a_line_of_markdown_structure_is_text(line: str) -> None:
    for text in (line, f"Before.\n{line}", f"{line}\nAfter."):
        markdown = answer_markdown(text)
        assert bare(outside_code(markdown)) == [], markdown
        assert code_spans(markdown) == []
    assert answer_markdown(line)[0] not in "#>|+`"


# --- test 8: the markers --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("marker", "markdown"),
    [("[1]", "\\[1\\]"), ("[T1]", "\\[T1\\]"), ("[1, 3]", "\\[1\\, 3\\]")],
)
def test_8_a_marker_is_a_plain_bracketed_reference(marker: str, markdown: str) -> None:
    assert answer_markdown(marker) == markdown
    assert answer_markdown(f"- See {marker}") == f"- See {markdown}"
    assert answer_markdown(f"**See {marker}**") == f"**See {markdown}**"


# --- test 9: empty and long answers ---------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\n", " \t\n \n\t "])
def test_9_an_empty_answer_gives_no_part(text: str) -> None:
    assert answer_parts(text) == ()
    assert answer_markdown(text) == ""


@pytest.mark.parametrize(
    "text",
    [
        ("Renew your passport [1]. " * 1000)[:20_000],
        "*" * 20_000,
        "`" * 20_000,
        ("**a " * 5_000)[:20_000],
        ("** " + "x" * 60 + " ") * 300,
        "https://" + "a" * 19_992,
        ("`x` **y** https://x.example ``z`` \n- " * 800)[:20_000],
    ],
)
def test_9_twenty_thousand_characters_take_under_a_second(text: str) -> None:
    assert len(text) >= 19_000
    begun = time.perf_counter()
    markdown = answer_markdown(text)
    assert time.perf_counter() - begun < 1.0
    assert loose_punctuation(markdown) == []


# --- test 10: never raises ------------------------------------------------------------------------

TOKENS = [
    *string.punctuation,
    "`",
    "``",
    "```",
    "**",
    "- ",
    "* ",
    "1. ",
    "\n",
    "\n\n",
    " ",
    "  ",
    "\t",
    *ACTIVE_MARKS,
    "a",
    "x.example",
]


def test_10_two_hundred_built_texts_give_text_with_nothing_loose() -> None:
    chooser = random.Random(20261213)
    for _ in range(200):
        text = "".join(chooser.choice(TOKENS) for _ in range(chooser.randint(1, 80)))
        markdown = answer_markdown(text)
        assert isinstance(markdown, str)
        assert loose_punctuation(markdown) == [], (text, markdown)
        for span in code_spans(markdown):
            assert marked(span) and not any(char.isspace() for char in span), (text, span)


# --- test 11: the module's imports ----------------------------------------------------------------

PROBE = "import json, sys\nimport govrag.ui.view\nprint(json.dumps(sorted(sys.modules)))\n"


def test_11_the_view_loads_no_streamlit_and_no_core_module(base_env: dict[str, str]) -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-c", PROBE],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr[-1500:]
    loaded = json.loads(result.stdout)
    assert "govrag.ui.view" in loaded
    assert [name for name in loaded if name.split(".")[0] == "streamlit"] == []
    assert [name for name in loaded if name.startswith(CORE)] == []
