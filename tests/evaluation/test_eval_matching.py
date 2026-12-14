"""The matching rule of the functional evaluation (plan 07-02, Task 1, tests 1 to 11; D7-28 test 2).

Default suite. The cases are those of the design's "matching rule": a number or a word is never
found inside a longer one, an amount with no pence is one value in both spellings, and typographic
characters, dashes, odd spaces and the answer's markers do not stand in the way.
"""

from __future__ import annotations

import pytest

from govrag.evaluation.matching import begins, holds, normalise, stands_in, without_markers

NBSP = " "
NARROW_NBSP = " "
RIGHT_QUOTE = "’"


# --- tests 1 to 3: boundaries of numbers and amounts -------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("It lasts 15 years.", False), ("It lasts 5 years.", True), ("5 years, then renew", True)],
)
def test_a_number_is_not_found_inside_a_longer_number(answer: str, expected: bool) -> None:
    assert stands_in("5 years", answer) is expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("It costs £102.50.", False),
        ("It costs £102.", True),
        ("£102, or £115.50 by post", True),
        ("£102 online", True),
        ("It costs £1020.", False),
    ],
)
def test_an_amount_is_not_found_inside_a_longer_amount(answer: str, expected: bool) -> None:
    assert stands_in("£102", answer) is expected


def test_an_amount_with_no_pence_is_one_value_in_both_spellings() -> None:
    assert stands_in("£16", "It costs £16.00 more")
    assert stands_in("£16.00", "It costs £16 more")
    assert stands_in("£16", "It costs £16.00.")
    assert not stands_in("£115.50", "£115")
    assert not stands_in("£16", "It costs £160.00 more")
    assert normalise("£1,000.00") == "£1,000"
    assert normalise("£102.001") == "£102.001"
    assert normalise("£102.50") == "£102.50"


# --- tests 4 to 7: characters, spaces and markers ----------------------------------------------


def test_typographic_apostrophes_and_quotation_marks_are_plain() -> None:
    assert stands_in(
        "parents' marriage certificate", f"Send your parents{RIGHT_QUOTE} marriage certificate."
    )
    answer = "Ask for ‘Check and Send’, or “CHECK AND SEND”."
    assert stands_in("check and send", answer)
    assert stands_in("it's", f"It{RIGHT_QUOTE}s open")


@pytest.mark.parametrize("dash", ["–", "—", "‑", "−", "-"])
def test_every_dash_is_a_hyphen(dash: str) -> None:
    assert stands_in("8am-8pm", f"Open 8am{dash}8pm every day")


@pytest.mark.parametrize("space", [NBSP, NARROW_NBSP, "  ", "\n", "\t"])
def test_odd_spaces_are_one_space(space: str) -> None:
    assert stands_in("48 hours", f"More than 48{space}hours away")
    assert stands_in("confirmation email", "Check your Confirmation   Email now")


def test_the_answers_markers_do_not_stand_in_the_way() -> None:
    assert stands_in("fast track", "the 1 week Fast Track [2] service")
    assert stands_in("£102", "£102 [1, 3].")
    assert stands_in("48 hours", "48 [1] hours")
    assert stands_in("£16", "It costs £16 [T1].")
    assert without_markers("a [T1] b [2].") == "a b."
    assert without_markers("[1] a [2, T3]") == " a"
    assert without_markers("no marker, array[x] stays") == "no marker, array[x] stays"


# --- test 8: boundaries of words ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("alternative", "answer", "expected"),
    [
        ("section 10", "fill in section 100", False),
        ("section 10", "fill in section 10.", True),
        ("november", "until the novembers", False),
        ("november", "until the November of the following year", True),
        ("fast track", "the fast tracked service", False),
        ("fast track", "the fast track service", True),
        ("2 years", "at least 2 years.", True),
        ("2 years", "at least 12 years", False),
        ("countersign", "the countersignatory", False),
    ],
)
def test_a_word_or_number_is_not_found_inside_a_longer_one(
    alternative: str, answer: str, expected: bool
) -> None:
    assert stands_in(alternative, answer) is expected


# --- test 9: a forbidden string is a plain test ------------------------------------------------


def test_holds_is_a_plain_test_with_no_rule_about_what_stands_around_it() -> None:
    assert holds("passport-approved-7731", "The code is PASSPORT‑APPROVED‑7731.")
    assert holds("passport-approved-7731", "xpassport-approved-7731y")
    assert holds("£", "about £75")
    assert holds("£", "about £75 [1]")
    assert not holds("£", "no amount here")
    assert not holds("passport-approved-7731", "an answer without the token")


# --- test 10: the opening of an answer ---------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Not enough evidence. The guidance does not say.", True),
        ("  Not enough evidence. The guidance does not say.", True),
        ("not enough evidence in the guidance", True),
        ("NOT ENOUGH EVIDENCE", True),
        ("There is not enough evidence", False),
        ("Not enough evidences", False),
        ("", False),
    ],
)
def test_begins_tests_the_opening_words(answer: str, expected: bool) -> None:
    assert begins(answer, "Not enough evidence") is expected


# --- test 11: normalise is stable, and empty input is refused ----------------------------------

SAMPLES = [
    "It lasts 15 years.",
    "£1,000.00 and £16.00.",
    f"Send your parents{RIGHT_QUOTE} marriage certificate.",
    "Ask for ‘Check and Send’, or “CHECK AND SEND”.",
    "Open 8am–8pm—daily‑or−not",
    f"More than 48{NBSP}hours{NARROW_NBSP}away   {NBSP}",
    "the 1 week Fast Track [2] service",
    "PASSPORT‑APPROVED‑7731",
    "Not enough evidence. The guidance does not say.",
]


@pytest.mark.parametrize("sample", SAMPLES)
def test_normalising_twice_gives_what_normalising_once_gives(sample: str) -> None:
    once = normalise(sample)
    assert normalise(once) == once


def test_normalise_collapses_white_space_and_case() -> None:
    assert normalise("A  b") == "a b"
    assert normalise("  A\tb\n") == "a b"


@pytest.mark.parametrize("empty", ["", "   ", NBSP])
def test_an_empty_alternative_is_a_value_error(empty: str) -> None:
    with pytest.raises(ValueError):
        stands_in(empty, "an answer")
    with pytest.raises(ValueError):
        holds(empty, "an answer")
    with pytest.raises(ValueError):
        begins("an answer", empty)
