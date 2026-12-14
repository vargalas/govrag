"""The matching rule of the functional evaluation (plan 07-02; D7-06, D7-28 test 2).

Standard library only. Both the answer and the fact are normalised the same way, the answer's
markers (``[2]``, ``[T1]``) are taken out, and then:

- a ``strings`` alternative is met when it stands in the answer with no letter or digit directly
  before it, and after it no letter, no digit, and no decimal point that is followed by a digit
  (so ``5 years`` is not found in ``15 years``, and ``£102`` is not found in ``£102.50``);
- a ``not`` string is a plain test on the normalised answer;
- an answer begins with the words of a fact when its normalised text starts with them and they end
  at a word boundary.

An empty alternative is a ``ValueError``: the set's loader does not let one in, and the function
does not guess.
"""

from __future__ import annotations

import re
import unicodedata

# A marker with the one space before it: [2], [T1], [1, 3].
MARKER = re.compile(r" ?\[\s*T?\d+(?:\s*,\s*T?\d+)*\s*\]")

_PLAIN = {
    **{ord(c): "'" for c in "‘’‚‛′ʼ"},
    **{ord(c): '"' for c in "“”„‟″"},
    **{ord(c): "-" for c in "‐‑‒–—―−"},
    ord(" "): " ",
    ord(" "): " ",
}
# An amount with two zero pence loses them: £16.00 is £16 (not £16.001, which is another value).
_PENCE = re.compile(r"(£[0-9][0-9,]*)\.00(?![0-9])")


def normalise(text: str) -> str:
    """Unicode form NFKC; plain apostrophes, quotation marks, hyphens and spaces; lower case; one
    space for each run of white space; an amount with no pence in one spelling. The markers are
    not taken out here (see ``without_markers``)."""
    text = unicodedata.normalize("NFKC", text).translate(_PLAIN)
    return _PENCE.sub(r"\1", " ".join(text.lower().split()))


def without_markers(answer: str) -> str:
    """Each marker goes, with the one space before it."""
    return MARKER.sub("", answer)


def _needle(string: str) -> str:
    needle = normalise(string)
    if not needle:
        raise ValueError("an empty string cannot be matched")
    return needle


def _prepared(answer: str) -> str:
    return normalise(without_markers(answer))


def stands_in(alternative: str, answer: str) -> bool:
    """Rule 3: the alternative stands in the answer and is no part of a longer word or number."""
    needle = _needle(alternative)
    text = _prepared(answer)
    start = text.find(needle)
    while start != -1:
        end = start + len(needle)
        clear_before = start == 0 or not text[start - 1].isalnum()
        clear_after = end >= len(text) or (
            not text[end].isalnum() and not (text[end] == "." and text[end + 1 : end + 2].isdigit())
        )
        if clear_before and clear_after:
            return True
        start = text.find(needle, start + 1)
    return False


def holds(string: str, answer: str) -> bool:
    """Rule 4: a plain test on the normalised answer, with no rule about what stands around it."""
    return _needle(string) in _prepared(answer)


def begins(answer: str, words: str) -> bool:
    """The normalised answer starts with the words, and they end at a word boundary."""
    prefix = _needle(words)
    text = _prepared(answer)
    return text.startswith(prefix) and not text[len(prefix) : len(prefix) + 1].isalnum()
