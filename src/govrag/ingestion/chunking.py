"""The chunker: the D1 rule, which the bge-m3 check measured (D4-06, D4-25).

A page's lines are in the line format of the snapshot: ``# `` and a part title begins a part of a
guide, ``## `` and ``### `` are headings, ``- `` is a list item and every other line a paragraph.
The rule, with the three numbers of ``ChunkingRule``:

1. Parts. A ``# `` line begins a part and belongs to no chunk. Lines before the first ``# `` line,
   and all lines of a page without one, belong to no part (``part_index`` None). Chunks never
   cross a part.
2. Units. Every other line that holds a word is one unit. A line of more than ``max_words`` words
   is split into pieces at the ends of sentences, packed greedily up to ``max_words`` words; a
   sentence ends after a word that ends with ``.``, ``!`` or ``?`` when another word follows. A
   sentence that alone has more words is first cut after every ``max_words`` words. Each piece is
   a unit; the first piece keeps the start of the line (a list marker, an indent).
3. Cut. Before a unit is added, the current chunk is closed when it is not empty and either the
   unit is a heading (``## `` or ``### ``) and the chunk has at least ``heading_break_words``
   words, or the chunk's words and the unit's are more than ``max_words``.
4. Join. Then each chunk of a part after its first that has fewer than ``min_words`` words joins
   the chunk before it when the two together have at most ``max_words`` words, and otherwise
   stays a chunk of its own: ``max_words`` is a hard bound (D4-25). The first chunk of a part
   never joins another part.
5. Heading path. Within a part, the text of the last ``## `` line and of the last ``### `` line
   after it; a ``## `` line clears the ``### `` text. A chunk's path is that state once its first
   line is applied, without empty entries. The state starts empty in each part.
6. Position counts the page's chunks from 0, through its parts.

Cut and join are two passes, in this order: so the rule gives back the 108 D1 passages from their
own text. Words are counted as D1 counted them, ``len(text.split())``, so the markers ``-``,
``##`` and ``|`` count.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

_PART = "# "
_MAIN_HEADING = "## "
_LOWER_HEADING = "### "
# A word as ``str.split`` finds it: ``\S`` and ``str.isspace`` agree on every code point.
_WORD = re.compile(r"\S+")
_SENTENCE_ENDS = (".", "!", "?")


class _ChunkSettings(Protocol):
    """The three settings of the rule (``govrag.config.Settings`` has them)."""

    chunk_max_words: int
    chunk_heading_break_words: int
    chunk_min_words: int


@dataclass(frozen=True)
class ChunkingRule:
    """The three numbers of the rule; the defaults are the D1 rule."""

    max_words: int = 250
    heading_break_words: int = 100
    min_words: int = 40

    def __post_init__(self) -> None:
        numbers = (self.max_words, self.heading_break_words, self.min_words)
        # The settings' own rules (GOVRAG_CHUNK_*), for a rule built in code as well.
        if not all(type(number) is int and number >= 1 for number in numbers):
            raise ValueError("the numbers of a chunking rule must be whole numbers of at least 1")
        if not self.min_words < self.heading_break_words <= self.max_words:
            raise ValueError("a chunking rule needs min_words < heading_break_words <= max_words")

    @classmethod
    def from_settings(cls, settings: _ChunkSettings) -> ChunkingRule:
        return cls(
            max_words=settings.chunk_max_words,
            heading_break_words=settings.chunk_heading_break_words,
            min_words=settings.chunk_min_words,
        )


@dataclass(frozen=True)
class Chunk:
    """One chunk of a page: its lines, or pieces of a line, in page order."""

    part_index: int | None  # None for a page without parts
    position: int  # 0, 1, 2, … over the page
    lines: tuple[str, ...]
    heading_path: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def words(self) -> int:
        return word_count(self.text)


def word_count(text: str) -> int:
    """The words of ``text`` as D1 counted them: the markers ``-``, ``##`` and ``|`` count."""
    return len(text.split())


@dataclass(frozen=True)
class _Unit:
    text: str
    words: int
    heading: bool
    path: tuple[str, ...]  # the heading path once the unit's line is applied


def chunk_page(lines: Sequence[str], rule: ChunkingRule = ChunkingRule()) -> list[Chunk]:
    """The chunks of a page's lines under ``rule``, in page order."""
    chunks: list[Chunk] = []
    for part_index, part_lines in _parts(lines):
        for group in _join(_cut(_units(part_lines, rule.max_words), rule), rule):
            chunks.append(
                Chunk(
                    part_index=part_index,
                    position=len(chunks),
                    lines=tuple(unit.text for unit in group),
                    heading_path=group[0].path,
                )
            )
    return chunks


def _parts(lines: Sequence[str]) -> Iterator[tuple[int | None, list[str]]]:
    """Each part's index and lines; a part without lines is still counted."""
    part_index: int | None = None
    current: list[str] = []
    for line in lines:
        if line.startswith(_PART):
            yield part_index, current
            part_index = 0 if part_index is None else part_index + 1
            current = []
        else:
            current.append(line)
    yield part_index, current


def _units(lines: Sequence[str], max_words: int) -> list[_Unit]:
    """The units of a part's lines, each with the heading path once its line is applied."""
    main = lower = ""
    units: list[_Unit] = []
    for line in lines:
        spans = [match.span() for match in _WORD.finditer(line)]
        if not spans:
            continue  # a blank line holds no word
        if line.startswith(_MAIN_HEADING):
            main, lower = line[len(_MAIN_HEADING) :].strip(), ""
        elif line.startswith(_LOWER_HEADING):
            lower = line[len(_LOWER_HEADING) :].strip()
        path = tuple(text for text in (main, lower) if text)
        for text, words in _pieces(line, spans, max_words):
            heading = text.startswith((_MAIN_HEADING, _LOWER_HEADING))
            units.append(_Unit(text=text, words=words, heading=heading, path=path))
    return units


def _pieces(line: str, spans: list[tuple[int, int]], max_words: int) -> list[tuple[str, int]]:
    """The line as one unit, or its pieces when it has more than ``max_words`` words."""
    if len(spans) <= max_words:
        return [(line, len(spans))]
    # Sentences, as runs of word indexes [first, stop).
    sentences: list[tuple[int, int]] = []
    first = 0
    for index, (_, end) in enumerate(spans[:-1]):
        if line[end - 1] in _SENTENCE_ENDS:
            sentences.append((first, index + 1))
            first = index + 1
    sentences.append((first, len(spans)))
    # A sentence of more than max_words words is cut after every max_words words.
    segments = [
        (start, min(start + max_words, sentence_stop))
        for sentence_first, sentence_stop in sentences
        for start in range(sentence_first, sentence_stop, max_words)
    ]
    # Packed greedily up to max_words words.
    packed: list[tuple[int, int]] = []
    first, stop = segments[0]
    for start, end in segments[1:]:
        if end - first > max_words:
            packed.append((first, stop))
            first = start
        stop = end
    packed.append((first, stop))
    pieces = []
    for number, (first, stop) in enumerate(packed):
        begin = 0 if number == 0 else spans[first][0]
        end = len(line) if number == len(packed) - 1 else spans[stop - 1][1]
        pieces.append((line[begin:end], stop - first))
    return pieces


def _cut(units: Sequence[_Unit], rule: ChunkingRule) -> list[list[_Unit]]:
    """Rule 3: the units of a part in chunks."""
    groups: list[list[_Unit]] = []
    current: list[_Unit] = []
    words = 0
    for unit in units:
        if current and (
            (unit.heading and words >= rule.heading_break_words)
            or words + unit.words > rule.max_words
        ):
            groups.append(current)
            current, words = [], 0
        current.append(unit)
        words += unit.words
    if current:
        groups.append(current)
    return groups


def _join(groups: Sequence[list[_Unit]], rule: ChunkingRule) -> list[list[_Unit]]:
    """Rule 4: a short chunk joins the one before it while the two stay within the bound."""
    joined: list[list[_Unit]] = []
    totals: list[int] = []
    for group in groups:
        words = sum(unit.words for unit in group)
        if joined and words < rule.min_words and totals[-1] + words <= rule.max_words:
            joined[-1] = joined[-1] + group
            totals[-1] += words
        else:
            joined.append(list(group))
            totals.append(words)
    return joined
