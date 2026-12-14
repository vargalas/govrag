"""The chunker: the D1 rule as code (plan 04-03, Task 1; D4-06, D4-25).

Tests 1 to 17, default suite. Filler text comes from ``corpus_helpers.words``; generated pages
come from ``random.Random`` with a fixed seed. Tests 16 and 17 read the D1 evidence,
tests/fixtures/passages/passages.md, which is read-only input: the rule must give back its
108 passages from their own text. Their names carry ``d1``.

How the D1 passages are read (``d1_passages``): each passage is the heading ``### Pnn-mm``, the
lines ``- Title line:``, ``- Address:`` and ``- Words:``, then a block opened by three backticks
and ``text``. The file is split at ``\\n`` only, never with ``str.splitlines``: six passages hold
U+2028 inside a line, which ``splitlines`` would take for a line end.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pytest

from corpus_helpers import words
from govrag.config import Settings
from govrag.ingestion.chunking import Chunk, ChunkingRule, chunk_page, word_count

ROOT = Path(__file__).resolve().parents[2]
PASSAGES = ROOT / "tests" / "fixtures" / "passages" / "passages.md"
HEADING = "## Made-up heading"  # 3 words: the marker counts, as in D1


def sizes(chunks: Sequence[Chunk]) -> list[int]:
    return [chunk.words for chunk in chunks]


# --- the D1 passages -----------------------------------------------------------------------------


@dataclass(frozen=True)
class D1Passage:
    """One passage of tests/fixtures/passages/passages.md."""

    passage_id: str  # "P01-01"
    title_line: str
    address: str
    words: int  # the recorded ``Words:`` figure
    lines: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@cache
def d1_passages() -> tuple[D1Passage, ...]:
    """The passages of tests/fixtures/passages/passages.md, in file order."""
    lines = PASSAGES.read_text(encoding="utf-8").split("\n")
    passages = []
    index = 0
    while index < len(lines):
        heading = re.fullmatch(r"### (P\d\d-\d\d)", lines[index])
        index += 1
        if heading is None:
            continue
        fields = {}
        while lines[index] != "```text":
            field = re.fullmatch(r"- (Title line|Address|Words): (.+)", lines[index])
            if field is not None:
                fields[field.group(1)] = field.group(2)
            index += 1
        end = lines.index("```", index + 1)
        passages.append(
            D1Passage(
                passage_id=heading.group(1),
                title_line=fields["Title line"],
                address=fields["Address"],
                words=int(fields["Words"]),
                lines=tuple(lines[index + 1 : end]),
            )
        )
        index = end + 1
    return tuple(passages)


def d1_groups() -> list[tuple[D1Passage, ...]]:
    """The passages grouped by page and title line, in file order."""
    groups: dict[tuple[str, str], list[D1Passage]] = {}
    for passage in d1_passages():
        groups.setdefault((passage.passage_id[:3], passage.title_line), []).append(passage)
    return [tuple(group) for group in groups.values()]


D1_GROUPS = d1_groups()


def _group_id(group: tuple[D1Passage, ...]) -> str:
    first, last = group[0].passage_id, group[-1].passage_id
    return first if first == last else f"{first}-to-{last}"


# --- tests 1 and 2: the 250-word cut -------------------------------------------------------------


def test_1_a_page_of_200_words_in_five_paragraphs_is_one_chunk() -> None:
    lines = [words(40, f"t1-{index}") for index in range(5)]
    chunks = chunk_page(lines)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.lines == tuple(lines)
    assert chunk.text == "\n".join(lines)
    assert chunk.words == 200
    assert chunk.position == 0
    assert chunk.part_index is None
    assert chunk.heading_path == ()


def test_1_blank_lines_are_no_units() -> None:
    lines = ["", words(40, "t1b-1"), "   ", words(40, "t1b-2")]
    chunks = chunk_page(lines)
    assert [chunk.lines for chunk in chunks] == [(lines[1], lines[3])]
    assert chunk_page([]) == []
    assert chunk_page(["", " "]) == []


def test_2_six_paragraphs_of_60_words_give_chunks_of_240_and_120_words() -> None:
    lines = [words(60, f"t2-{index}") for index in range(6)]
    chunks = chunk_page(lines)
    assert sizes(chunks) == [240, 120]
    assert chunks[0].lines == tuple(lines[:4])
    assert chunks[1].lines == tuple(lines[4:])
    assert [chunk.position for chunk in chunks] == [0, 1]


def test_2_a_chunk_may_have_exactly_250_words() -> None:
    lines = [words(125, "t2b-1"), words(125, "t2b-2"), words(1, "t2b-3")]
    # The last word cannot join: 250 + 1 is over the bound, so it stays a chunk of its own.
    assert sizes(chunk_page(lines)) == [250, 1]
    assert sizes(chunk_page([words(125, "t2b-4"), words(126, "t2b-5")])) == [125, 126]


# --- tests 3 and 4: the heading break ------------------------------------------------------------


def _heading_break(marker: str) -> None:
    heading = f"{marker}Made-up heading"
    after_110 = [words(110, "t3-1"), heading, words(50, "t3-2")]
    chunks = chunk_page(after_110)
    assert [chunk.lines for chunk in chunks] == [(after_110[0],), (heading, after_110[2])]
    assert chunks[1].lines[0] == heading
    after_90 = [words(90, "t3-3"), heading, words(50, "t3-4")]
    assert [chunk.lines for chunk in chunk_page(after_90)] == [tuple(after_90)]
    # The edges: a chunk of exactly 100 words is closed by a heading, one of 99 is not.
    assert len(chunk_page([words(100, "t3-5"), heading, words(50, "t3-6")])) == 2
    assert len(chunk_page([words(99, "t3-7"), heading, words(50, "t3-8")])) == 1


def test_3_a_heading_starts_a_new_chunk_once_the_chunk_has_100_words() -> None:
    _heading_break("## ")


def test_4_a_lower_heading_breaks_a_chunk_like_a_main_heading() -> None:
    _heading_break("### ")


def test_4_a_line_with_four_hashes_or_no_space_is_no_heading() -> None:
    for line in ("#### Made-up text", "##Made-up text"):
        assert len(chunk_page([words(110, "t4-1"), line, words(50, "t4-2")])) == 1


# --- tests 5 and 6: the join and the hard bound of D4-25 -----------------------------------------


def test_5_a_short_last_piece_joins_the_chunk_before_it() -> None:
    lines = [words(150, "t5-1"), HEADING, words(27, "t5-2")]
    chunks = chunk_page(lines)
    assert sizes(chunks) == [180]
    assert chunks[0].lines == tuple(lines)
    # The edges: a piece of 39 words joins, a piece of exactly 40 words stays.
    assert sizes(chunk_page([words(150, "t5-3"), HEADING, words(36, "t5-4")])) == [189]
    assert sizes(chunk_page([words(150, "t5-5"), HEADING, words(37, "t5-6")])) == [150, 40]


def test_6_a_short_piece_stays_alone_because_250_words_is_the_hard_bound_of_d4_25() -> None:
    lines = [words(240, "t6-1"), HEADING, words(27, "t6-2")]
    chunks = chunk_page(lines)
    assert sizes(chunks) == [240, 30]
    assert chunks[1].lines == (HEADING, lines[2])
    # The edges: a join that gives exactly 250 words is made, one that gives 251 is not.
    assert sizes(chunk_page([words(220, "t6-3"), HEADING, words(27, "t6-4")])) == [250]
    assert sizes(chunk_page([words(221, "t6-5"), HEADING, words(27, "t6-6")])) == [221, 30]


# --- tests 7 and 8: parts ------------------------------------------------------------------------


def test_7_chunks_never_cross_a_part() -> None:
    lines = ["# Made-up part one", words(50, "t7-1"), "# Made-up part two", words(60, "t7-2")]
    chunks = chunk_page(lines)
    assert [chunk.lines for chunk in chunks] == [(lines[1],), (lines[3],)]
    assert [chunk.part_index for chunk in chunks] == [0, 1]
    assert not any(line.startswith("# ") for chunk in chunks for line in chunk.lines)
    assert not any("# Made-up part" in chunk.text for chunk in chunks)


def test_8_a_short_first_chunk_of_a_part_does_not_join_the_part_before() -> None:
    lines = ["# Made-up part one", words(100, "t8-1"), "# Made-up part two", words(20, "t8-2")]
    chunks = chunk_page(lines)
    assert sizes(chunks) == [100, 20]
    assert [chunk.part_index for chunk in chunks] == [0, 1]


def test_8_a_part_without_lines_still_counts() -> None:
    lines = ["# Made-up empty part", "# Made-up part two", words(50, "t8b-1")]
    chunks = chunk_page(lines)
    assert [(chunk.part_index, chunk.position) for chunk in chunks] == [(1, 0)]


def test_8_lines_before_the_first_part_line_belong_to_no_part() -> None:
    lines = [words(50, "t8c-1"), "# Made-up part one", words(60, "t8c-2")]
    chunks = chunk_page(lines)
    assert [(chunk.part_index, chunk.lines) for chunk in chunks] == [
        (None, (lines[0],)),
        (0, (lines[2],)),
    ]


# --- tests 9 to 11: a line over 250 words --------------------------------------------------------


def test_9_a_paragraph_over_250_words_is_split_at_sentence_ends() -> None:
    sentences = [words(20, f"t9-{index}") + ".!?"[index % 3] for index in range(30)]
    paragraph = " ".join(sentences)
    assert word_count(paragraph) == 600
    chunks = chunk_page([paragraph])
    assert sizes(chunks) == [240, 240, 120]
    assert [chunk.text for chunk in chunks] == [
        " ".join(sentences[:12]),
        " ".join(sentences[12:24]),
        " ".join(sentences[24:]),
    ]
    for chunk in chunks:
        assert chunk.words <= 250
        assert chunk.text[-1] in ".!?"
    assert [word for chunk in chunks for word in chunk.text.split()] == paragraph.split()


def test_9_a_full_stop_that_no_space_follows_is_no_sentence_end() -> None:
    # ``end.)`` (word 100) and ``made.up`` (word 202) end no sentence, so the line is one
    # sentence of 303 words, cut after 250 words. Read as sentence ends, either would move the
    # cut: to 100 and 203 words, or to 202 and 101.
    line = f"{words(98, 't9b-1')} (made-up end.) {words(101, 't9b-2')} made.up "
    line += f"{words(100, 't9b-3')} ending."
    assert word_count(line) == 303
    chunks = chunk_page([line])
    assert sizes(chunks) == [250, 53]
    assert [chunk.text.split() for chunk in chunks] == [line.split()[:250], line.split()[250:]]


def test_10_a_single_sentence_over_250_words_is_cut_after_250_words() -> None:
    sentence = words(300, "t10") + "."
    chunks = chunk_page([sentence])
    assert sizes(chunks) == [250, 50]
    assert chunks[0].text.split() == sentence.split()[:250]
    assert chunks[1].text.split() == sentence.split()[250:]
    assert sizes(chunk_page([words(700, "t10b")])) == [250, 250, 200]


def test_10_the_pieces_of_a_long_sentence_are_packed_with_the_sentences_around_it() -> None:
    first = words(100, "t10c-1") + "."
    long = words(300, "t10c-2") + "."
    last = words(50, "t10c-3") + "."
    chunks = chunk_page([f"{first} {long} {last}"])
    long_words = long.split()
    assert [chunk.text for chunk in chunks] == [
        first,
        " ".join(long_words[:250]),
        " ".join([*long_words[250:], *last.split()]),
    ]


def test_11_a_long_list_item_keeps_its_marker_on_the_first_piece_only() -> None:
    item = "- " + words(299, "t11")
    chunks = chunk_page([item])
    assert sizes(chunks) == [250, 50]
    assert chunks[0].text.startswith("- ")
    assert not chunks[1].text.startswith("-")
    assert f"{chunks[0].text} {chunks[1].text}" == item
    nested = "  - " + words(299, "t11b")
    chunks = chunk_page([nested])
    assert chunks[0].text.startswith("  - ")
    assert f"{chunks[0].text} {chunks[1].text}" == nested


# --- tests 12 and 13: heading paths and positions ------------------------------------------------

GUIDE = [
    "# Made-up part one",
    words(120, "t12-1"),  # chunk 0: before any heading
    "## Fees",  # chunk 1 starts here: the chunk before has 120 words
    words(60, "t12-2"),
    "### Refunds",  # no break: the chunk has 62 words
    words(150, "t12-3"),
    words(100, "t12-4"),  # chunk 2: cut by the 250-word bound, inside "Refunds"
    "## Contact",  # chunk 3: the chunk before has 100 words; "## " clears "Refunds"
    words(60, "t12-5"),
    "# Made-up part two",
    words(50, "t12-6"),  # chunk 4: the first chunk of a new part
]


def test_12_a_chunk_carries_the_heading_path_at_its_first_line() -> None:
    chunks = chunk_page(GUIDE)
    assert [chunk.lines[0] for chunk in chunks] == [
        GUIDE[1],
        "## Fees",
        GUIDE[6],
        "## Contact",
        GUIDE[10],
    ]
    assert [chunk.heading_path for chunk in chunks] == [
        (),
        ("Fees",),
        ("Fees", "Refunds"),
        ("Contact",),
        (),
    ]


def test_12_a_lower_heading_without_a_main_heading_has_no_empty_entry() -> None:
    lines = [words(110, "t12b-1"), "### Made-up lower", words(50, "t12b-2")]
    assert [chunk.heading_path for chunk in chunk_page(lines)] == [(), ("Made-up lower",)]


def test_13_positions_count_over_the_whole_page_through_its_parts() -> None:
    chunks = chunk_page(GUIDE)
    assert [chunk.position for chunk in chunks] == [0, 1, 2, 3, 4]
    assert [chunk.part_index for chunk in chunks] == [0, 0, 0, 0, 1]


# --- tests 14 and 15: invariants over generated pages --------------------------------------------


def _sentences(rng: random.Random, count: int, seed: str, *, ends: bool = True) -> str:
    """``count`` filler words; with ``ends``, some of them end a sentence."""
    chosen = words(count, seed).split()
    if ends:
        for index in range(len(chosen) - 1):
            if rng.random() < 0.08:
                chosen[index] += rng.choice(".!?")
        chosen[-1] += "."
    return " ".join(chosen)


def _generated_page(rng: random.Random, number: int) -> list[str]:
    lines = []
    for index in range(rng.randint(1, 30)):
        seed = f"t14-{number}-{index}"
        kind = rng.random()
        if kind < 0.07:
            lines.append(f"# Made-up part {index}")
        elif kind < 0.22:
            lines.append(rng.choice(("## ", "### ")) + words(rng.randint(1, 8), seed))
        elif kind < 0.27:
            ends = rng.random() < 0.7
            lines.append(_sentences(rng, rng.randint(251, 800), seed, ends=ends))
        elif kind < 0.40:
            marker = rng.choice(("- ", "  - "))
            lines.append(marker + _sentences(rng, rng.randint(1, 89), seed))
        else:
            lines.append(_sentences(rng, rng.randint(1, 90), seed))
    return lines


def _check_invariants(lines: list[str], rule: ChunkingRule) -> list[Chunk]:
    chunks = chunk_page(lines, rule)
    assert chunk_page(lines, rule) == chunks  # the same input gives the same output
    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))
    expected = []  # each word of the page with its part, without the "# " lines
    part: int | None = None
    for line in lines:
        if line.startswith("# "):
            part = 0 if part is None else part + 1
            continue
        expected += [(part, word) for word in line.split()]
    assert [(chunk.part_index, word) for chunk in chunks for word in chunk.text.split()] == expected
    for chunk in chunks:
        assert 1 <= chunk.words <= rule.max_words
        assert chunk.lines
        assert all(line.strip() for line in chunk.lines)
        assert not any(line.startswith("# ") for line in chunk.lines)
    for before, chunk in zip(chunks, chunks[1:], strict=False):
        if before.part_index == chunk.part_index:  # not the first chunk of its part
            assert chunk.words >= rule.min_words or before.words + chunk.words > rule.max_words
    return chunks


def _check_generated_pages(rule: ChunkingRule) -> None:
    rng = random.Random(4)
    pages = [_generated_page(rng, number) for number in range(200)]
    chunks = [chunk for page in pages for chunk in _check_invariants(page, rule)]
    lines = [line for page in pages for line in page]
    # The pages reach every case the invariants are about.
    assert any(line.startswith("# ") for line in lines)
    assert any(line.startswith(("## ", "### ")) for line in lines)
    assert any(word_count(line) > 250 for line in lines)
    assert any(chunk.words == rule.max_words for chunk in chunks)
    assert any(chunk.words < rule.min_words for chunk in chunks)


def test_14_invariants_hold_over_200_generated_pages() -> None:
    _check_generated_pages(ChunkingRule())


def test_15_the_invariants_hold_for_another_rule() -> None:
    _check_generated_pages(ChunkingRule(120, 50, 20))


def test_15_the_rule_reads_the_three_settings() -> None:
    settings = Settings(chunk_max_words=300, chunk_heading_break_words=90, chunk_min_words=30)
    assert ChunkingRule.from_settings(settings) == ChunkingRule(300, 90, 30)
    assert ChunkingRule.from_settings(Settings()) == ChunkingRule() == ChunkingRule(250, 100, 40)


@pytest.mark.parametrize(
    "numbers",
    [(0, 100, 40), (250, 0, 40), (250, 100, 0), (250, 100, 100), (250, 260, 40), (250, 100, True)],
)
def test_15_a_rule_whose_numbers_break_the_settings_rules_is_refused(
    numbers: tuple[int, int, int],
) -> None:
    with pytest.raises(ValueError, match="chunking rule"):
        ChunkingRule(*numbers)


# --- tests 16 and 17: the D1 evidence ------------------------------------------------------------


def test_16_d1_the_evidence_holds_108_passages_in_37_groups() -> None:
    passages = d1_passages()
    assert len(passages) == 108
    assert len(D1_GROUPS) == 37
    # Each group is a run of passages in file order.
    assert [passage for group in D1_GROUPS for passage in group] == list(passages)
    assert all(passage.lines for passage in passages)


@pytest.mark.parametrize("group", D1_GROUPS, ids=_group_id)
def test_16_d1_chunk_page_gives_back_the_passages_of_each_group(
    group: tuple[D1Passage, ...],
) -> None:
    lines = [line for passage in group for line in passage.lines]
    chunks = chunk_page(lines)
    assert [chunk.lines for chunk in chunks] == [passage.lines for passage in group]
    assert [chunk.text for chunk in chunks] == [passage.text for passage in group]


def test_17_d1_word_count_counts_as_d1_did() -> None:
    plain = [passage for passage in d1_passages() if " " not in passage.text]
    assert len(plain) == 102
    assert [word_count(passage.text) for passage in plain] == [passage.words for passage in plain]


def test_17_word_count_counts_the_markers() -> None:
    assert word_count("## Made-up heading\n- made-up item\nmade-up | £10") == 9
    assert word_count("") == 0
    assert word_count("made-up text") == 2
