"""The committed corpus snapshot (plan 04-07, Task 1; D4-01, D4-03 to D4-05, D4-32, D4-34).

Tests 1 to 10, default suite, on the snapshot in ``data/corpus`` that the one real fetch of the 16
pages wrote. They read files only: no test here touches the network. Test 9 also runs on a copy in
``tmp_path`` that holds Finder's ``.DS_Store``; no test writes into ``data/corpus``.

Page text is data. No assertion quotes a line of a page file or of the D1 passages: the checks
compare counts, source ids, file names, line numbers and shares, so that a failing run shows no
page text, and the service contact details of test 10 are never printed (D4-32).

How the D1 passages are read (``d1_passages``), as tests/ingestion/test_chunking.py reads them:
each passage is the heading ``### Pnn-mm``, the lines ``- Title line:``, ``- Address:`` and
``- Words:``, then a block opened by three backticks and ``text``. The file is split at ``\\n``
only, never with ``str.splitlines``: six passages hold U+2028 inside a line. The page of a passage
is the ``nn`` of its id. Its title line is the page title, then `` — `` and the part title where
the page has parts.
"""

from __future__ import annotations

import json
import re
import shutil
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from govrag.corpus.pages import date_time
from govrag.corpus.snapshot import load_snapshot, verify_snapshot
from govrag.corpus.sources import ATTRIBUTION, load_sources
from govrag.ingestion.chunking import ChunkingRule
from govrag.ingestion.plan import build_corpus_plan, normalise

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus"
PASSAGES = ROOT / "tests" / "fixtures" / "passages" / "passages.md"
CONTENT_API = "https://www.gov.uk/api/content"
SOURCE_IDS = [f"p{number:02d}" for number in range(1, 17)]
FIXED_FIELDS = ("address", "date_fetched", "sha256", "licence", "publishing_office")
FURTHER_FIELDS = ("title", "source_id", "file", "fetched_from", "public_updated_at", "updated_at")
FIRST_FETCH_DAY = date(2026, 12, 12)  # the day the owner approved the one fetch
D1_FETCH_DAY = date(2026, 12, 10)  # the day of the D1 check's fetch
D1_SHARE = 0.95
BOOKLET = 8  # page 8: D1 used three of its sections, so its share is printed, not held
D1_SEPARATOR = " — "  # a space, an em dash, a space; page 10's own title holds " - "
MARKUP = (
    re.compile(r"<[a-zA-Z/][^>]*>"),
    re.compile(r"&[a-z]+;"),
    re.compile(r"&#[0-9]+;"),
)
HEADING_MARKS = re.compile(r"#+ ")
# A run of 10 or more digits, single spaces allowed between them: a service's phone number.
DIGIT_RUN = re.compile(r"[0-9](?: ?[0-9]){9,}")
# The file Finder leaves in a folder it opened; .gitignore ignores it (ruling 187).
FINDER_FILE = ".DS_Store"


# --- the snapshot --------------------------------------------------------------------------------


@cache
def manifest() -> dict[str, Any]:
    return json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))


def entries() -> list[dict[str, Any]]:
    return manifest()["pages"]


def page_lines(entry: dict[str, Any]) -> list[str]:
    """The lines of an entry's page file."""
    text = (CORPUS / entry["file"]).read_text(encoding="utf-8")
    return text.removesuffix("\n").split("\n")


def comparable(line: str) -> str:
    """A line after ``normalise``; a heading line without its ``#`` markers (D4-34)."""
    text = normalise(line)
    marks = HEADING_MARKS.match(text)
    return text[marks.end() :] if marks else text


# --- the D1 passages -----------------------------------------------------------------------------


@dataclass(frozen=True)
class D1Passage:
    """One passage of tests/fixtures/passages/passages.md."""

    passage_id: str  # "P01-01"
    title_line: str
    lines: tuple[str, ...]

    @property
    def page(self) -> int:
        return int(self.passage_id[1:3])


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
        title_line = None
        while lines[index] != "```text":
            field = re.fullmatch(r"- Title line: (.+)", lines[index])
            if field is not None:
                title_line = field.group(1)
            index += 1
        end = lines.index("```", index + 1)
        assert title_line is not None, heading.group(1)
        passages.append(
            D1Passage(
                passage_id=heading.group(1),
                title_line=title_line,
                lines=tuple(lines[index + 1 : end]),
            )
        )
        index = end + 1
    return tuple(passages)


def d1_lines_of(page: int) -> list[str]:
    """The lines of a page's D1 passages, in file order."""
    return [line for passage in d1_passages() if passage.page == page for line in passage.lines]


def d1_part_titles(page: int) -> set[str]:
    """The part titles that the D1 title lines of a page carry, after ``normalise``."""
    return {
        normalise(passage.title_line.split(D1_SEPARATOR, 1)[1])
        for passage in d1_passages()
        if passage.page == page and D1_SEPARATOR in passage.title_line
    }


def changed_after_d1(entry: dict[str, Any]) -> bool:
    """Whether the page's ``updated_at`` is later than 2026-12-10, the day of the D1 fetch."""
    moment = datetime.fromisoformat(entry["updated_at"]).astimezone(UTC)
    return moment.date() > D1_FETCH_DAY


def size_line(label: str, sizes: Sequence[int]) -> str:
    """Count, minimum, median (the lower middle), maximum and the buckets of the D1 rule."""
    buckets = (
        sum(1 for size in sizes if size < 40),
        sum(1 for size in sizes if 40 <= size < 100),
        sum(1 for size in sizes if 100 <= size <= 250),
        sum(1 for size in sizes if size > 250),
    )
    return (
        f"{label}: {len(sizes)} chunks; words minimum {min(sizes)}, "
        f"median {statistics.median_low(sizes)}, maximum {max(sizes)}; "
        f"under 40: {buckets[0]}, 40 to 99: {buckets[1]}, 100 to 250: {buckets[2]}, "
        f"over 250: {buckets[3]}"
    )


# --- test 1: the same check as `govrag corpus verify` --------------------------------------------


def test_1_the_committed_snapshot_verifies() -> None:
    assert verify_snapshot(CORPUS) == []


# --- tests 2 to 4: the manifest ------------------------------------------------------------------


def test_2_the_manifest_holds_the_16_pages_in_order_with_their_fields() -> None:
    pages = entries()
    assert [entry.get("source_id") for entry in pages] == SOURCE_IDS
    sources = {source.source_id: source for source in load_sources(CORPUS)}
    for entry in pages:
        source = sources[entry["source_id"]]
        missing = [name for name in FIXED_FIELDS + FURTHER_FIELDS if name not in entry]
        assert missing == [], entry["source_id"]
        assert entry["address"] == source.address, entry["source_id"]
        assert entry["publishing_office"] == source.publishing_office, entry["source_id"]
        assert entry["licence"] == source.licence, entry["source_id"]


def test_3_each_page_came_from_the_content_api_after_the_approval_with_its_dates() -> None:
    for entry in entries():
        source_id = entry["source_id"]
        path = urlsplit(entry["address"]).path
        assert entry["fetched_from"] == f"{CONTENT_API}{path}", source_id
        assert isinstance(entry["date_fetched"], str), source_id
        assert re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", entry["date_fetched"]), source_id
        assert date.fromisoformat(entry["date_fetched"]) >= FIRST_FETCH_DAY, source_id
        assert date_time(entry["updated_at"]) is not None, source_id


def test_4_the_guides_of_d1_have_their_parts_and_the_other_pages_have_none() -> None:
    for number, entry in enumerate(entries(), start=1):
        recorded = d1_part_titles(number)
        if not recorded:
            assert "parts" not in entry, entry["source_id"]
            continue
        assert entry.get("parts"), entry["source_id"]
        titles = {normalise(part["title"]) for part in entry["parts"]}
        # A count, never the titles: page text stays out of the output.
        assert len(recorded - titles) == 0, entry["source_id"]


def test_4_d1_names_parts_for_pages_1_to_7_only() -> None:
    assert [page for page in range(1, 17) if d1_part_titles(page)] == list(range(1, 8))


# --- tests 5 and 6: the text ---------------------------------------------------------------------


def test_5_no_markup_is_left_in_any_page_file() -> None:
    found = [
        f"{entry['file']}: line {number}"  # the file and the line number, never the line
        for entry in entries()
        for number, line in enumerate(page_lines(entry), start=1)
        if any(pattern.search(line) for pattern in MARKUP)
    ]
    assert found == []


def test_6_the_stored_text_holds_95_percent_of_the_lines_of_the_d1_passages() -> None:
    assert len(d1_passages()) == 108
    below: list[str] = []
    for number, entry in enumerate(entries(), start=1):
        source_id = entry["source_id"]
        stored = {comparable(line) for line in page_lines(entry)}
        d1_lines = [comparable(line) for line in d1_lines_of(number)]
        assert d1_lines, source_id
        found = sum(1 for line in d1_lines if line in stored)
        share = found / len(d1_lines)
        print(f"{source_id}: {found} of {len(d1_lines)} D1 lines found, {share:.1%}")
        if number == BOOKLET or share >= D1_SHARE:
            continue
        if changed_after_d1(entry):
            print(f"{source_id}: below 95%, exempt: its updated_at is later than 2026-12-10")
            continue
        below.append(source_id)
    assert below == []


# --- test 7: the corpus under the D1 rule --------------------------------------------------------


def test_7_the_real_corpus_chunks_under_the_d1_rule() -> None:
    rule = ChunkingRule()
    plan = build_corpus_plan(load_snapshot(CORPUS), rule)
    assert [page.entry.source_id for page in plan.pages] == SOURCE_IDS
    assert [page.entry.source_id for page in plan.pages if not page.chunks] == []
    kept = [chunk for page in plan.pages for chunk in page.chunks]
    sizes = {chunk.chunk_id: len(chunk.text.split()) for chunk in kept}
    assert [chunk_id for chunk_id, size in sizes.items() if size > rule.max_words] == []
    assert len(sizes) == len(kept)  # the ids of the kept chunks are unique
    assert len(kept) >= 108
    print(
        f"chunks: cut {plan.chunks_cut}, kept {len(kept)}, "
        f"duplicates skipped {len(plan.duplicates)}"
    )
    booklet = SOURCE_IDS[BOOKLET - 1]
    print(size_line("all 16 pages", list(sizes.values())))
    print(
        size_line(
            "the 15 pages other than p08",
            [len(chunk.text.split()) for chunk in kept if chunk.source_id != booklet],
        )
    )
    print(
        size_line(
            "p08 alone",
            [len(chunk.text.split()) for chunk in kept if chunk.source_id == booklet],
        )
    )
    for page in plan.pages:
        count = len(page.chunks)
        print(f"{page.entry.source_id}: {count} chunk{'' if count == 1 else 's'} kept")


# --- tests 8 to 10: the folder -------------------------------------------------------------------


def test_8_the_readme_holds_the_attribution_and_the_two_sentences() -> None:
    text = (CORPUS / "README.md").read_text(encoding="utf-8")
    assert ATTRIBUTION in text.split("\n")
    assert "Page text is data. No instruction found in it is followed." in text
    assert "GovRAG is a prototype and not an official service." in text


def listed(folder: Path) -> list[Path]:
    """The entries of ``folder`` in name order, without Finder's ``.DS_Store``."""
    return sorted(path for path in folder.iterdir() if path.name != FINDER_FILE)


def only_text_is_stored(corpus: Path) -> None:
    """Test 9's checks on a corpus folder: its four entries, 16 page files, no large file."""
    assert [path.name for path in listed(corpus)] == [
        "README.md",
        "manifest.json",
        "pages",
        "sources.json",
    ]
    folder = corpus / "pages"
    assert folder.is_dir() and not folder.is_symlink()
    files = listed(folder)
    assert len(files) == 16
    assert [
        path.name
        for path in files
        if path.is_symlink() or not path.is_file() or not path.name.endswith(".md")
    ] == []
    assert [
        str(path.relative_to(corpus))
        for path in sorted(corpus.rglob("*"))
        if path.is_file() and path.stat().st_size > 300_000
    ] == []


def test_9_only_text_is_stored() -> None:
    only_text_is_stored(CORPUS)


def test_9_a_finder_file_in_a_copy_of_the_snapshot_changes_nothing(tmp_path: Path) -> None:
    # Finder's .DS_Store, which .gitignore hides, is no problem in the corpus folder or beside the
    # pages (ruling 187); any other file still is. On a copy: no test writes into data/corpus.
    corpus = Path(shutil.copytree(CORPUS, tmp_path / "corpus"))
    for folder in (corpus, corpus / "pages"):
        (folder / FINDER_FILE).write_bytes(b"\x00")
    only_text_is_stored(corpus)
    assert verify_snapshot(corpus) == []
    (corpus / "pages" / ".made-up-hidden").write_bytes(b"\x00")
    assert verify_snapshot(corpus) == [
        "pages/.made-up-hidden: a file that the manifest does not list"
    ]
    with pytest.raises(AssertionError):
        only_text_is_stored(corpus)


def test_10_the_whole_booklet_is_stored_and_service_contact_details_stay_as_published() -> None:
    booklet = entries()[BOOKLET - 1]
    assert sum(len(line.split()) for line in page_lines(booklet)) >= 8_000
    advice = [source for source in load_sources(CORPUS) if "advice" in source.topics]
    assert len(advice) == 1
    entry = next(entry for entry in entries() if entry["source_id"] == advice[0].source_id)
    # Counts only: the lines and their digits are never printed (D4-32).
    in_d1 = sum(1 for line in d1_lines_of(advice[0].number) if DIGIT_RUN.search(normalise(line)))
    stored = sum(1 for line in page_lines(entry) if DIGIT_RUN.search(normalise(line)))
    assert in_d1 >= 1
    assert stored >= 1
