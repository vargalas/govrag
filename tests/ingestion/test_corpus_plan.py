"""The plan of an ingest: tags, chunk ids, deduplication and embedding texts (plan 04-03, Task 2).

Tests 22 to 37, default suite, on corpora that ``write_corpus`` writes in ``tmp_path`` (D4-06 to
D4-08, D4-26, D4-27). Every page here is invented; no test writes into ``data/corpus``.

- One NFC case of test 30 changes a written page file by hand and gives its entry the new
  SHA-256: the converter writes NFC and the snapshot refuses any other form, so no snapshot that
  ``write_corpus`` writes can hold a copy in NFD.
- Test 24 reads the D1 passages with a copy of ``d1_passages`` of test_chunking.py, which splits
  the file at ``\\n`` only: six passages hold U+2028 inside a line.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pytest

from corpus_helpers import (
    OFFICE,
    SITE,
    SMALL_CORPUS,
    FixturePage,
    body_reply,
    words,
    write_corpus,
)
from govrag.corpus.pages import Part
from govrag.corpus.snapshot import corpus_hash
from govrag.corpus.sources import LICENCE
from govrag.ingestion import plan as plan_module
from govrag.ingestion.chunking import ChunkingRule, chunk_page
from govrag.ingestion.identity import PIPELINE_VERSION
from govrag.ingestion.plan import (
    CorpusPlan,
    Duplicate,
    PlanError,
    SizeSummary,
    build_corpus_plan,
    chunk_id,
    embed_sha256,
    embedding_text,
    normalise,
)

ROOT = Path(__file__).resolve().parents[2]
PASSAGES = ROOT / "tests" / "fixtures" / "passages" / "passages.md"
EMBED_PASSAGES = ROOT / "tests" / "fixtures" / "passages" / "embed-passages.json"
RULE = ChunkingRule()
SENTINEL = "numbatword"  # a made-up word that no message may quote

# A block of 64 words that is a chunk of its own wherever it stands below: the chunk before it has
# at least 100 words, so its heading starts a new chunk, and it is long enough not to join.
SHARED_HEADING = "Made-up shared heading"
SHARED_WORDS = words(60, "shared")
SHARED = f"<h2>{SHARED_HEADING}</h2><p>{SHARED_WORDS}.</p>"
SHARED_TEXT = f"## {SHARED_HEADING}\n{SHARED_WORDS}."


def made_up_page(number: int, html: str, *, title: str | None = None) -> FixturePage:
    title = f"Made-up page {number}" if title is None else title
    return FixturePage.of(number, body_reply(f"/made-up-page-{number}", title, html))


def page_a(block: str | None = SHARED) -> FixturePage:
    """Page 1: 110 words, then the block (positions 0 and 1); without the block, position 0."""
    return made_up_page(1, f"<p>{words(110, 'a-1')}.</p>{block or ''}")


def page_b(block: str = SHARED) -> FixturePage:
    """Page 2: 120 words, the block and 200 words (positions 0, 1 and 2)."""
    return made_up_page(2, f"<p>{words(120, 'b-1')}.</p>{block}<p>{words(200, 'b-3')}.</p>")


def plan_of(folder: Path, pages: tuple[FixturePage, ...] = SMALL_CORPUS) -> CorpusPlan:
    return build_corpus_plan(write_corpus(folder, pages), RULE)


def positions(plan: CorpusPlan, index: int) -> list[int]:
    return [chunk.position for chunk in plan.pages[index].chunks]


def fingerprints(plan: CorpusPlan) -> dict[str, str]:
    return {page.entry.source_id: page.fingerprint for page in plan.pages}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- tests 22 to 24: ids and texts ---------------------------------------------------------------


def test_22_the_chunk_id_is_the_source_id_and_12_hex_digits_of_the_normalised_text() -> None:
    text = "## Made-up heading\nMade-up text with a café, and more made-up text."
    identifier = chunk_id("p01", text)
    assert re.fullmatch(r"p\d\d-[0-9a-f]{12}", identifier)
    assert identifier == "p01-" + sha256(normalise(text))[:12]
    assert chunk_id("p01", text) == identifier
    assert chunk_id("p01", text.replace("Made-up text", "Made-up test")) != identifier
    # White space and the Unicode form do not change the id.
    assert chunk_id("p01", text.replace("Made-up text", "Made-up text")) == identifier
    assert chunk_id("p01", text.replace("Made-up text", "Made-up  text")) == identifier
    assert chunk_id("p01", text.replace("\n", " ")) == identifier
    nfd = unicodedata.normalize("NFD", text)
    assert nfd != text
    assert chunk_id("p01", nfd) == identifier
    # Letter case does.
    assert chunk_id("p01", text.replace("Made-up text", "made-up text")) != identifier
    # Another page gives another id for the same text.
    assert chunk_id("p12", text) == "p12-" + identifier.removeprefix("p01-")


def test_22_normalise_is_nfc_with_white_space_collapsed_and_case_kept() -> None:
    assert normalise("  Made-Up  \n\tcafé text  ") == "Made-Up café text"
    assert normalise("") == ""


def test_23_the_embedding_text_is_the_title_line_then_the_chunk_text() -> None:
    assert embedding_text("Page", "Part", "a\nb") == "Page — Part\na\nb"
    assert embedding_text("Page", "", "a\nb") == "Page\na\nb"
    assert embed_sha256("Page\na\nb") == sha256("Page\na\nb")
    assert embed_sha256("Page — Part\na\nb") == sha256("Page — Part\na\nb")


def d1_passages() -> list[tuple[str, str]]:
    """Each passage's title line and text, in file order (a copy of test_chunking's reader)."""
    lines = PASSAGES.read_text(encoding="utf-8").split("\n")
    passages = []
    index = 0
    while index < len(lines):
        heading = re.fullmatch(r"### P\d\d-\d\d", lines[index])
        index += 1
        if heading is None:
            continue
        title_line = None
        while lines[index] != "```text":
            if lines[index].startswith("- Title line: "):
                title_line = lines[index].removeprefix("- Title line: ")
            index += 1
        end = lines.index("```", index + 1)
        assert title_line is not None
        passages.append((title_line, "\n".join(lines[index + 1 : end])))
        index = end + 1
    return passages


def test_24_d1_the_embedding_texts_are_the_108_inputs_of_the_d1_check() -> None:
    inputs = json.loads(EMBED_PASSAGES.read_text(encoding="utf-8"))["input"]
    passages = d1_passages()
    assert len(passages) == len(inputs) == 108
    assert sum(" " in text for _, text in passages) == 6
    for (title_line, text), sent in zip(passages, inputs, strict=True):
        assert title_line.count(" — ") <= 1
        page_title, _, part_title = title_line.partition(" — ")
        assert embedding_text(page_title, part_title, text) == sent


# --- tests 25 to 27: the tags of the planned chunks ----------------------------------------------


def test_25_every_chunk_and_page_of_the_plan_carries_its_tags(tmp_path: Path) -> None:
    snapshot = write_corpus(tmp_path)
    plan = build_corpus_plan(snapshot, RULE)
    assert [page.entry for page in plan.pages] == list(snapshot.entries)
    assert [page.topics for page in plan.pages] == [
        ("made-up-guide",),
        ("made-up-table",),
        ("made-up-start",),
    ]
    assert [page.topics for page in plan.pages] == [source.topics for source in snapshot.sources]
    assert [
        (page.entry.title, page.entry.address, page.entry.publishing_office, page.entry.licence)
        for page in plan.pages
    ] == [
        ("Made-up guide", SITE + "/made-up-guide", OFFICE, LICENCE),
        ("Made-up table page – costs", SITE + "/made-up-table-page", OFFICE, LICENCE),
        ("Made-up start page", SITE + "/made-up-start-page", OFFICE, LICENCE),
    ]
    for page in plan.pages:
        chunks = chunk_page(snapshot.lines_of(page.entry), RULE)
        assert len(page.chunks) == len(chunks)
        for planned, chunk in zip(page.chunks, chunks, strict=True):
            assert planned.source_id == page.entry.source_id
            assert planned.position == chunk.position
            assert planned.chunk_id == chunk_id(page.entry.source_id, chunk.text)
            assert planned.text == chunk.text
            assert planned.words == chunk.words
            assert planned.heading_path == chunk.heading_path
            assert planned.embedding_text == embedding_text(
                page.entry.title, planned.part_title, chunk.text
            )
            assert planned.embed_sha256 == embed_sha256(planned.embedding_text)
    assert [chunk.heading_path for chunk in plan.pages[0].chunks] == [
        (),
        ("Made-up first heading",),
        ("Made-up first heading", "Made-up lower heading"),
        (),
        ("Made-up second heading",),
    ]


def test_26_a_chunk_of_a_guide_carries_the_address_and_title_of_its_part(tmp_path: Path) -> None:
    plan = plan_of(tmp_path)
    guide, table, start = plan.pages
    assert guide.entry.parts == (
        Part(slug="made-up-overview", title="Made-up overview"),
        Part(slug="made-up-details", title="Made-up details"),
    )
    # The first part has the page's address; the second has the page's address and its slug.
    page_address = SITE + "/made-up-guide"
    assert [(chunk.part_title, chunk.address) for chunk in guide.chunks] == [
        ("Made-up overview", page_address),
        ("Made-up overview", page_address),
        ("Made-up overview", page_address),
        ("Made-up details", page_address + "/made-up-details"),
        ("Made-up details", page_address + "/made-up-details"),
    ]
    # The guide's title is the page title of every chunk, with the part title beside it.
    assert guide.entry.title == "Made-up guide"
    for chunk in guide.chunks:
        assert chunk.embedding_text.startswith(f"Made-up guide — {chunk.part_title}\n")
    # A page without parts: its own address, and no part title.
    for page in (table, start):
        assert page.entry.parts == ()
        assert {(chunk.part_title, chunk.address) for chunk in page.chunks} == {
            ("", page.entry.address)
        }


def test_27_the_embedding_text_of_a_chunk_starts_with_its_title_line(tmp_path: Path) -> None:
    plan = plan_of(tmp_path)
    guide, table, start = plan.pages
    for chunk in guide.chunks:
        assert chunk.embedding_text == f"Made-up guide — {chunk.part_title}\n{chunk.text}"
    for chunk in table.chunks:
        assert chunk.embedding_text == f"Made-up table page – costs\n{chunk.text}"
    for chunk in start.chunks:
        assert chunk.embedding_text == f"Made-up start page\n{chunk.text}"
    for page in plan.pages:
        for chunk in page.chunks:
            assert chunk.embed_sha256 == sha256(chunk.embedding_text)


# --- tests 28 to 31: deduplication and the counts ------------------------------------------------


def test_28_a_block_on_two_pages_is_kept_once_on_the_page_with_the_lower_number(
    tmp_path: Path,
) -> None:
    plan = plan_of(tmp_path, (page_a(), page_b()))
    a, b = plan.pages
    assert positions(plan, 0) == [0, 1]
    assert a.chunks[1].text == SHARED_TEXT
    assert a.chunks[1].chunk_id == chunk_id("p01", SHARED_TEXT)
    # The second page keeps its other chunks, at their positions.
    assert positions(plan, 1) == [0, 2]
    assert SHARED_TEXT not in [chunk.text for chunk in b.chunks]
    assert plan.duplicates == (
        Duplicate(
            source_id="p02",
            position=1,
            chunk_id=chunk_id("p02", SHARED_TEXT),
            repeats=a.chunks[1].chunk_id,
        ),
    )


def test_29_a_block_twice_on_one_page_is_kept_once(tmp_path: Path) -> None:
    page = made_up_page(
        1, f"<p>{words(110, 'c-1')}.</p>{SHARED}<p>{words(200, 'c-3')}.</p>{SHARED}"
    )
    plan = plan_of(tmp_path, (page,))
    assert positions(plan, 0) == [0, 1, 2]
    kept = plan.pages[0].chunks[1]
    assert kept.text == SHARED_TEXT
    assert plan.duplicates == (Duplicate("p01", 3, kept.chunk_id, kept.chunk_id),)
    assert plan.chunks_cut == 4


def test_30_texts_that_differ_only_in_white_space_are_duplicates(tmp_path: Path) -> None:
    # The same words as one paragraph on page 1 and as two on page 2.
    halves = (" ".join(SHARED_WORDS.split()[:30]), " ".join(SHARED_WORDS.split()[30:]))
    split = f"<h2>{SHARED_HEADING}</h2><p>{halves[0]}</p><p>{halves[1]}.</p>"
    snapshot = write_corpus(tmp_path, (page_a(), page_b(split)))
    plan = build_corpus_plan(snapshot, RULE)
    copy = chunk_page(snapshot.lines_of(plan.pages[1].entry), RULE)[1]
    assert copy.text != SHARED_TEXT
    assert normalise(copy.text) == normalise(SHARED_TEXT)
    assert positions(plan, 1) == [0, 2]
    assert plan.duplicates == (
        Duplicate("p02", 1, chunk_id("p02", copy.text), plan.pages[0].chunks[1].chunk_id),
    )


def test_30_texts_that_differ_only_in_their_unicode_form_are_duplicates(tmp_path: Path) -> None:
    block = f"<h2>{SHARED_HEADING}</h2><p>{words(59, 'cafe')} café.</p>"
    snapshot = write_corpus(tmp_path, (page_a(block), page_b(block)))
    # Page 2's file is changed by hand to NFD, and its entry gets the file's new SHA-256.
    entry = snapshot.entries[1]
    path = snapshot.corpus_dir / entry.file
    nfc = path.read_text(encoding="utf-8")
    nfd = nfc.replace("café", unicodedata.normalize("NFD", "café"))
    assert nfd != nfc
    path.write_bytes(nfd.encode("utf-8"))
    entries = (snapshot.entries[0], dataclasses.replace(entry, sha256=sha256(nfd)))
    snapshot = dataclasses.replace(snapshot, entries=entries, corpus_hash=corpus_hash(entries))
    plan = build_corpus_plan(snapshot, RULE)
    copy = chunk_page(snapshot.lines_of(entries[1]), RULE)[1]
    assert copy.text != plan.pages[0].chunks[1].text
    assert positions(plan, 1) == [0, 2]
    assert plan.duplicates == (
        Duplicate("p02", 1, chunk_id("p02", copy.text), plan.pages[0].chunks[1].chunk_id),
    )


def test_30_texts_that_differ_in_letter_case_are_not_duplicates(tmp_path: Path) -> None:
    upper = f"<h2>Made-up Shared heading</h2><p>{SHARED_WORDS}.</p>"
    plan = plan_of(tmp_path, (page_a(), page_b(upper)))
    assert plan.duplicates == ()
    assert positions(plan, 1) == [0, 1, 2]


def test_31_the_sizes_of_the_small_corpus(tmp_path: Path) -> None:
    plan = plan_of(tmp_path)
    # The sizes that plan 04-02 simulated for this corpus under the D1 rule (its Task 2, ruling 22).
    assert [chunk.words for page in plan.pages for chunk in page.chunks] == [
        102,
        134,
        54,
        115,
        76,
        110,
        64,
        125,
    ]
    assert plan.chunks_cut == 8
    assert plan.duplicates == ()
    # The median of an even count is the lower of the two middle sizes: 102, not 106.
    assert plan.sizes == SizeSummary(
        count=8,
        minimum=54,
        median=102,
        maximum=134,
        under_min=0,
        buckets=(("under 40", 0), ("40 to 99", 3), ("100 to 250", 5), ("over 250", 0)),
    )


def test_31_chunks_cut_counts_kept_and_skipped_chunks(tmp_path: Path) -> None:
    short = made_up_page(3, f"<p>{words(20, 'short')}.</p>")
    plan = plan_of(tmp_path, (page_a(), page_b(), short))
    kept = [chunk.words for page in plan.pages for chunk in page.chunks]
    assert sorted(kept) == [20, 64, 110, 120, 200]
    assert len(plan.duplicates) == 1
    assert plan.chunks_cut == len(kept) + len(plan.duplicates) == 6
    # The sizes are those of the kept chunks.
    assert plan.sizes == SizeSummary(
        count=5,
        minimum=20,
        median=110,
        maximum=200,
        under_min=1,
        buckets=(("under 40", 1), ("40 to 99", 1), ("100 to 250", 3), ("over 250", 0)),
    )


def test_31_the_buckets_follow_the_numbers_of_the_rule(tmp_path: Path) -> None:
    rule = ChunkingRule(120, 50, 20)
    plan = build_corpus_plan(write_corpus(tmp_path), rule)
    kept = [chunk.words for page in plan.pages for chunk in page.chunks]
    assert plan.sizes.buckets == (
        ("under 20", sum(size < 20 for size in kept)),
        ("20 to 49", sum(20 <= size < 50 for size in kept)),
        ("50 to 120", sum(50 <= size <= 120 for size in kept)),
        ("over 120", 0),
    )
    assert plan.sizes.count == sum(count for _, count in plan.sizes.buckets) == len(kept)
    assert plan.sizes.under_min == plan.sizes.buckets[0][1]
    assert (plan.sizes.minimum, plan.sizes.maximum) == (min(kept), max(kept))


# --- tests 32 to 34: fingerprints and the corpus hash --------------------------------------------


def test_32_the_same_snapshot_gives_the_same_fingerprints(tmp_path: Path) -> None:
    snapshot = write_corpus(tmp_path / "one")
    first = fingerprints(build_corpus_plan(snapshot, RULE))
    assert fingerprints(build_corpus_plan(snapshot, RULE)) == first
    # A snapshot of the same pages in another folder, too.
    assert fingerprints(plan_of(tmp_path / "two")) == first
    assert len(set(first.values())) == 3
    assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in first.values())


def _table_page_changed(change: str) -> FixturePage:
    table = SMALL_CORPUS[1]
    reply = table.reply
    if change == "line":
        body = reply["details"]["body"].replace("<p>", "<p>made-up ", 1)
        return table.with_reply({**reply, "details": {**reply["details"], "body": body}})
    if change == "title":
        return table.with_reply({**reply, "title": "Made-up other title"})
    if change == "topic":
        return dataclasses.replace(table, topics=("made-up-other-topic",))
    assert change == "address"
    return FixturePage.of(2, {**reply, "base_path": "/made-up-other-page"}, topics=table.topics)


@pytest.mark.parametrize("change", ["line", "title", "topic", "address"])
def test_32_a_change_of_one_page_changes_its_fingerprint_and_no_other(
    tmp_path: Path, change: str
) -> None:
    before = fingerprints(plan_of(tmp_path / "before"))
    pages = (SMALL_CORPUS[0], _table_page_changed(change), SMALL_CORPUS[2])
    after = fingerprints(plan_of(tmp_path / "after", pages))
    assert [source_id for source_id in before if before[source_id] != after[source_id]] == ["p02"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("title", "Made-up other title"),
        ("address", SITE + "/made-up-other-page"),
        ("publishing_office", "Made-up Other Office"),
        ("licence", "Made-up licence"),
        ("date_fetched", "2026-12-13"),
    ],
)
def test_32_every_value_of_the_page_row_is_in_the_fingerprint(
    tmp_path: Path, field: str, value: str
) -> None:
    # The values an ingest stores for a page version; the entry is changed by hand, so that one
    # value changes alone. The file's SHA-256 changes with a line, above.
    snapshot = write_corpus(tmp_path)
    before = fingerprints(build_corpus_plan(snapshot, RULE))
    entries = list(snapshot.entries)
    entries[1] = dataclasses.replace(entries[1], **{field: value})
    after = fingerprints(
        build_corpus_plan(dataclasses.replace(snapshot, entries=tuple(entries)), RULE)
    )
    assert [source_id for source_id in before if before[source_id] != after[source_id]] == ["p02"]


def test_32_a_parts_slug_is_in_the_fingerprint_through_its_chunks_address(tmp_path: Path) -> None:
    # A part's slug is in no line of the file and in no embedding text: it reaches the stored rows
    # only through the address of the part's chunks.
    snapshot = write_corpus(tmp_path)
    before_plan = build_corpus_plan(snapshot, RULE)
    guide = snapshot.entries[0]
    parts = (guide.parts[0], dataclasses.replace(guide.parts[1], slug="made-up-other-slug"))
    entries = (dataclasses.replace(guide, parts=parts), *snapshot.entries[1:])
    after_plan = build_corpus_plan(dataclasses.replace(snapshot, entries=entries), RULE)
    assert [chunk.address for chunk in after_plan.pages[0].chunks][3:] == [
        SITE + "/made-up-guide/made-up-other-slug"
    ] * 2
    before, after = fingerprints(before_plan), fingerprints(after_plan)
    assert [source_id for source_id in before if before[source_id] != after[source_id]] == ["p01"]


def test_33_when_the_first_holder_loses_a_block_the_other_page_keeps_its_copy(
    tmp_path: Path,
) -> None:
    shared = plan_of(tmp_path / "shared", (page_a(), page_b()))
    lost = plan_of(tmp_path / "lost", (page_a(None), page_b()))
    # Page 2's file is the same, yet its fingerprint changes: it now keeps the block (D4-26).
    assert shared.pages[1].entry.sha256 == lost.pages[1].entry.sha256
    assert shared.pages[1].fingerprint != lost.pages[1].fingerprint
    assert positions(lost, 1) == [0, 1, 2]
    assert lost.pages[1].chunks[1].text == SHARED_TEXT
    assert lost.duplicates == ()


def test_33_when_a_page_with_a_lower_number_gains_a_block_the_later_copy_is_skipped(
    tmp_path: Path,
) -> None:
    alone = plan_of(tmp_path / "alone", (page_a(None), page_b()))
    gained = plan_of(tmp_path / "gained", (page_a(), page_b()))
    assert alone.pages[1].entry.sha256 == gained.pages[1].entry.sha256
    assert alone.pages[1].fingerprint != gained.pages[1].fingerprint
    copy = alone.pages[1].chunks[1]
    assert copy.text == SHARED_TEXT
    assert gained.duplicates == (
        Duplicate("p02", copy.position, copy.chunk_id, gained.pages[0].chunks[1].chunk_id),
    )


def test_34_the_plan_carries_the_corpus_hash_of_its_snapshot(tmp_path: Path) -> None:
    snapshot = write_corpus(tmp_path)
    assert build_corpus_plan(snapshot, RULE).corpus_hash == snapshot.corpus_hash
    assert re.fullmatch(r"[0-9a-f]{64}", snapshot.corpus_hash)


# --- test 35: what stops a plan ------------------------------------------------------------------


def _with_colliding_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the first 12 hex digits of every hash 0: chunk ids collide, full hashes stay apart."""
    real = plan_module._sha256
    monkeypatch.setattr(plan_module, "_sha256", lambda text: "0" * 12 + real(text)[12:])


def test_35_two_texts_on_one_page_with_one_chunk_id_stop_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = write_corpus(tmp_path)
    _with_colliding_ids(monkeypatch)
    with pytest.raises(PlanError) as caught:
        build_corpus_plan(snapshot, RULE)
    message = str(caught.value)
    assert "p01-000000000000" in message
    assert "positions 0 and 1" in message


def test_35_a_skipped_copy_is_checked_for_a_collision_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Page 2's second chunk repeats page 1's only chunk, so it is skipped; its chunk id is still
    # checked against the other chunks of page 2, kept or skipped.
    first = made_up_page(1, SHARED)
    second = made_up_page(2, f"<p>{words(120, 'b-1')}.</p>{SHARED}")
    snapshot = write_corpus(tmp_path, (first, second))
    plan = build_corpus_plan(snapshot, RULE)
    assert (positions(plan, 0), positions(plan, 1)) == ([0], [0])
    assert plan.duplicates == (
        Duplicate("p02", 1, chunk_id("p02", SHARED_TEXT), plan.pages[0].chunks[0].chunk_id),
    )
    _with_colliding_ids(monkeypatch)
    with pytest.raises(PlanError) as caught:
        build_corpus_plan(snapshot, RULE)
    assert str(caught.value) == (
        "p02: the chunks at positions 0 and 1 have different texts and the same chunk id "
        "p02-000000000000"
    )


def test_35_a_page_whose_part_lines_differ_from_its_entry_stops_the_plan(tmp_path: Path) -> None:
    snapshot = write_corpus(tmp_path)
    guide = snapshot.entries[0]
    for parts in (guide.parts[:1], ()):
        entries = (dataclasses.replace(guide, parts=parts), *snapshot.entries[1:])
        with pytest.raises(PlanError, match="^p01: "):
            build_corpus_plan(dataclasses.replace(snapshot, entries=entries), RULE)


def test_35_a_page_without_a_source_stops_the_plan(tmp_path: Path) -> None:
    snapshot = write_corpus(tmp_path)
    with pytest.raises(PlanError, match="^p03: "):
        build_corpus_plan(dataclasses.replace(snapshot, sources=snapshot.sources[:2]), RULE)


# --- test 36: the pin of the pipeline ------------------------------------------------------------


def test_36_the_pin_of_the_pipeline(tmp_path: Path) -> None:
    # The SHA-256 over "<chunk_id> <embed_sha256>\n" of every kept chunk of SMALL_CORPUS under the
    # D1 rule. A change of parsing, chunking or the embedding text changes it: then raise
    # PIPELINE_VERSION in govrag/ingestion/identity.py, so that the new output goes into a new
    # index (D4-11), and update both lines below in the same change.
    assert PIPELINE_VERSION == 1
    pin = "7465dfd2b633cf84595238b1ce3b7bc8067868b8d6101a212d9839e34c6b9e32"
    plan = plan_of(tmp_path)
    lines = "".join(
        f"{chunk.chunk_id} {chunk.embed_sha256}\n" for page in plan.pages for chunk in page.chunks
    )
    assert sha256(lines) == pin, (
        "the pipeline's output changed: raise PIPELINE_VERSION and update this constant in the "
        "same change"
    )


# --- test 37: no chunk text in errors and records ------------------------------------------------


def test_37_no_error_and_no_record_of_the_plan_holds_chunk_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marked = f"<h2>Made-up {SENTINEL} heading</h2><p>{words(59, 'marked')} {SENTINEL}.</p>"
    a = made_up_page(1, f"<p>{words(109, 'a-1')} {SENTINEL}.</p>{marked}")
    b = made_up_page(
        2,
        f"<p>{words(119, 'b-1')} {SENTINEL}.</p>{marked}<p>{words(199, 'b-3')} {SENTINEL}.</p>",
    )
    snapshot = write_corpus(tmp_path, (a, b))
    plan = build_corpus_plan(snapshot, RULE)
    assert all(SENTINEL in chunk.text for page in plan.pages for chunk in page.chunks)
    assert len(plan.duplicates) == 1
    shown = [repr(plan.duplicates), str(plan.duplicates), repr(plan.sizes), str(plan.sizes)]
    errors: list[PlanError] = []
    with monkeypatch.context() as patch:
        _with_colliding_ids(patch)
        with pytest.raises(PlanError) as caught:
            build_corpus_plan(snapshot, RULE)
        errors.append(caught.value)
    made_up_part = (Part(slug="made-up-part", title=f"Made-up {SENTINEL} part"),)
    for broken in (
        dataclasses.replace(snapshot, sources=snapshot.sources[:1]),
        dataclasses.replace(
            snapshot,
            entries=(
                snapshot.entries[0],
                dataclasses.replace(snapshot.entries[1], parts=made_up_part),
            ),
        ),
    ):
        with pytest.raises(PlanError) as caught:
            build_corpus_plan(broken, RULE)
        errors.append(caught.value)
    assert len(errors) == 3
    for error in errors:
        shown += [str(error), repr(error)]
    for text in shown:
        assert SENTINEL not in text
