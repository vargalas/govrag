"""The test embedder, what the replies reported, and the payload of a run (plan 04-06, Task 1).

Tests 1 to 15, default suite (D4-13, D4-21, D4-26, D4-29, M6). The settings are loaded in the test
process after ``monkeypatch.setenv``; every model call goes to the test embedder on 127.0.0.1, and
no test opens a database connection. The cases that change one value of a page alone follow the
pattern of test 32 in tests/ingestion/test_corpus_plan.py: a hand-adjusted entry.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import math
import time
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from corpus_helpers import (
    SHARED_BLOCK,
    SHARED_BLOCK_CORPUS,
    SITE,
    SMALL_CORPUS,
    FixturePage,
    body_reply,
    without_shared_block,
    words,
    write_corpus,
)
from embedding_helpers import DIM, OTHER_MODEL, TEST_MODEL, bag_vector, serving_embedder
from govrag.config import Settings, load_settings
from govrag.guard import (
    STAND_IN_FINGERPRINT,
    STAND_IN_MODEL,
    carries_stand_in_marker,
    refuse_stand_in_output,
)
from govrag.ingestion import origins as origins_module
from govrag.ingestion.chunking import ChunkingRule
from govrag.ingestion.identity import identity_from
from govrag.ingestion.origins import (
    MixedModels,
    OriginError,
    ReplyOrigin,
    one_model,
    origins_since,
    reply_origins,
)
from govrag.ingestion.payload import (
    PagesDiff,
    build_payload,
    diff_pages,
    duplicate_shifts,
    texts_to_embed,
)
from govrag.ingestion.plan import CorpusPlan, build_corpus_plan
from govrag.llm.embeddings import build_embeddings

RULE = ChunkingRule()
SENTINEL = "numbatword"  # a made-up word that the server must not keep
STARTED_AT = "2026-12-13T09:30:00+00:00"
CLOSED_ENDPOINT = "http://127.0.0.1:9/v1"  # only read for the identity; nothing is sent there
IDENTITY_KEYS = {
    "embed_model",
    "embed_backend",
    "served_by",
    "embed_dim",
    "pipeline_version",
    "chunk_max_words",
    "chunk_heading_break_words",
    "chunk_min_words",
}
RUN_KEYS = {
    "started_at",
    "corpus_hash",
    "reported_model",
    "embedding_calls",
    "pages_added",
    "pages_changed",
    "pages_retired",
    "pages_unchanged",
    "chunks_added",
    "vectors_added",
    "duplicates_skipped",
    "report",
}
REPORT_KEYS = {
    "reported",
    "provider",
    "duplicates",
    "duplicate_shifts",
    "chunks_cut",
    "chunk_sizes",
}
PAGE_KEYS = {
    "action",
    "source_id",
    "fingerprint",
    "file_sha256",
    "title",
    "address",
    "publishing_office",
    "licence",
    "topics",
    "date_fetched",
    "chunks",
}
CHUNK_KEYS = {
    "position",
    "chunk_id",
    "embed_sha256",
    "text",
    "words",
    "part_title",
    "address",
    "heading_path",
}
PLAIN_TYPES = (dict, list, str, int, float, bool, type(None))


@pytest.fixture
def settings_for(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Settings]:
    """Settings of the test profile for an OpenAI-compatible endpoint at ``url``."""

    def _settings(url: str = CLOSED_ENDPOINT, **more: str) -> Settings:
        values = {
            "GOVRAG_PROFILE": "test",
            "GOVRAG_EMBED_BACKEND": "openai-compatible",
            "GOVRAG_EMBED_BASE_URL": url,
            "GOVRAG_EMBED_MODEL": TEST_MODEL,
            **more,
        }
        for name, value in values.items():
            monkeypatch.setenv(name, value)
        return load_settings()

    return _settings


@pytest.fixture
def embedder() -> Iterator[Any]:
    with serving_embedder() as server:
        yield server


def plan_of(folder: Path, pages: tuple[FixturePage, ...] = SMALL_CORPUS) -> CorpusPlan:
    return build_corpus_plan(write_corpus(folder, pages), RULE)


def fingerprints(plan: CorpusPlan) -> dict[str, str]:
    return {page.entry.source_id: page.fingerprint for page in plan.pages}


def stored_state(plan: CorpusPlan) -> dict[str, tuple[str, frozenset[str]]]:
    """What ``current_chunks`` reads after a run of ``plan``: file checksum and kept chunk ids."""
    return {
        page.entry.source_id: (page.entry.sha256, frozenset(c.chunk_id for c in page.chunks))
        for page in plan.pages
    }


def changed_ids(diff: PagesDiff) -> list[str]:
    return [page.entry.source_id for page in diff.changed]


def embedded_payload(
    plan: CorpusPlan,
    settings: Settings,
    *,
    current: dict[str, str] | None = None,
    stored: dict[str, tuple[str, frozenset[str]]] | None = None,
    origins: list[ReplyOrigin] | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """The payload of a run of the test embedder: every missing text embedded by ``bag_vector``."""
    diff = diff_pages(plan, current or {})
    vectors = {sha: bag_vector(text) for sha, text in texts_to_embed(diff, set())}
    return build_payload(
        identity=identity_from(settings),
        plan=plan,
        diff=diff,
        stored=stored or {},
        vectors=vectors,
        origins=[ReplyOrigin(TEST_MODEL, None, 1)] if origins is None else origins,
        provider=provider,
        started_at=STARTED_AT,
    )


def walk(value: object, path: str = "payload") -> Iterator[tuple[str, object]]:
    yield path, value
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"{path}[{key!r}]:key", key
            yield from walk(item, f"{path}[{key!r}]")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from walk(item, f"{path}[{index}]")


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def made_up_texts(count: int) -> list[str]:
    return [f"Made-up text {index} {SENTINEL} {words(20, f't-{index}')}" for index in range(count)]


# --- tests 1 to 3: the test embedder ------------------------------------------------------------


def test_01_bag_vector_counts_lower_cased_words_in_1024_cells_at_unit_length() -> None:
    def cell(word: str) -> int:
        return int.from_bytes(hashlib.sha256(word.encode("utf-8")).digest(), "big") % DIM

    vector = bag_vector("Amber, amber AND acorn")
    assert len(vector) == DIM
    assert all(type(value) is float for value in vector)
    assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0, abs_tol=1e-12)
    expected = [0.0] * DIM
    for word in ("amber", "amber", "and", "acorn"):
        expected[cell(word)] += 1.0
    norm = math.sqrt(sum(value * value for value in expected))
    assert vector == [value / norm for value in expected]
    # The same text gives the same vector; letter case and punctuation are not words.
    assert bag_vector("Amber, amber AND acorn") == vector
    assert bag_vector("amber amber and acorn!") == vector


def test_01_texts_that_share_most_words_are_closer_than_texts_that_share_none() -> None:
    first = bag_vector("amber acorn basket birch candle cedar clover copper daisy")
    near = bag_vector("amber acorn basket birch candle cedar clover copper dune")
    apart = bag_vector("zinnia yarrow willow walnut violet velvet umber tulip timber")
    assert cosine(first, near) > cosine(first, apart)
    assert cosine(first, near) > 0.8


@pytest.mark.parametrize("text", ["", "   ", "-- !! ## …", "_ _"])
def test_01_a_text_without_letters_or_digits_gives_the_first_axis(text: str) -> None:
    assert bag_vector(text) == [1.0] + [0.0] * (DIM - 1)


def test_02_the_test_model_carries_no_stand_in_marker() -> None:
    assert carries_stand_in_marker([TEST_MODEL]) is False
    assert carries_stand_in_marker([OTHER_MODEL]) is False
    assert TEST_MODEL == "govrag-test-embedder"


def test_03_the_server_gives_bag_vectors_to_the_real_client_and_keeps_no_body(
    embedder: Any, settings_for: Callable[..., Settings]
) -> None:
    texts = made_up_texts(30)
    vectors = build_embeddings(settings_for(embedder.url)).embed_documents(texts)
    assert len(vectors) == 30
    for text, vector in zip(texts, vectors, strict=True):
        assert max(abs(a - b) for a, b in zip(vector, bag_vector(text), strict=True)) <= 1e-6
    # The client sends at most 12 texts per request (the settings' default).
    assert embedder.requests == [12, 12, 6]
    assert sum(embedder.requests) == 30
    kept = repr(vars(embedder))
    assert SENTINEL not in kept
    assert "Made-up text" not in kept


# --- tests 4 to 7: what the replies reported (D4-21, D4-29) -------------------------------------


def test_04_reply_origins_reads_one_entry_per_pair_with_its_count_of_calls(
    embedder: Any, settings_for: Callable[..., Settings]
) -> None:
    client = build_embeddings(settings_for(embedder.url))
    assert reply_origins(client) == []
    client.embed_documents(made_up_texts(30))
    assert len(embedder.requests) == 3
    assert reply_origins(client) == [ReplyOrigin(TEST_MODEL, None, len(embedder.requests))]


def test_04_the_origins_are_sorted_with_none_read_as_the_empty_string() -> None:
    record = SimpleNamespace(
        reported_calls=Counter(
            {("m", "x"): 2, ("m", None): 1, (None, "f"): 4, ("a", None): 1, ("a", "x"): 3}
        )
    )
    assert reply_origins(record) == [
        ReplyOrigin(None, "f", 4),
        ReplyOrigin("a", None, 1),
        ReplyOrigin("a", "x", 3),
        ReplyOrigin("m", None, 1),
        ReplyOrigin("m", "x", 2),
    ]


@pytest.mark.parametrize(
    "embedder_without_record",
    [SimpleNamespace(), SimpleNamespace(reported={("m", None)}), object()],
    ids=["nothing", "the-set-alone", "an-object"],
)
def test_04_an_embedder_without_the_record_raises_origin_error(
    embedder_without_record: object,
) -> None:
    with pytest.raises(OriginError) as caught:
        reply_origins(embedder_without_record)
    assert str(caught.value) == "the embedder keeps no record of what its replies reported"


def test_05_one_model_names_the_one_model_or_refuses() -> None:
    assert one_model([]) is None
    assert one_model([ReplyOrigin("m", None, 2)]) == "m"
    assert one_model([ReplyOrigin("m", None, 2), ReplyOrigin("m", "x", 1)]) == "m"
    with pytest.raises(MixedModels) as mixed:
        one_model([ReplyOrigin(TEST_MODEL, None, 1), ReplyOrigin(OTHER_MODEL, None, 1)])
    assert str(mixed.value) == (
        "the embedding replies report more than one model "
        "(govrag-test-embedder, govrag-test-other); nothing was written"
    )
    assert isinstance(mixed.value, OriginError)
    for unnamed, calls in ((None, 1), ("", 1), ("  ", 3)):
        with pytest.raises(OriginError) as caught:
            one_model([ReplyOrigin("m", None, 2), ReplyOrigin(unnamed, "x", calls)])
        assert type(caught.value) is OriginError
        replies = "1 embedding reply" if calls == 1 else f"{calls} embedding replies"
        assert str(caught.value) == f"{replies} named no model; nothing was written"


def test_05_a_model_name_in_an_error_goes_through_the_label() -> None:
    with pytest.raises(MixedModels) as caught:
        one_model([ReplyOrigin("made up name\nwith a line", None, 1), ReplyOrigin("m", None, 1)])
    assert "made up name" not in str(caught.value)
    assert str(caught.value) == (
        "the embedding replies report more than one model (m, unlisted); nothing was written"
    )


def test_06_the_reported_name_is_not_compared_with_the_configured_one() -> None:
    assert one_model([ReplyOrigin("BAAI/bge-m3", None, 1)]) == "BAAI/bge-m3"
    functions = [
        function
        for _, function in inspect.getmembers(origins_module, inspect.isfunction)
        if function.__module__ == origins_module.__name__
    ]
    assert {function.__name__ for function in functions} >= {
        "reply_origins",
        "origins_since",
        "one_model",
    }
    for function in functions:
        assert "settings" not in inspect.signature(function).parameters, function.__name__


def test_07_two_models_stay_in_the_record_and_one_model_refuses_them(
    settings_for: Callable[..., Settings],
) -> None:
    with serving_embedder(models=(TEST_MODEL, OTHER_MODEL)) as server:
        client = build_embeddings(settings_for(server.url))
        client.embed_documents(["Made-up first text"])
        first = reply_origins(client)
        client.embed_documents(["Made-up second text"])
        second = reply_origins(client)
    assert server.requests == [1, 1]
    assert second == [ReplyOrigin(TEST_MODEL, None, 1), ReplyOrigin(OTHER_MODEL, None, 1)]
    with pytest.raises(MixedModels):
        one_model(second)
    assert origins_since(first, second) == [ReplyOrigin(OTHER_MODEL, None, 1)]
    assert origins_since(second, second) == []


def test_07_origins_since_counts_the_calls_added_per_pair() -> None:
    before = [ReplyOrigin("m", None, 2), ReplyOrigin("m", "x", 1)]
    after = [ReplyOrigin("m", None, 5), ReplyOrigin("m", "x", 1), ReplyOrigin("n", None, 1)]
    assert origins_since(before, after) == [ReplyOrigin("m", None, 3), ReplyOrigin("n", None, 1)]
    assert origins_since([], after) == after


# --- test 8: the pages of a run and the duplicate shifts (D4-10, D4-26) --------------------------


def test_08_diff_pages_puts_each_page_under_one_heading(tmp_path: Path) -> None:
    plan = plan_of(tmp_path)
    assert diff_pages(plan, {}) == PagesDiff(added=plan.pages, changed=(), retired=(), unchanged=())
    assert diff_pages(plan, fingerprints(plan)) == PagesDiff(
        added=(), changed=(), retired=(), unchanged=("p01", "p02", "p03")
    )
    one = diff_pages(plan, fingerprints(plan) | {"p02": "0" * 64})
    assert one == PagesDiff(
        added=(), changed=(plan.pages[1],), retired=(), unchanged=("p01", "p03")
    )
    gone = diff_pages(plan, fingerprints(plan) | {"p07": "1" * 64, "p05": "2" * 64})
    assert gone.retired == ("p05", "p07")
    assert gone.unchanged == ("p01", "p02", "p03")


def _shared_and_lost(tmp_path: Path) -> tuple[CorpusPlan, CorpusPlan]:
    shared = plan_of(tmp_path / "shared", SHARED_BLOCK_CORPUS)
    lost = plan_of(tmp_path / "lost", without_shared_block(SHARED_BLOCK_CORPUS, "p01"))
    # As in test 28 of the plan's tests: the block is chunk 1 of each page that keeps it.
    assert [c.position for c in shared.pages[1].chunks] == [0, 2]
    assert [c.position for c in lost.pages[1].chunks] == [0, 1, 2]
    return shared, lost


def test_08_when_the_first_page_gains_the_block_the_second_now_skips_its_copy(
    tmp_path: Path,
) -> None:
    shared, lost = _shared_and_lost(tmp_path)
    diff = diff_pages(shared, fingerprints(lost))
    assert changed_ids(diff) == ["p01", "p02"]
    copy = lost.pages[1].chunks[1]
    first = shared.pages[0].chunks[1]
    # The first page's file changed, so it has no entry; the second page's file is the same.
    assert duplicate_shifts(shared, diff, stored_state(lost)) == [
        {
            "source_id": "p02",
            "now_kept": [],
            "now_skipped": [{"chunk_id": copy.chunk_id, "repeats": first.chunk_id}],
        }
    ]


def test_08_when_the_first_page_loses_the_block_the_second_now_keeps_its_copy(
    tmp_path: Path,
) -> None:
    shared, lost = _shared_and_lost(tmp_path)
    diff = diff_pages(lost, fingerprints(shared))
    assert changed_ids(diff) == ["p01", "p02"]
    assert duplicate_shifts(lost, diff, stored_state(shared)) == [
        {"source_id": "p02", "now_kept": [lost.pages[1].chunks[1].chunk_id], "now_skipped": []}
    ]


def test_08_with_nothing_stored_there_is_no_shift(tmp_path: Path) -> None:
    shared, _ = _shared_and_lost(tmp_path)
    assert duplicate_shifts(shared, diff_pages(shared, {}), {}) == []


def test_08_a_copy_skipped_twice_on_one_page_is_named_once(tmp_path: Path) -> None:
    # Page 2 holds the block twice, each copy a chunk of its own (positions 1 and 3): one chunk
    # id for two copies. Alone it keeps the first copy and skips the second as a repeat of its
    # own; once page 1 gains the block, both copies are skipped, and the shift names that id once.
    twice = FixturePage.of(
        2,
        body_reply(
            "/made-up-second-holder",
            "Made-up second holder",
            f"<p>{words(120, 'holder-2-1')}.</p>{SHARED_BLOCK}"
            f"<p>{words(200, 'holder-2-3')}.</p>{SHARED_BLOCK}",
        ),
    )
    first, _ = SHARED_BLOCK_CORPUS
    gained = plan_of(tmp_path / "gained", (first, twice))
    alone = plan_of(tmp_path / "alone", (*without_shared_block((first,), "p01"), twice))
    copy_id = alone.pages[1].chunks[1].chunk_id
    assert [(d.position, d.chunk_id) for d in gained.duplicates] == [(1, copy_id), (3, copy_id)]
    diff = diff_pages(gained, fingerprints(alone))
    assert duplicate_shifts(gained, diff, stored_state(alone)) == [
        {
            "source_id": "p02",
            "now_kept": [],
            "now_skipped": [{"chunk_id": copy_id, "repeats": gained.pages[0].chunks[1].chunk_id}],
        }
    ]
    back = diff_pages(alone, fingerprints(gained))
    assert duplicate_shifts(alone, back, stored_state(gained)) == [
        {"source_id": "p02", "now_kept": [copy_id], "now_skipped": []}
    ]


# A value of the page row changed alone, on a hand-adjusted entry (the pattern of test 32 in
# tests/ingestion/test_corpus_plan.py): the page is changed, it has no shift, and only a new title
# line makes its texts new (the embedding text holds the title, D4-06).
@pytest.mark.parametrize(
    ("field", "value", "texts_are_new"),
    [
        ("title", "Made-up other title", True),
        ("address", SITE + "/made-up-other-page", False),
        ("publishing_office", "Made-up Other Office", False),
        ("licence", "Made-up licence", False),
        ("date_fetched", "2026-12-13", False),
    ],
)
def test_08_one_value_of_the_page_row_alone_changes_the_page_without_a_shift(
    tmp_path: Path, field: str, value: str, texts_are_new: bool
) -> None:
    snapshot = write_corpus(tmp_path)
    before = build_corpus_plan(snapshot, RULE)
    entries = list(snapshot.entries)
    entries[1] = dataclasses.replace(entries[1], **{field: value})
    after = build_corpus_plan(dataclasses.replace(snapshot, entries=tuple(entries)), RULE)
    diff = diff_pages(after, fingerprints(before))
    assert changed_ids(diff) == ["p02"]
    assert diff.unchanged == ("p01", "p03")
    assert duplicate_shifts(after, diff, stored_state(before)) == []
    known = {chunk.embed_sha256 for page in before.pages for chunk in page.chunks}
    texts = texts_to_embed(diff, known)
    if texts_are_new:
        assert texts == [(c.embed_sha256, c.embedding_text) for c in after.pages[1].chunks]
    else:
        assert texts == []


def test_08_the_topics_alone_change_the_page_without_a_shift(tmp_path: Path) -> None:
    snapshot = write_corpus(tmp_path)
    before = build_corpus_plan(snapshot, RULE)
    sources = list(snapshot.sources)
    sources[1] = dataclasses.replace(sources[1], topics=("made-up-other-topic",))
    after = build_corpus_plan(dataclasses.replace(snapshot, sources=tuple(sources)), RULE)
    diff = diff_pages(after, fingerprints(before))
    assert changed_ids(diff) == ["p02"]
    assert duplicate_shifts(after, diff, stored_state(before)) == []
    known = {chunk.embed_sha256 for page in before.pages for chunk in page.chunks}
    assert texts_to_embed(diff, known) == []


def test_08_a_parts_slug_alone_changes_the_guide_without_a_shift_or_a_text(
    tmp_path: Path,
) -> None:
    snapshot = write_corpus(tmp_path)
    before = build_corpus_plan(snapshot, RULE)
    guide = snapshot.entries[0]
    parts = (guide.parts[0], dataclasses.replace(guide.parts[1], slug="made-up-other-slug"))
    entries = (dataclasses.replace(guide, parts=parts), *snapshot.entries[1:])
    after = build_corpus_plan(dataclasses.replace(snapshot, entries=entries), RULE)
    diff = diff_pages(after, fingerprints(before))
    assert changed_ids(diff) == ["p01"]
    assert [chunk.address for chunk in diff.changed[0].chunks][3:] == [
        SITE + "/made-up-guide/made-up-other-slug"
    ] * 2
    assert duplicate_shifts(after, diff, stored_state(before)) == []
    known = {chunk.embed_sha256 for page in before.pages for chunk in page.chunks}
    assert texts_to_embed(diff, known) == []


# --- test 9: the texts of a run ------------------------------------------------------------------


def test_09_texts_to_embed_gives_each_missing_text_once_in_page_order(tmp_path: Path) -> None:
    plan = plan_of(tmp_path)
    p01, p02, p03 = plan.pages
    # p01 and p03 are added, p02 is unchanged: p02 gives nothing.
    diff = diff_pages(plan, {"p02": p02.fingerprint})
    expected = [(c.embed_sha256, c.embedding_text) for page in (p01, p03) for c in page.chunks]
    assert texts_to_embed(diff, set()) == expected
    assert texts_to_embed(diff, {p01.chunks[0].embed_sha256}) == expected[1:]
    # Added and changed pages are read in page order: p01 changed, p02 added, p03 changed.
    mixed = diff_pages(plan, {"p01": "0" * 64, "p03": "0" * 64})
    assert [sha for sha, _ in texts_to_embed(mixed, ())] == [
        c.embed_sha256 for page in plan.pages for c in page.chunks
    ]
    # Each hash once, even when two pages of a diff hold the same text.
    twice = PagesDiff(added=(p01,), changed=(p01,), retired=(), unchanged=())
    assert texts_to_embed(twice, []) == [(c.embed_sha256, c.embedding_text) for c in p01.chunks]


# --- tests 10 to 15: the payload -----------------------------------------------------------------


def test_10_the_payload_is_plain_data_with_the_keys_of_the_context_section(
    tmp_path: Path, settings_for: Callable[..., Settings]
) -> None:
    settings = settings_for()
    shared, lost = _shared_and_lost(tmp_path)
    for payload in (
        embedded_payload(plan_of(tmp_path / "small"), settings),
        # A run with a skipped duplicate and a shift, so that every list has an entry.
        embedded_payload(
            shared,
            settings,
            current=fingerprints(lost),
            stored=stored_state(lost),
            provider="Made-up provider",
        ),
    ):
        assert [path for path, value in walk(payload) if type(value) not in PLAIN_TYPES] == []
        assert set(payload) == {"format", "identity", "run", "pages", "retired", "vectors"}
        assert payload["format"] == 1
        assert set(payload["identity"]) == IDENTITY_KEYS
        assert set(payload["run"]) == RUN_KEYS
        report = payload["run"]["report"]
        assert set(report) == REPORT_KEYS
        assert all(
            set(item) == {"model", "system_fingerprint", "calls"} for item in report["reported"]
        )
        assert all(
            set(item) == {"source_id", "position", "chunk_id", "repeats"}
            for item in report["duplicates"]
        )
        for shift in report["duplicate_shifts"]:
            assert set(shift) == {"source_id", "now_kept", "now_skipped"}
            assert all(set(item) == {"chunk_id", "repeats"} for item in shift["now_skipped"])
        assert set(report["chunk_sizes"]) == {
            "count",
            "minimum",
            "median",
            "maximum",
            "under_min",
            "buckets",
        }
        assert all(
            isinstance(bucket, list) and len(bucket) == 2
            for bucket in report["chunk_sizes"]["buckets"]
        )
        assert payload["pages"]
        for page in payload["pages"]:
            assert set(page) == PAGE_KEYS
            assert all(set(chunk) == CHUNK_KEYS for chunk in page["chunks"])
        assert payload["vectors"]
        assert all(set(item) == {"embed_sha256", "embedding"} for item in payload["vectors"])
    # The second payload had an entry in every list.
    assert report["duplicates"] and report["duplicate_shifts"] and report["reported"]


def test_11_the_payload_holds_the_identity_the_origins_and_the_counts(
    tmp_path: Path, settings_for: Callable[..., Settings]
) -> None:
    settings = settings_for(GOVRAG_CHUNK_MIN_WORDS="35")
    identity = identity_from(settings)
    _, lost = _shared_and_lost(tmp_path)
    plan = build_corpus_plan(
        write_corpus(tmp_path / "again", SHARED_BLOCK_CORPUS), ChunkingRule.from_settings(settings)
    )
    current, stored = fingerprints(lost), stored_state(lost)
    diff = diff_pages(plan, current)
    texts = texts_to_embed(diff, set())
    vectors = {sha: bag_vector(text) for sha, text in texts}
    origins = [ReplyOrigin(TEST_MODEL, None, 2), ReplyOrigin(TEST_MODEL, "made-up-fp", 3)]
    payload = build_payload(
        identity=identity,
        plan=plan,
        diff=diff,
        stored=stored,
        vectors=vectors,
        origins=origins,
        provider="Made-up provider",
        started_at=STARTED_AT,
    )
    assert payload["identity"] == {
        "embed_model": TEST_MODEL,
        "embed_backend": "openai-compatible",
        "served_by": "127.0.0.1:9",
        "embed_dim": 1024,
        "pipeline_version": identity.pipeline_version,
        "chunk_max_words": 250,
        "chunk_heading_break_words": 100,
        "chunk_min_words": 35,
    }
    run = payload["run"]
    assert run["started_at"] == STARTED_AT
    assert run["corpus_hash"] == plan.corpus_hash
    assert run["reported_model"] == TEST_MODEL
    assert run["report"]["reported"] == [
        {"model": TEST_MODEL, "system_fingerprint": None, "calls": 2},
        {"model": TEST_MODEL, "system_fingerprint": "made-up-fp", "calls": 3},
    ]
    assert run["embedding_calls"] == 5
    assert run["report"]["duplicate_shifts"] == duplicate_shifts(plan, diff, stored)
    assert run["report"]["duplicate_shifts"] != []
    assert run["report"]["provider"] == "Made-up provider"
    assert run["report"]["duplicates"] == [
        {
            "source_id": d.source_id,
            "position": d.position,
            "chunk_id": d.chunk_id,
            "repeats": d.repeats,
        }
        for d in plan.duplicates
    ]
    assert run["report"]["chunks_cut"] == plan.chunks_cut
    sizes = plan.sizes
    assert run["report"]["chunk_sizes"] == {
        "count": sizes.count,
        "minimum": sizes.minimum,
        "median": sizes.median,
        "maximum": sizes.maximum,
        "under_min": sizes.under_min,
        "buckets": [[label, count] for label, count in sizes.buckets],
    }
    assert run["report"]["chunk_sizes"]["buckets"][0][0] == "under 35"
    # Both pages changed: page 1 gained the block, and page 2 now skips its copy.
    assert (run["pages_added"], run["pages_changed"]) == (len(diff.added), len(diff.changed))
    assert (run["pages_retired"], run["pages_unchanged"]) == (0, 0)
    assert run["pages_changed"] == 2
    assert run["chunks_added"] == sum(len(page.chunks) for page in plan.pages)
    assert run["vectors_added"] == len(texts)
    assert run["duplicates_skipped"] == len(plan.duplicates) == 1
    assert payload["retired"] == []
    assert [item["embed_sha256"] for item in payload["vectors"]] == [sha for sha, _ in texts]
    for item in payload["vectors"]:
        assert len(item["embedding"]) == 1024
        assert all(type(value) is float for value in item["embedding"])
    by_id = {page.entry.source_id: page for page in plan.pages}
    assert [page["source_id"] for page in payload["pages"]] == ["p01", "p02"]
    for page in payload["pages"]:
        planned = by_id[page["source_id"]]
        entry = planned.entry
        assert page == {
            "action": "changed",
            "source_id": entry.source_id,
            "fingerprint": planned.fingerprint,
            "file_sha256": entry.sha256,
            "title": entry.title,
            "address": entry.address,
            "publishing_office": entry.publishing_office,
            "licence": entry.licence,
            "topics": list(planned.topics),
            "date_fetched": entry.date_fetched,
            "chunks": [
                {
                    "position": c.position,
                    "chunk_id": c.chunk_id,
                    "embed_sha256": c.embed_sha256,
                    "text": c.text,
                    "words": c.words,
                    "part_title": c.part_title,
                    "address": c.address,
                    "heading_path": list(c.heading_path),
                }
                for c in planned.chunks
            ],
        }


def test_11_added_pages_and_retired_ids_are_named_as_such(
    tmp_path: Path, settings_for: Callable[..., Settings]
) -> None:
    plan = plan_of(tmp_path)
    payload = embedded_payload(
        plan,
        settings_for(),
        current={"p02": plan.pages[1].fingerprint, "p09": "0" * 64},
    )
    assert [(page["action"], page["source_id"]) for page in payload["pages"]] == [
        ("added", "p01"),
        ("added", "p03"),
    ]
    assert payload["retired"] == ["p09"]
    run = payload["run"]
    assert (run["pages_added"], run["pages_changed"], run["pages_retired"]) == (2, 0, 1)
    assert run["pages_unchanged"] == 1


def test_12_a_run_with_nothing_to_do_holds_no_page_and_no_vector(
    tmp_path: Path, settings_for: Callable[..., Settings]
) -> None:
    plan = plan_of(tmp_path)
    diff = diff_pages(plan, fingerprints(plan))
    assert texts_to_embed(diff, set()) == []
    payload = build_payload(
        identity=identity_from(settings_for()),
        plan=plan,
        diff=diff,
        stored=stored_state(plan),
        vectors={},
        origins=[],
        provider=None,
        started_at=STARTED_AT,
    )
    assert (payload["pages"], payload["retired"], payload["vectors"]) == ([], [], [])
    run = payload["run"]
    for name in ("pages_added", "pages_changed", "pages_retired", "chunks_added", "vectors_added"):
        assert run[name] == 0, name
    assert run["pages_unchanged"] == 3
    assert run["reported_model"] is None
    assert run["embedding_calls"] == 0
    assert run["report"]["reported"] == []
    assert run["report"]["duplicate_shifts"] == []
    assert run["report"]["provider"] is None


def test_13_the_payload_carries_the_marker_whenever_a_stand_in_answered(
    tmp_path: Path, settings_for: Callable[..., Settings]
) -> None:
    settings = settings_for()
    plan = plan_of(tmp_path)
    assert carries_stand_in_marker(embedded_payload(plan, settings)) is False
    # A run's replies name one model, or the payload is refused before the guard (test 14): the
    # marked model is the run's one model, and a marked fingerprint is one pair of several.
    marked = {
        "a model": embedded_payload(
            plan,
            settings,
            origins=[ReplyOrigin(STAND_IN_MODEL, None, 1), ReplyOrigin(STAND_IN_MODEL, "x", 2)],
        ),
        "a fingerprint": embedded_payload(
            plan,
            settings,
            origins=[
                ReplyOrigin(TEST_MODEL, None, 2),
                ReplyOrigin(TEST_MODEL, STAND_IN_FINGERPRINT, 1),
            ],
        ),
        "the provider": embedded_payload(
            plan, settings, provider=f"made-up {STAND_IN_MODEL} provider"
        ),
    }
    assert [name for name, payload in marked.items() if not carries_stand_in_marker(payload)] == []
    assert marked["a model"]["run"]["reported_model"] == STAND_IN_MODEL


def test_14_build_payload_refuses_two_models_and_vectors_without_an_origin(
    tmp_path: Path, settings_for: Callable[..., Settings]
) -> None:
    settings = settings_for()
    plan = plan_of(tmp_path)
    with pytest.raises(MixedModels):
        embedded_payload(
            plan,
            settings,
            origins=[ReplyOrigin(TEST_MODEL, None, 1), ReplyOrigin(OTHER_MODEL, None, 1)],
        )
    with pytest.raises(OriginError) as caught:
        embedded_payload(plan, settings, origins=[])
    assert type(caught.value) is OriginError
    assert str(caught.value) == (
        "8 texts were embedded and no reply of the run was recorded; nothing was written"
    )
    with pytest.raises(OriginError) as caught:
        build_payload(
            identity=identity_from(settings),
            plan=plan,
            diff=diff_pages(plan, {}),
            stored={},
            vectors={"0" * 64: bag_vector("made-up text")},
            origins=[],
            provider=None,
            started_at=STARTED_AT,
        )
    assert str(caught.value) == (
        "1 text was embedded and no reply of the run was recorded; nothing was written"
    )
    with pytest.raises(OriginError):
        embedded_payload(plan, settings, origins=[ReplyOrigin(None, None, 1)])


def test_15_the_guard_reads_a_payload_of_400_vectors_in_under_5_seconds(
    tmp_path: Path, settings_for: Callable[..., Settings]
) -> None:
    plan = plan_of(tmp_path)
    vectors = {f"{index:064x}": bag_vector(f"made-up text {index}") for index in range(400)}
    payload = build_payload(
        identity=identity_from(settings_for()),
        plan=plan,
        diff=diff_pages(plan, {}),
        stored={},
        vectors=vectors,
        origins=[ReplyOrigin(TEST_MODEL, None, 34)],
        provider=None,
        started_at=STARTED_AT,
    )
    assert len(payload["vectors"]) == 400
    started = time.perf_counter()
    refuse_stand_in_output(payload, what="the ingest run")
    assert time.perf_counter() - started < 5
