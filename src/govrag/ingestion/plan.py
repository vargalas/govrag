"""The plan of an ingest: what a verified snapshot gives under a chunking rule, computed without a
database or a model (D4-06 to D4-08, D4-26, D4-27).

- Each page's lines are cut by the rule (``chunking.chunk_page``). A chunk carries its source id,
  its position, its chunk id, its text and words, its part title, its address and its heading path,
  and the text sent for embedding with that text's SHA-256. The page carries its manifest entry
  (title, address, publishing office, licence, …) and the topics of ``sources.json`` (D4-07).
- A guide's chunk has the address of its own part: the guide's address for the first part, the
  guide's address, ``/`` and the part's slug for the others. The guide's title is its page title,
  and the part title stands beside it (D4-27).
- The chunk id is the source id, ``-`` and the first 12 hex digits of the SHA-256 of the normalised
  chunk text (NFC, white space collapsed to one space, case kept): the same text always gets the
  same id, which makes a second ingest idempotent (D4-07).
- Deduplication spans the snapshot: a chunk whose normalised text an earlier chunk, by page order
  and position, already has is skipped, and listed with the id it repeats (D4-08, D4-26). So a
  change on one page can move which copy of a block another page keeps.
- The embedding text is the title line (the page title, or the page title, `` — `` and the part
  title), ``\\n`` and the chunk text, as in the D1 check (D4-06).
- A page's fingerprint is the SHA-256 of the values an ingest stores for it and its kept chunks:
  two plans of a page have the same fingerprint exactly when those rows are the same.

Errors name source ids, positions and chunk ids, never page or chunk text.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from govrag.corpus.snapshot import ManifestEntry, Snapshot
from govrag.ingestion.chunking import Chunk, ChunkingRule, chunk_page

TITLE_SEPARATOR = " — "  # a space, an em dash, a space: the title line of the D1 check
_PART_MARK = "# "


class PlanError(Exception):
    """The plan cannot be made. The message names source ids, positions and chunk ids only."""


@dataclass(frozen=True)
class PlannedChunk:
    """A chunk as an ingest stores it."""

    source_id: str
    position: int
    chunk_id: str
    text: str
    words: int
    part_title: str  # "" on a page without parts
    address: str  # the part's own address for a guide (D4-27)
    heading_path: tuple[str, ...]
    embedding_text: str
    embed_sha256: str


@dataclass(frozen=True)
class PlannedPage:
    """A page of the plan: its manifest entry, its topics and the chunks it keeps."""

    entry: ManifestEntry
    topics: tuple[str, ...]
    chunks: tuple[PlannedChunk, ...]  # the kept chunks, by position; skipped copies are left out
    fingerprint: str


@dataclass(frozen=True)
class Duplicate:
    """A skipped chunk: where it stands, the id it would have had and the kept id it repeats."""

    source_id: str
    position: int
    chunk_id: str
    repeats: str


@dataclass(frozen=True)
class SizeSummary:
    """The words of the kept chunks. ``median`` is the lower middle size for an even count."""

    count: int
    minimum: int
    median: int
    maximum: int
    under_min: int
    buckets: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class CorpusPlan:
    """The plan of an ingest of one snapshot under one chunking rule."""

    corpus_hash: str
    pages: tuple[PlannedPage, ...]
    duplicates: tuple[Duplicate, ...]
    chunks_cut: int  # every chunk the rule cut, kept and skipped
    sizes: SizeSummary


def normalise(text: str) -> str:
    """Unicode NFC, then every run of white space one space, stripped; letter case is kept."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def chunk_id(source_id: str, text: str) -> str:
    """``<source_id>-`` and the first 12 hex digits of the SHA-256 of the normalised text."""
    return f"{source_id}-{_sha256(normalise(text))[:12]}"


def embedding_text(title: str, part_title: str, chunk_text: str) -> str:
    """The title line, ``\\n`` and the chunk text: the form of the 108 inputs of the D1 check."""
    title_line = f"{title}{TITLE_SEPARATOR}{part_title}" if part_title else title
    return f"{title_line}\n{chunk_text}"


def embed_sha256(text: str) -> str:
    """The SHA-256 of the UTF-8 bytes of an embedding text."""
    return _sha256(text)


def build_corpus_plan(snapshot: Snapshot, rule: ChunkingRule) -> CorpusPlan:
    """The plan of ``snapshot`` under ``rule``; ``PlanError`` when it cannot be made.

    Each page's file is read through ``Snapshot.lines_of``, which checks it against its SHA-256
    first and raises ``SnapshotError`` when it changed since the snapshot was verified.
    """
    topics_of = {source.source_id: source.topics for source in snapshot.sources}
    kept_ids: dict[str, str] = {}  # the full SHA-256 of a normalised text -> the kept chunk's id
    pages: list[PlannedPage] = []
    duplicates: list[Duplicate] = []
    chunks_cut = 0
    for entry in snapshot.entries:
        if entry.source_id not in topics_of:
            raise PlanError(f"{entry.source_id}: sources.json holds no source of this id")
        lines = snapshot.lines_of(entry)
        if sum(line.startswith(_PART_MARK) for line in lines) != len(entry.parts):
            raise PlanError(
                f"{entry.source_id}: the page's part lines do not match the parts of its "
                "manifest entry"
            )
        chunks = chunk_page(lines, rule)
        chunks_cut += len(chunks)
        on_page: dict[str, tuple[str, int]] = {}  # chunk id -> (full hash, first position)
        kept: list[PlannedChunk] = []
        for chunk in chunks:
            key = _sha256(normalise(chunk.text))
            identifier = chunk_id(entry.source_id, chunk.text)
            first_key, first_position = on_page.setdefault(identifier, (key, chunk.position))
            if first_key != key:
                raise PlanError(
                    f"{entry.source_id}: the chunks at positions {first_position} and "
                    f"{chunk.position} have different texts and the same chunk id {identifier}"
                )
            if key in kept_ids:
                duplicates.append(
                    Duplicate(
                        source_id=entry.source_id,
                        position=chunk.position,
                        chunk_id=identifier,
                        repeats=kept_ids[key],
                    )
                )
                continue
            kept_ids[key] = identifier
            kept.append(_planned_chunk(entry, chunk, identifier))
        topics = topics_of[entry.source_id]
        pages.append(
            PlannedPage(
                entry=entry,
                topics=topics,
                chunks=tuple(kept),
                fingerprint=_fingerprint(entry, topics, kept),
            )
        )
    return CorpusPlan(
        corpus_hash=snapshot.corpus_hash,
        pages=tuple(pages),
        duplicates=tuple(duplicates),
        chunks_cut=chunks_cut,
        sizes=_sizes([chunk.words for page in pages for chunk in page.chunks], rule),
    )


def _planned_chunk(entry: ManifestEntry, chunk: Chunk, identifier: str) -> PlannedChunk:
    if chunk.part_index is None:
        part_title, address = "", entry.address
    else:
        part = entry.parts[chunk.part_index]
        part_title = part.title
        address = entry.address if chunk.part_index == 0 else f"{entry.address}/{part.slug}"
    text = chunk.text
    embedded = embedding_text(entry.title, part_title, text)
    return PlannedChunk(
        source_id=entry.source_id,
        position=chunk.position,
        chunk_id=identifier,
        text=text,
        words=chunk.words,
        part_title=part_title,
        address=address,
        heading_path=chunk.heading_path,
        embedding_text=embedded,
        embed_sha256=embed_sha256(embedded),
    )


def _fingerprint(
    entry: ManifestEntry, topics: Sequence[str], chunks: Sequence[PlannedChunk]
) -> str:
    """The SHA-256 of the values an ingest stores for the page and the chunks it keeps."""
    data = {
        "source_id": entry.source_id,
        "file_sha256": entry.sha256,
        "title": entry.title,
        "address": entry.address,
        "publishing_office": entry.publishing_office,
        "licence": entry.licence,
        "date_fetched": entry.date_fetched,
        "topics": list(topics),
        "chunks": [
            [
                chunk.position,
                chunk.chunk_id,
                chunk.embed_sha256,
                chunk.part_title,
                chunk.address,
                list(chunk.heading_path),
            ]
            for chunk in chunks
        ],
    }
    return _sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def _sizes(words: Sequence[int], rule: ChunkingRule) -> SizeSummary:
    """Count, minimum, median, maximum and four buckets of the kept chunks' words."""
    ordered = sorted(words)
    low, high, top = rule.min_words, rule.heading_break_words, rule.max_words
    buckets = (
        (f"under {low}", sum(size < low for size in ordered)),
        (f"{low} to {high - 1}", sum(low <= size < high for size in ordered)),
        (f"{high} to {top}", sum(high <= size <= top for size in ordered)),
        (f"over {top}", sum(size > top for size in ordered)),
    )
    return SizeSummary(
        count=len(ordered),
        minimum=ordered[0] if ordered else 0,
        median=statistics.median_low(ordered) if ordered else 0,
        maximum=ordered[-1] if ordered else 0,
        under_min=buckets[0][1],
        buckets=buckets,
    )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
