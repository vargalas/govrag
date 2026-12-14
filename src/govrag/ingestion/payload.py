"""The payload of an ingest run: everything a run writes, as plain data (plan 04-06).

- ``diff_pages(plan, current)`` puts each page of the plan under ``added``, ``changed`` or
  ``unchanged`` by its fingerprint, and each stored source the plan does not hold under
  ``retired`` (D4-10).
- ``texts_to_embed(diff, known)`` gives the embedding texts of the added and changed pages that
  the index does not hold yet, each hash once, in page order and position (D4-08).
- ``duplicate_shifts(plan, diff, stored)`` names the duplicate behind a version that came without
  a change of the page's own file (D4-26). It compares sets of chunk ids and reads no text.
- ``build_payload(...)`` puts it together: dict, list, str, int, float, bool and None only, so
  the guard reads all of it (D4-13), and the writer writes what it holds and nothing more.

The payload records what the replies reported, pair by pair with the count of calls (D4-29); a
run whose replies name two models, or none, has no payload (``one_model``). It adds no rule of
its own to the guard's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from govrag.ingestion.identity import IndexIdentity
from govrag.ingestion.origins import OriginError, ReplyOrigin, one_model
from govrag.ingestion.plan import CorpusPlan, PlannedChunk, PlannedPage

PAYLOAD_FORMAT = 1

# What ``current_chunks`` reads for a source: its stored file checksum and kept chunk ids.
Stored = Mapping[str, tuple[str, Collection[str]]]


@dataclass(frozen=True)
class PagesDiff:
    """The pages of a run by what happens to them; retired and unchanged pages by source id."""

    added: tuple[PlannedPage, ...]
    changed: tuple[PlannedPage, ...]
    retired: tuple[str, ...]
    unchanged: tuple[str, ...]


def diff_pages(plan: CorpusPlan, current: Mapping[str, str]) -> PagesDiff:
    """The pages of ``plan`` against ``current``, the stored fingerprint of each source."""
    added: list[PlannedPage] = []
    changed: list[PlannedPage] = []
    unchanged: list[str] = []
    for page in plan.pages:
        stored = current.get(page.entry.source_id)
        if stored is None:
            added.append(page)
        elif stored == page.fingerprint:
            unchanged.append(page.entry.source_id)
        else:
            changed.append(page)
    planned = {page.entry.source_id for page in plan.pages}
    retired = sorted(source_id for source_id in current if source_id not in planned)
    return PagesDiff(
        added=tuple(added),
        changed=tuple(changed),
        retired=tuple(retired),
        unchanged=tuple(unchanged),
    )


def _written(diff: PagesDiff) -> list[tuple[str, PlannedPage]]:
    """The added and changed pages with their action, in page order."""
    pages = [("added", page) for page in diff.added] + [("changed", page) for page in diff.changed]
    return sorted(pages, key=lambda item: item[1].entry.number)


def texts_to_embed(diff: PagesDiff, known: Collection[str]) -> list[tuple[str, str]]:
    """``(embed_sha256, embedding text)`` of each chunk of the added and changed pages whose
    vector the index does not hold (``known``), each hash once, in page order and position."""
    seen = set(known)
    texts: list[tuple[str, str]] = []
    for _, page in _written(diff):
        for chunk in sorted(page.chunks, key=lambda item: item.position):
            if chunk.embed_sha256 not in seen:
                seen.add(chunk.embed_sha256)
                texts.append((chunk.embed_sha256, chunk.embedding_text))
    return texts


def duplicate_shifts(plan: CorpusPlan, diff: PagesDiff, stored: Stored) -> list[dict[str, Any]]:
    """One entry for each changed page whose file is the stored one and whose kept chunk ids
    differ from the stored ones (D4-26); ``[]`` when nothing is stored.

    ``now_kept``: the ids the new version keeps and the stored version did not hold, in position
    order. ``now_skipped``: the ids the stored version held and the new version skips, each once
    with the id it now repeats, from ``plan.duplicates``.
    """
    shifts: list[dict[str, Any]] = []
    for page in diff.changed:
        source_id = page.entry.source_id
        if source_id not in stored:
            continue
        file_sha256, stored_ids = stored[source_id]
        if file_sha256 != page.entry.sha256:
            continue  # the page's own file changed
        held = set(stored_ids)
        kept = [chunk.chunk_id for chunk in sorted(page.chunks, key=lambda item: item.position)]
        if set(kept) == held:
            continue  # the title, the topics, the address or another value of the row changed
        now_kept = [chunk_id for chunk_id in dict.fromkeys(kept) if chunk_id not in held]
        now_skipped: dict[str, str] = {}
        for duplicate in plan.duplicates:
            if (
                duplicate.source_id == source_id
                and duplicate.chunk_id in held
                and duplicate.chunk_id not in kept
            ):
                now_skipped.setdefault(duplicate.chunk_id, duplicate.repeats)
        shifts.append(
            {
                "source_id": source_id,
                "now_kept": now_kept,
                "now_skipped": [
                    {"chunk_id": chunk_id, "repeats": repeats}
                    for chunk_id, repeats in now_skipped.items()
                ],
            }
        )
    return shifts


def _chunk(chunk: PlannedChunk) -> dict[str, Any]:
    return {
        "position": chunk.position,
        "chunk_id": chunk.chunk_id,
        "embed_sha256": chunk.embed_sha256,
        "text": chunk.text,
        "words": chunk.words,
        "part_title": chunk.part_title,
        "address": chunk.address,
        "heading_path": list(chunk.heading_path),
    }


def _page(action: str, page: PlannedPage) -> dict[str, Any]:
    entry = page.entry
    return {
        "action": action,
        "source_id": entry.source_id,
        "fingerprint": page.fingerprint,
        "file_sha256": entry.sha256,
        "title": entry.title,
        "address": entry.address,
        "publishing_office": entry.publishing_office,
        "licence": entry.licence,
        "topics": list(page.topics),
        "date_fetched": entry.date_fetched,
        "chunks": [_chunk(chunk) for chunk in sorted(page.chunks, key=lambda item: item.position)],
    }


def build_payload(
    *,
    identity: IndexIdentity,
    plan: CorpusPlan,
    diff: PagesDiff,
    stored: Stored,
    vectors: Mapping[str, Sequence[float]],
    origins: Iterable[ReplyOrigin],
    provider: str | None,
    started_at: str,
) -> dict[str, Any]:
    """The payload of a run, in the format of plan 04-06; plain data only.

    Raises ``MixedModels`` when the replies name two models and ``OriginError`` when one named no
    model, or when texts were embedded and no reply was recorded.
    """
    origins = list(origins)
    model = one_model(origins)
    if vectors and not origins:
        texts = "1 text was" if len(vectors) == 1 else f"{len(vectors)} texts were"
        raise OriginError(
            f"{texts} embedded and no reply of the run was recorded; nothing was written"
        )
    written = _written(diff)
    sizes = plan.sizes
    report = {
        "reported": [
            {
                "model": origin.model,
                "system_fingerprint": origin.system_fingerprint,
                "calls": origin.calls,
            }
            for origin in origins
        ],
        "provider": provider,
        "duplicates": [
            {
                "source_id": duplicate.source_id,
                "position": duplicate.position,
                "chunk_id": duplicate.chunk_id,
                "repeats": duplicate.repeats,
            }
            for duplicate in plan.duplicates
        ],
        "duplicate_shifts": duplicate_shifts(plan, diff, stored),
        "chunks_cut": plan.chunks_cut,
        "chunk_sizes": {
            "count": sizes.count,
            "minimum": sizes.minimum,
            "median": sizes.median,
            "maximum": sizes.maximum,
            "under_min": sizes.under_min,
            "buckets": [[bucket_label, count] for bucket_label, count in sizes.buckets],
        },
    }
    return {
        "format": PAYLOAD_FORMAT,
        "identity": {
            field.name: getattr(identity, field.name) for field in dataclasses.fields(identity)
        },
        "run": {
            "started_at": started_at,
            "corpus_hash": plan.corpus_hash,
            "reported_model": model,
            "embedding_calls": sum(origin.calls for origin in origins),
            "pages_added": len(diff.added),
            "pages_changed": len(diff.changed),
            "pages_retired": len(diff.retired),
            "pages_unchanged": len(diff.unchanged),
            "chunks_added": sum(len(page.chunks) for _, page in written),
            "vectors_added": len(vectors),
            "duplicates_skipped": len(plan.duplicates),
            "report": report,
        },
        "pages": [_page(action, page) for action, page in written],
        "retired": list(diff.retired),
        "vectors": [
            {"embed_sha256": embed_sha256, "embedding": [float(value) for value in vector]}
            for embed_sha256, vector in vectors.items()
        ],
    }
