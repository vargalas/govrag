"""The ingest job: one run from the verified snapshot to the index of its identity (plan 04-06).

``run_ingest(conn, settings, *, embedder, corpus_dir, telemetry=None, say=None)``:
1. loads and verifies the snapshot;
2. checks that the schema is migrated (``require_current``);
3. takes the ingest lock of the schema, or stops with ``IngestBusy``; it is released at the end;
4. finds the index of the settings' identity (D4-11);
5. plans the chunks and compares each page's fingerprint with the stored one (D4-10), and reads
   the stored chunk ids for the duplicate shifts (D4-26);
6. embeds the texts the index does not hold yet, in one call of the embedder, and none when
   there is nothing to embed. What the replies reported is the growth of the client's record
   during this step, pair by pair with the count of calls (D4-29); a run whose replies name two
   models, or none, stops here (D4-21);
7. builds the payload;
8. writes it through the guarded writer (D4-13).

Every text is embedded before the first write, so the guard reads the whole payload, and a run
that fails while embedding writes nothing and can be repeated. When the embedder raises, the guard
still reads what the run's replies reported before the error goes on: a stand-in's reply that the
client refused is named as stand-in output (the note of plan 04-05).

``say`` receives one line as each stage ends; without it nothing is printed. Without
``telemetry`` the job uses ``telemetry.disabled("ingest")``. The spans and events carry counts,
source ids and the model name, never a page's text. The job never fetches (D4-03): the embedder
comes from outside, and the job counts its requests from the client's record, not from a meter.
"""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg

from govrag.config import Settings
from govrag.corpus.snapshot import load_snapshot
from govrag.guard import refuse_stand_in_output
from govrag.ingestion.chunking import ChunkingRule
from govrag.ingestion.identity import identity_from
from govrag.ingestion.origins import (
    OriginError,
    ReplyOrigin,
    one_model,
    origins_since,
    reply_origins,
)
from govrag.ingestion.payload import build_payload, diff_pages, texts_to_embed
from govrag.ingestion.plan import build_corpus_plan
from govrag.ingestion.writer import current_chunks, current_versions, known_vectors, write_run
from govrag.migrations import require_current
from govrag.rag.store import find_index
from govrag.telemetry import Telemetry, disabled, label

TRY_LOCK = "SELECT pg_try_advisory_lock(%s)"
UNLOCK = "SELECT pg_advisory_unlock(%s)"


class IngestBusy(Exception):
    """Another ingest holds the lock of the schema."""


@dataclass(frozen=True)
class IngestReport:
    """What one run did."""

    run_id: int
    index_id: int
    index_created: bool
    corpus_hash: str
    pages_added: int
    pages_changed: int
    pages_retired: int
    pages_unchanged: int
    chunks_cut: int
    chunks_kept: int
    duplicates_skipped: int
    chunks_added: int
    vectors_added: int
    texts_embedded: int
    embedding_calls: int
    reported_model: str | None


def ingest_lock_key(schema: str) -> int:
    """The key of the schema's ingest lock: the first 8 bytes of the SHA-256 of
    ``govrag ingest <schema>``, read big-endian as a signed integer."""
    digest = hashlib.sha256(f"govrag ingest {schema}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def run_ingest(
    conn: psycopg.Connection,
    settings: Settings,
    *,
    embedder: Any,
    corpus_dir: Path,
    telemetry: Telemetry | None = None,
    say: Callable[[str], object] | None = None,
) -> IngestReport:
    """One ingest run into the index of ``settings``; see the module's docstring."""
    telemetry = disabled("ingest") if telemetry is None else telemetry

    def tell(line: str) -> None:
        if say is not None:
            say(line)

    started_at = datetime.now(UTC).isoformat()
    snapshot = load_snapshot(Path(corpus_dir))
    tell(
        f"snapshot: {_count(len(snapshot.entries), 'page')} verified, "
        f"corpus hash {snapshot.corpus_hash[:12]}…"
    )
    schema = settings.db_schema
    require_current(conn, schema=schema)
    key = ingest_lock_key(schema)
    if not conn.execute(TRY_LOCK, (key,)).fetchone()[0]:
        raise IngestBusy(f"another ingest is running on schema {schema}")
    try:
        identity = identity_from(settings)
        index_id = find_index(conn, identity)
        found = "(new)" if index_id is None else f"(id {index_id})"
        tell(f"index: {identity.describe()} {found}")

        rule = ChunkingRule.from_settings(settings)
        with telemetry.span("ingest.plan") as span:
            plan = build_corpus_plan(snapshot, rule)
            sizes = plan.sizes
            tell(
                f"chunks: cut {plan.chunks_cut}, kept {sizes.count}, duplicates skipped "
                f"{len(plan.duplicates)}; words minimum {sizes.minimum}, median {sizes.median}, "
                f"maximum {sizes.maximum}; under {_count(rule.min_words, 'word')}: "
                f"{sizes.under_min}"
            )
            diff = diff_pages(plan, current_versions(conn, index_id))
            stored = current_chunks(conn, index_id)
            tell(
                f"pages: to add {len(diff.added)}, changed {len(diff.changed)}, "
                f"to retire {len(diff.retired)}, unchanged {len(diff.unchanged)}"
            )
            span.set(count=len(plan.pages))

        with telemetry.span("ingest.embed") as span:
            texts = texts_to_embed(diff, known_vectors(conn, index_id))
            before = reply_origins(embedder)
            vectors: dict[str, list[float]] = {}
            if texts:
                try:
                    embedded = embedder.embed_documents([text for _, text in texts])
                except Exception:
                    _guard_refused_replies(embedder, before)
                    raise
                vectors = {
                    embed_sha256: vector
                    for (embed_sha256, _), vector in zip(texts, embedded, strict=True)
                }
            origins = origins_since(before, reply_origins(embedder))
            requests = sum(origin.calls for origin in origins)
            model = one_model(origins)
            span.set(count=len(texts), model=None if model is None else label(model))
            if texts:
                tell(
                    f"embedding: {_count(len(texts), 'text')} in {_count(requests, 'request')}; "
                    f"model reported {label(model)}"
                )
            else:
                tell("embedding: nothing to embed, no model call")

        provider = getattr(embedder, "last_provider", None) if origins else None
        payload = build_payload(
            identity=identity,
            plan=plan,
            diff=diff,
            stored=stored,
            vectors=vectors,
            origins=origins,
            provider=provider,
            started_at=started_at,
        )
        run = payload["run"]

        with telemetry.span("ingest.write") as span:
            written = write_run(conn, payload)
            for page in payload["pages"]:
                telemetry.event(
                    "ingest.page",
                    source_id=page["source_id"],
                    outcome=page["action"],
                    count=len(page["chunks"]),
                )
            for source_id in payload["retired"]:
                telemetry.event("ingest.page", source_id=source_id, outcome="retired", count=0)
            span.set(count=len(payload["pages"]))
        if payload["pages"]:
            tell(
                f"written: run {written.run_id}; page versions {len(payload['pages'])}, "
                f"chunks {run['chunks_added']}, vectors {run['vectors_added']}"
            )
        else:
            tell(f"written: run {written.run_id}; nothing added")
    finally:
        with contextlib.suppress(psycopg.Error):
            conn.execute(UNLOCK, (key,))

    return IngestReport(
        run_id=written.run_id,
        index_id=written.index_id,
        index_created=written.index_created,
        corpus_hash=plan.corpus_hash,
        pages_added=run["pages_added"],
        pages_changed=run["pages_changed"],
        pages_retired=run["pages_retired"],
        pages_unchanged=run["pages_unchanged"],
        chunks_cut=plan.chunks_cut,
        chunks_kept=sizes.count,
        duplicates_skipped=run["duplicates_skipped"],
        chunks_added=run["chunks_added"],
        vectors_added=run["vectors_added"],
        texts_embedded=len(texts),
        embedding_calls=requests,
        reported_model=model,
    )


def _guard_refused_replies(embedder: Any, before: list[ReplyOrigin]) -> None:
    """The guard reads what this run's replies reported, also when the client refused a reply.

    The client keeps its record before it checks a reply (plan 04-05), so a stand-in's reply
    that failed a check is still named here and stops the run as stand-in output. Otherwise the
    caller lets the client's own error go on.
    """
    try:
        grown = origins_since(before, reply_origins(embedder))
    except OriginError:
        return
    if grown:
        refuse_stand_in_output(
            {"reported": grown, "provider": getattr(embedder, "last_provider", None)},
            what="the ingest run",
        )
