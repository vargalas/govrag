"""``govrag corpus``: the snapshot of the corpus pages (D4-03 to D4-05, D4-17, D4-35, D4-36).

``fetch`` requests the pages of ``sources.json`` from the GOV.UK Content API, turns each reply into
the page's text and writes the snapshot into the folder of ``GOVRAG_CORPUS_DIR``. It is the only
command that reaches GOV.UK, and the address is a constant that no option changes.

- ``--keep-raw DIR`` keeps each reply that passes the checks in DIR, outside Git (the real fetch
  uses ``build/corpus-raw``, D4-35); a page whose reply is already there is not requested.
- ``--from-raw DIR`` converts the replies kept in DIR and makes no request.
- ``--shapes``, with ``--from-raw``, prints the shape of each kept reply and writes nothing.

The fetch is one round (D4-36): each page is requested once, and a page that fails is noted while
the round goes on. After the last page, the command names every page that failed, converts nothing,
writes no file of the snapshot and exits with 1. The replies that arrived stay in the ``--keep-raw``
folder.

``verify`` checks the snapshot offline against its manifest, ``sources.json`` and the README.

Both are one-shot commands inside ``Telemetry.command`` and need no secret. What they print and
send names source ids, paths, files and counts, never a line of page text.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from govrag.cli import CommandError

if TYPE_CHECKING:
    from govrag.config import Settings
    from govrag.corpus.fetch import RawReply
    from govrag.corpus.sources import Source
    from govrag.telemetry import Telemetry


def register(subparsers: argparse._SubParsersAction) -> None:
    corpus = subparsers.add_parser("corpus", help="the snapshot of the GOV.UK pages")
    actions = corpus.add_subparsers(title="actions", metavar="<action>")
    actions.required = True
    fetch = actions.add_parser(
        "fetch",
        help="fetch the pages of sources.json from the GOV.UK Content API, one request per page, "
        "and write the snapshot",
    )
    source = fetch.add_mutually_exclusive_group()
    source.add_argument(
        "--keep-raw",
        metavar="DIR",
        help="keep each reply in DIR, made when missing; a page whose reply is there is not "
        "requested",
    )
    source.add_argument(
        "--from-raw",
        metavar="DIR",
        help="convert the replies kept in DIR; makes no request",
    )
    fetch.add_argument(
        "--shapes",
        action="store_true",
        help="with --from-raw: print the shape of each kept reply (schema, document type, key "
        "names) and write nothing",
    )

    def checked_fetch(args: argparse.Namespace) -> int:
        # Before anything else: without --from-raw, --shapes would fetch.
        if args.shapes and args.from_raw is None:
            fetch.error("--shapes needs --from-raw: it reads the kept replies and makes no request")
        return _fetch(args)

    fetch.set_defaults(func=checked_fetch)
    verify = actions.add_parser(
        "verify",
        help="check the snapshot offline against its manifest, sources.json and the README",
    )
    verify.set_defaults(func=_verify)


def _start() -> tuple[Settings, Telemetry]:
    from govrag import telemetry
    from govrag.config import ConfigError, load_settings

    try:
        settings = load_settings()
        run_telemetry = telemetry.start("cli", settings, metrics=False)
    except ConfigError as error:
        raise CommandError(str(error)) from None
    return settings, run_telemetry


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _problems(folder: Path) -> list[str]:
    from govrag.corpus.snapshot import verify_snapshot
    from govrag.corpus.sources import SourcesError

    try:
        return verify_snapshot(folder)
    except SourcesError as error:
        raise CommandError(str(error)) from None


def _fail_verification(corpus_dir: str, problems: list[str]) -> None:
    for problem in problems:
        print(f"problem: {problem}", file=sys.stderr)
    raise CommandError(
        f"the snapshot in {corpus_dir} failed verification with {_count(len(problems), 'problem')}"
    )


# --- govrag corpus verify -------------------------------------------------------------------------


def _verify(args: argparse.Namespace) -> int:
    settings, run_telemetry = _start()
    try:
        with run_telemetry.command("corpus.verify"):
            return _run_verify(settings.corpus_dir, run_telemetry)
    finally:
        run_telemetry.shutdown()


def _run_verify(corpus_dir: str, run_telemetry: Telemetry) -> int:
    from govrag.corpus.snapshot import SnapshotError, load_snapshot
    from govrag.corpus.sources import SourcesError, load_sources

    folder = Path(corpus_dir)
    try:
        sources = load_sources(folder)
    except SourcesError as error:
        raise CommandError(str(error)) from None
    print(f"snapshot: {_count(len(sources), 'page')} in {corpus_dir}")
    problems = _problems(folder)
    if problems:
        run_telemetry.event("corpus.verified", level="error", count=len(sources), outcome="failed")
        _fail_verification(corpus_dir, problems)
    try:
        snapshot = load_snapshot(folder)
    except (SnapshotError, SourcesError) as error:
        raise CommandError(str(error)) from None
    files = len(snapshot.entries)
    guides = sum(1 for entry in snapshot.entries if entry.parts)
    print(
        f"checked: {_count(files, 'file')} against {'its' if files == 1 else 'their'} SHA-256, "
        f"{_count(guides, 'guide')} against {'its' if guides == 1 else 'their'} parts"
    )
    print(f"corpus hash: {snapshot.corpus_hash}")
    run_telemetry.event("corpus.verified", count=files, outcome="ok")
    print("corpus verify passed")
    return 0


# --- govrag corpus fetch --------------------------------------------------------------------------


def _fetch(args: argparse.Namespace) -> int:
    settings, run_telemetry = _start()
    try:
        with run_telemetry.command("corpus.fetch"):
            return _run_fetch(args, settings.corpus_dir, run_telemetry)
    finally:
        run_telemetry.shutdown()


def _run_fetch(args: argparse.Namespace, corpus_dir: str, run_telemetry: Telemetry) -> int:
    from govrag.corpus.html_text import HtmlTextError
    from govrag.corpus.pages import PageShapeError, page_from_reply, shape_of
    from govrag.corpus.snapshot import ConvertedPage, SnapshotError, write_snapshot
    from govrag.corpus.sources import SourcesError, load_sources

    folder = Path(corpus_dir)
    try:
        sources = load_sources(folder)
    except SourcesError as error:
        raise CommandError(str(error)) from None
    replies = {reply.source_id: reply for reply in _replies(args, sources, run_telemetry)}

    if args.shapes:
        for source in sources:
            print(f"{source.source_id} {source.path}: {shape_of(replies[source.source_id].reply)}")
        return 0

    pages = []
    for source in sources:
        reply = replies[source.source_id]
        try:
            text = page_from_reply(reply.reply, path=source.path)
        except (PageShapeError, HtmlTextError) as error:
            raise CommandError(f"{source.source_id} {error}") from None
        pages.append(
            ConvertedPage(
                source=source,
                page=text,
                fetched_from=reply.fetched_from,
                date_fetched=reply.fetched_at[:10],
            )
        )
    try:
        change = write_snapshot(folder, pages)
    except (SnapshotError, SourcesError) as error:
        raise CommandError(str(error)) from None

    written = set(change.written)
    for page in pages:
        source_id = page.source.source_id
        lines = page.page.lines
        if source_id in written:
            # Words as D1 and the chunker count them: the line markers count too.
            words = sum(len(line.split()) for line in lines)
            print(
                f"{source_id} {page.source.file_name}: written, {_count(len(lines), 'line')}, "
                f"{_count(words, 'word')}"
            )
        else:
            print(f"{source_id} {page.source.file_name}: unchanged")
        run_telemetry.event(
            "corpus.page",
            source_id=source_id,
            outcome="written" if source_id in written else "unchanged",
            count=len(lines),
        )
    for source_id in change.removed:
        print(f"{source_id}: removed")
    if not change.changed_files:
        print(f"snapshot: {_count(len(pages), 'page')}, all unchanged; no file was rewritten")
    else:
        print(
            f"snapshot: {_count(len(pages), 'page')}, {len(change.written)} written, "
            f"{len(change.unchanged)} unchanged, {len(change.removed)} removed"
        )
    print(f"corpus hash: {change.corpus_hash}")

    problems = _problems(folder)
    if problems:
        _fail_verification(corpus_dir, problems)
    return 0


def _replies(
    args: argparse.Namespace, sources: tuple[Source, ...], run_telemetry: Telemetry
) -> list[RawReply]:
    """The kept replies with ``--from-raw``; otherwise the replies of one fetch round (D4-36)."""
    from govrag.corpus import fetch

    if args.from_raw is not None:
        try:
            return fetch.load_raw(Path(args.from_raw), sources)
        except fetch.FetchError as error:
            raise CommandError(str(error)) from None

    raw_dir = None if args.keep_raw is None else Path(args.keep_raw)
    try:
        with run_telemetry.span("corpus.requests") as span:
            try:
                replies = fetch.fetch_all(sources, raw_dir=raw_dir)
            except fetch.FetchError as error:
                if error.failures:
                    span.set(count=len(sources) - len(error.failures))
                raise
            span.set(count=len(replies))
    except fetch.FetchError as error:
        if not error.failures:
            raise CommandError(str(error)) from None
        for failure in error.failures:
            print(f"failed: {failure.source_id} {failure.path}: {failure.reason}", file=sys.stderr)
        message = (
            f"the fetch failed for {len(error.failures)} of {_count(len(sources), 'page')}: "
            f"{', '.join(failure.source_id for failure in error.failures)}"
        )
        if args.keep_raw is not None:
            message += f"; the replies that arrived are kept in {args.keep_raw}"
        raise CommandError(message) from None
    return replies
