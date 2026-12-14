"""``govrag rag``: retrieval over the corpus index (plans 04-07 and 04-08; D4-12 to D4-17).

``measure`` reads a questions file, embeds all its questions with one call to the configured
embedding model, searches the index of that model once per question, and prints one line per
question, the summary of D4-15 (the counts and the proposed similarity floor) and the time of the
database search alone. ``--out FILE`` writes the measurement as JSON, after the stand-in guard.
What it prints, writes and sends holds numbers and ids, never a question's text.

``search "<question>"`` runs the RAG subgraph alone on the configured index (D4-16): the status,
then each passage with its rank, similarity, source and chunk ids, title, address, part, heading
and text (``search_lines``). ``--source-id pNN``, which may be repeated, limits the search to those
pages through the subgraph's context. "Nothing relevant" is a result, with the exit code 0. The
passages go to standard output because they are the result; the telemetry holds the three spans of
the subgraph and the ids, never the question or a passage text (D4-17). LangGraph is imported
inside the handler, so building the command parser does not load it.

Both are one-shot commands in the pattern of ``govrag ingest``: the early checks first (the
settings, the embeddings key when it is set, the PostgreSQL password, the telemetry); a failure
there is one line, and nothing was opened. Then the work. The errors are turned into a
``CommandError`` outside the command's telemetry block, so the record of the run names the class
of the original error. ``search`` then ends as ``govrag models check`` ends: it hands LangSmith's
traces over within a bounded wait, and when they were not taken in time or the wait was
interrupted, the CLI entry ends the process at once, after a failure too.
"""

from __future__ import annotations

import argparse
import re
from typing import TYPE_CHECKING, Any

from govrag.cli import CommandError, hand_over_traces

if TYPE_CHECKING:
    from govrag.rag.schemas import RagOutput

# A source id as --source-id takes it: p and two digits (ASCII), such as p02.
_SOURCE_ID = re.compile(r"p[0-9]{2}")


def register(subparsers: argparse._SubParsersAction) -> None:
    rag = subparsers.add_parser("rag", help="retrieval over the corpus index")
    actions = rag.add_subparsers(title="actions", metavar="<action>")
    actions.required = True
    measure = actions.add_parser(
        "measure",
        help="measure retrieval against a questions file: ranks, the proposed similarity floor "
        "and the database search time",
    )
    measure.add_argument(
        "--questions",
        metavar="FILE",
        required=True,
        help="the questions file (format 1): answerable questions with their expected page, and "
        "outside questions",
    )
    measure.add_argument(
        "--out",
        metavar="FILE",
        help="write the measurement as JSON to FILE; stand-in output is never written",
    )
    measure.set_defaults(func=_measure)
    search = actions.add_parser(
        "search",
        help="run the RAG subgraph alone on one question: the ranked passages with their source "
        "and chunk ids",
    )
    search.add_argument("question", help="the question to search the corpus index for")
    search.add_argument(
        "--source-id",
        metavar="pNN",
        action="append",
        type=_source_id,
        help="search this page only (p and two digits, such as p02); repeat it for more pages",
    )
    search.set_defaults(func=_search)


def _source_id(value: str) -> str:
    """``--source-id`` takes p and two digits; the message does not repeat the value."""
    if not _SOURCE_ID.fullmatch(value):
        raise argparse.ArgumentTypeError("a source id is p and two digits, such as p02")
    return value


def _say(line: str) -> None:
    print(line, flush=True)


def search_lines(result: RagOutput) -> list[str]:
    """The lines that ``govrag rag search`` prints for a result of the RAG subgraph (D4-16).

    The status line, then each passage after an empty line: its rank, its similarity with three
    decimals, its source and chunk ids, then its title, address, part, heading and text, each line
    of the text after three spaces. By D4-27 the title is the page's (a guide's title for each of
    its parts), the address the passage's own (a part's for a guide) and the part its part title.
    An empty part or heading is printed as ``-``. Without passages, the status line is the only
    line.
    """
    lines = [f"status: {result['status']} - {result['message']}"]
    for passage in result["passages"]:
        lines += [
            "",
            f"{passage['rank']}. similarity {passage['similarity']:.3f}"
            f" | source {passage['source_id']} | chunk {passage['chunk_id']}",
            f"   title: {passage['title']}",
            f"   address: {passage['address']}",
            f"   part: {passage['part'] or '-'}",
            f"   heading: {passage['heading'] or '-'}",
            "   text:",
            *(f"   {line}" for line in passage["text"].splitlines()),
        ]
    return lines


def _measure(args: argparse.Namespace) -> int:
    from datetime import UTC, datetime
    from pathlib import Path

    import psycopg

    from govrag import db, telemetry
    from govrag.config import ConfigError, load_settings
    from govrag.guard import StandInError
    from govrag.ingestion.identity import identity_from
    from govrag.ingestion.origins import OriginError, one_model, reply_origins
    from govrag.llm.embeddings import EmbeddingError, build_embeddings
    from govrag.migrations import MigrationError
    from govrag.rag.measure import (
        MeasurementNotWritten,
        QuestionsError,
        load_questions,
        measure,
        measurement_lines,
        measurement_payload,
        write_measurement,
    )
    from govrag.rag.nodes import RagSettings
    from govrag.rag.store import IndexMissing, PgVectorStore

    try:
        settings = load_settings()
        settings.embed_bearer()
        settings.postgres_password_value()
        run_telemetry = telemetry.start("cli", settings, metrics=False)
    except ConfigError as error:
        raise CommandError(str(error)) from None

    try:
        try:
            with run_telemetry.command("rag.measure"):
                questions = load_questions(Path(args.questions))
                identity = identity_from(settings)
                conn = db.connect(settings)
                try:
                    store = PgVectorStore.open(conn, identity, schema=settings.db_schema)
                    record = store.index_record()
                    embedder = build_embeddings(settings)
                    result = measure(
                        questions,
                        embedder=embedder,
                        store=store,
                        settings=RagSettings.from_settings(settings),
                    )
                    origins = reply_origins(embedder)
                    questions_model = one_model(origins)  # two models stop the run (D4-21)
                    for line in measurement_lines(
                        result,
                        described=identity.describe(),
                        record=record,
                        questions_model=questions_model,
                    ):
                        _say(line)
                    run_telemetry.event("rag.measured", count=len(questions))
                    if args.out is not None:
                        payload = measurement_payload(
                            result,
                            identity=identity,
                            record=record,
                            origins=origins,
                            date=datetime.now(UTC).date().isoformat(),
                        )
                        write_measurement(Path(args.out), payload)
                finally:
                    conn.close()
        except (
            ConfigError,
            QuestionsError,
            IndexMissing,
            MigrationError,
            OriginError,
            EmbeddingError,
            StandInError,
            MeasurementNotWritten,
        ) as error:
            raise CommandError(str(error)) from None
        except psycopg.Error as error:
            raise CommandError(
                db.describe_error(error, settings, doing="the measurement")
            ) from None
    finally:
        run_telemetry.shutdown()
    return 0


def _search(args: argparse.Namespace) -> int:
    import psycopg

    from govrag import db, telemetry
    from govrag.config import ConfigError, load_settings
    from govrag.guard import StandInError
    from govrag.ingestion.identity import identity_from
    from govrag.llm.embeddings import EmbeddingError, build_embeddings
    from govrag.migrations import MigrationError
    from govrag.rag.nodes import RagSettings
    from govrag.rag.schemas import RagInputError
    from govrag.rag.store import IndexMissing, PgVectorStore

    try:
        settings = load_settings()
        settings.embed_bearer()
        settings.postgres_password_value()
        run_telemetry = telemetry.start("cli", settings, metrics=False)
    except ConfigError as error:
        raise CommandError(str(error)) from None

    # The context only when --source-id was given: an absent context stays absent.
    rag_input: dict[str, Any] = {"query": args.question}
    if args.source_id:
        rag_input["context"] = {"source_ids": list(args.source_id)}
    try:
        try:
            with run_telemetry.command("rag.search"):
                identity = identity_from(settings)
                conn = db.connect(settings)
                try:
                    store = PgVectorStore.open(conn, identity, schema=settings.db_schema)
                    embedder = build_embeddings(settings)
                    # LangGraph is loaded here, never while the command parser is built.
                    from govrag.rag.graph import build_rag_subgraph

                    graph = build_rag_subgraph(
                        embedder=embedder,
                        store=store,
                        settings=RagSettings.from_settings(settings),
                        telemetry=run_telemetry,
                        reported_model=lambda: embedder.last_model,
                    )
                    result = graph.invoke(rag_input)
                finally:
                    conn.close()
                for line in search_lines(result):
                    _say(line)
        except (
            ConfigError,
            RagInputError,
            IndexMissing,
            MigrationError,
            EmbeddingError,
            StandInError,
        ) as error:
            raise CommandError(str(error)) from None
        except psycopg.Error as error:
            raise CommandError(db.describe_error(error, settings, doing="the search")) from None
    finally:
        run_telemetry.shutdown()
        # Sends the trace of this short command before the process ends (D2-08). When the
        # tracing endpoint did not take it in time, or an interrupt came during the wait, the CLI
        # entry ends the process at once, also after a failure (rulings 186 and 188; RC-4).
        hand_over_traces()
    return 0
