"""``govrag ingest``: load the verified corpus snapshot into the index of the configured embedding
model (plan 04-06; D4-10, D4-17).

A one-shot command, in the pattern of ``govrag models check``: the early checks first (the
settings, the embeddings key when it is set, the PostgreSQL password, the telemetry); a failure
there is one line, and nothing was opened. Then the job of ``govrag.ingestion.job`` prints one
line per stage.

Each failure is one line of our own wording: the error's own text for the errors of GovRAG, and
``db.describe_error`` for the database driver's, whose text is never shown. The errors are turned
into a ``CommandError`` outside the command's telemetry block, so the record of the run names the
class of the original error. The command takes no option: the corpus folder, the database and the
model come from the settings.
"""

from __future__ import annotations

import argparse

from govrag.cli import CommandError


def register(subparsers: argparse._SubParsersAction) -> None:
    ingest = subparsers.add_parser(
        "ingest",
        help="load the verified corpus snapshot into the index of the configured embedding model",
    )
    ingest.set_defaults(func=_ingest)


def _say(line: str) -> None:
    print(line, flush=True)


def _ingest(args: argparse.Namespace) -> int:
    from pathlib import Path

    import psycopg

    from govrag import db, telemetry
    from govrag.config import ConfigError, load_settings
    from govrag.corpus.snapshot import SnapshotError
    from govrag.corpus.sources import SourcesError
    from govrag.guard import StandInError
    from govrag.ingestion.job import IngestBusy, run_ingest
    from govrag.ingestion.origins import OriginError
    from govrag.ingestion.plan import PlanError
    from govrag.llm.embeddings import EmbeddingError, build_embeddings
    from govrag.migrations import MigrationError

    try:
        settings = load_settings()
        settings.embed_bearer()
        settings.postgres_password_value()
        run_telemetry = telemetry.start("cli", settings, metrics=False)
    except ConfigError as error:
        raise CommandError(str(error)) from None

    try:
        try:
            with run_telemetry.command("ingest"):
                conn = db.connect(settings)
                try:
                    run_ingest(
                        conn,
                        settings,
                        embedder=build_embeddings(settings),
                        corpus_dir=Path(settings.corpus_dir),
                        telemetry=run_telemetry,
                        say=_say,
                    )
                finally:
                    conn.close()
        except (
            ConfigError,
            SnapshotError,
            SourcesError,
            MigrationError,
            PlanError,
            OriginError,
            IngestBusy,
            EmbeddingError,
            StandInError,
        ) as error:
            raise CommandError(str(error)) from None
        except psycopg.Error as error:
            raise CommandError(db.describe_error(error, settings, doing="the ingest")) from None
    finally:
        run_telemetry.shutdown()
    return 0
