"""What the docker tests of the workflow share (plan 05-06): the index, the data beside the corpus,
the stand-in chat model, and the record that ``govrag ask --json`` prints.

- ``prepare_index(run_govrag, env, corpus_dir)`` runs ``govrag db migrate`` and ``govrag ingest`` in
  the scratch schema of ``env`` (the ``embedder_env`` of tests/services/conftest.py), with the small
  corpus of ``corpus_dir`` and the test embedder, as tests/services/test_rag_command_db.py does.
  Then ``copy_agent_data(corpus_dir)``: ``load_agent_data`` reads the records and the department
  table from beside the corpus folder. It returns the corpus plan.
- ``chunk_question(plan)`` is the first chunk of p02. Its ``embedding_text`` is the question of a
  run: the bag-of-words test embedder ranks that chunk first, with the similarity 1. The text has
  759 characters and no control character but line breaks, so ``validate`` takes it under the
  default limit of 1000.
- ``stand_in_models()`` serves the stand-in models (``govrag.dummy.create_app``) in this process
  with ``serve_in_thread`` and yields their base URL with ``/v1``. ``stand_in_chat(url)`` gives the
  two settings that aim the chat back end at it. The environment of a run is
  ``embedder_env | stand_in_chat(url)``: the test profile, the test embedder through
  ``openai-compatible``, and the similarity floor 0.

With the stand-in, a run's intent is ``simple`` and ``retrieval``, and the grade keeps nothing. The
run so ends on the fixed answer with ``not_enough_evidence``, after 2 model calls. A follow-up's
``standalone_question`` is the stand-in's text ``dummy``.

The rehearsal of plan 05-07 uses these names too. This module imports no test module.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from govrag.corpus.snapshot import load_snapshot
from govrag.ingestion.chunking import ChunkingRule
from govrag.ingestion.plan import CorpusPlan, PlannedChunk, build_corpus_plan

ROOT = Path(__file__).resolve().parents[1]

Run = Callable[..., subprocess.CompletedProcess[str]]


def copy_agent_data(corpus_dir: Path) -> None:
    """Copy the committed ``data/records`` and ``data/lookup`` beside ``corpus_dir``."""
    for name in ("records", "lookup"):
        shutil.copytree(ROOT / "data" / name, Path(corpus_dir).parent / name, dirs_exist_ok=True)


def prepare_index(run_govrag: Run, env: Any, corpus_dir: Path) -> CorpusPlan:
    """Migrate and ingest the scratch schema of ``env``, copy the agent data; the corpus plan."""
    for args in (["db", "migrate"], ["ingest"]):
        result = run_govrag(args, env=env)
        assert result.returncode == 0, result.stderr
    copy_agent_data(corpus_dir)
    return build_corpus_plan(load_snapshot(corpus_dir), ChunkingRule())


def chunk_question(plan: CorpusPlan, source_id: str = "p02") -> PlannedChunk:
    """The first chunk of the page; its ``embedding_text`` is a run's question."""
    (page,) = [page for page in plan.pages if page.entry.source_id == source_id]
    return page.chunks[0]


@contextmanager
def stand_in_models() -> Iterator[str]:
    """The stand-in models served in this process; the base URL with ``/v1``."""
    from govrag.dummy import create_app
    from govrag.net import serve_in_thread

    with serve_in_thread(create_app()) as url:
        yield f"{url}/v1"


def stand_in_chat(url: str) -> dict[str, str]:
    """The settings that aim the chat back end at the stand-in at ``url``."""
    return {"GOVRAG_CHAT_BACKEND": "stand-in", "GOVRAG_CHAT_BASE_URL": url}


def record_of(stdout: str) -> dict[str, Any]:
    """The first line of ``govrag ask --json``, parsed: the run record."""
    record = json.loads(stdout.splitlines()[0])
    assert isinstance(record, dict)
    return record
