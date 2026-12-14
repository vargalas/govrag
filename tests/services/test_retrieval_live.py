"""The measurement on the real corpus (plan 04-07, Task 3; D4-15, D4-19, D4-31).

Tests 29 to 31 are one test, marked ``live``. It embeds the whole corpus and the 26 questions with
the local embedding model (Docker Model Runner on 127.0.0.1, with the runner route's model loaded
by ``scripts/package.sh models``), in a throwaway schema that is dropped afterwards, and it costs
nothing. Run it once, only through dotenvx:
    dotenvx run -q -f .env -- uv run pytest -m live tests/services/test_retrieval_live.py -q -s

The rehearsal, marked ``docker``, runs the same steps with the test embedder on 127.0.0.1 and calls
no model server of the project:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_retrieval_live.py -q

Each command's lines are printed with the capture switched off before they are checked, so a
failing run still shows them; they carry numbers and ids, never a question's or a page's text.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from embedding_helpers import TEST_MODEL
from govrag.corpus.snapshot import load_snapshot
from govrag.guard import carries_stand_in_marker
from secret_env import SecretEnv

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus"
QUESTIONS = ROOT / "tests" / "fixtures" / "retrieval" / "questions.json"
NOTHING_TO_EMBED = "embedding: nothing to embed, no model call"
D1_BAR = 18  # of the 20 answerable questions, the expected page in the top 5

Run = Callable[..., subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class Steps:
    first_ingest: list[str]
    measure: list[str]
    second_ingest: list[str]
    payload: dict[str, Any]


def show(capsys: pytest.CaptureFixture[str], title: str, lines: list[str]) -> None:
    with capsys.disabled():
        print(f"\n--- {title}")
        for line in lines:
            print(line)


def run_steps(
    run_govrag: Run, env: SecretEnv, out: Path, capsys: pytest.CaptureFixture[str]
) -> Steps:
    """The steps of tests 29 to 31. Every ``ingest`` may take 600 s and ``rag measure`` 300 s:
    ``run_govrag`` stops a command after 60 s unless told otherwise."""
    shown = run_govrag(["rag", "measure", "--help"], env=env)
    assert shown.returncode == 0, shown.stderr  # 29: the first step costs nothing
    migrated = run_govrag(["db", "migrate"], env=env)
    show(capsys, "govrag db migrate", migrated.stdout.splitlines())
    assert migrated.returncode == 0, migrated.stderr
    first = run_govrag(["ingest"], env=env, timeout=600)
    show(capsys, "govrag ingest, first run", first.stdout.splitlines())
    assert first.returncode == 0, first.stderr
    measured = run_govrag(
        ["rag", "measure", "--questions", str(QUESTIONS), "--out", str(out)],
        env=env,
        timeout=300,
    )
    show(capsys, "govrag rag measure", measured.stdout.splitlines())
    assert measured.returncode == 0, measured.stderr
    second = run_govrag(["ingest"], env=env, timeout=600)
    show(capsys, "govrag ingest, second run", second.stdout.splitlines())
    assert second.returncode == 0, second.stderr
    return Steps(
        first_ingest=first.stdout.splitlines(),
        measure=measured.stdout.splitlines(),
        second_ingest=second.stdout.splitlines(),
        payload=json.loads(out.read_text(encoding="utf-8")),
    )


@pytest.mark.live
@pytest.mark.usefixtures("services_up", "scratch_schema")
def test_29_to_31_the_real_corpus_reaches_the_d1_bar_and_a_second_ingest_calls_no_model(
    run_govrag: Run,
    scratch_env: SecretEnv,
    live_env: SecretEnv,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = scratch_env | live_env | {"GOVRAG_CORPUS_DIR": str(CORPUS)}
    steps = run_steps(run_govrag, env, tmp_path / "measurement.json", capsys)
    # 30: the replies named one model, no stand-in.
    reported = steps.payload["reported"]
    assert len({entry["model"] for entry in reported}) == 1
    assert not carries_stand_in_marker(reported)
    assert (steps.payload["answerable"], steps.payload["outside"]) == (20, 6)
    assert steps.payload["corpus_hash"] == load_snapshot(CORPUS).corpus_hash
    # 31: the second run embeds nothing and calls no model.
    assert NOTHING_TO_EMBED in steps.second_ingest
    # 30, the D1 bar, checked last: a miss still shows every line above.
    assert steps.payload["in_top_n"] >= D1_BAR


@pytest.mark.docker
@pytest.mark.usefixtures("services_up")
def test_29_to_31_rehearsed_with_the_test_embedder_on_the_real_corpus(
    run_govrag: Run,
    embedder_env: SecretEnv,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = embedder_env | {"GOVRAG_CORPUS_DIR": str(CORPUS)}
    steps = run_steps(run_govrag, env, tmp_path / "measurement.json", capsys)
    assert steps.first_ingest[-1].startswith("written: run 1; ")
    assert steps.measure[-1].startswith("database search alone: ")
    assert NOTHING_TO_EMBED in steps.second_ingest
    assert steps.second_ingest[-1] == "written: run 2; nothing added"
    assert steps.payload["chunks"] == 153
    assert steps.payload["corpus_hash"] == load_snapshot(CORPUS).corpus_hash
    assert (steps.payload["answerable"], steps.payload["outside"]) == (20, 6)
    assert [entry["model"] for entry in steps.payload["reported"]] == [TEST_MODEL]
    assert steps.payload["search_ms"]["queries"] == 26
