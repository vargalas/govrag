"""``govrag ask`` against PostgreSQL and the stand-in models (plan 05-06, Task 1; D5-19, D5-20,
D5-23).

Tests 11 to 18 are marked ``docker``. Each prepares its own scratch schema with ``prepare_index``
(tests/workflow_db_helpers.py), unless it says otherwise, serves the stand-in models in this
process, and runs the command as a subprocess with ``embedder_env | stand_in_chat(url)``. No paid
model is called:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_ask_db.py

Tests 15 and 16 point ``POSTGRES_PORT`` at a free port where nothing listens; they need the data
beside the corpus and no index. Test 17 migrates and does not ingest.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from embedding_helpers import TEST_MODEL, EmbedderServer
from secret_env import SecretEnv
from workflow_db_helpers import (
    chunk_question,
    copy_agent_data,
    prepare_index,
    record_of,
    stand_in_chat,
    stand_in_models,
)

pytestmark = [pytest.mark.docker, pytest.mark.usefixtures("services_up")]

SIMPLE = ["validate", "analyse_intent", "rag", "verify", "synthesise"]
OTHER_QUESTION = "What do I need to renew a made-up passport?"

Run = Callable[..., subprocess.CompletedProcess[str]]


@pytest.fixture
def stand_in() -> Iterator[str]:
    """The stand-in models' base URL with ``/v1``, served in this process."""
    with stand_in_models() as url:
        yield url


def ask(run_govrag: Run, env: SecretEnv, question: str, *options: str) -> Any:
    return run_govrag(["ask", question, *options], env=env)


def test_11_a_question_takes_the_simple_route_and_ends_without_evidence_on_the_stand_in(
    run_govrag: Run,
    embedder_env: SecretEnv,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
    stand_in: str,
) -> None:
    plan = prepare_index(run_govrag, embedder_env, corpus_dir)
    asked = chunk_question(plan)
    before = len(embedder_server.requests)
    result = ask(run_govrag, embedder_env | stand_in_chat(stand_in), asked.embedding_text, "--json")
    assert result.returncode == 0, result.stderr
    record = record_of(result.stdout)
    assert record["route"] == "simple"
    assert [step["node"] for step in record["steps"]] == SIMPLE
    assert record["retrieved"][0]["chunk_id"] == asked.chunk_id
    assert record["retrieved"][0]["kept"] is False
    assert record["outcome"] == "not_enough_evidence"
    assert record["answer"].startswith("Not enough evidence")
    assert record["stand_in"] is True
    assert record["counters"]["model_calls"] == 2
    assert [(call["step"], call["model"]) for call in record["calls"]] == [
        ("intent", "govrag-dummy"),
        ("grade", "govrag-dummy"),
    ]
    # S5-06: the test embedder reports its model, no fingerprint and no provider.
    assert record["embeddings_reported"] == {
        "pairs": [{"model": TEST_MODEL, "system_fingerprint": None, "count": 1}],
        "last_provider": None,
    }
    assert record["cost_usd"] is None
    assert len(result.stdout.splitlines()) == 1  # the record, and no line after it
    assert embedder_server.requests[before:] == [1]  # one embedding request, for the question


def test_12_without_json_the_plain_lines_name_the_route_and_the_outcome(
    run_govrag: Run, embedder_env: SecretEnv, corpus_dir: Path, stand_in: str
) -> None:
    plan = prepare_index(run_govrag, embedder_env, corpus_dir)
    env = embedder_env | stand_in_chat(stand_in)
    result = ask(run_govrag, env, chunk_question(plan).embedding_text)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "route: simple"
    assert "outcome: not_enough_evidence" in lines


def test_13_a_record_takes_the_planned_route_with_one_retrieval(
    run_govrag: Run, embedder_env: SecretEnv, corpus_dir: Path, stand_in: str
) -> None:
    plan = prepare_index(run_govrag, embedder_env, corpus_dir)
    env = embedder_env | stand_in_chat(stand_in)
    result = ask(run_govrag, env, chunk_question(plan).embedding_text, "--record", "R-01", "--json")
    assert result.returncode == 0, result.stderr
    record = record_of(result.stdout)
    assert record["route"] == "planned"
    assert record["plan"]["repairs"] == ["empty_plan:1"]
    assert [task["op"] for task in record["tasks"]] == ["retrieve"]
    assert record["record_id"] == "R-01"
    assert record["counters"]["model_calls"] == 3


def test_14_an_unknown_record_is_an_invalid_request_with_the_return_code_0(
    run_govrag: Run, embedder_env: SecretEnv, corpus_dir: Path, stand_in: str
) -> None:
    plan = prepare_index(run_govrag, embedder_env, corpus_dir)
    env = embedder_env | stand_in_chat(stand_in)
    result = ask(run_govrag, env, chunk_question(plan).embedding_text, "--record", "R-99", "--json")
    assert result.returncode == 0, result.stderr
    record = record_of(result.stdout)
    assert record["outcome"] == "invalid_request"
    assert [step["node"] for step in record["steps"]] == ["validate"]


def test_15_a_blank_question_needs_no_database(
    run_govrag: Run,
    embedder_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
    stand_in: str,
) -> None:
    copy_agent_data(corpus_dir)
    env = embedder_env | stand_in_chat(stand_in) | {"POSTGRES_PORT": str(free_port())}
    result = ask(run_govrag, env, "   ", "--json")
    # A connection to the closed port would have failed the run: the request opened none.
    assert result.returncode == 0, result.stderr
    record = record_of(result.stdout)
    assert record["outcome"] == "invalid_request"
    assert len(result.stdout.splitlines()) == 1


def test_16_an_unreachable_database_ends_the_run_backend_unavailable(
    run_govrag: Run,
    embedder_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
    stand_in: str,
    held_secret: Callable[[str], str],
) -> None:
    copy_agent_data(corpus_dir)
    env = embedder_env | stand_in_chat(stand_in) | {"POSTGRES_PORT": str(free_port())}
    result = ask(run_govrag, env, OTHER_QUESTION, "--json")
    leaked = held_secret("POSTGRES_PASSWORD") in result.stdout + result.stderr
    assert not leaked, "the PostgreSQL password reached the command's output"
    assert result.returncode == 1
    record = record_of(result.stdout)
    assert record["outcome"] == "backend_unavailable"
    last = record["steps"][-1]
    assert (last["node"], last["outcome"]) == ("rag", "failed")
    assert record["errors"][-1] == {"node": "rag", "error_type": "OperationalError"}
    assert len(result.stdout.splitlines()) == 1


def test_17_a_schema_without_an_index_ends_the_run_backend_unavailable(
    run_govrag: Run, embedder_env: SecretEnv, corpus_dir: Path, stand_in: str
) -> None:
    migrated = run_govrag(["db", "migrate"], env=embedder_env)
    assert migrated.returncode == 0, migrated.stderr
    copy_agent_data(corpus_dir)
    result = ask(run_govrag, embedder_env | stand_in_chat(stand_in), OTHER_QUESTION, "--json")
    assert result.returncode == 1
    record = record_of(result.stdout)
    assert record["outcome"] == "backend_unavailable"
    assert record["errors"][-1] == {"node": "rag", "error_type": "IndexMissing"}


def test_18_in_the_dev_profile_a_stand_in_reply_ends_the_run_model_unavailable(
    run_govrag: Run, embedder_env: SecretEnv, corpus_dir: Path, stand_in: str
) -> None:
    plan = prepare_index(run_govrag, embedder_env, corpus_dir)
    env = embedder_env | {
        "GOVRAG_PROFILE": "dev",
        "GOVRAG_CHAT_BACKEND": "openai-compatible",
        "GOVRAG_CHAT_BASE_URL": stand_in,
    }
    result = ask(run_govrag, env, chunk_question(plan).embedding_text, "--json")
    assert result.returncode == 1
    record = record_of(result.stdout)
    assert record["outcome"] == "model_unavailable"
    assert [(step["node"], step["outcome"]) for step in record["steps"]] == [
        ("validate", "ok"),
        ("analyse_intent", "failed"),
    ]
    assert record["errors"][-1] == {"node": "analyse_intent", "error_type": "StandInError"}
    assert len(result.stdout.splitlines()) == 1
