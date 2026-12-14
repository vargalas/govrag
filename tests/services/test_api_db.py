"""``govrag api serve`` against PostgreSQL and the stand-in models, and its telemetry (plan 05-06,
Task 3; D5-17, D5-19, D5-22, D5-23; carried from Phase 3).

Tests 6 to 18 are marked ``docker``. Each prepares its index with ``prepare_index``
(tests/workflow_db_helpers.py), serves the stand-in models in this process, and starts the API as
a subprocess with ``serving`` (tests/otel_helpers.py) and ``embedder_env | stand_in_chat(url)``,
on a free port. ``serving`` waits 10 s for ``/health``, then stops the server with SIGTERM and
waits 15 s. No paid model is called:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_api_db.py

Test 16 prepares the index with telemetry off and turns it on for the API process only, so every
record at the recorder is the API's.
"""

from __future__ import annotations

import json
import signal
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from burst_helpers import api_answering
from otel_helpers import Recorder, serving
from secret_env import SecretEnv
from workflow_db_helpers import chunk_question, prepare_index, stand_in_chat, stand_in_models

pytestmark = [pytest.mark.docker, pytest.mark.usefixtures("services_up")]

SIMPLE = ["validate", "analyse_intent", "rag", "verify", "synthesise"]
AGENT_SPANS = {f"agent.{node}" for node in ("run", *SIMPLE)}
SUBGRAPH_SPANS = {"rag.embed_query", "rag.search", "rag.select"}
NOT_ENOUGH = "Not enough evidence"
CHECKS = ("database", "index", "chat_models", "embed_models")

Run = Callable[..., subprocess.CompletedProcess[str]]


@pytest.fixture
def stand_in() -> Iterator[str]:
    """The stand-in models' base URL with ``/v1``, served in this process."""
    with stand_in_models() as url:
        yield url


@pytest.fixture
def api_env(embedder_env: SecretEnv, stand_in: str) -> SecretEnv:
    """The API's environment: the scratch schema, the test embedder and the stand-in chat."""
    return embedder_env | stand_in_chat(stand_in)


@contextmanager
def running_api(
    govrag_bin: Path, env: SecretEnv, port: int, *args: str
) -> Iterator[tuple[subprocess.Popen, httpx.Client]]:
    """``govrag api serve`` until the block ends, and a client for it."""
    command = ["api", "serve", *args] if args else ["api", "serve", "--port", str(port)]
    with serving(govrag_bin, command, env, port) as process:
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(base_url=base, timeout=60, trust_env=False) as client:
            yield process, client


def events(text: str) -> list[tuple[str, Any]]:
    """The stream's blocks: ``("comment", <text>)`` or ``(<event>, <parsed data>)``."""
    found: list[tuple[str, Any]] = []
    for block in filter(None, text.split("\n\n")):
        lines = block.split("\n")
        if all(line.startswith(":") for line in lines):
            found.append(("comment", block))
            continue
        fields = dict(line.split(": ", 1) for line in lines)
        found.append((fields["event"], json.loads(fields["data"])))
    return found


def outputs(process: subprocess.Popen) -> tuple[str, str]:
    """The standard output and error output of a server that has stopped."""
    return process.stdout.read(), process.stderr.read()


def test_6_the_api_says_where_it_listens_and_answers_on_health(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    prepare_index(run_govrag, api_env, corpus_dir)
    port = free_port()
    with running_api(govrag_bin, api_env, port) as (process, client):
        assert process.stdout.readline() == f"GovRAG API on http://127.0.0.1:{port}\n"
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "service": "govrag-api"}
        assert api_answering(port) is True


def test_7_ready_answers_200_with_four_ok(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    prepare_index(run_govrag, api_env, corpus_dir)
    port = free_port()
    with running_api(govrag_bin, api_env, port) as (_, client):
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json() == {"status": "ready", "checks": dict.fromkeys(CHECKS, "ok")}


def test_8_a_run_ends_on_the_simple_route_without_evidence_on_the_stand_in(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    asked = chunk_question(prepare_index(run_govrag, api_env, corpus_dir))
    port = free_port()
    with running_api(govrag_bin, api_env, port) as (_, client):
        response = client.post("/v1/runs", json={"question": asked.embedding_text})
        assert response.status_code == 200
        record = response.json()
        assert record["route"] == "simple"
        assert record["outcome"] == "not_enough_evidence"
        assert record["stand_in"] is True
        assert record["retrieved"][0]["chunk_id"] == asked.chunk_id


def test_9_a_follow_up_in_the_same_session_reaches_analyse_intent_with_the_earlier_question(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    question = chunk_question(prepare_index(run_govrag, api_env, corpus_dir)).embedding_text
    port = free_port()
    with running_api(govrag_bin, api_env, port) as (_, client):
        first = client.post("/v1/runs", json={"question": question}).json()
        session = first["session_id"]
        assert first["standalone_question"] == question
        follow_up = client.post("/v1/runs", json={"question": question, "session_id": session})
        assert follow_up.status_code == 200
        # The stand-in's text: the intent call was asked for a standalone question, which it is
        # only when the session holds an earlier exchange.
        assert follow_up.json()["standalone_question"] == "dummy"
        assert follow_up.json()["session_id"] == session
        fresh = client.post("/v1/runs", json={"question": question}).json()
        assert fresh["session_id"] != session
        assert fresh["standalone_question"] == question


def test_10_the_stream_sends_five_steps_and_one_result(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    question = chunk_question(prepare_index(run_govrag, api_env, corpus_dir)).embedding_text
    port = free_port()
    with running_api(govrag_bin, api_env, port) as (_, client):
        response = client.post("/v1/runs/stream", json={"question": question})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        found = [(kind, data) for kind, data in events(response.text) if kind != "comment"]
        assert [kind for kind, _ in found] == ["step"] * 5 + ["result"]
        assert [data["node"] for _, data in found[:5]] == SIMPLE
        assert found[-1][1]["outcome"] == "not_enough_evidence"


def test_11_the_records_are_listed(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    prepare_index(run_govrag, api_env, corpus_dir)
    port = free_port()
    with running_api(govrag_bin, api_env, port) as (_, client):
        body = client.get("/v1/records").json()
        assert body["synthetic"] is True
        assert [record["record_id"] for record in body["records"]] == ["R-01", "R-02", "R-03"]


def test_12_a_blank_question_is_200_and_a_number_is_422(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    prepare_index(run_govrag, api_env, corpus_dir)
    port = free_port()
    with running_api(govrag_bin, api_env, port) as (_, client):
        blank = client.post("/v1/runs", json={"question": "   "})
        assert blank.status_code == 200
        assert blank.json()["outcome"] == "invalid_request"
        number = client.post("/v1/runs", json={"question": 42})
        assert number.status_code == 422


def test_13_an_api_without_its_database_answers_503_and_still_refuses_invalid_requests(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    prepare_index(run_govrag, api_env, corpus_dir)
    port = free_port()
    closed = api_env | {"POSTGRES_PORT": str(free_port())}
    with running_api(govrag_bin, closed, port) as (_, client):
        response = client.post("/v1/runs", json={"question": "What do I need to renew?"})
        assert response.status_code == 503
        assert response.json()["outcome"] == "backend_unavailable"
        blank = client.post("/v1/runs", json={"question": "   "})
        assert blank.status_code == 200
        assert blank.json()["outcome"] == "invalid_request"
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert ready.json()["status"] == "not_ready"
        assert ready.json()["checks"]["database"] == "failed"


def test_14_the_port_comes_from_the_setting_without_the_option(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    prepare_index(run_govrag, api_env, corpus_dir)
    port = free_port()
    env = api_env | {"GOVRAG_API_PORT": str(port)}
    with serving(govrag_bin, ["api", "serve"], env, port) as process:
        assert process.stdout.readline() == f"GovRAG API on http://127.0.0.1:{port}\n"
        assert api_answering(port) is True


def test_15_after_sigterm_the_api_ends_by_the_signal_and_prints_nothing_more(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    question = chunk_question(prepare_index(run_govrag, api_env, corpus_dir)).embedding_text
    port = free_port()
    with running_api(govrag_bin, api_env, port) as (process, client):
        assert client.post("/v1/runs", json={"question": question}).status_code == 200
    # serving sent SIGTERM and waited at most 15 s; uvicorn re-raises the signal after its
    # graceful shutdown, as the stand-in's server does.
    assert process.returncode == -signal.SIGTERM
    stdout, _ = outputs(process)
    assert stdout.splitlines() == [f"GovRAG API on http://127.0.0.1:{port}"]


def test_16_the_api_s_telemetry_is_govrag_api_with_its_environment_and_its_port(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
    otlp_recorder: Recorder,
) -> None:
    question = chunk_question(prepare_index(run_govrag, api_env, corpus_dir)).embedding_text
    port = free_port()
    env = api_env | {"GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    with running_api(govrag_bin, env, port) as (_, client):
        assert client.post("/v1/runs", json={"question": question}).status_code == 200
    resources = otlp_recorder.resources()
    assert resources
    assert {
        (r.get("service.name"), r.get("deployment.environment.name"), r.get("service.instance.id"))
        for r in resources
    } == {("govrag-api", "test", str(port))}
    logs = otlp_recorder.log_records()
    bodies = {record["body"] for record in logs}
    assert "agent.run" in bodies
    model_steps = {record["step"] for record in logs if record["body"] == "model.call"}
    assert model_steps == {"intent", "grade"}
    routes = {record["http.route"] for record in logs if record["body"] == "http.request"}
    assert "/v1/runs" in routes
    names = {span["name"] for span in otlp_recorder.spans()}
    assert AGENT_SPANS | SUBGRAPH_SPANS <= names
    assert "http.server.request.duration" in otlp_recorder.metric_names()
    assert question[:40].encode() not in otlp_recorder.raw()


def test_17_the_api_starts_and_answers_while_nothing_listens_on_the_telemetry_endpoint(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    question = chunk_question(prepare_index(run_govrag, api_env, corpus_dir)).embedding_text
    port = free_port()
    endpoint = f"http://127.0.0.1:{free_port()}"
    env = api_env | {"GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": endpoint}
    with running_api(govrag_bin, env, port) as (process, client):
        assert client.post("/v1/runs", json={"question": question}).status_code == 200
    _, stderr = outputs(process)
    assert "this server sends its records once lgtm answers" in stderr


def test_18_the_server_s_outputs_hold_neither_the_question_nor_the_answer(
    run_govrag: Run,
    govrag_bin: Path,
    api_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
) -> None:
    question = chunk_question(prepare_index(run_govrag, api_env, corpus_dir)).embedding_text
    port = free_port()
    with running_api(govrag_bin, api_env, port) as (process, client):
        first = client.post("/v1/runs", json={"question": question}).json()
        follow_up = {"question": question, "session_id": first["session_id"]}
        assert client.post("/v1/runs", json=follow_up).status_code == 200
        streamed = client.post("/v1/runs/stream", json={"question": question})
        assert NOT_ENOUGH in streamed.text  # the answer was given, to the client only
    stdout, stderr = outputs(process)
    for output in (stdout, stderr):
        assert question[:40] not in output
        assert NOT_ENOUGH not in output
