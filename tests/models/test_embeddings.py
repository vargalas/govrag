"""The embeddings client, against the model server look-alike (plan 02-04, Task 2).

No test waits: the waits between attempts go to a recording function.
"""

from __future__ import annotations

import json
import logging
import math
import time
import traceback
from collections import Counter
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import Response
from langchain_core.embeddings import Embeddings

from govrag.config import ConfigError
from govrag.guard import StandInError, carries_stand_in_marker
from govrag.llm.cost import CostMeter
from govrag.llm.embeddings import (
    CONNECTION_RETRIES,
    CONNECTION_WAIT_S,
    EmbeddingDimensionError,
    EmbeddingError,
    EmbeddingInputTooLarge,
    EmbeddingNoAnswer,
    EmbeddingRateLimited,
    EmbeddingRefused,
    EmbeddingServerError,
    GovragEmbeddings,
    build_embeddings,
    plan_batches,
)
from govrag.net import serve_in_thread

EMBED_PATH = "/v1/embeddings"
# What a local model server reports as the model: the path of its model file. Built from parts,
# so that no home path stands in this file.
MODEL_FILE = "/".join(["", "Users", "reviewer", ".docker", "models", "0f3a", "model.gguf"])
# What the look-alike sends with a failure, and the SDK's own texts: never in an error of ours.
FOREIGN_TEXTS = ("made-up failure", "Connection error", "Request timed out")


class SleepRecorder:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@pytest.fixture
def sleeps() -> SleepRecorder:
    return SleepRecorder()


@pytest.fixture
def client(server_settings, sleeps) -> GovragEmbeddings:
    return build_embeddings(server_settings, sleep=sleeps)


def _requests(fake) -> list[dict]:
    return fake.requests_to(EMBED_PATH)


def _short_texts(count: int) -> list[str]:
    return [f"passage number {index}" for index in range(count)]


# --- 21 and 22: the client and its request -----------------------------------------------------


def test_the_client_is_a_langchain_embeddings(fake_server, client) -> None:
    assert isinstance(client, Embeddings)
    vector = client.embed_query("hello")
    assert len(vector) == 1024
    assert all(isinstance(value, float) for value in vector)
    assert vector == fake_server.vector_for("hello")


def test_the_request_holds_strings_floats_and_the_key(
    fake_server, client, server_settings, sentinel_key
) -> None:
    client.embed_documents(["first passage", "second passage"])
    (request,) = _requests(fake_server)
    body = request["body"]
    assert body["model"] == server_settings.embed_model
    assert body["encoding_format"] == "float"
    assert body["input"] == ["first passage", "second passage"]
    assert set(body) == {"model", "input", "encoding_format"}
    assert request["headers"]["authorization"] == f"Bearer {sentinel_key}"


def test_without_a_key_the_bearer_token_is_not_needed(
    fake_server, server_settings, reload_settings, sleeps, sentinel_key
) -> None:
    settings = reload_settings(GOVRAG_EMBED_API_KEY="")  # an empty value is an unset one
    build_embeddings(settings, sleep=sleeps).embed_documents(["one"])
    (request,) = _requests(fake_server)
    assert request["headers"]["authorization"] == "Bearer not-needed"
    assert [name for name, value in request["headers"].items() if sentinel_key in value] == []


def test_the_embeddings_client_sends_its_own_key_and_not_the_chat_key(
    fake_server, server_settings, reload_settings, sleeps
) -> None:
    settings = reload_settings(
        GOVRAG_CHAT_API_KEY="chat-key-SENTINEL-0002", GOVRAG_EMBED_API_KEY="embed-key-SENTINEL-0003"
    )
    build_embeddings(settings, sleep=sleeps).embed_documents(["one"])
    (request,) = _requests(fake_server)
    assert request["headers"]["authorization"] == "Bearer embed-key-SENTINEL-0003"


def test_the_key_is_in_no_repr_no_error_and_no_log(
    fake_server, server_settings, reload_settings, free_port, sleeps, sentinel_key, caplog
) -> None:
    caplog.set_level(logging.DEBUG)
    closed = reload_settings(GOVRAG_EMBED_BASE_URL=_closed_url(free_port))
    runs = [
        (server_settings, []),
        (server_settings, [401]),
        (server_settings, [403]),
        (server_settings, [400]),
        (server_settings, [500] * 6),
        (closed, []),
    ]
    shown: list[str] = []
    for settings, statuses in runs:
        fake_server.fail_next("embeddings", statuses)
        client = build_embeddings(settings, sleep=sleeps)
        shown += [repr(client), str(client), repr(client._client)]
        try:
            client.embed_documents(["one"])
        except EmbeddingError as error:
            shown += [str(error), repr(error), "".join(traceback.format_exception(error))]
    assert [text for text in shown if sentinel_key in text] == []
    assert caplog.records  # the SDK's debug lines were captured, so the check below reads something
    assert sentinel_key not in caplog.text


# --- 23 to 26: batches and refusals ------------------------------------------------------------


def test_thirty_texts_go_in_three_requests_and_come_back_in_order(fake_server, client) -> None:
    texts = _short_texts(30)
    vectors = client.embed_documents(texts)
    assert [len(request["body"]["input"]) for request in _requests(fake_server)] == [12, 12, 6]
    assert vectors == [fake_server.vector_for(text) for text in texts]


def test_the_token_budget_closes_a_request(fake_server, client) -> None:
    texts = [f"{index}" + "a" * 4999 for index in range(7)]
    vectors = client.embed_documents(texts)
    assert [len(request["body"]["input"]) for request in _requests(fake_server)] == [3, 3, 1]
    assert vectors == [fake_server.vector_for(text) for text in texts]


def test_an_oversized_text_is_refused_before_any_request(fake_server, client) -> None:
    big = "Zebra-" * 3000 + "Z"
    assert len(big) == 18_001
    with pytest.raises(EmbeddingInputTooLarge) as excinfo:
        client.embed_documents(["short one", "short two", big])
    message = str(excinfo.value)
    assert "text 2" in message
    assert "18001" in message
    assert "Zebra" not in message
    assert _requests(fake_server) == []

    client.embed_documents(["Zebra-" * 3000])
    assert [len(request["body"]["input"][0]) for request in _requests(fake_server)] == [18_000]


def test_blank_texts_are_refused_and_no_texts_need_no_request(fake_server, client) -> None:
    for texts, index in ((["fine", ""], 1), (["   ", "fine"], 0)):
        with pytest.raises(ValueError, match=f"text {index}"):
            client.embed_documents(texts)
    with pytest.raises(ValueError, match="text 0"):
        client.embed_query("")
    assert client.embed_documents([]) == []
    assert _requests(fake_server) == []


# --- 27 to 32: retries, routing, size and order ------------------------------------------------


def test_a_busy_server_is_retried_with_growing_waits(fake_server, client, sleeps) -> None:
    fake_server.fail_next("embeddings", [429, 429])
    texts = _short_texts(3)
    assert client.embed_documents(texts) == [fake_server.vector_for(text) for text in texts]
    assert sleeps.calls == [10, 20]
    bodies = [request["body"] for request in _requests(fake_server)]
    assert len(bodies) == 3
    assert bodies[0] == bodies[1] == bodies[2]  # the same request each time


def test_six_busy_replies_give_up(fake_server, client, sleeps) -> None:
    fake_server.fail_next("embeddings", [429] * 6)
    with pytest.raises(EmbeddingRateLimited, match="6 attempts"):
        client.embed_documents(_short_texts(3))
    assert len(_requests(fake_server)) == 6
    assert sleeps.calls == [10, 20, 30, 40, 50]


def test_a_server_error_is_retried_once(fake_server, client, sleeps) -> None:
    fake_server.fail_next("embeddings", [500])
    assert len(client.embed_documents(_short_texts(2))) == 2
    assert len(_requests(fake_server)) == 2
    assert sleeps.calls == [10]


def test_a_wrong_vector_size_is_refused(fake_server, client) -> None:
    fake_server.embed_dim = 1023
    with pytest.raises(EmbeddingDimensionError, match="1023"):
        client.embed_documents(_short_texts(2))


def test_items_in_reverse_come_back_in_input_order(fake_server, client) -> None:
    fake_server.embed_reverse = True
    texts = _short_texts(5)
    assert client.embed_documents(texts) == [fake_server.vector_for(text) for text in texts]


# --- 33 and 34: cost, provider and the batch plan -----------------------------------------------


def test_cost_and_provider_are_read_from_every_reply_that_has_them(
    fake_server, server_settings, sleeps
) -> None:
    meter = CostMeter()
    client = build_embeddings(server_settings, meter=meter, sleep=sleeps)
    client.embed_documents(_short_texts(30))
    sent = [reply["usage"]["cost"] for reply in fake_server.embedding_replies]
    assert len(sent) == 3
    assert meter.calls == 3
    assert meter.calls_without_cost == 0
    assert meter.total_cost == pytest.approx(sum(sent))
    assert client.last_provider == "DeepInfra"
    assert 0 < client.max_request_tokens_seen < 8192


def test_a_server_that_reports_no_cost_and_no_provider_is_accepted(
    fake_server, server_settings, sleeps
) -> None:
    # A local model server reports neither: its calls are counted apart and add nothing (D2-06),
    # and no provider is kept.
    fake_server.reports_provider = False
    fake_server.reports_cost = False
    meter = CostMeter()
    client = build_embeddings(server_settings, meter=meter, sleep=sleeps)
    texts = _short_texts(30)
    assert client.embed_documents(texts) == [fake_server.vector_for(text) for text in texts]
    assert len(fake_server.embedding_replies) == 3
    assert all("provider" not in reply for reply in fake_server.embedding_replies)
    assert all("cost" not in reply["usage"] for reply in fake_server.embedding_replies)
    assert (meter.calls, meter.calls_without_cost, meter.total_cost) == (3, 3, 0)
    assert client.last_provider is None
    assert 0 < client.max_request_tokens_seen < 8192


def test_plan_batches_by_count_by_tokens_and_by_both() -> None:
    limits = {"token_budget": 6000, "chars_per_token": 3.0, "max_texts": 12}
    assert plan_batches(["x"] * 30, **limits) == [
        list(range(12)),
        list(range(12, 24)),
        list(range(24, 30)),
    ]
    assert plan_batches(["a" * 5000] * 7, **limits) == [[0, 1, 2], [3, 4, 5], [6]]
    both = {"token_budget": 6000, "chars_per_token": 3.0, "max_texts": 3}
    assert plan_batches(["s"] * 4 + ["a" * 9000] * 3, **both) == [[0, 1, 2], [3, 4], [5, 6]]
    assert plan_batches([], **limits) == []


# --- 35 to 38: the stand-in, other back ends, the fences ----------------------------------------


def test_the_stand_in_answers_only_in_the_test_profile(
    stand_in_url, reload_settings, sleeps
) -> None:
    test_settings = reload_settings(
        GOVRAG_PROFILE="test",
        GOVRAG_EMBED_BACKEND="stand-in",
        GOVRAG_EMBED_BASE_URL=f"{stand_in_url}/v1",
    )
    vectors = build_embeddings(test_settings, sleep=sleeps).embed_documents(["one", "two"])
    assert [len(vector) for vector in vectors] == [1024, 1024]

    dev_settings = reload_settings(
        GOVRAG_PROFILE="dev",
        GOVRAG_EMBED_BACKEND="openai-compatible",
        GOVRAG_EMBED_BASE_URL=f"{stand_in_url}/v1",
    )
    with pytest.raises(StandInError):
        build_embeddings(dev_settings, sleep=sleeps).embed_documents(["one"])


# Fable verifier of Phase 3, minor 8: the refusal of langsmith's OpenTelemetry modes sits where
# the model clients are built, so a caller that never starts GovRAG's telemetry is covered too.
LANGSMITH_SWITCHES = [
    (f"{prefix}_{name}", "true")
    for prefix in ("LANGSMITH", "LANGCHAIN")
    for name in ("OTEL_ENABLED", "OTEL_ONLY")
] + [(f"{prefix}_TRACING_MODE", "otel") for prefix in ("LANGSMITH", "LANGCHAIN")]


@pytest.mark.parametrize(("name", "value"), LANGSMITH_SWITCHES)
def test_langsmith_s_opentelemetry_switches_are_refused_at_build(
    server_settings, monkeypatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=name):
        build_embeddings(server_settings)


def test_the_client_keeps_what_each_reply_reported(
    fake_server, server_settings, stand_in_url, reload_settings, sleeps
) -> None:
    # Phase 4, D4-21: the ingest guard reads the model and fingerprint each reply reported.
    client = build_embeddings(server_settings, sleep=sleeps)
    client.embed_documents(_short_texts(30))
    assert (client.last_model, client.last_fingerprint) == ("BAAI/bge-m3", None)
    assert client.reported == {("BAAI/bge-m3", None)}

    test_settings = reload_settings(
        GOVRAG_PROFILE="test",
        GOVRAG_EMBED_BACKEND="openai-compatible",
        GOVRAG_EMBED_BASE_URL=f"{stand_in_url}/v1",
    )
    stand_in = build_embeddings(test_settings, sleep=sleeps)
    stand_in.embed_documents(["one", "two"])
    assert (stand_in.last_model, stand_in.last_fingerprint) == ("govrag-dummy", "dummy-llm")
    assert stand_in.reported == {("govrag-dummy", "dummy-llm")}


def test_a_reply_that_names_a_model_file_is_recorded_as_the_configured_model(
    fake_server, server_settings, sleeps
) -> None:
    # The pairs that the run record, the index record and the spans are made from must not hold a
    # home path: the reply of a local model server names the path of its model file.
    fake_server.embed_model = MODEL_FILE
    client = build_embeddings(server_settings, sleep=sleeps)
    client.embed_documents(_short_texts(30))
    configured = server_settings.embed_model
    assert configured == "govrag/bge-m3:q8_0"
    assert (client.last_model, client.last_fingerprint) == (configured, None)
    assert client.reported == {(configured, None)}
    assert client.reported_calls == Counter({(configured, None): len(_requests(fake_server))})
    assert not carries_stand_in_marker(client.reported)


def test_a_model_file_with_the_stand_in_marker_is_recorded_as_reported(
    fake_server, server_settings, reload_settings, sleeps
) -> None:
    # The stand-in decisions read what the replies reported, so a path that carries the marker is
    # not replaced; outside the test profile the reply ends the run at once.
    marked = "/".join(["", "models", "govrag-dummy", "model.gguf"])
    fake_server.embed_model = marked
    client = build_embeddings(server_settings, sleep=sleeps)
    client.embed_documents(["one"])
    assert (client.last_model, client.reported) == (marked, {(marked, None)})
    assert carries_stand_in_marker(client.reported)
    dev_settings = reload_settings(GOVRAG_PROFILE="dev")
    with pytest.raises(StandInError):
        build_embeddings(dev_settings, sleep=sleeps).embed_documents(["one"])


def test_a_foreign_openai_id_is_refused(server_settings, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_ORG_ID", "org-madeup-value-88")
    with pytest.raises(ConfigError, match="OPENAI_ORG_ID") as excinfo:
        build_embeddings(server_settings)
    assert "org-madeup-value-88" not in str(excinfo.value)


def test_a_refused_key_does_not_show_the_key(fake_server, client, sentinel_key) -> None:
    fake_server.fail_next("embeddings", [401])
    with pytest.raises(EmbeddingRefused) as excinfo:
        client.embed_documents(["one"])
    assert sentinel_key not in str(excinfo.value)
    assert sentinel_key not in repr(excinfo.value)


# --- Phase 4, plan 04-05: the failure paths (M7, D4-18 as D4-30 amends it) ------------------------
# `who` is "the model server" in every error.

REQUEST = httpx.Request("POST", "http://127.0.0.1:9/v1/embeddings")  # never sent


def _closed_url(free_port) -> str:
    return f"http://127.0.0.1:{free_port()}/v1"  # nothing listens there


def _busy() -> openai.RateLimitError:
    response = httpx.Response(429, request=REQUEST)
    return openai.RateLimitError("made-up failure with HTTP 429", response=response, body=None)


def _no_connection() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=REQUEST)


def _timed_out() -> openai.APITimeoutError:
    return openai.APITimeoutError(request=REQUEST)


ANSWER = "answer"  # a step of a script: the look-alike answers the request
STEPS = {"busy": _busy, "no connection": _no_connection, "timeout": _timed_out}


def _wrap_sdk(monkeypatch, client: GovragEmbeddings, script=None) -> list[object]:
    """Count the client's calls of the SDK; with a script, raise or answer in its order."""
    sdk = client._client.embeddings
    real = sdk.create
    steps = None if script is None else list(script)
    calls: list[object] = []

    def create(*args, **kwargs):
        calls.append(kwargs.get("input"))
        step = ANSWER if steps is None else steps.pop(0)
        if step == ANSWER:
            return real(*args, **kwargs)
        if isinstance(step, str):
            raise STEPS[step]()
        if isinstance(step, BaseException):
            raise step  # an error built by the test
        return step  # a reply built by the test

    monkeypatch.setattr(sdk, "create", create)
    return calls


# 1 and 2: server failures, and the last failure decides


@pytest.mark.parametrize("status", [500, 502, 503])
def test_a_run_of_server_failures_is_a_server_error_not_busy(
    fake_server, client, sleeps, status: int
) -> None:
    fake_server.fail_next("embeddings", [status] * 6)
    with pytest.raises(EmbeddingServerError) as excinfo:
        client.embed_documents(_short_texts(3))
    assert str(excinfo.value) == f"the model server failed for 6 attempts (HTTP {status})"
    assert not isinstance(excinfo.value, EmbeddingRateLimited)
    assert len(_requests(fake_server)) == 6
    assert sleeps.calls == [10, 20, 30, 40, 50]


def test_the_last_failure_decides(fake_server, client, sleeps) -> None:
    fake_server.fail_next("embeddings", [500, 429, 429, 429, 429, 429])
    with pytest.raises(EmbeddingRateLimited) as busy:
        client.embed_documents(_short_texts(2))
    assert str(busy.value) == "the provider was busy for 6 attempts"
    fake_server.fail_next("embeddings", [429, 429, 429, 429, 429, 503])
    with pytest.raises(EmbeddingServerError) as server:
        client.embed_documents(_short_texts(2))
    assert str(server.value) == "the model server failed for 6 attempts (HTTP 503)"
    assert len(_requests(fake_server)) == 12
    assert sleeps.calls == [10, 20, 30, 40, 50] * 2


# 4 and 5: nothing listens, and a silent endpoint (D4-30)

BOUND_CASES = {
    "default": ({}, "the model server"),
    "busy-backoff-30": ({"GOVRAG_EMBED_BACKOFF_S": "30"}, "the model server"),
}


@pytest.mark.parametrize(("values", "who"), BOUND_CASES.values(), ids=BOUND_CASES.keys())
def test_a_refused_endpoint_is_given_up_within_the_3_s_bound(
    server_settings, reload_settings, free_port, sleeps, monkeypatch, values, who: str
) -> None:
    assert (CONNECTION_RETRIES, CONNECTION_WAIT_S) == (2, 1.0)
    settings = reload_settings(GOVRAG_EMBED_BASE_URL=_closed_url(free_port), **values)
    assert settings.embed_max_attempts == 6
    client = build_embeddings(settings, sleep=sleeps)
    calls = _wrap_sdk(monkeypatch, client)
    with pytest.raises(EmbeddingNoAnswer) as excinfo:
        client.embed_documents(_short_texts(2))
    assert str(excinfo.value) == f"{who} does not answer (3 attempts)"
    assert sleeps.calls == [1.0, 2.0]
    assert sum(sleeps.calls) == 3.0
    assert len(calls) == 3


def test_a_timeout_is_not_retried(server_settings, silent_port, sleeps, monkeypatch) -> None:
    sdk = openai.OpenAI(
        base_url=f"http://127.0.0.1:{silent_port}/v1", api_key="x", timeout=0.3, max_retries=0
    )
    client = GovragEmbeddings(client=sdk, settings=server_settings, sleep=sleeps)
    assert server_settings.embed_max_attempts == 6
    calls = _wrap_sdk(monkeypatch, client)
    started = time.monotonic()
    with pytest.raises(EmbeddingNoAnswer) as excinfo:
        client.embed_documents(["one"])
    assert time.monotonic() - started < 5
    assert str(excinfo.value).endswith("does not answer (1 attempt)")
    assert len(calls) == 1
    assert sleeps.calls == []


# 6: mixed runs (D4-30); the busy wait is scaled by the request's number in the loop

MIXED_RUNS = {
    "no-connection-then-answer": (["no connection", ANSWER], [1.0], None),
    "busy-then-three-no-connection": (["busy"] + ["no connection"] * 3, [10, 1.0, 2.0], 3),
    "no-connection-busy-answer": (["no connection", "busy", ANSWER], [1.0, 20], None),
    "no-connection-then-timeout": (["no connection", "timeout"], [1.0], 2),
    "four-busy-then-two-no-connection": (
        ["busy"] * 4 + ["no connection"] * 2,
        [10, 20, 30, 40, 1.0],
        2,
    ),
}


@pytest.mark.parametrize(("script", "waits", "unanswered"), MIXED_RUNS.values(), ids=MIXED_RUNS)
def test_mixed_failures_follow_the_retry_rules(
    fake_server, client, sleeps, monkeypatch, script, waits, unanswered
) -> None:
    calls = _wrap_sdk(monkeypatch, client, script)
    texts = _short_texts(2)
    if unanswered is None:
        assert client.embed_documents(texts) == [fake_server.vector_for(t) for t in texts]
    else:
        with pytest.raises(EmbeddingNoAnswer) as excinfo:
            client.embed_documents(texts)
        assert str(excinfo.value) == f"the model server does not answer ({unanswered} attempts)"
    assert sleeps.calls == waits
    assert len(calls) == len(script)


@pytest.mark.parametrize(
    ("attempts", "waits", "text"), [(2, [1.0], "(2 attempts)"), (1, [], "(1 attempt)")]
)
def test_fewer_attempts_bound_the_connection_retries(
    server_settings, reload_settings, free_port, sleeps, monkeypatch, attempts, waits, text
) -> None:
    settings = reload_settings(
        GOVRAG_EMBED_BASE_URL=_closed_url(free_port), GOVRAG_EMBED_MAX_ATTEMPTS=str(attempts)
    )
    client = build_embeddings(settings, sleep=sleeps)
    calls = _wrap_sdk(monkeypatch, client)
    with pytest.raises(EmbeddingNoAnswer) as excinfo:
        client.embed_documents(["one"])
    assert str(excinfo.value) == f"the model server does not answer {text}"
    assert sleeps.calls == waits
    assert len(calls) == attempts


# 8 to 10: refusals; one request, no wait


def test_a_404_stops_at_once_in_our_words(fake_server, client, sleeps) -> None:
    fake_server.fail_next("embeddings", [404])
    with pytest.raises(EmbeddingRefused) as excinfo:
        client.embed_documents(["Walrus passage one", "Walrus passage two"])
    message = str(excinfo.value)
    assert message == "the model server refused the request (HTTP 404)"
    assert "Walrus" not in message
    assert len(_requests(fake_server)) == 1
    assert sleeps.calls == []


REFUSED_KEYS = {
    "401": (401, "the model server refused the key (HTTP 401)"),
    "403": (403, "the model server refused the key (HTTP 403)"),
}


@pytest.mark.parametrize(("status", "text"), REFUSED_KEYS.values(), ids=REFUSED_KEYS)
def test_a_refused_key_is_named_in_our_words(
    fake_server, server_settings, sleeps, sentinel_key, status, text
) -> None:
    client = build_embeddings(server_settings, sleep=sleeps)
    fake_server.fail_next("embeddings", [status])
    with pytest.raises(EmbeddingRefused) as excinfo:
        client.embed_documents(["one"])
    error = excinfo.value
    assert str(error) == text
    assert sentinel_key not in str(error)
    assert sentinel_key not in repr(error)
    assert error.__cause__ is None
    assert error.__suppress_context__ is True
    assert len(_requests(fake_server)) == 1
    assert sleeps.calls == []


@pytest.mark.parametrize("status", [400, 422])
def test_another_refused_request_is_named_with_its_status(
    fake_server, client, sleeps, status: int
) -> None:
    fake_server.fail_next("embeddings", [status])
    with pytest.raises(EmbeddingRefused) as excinfo:
        client.embed_documents(["one"])
    assert str(excinfo.value) == f"the model server refused the request (HTTP {status})"
    assert len(_requests(fake_server)) == 1
    assert sleeps.calls == []


# 11: no SDK text and no SDK error leaves the client


def test_no_failure_passes_on_the_sdk_s_text_or_error(
    fake_server, server_settings, reload_settings, free_port, sleeps
) -> None:
    closed = reload_settings(GOVRAG_EMBED_BASE_URL=_closed_url(free_port))
    failures = {
        "six 500s": (server_settings, [500] * 6, EmbeddingServerError),
        "a closed port": (closed, [], EmbeddingNoAnswer),
        "a 404": (server_settings, [404], EmbeddingRefused),
        "a 401": (server_settings, [401], EmbeddingRefused),
        "a 403": (server_settings, [403], EmbeddingRefused),
        "a 400": (server_settings, [400], EmbeddingRefused),
        "a 422": (server_settings, [422], EmbeddingRefused),
    }
    problems = []
    for name, (settings, statuses, expected) in failures.items():
        fake_server.fail_next("embeddings", statuses)
        try:
            build_embeddings(settings, sleep=sleeps).embed_documents(["one"])
        except Exception as error:
            text = str(error)
            chained = error.__cause__ is not None or (
                error.__context__ is not None and not error.__suppress_context__
            )
            foreign = [part for part in FOREIGN_TEXTS if part in text]
            if type(error) is not expected or not isinstance(error, EmbeddingError):
                problems.append((name, type(error).__name__))
            elif chained or foreign:
                problems.append((name, f"chained={chained}", foreign))
        else:
            problems.append((name, "no error"))
    assert problems == []


# The session's ruling on M7, after the plan: no SDK error leaves the client, because its text can
# quote the server and the request. An error without a branch of its own is named by its class.


def _reply_not_readable() -> openai.APIResponseValidationError:
    response = httpx.Response(200, request=REQUEST)
    return openai.APIResponseValidationError(
        response, None, message="made-up failure: the reply does not fit the schema"
    )


def _odd_named_error() -> openai.OpenAIError:
    odd = type("Fehlerß", (openai.OpenAIError,), {})
    return odd("made-up failure under an odd class name")


OTHER_SDK_ERRORS = {
    "response-validation": (
        _reply_not_readable,
        "the request to the model server stopped with APIResponseValidationError",
    ),
    "api-error": (
        lambda: openai.APIError("made-up failure", REQUEST, body=None),
        "the request to the model server stopped with APIError",
    ),
    "openai-error": (
        lambda: openai.OpenAIError("made-up failure"),
        "the request to the model server stopped with OpenAIError",
    ),
    "odd-class-name": (
        _odd_named_error,
        "the request to the model server stopped with unlisted",
    ),
}


@pytest.mark.parametrize(("make", "text"), OTHER_SDK_ERRORS.values(), ids=OTHER_SDK_ERRORS)
def test_any_other_sdk_error_ends_as_an_embedding_error_named_by_its_class(
    server_settings, sleeps, monkeypatch, make, text: str
) -> None:
    client = build_embeddings(server_settings, sleep=sleeps)
    calls = _wrap_sdk(monkeypatch, client, [make()])
    with pytest.raises(EmbeddingError) as excinfo:
        client.embed_documents(["one"])
    error = excinfo.value
    assert type(error) is EmbeddingError
    assert str(error) == text
    assert [part for part in FOREIGN_TEXTS if part in str(error)] == []
    assert error.__cause__ is None
    assert error.__suppress_context__ is True
    assert len(calls) == 1
    assert sleeps.calls == []


# The session's ruling on M7 (rulings 7 and 8): a reply body that is not JSON, or not even UTF-8,
# must not leave the client as the decode error, which holds the whole body. A real server on
# 127.0.0.1 sends it, since the SDK decodes the body itself.

NOT_JSON_BODY = b"made-up failure: this body is not JSON"
NOT_UTF_8_BODY = b"\x80 made-up failure: these bytes are not UTF-8"
NOT_JSON = {"not-json": NOT_JSON_BODY, "empty": b"", "not-utf-8": NOT_UTF_8_BODY}


def _not_json_app(body: bytes) -> tuple[FastAPI, list[bytes]]:
    """Answers the embeddings route with HTTP 200, a JSON content type and ``body``."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    received: list[bytes] = []

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> Response:
        received.append(await request.body())
        return Response(content=body, status_code=200, media_type="application/json")

    return app, received


@pytest.mark.parametrize("body", NOT_JSON.values(), ids=NOT_JSON)
def test_a_reply_that_is_not_json_ends_as_an_embedding_error(
    server_settings, reload_settings, sleeps, body: bytes
) -> None:
    app, received = _not_json_app(body)
    with serve_in_thread(app) as url:
        settings = reload_settings(GOVRAG_EMBED_BASE_URL=f"{url}/v1")
        with pytest.raises(EmbeddingError) as excinfo:
            build_embeddings(settings, sleep=sleeps).embed_documents(["one"])
    error = excinfo.value
    assert type(error) is EmbeddingError
    assert str(error) == "the reply of the model server is not JSON"
    assert error.__cause__ is None
    assert error.__suppress_context__ is True
    # Not even kept as the context: the decode error holds the whole body (``doc``, ``object``).
    assert error.__context__ is None
    shown = "".join(traceback.format_exception(error))
    assert shown.count("Traceback (most recent call last)") == 1  # no chained error is shown
    assert "DecodeError" not in shown  # neither JSONDecodeError nor UnicodeDecodeError
    assert "made-up failure" not in shown
    assert len(received) == 1
    assert sleeps.calls == []


def _server_failure() -> openai.InternalServerError:
    response = httpx.Response(500, request=REQUEST)
    return openai.InternalServerError("made-up failure with HTTP 500", response=response, body=None)


# A failure retried earlier in the loop, and its wait, before a reply that is not JSON.
RETRIED_FIRST = {
    "busy": (_busy, 10),
    "server": (_server_failure, 10),
    "no-connection": (_no_connection, 1.0),
}


@pytest.mark.parametrize(("first", "wait"), RETRIED_FIRST.values(), ids=RETRIED_FIRST)
def test_a_reply_that_is_not_json_decides_over_a_failure_retried_before_it(
    server_settings, sleeps, monkeypatch, first, wait: float
) -> None:
    client = build_embeddings(server_settings, sleep=sleeps)
    not_json = json.JSONDecodeError("Expecting value", "made-up failure: not JSON", 0)
    calls = _wrap_sdk(monkeypatch, client, [first(), not_json])
    with pytest.raises(EmbeddingError) as excinfo:
        client.embed_documents(["one"])
    error = excinfo.value
    assert type(error) is EmbeddingError
    assert str(error) == "the reply of the model server is not JSON"
    assert error.__context__ is None
    assert len(calls) == 2
    assert sleeps.calls == [wait]


# 12: a reply without vectors


def _reply(**fields: object) -> SimpleNamespace:
    """A reply as the SDK hands it over, with only the given fields besides the model."""
    return SimpleNamespace(model="BAAI/bge-m3", **fields)


NO_VECTORS = {
    "data-missing": {},
    "data-none": {"data": None},
    "data-empty": {"data": []},
    "data-a-string": {"data": "not a list"},
}


@pytest.mark.parametrize("fields", NO_VECTORS.values(), ids=NO_VECTORS)
def test_a_reply_without_vectors_is_an_embedding_error(client, monkeypatch, fields) -> None:
    _wrap_sdk(monkeypatch, client, [_reply(**fields)])
    with pytest.raises(EmbeddingError) as excinfo:
        client.embed_documents(["one"])
    assert str(excinfo.value) == "the reply holds no vectors"


def test_an_item_without_index_or_vector_is_an_embedding_error(client, monkeypatch) -> None:
    without_index = SimpleNamespace(embedding=[0.5] * 1024)
    _wrap_sdk(monkeypatch, client, [_reply(data=[without_index])])
    with pytest.raises(EmbeddingError) as excinfo:
        client.embed_documents(["one"])
    assert str(excinfo.value) == "the reply's vectors carry no index"

    _wrap_sdk(monkeypatch, client, [_reply(data=[SimpleNamespace(index=0)])])
    with pytest.raises(EmbeddingDimensionError) as excinfo:
        client.embed_documents(["one"])
    assert str(excinfo.value) == "vector 0 has no list of numbers; expected 1024"


# The session's ruling on M7, after the plan: a value that is not a finite number is refused, by
# the project's rule for numbers read from a reply (a bool is not a number). The error names the
# item, never the value.

NOT_FINITE = {
    "a-string": "0.5",
    "none": None,
    "a-bool": True,
    "nan": math.nan,
    "infinity": math.inf,
    "minus-infinity": -math.inf,
    "an-int-beyond-a-float": 10**400,
}


@pytest.mark.parametrize("value", NOT_FINITE.values(), ids=NOT_FINITE)
def test_a_value_that_is_not_a_finite_number_is_refused(client, monkeypatch, value) -> None:
    vector = [0.5] * 1024
    vector[17] = value
    _wrap_sdk(monkeypatch, client, [_reply(data=[SimpleNamespace(index=0, embedding=vector)])])
    with pytest.raises(EmbeddingError) as excinfo:
        client.embed_documents(["one"])
    assert type(excinfo.value) is EmbeddingError
    assert str(excinfo.value) == "vector 0 holds a value that is not a finite number"


def test_whole_numbers_in_a_vector_are_read_as_floats(client, monkeypatch) -> None:
    # The refusal above leaves a number written without a decimal point alone.
    vector = [0] * 512 + [1] * 512
    _wrap_sdk(monkeypatch, client, [_reply(data=[SimpleNamespace(index=0, embedding=vector)])])
    (read,) = client.embed_documents(["one"])
    assert read == [0.0] * 512 + [1.0] * 512
    assert {type(value) for value in read} == {float}


# 13: three classes of their own


def test_the_three_new_failures_are_embedding_errors_of_their_own() -> None:
    new = (EmbeddingServerError, EmbeddingNoAnswer, EmbeddingRefused)
    every = (
        *new,
        EmbeddingInputTooLarge,
        EmbeddingRateLimited,
        EmbeddingDimensionError,
    )
    assert [cls.__name__ for cls in new if not issubclass(cls, EmbeddingError)] == []
    under_another = [
        (cls.__name__, other.__name__)
        for cls in new
        for other in every
        if other is not cls and issubclass(cls, other)
    ]
    assert under_another == []


# 14: the count of calls per reported pair (D4-29), beside the pass's record


def test_the_client_counts_the_calls_per_reported_pair(fake_server, client) -> None:
    assert isinstance(client.reported_calls, Counter)
    assert client.reported_calls == Counter()
    assert set(client.reported_calls) == client.reported
    for _ in range(3):
        client.embed_query("hello")
        assert set(client.reported_calls) == client.reported
    assert client.reported_calls == Counter({("BAAI/bge-m3", None): 3})
    assert sum(client.reported_calls.values()) == len(fake_server.embedding_replies) == 3

    fake_server.fail_next("embeddings", [401])
    with pytest.raises(EmbeddingRefused):
        client.embed_query("hello")
    assert client.reported_calls == Counter({("BAAI/bge-m3", None): 3})
    assert client.reported == {("BAAI/bge-m3", None)}
    assert set(client.reported_calls) == client.reported
