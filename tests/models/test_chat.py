"""The chat client and the cost meter, against the model server look-alike (plan 02-04, Task 1).

Tests 1 to 3 use only the stock ``ChatOpenAI``: they show where the cost, the id and the
provider of a recorded reply come out. The recorded reply is one that a hosted server sent, so it
names a provider and reports a cost; a local model server does neither. Re-run them alone with
``-k stock``.
"""

from __future__ import annotations

import logging
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

import openai
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_openai import ChatOpenAI

from govrag.config import ConfigError
from govrag.guard import StandInError
from govrag.llm.chat import GovragChatOpenAI, build_chat_model, chat_extra_body
from govrag.llm.cost import CostMeter

MODEL = "google/gemma-4-26b-a4b-it"  # the model that the recorded reply names
COST = 0.00008512
CHAT_PATH = "/v1/chat/completions"


class _Recorder(BaseCallbackHandler):
    def __init__(self) -> None:
        self.results: list[LLMResult] = []

    def on_llm_end(self, response: LLMResult, **kwargs: object) -> None:
        self.results.append(response)


def _stock(base_url: str, **extra: object) -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL, base_url=base_url, api_key="k", use_responses_api=False, max_retries=0, **extra
    )


def _chat_bodies(fake) -> list[dict]:
    return [request["body"] for request in fake.requests_to(CHAT_PATH)]


# --- 1 to 3: the stock client and the recorded reply ----------------------------------------


def test_stock_client_puts_the_cost_into_the_reply_metadata(fake_server) -> None:
    message = _stock(fake_server.base_url).invoke("hello")
    assert message.response_metadata["token_usage"]["cost"] == pytest.approx(COST)
    assert message.response_metadata["id"] == fake_server.chat_reply["id"]
    assert message.response_metadata["id"].startswith("gen-")
    assert message.response_metadata["model_name"] == MODEL
    assert message.usage_metadata["input_tokens"] == 1046
    assert message.usage_metadata["output_tokens"] == 35


def test_stock_client_hands_the_cost_to_the_callback(fake_server) -> None:
    recorder = _Recorder()
    _stock(fake_server.base_url, callbacks=[recorder]).invoke("hello")
    (result,) = recorder.results
    assert isinstance(result, LLMResult)
    assert result.llm_output["token_usage"]["cost"] == pytest.approx(COST)
    assert result.llm_output["id"] == fake_server.chat_reply["id"]


def test_stock_client_drops_the_provider(fake_server) -> None:
    assert fake_server.chat_reply["provider"] == "DeepInfra"
    message = _stock(fake_server.base_url).invoke("hello")
    assert "provider" not in message.response_metadata


# --- 4 to 9: the builder, its request and its key ---------------------------------------------


def test_the_builder_keeps_the_provider(fake_server, server_settings) -> None:
    model = build_chat_model(server_settings)
    assert isinstance(model, GovragChatOpenAI)
    assert isinstance(model, ChatOpenAI)
    message = model.invoke("hello")
    assert message.response_metadata["provider"] == "DeepInfra"
    assert message.response_metadata["token_usage"]["cost"] == pytest.approx(COST)


def test_a_server_that_reports_no_provider_and_no_cost_is_accepted(
    fake_server, server_settings
) -> None:
    # A local model server names no provider and reports no cost: the call works, no provider is
    # kept, and the meter counts the call apart and adds nothing (D2-06).
    fake_server.reports_provider = False
    fake_server.reports_cost = False
    meter = CostMeter()
    message = build_chat_model(server_settings, meter=meter).invoke("hello")
    assert message.content
    assert "provider" not in message.response_metadata
    assert "cost" not in message.response_metadata["token_usage"]
    assert (meter.calls, meter.calls_without_cost, meter.total_cost) == (1, 1, 0)


def test_the_request_carries_the_model_the_cap_and_the_key(
    fake_server, server_settings, sentinel_key
) -> None:
    build_chat_model(server_settings).invoke("hello")
    (request,) = fake_server.requests
    assert request["path"] == CHAT_PATH
    body = request["body"]
    assert body["model"] == server_settings.chat_model
    assert body["max_tokens"] == 1024
    assert "max_completion_tokens" not in body
    assert body["temperature"] == 0
    assert body.get("stream") in (None, False)
    extras = ("provider", "reasoning", "usage", "reasoning_effort")
    assert [name for name in extras if name in body] == []
    assert request["headers"]["authorization"] == f"Bearer {sentinel_key}"


def test_the_request_carries_the_seed_beside_the_cap(fake_server, server_settings) -> None:
    # D5-07: every chat request carries the seed of GOVRAG_CHAT_SEED, 42 by default.
    build_chat_model(server_settings).invoke("hello")
    (body,) = _chat_bodies(fake_server)
    assert body["seed"] == 42
    assert (body["max_tokens"], body["temperature"]) == (1024, 0)


def test_the_seed_comes_from_its_setting_and_minus_1_sends_none(
    fake_server, server_settings, reload_settings
) -> None:
    build_chat_model(reload_settings(GOVRAG_CHAT_SEED="7")).invoke("hello")
    build_chat_model(reload_settings(GOVRAG_CHAT_SEED="-1")).invoke("hello")
    seven, without = _chat_bodies(fake_server)
    assert seven["seed"] == 7
    assert "seed" not in without
    assert (without["max_tokens"], without["temperature"]) == (1024, 0)


def test_a_smaller_cap_is_sent(fake_server, server_settings) -> None:
    build_chat_model(server_settings, max_tokens=32).invoke("hello")
    assert [body["max_tokens"] for body in _chat_bodies(fake_server)] == [32]


def test_the_cap_can_travel_as_max_completion_tokens(
    fake_server, server_settings, reload_settings
) -> None:
    settings = reload_settings(GOVRAG_CHAT_MAX_TOKENS_FIELD="max_completion_tokens")
    build_chat_model(settings).invoke("hello")
    (body,) = _chat_bodies(fake_server)
    assert body["max_completion_tokens"] == 1024
    assert "max_tokens" not in body


def test_without_a_key_the_bearer_token_is_not_needed(
    fake_server, server_settings, reload_settings, sentinel_key
) -> None:
    settings = reload_settings(GOVRAG_CHAT_API_KEY="")  # an empty value is an unset one
    build_chat_model(settings).invoke("hello")
    (request,) = fake_server.requests
    assert request["headers"]["authorization"] == "Bearer not-needed"
    assert [name for name, value in request["headers"].items() if sentinel_key in value] == []


def test_the_chat_client_sends_its_own_key_and_not_the_embeddings_key(
    fake_server, server_settings, reload_settings
) -> None:
    settings = reload_settings(
        GOVRAG_CHAT_API_KEY="chat-key-SENTINEL-0002", GOVRAG_EMBED_API_KEY="embed-key-SENTINEL-0003"
    )
    build_chat_model(settings).invoke("hello")
    (request,) = fake_server.requests
    assert request["headers"]["authorization"] == "Bearer chat-key-SENTINEL-0002"


def test_a_reasoning_effort_goes_into_the_request(
    fake_server, server_settings, reload_settings
) -> None:
    # A local server that thinks unless it is told not to gets the effort as a plain field of the
    # body, beside the seed and the cap.
    settings = reload_settings(GOVRAG_CHAT_REASONING_EFFORT="none")
    build_chat_model(settings).invoke("hello")
    (body,) = _chat_bodies(fake_server)
    assert body["reasoning_effort"] == "none"
    assert (body["seed"], body["max_tokens"], body["temperature"]) == (42, 1024, 0)
    assert [name for name in ("provider", "reasoning", "usage") if name in body] == []


def test_without_the_setting_no_request_carries_a_reasoning_effort(
    fake_server, server_settings
) -> None:
    build_chat_model(server_settings).invoke("hello")
    assert ["reasoning_effort" in body for body in _chat_bodies(fake_server)] == [False]


def test_the_extra_body(server_settings, reload_settings) -> None:
    assert chat_extra_body(server_settings) == {"max_tokens": 1024}
    assert chat_extra_body(server_settings, max_tokens=7) == {"max_tokens": 7}
    thinking_off = reload_settings(GOVRAG_CHAT_REASONING_EFFORT="none")
    assert chat_extra_body(thinking_off) == {"reasoning_effort": "none", "max_tokens": 1024}
    switched = reload_settings(GOVRAG_CHAT_MAX_TOKENS_FIELD="max_completion_tokens")
    assert chat_extra_body(switched) == {"reasoning_effort": "none"}
    # The stand-in models get no reasoning effort, whatever the setting says.
    stand_in = reload_settings(GOVRAG_CHAT_BACKEND="stand-in")
    assert chat_extra_body(stand_in) == {}


def test_the_key_is_in_no_repr_no_error_and_no_log(
    fake_server, server_settings, sentinel_key, caplog
) -> None:
    caplog.set_level(logging.DEBUG)
    model = build_chat_model(server_settings)
    shown = [repr(model), str(model)]
    model.invoke("hello")
    for status in (401, 403, 400):
        fake_server.fail_next("chat", [status])
        with pytest.raises(openai.APIStatusError) as excinfo:
            model.invoke("hello")
        error = excinfo.value
        shown += [str(error), repr(error), "".join(traceback.format_exception(error))]
    assert [text for text in shown if sentinel_key in text] == []
    assert caplog.records  # the SDK's debug lines were captured, so the check below reads something
    assert sentinel_key not in caplog.text


# --- 10 to 12: the meter ---------------------------------------------------------------------


def test_the_meter_counts_a_call_and_its_cost(fake_server, server_settings) -> None:
    meter = CostMeter()
    build_chat_model(server_settings, meter=meter).invoke("hello")
    assert meter.calls == 1
    assert meter.total_cost == pytest.approx(COST)
    assert meter.calls_without_cost == 0


def test_a_reply_without_cost_is_counted_apart(fake_server, server_settings) -> None:
    fake_server.reports_cost = False
    meter = CostMeter()
    build_chat_model(server_settings, meter=meter).invoke("hello")
    assert meter.calls == 1
    assert meter.calls_without_cost == 1
    assert meter.total_cost == 0


def test_the_meter_adds_up_across_calls_and_threads(fake_server, server_settings) -> None:
    meter = CostMeter()
    model = build_chat_model(server_settings, meter=meter)
    model.invoke("hello")
    model.invoke("hello")
    assert meter.total_cost == pytest.approx(0.00017024)

    threaded = CostMeter()
    threaded_model = build_chat_model(server_settings, meter=threaded)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: [threaded_model.invoke("hi") for _ in range(10)], range(2)))
    assert threaded.calls == 20
    assert threaded.total_cost == pytest.approx(20 * COST)

    busy = CostMeter()
    workers = [
        threading.Thread(target=lambda: [busy.add(cost=0.5) for _ in range(20_000)])
        for _ in range(2)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert busy.calls == 40_000
    assert busy.total_cost == pytest.approx(20_000.0)


# --- 13 and 14: the stand-in check -------------------------------------------------------------


def test_a_stand_in_reply_stops_a_dev_run(stand_in_url, reload_settings) -> None:
    settings = reload_settings(
        GOVRAG_PROFILE="dev",
        GOVRAG_CHAT_BACKEND="openai-compatible",
        GOVRAG_CHAT_BASE_URL=f"{stand_in_url}/v1",
    )
    with pytest.raises(StandInError):
        build_chat_model(settings).invoke("hello")


def test_the_stand_in_answers_in_the_test_profile(stand_in_url, reload_settings) -> None:
    settings = reload_settings(
        GOVRAG_PROFILE="test",
        GOVRAG_CHAT_BACKEND="stand-in",
        GOVRAG_CHAT_BASE_URL=f"{stand_in_url}/v1",
    )
    meter = CostMeter()
    message = build_chat_model(settings, meter=meter).invoke("hello")
    assert message.content.startswith("Stand-in reply (govrag-dummy)")
    assert meter.calls == 1
    assert meter.calls_without_cost == 1


# --- 15 to 17: the fences ----------------------------------------------------------------------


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
        build_chat_model(server_settings)


@pytest.mark.parametrize("name", ["OPENAI_ORG_ID", "OPENAI_ORGANIZATION", "OPENAI_PROJECT_ID"])
def test_a_foreign_openai_id_is_refused(server_settings, monkeypatch, name) -> None:
    monkeypatch.setenv(name, "org-madeup-value-77")
    with pytest.raises(ConfigError) as excinfo:
        build_chat_model(server_settings)
    assert name in str(excinfo.value)
    assert "org-madeup-value-77" not in str(excinfo.value)


def test_the_openai_key_and_url_of_the_shell_are_not_used(
    fake_server, server_settings, reload_settings, monkeypatch, sentinel_key
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-madeup-shell-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:9/v1")
    build_chat_model(server_settings).invoke("hello")
    build_chat_model(reload_settings(GOVRAG_CHAT_API_KEY="")).invoke("hello")
    with_key, without_key = fake_server.requests
    assert with_key["headers"]["authorization"] == f"Bearer {sentinel_key}"
    assert without_key["headers"]["authorization"] == "Bearer not-needed"


def look_up(query: str) -> str:
    """Look a passage up."""
    return query


def test_no_request_goes_to_the_responses_api(fake_server, server_settings) -> None:
    model = build_chat_model(server_settings)
    model.invoke("hello")
    model.bind_tools([look_up]).invoke("hello")
    paths = [request["path"] for request in fake_server.requests]
    assert paths == [CHAT_PATH, CHAT_PATH]
    assert [path for path in paths if path.endswith("/responses")] == []
    assert _chat_bodies(fake_server)[1]["tools"][0]["function"]["name"] == "look_up"


def test_a_request_with_tools_carries_the_model_and_the_cap(fake_server, server_settings) -> None:
    # Phase 2 verifier, note 4: the agent's tool calls go to the same server with the same cap.
    build_chat_model(server_settings).bind_tools([look_up]).invoke("hello")
    (body,) = _chat_bodies(fake_server)
    assert body["tools"][0]["function"]["name"] == "look_up"
    assert (body["model"], body["max_tokens"]) == (server_settings.chat_model, 1024)


def test_a_request_with_tools_carries_the_seed(fake_server, server_settings) -> None:
    # The tool call keeps working with the seed (D5-07).
    message = build_chat_model(server_settings).bind_tools([look_up]).invoke("hello")
    (body,) = _chat_bodies(fake_server)
    assert body["seed"] == 42
    assert body["tools"][0]["function"]["name"] == "look_up"
    assert message.response_metadata["provider"] == "DeepInfra"


# --- 18 and 19: errors and retries -------------------------------------------------------------


def test_a_busy_server_is_retried_with_the_same_request(fake_server, server_settings) -> None:
    fake_server.fail_next("chat", [429, 429])
    message = build_chat_model(server_settings).invoke("hello")
    assert message.response_metadata["token_usage"]["cost"] == pytest.approx(COST)
    bodies = _chat_bodies(fake_server)
    assert len(bodies) == 3
    assert bodies[0] == bodies[1] == bodies[2]


def test_a_refused_key_does_not_show_the_key(fake_server, server_settings, sentinel_key) -> None:
    fake_server.fail_next("chat", [401])
    with pytest.raises(openai.AuthenticationError) as excinfo:
        build_chat_model(server_settings).invoke("hello")
    assert sentinel_key not in str(excinfo.value)
    assert sentinel_key not in repr(excinfo.value)


# --- 20: the repeats ---------------------------------------------------------------------------


def test_the_clients_repeats_come_from_the_setting(server_settings, reload_settings) -> None:
    # D6.1-20: the package sets 0, so that a repeat does not queue the same work again.
    assert build_chat_model(server_settings).max_retries == 2
    assert build_chat_model(reload_settings(GOVRAG_CHAT_MAX_RETRIES="0")).max_retries == 0
