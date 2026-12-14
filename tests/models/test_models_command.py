"""``govrag models check`` (plan 02-05, Task 2): the console script in a new process each time.

Every request goes to the model server look-alike on 127.0.0.1 (tests/models/conftest.py).
"""

from __future__ import annotations

import re
import time

import pytest

from govrag.commands.models import CHAT_PROMPT, EMBED_TEXT

RECORDED_MODEL = "google/gemma-4-26b-a4b-it"  # the model that the recorded chat reply names
CHAT_MODEL = "govrag/gemma-4-26b-a4b-it:q4_k_m"  # the settings' default chat model
EMBED_MODEL = "govrag/bge-m3:q8_0"  # the settings' default embeddings model
NOT_IN_REPLY = "not in the reply"
CHAT_PATH = "/v1/chat/completions"
EMBED_PATH = "/v1/embeddings"


def _chat_line(model: str, *, provider: str, cost: str) -> re.Pattern[str]:
    return re.compile(
        rf"^chat: model {re.escape(model)} \| provider {provider} \| quantisation not in the "
        rf"reply \| latency \d+\.\d\d s \| tokens 1046 in, 35 out \| cost {cost}$"
    )


def _embed_line(model: str, *, provider: str, cost: str) -> re.Pattern[str]:
    return re.compile(
        rf"^embeddings: model {re.escape(model)} \| provider {provider} \| quantisation not in "
        rf"the reply \| latency \d+\.\d\d s \| vector size 1024 \| tokens \d+ \| cost {cost}$"
    )


# The look-alike replays a hosted server's reply: it names a provider and reports a cost.
CHAT_LINE = _chat_line(RECORDED_MODEL, provider="DeepInfra", cost=r"\$0\.00008512")
EMBED_LINE = _embed_line(EMBED_MODEL, provider="DeepInfra", cost=r"\$0\.\d{8}")
# A local model server names no provider and reports no cost.
LOCAL_CHAT_LINE = _chat_line(RECORDED_MODEL, provider=NOT_IN_REPLY, cost=NOT_IN_REPLY)
LOCAL_EMBED_LINE = _embed_line(EMBED_MODEL, provider=NOT_IN_REPLY, cost=NOT_IN_REPLY)
STAND_IN_CHAT_LINE = re.compile(
    r"^chat: model govrag-dummy \| provider not in the reply \| quantisation not in the reply \| "
    r"latency \d+\.\d\d s \| tokens \d+ in, \d+ out \| cost not in the reply$"
)
CHAT_COST = 0.00008512
CHAT_KEY = "chat-key-SENTINEL-0011"
EMBED_KEY = "embed-key-SENTINEL-0012"


@pytest.fixture
def check(run_govrag, sentinel_key):
    """Run ``govrag models check``; every run is searched for the sentinel key (test 21).

    A test that sets other keys passes them as ``secrets``, and they are searched for too.
    """

    def _check(env, *secrets: str):
        result = run_govrag(["models", "check"], env=env)
        output = result.stdout + result.stderr
        found = [
            name
            for name, value in (("key", sentinel_key), *(("secret", s) for s in secrets))
            if value in output
        ]
        assert found == []
        return result

    return _check


def _embed_cost(fake) -> float:
    (reply,) = fake.embedding_replies
    return reply["usage"]["cost"]


def _stdout_lines(result) -> list[str]:
    return result.stdout.splitlines()


def _stderr_lines(result) -> list[str]:
    return result.stderr.splitlines()


# --- 11 and 12: a run through the look-alike ---------------------------------------------------


def test_a_run_prints_two_lines(check, fake_server, server_env) -> None:
    started = time.monotonic()
    result = check(server_env)
    elapsed = time.monotonic() - started
    assert result.returncode == 0
    lines = _stdout_lines(result)
    # No closing line: the last line of the command is the embeddings line.
    assert len(lines) == 2
    assert CHAT_LINE.match(lines[0])
    assert EMBED_LINE.match(lines[1])
    assert result.stderr == ""
    assert elapsed < 30


def test_a_server_that_reports_no_provider_and_no_cost_is_shown_as_such(
    check, fake_server, server_env, otlp_recorder
) -> None:
    fake_server.reports_provider = False
    fake_server.reports_cost = False
    env = {**server_env, "GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    result = check(env)
    assert result.returncode == 0
    lines = _stdout_lines(result)
    assert len(lines) == 2
    assert LOCAL_CHAT_LINE.match(lines[0])
    assert LOCAL_EMBED_LINE.match(lines[1])
    assert result.stderr == ""
    calls = sorted(
        (r for r in otlp_recorder.log_records() if r["body"] == "model.call"),
        key=lambda r: r["step"],
    )
    assert [(r["step"], r.get("provider"), r.get("cost_usd"), r["outcome"]) for r in calls] == [
        ("chat", None, None, "ok"),
        ("embeddings", None, None, "ok"),
    ]


def test_the_run_sends_its_model_calls_to_lgtm_without_text(
    check, fake_server, server_env, otlp_recorder, sentinel_key
) -> None:
    # Phase 3, D3-05: one span and one event per model call, inside the command's span.
    env = {**server_env, "GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    result = check(env)
    assert result.returncode == 0
    assert result.stderr == ""
    records = otlp_recorder.log_records()
    calls = sorted((r for r in records if r["body"] == "model.call"), key=lambda r: r["step"])
    assert [(r["step"], r["model"], r["provider"], r["outcome"]) for r in calls] == [
        ("chat", RECORDED_MODEL, "DeepInfra", "ok"),
        # The name the reply reported (Fable verifier of Phase 3, minor 1): the look-alike is asked
        # for govrag/bge-m3:q8_0 and reports BAAI/bge-m3.
        ("embeddings", "BAAI/bge-m3", "DeepInfra", "ok"),
    ]
    assert calls[0]["cost_usd"] == pytest.approx(CHAT_COST)
    assert calls[1]["cost_usd"] == pytest.approx(_embed_cost(fake_server))
    assert all(r["duration_ms"] >= 0 for r in calls)
    (finished,) = [r for r in records if r["body"] == "command.finished"]
    assert (finished["command"], finished["outcome"]) == ("models.check", "ok")
    spans = otlp_recorder.spans()
    (command,) = [s for s in spans if s["name"] == "command"]
    model_calls = [s for s in spans if s["name"] == "model.call"]
    assert len(model_calls) == 2
    assert {s["trace_id"] for s in spans} == {command["trace_id"]}
    raw = otlp_recorder.raw()
    for text in (CHAT_PROMPT, EMBED_TEXT, sentinel_key):
        assert text.encode() not in raw


def _stand_in_env(base_env, chat_url: str, embed_url: str, recorder) -> dict[str, str]:
    return base_env | {
        "GOVRAG_PROFILE": "test",
        "GOVRAG_CHAT_BACKEND": "stand-in",
        "GOVRAG_EMBED_BACKEND": "stand-in",
        "GOVRAG_CHAT_BASE_URL": chat_url,
        "GOVRAG_EMBED_BASE_URL": embed_url,
        "GOVRAG_TELEMETRY": "on",
        "GOVRAG_OTEL_ENDPOINT": recorder.url,
    }


def _model_calls(recorder) -> list[tuple[object, ...]]:
    calls = sorted(
        (r for r in recorder.log_records() if r["body"] == "model.call"), key=lambda r: r["step"]
    )
    spans = sorted(
        (s for s in recorder.spans() if s["name"] == "model.call"), key=lambda s: s["step"]
    )
    assert [s["model"] for s in spans] == [r["model"] for r in calls]
    return [(r["step"], r["model"], r.get("provider"), r["outcome"]) for r in calls]


def test_a_stand_in_call_is_recorded_under_the_stand_in_s_name(
    check, base_env, stand_in_url, otlp_recorder
) -> None:
    # Verifier, major 2: a stand-in reply never counts as a call of the configured real model.
    url = f"{stand_in_url}/v1"
    result = check(_stand_in_env(base_env, url, url, otlp_recorder))
    assert result.returncode == 0
    assert _model_calls(otlp_recorder) == [
        ("chat", "govrag-dummy", None, "ok"),
        ("embeddings", "govrag-dummy", None, "ok"),
    ]


def test_a_stand_in_reached_as_openai_compatible_is_recorded_under_its_own_name(
    check, base_env, stand_in_url, otlp_recorder
) -> None:
    # Fable verifier of Phase 3, minor 1: the record names the model that answered, whatever
    # the back-end setting says. In the test profile the reply guard lets a stand-in through.
    url = f"{stand_in_url}/v1"
    env = _stand_in_env(base_env, url, url, otlp_recorder) | {
        "GOVRAG_CHAT_BACKEND": "openai-compatible",
        "GOVRAG_EMBED_BACKEND": "openai-compatible",
    }
    result = check(env)
    assert result.returncode == 0, result.stderr
    assert _model_calls(otlp_recorder) == [
        ("chat", "govrag-dummy", None, "ok"),
        ("embeddings", "govrag-dummy", None, "ok"),
    ]


def test_a_reply_that_names_a_model_file_is_printed_and_recorded_as_the_configured_model(
    check, fake_server, server_env, otlp_recorder
) -> None:
    # A local model server reports the path of its model file as the model, and that is a home
    # path. Built from parts, so that no home path stands in this file.
    model_file = "/".join(["", "Users", "reviewer", ".docker", "models", "0f3a", "m.gguf"])
    fake_server.chat_reply["model"] = model_file
    fake_server.embed_model = model_file
    env = {**server_env, "GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    result = check(env)
    assert result.returncode == 0, result.stderr
    assert _model_calls(otlp_recorder) == [
        ("chat", CHAT_MODEL, "DeepInfra", "ok"),
        ("embeddings", EMBED_MODEL, "DeepInfra", "ok"),
    ]
    assert _chat_line(CHAT_MODEL, provider="DeepInfra", cost=r"\$0\.00008512").match(
        _stdout_lines(result)[0]
    )
    assert model_file not in result.stdout + result.stderr
    assert model_file.encode() not in otlp_recorder.raw()


def test_an_odd_error_name_is_recorded_as_unlisted(otel_memory) -> None:
    # Fable verifier of Phase 3, minor 4.
    from govrag.commands.models import _record_call
    from govrag.telemetry import UNLISTED

    odd = type("Fehlerß", (Exception,), {})
    with otel_memory.telemetry.span("model.call") as call:
        _record_call(otel_memory.telemetry, call, "chat", "a-model", 1.0, error=odd())
    (record,) = [r for r in otel_memory.finished_logs() if r.body == "model.call"]
    assert record.attributes["error_type"] == UNLISTED


def test_a_failed_stand_in_call_is_recorded_under_the_stand_in_s_name(
    check, base_env, free_port, otlp_recorder
) -> None:
    url = f"http://127.0.0.1:{free_port()}/v1"  # nothing listens there
    # D4-30: one request, so the command does not wait the 1 s and 2 s of the connection retries.
    env = _stand_in_env(base_env, url, url, otlp_recorder) | {"GOVRAG_EMBED_MAX_ATTEMPTS": "1"}
    result = check(env)
    assert result.returncode == 1
    assert _model_calls(otlp_recorder) == [
        ("chat", "govrag-dummy", None, "failed"),
        ("embeddings", "govrag-dummy", None, "failed"),
    ]


def test_a_refused_chat_is_a_failed_model_call(
    check, fake_server, server_env, otlp_recorder
) -> None:
    fake_server.fail_next("chat", [401])
    env = {**server_env, "GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    result = check(env)
    assert result.returncode == 1
    records = otlp_recorder.log_records()
    (chat,) = [r for r in records if r["body"] == "model.call" and r["step"] == "chat"]
    assert (chat["outcome"], chat["error_type"], chat["severity"]) == (
        "failed",
        "OpenAIAuthenticationError",  # langchain-openai's subclass of openai.AuthenticationError
        "ERROR",
    )
    (finished,) = [r for r in records if r["body"] == "command.finished"]
    assert finished["outcome"] == "failed"


def test_the_run_sends_exactly_these_requests(check, fake_server, server_env) -> None:
    assert check(server_env).returncode == 0
    (chat,) = fake_server.requests_to(CHAT_PATH)
    assert chat["body"]["max_tokens"] == 32
    assert chat["body"]["seed"] == 42
    # Nothing that only a hosted service understands, and no reasoning effort unless it is set.
    assert "provider" not in chat["body"]
    assert "reasoning_effort" not in chat["body"]
    (embed,) = fake_server.requests_to(EMBED_PATH)
    assert embed["body"]["input"] == ["GovRAG embedding check."]
    assert sorted(request["path"] for request in fake_server.requests) == [CHAT_PATH, EMBED_PATH]


# --- the keys: bearer tokens, never printed ------------------------------------------------------


def test_the_keys_travel_as_the_bearer_token_and_are_never_printed(
    check, fake_server, server_env
) -> None:
    env = server_env | {"GOVRAG_CHAT_API_KEY": CHAT_KEY, "GOVRAG_EMBED_API_KEY": EMBED_KEY}
    result = check(env, CHAT_KEY, EMBED_KEY)
    assert result.returncode == 0
    (chat,) = fake_server.requests_to(CHAT_PATH)
    (embed,) = fake_server.requests_to(EMBED_PATH)
    assert chat["headers"]["authorization"] == f"Bearer {CHAT_KEY}"
    assert embed["headers"]["authorization"] == f"Bearer {EMBED_KEY}"


def test_without_a_key_the_bearer_token_is_not_needed(check, fake_server, server_env) -> None:
    env = {name: value for name, value in server_env.items() if not name.endswith("_API_KEY")}
    result = check(env)
    assert result.returncode == 0
    sent = [request["headers"]["authorization"] for request in fake_server.requests]
    assert sent == ["Bearer not-needed"] * 2


@pytest.mark.parametrize("name", ["GOVRAG_CHAT_API_KEY", "GOVRAG_EMBED_API_KEY"])
def test_a_key_that_is_still_encrypted_means_no_request(
    check, fake_server, server_env, name: str
) -> None:
    result = check(server_env | {name: "encrypted:made-up-ciphertext"}, "made-up-ciphertext")
    assert result.returncode == 1
    assert result.stderr == (
        f"error: {name} is still encrypted: run the command through dotenvx "
        "(dotenvx run -q -f .env -- …)\n"
    )
    assert result.stdout == ""
    assert fake_server.requests == []


# --- 13 to 18: the variants ----------------------------------------------------------------------


def test_a_failed_embedding_is_one_error_line_and_the_chat_line_stays(
    check, fake_server, server_env
) -> None:
    fake_server.fail_next("embeddings", [404])
    result = check(server_env)
    assert result.returncode == 1
    lines = _stdout_lines(result)
    assert len(lines) == 1
    assert CHAT_LINE.match(lines[0])
    assert _stderr_lines(result) == [
        "error: embeddings: the model server refused the request (HTTP 404)"
    ]


def test_a_refused_embeddings_key_is_one_line_in_the_client_s_words(
    check, fake_server, server_env, otlp_recorder
) -> None:
    # M7, D4-18: the embeddings client words the failure itself; no SDK error leaves it, so the
    # record names GovRAG's class and the command prints the client's text.
    fake_server.fail_next("embeddings", [401])
    env = {**server_env, "GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    result = check(env)
    assert result.returncode == 1
    assert _stderr_lines(result) == [
        "error: embeddings: the model server refused the key (HTTP 401)"
    ]
    records = otlp_recorder.log_records()
    (call,) = [r for r in records if r["body"] == "model.call" and r["step"] == "embeddings"]
    assert (call["outcome"], call["error_type"]) == ("failed", "EmbeddingRefused")


def test_a_refused_chat_still_runs_the_embeddings(check, fake_server, server_env) -> None:
    fake_server.fail_next("chat", [401])
    result = check(server_env)
    assert result.returncode == 1
    assert "error: chat: the model server refused the key (HTTP 401)" in _stderr_lines(result)
    assert len(fake_server.requests_to(EMBED_PATH)) == 1
    assert _stdout_lines(result) and EMBED_LINE.match(_stdout_lines(result)[0])


def test_no_output_holds_a_key_when_both_calls_fail(check, fake_server, server_env) -> None:
    fake_server.fail_next("chat", [401])
    fake_server.fail_next("embeddings", [401])
    result = check(server_env)  # the fixture searches the output for the key
    assert result.returncode == 1
    assert result.stdout == ""
    assert _stderr_lines(result) == [
        "error: chat: the model server refused the key (HTTP 401)",
        "error: embeddings: the model server refused the key (HTTP 401)",
    ]


# --- 19 and 20: the stand-in models -------------------------------------------------------------


def test_the_stand_ins_need_no_key(check, base_env, stand_in_url) -> None:
    env = base_env | {
        "GOVRAG_PROFILE": "test",
        "GOVRAG_CHAT_BACKEND": "stand-in",
        "GOVRAG_EMBED_BACKEND": "stand-in",
        "GOVRAG_CHAT_BASE_URL": f"{stand_in_url}/v1",
        "GOVRAG_EMBED_BASE_URL": f"{stand_in_url}/v1",
    }
    assert "GOVRAG_CHAT_API_KEY" not in env and "GOVRAG_EMBED_API_KEY" not in env
    result = check(env)
    assert result.returncode == 0
    lines = _stdout_lines(result)
    assert len(lines) == 2
    assert STAND_IN_CHAT_LINE.match(lines[0])
    assert "vector size 1024" in lines[1]
    assert result.stderr == ""


def test_a_stand_in_outside_the_test_profile_stops(check, base_env, stand_in_url) -> None:
    env = base_env | {
        "GOVRAG_PROFILE": "dev",
        "GOVRAG_CHAT_BACKEND": "openai-compatible",
        "GOVRAG_EMBED_BACKEND": "openai-compatible",
        "GOVRAG_CHAT_BASE_URL": f"{stand_in_url}/v1",
        "GOVRAG_EMBED_BASE_URL": f"{stand_in_url}/v1",
    }
    result = check(env)
    assert result.returncode == 1
    assert (
        "error: chat: the model endpoint identifies itself as a stand-in; a run outside the test "
        "profile stops here"
    ) in _stderr_lines(result)
    assert result.stdout == ""


def test_the_command_has_help(run_govrag) -> None:
    result = run_govrag(["models", "check", "--help"])
    assert result.returncode == 0
    assert "usage: govrag models check" in result.stdout
