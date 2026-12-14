"""The stand-in models on 127.0.0.1 and ``govrag dummy serve`` (plan 02-02, Task 2)."""

from __future__ import annotations

import base64
import json
import math
import signal
import socket
import struct
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import openai
import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

from govrag.config import load_settings
from govrag.guard import carries_stand_in_marker
from govrag.llm.calls import (
    CallBudget,
    ChatTransport,
    ModelUnavailable,
    ShortCalls,
    json_schema_format,
    recorded_model,
    schema_problem,
)
from govrag.llm.cost import CostMeter

REFUSAL = "error: the stand-in models are for tests only: set GOVRAG_PROFILE=test\n"
LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look something up.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "k": {"type": "integer"}},
            "required": ["query"],
        },
    },
}
COUNT = {
    "type": "function",
    "function": {
        "name": "count",
        "description": "Count something.",
        "parameters": {
            "type": "object",
            "properties": {
                "unit": {"type": "string", "enum": ["pages", "words"]},
                "n": {"type": "integer"},
                "exact": {"type": "boolean"},
            },
            "required": ["unit", "n", "exact"],
        },
    },
}


@pytest.fixture(scope="module")
def stand_in_url() -> Iterator[str]:
    from govrag.dummy import create_app
    from govrag.net import serve_in_thread

    with serve_in_thread(create_app()) as url:
        yield url


@pytest.fixture
def client(stand_in_url: str) -> openai.OpenAI:
    return openai.OpenAI(base_url=f"{stand_in_url}/v1", api_key="test", max_retries=0)


@pytest.fixture
def chat_model(stand_in_url: str) -> ChatOpenAI:
    return ChatOpenAI(
        model="any-name",
        base_url=f"{stand_in_url}/v1",
        api_key="test",
        use_responses_api=False,
        max_retries=0,
    )


def _ask(client: openai.OpenAI, text: str, **kwargs: object):
    return client.chat.completions.create(
        model="any-name", messages=[{"role": "user", "content": text}], **kwargs
    )


# --- chat ----------------------------------------------------------------------------------------


def test_a_chat_reply_carries_the_marker_and_no_cost(client: openai.OpenAI) -> None:
    reply = _ask(client, "hello")
    assert reply.model == "govrag-dummy"
    assert reply.system_fingerprint == "dummy-llm"
    assert reply.choices[0].finish_reason == "stop"
    assert reply.choices[0].message.content.startswith("Stand-in reply (govrag-dummy)")
    usage = reply.usage.model_dump()
    assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert "cost" not in usage


def test_chat_replies_are_deterministic(client: openai.OpenAI) -> None:
    first, second, other = _ask(client, "hello"), _ask(client, "hello"), _ask(client, "bye")
    assert (first.id, first.choices[0].message.content) == (
        second.id,
        second.choices[0].message.content,
    )
    assert other.choices[0].message.content != first.choices[0].message.content


def test_chat_open_ai_reads_the_marker(chat_model: ChatOpenAI) -> None:
    message = chat_model.invoke("hello")
    assert message.response_metadata["model_name"] == "govrag-dummy"
    assert message.response_metadata["system_fingerprint"] == "dummy-llm"


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_the_cap_is_accepted_in_both_spellings(client: openai.OpenAI, field: str) -> None:
    assert _ask(client, "hello", **{field: 16}).model == "govrag-dummy"


def test_unknown_request_fields_are_accepted(client: openai.OpenAI) -> None:
    extra = {
        "provider": {"order": ["deepinfra"]},
        "reasoning": {"enabled": False},
        "usage": {"include": True},
    }
    assert _ask(client, "hello", extra_body=extra).model == "govrag-dummy"


def test_a_bound_tool_is_called(chat_model: ChatOpenAI) -> None:
    message = chat_model.bind_tools([LOOKUP]).invoke("find it")
    assert len(message.tool_calls) == 1
    call = message.tool_calls[0]
    assert (call["name"], call["args"]) == ("lookup", {"query": "dummy"})
    assert call["id"].startswith("call_dummy_")


def test_after_a_tool_result_the_reply_is_text(chat_model: ChatOpenAI) -> None:
    bound = chat_model.bind_tools([LOOKUP])
    first = bound.invoke("find it")
    result = ToolMessage(content="found", tool_call_id=first.tool_calls[0]["id"])
    second = bound.invoke([HumanMessage("find it"), first, result])
    assert second.tool_calls == []
    assert second.content.startswith("Stand-in reply (govrag-dummy)")


def test_tool_choice_none_gives_text(chat_model: ChatOpenAI) -> None:
    message = chat_model.bind_tools([LOOKUP], tool_choice="none").invoke("find it")
    assert message.tool_calls == []
    assert message.content.startswith("Stand-in reply (govrag-dummy)")


def test_tool_choice_naming_the_second_tool_calls_it(chat_model: ChatOpenAI) -> None:
    message = chat_model.bind_tools([LOOKUP, COUNT], tool_choice="count").invoke("count it")
    assert [(c["name"], c["args"]) for c in message.tool_calls] == [
        ("count", {"unit": "pages", "n": 0, "exact": False})
    ]


def test_streaming_is_refused(client: openai.OpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as excinfo:
        _ask(client, "hello", stream=True)
    assert "the stand-in does not stream" in str(excinfo.value)


# --- JSON-schema replies (plan 05-02, Task 3; D5-23) ---------------------------------------------

SENTINEL = "SENTINEL-request-text-0023"
ENUM_STRING_INTEGER = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["simple", "several_parts"]},
        "case": {"type": "string"},
        "count": {"type": "integer"},
    },
    "required": ["kind", "case", "count"],
    "additionalProperties": False,
}
INTEGER_ARRAY = {
    "type": "object",
    "properties": {
        "keep": {"type": "array", "items": {"type": "integer"}},
        "reason": {"type": "string", "maxLength": 80},
    },
    "required": ["keep", "reason"],
    "additionalProperties": False,
}
OBJECT_ARRAY = {
    "type": "object",
    "properties": {
        "case": {"type": "string"},
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["retrieve", "lookup_department"]},
                    "query": {"type": "string"},
                },
                "required": ["op", "query"],
                "additionalProperties": False,
            },
        },
        "reason": {"type": "string", "maxLength": 80},
    },
    "required": ["case", "tasks", "reason"],
    "additionalProperties": False,
}
NESTED = {
    "type": "object",
    "properties": {
        "outer": {
            "type": "object",
            "properties": {
                "inner": {"type": "string", "enum": ["a", "b"]},
                "flag": {"type": "boolean"},
            },
            "required": ["inner", "flag"],
            "additionalProperties": False,
        },
    },
    "required": ["outer"],
    "additionalProperties": False,
}
SCHEMAS = {
    "enum, string and integer": ENUM_STRING_INTEGER,
    "array of integers": INTEGER_ARRAY,
    "array of objects": OBJECT_ARRAY,
    "object in an object": NESTED,
}


def _format(schema: object, name: str = "x") -> dict:
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}


def _content(reply) -> object:
    return json.loads(reply.choices[0].message.content)


@pytest.mark.parametrize("schema", SCHEMAS.values(), ids=SCHEMAS.keys())
def test_a_json_schema_request_gets_one_object_that_the_schema_accepts(
    client: openai.OpenAI, schema: dict
) -> None:
    value = _content(_ask(client, "hello", response_format=_format(schema)))
    assert isinstance(value, dict)
    assert schema_problem(value, schema) is None


def test_the_object_is_built_by_fixed_rules(client: openai.OpenAI) -> None:
    schema = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["first", "second"]},
            "text": {"type": "string"},
            "short": {"type": "string", "maxLength": 3},
            "long": {"type": "string", "maxLength": 80},
            "count": {"type": "integer"},
            "share": {"type": "number"},
            "flag": {"type": "boolean"},
            "numbers": {"type": "array", "items": {"type": "integer"}},
            "inner": {
                "type": "object",
                "properties": {
                    "code": {"type": "integer", "enum": [7, 8]},
                    "note": {"type": "string"},
                    "left_out": {"type": "string"},
                },
                "required": ["note", "code"],
            },
            "left_out": {"type": "integer"},
        },
        # Not in the order of properties, and without left_out.
        "required": ["inner", "flag", "kind", "text", "short", "long", "count", "share", "numbers"],
    }
    reply = _ask(client, "hello", response_format=_format(schema))
    expected = {
        "kind": "first",
        "text": "dummy",
        "short": "dum",
        "long": "dummy",
        "count": 0,
        "share": 0,
        "flag": False,
        "numbers": [],
        "inner": {"code": 7, "note": "dummy"},
    }
    assert _content(reply) == expected
    # The content is the canonical JSON text of the object.
    canonical = json.dumps(expected, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert reply.choices[0].message.content == canonical


def test_a_json_reply_is_marked_like_every_stand_in_reply(stand_in_url: str) -> None:
    body = {
        "model": "x",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": _format(INTEGER_ARRAY),
    }
    response = httpx.post(f"{stand_in_url}/v1/chat/completions", json=body, timeout=5)
    assert response.status_code == 200
    assert response.headers["x-govrag-stand-in"] == "1"
    reply = response.json()
    assert (reply["model"], reply["system_fingerprint"]) == ("govrag-dummy", "dummy-llm")
    assert "cost" not in reply["usage"]
    (choice,) = reply["choices"]
    assert choice["finish_reason"] == "stop"
    assert json.loads(choice["message"]["content"]) == {"keep": [], "reason": "dummy"}
    assert carries_stand_in_marker(reply)


def test_equal_json_requests_get_equal_replies_and_the_format_counts(
    client: openai.OpenAI,
) -> None:
    first = _ask(client, "hello", response_format=_format(INTEGER_ARRAY))
    again = _ask(client, "hello", response_format=_format(INTEGER_ARRAY))
    assert (first.id, first.choices[0].message.content) == (
        again.id,
        again.choices[0].message.content,
    )
    # The reply's id covers the reply format as well as the messages.
    other_schema = _ask(client, "hello", response_format=_format(NESTED))
    other_name = _ask(client, "hello", response_format=_format(INTEGER_ARRAY, name="y"))
    assert len({first.id, other_schema.id, other_name.id}) == 3


def test_bound_tools_win_over_a_reply_format(client: openai.OpenAI) -> None:
    reply = _ask(client, "find it", tools=[LOOKUP], response_format=_format(INTEGER_ARRAY))
    plain = _ask(client, "find it", tools=[LOOKUP])
    (call,) = reply.choices[0].message.tool_calls
    assert (call.function.name, json.loads(call.function.arguments)) == (
        "lookup",
        {"query": "dummy"},
    )
    assert reply.choices[0].finish_reason == "tool_calls"
    # As before: the same reply as without the reply format.
    assert (reply.id, call.id) == (plain.id, plain.choices[0].message.tool_calls[0].id)


def test_a_text_format_or_none_gets_the_marked_text_as_before(client: openai.OpenAI) -> None:
    text = _ask(client, "hello", response_format={"type": "text"})
    plain = _ask(client, "hello")
    assert text.choices[0].message.content.startswith("Stand-in reply (govrag-dummy)")
    assert (text.id, text.choices[0].message.content) == (
        plain.id,
        plain.choices[0].message.content,
    )


BAD_FORMATS = {
    "not an object": SENTINEL,
    "json_object": {"type": "json_object", "note": SENTINEL},
    "another type": {"type": SENTINEL},
    "no schema": {"type": "json_schema", "json_schema": {"name": SENTINEL, "strict": True}},
    "top level not an object": _format({"type": "array", "items": {"enum": [SENTINEL]}}),
    "a malformed part": _format({"type": "object", "properties": [SENTINEL], "required": []}),
}


@pytest.mark.parametrize("response_format", BAD_FORMATS.values(), ids=BAD_FORMATS.keys())
def test_a_reply_format_the_stand_in_cannot_answer_gets_400(
    stand_in_url: str, response_format: object
) -> None:
    body = {
        "model": "x",
        "messages": [{"role": "user", "content": SENTINEL}],
        "response_format": response_format,
    }
    response = httpx.post(f"{stand_in_url}/v1/chat/completions", json=body, timeout=5)
    assert response.status_code == 400
    assert response.headers["x-govrag-stand-in"] == "1"
    assert "response_format" in response.json()["error"]["message"]
    assert SENTINEL not in response.text


def _settings(monkeypatch: pytest.MonkeyPatch, **values: str):
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return load_settings()


def test_the_transport_gets_a_fitting_marked_object_in_the_test_profile(
    stand_in_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(
        monkeypatch,
        GOVRAG_PROFILE="test",
        GOVRAG_CHAT_BACKEND="stand-in",
        GOVRAG_CHAT_BASE_URL=f"{stand_in_url}/v1",
    )
    transport = ChatTransport(settings, meter=CostMeter())
    reply = transport.send(
        "PROMPT", max_tokens=300, response_format=json_schema_format("plan", OBJECT_ARRAY)
    )
    assert (reply.stand_in, reply.model, reply.finish_reason) == (True, "govrag-dummy", "stop")
    assert schema_problem(json.loads(reply.text), OBJECT_ARRAY) is None
    # So a short call of the workflow is answered at its first call in the test profile.
    calls = ShortCalls(
        transport=transport, budget=CallBudget(10), model_name=recorded_model(settings)
    )
    outcome = calls.ask_json("plan", "PROMPT", name="plan", schema=OBJECT_ARRAY, max_tokens=300)
    assert (outcome.ok, outcome.calls, calls.stand_in) == (True, 1, True)
    assert outcome.value == {"case": "dummy", "tasks": [], "reason": "dummy"}


def test_the_transport_stops_a_dev_run_at_a_json_reply(
    stand_in_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(
        monkeypatch,
        GOVRAG_PROFILE="dev",
        GOVRAG_CHAT_BACKEND="openai-compatible",
        GOVRAG_CHAT_BASE_URL=f"{stand_in_url}/v1",
    )
    with pytest.raises(ModelUnavailable) as excinfo:
        ChatTransport(settings, meter=CostMeter()).send(
            "PROMPT", max_tokens=100, response_format=json_schema_format("intent", NESTED)
        )
    assert excinfo.value.error_type == "StandInError"


# --- embeddings ----------------------------------------------------------------------------------


def _embed(client: openai.OpenAI, texts: object, **kwargs: object):
    return client.embeddings.create(model="any-name", input=texts, **kwargs)


def test_embeddings_have_1024_floats_the_marker_and_no_cost(client: openai.OpenAI) -> None:
    reply = _embed(client, ["a", "b"], encoding_format="float")
    assert [item.index for item in reply.data] == [0, 1]
    assert all(len(item.embedding) == 1024 for item in reply.data)
    assert all(isinstance(x, float) for x in reply.data[0].embedding)
    assert reply.model == "govrag-dummy"
    usage = reply.usage.model_dump()
    assert usage["prompt_tokens"] > 0
    assert "cost" not in usage


def test_vectors_are_deterministic_distinct_and_unit_length(client: openai.OpenAI) -> None:
    reply = _embed(client, ["same", "same", "other"], encoding_format="float")
    first, again, other = (item.embedding for item in reply.data)
    assert first == again
    assert first != other
    for vector in (first, other):
        assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, abs_tol=1e-6)


def test_base64_vectors_equal_the_float_form(client: openai.OpenAI) -> None:
    floats = _embed(client, ["text"], encoding_format="float").data[0].embedding
    decoded = _embed(client, ["text"]).data[0].embedding
    assert len(decoded) == 1024
    assert all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(floats, decoded, strict=True))


def test_a_single_string_gives_one_vector(client: openai.OpenAI) -> None:
    assert len(_embed(client, "one text", encoding_format="float").data) == 1


def test_token_ids_are_refused(client: openai.OpenAI) -> None:
    with pytest.raises(openai.BadRequestError):
        _embed(client, [[1, 2, 3]], encoding_format="float")


def test_the_raw_base64_form_is_little_endian_float32(stand_in_url: str) -> None:
    body = {"model": "x", "input": ["text"], "encoding_format": "base64"}
    raw = httpx.post(f"{stand_in_url}/v1/embeddings", json=body, timeout=5).json()
    values = struct.unpack("<1024f", base64.b64decode(raw["data"][0]["embedding"]))
    assert math.isclose(math.sqrt(sum(x * x for x in values)), 1.0, abs_tol=1e-5)


# --- marker, health, logs ------------------------------------------------------------------------


def _responses(url: str) -> dict[str, httpx.Response]:
    return {
        "health": httpx.get(f"{url}/health", timeout=5),
        "chat": httpx.post(
            f"{url}/v1/chat/completions",
            json={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
            timeout=5,
        ),
        "embeddings": httpx.post(
            f"{url}/v1/embeddings", json={"model": "x", "input": ["hi"]}, timeout=5
        ),
        "bad request": httpx.post(
            f"{url}/v1/chat/completions", json={"model": "x", "messages": "hi"}, timeout=5
        ),
    }


def test_every_response_carries_the_stand_in_header(stand_in_url: str) -> None:
    responses = _responses(stand_in_url)
    assert responses["bad request"].status_code == 400
    assert {name: r.headers.get("x-govrag-stand-in") for name, r in responses.items()} == {
        name: "1" for name in responses
    }


def test_health_names_the_stand_in(stand_in_url: str) -> None:
    assert httpx.get(f"{stand_in_url}/health", timeout=5).json() == {
        "status": "ok",
        "stand_in": True,
        "model": "govrag-dummy",
    }


def test_replies_carry_the_marker_for_the_guard(stand_in_url: str) -> None:
    responses = _responses(stand_in_url)
    assert carries_stand_in_marker(responses["chat"].json())
    assert carries_stand_in_marker(responses["embeddings"].json())


# --- the command ---------------------------------------------------------------------------------


@contextmanager
def _stand_in_process(
    govrag_bin: Path, env: dict[str, str], args: list[str], log_path: Path
) -> Iterator[subprocess.Popen]:
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [str(govrag_bin), "dummy", "serve", *args],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _wait_for_health(url: str, timeout: float = 10.0) -> httpx.Response:
    deadline = time.monotonic() + timeout
    while True:
        try:
            return httpx.get(f"{url}/health", timeout=1.0)
        except httpx.TransportError:
            if time.monotonic() > deadline:
                raise AssertionError(f"no answer from {url}/health within {timeout} s") from None
            time.sleep(0.1)


def test_the_server_writes_no_request_text(
    govrag_bin: Path, base_env: dict[str, str], free_port, tmp_path: Path
) -> None:
    sentence = "Quartz flamingos negotiate marmalade treaties"
    port, log = free_port(), tmp_path / "out.txt"
    env = {**base_env, "GOVRAG_PROFILE": "test"}
    with _stand_in_process(govrag_bin, env, ["--port", str(port)], log) as process:
        url = f"http://127.0.0.1:{port}"
        _wait_for_health(url)
        chat = {"model": "x", "messages": [{"role": "user", "content": sentence}]}
        httpx.post(f"{url}/v1/chat/completions", json=chat, timeout=5).raise_for_status()
        embed = {"model": "x", "input": [sentence]}
        httpx.post(f"{url}/v1/embeddings", json=embed, timeout=5).raise_for_status()
        bad = httpx.post(f"{url}/v1/chat/completions", json={"messages": sentence}, timeout=5)
        assert bad.status_code == 400
        # Plan 05-02, Task 3: a JSON-schema request, and one the stand-in refuses.
        words = sentence.split()
        schema = {
            "type": "object",
            "properties": {words[0]: {"type": "string", "enum": [sentence]}},
            "required": [words[0]],
        }
        structured = {**chat, "response_format": _format(schema, name=words[1])}
        answer = httpx.post(f"{url}/v1/chat/completions", json=structured, timeout=5)
        answer.raise_for_status()
        assert json.loads(answer.json()["choices"][0]["message"]["content"]) == {words[0]: sentence}
        refused = {**chat, "response_format": {"type": "json_object", "note": sentence}}
        assert httpx.post(f"{url}/v1/chat/completions", json=refused, timeout=5).status_code == 400
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=5)
    output = log.read_text(encoding="utf-8")
    assert "stand-in models on http://127.0.0.1:" in output
    assert [w for w in sentence.split() if w.casefold() in output.casefold()] == []


@pytest.mark.parametrize("profile", [{"GOVRAG_PROFILE": "dev"}, {}], ids=["dev", "unset"])
def test_serve_refuses_outside_the_test_profile(
    run_govrag, base_env: dict[str, str], free_port, profile: dict[str, str]
) -> None:
    port = free_port()
    result = run_govrag(["dummy", "serve", "--port", str(port)], env={**base_env, **profile})
    assert (result.returncode, result.stdout, result.stderr) == (1, "", REFUSAL)
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


def test_serve_answers_and_stops_on_sigterm(
    govrag_bin: Path, base_env: dict[str, str], free_port, tmp_path: Path
) -> None:
    port = free_port()
    env = {**base_env, "GOVRAG_PROFILE": "test"}
    with _stand_in_process(govrag_bin, env, ["--port", str(port)], tmp_path / "out.txt") as proc:
        assert _wait_for_health(f"http://127.0.0.1:{port}", timeout=10).status_code == 200
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=5)


def test_there_is_no_host_option(run_govrag, base_env: dict[str, str]) -> None:
    env = {**base_env, "GOVRAG_PROFILE": "test"}
    result = run_govrag(["dummy", "serve", "--host", "127.0.0.1"], env=env, timeout=15)
    assert result.returncode == 2
    help_text = run_govrag(["dummy", "serve", "--help"], env=env, timeout=15)
    assert help_text.returncode == 0
    assert "--port" in help_text.stdout and "--host" not in help_text.stdout


def test_the_port_comes_from_govrag_dummy_port(
    govrag_bin: Path, base_env: dict[str, str], free_port, tmp_path: Path
) -> None:
    port = free_port()
    env = {**base_env, "GOVRAG_PROFILE": "test", "GOVRAG_DUMMY_PORT": str(port)}
    with _stand_in_process(govrag_bin, env, [], tmp_path / "out.txt"):
        assert _wait_for_health(f"http://127.0.0.1:{port}").status_code == 200
