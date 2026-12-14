"""Configuration, ``.env.example`` and the test fences (plan 02-01, Task 2)."""

from __future__ import annotations

import hashlib
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from govrag import net
from govrag.config import ConfigError, Settings, load_settings

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / ".env.example"
EXAMPLE_HEAD_SHA256 = "a22bcdc89cdc86de4142be405c2e3eabefae1f36cec6830bfd9c94be57764891"
SENTINEL = "SENTINEL-made-up-value-for-tests"
# Docker Model Runner on this Mac: the development default, and the package's runner route.
MODEL_RUNNER_URL = "http://127.0.0.1:12434/engines/v1"

# The table "Environment names" of 02-CONTEXT.md, without LangSmith and Grafana.
DEFAULTS = {
    "GOVRAG_PROFILE": "dev",
    "GOVRAG_CHAT_BACKEND": "openai-compatible",
    "GOVRAG_CHAT_BASE_URL": MODEL_RUNNER_URL,
    "GOVRAG_CHAT_MODEL": "govrag/gemma-4-26b-a4b-it:q4_k_m",
    "GOVRAG_CHAT_MAX_TOKENS": 1024,
    "GOVRAG_CHAT_MAX_TOKENS_FIELD": "max_tokens",
    "GOVRAG_CHAT_TIMEOUT_S": 120,
    "GOVRAG_CHAT_MAX_RETRIES": 2,  # Phase 6.1 (plan 06.1-05, D6.1-20)
    "GOVRAG_CHAT_REASONING_EFFORT": None,  # Phase 7, local re-run: unset sends nothing
    "GOVRAG_CHAT_API_KEY": None,  # the optional bearer token of a server that wants a key
    "GOVRAG_EMBED_BACKEND": "openai-compatible",
    "GOVRAG_EMBED_BASE_URL": MODEL_RUNNER_URL,
    "GOVRAG_EMBED_MODEL": "govrag/bge-m3:q8_0",
    "GOVRAG_EMBED_API_KEY": None,
    "GOVRAG_EMBED_DIM": 1024,
    "GOVRAG_EMBED_REQUEST_TOKEN_LIMIT": 8192,
    "GOVRAG_EMBED_TOKEN_BUDGET": 6000,
    "GOVRAG_EMBED_CHARS_PER_TOKEN": 3,
    "GOVRAG_EMBED_BATCH_MAX_TEXTS": 12,
    "GOVRAG_EMBED_MAX_ATTEMPTS": 6,
    "GOVRAG_EMBED_BACKOFF_S": 10,
    "GOVRAG_DUMMY_PORT": 18080,
    "GOVRAG_DOCTORAL_MOCK_PORT": 8090,
    "GOVRAG_DOCTORAL_MOCK_HOST": "127.0.0.1",  # Phase 6.1 (plan 06.1-05, D6.1-30)
    "GOVRAG_DOCTORAL_MOCK_REPORTS": "off",  # Phase 6 (plan 06-04, D6-10)
    "GOVRAG_TELEMETRY": "on",
    "GOVRAG_OTEL_ENDPOINT": "http://127.0.0.1:4318",
    # Phase 4 (plan 04-01): the schema, the corpus, chunking and retrieval.
    "GOVRAG_DB_SCHEMA": "public",
    "GOVRAG_CORPUS_DIR": "data/corpus",
    "GOVRAG_CHUNK_MAX_WORDS": 250,
    "GOVRAG_CHUNK_HEADING_BREAK_WORDS": 100,
    "GOVRAG_CHUNK_MIN_WORDS": 40,
    "GOVRAG_RAG_TOP_K": 8,
    "GOVRAG_RAG_MAX_PASSAGES": 5,
    "GOVRAG_RAG_MIN_SIMILARITY": 0.58,  # measured on 2026-12-13 (plan 04-09)
    # Phase 5 (plan 05-02): the workflow's limits and output caps, the seed and the API (D5-16,
    # D5-17).
    "GOVRAG_AGENT_MAX_QUESTION_CHARS": 1000,
    "GOVRAG_AGENT_MAX_TASKS": 4,
    "GOVRAG_AGENT_MAX_ROUNDS": 6,
    "GOVRAG_AGENT_MAX_MODEL_CALLS": 10,
    "GOVRAG_AGENT_MAX_TOOL_CALLS": 4,
    "GOVRAG_AGENT_MAX_EVIDENCE": 6,
    "GOVRAG_AGENT_MAX_TASK_ATTEMPTS": 2,
    "GOVRAG_AGENT_INTENT_MAX_TOKENS": 100,
    "GOVRAG_AGENT_PLAN_MAX_TOKENS": 300,
    "GOVRAG_AGENT_GRADE_MAX_TOKENS": 100,
    "GOVRAG_AGENT_ANSWER_MAX_TOKENS": 500,
    "GOVRAG_CHAT_SEED": 42,
    "GOVRAG_API_HOST": "127.0.0.1",
    "GOVRAG_API_PORT": 8000,
    # Phase 6 (plan 06-01): the interface (D6-11, D6-13, D6-14).
    "GOVRAG_UI_PORT": 8501,
    "GOVRAG_UI_API_URL": "http://127.0.0.1:8000",
    "GOVRAG_UI_GRAFANA_URL": None,
    "GOVRAG_UI_ALLOWED_HOSTS": [],  # Phase 6.1 (plan 06.1-05, D6.1-26)
    "POSTGRES_HOST": "127.0.0.1",
    "POSTGRES_PORT": 15432,
    "POSTGRES_USER": "govrag",
    "POSTGRES_DB": "govrag",
    "POSTGRES_PASSWORD": None,
}
LANGSMITH_NAMES = {
    "LANGSMITH_TRACING",
    "LANGSMITH_API_KEY",
    "LANGSMITH_ENDPOINT",
    "LANGSMITH_PROJECT",
}
SECRET_NAMES = (
    "LANGSMITH_API_KEY",
    "POSTGRES_PASSWORD",
    "GRAFANA_ADMIN_PASSWORD",
)
DOTENVX_HINT = "run the command through dotenvx (dotenvx run -q -f .env -- …)"
# The package script's values (Phase 6.1): plain ones with its defaults, and two that it stores
# encrypted. Placeholders only in .env.example.
PACKAGE_PLAIN_NAMES = (
    "PACKAGE_PUBLISHED_PORT",
    "PACKAGE_NAMES",
    "PACKAGE_EVIDENCE_DIR",
    "PACKAGE_MODEL_SEED_DIR",
    "PACKAGE_MODEL_ROUTE",
)
PACKAGE_SECRET_NAMES = ("PACKAGE_REVIEWER_HASH_B64", "PACKAGE_SESSION_TOKEN")
PACKAGE_NAMES = (*PACKAGE_PLAIN_NAMES, *PACKAGE_SECRET_NAMES)
PACKAGE_SCRIPT = ROOT / "scripts" / "package.sh"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(("GOVRAG_", "POSTGRES_")):
            monkeypatch.delenv(name)


# --- Settings ----------------------------------------------------------------------------------


def test_defaults_match_the_contract_table() -> None:
    settings = Settings()
    for field, env_name in Settings.env_names().items():
        assert getattr(settings, field) == DEFAULTS[env_name], env_name


def test_the_development_defaults_are_the_local_models_on_model_runner() -> None:
    # The code holds no hosted back end: a bare checkout calls Docker Model Runner on this Mac,
    # with the package's two models, and needs no key.
    settings = load_settings()
    assert (settings.chat_backend, settings.embed_backend) == ("openai-compatible",) * 2
    assert settings.chat_base_url == settings.embed_base_url == MODEL_RUNNER_URL
    assert settings.chat_model == "govrag/gemma-4-26b-a4b-it:q4_k_m"
    assert settings.embed_model == "govrag/bge-m3:q8_0"
    assert (settings.chat_api_key, settings.embed_api_key) == (None, None)


def test_the_removed_settings_are_gone_and_their_old_variables_have_no_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A .env from before still loads: the settings ignore a name they do not know (extra=ignore).
    assert not {"chat_provider", "embed_provider"} & set(Settings.model_fields)
    before = load_settings().model_dump()
    for name in ("GOVRAG_CHAT_PROVIDER", "GOVRAG_EMBED_PROVIDER"):
        monkeypatch.setenv(name, "made-up-provider")
    assert load_settings().model_dump() == before


def test_values_are_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVRAG_CHAT_MODEL", "some/other-model")
    monkeypatch.setenv("POSTGRES_PORT", "25432")
    settings = Settings()
    assert settings.chat_model == "some/other-model"
    assert settings.postgres_port == 25432


def test_an_empty_value_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVRAG_CHAT_API_KEY", "")
    monkeypatch.setenv("GOVRAG_EMBED_API_KEY", "")
    settings = Settings()
    assert (settings.chat_api_key, settings.embed_api_key) == (None, None)
    assert (settings.chat_bearer(), settings.embed_bearer()) == ("not-needed", "not-needed")


def test_no_env_file_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text("GOVRAG_CHAT_MODEL=from-file\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert Settings().chat_model == DEFAULTS["GOVRAG_CHAT_MODEL"]


@pytest.mark.parametrize("name", ["GOVRAG_CHAT_BACKEND", "GOVRAG_EMBED_BACKEND"])
def test_the_stand_in_is_refused_outside_the_test_profile(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name, "stand-in")
    with pytest.raises(ConfigError) as excinfo:
        load_settings()
    assert str(excinfo.value) == (
        f"{name}=stand-in: the stand-in models are for tests only: set GOVRAG_PROFILE=test"
    )


def test_the_stand_in_is_accepted_in_the_test_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVRAG_PROFILE", "test")
    monkeypatch.setenv("GOVRAG_CHAT_BACKEND", "stand-in")
    monkeypatch.setenv("GOVRAG_EMBED_BACKEND", "stand-in")
    settings = load_settings()
    assert (settings.chat_backend, settings.embed_backend) == ("stand-in", "stand-in")


@pytest.mark.parametrize("name", ["GOVRAG_CHAT_BACKEND", "GOVRAG_EMBED_BACKEND"])
def test_a_back_end_other_than_the_two_known_ones_is_refused_by_name_only(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # The code knows the model servers (openai-compatible) and the stand-in, and no hosted service.
    monkeypatch.setenv("GOVRAG_PROFILE", "test")
    monkeypatch.setenv(name, "hosted-made-up")
    with pytest.raises(ConfigError) as excinfo:
        load_settings()
    message = str(excinfo.value)
    assert message.startswith(f"{name}: ")
    assert "'openai-compatible'" in message and "'stand-in'" in message
    assert "hosted-made-up" not in message


@pytest.mark.parametrize("name", ["GOVRAG_CHAT_BASE_URL", "GOVRAG_EMBED_BASE_URL"])
@pytest.mark.parametrize("profile", ["dev", "test", "package"])
def test_a_model_server_may_be_at_any_address_with_its_own_key(
    monkeypatch: pytest.MonkeyPatch, name: str, profile: str
) -> None:
    # No address is fenced: the package's endpoint route points both at the reviewer's own server,
    # and the key is that server's.
    url = "https://llm.example.invalid/v1"
    monkeypatch.setenv("GOVRAG_PROFILE", profile)
    monkeypatch.setenv("GOVRAG_CHAT_API_KEY", SENTINEL)
    monkeypatch.setenv("GOVRAG_EMBED_API_KEY", SENTINEL)
    monkeypatch.setenv(name, url)
    assert getattr(load_settings(), name.removeprefix("GOVRAG_").lower()) == url


# --- the keys of the model servers ---------------------------------------------------------------

KEY_GETTERS = [("chat_bearer", "GOVRAG_CHAT_API_KEY"), ("embed_bearer", "GOVRAG_EMBED_API_KEY")]


@pytest.mark.parametrize("backend", ["openai-compatible", "stand-in"])
def test_an_unset_key_sends_the_fixed_token(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    monkeypatch.setenv("GOVRAG_PROFILE", "test")
    for part in ("CHAT", "EMBED"):
        monkeypatch.setenv(f"GOVRAG_{part}_BACKEND", backend)
        monkeypatch.setenv(f"GOVRAG_{part}_BASE_URL", "http://models.example.invalid:8080/v1")
    settings = load_settings()
    assert (settings.chat_bearer(), settings.embed_bearer()) == ("not-needed", "not-needed")


def test_each_key_is_its_own_servers_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVRAG_CHAT_API_KEY", f"{SENTINEL}-chat")
    settings = load_settings()
    assert settings.chat_bearer() == f"{SENTINEL}-chat"
    assert settings.embed_bearer() == "not-needed"  # the other server is sent none of it
    monkeypatch.setenv("GOVRAG_EMBED_API_KEY", f"{SENTINEL}-embed")
    settings = load_settings()
    assert (settings.chat_bearer(), settings.embed_bearer()) == (
        f"{SENTINEL}-chat",
        f"{SENTINEL}-embed",
    )


SECRET_GETTERS = [("postgres_password_value", "POSTGRES_PASSWORD")]


@pytest.mark.parametrize(("getter", "name"), SECRET_GETTERS)
def test_an_unset_secret_says_to_use_dotenvx(getter: str, name: str) -> None:
    with pytest.raises(ConfigError) as excinfo:
        getattr(load_settings(), getter)()
    assert str(excinfo.value) == f"{name} is not set: {DOTENVX_HINT}"


@pytest.mark.parametrize(("getter", "name"), [*SECRET_GETTERS, *KEY_GETTERS])
def test_a_still_encrypted_secret_says_to_use_dotenvx(
    monkeypatch: pytest.MonkeyPatch, getter: str, name: str
) -> None:
    monkeypatch.setenv(name, "encrypted:" + SENTINEL)
    with pytest.raises(ConfigError) as excinfo:
        getattr(load_settings(), getter)()
    assert str(excinfo.value) == f"{name} is still encrypted: {DOTENVX_HINT}"


@pytest.mark.parametrize(("getter", "name"), [*SECRET_GETTERS, *KEY_GETTERS])
def test_a_secret_is_returned_when_set(
    monkeypatch: pytest.MonkeyPatch, getter: str, name: str
) -> None:
    monkeypatch.setenv(name, SENTINEL)
    assert getattr(load_settings(), getter)() == SENTINEL


def test_secrets_never_show_in_repr_str_or_dump(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GOVRAG_CHAT_API_KEY", "GOVRAG_EMBED_API_KEY", "POSTGRES_PASSWORD"):
        monkeypatch.setenv(name, f"{SENTINEL}-{name}")
    settings = load_settings()
    for text in (repr(settings), str(settings), settings.model_dump_json()):
        assert SENTINEL not in text


def test_a_refusal_never_shows_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GOVRAG_CHAT_API_KEY", "GOVRAG_EMBED_API_KEY"):
        monkeypatch.setenv(name, SENTINEL)
    monkeypatch.setenv("GOVRAG_CHAT_BACKEND", "stand-in")  # refused: the profile is dev
    with pytest.raises(ConfigError) as excinfo:
        load_settings()
    assert "GOVRAG_CHAT_BACKEND" in str(excinfo.value)
    assert SENTINEL not in str(excinfo.value)


@pytest.mark.parametrize("name", ["POSTGRES_PORT", "GOVRAG_CHAT_MAX_TOKENS"])
def test_a_bad_value_is_reported_by_name_without_the_value(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name, "not-a-number-SENTINEL")
    with pytest.raises(ConfigError) as excinfo:
        load_settings()
    error = excinfo.value
    assert name in str(error)
    assert "SENTINEL" not in str(error)
    assert error.__cause__ is None and error.__context__ is None


def test_a_direct_settings_error_hides_the_input_too(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import ValidationError

    monkeypatch.setenv("GOVRAG_CHAT_API_KEY", SENTINEL)
    monkeypatch.setenv("POSTGRES_PORT", "not-a-number")
    with pytest.raises(ValidationError) as excinfo:
        Settings()
    assert SENTINEL not in str(excinfo.value)
    assert "not-a-number" not in str(excinfo.value)


def test_env_names_cover_the_contract_table() -> None:
    names = Settings.env_names()
    assert len(names) == len(Settings.model_fields)
    assert set(names.values()) == set(DEFAULTS)


@pytest.mark.parametrize("value", ["yes", "true", "1", "ON"])
def test_telemetry_is_on_or_off_only(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("GOVRAG_TELEMETRY", value)
    with pytest.raises(ConfigError, match="GOVRAG_TELEMETRY"):
        load_settings()


@pytest.mark.parametrize(
    "url",
    [
        "http://192.0.2.9:4318",  # a documentation address, not on the loopback
        "https://127.0.0.1:4318",
        "http://127.0.0.1",
        "http://user@127.0.0.1:4318",
        "http://127.0.0.1:4318/v1/traces",
        "http://127.0.0.1:4318?x=1",
        "http://127.0.0.1:4318#x",
        "http://localhost:4318",
        "http://127.0.0.1.example.com:4318",
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        "127.0.0.1:4318",
    ],
)
def test_the_telemetry_endpoint_must_be_the_loopback(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    # D2 and D3-02: during development telemetry goes to lgtm on 127.0.0.1 only.
    monkeypatch.setenv("GOVRAG_OTEL_ENDPOINT", url)
    with pytest.raises(ConfigError) as excinfo:
        load_settings()
    assert "GOVRAG_OTEL_ENDPOINT" in str(excinfo.value)
    assert url not in str(excinfo.value)


@pytest.mark.parametrize("url", ["http://127.0.0.1:14318", "http://127.0.0.1:14318/"])
def test_a_loopback_telemetry_endpoint_is_accepted(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setenv("GOVRAG_OTEL_ENDPOINT", url)
    assert load_settings().otel_endpoint == "http://127.0.0.1:14318"


@pytest.mark.parametrize("port", ["0", "-1", "65536"])
def test_the_doctoral_mock_port_is_a_port(monkeypatch: pytest.MonkeyPatch, port: str) -> None:
    monkeypatch.setenv("GOVRAG_DOCTORAL_MOCK_PORT", port)
    with pytest.raises(ConfigError, match="GOVRAG_DOCTORAL_MOCK_PORT"):
        load_settings()


# --- the settings of Phase 4 (plan 04-01) --------------------------------------------------------

BAD_SCHEMA_NAMES = {
    "upper-case": "Public",
    "hyphen": "a-b",
    "pg-prefix": "pg_temp",
    "information-schema": "information_schema",
    "semicolon": "x;drop",
    "64-letters": "s" * 64,
    "blank": " ",
}


def _refusal(monkeypatch: pytest.MonkeyPatch, **values: str) -> str:
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError) as excinfo:
        load_settings()
    return str(excinfo.value)


@pytest.mark.parametrize("value", BAD_SCHEMA_NAMES.values(), ids=BAD_SCHEMA_NAMES.keys())
def test_a_bad_schema_name_is_refused_by_name_only(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    message = _refusal(monkeypatch, GOVRAG_DB_SCHEMA=value)
    assert "GOVRAG_DB_SCHEMA" in message
    if value.strip():  # a lone space cannot be told apart from the spaces of any message
        assert value not in message


def test_every_bad_schema_name_gets_the_same_message(monkeypatch: pytest.MonkeyPatch) -> None:
    # One message for every refused name: so no part of a name, the blank one included, is in it.
    values = BAD_SCHEMA_NAMES.values()
    messages = {_refusal(monkeypatch, GOVRAG_DB_SCHEMA=value) for value in values}
    assert len(messages) == 1


@pytest.mark.parametrize("value", ["public", "govrag_test_0a1b2c3d", "_x", "s" * 63])
def test_a_plain_schema_name_is_taken(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("GOVRAG_DB_SCHEMA", value)
    assert load_settings().db_schema == value


def test_the_chunk_minimum_stays_below_the_heading_break(monkeypatch: pytest.MonkeyPatch) -> None:
    message = _refusal(monkeypatch, GOVRAG_CHUNK_MIN_WORDS="100")
    assert "GOVRAG_CHUNK_MIN_WORDS" in message
    assert "GOVRAG_CHUNK_HEADING_BREAK_WORDS" in message
    assert "100" not in message


def test_the_heading_break_stays_within_the_chunk_maximum(monkeypatch: pytest.MonkeyPatch) -> None:
    message = _refusal(monkeypatch, GOVRAG_CHUNK_HEADING_BREAK_WORDS="251")
    assert "GOVRAG_CHUNK_HEADING_BREAK_WORDS" in message
    assert "GOVRAG_CHUNK_MAX_WORDS" in message
    assert "251" not in message


def test_the_chunk_maximum_is_at_least_50(monkeypatch: pytest.MonkeyPatch) -> None:
    message = _refusal(monkeypatch, GOVRAG_CHUNK_MAX_WORDS="49")
    assert "GOVRAG_CHUNK_MAX_WORDS" in message
    assert "49" not in message


@pytest.mark.parametrize("value", ["0", "51"])
def test_top_k_is_1_to_50(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    assert "GOVRAG_RAG_TOP_K" in _refusal(monkeypatch, GOVRAG_RAG_TOP_K=value)


def test_max_passages_stays_within_top_k(monkeypatch: pytest.MonkeyPatch) -> None:
    message = _refusal(monkeypatch, GOVRAG_RAG_MAX_PASSAGES="9")
    assert "GOVRAG_RAG_MAX_PASSAGES" in message
    assert "GOVRAG_RAG_TOP_K" in message
    assert "9" not in message


def test_the_similarity_floor_is_minus_1_to_1(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "GOVRAG_RAG_MIN_SIMILARITY" in _refusal(monkeypatch, GOVRAG_RAG_MIN_SIMILARITY="1.5")
    monkeypatch.setenv("GOVRAG_RAG_MIN_SIMILARITY", "0.45")
    assert load_settings().rag_min_similarity == 0.45


def test_the_embedding_attempts_are_at_least_1(monkeypatch: pytest.MonkeyPatch) -> None:
    # D4-30's retry loop makes no request at all with 0 attempts (ruling 193).
    message = _refusal(monkeypatch, GOVRAG_EMBED_MAX_ATTEMPTS="0")
    assert "GOVRAG_EMBED_MAX_ATTEMPTS" in message
    assert "greater than or equal to 1" in message
    monkeypatch.setenv("GOVRAG_EMBED_MAX_ATTEMPTS", "1")
    assert load_settings().embed_max_attempts == 1


def test_an_empty_corpus_dir_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", "")
    assert load_settings().corpus_dir == "data/corpus"


# --- the settings of Phase 5 (plan 05-02) --------------------------------------------------------

CAPS = ("INTENT", "PLAN", "GRADE", "ANSWER")
# Each setting with a value inside its bounds; every value but the host's is not the default. The
# host accepts one value, which is its default (its refusals are tested below).
PHASE_5_VALUES = [
    ("GOVRAG_AGENT_MAX_QUESTION_CHARS", "agent_max_question_chars", "2000", 2000),
    ("GOVRAG_AGENT_MAX_TASKS", "agent_max_tasks", "10", 10),
    ("GOVRAG_AGENT_MAX_ROUNDS", "agent_max_rounds", "50", 50),
    ("GOVRAG_AGENT_MAX_MODEL_CALLS", "agent_max_model_calls", "2", 2),
    ("GOVRAG_AGENT_MAX_TOOL_CALLS", "agent_max_tool_calls", "1", 1),
    ("GOVRAG_AGENT_MAX_EVIDENCE", "agent_max_evidence", "20", 20),
    ("GOVRAG_AGENT_MAX_TASK_ATTEMPTS", "agent_max_task_attempts", "5", 5),
    ("GOVRAG_AGENT_INTENT_MAX_TOKENS", "agent_intent_max_tokens", "16", 16),
    ("GOVRAG_AGENT_PLAN_MAX_TOKENS", "agent_plan_max_tokens", "4096", 4096),
    ("GOVRAG_AGENT_GRADE_MAX_TOKENS", "agent_grade_max_tokens", "120", 120),
    ("GOVRAG_AGENT_ANSWER_MAX_TOKENS", "agent_answer_max_tokens", "700", 700),
    ("GOVRAG_CHAT_SEED", "chat_seed", "-1", -1),
    ("GOVRAG_API_HOST", "api_host", "127.0.0.1", "127.0.0.1"),
    ("GOVRAG_API_PORT", "api_port", "18000", 18000),
]
# The value just outside each bound of the table in plan 05-02.
PHASE_5_REFUSED = [
    ("GOVRAG_AGENT_MAX_QUESTION_CHARS", "0"),
    ("GOVRAG_AGENT_MAX_QUESTION_CHARS", "10001"),
    ("GOVRAG_AGENT_MAX_TASKS", "0"),
    ("GOVRAG_AGENT_MAX_TASKS", "11"),
    ("GOVRAG_AGENT_MAX_ROUNDS", "0"),
    ("GOVRAG_AGENT_MAX_ROUNDS", "51"),
    # At least 2: one model call is always kept back for the answer.
    ("GOVRAG_AGENT_MAX_MODEL_CALLS", "1"),
    ("GOVRAG_AGENT_MAX_MODEL_CALLS", "101"),
    ("GOVRAG_AGENT_MAX_TOOL_CALLS", "0"),
    ("GOVRAG_AGENT_MAX_TOOL_CALLS", "51"),
    ("GOVRAG_AGENT_MAX_EVIDENCE", "0"),
    ("GOVRAG_AGENT_MAX_EVIDENCE", "21"),
    ("GOVRAG_AGENT_MAX_TASK_ATTEMPTS", "0"),
    ("GOVRAG_AGENT_MAX_TASK_ATTEMPTS", "6"),
    *[(f"GOVRAG_AGENT_{cap}_MAX_TOKENS", value) for cap in CAPS for value in ("15", "4097")],
    ("GOVRAG_CHAT_SEED", "-2"),
    ("GOVRAG_API_PORT", "0"),
    ("GOVRAG_API_PORT", "65536"),
]
API_HOST_REFUSAL = "GOVRAG_API_HOST: must be 127.0.0.1: the API listens on the loopback only"
# The block that ends .env.example, as plan 05-02 gives it.
PHASE_5_EXAMPLE_BLOCK = [
    "# The workflow and the API. The limits are counted per run.",
    "GOVRAG_AGENT_MAX_QUESTION_CHARS=1000",
    "GOVRAG_AGENT_MAX_TASKS=4",
    "GOVRAG_AGENT_MAX_ROUNDS=6",
    "GOVRAG_AGENT_MAX_MODEL_CALLS=10",
    "GOVRAG_AGENT_MAX_TOOL_CALLS=4",
    "GOVRAG_AGENT_MAX_EVIDENCE=6",
    "GOVRAG_AGENT_MAX_TASK_ATTEMPTS=2",
    "GOVRAG_AGENT_INTENT_MAX_TOKENS=100",
    "GOVRAG_AGENT_PLAN_MAX_TOKENS=300",
    "GOVRAG_AGENT_GRADE_MAX_TOKENS=100",
    "GOVRAG_AGENT_ANSWER_MAX_TOKENS=500",
    "GOVRAG_CHAT_SEED=42",
    "GOVRAG_API_HOST=127.0.0.1",
    "GOVRAG_API_PORT=8000",
]


@pytest.mark.parametrize(
    ("name", "field", "value", "expected"), PHASE_5_VALUES, ids=[v[0] for v in PHASE_5_VALUES]
)
def test_each_setting_of_phase_5_is_read_from_its_variable(
    monkeypatch: pytest.MonkeyPatch, name: str, field: str, value: str, expected: object
) -> None:
    monkeypatch.setenv(name, value)
    assert getattr(load_settings(), field) == expected


@pytest.mark.parametrize(
    ("name", "value"), PHASE_5_REFUSED, ids=[f"{n}={v}" for n, v in PHASE_5_REFUSED]
)
def test_each_bound_of_phase_5_refuses_the_value_just_outside_it(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    message = _refusal(monkeypatch, **{name: value})
    # One problem, named by its variable.
    assert message.startswith(f"{name}: ")
    assert ";" not in message


def test_there_is_no_output_cap_for_a_required_list_call() -> None:
    # The document check takes its list from a table, so no model call writes a required list and
    # no setting caps one. A stale value in an old .env is ignored (extra="ignore").
    assert "agent_required_list_max_tokens" not in Settings.model_fields
    assert "GOVRAG_AGENT_REQUIRED_LIST_MAX_TOKENS" not in EXAMPLE.read_text(encoding="utf-8")
    assert "GOVRAG_AGENT_REQUIRED_LIST_MAX_TOKENS" not in Settings.env_names().values()


@pytest.mark.parametrize(
    "host", ["0.0.0.0", "localhost", "::1", "192.0.2.1", "api.example.invalid"]
)
def test_the_api_host_is_the_loopback_only(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    # D2-09: every GovRAG server binds 127.0.0.1; no setting can move the API off it.
    assert _refusal(monkeypatch, GOVRAG_API_HOST=host) == API_HOST_REFUSAL


def test_the_api_host_takes_127_0_0_1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVRAG_API_HOST", "127.0.0.1")
    settings = load_settings()
    assert (settings.api_host, settings.api_port) == ("127.0.0.1", 8000)


# --- the settings of the interface (plan 06-01) -------------------------------------------------

# A made-up address of the 10 network, assembled here so that no file holds one.
MADE_UP_PRIVATE = ".".join(["10", "20", "30", "40"])
# Each setting with a value that is not its default.
UI_VALUES = [
    ("GOVRAG_UI_PORT", "ui_port", "18501", 18501),
    ("GOVRAG_UI_API_URL", "ui_api_url", "http://127.0.0.1:18000/", "http://127.0.0.1:18000"),
    ("GOVRAG_UI_GRAFANA_URL", "ui_grafana_url", "http://127.0.0.1:13000", "http://127.0.0.1:13000"),
]
UI_API_URL_REFUSED = {
    "https": "https://127.0.0.1:8000",
    "localhost": "http://localhost:8000",
    "no-port": "http://127.0.0.1",
    "private-network": f"http://{MADE_UP_PRIVATE}:8000",
    "user-name": "http://user:made-up@127.0.0.1:8000",
    "path": "http://127.0.0.1:8000/made-up",
    "query": "http://127.0.0.1:8000?made-up=1",
    "fragment": "http://127.0.0.1:8000#made-up",
    "port-0": "http://127.0.0.1:0",
    "port-70000": "http://127.0.0.1:70000",
}
GRAFANA_URL_200 = "https://grafana.example/" + "m" * 176
GRAFANA_URL_REFUSED = {
    "no-scheme": "grafana.example/grafana",
    "ftp": "ftp://grafana.example",
    "user-name": "https://made-up@grafana.example",
    "query": "https://grafana.example/grafana?made-up=1",
    "fragment": "https://grafana.example/grafana#made-up",
    "space": "https://grafana.example/made up",
    "line-break": "https://grafana.example/made\nup",
    "201-characters": GRAFANA_URL_200 + "m",
    "path-with-a-host": "//grafana.example/grafana",
    "path-with-a-query": "/grafana?made-up=1",
    "path-with-a-fragment": "/grafana#made-up",
    "path-with-dots": "/../made-up",
    "path-with-a-space": "/made up",
}
# The block that plan 06-01 appends to .env.example.
PHASE_6_UI_EXAMPLE_BLOCK = [
    "# The interface. The page talks to the API over HTTP, on the loopback only.",
    "GOVRAG_UI_PORT=8501",
    "GOVRAG_UI_API_URL=http://127.0.0.1:8000",
    "# The base address of the Grafana links on the page. Empty: the address the browser opened, "
    "port 13000.",
    "GOVRAG_UI_GRAFANA_URL=",
]
# The block that plan 06-04 appends to .env.example (D6-10).
PHASE_6_REPORTS_EXAMPLE_BLOCK = [
    "# The mock doctoral runtime on the run's path. With on, govrag api serve reports each",
    "# run's steps to the mock on GOVRAG_DOCTORAL_MOCK_PORT. The default of the setting is off, "
    "so tests report nothing.",
    "GOVRAG_DOCTORAL_MOCK_REPORTS=on",
]
# The example sets these names to a value other than the setting's default, for development.
# D6-10 asks for both: off as the default, on in the example file. Model Runner's gemma thinks
# unless told not to, so development sends reasoning_effort none; the setting's own default sends
# nothing, as the package's CPU route needs.
DEVELOPMENT_VALUES = {
    "GOVRAG_DOCTORAL_MOCK_REPORTS": "on",
    "GOVRAG_UI_ALLOWED_HOSTS": "",
    "GOVRAG_CHAT_REASONING_EFFORT": "none",
}


def _refused_by_name_only(message: str, name: str, value: str) -> None:
    """One problem, named by its variable, with no part of the refused value in it."""
    assert message.startswith(f"{name}: ")
    assert ";" not in message
    for part in (value, "made-up", "grafana.example", MADE_UP_PRIVATE):
        assert part not in message, part


@pytest.mark.parametrize(
    ("name", "field", "value", "expected"), UI_VALUES, ids=[v[0] for v in UI_VALUES]
)
def test_each_setting_of_the_interface_is_read_from_its_variable(
    monkeypatch: pytest.MonkeyPatch, name: str, field: str, value: str, expected: object
) -> None:
    monkeypatch.setenv(name, value)
    assert getattr(load_settings(), field) == expected


@pytest.mark.parametrize("value", ["0", "65536", "abc"])
def test_the_ui_port_is_a_port(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    # D6-14: the port Streamlit listens on, on 127.0.0.1.
    _refused_by_name_only(_refusal(monkeypatch, GOVRAG_UI_PORT=value), "GOVRAG_UI_PORT", value)


@pytest.mark.parametrize("value", ["http://127.0.0.1:8000", "http://127.0.0.1:8000/"])
def test_the_ui_api_url_is_kept_without_a_closing_slash(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("GOVRAG_UI_API_URL", value)
    assert load_settings().ui_api_url == "http://127.0.0.1:8000"


@pytest.mark.parametrize("value", UI_API_URL_REFUSED.values(), ids=UI_API_URL_REFUSED.keys())
def test_the_ui_api_url_is_plain_http_to_the_loopback_only(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    # D6-13: in this phase the page sends its questions to the loopback only.
    message = _refusal(monkeypatch, GOVRAG_UI_API_URL=value)
    _refused_by_name_only(message, "GOVRAG_UI_API_URL", value)


def test_every_refused_ui_api_url_gets_the_same_message(monkeypatch: pytest.MonkeyPatch) -> None:
    # One fixed sentence for every refusal: so no part of a refused value is ever in it.
    values = UI_API_URL_REFUSED.values()
    assert len({_refusal(monkeypatch, GOVRAG_UI_API_URL=value) for value in values}) == 1


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_no_grafana_url_gives_none(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is not None:
        monkeypatch.setenv("GOVRAG_UI_GRAFANA_URL", value)
    assert load_settings().ui_grafana_url is None


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("http://127.0.0.1:13000", "http://127.0.0.1:13000"),
        ("https://grafana.example/grafana/", "https://grafana.example/grafana"),
        (GRAFANA_URL_200, GRAFANA_URL_200),
    ],
    ids=["loopback", "closing-slash", "200-characters"],
)
def test_a_grafana_url_is_kept_without_its_closing_slash(
    monkeypatch: pytest.MonkeyPatch, value: str, kept: str
) -> None:
    # D6-11: any host, so that Phase 6.1 can set the proxy's address.
    assert len(GRAFANA_URL_200) == 200
    monkeypatch.setenv("GOVRAG_UI_GRAFANA_URL", value)
    assert load_settings().ui_grafana_url == kept


@pytest.mark.parametrize("value", GRAFANA_URL_REFUSED.values(), ids=GRAFANA_URL_REFUSED.keys())
def test_a_grafana_url_outside_the_rule_is_refused_by_name_only(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    message = _refusal(monkeypatch, GOVRAG_UI_GRAFANA_URL=value)
    _refused_by_name_only(message, "GOVRAG_UI_GRAFANA_URL", value)


def test_every_refused_grafana_url_gets_the_same_message(monkeypatch: pytest.MonkeyPatch) -> None:
    values = GRAFANA_URL_REFUSED.values()
    assert len({_refusal(monkeypatch, GOVRAG_UI_GRAFANA_URL=value) for value in values}) == 1


# --- .env.example ------------------------------------------------------------------------------


def _example_pairs() -> list[tuple[str, str]]:
    pairs = []
    for line in EXAMPLE.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Z][A-Z0-9_]*)=(.*)$", line)
        if match:
            pairs.append((match.group(1), match.group(2)))
    return pairs


def test_example_keeps_its_first_20_lines() -> None:
    head = b"".join(EXAMPLE.read_bytes().splitlines(keepends=True)[:20])
    assert hashlib.sha256(head).hexdigest() == EXAMPLE_HEAD_SHA256


def test_example_lists_exactly_the_contract_names() -> None:
    names = [name for name, _ in _example_pairs()]
    assert len(names) == len(set(names))
    # Read by the services' script and Compose only, not by GovRAG's settings.
    services_only = {"GRAFANA_ADMIN_PASSWORD", "DEV_SERVICES_VPN_ADDRESS", *PACKAGE_NAMES}
    expected = set(Settings.env_names().values()) | services_only | LANGSMITH_NAMES
    assert set(names) == expected


def test_example_leaves_the_vpn_route_off() -> None:
    # D2 record, 2026-12-12: the VPN address is the owner's own setting. As delivered, every
    # port stays on 127.0.0.1.
    assert dict(_example_pairs()).get("DEV_SERVICES_VPN_ADDRESS") == ""


def test_example_values_are_the_settings_defaults() -> None:
    values = dict(_example_pairs())
    for field, env_name in Settings.env_names().items():
        value, default = values[env_name], Settings.model_fields[field].default
        if env_name in DEVELOPMENT_VALUES:
            assert value == DEVELOPMENT_VALUES[env_name], env_name
        elif value == "":
            assert default is None, env_name
        elif isinstance(default, int | float):
            assert float(value) == float(default), env_name
        else:
            assert value == default, env_name
    assert values["LANGSMITH_TRACING"] == "false"
    assert values["LANGSMITH_API_KEY"] == "your-langsmith-api-key"
    assert values["LANGSMITH_ENDPOINT"] == "https://eu.api.smith.langchain.com"


def test_example_holds_the_block_of_phase_5_after_its_line_20() -> None:
    lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    start = lines.index(PHASE_5_EXAMPLE_BLOCK[0])
    assert start >= 20
    assert lines[start : start + len(PHASE_5_EXAMPLE_BLOCK)] == PHASE_5_EXAMPLE_BLOCK


def test_example_holds_the_block_of_the_interface_after_its_line_20() -> None:
    lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    start = lines.index(PHASE_6_UI_EXAMPLE_BLOCK[0])
    assert start >= 20
    assert lines[start : start + len(PHASE_6_UI_EXAMPLE_BLOCK)] == PHASE_6_UI_EXAMPLE_BLOCK


def test_example_holds_the_block_of_the_mock_reports_after_its_line_20() -> None:
    lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    start = lines.index(PHASE_6_REPORTS_EXAMPLE_BLOCK[0])
    assert start >= 20
    assert (
        lines[start : start + len(PHASE_6_REPORTS_EXAMPLE_BLOCK)] == PHASE_6_REPORTS_EXAMPLE_BLOCK
    )


def test_the_mock_reports_are_off_unless_set_and_take_on_or_off_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # D6-10: tests and `govrag ask` report nothing; only `govrag api serve` with `on` does.
    assert load_settings().doctoral_mock_reports == "off"
    for value in ("on", "off"):
        monkeypatch.setenv("GOVRAG_DOCTORAL_MOCK_REPORTS", value)
        assert load_settings().doctoral_mock_reports == value
    message = _refusal(monkeypatch, GOVRAG_DOCTORAL_MOCK_REPORTS="ON-made-up")
    assert message.startswith("GOVRAG_DOCTORAL_MOCK_REPORTS: ")
    assert "ON-made-up" not in message


def test_example_leaves_the_secrets_empty() -> None:
    values = dict(_example_pairs())
    for name in ("GOVRAG_CHAT_API_KEY", "GOVRAG_EMBED_API_KEY", "POSTGRES_PASSWORD"):
        assert values[name] == "", name
    assert values["GRAFANA_ADMIN_PASSWORD"] == ""
    for name in PACKAGE_SECRET_NAMES:
        assert values[name] == "", name


def test_example_shows_the_package_script_s_defaults_for_its_plain_values() -> None:
    # The script's DEFAULTS line holds NAME=value words; the example shows the same values, and
    # leaves the model folder empty (the script stores a folder only when it finds one).
    line = next(
        text
        for text in PACKAGE_SCRIPT.read_text(encoding="utf-8").splitlines()
        if text.startswith("DEFAULTS=(")
    )
    defaults = dict(re.findall(r'"?([A-Z][A-Z_]*)=([^\s")]+)', line.removeprefix("DEFAULTS=(")))
    assert set(defaults) == {"PACKAGE_PUBLISHED_PORT", "PACKAGE_NAMES", "PACKAGE_EVIDENCE_DIR"}
    values = dict(_example_pairs())
    assert {name: values[name] for name in defaults} == defaults
    assert values["PACKAGE_MODEL_SEED_DIR"] == ""
    # The route is detected, not a fixed default: init stores what Model Runner's state says.
    assert values["PACKAGE_MODEL_ROUTE"] == ""


# --- repository hygiene ------------------------------------------------------------------------


def test_gitignore_keeps_the_secrets_and_the_environment_out() -> None:
    lines = set((ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())
    assert {".env", ".env.*", "!.env.example", ".venv/"} <= lines


KEY_SHAPES = {
    "hosted model key": re.compile(rb"sk-or-v1-[0-9a-f]{16,}"),
    "LangSmith key": re.compile(rb"lsv2_(?:pt|sk)_[0-9a-f]{16,}"),
    "dotenvx private key": re.compile(rb'DOTENV_PRIVATE_KEY[A-Z0-9_]*\s*=\s*"?[0-9a-f]{32,}'),
    "Neon key": re.compile(rb"napi_[a-z0-9]{24,}"),
}
# Not GovRAG's files: version control, the environment, caches, and Claude Code's own folders
# (session data and the parent repository's worktree, git-ignored and left alone).
SKIPPED_FOLDERS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".claude",
    ".superpowers",
}
SKIPPED_FILES = {".env", ".env.keys", "docs/PWC_ORIGINAL_EMAIL.txt"}
MAX_SCANNED_BYTES = 2 * 1024 * 1024


def _scan_for_key_shapes(root: Path) -> list[tuple[str, str]]:
    """(file, pattern name) for every key-shaped string; the match itself is never returned."""
    hits = []
    for folder, subfolders, files in os.walk(root):
        subfolders[:] = sorted(d for d in subfolders if d not in SKIPPED_FOLDERS)
        for name in sorted(files):
            path = Path(folder, name)
            relative = path.relative_to(root).as_posix()
            if relative in SKIPPED_FILES or name.lower().endswith(".pdf") or path.is_symlink():
                continue
            if path.stat().st_size > MAX_SCANNED_BYTES:
                continue
            data = path.read_bytes()
            if b"\0" in data:
                continue
            hits += [(relative, shape) for shape, regex in KEY_SHAPES.items() if regex.search(data)]
    return hits


def test_the_key_scan_names_file_and_pattern_but_never_the_match(tmp_path: Path) -> None:
    fake = "sk-or-v1-" + "0123456789abcdef" * 2
    (tmp_path / "notes.txt").write_text(f"key = {fake}\n", encoding="utf-8")
    (tmp_path / ".env").write_text(f"GOVRAG_CHAT_API_KEY={fake}\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "cached.txt").write_text(fake, encoding="utf-8")
    hits = _scan_for_key_shapes(tmp_path)
    assert hits == [("notes.txt", "hosted model key")]
    assert fake not in repr(hits)


def test_no_project_file_holds_a_key_shape() -> None:
    assert _scan_for_key_shapes(ROOT) == []


# --- the fences of tests/conftest.py -----------------------------------------------------------


def test_no_real_secret_reaches_the_test_process() -> None:
    present = [name for name in SECRET_NAMES if name in os.environ]
    assert present == []


def test_tracing_is_off_in_the_test_process() -> None:
    import langsmith.utils

    assert os.environ.get("LANGSMITH_TRACING") == "false"
    assert not langsmith.utils.tracing_is_enabled()


@pytest.mark.parametrize("method", ["connect", "connect_ex"])
def test_the_network_fence_stops_a_connection_outside_the_loopback(method: str) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        with pytest.raises(RuntimeError, match="network fence"):
            getattr(sock, method)(("192.0.2.1", 9))


def test_the_network_fence_lets_loopback_connections_through() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
            assert client.getpeername()[1] == port


def test_base_env_carries_no_secret_and_no_project_setting(base_env: dict[str, str]) -> None:
    prefixes = ("GOVRAG_", "OPENAI_", "LANGCHAIN_", "OTEL_")
    found = {n: base_env[n] for n in base_env if n in SECRET_NAMES or n.startswith(prefixes)}
    # Phase 3, D3-11: the one project setting is telemetry off, so no child writes to Grafana.
    assert found == {"GOVRAG_TELEMETRY": "off"}


def test_an_empty_secret_name_is_removed_too(base_env: dict[str, str]) -> None:
    # A .env seeded from .env.example holds the secret names with empty values.
    env = {**base_env, **dict.fromkeys(SECRET_NAMES, "")}
    test_id = "tests/test_config.py::test_no_real_secret_reaches_the_test_process"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test_id],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout[-1500:]


# --- the package's settings (plan 06.1-05: D6.1-07, D6.1-09, D6.1-26, D6.1-30) ----------------

SERVICE_URL_SETTINGS = {
    "GOVRAG_OTEL_ENDPOINT": "otel_endpoint",
    "GOVRAG_UI_API_URL": "ui_api_url",
}
# Never accepted, inside the image or outside it: a dotted name, an address, another scheme, a
# name in capitals, no port, a path, a user name.
NEVER_A_SERVICE = {
    "dotted-name": "http://api.made-up:8000",
    "private-address": f"http://{MADE_UP_PRIVATE}:8000",
    "https": "https://api:8000",
    "capitals": "http://API:8000",
    "no-port": "http://api",
    "path": "http://api:8000/made-up",
    "user-name": "http://made-up@api:8000",
    "underscore": "http://made_up:8000",
    "digit-first": "http://1api:8000",
}


def _in_the_image(monkeypatch: pytest.MonkeyPatch) -> None:
    # What the Dockerfile's variable and file make true on Linux; the Mac can never be this.
    monkeypatch.setattr(net, "in_package_image", lambda: True)


@pytest.mark.parametrize("name", SERVICE_URL_SETTINGS)
def test_a_service_name_is_refused_outside_the_image_and_kept_inside_it(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    _refused_by_name_only(_refusal(monkeypatch, **{name: "http://api:8000"}), name, "api:8000")
    _in_the_image(monkeypatch)
    settings = load_settings()
    assert getattr(settings, SERVICE_URL_SETTINGS[name]) == "http://api:8000"
    monkeypatch.setenv(name, "http://lgtm:4318/")
    assert getattr(load_settings(), SERVICE_URL_SETTINGS[name]) == "http://lgtm:4318"


@pytest.mark.parametrize("inside", [False, True], ids=["outside", "inside"])
@pytest.mark.parametrize("value", NEVER_A_SERVICE.values(), ids=NEVER_A_SERVICE.keys())
@pytest.mark.parametrize("name", SERVICE_URL_SETTINGS)
def test_a_dotted_name_and_an_outside_address_are_refused_in_both_states(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str, inside: bool
) -> None:
    if inside:
        _in_the_image(monkeypatch)
    message = _refusal(monkeypatch, **{name: value})
    _refused_by_name_only(message, name, value)
    assert ("service name" in message) is inside


def test_the_doctoral_mock_host_is_the_loopback_or_inside_the_image_a_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert load_settings().doctoral_mock_host == "127.0.0.1"
    for value in ("doctoral-mock", "localhost", "mock.made-up", MADE_UP_PRIVATE):
        message = _refusal(monkeypatch, GOVRAG_DOCTORAL_MOCK_HOST=value)
        _refused_by_name_only(message, "GOVRAG_DOCTORAL_MOCK_HOST", value)
    _in_the_image(monkeypatch)
    monkeypatch.setenv("GOVRAG_DOCTORAL_MOCK_HOST", "doctoral-mock")
    assert load_settings().doctoral_mock_host == "doctoral-mock"
    for value in ("mock.made-up", MADE_UP_PRIVATE, "Doctoral-Mock", "http://doctoral-mock"):
        message = _refusal(monkeypatch, GOVRAG_DOCTORAL_MOCK_HOST=value)
        _refused_by_name_only(message, "GOVRAG_DOCTORAL_MOCK_HOST", value)


PRIVATE_NAMES = ["localhost", "127.0.0.1", "192.168.7.20", "172.20.1.2", MADE_UP_PRIVATE]


def test_the_allowed_hosts_are_empty_by_default_and_names_of_the_image_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert load_settings().ui_allowed_hosts == []
    value = ",".join(PRIVATE_NAMES)
    message = _refusal(monkeypatch, GOVRAG_UI_ALLOWED_HOSTS=value)
    _refused_by_name_only(message, "GOVRAG_UI_ALLOWED_HOSTS", value)
    assert "empty outside" in message
    _in_the_image(monkeypatch)
    assert load_settings().ui_allowed_hosts == PRIVATE_NAMES
    monkeypatch.setenv("GOVRAG_UI_ALLOWED_HOSTS", " localhost , 127.0.0.1 ")
    assert load_settings().ui_allowed_hosts == ["localhost", "127.0.0.1"]


@pytest.mark.parametrize(
    "value",
    [
        "8.8.8.8",
        "*",
        "0.0.0.0",
        "example.made-up",
        "localhost,example.made-up",
        "localhost,,127.0.0.1",
        "localhost,",
        "172.32.0.1",
        "192.169.1.1",
        "192.168.001.1",
        "localhost:8501",
        "http://localhost",
        "LOCALHOST",
    ],
)
def test_a_public_address_a_wildcard_and_a_dotted_name_are_not_allowed_hosts(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    _in_the_image(monkeypatch)
    message = _refusal(monkeypatch, GOVRAG_UI_ALLOWED_HOSTS=value)
    _refused_by_name_only(message, "GOVRAG_UI_ALLOWED_HOSTS", value)
    assert "private range" in message


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("/grafana", "/grafana"),
        ("/grafana/", "/grafana"),
        ("/made-up/grafana.x", "/made-up/grafana.x"),
    ],
)
def test_a_grafana_path_is_kept_without_its_closing_slash(
    monkeypatch: pytest.MonkeyPatch, value: str, kept: str
) -> None:
    # D6.1-26: the page's links then lead to the host that the visitor used.
    monkeypatch.setenv("GOVRAG_UI_GRAFANA_URL", value)
    assert load_settings().ui_grafana_url == kept


@pytest.mark.parametrize("value", ["grafana", "/", "//"])
def test_a_grafana_path_needs_a_segment_after_one_slash(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    message = _refusal(monkeypatch, GOVRAG_UI_GRAFANA_URL=value)
    assert message.startswith("GOVRAG_UI_GRAFANA_URL: ")


def test_the_package_profile_has_the_rules_of_dev(monkeypatch: pytest.MonkeyPatch) -> None:
    # D6.1-08: the Compose files set GOVRAG_PROFILE=package; its stand-in rule is that of dev.
    monkeypatch.setenv("GOVRAG_PROFILE", "package")
    assert load_settings().profile == "package"
    message = _refusal(monkeypatch, GOVRAG_CHAT_BACKEND="stand-in")
    assert "the stand-in models are for tests only" in message
    monkeypatch.setenv("GOVRAG_CHAT_BACKEND", "openai-compatible")
    monkeypatch.setenv("GOVRAG_CHAT_BASE_URL", "http://llm:8080/v1")
    assert load_settings().chat_base_url == "http://llm:8080/v1"


@pytest.mark.parametrize(("value", "ok"), [("0", True), ("5", True), ("6", False), ("-1", False)])
def test_the_chat_clients_repeats_are_from_0_to_5(
    monkeypatch: pytest.MonkeyPatch, value: str, ok: bool
) -> None:
    monkeypatch.setenv("GOVRAG_CHAT_MAX_RETRIES", value)
    if ok:
        assert load_settings().chat_max_retries == int(value)
    else:
        with pytest.raises(ConfigError, match="GOVRAG_CHAT_MAX_RETRIES"):
            load_settings()


def test_the_chat_reasoning_effort_is_unset_until_it_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert load_settings().chat_reasoning_effort is None
    monkeypatch.setenv("GOVRAG_CHAT_REASONING_EFFORT", "")
    assert load_settings().chat_reasoning_effort is None
    monkeypatch.setenv("GOVRAG_CHAT_REASONING_EFFORT", "none")
    assert load_settings().chat_reasoning_effort == "none"


def test_the_settings_load_without_the_database_password() -> None:
    # D6.1-09: ui, doctoral-mock and dummy-llm get no secret; only a connection asks for it.
    settings = load_settings()
    assert settings.postgres_password is None
    with pytest.raises(ConfigError, match="POSTGRES_PASSWORD is not set"):
        settings.postgres_password_value()
