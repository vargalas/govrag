"""GovRAG's configuration, read from the environment only.

Secrets come from the dotenvx-encrypted ``.env``, injected with ``dotenvx run -q -f .env -- …``.
This module never reads ``.env`` itself, and no message it builds holds a value.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from govrag import net

NO_KEY = "not-needed"
# Docker Model Runner's address on this Mac: the development default, and the two models of the
# package's runner route (compose.runner.yaml).
MODEL_RUNNER_URL = "http://127.0.0.1:12434/engines/v1"
OTEL_ENDPOINT = "http://127.0.0.1:4318"
_DOTENVX_HINT = "run the command through dotenvx (dotenvx run -q -f .env -- …)"
# A schema name GovRAG may create and select: lower case, at most 63 characters (PostgreSQL's
# limit), never a system schema.
_SCHEMA_NAME = re.compile(r"[a-z_][a-z0-9_]{0,62}")
_SCHEMA_RULE = (
    "must be 1 to 63 lower-case letters, digits or _, must not start with a digit, "
    "and must not name a system schema"
)
# D6-11: the base address of the page's Grafana links, on any host, or (D6.1-26) a path that the
# proxy serves, such as /grafana.
_WEB_ADDRESS_MAX_CHARS = 200
_WEB_ADDRESS_RULE = (
    "must be http or https with a host and an optional path, or a path that starts with / such "
    "as /grafana, of at most 200 characters, "
    "with no user name, query, fragment, white space or control character"
)
# A path of the page's own origin: segments of plain characters, none that starts with a dot.
_WEB_PATH = re.compile(r"(/[A-Za-z0-9_-][A-Za-z0-9._~-]*)+/?")
# D6.1-26: a name on the page's allow-list of hosts is localhost or an IPv4 address of the loopback
# or of a private range.
_ALLOWED_HOSTS_RULE = (
    "must be names with commas: localhost or an IPv4 address of the loopback or of a private range"
)
_ALLOWED_HOSTS_OUTSIDE = "must be empty outside the package's image"

Backend = Literal["openai-compatible", "stand-in"]


def _plain_web_address(url: str) -> str:
    """An http or https URL with a host and at most a path, or a path of the page's own origin,
    without its closing slash.

    Any other value raises a ValueError with one fixed sentence, so no part of it is in the message.
    """
    # The raw text first: urlsplit drops tabs and line breaks without a word.
    if len(url) > _WEB_ADDRESS_MAX_CHARS or " " in url or not url.isprintable():
        raise ValueError(_WEB_ADDRESS_RULE)
    if url.startswith("/"):
        if not _WEB_PATH.fullmatch(url):
            raise ValueError(_WEB_ADDRESS_RULE)
        return url.rstrip("/")
    try:
        parts = urlsplit(url)
        _ = parts.port  # a port that is not a number up to 65535 raises ValueError here
    except ValueError:
        raise ValueError(_WEB_ADDRESS_RULE) from None
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or "@" in parts.netloc
        or "?" in url
        or "#" in url
    ):
        raise ValueError(_WEB_ADDRESS_RULE)
    return url.rstrip("/")


class ConfigError(Exception):
    """The configuration cannot be used. The message names variables, never their values."""


class Settings(BaseSettings):
    """Every setting of the development setup. Build it with ``load_settings()``."""

    model_config = SettingsConfigDict(
        env_prefix="GOVRAG_",
        env_ignore_empty=True,
        extra="ignore",
        env_file=None,
        hide_input_in_errors=True,
    )

    # D6.1-08: the package's own profile has the rules of dev (the stand-ins are for test only).
    profile: Literal["dev", "test", "package"] = "dev"

    # The development defaults are the runner route's values (compose.runner.yaml): Docker Model
    # Runner on this Mac, with the package's two models.
    chat_backend: Backend = "openai-compatible"
    chat_base_url: str = MODEL_RUNNER_URL
    chat_model: str = "govrag/gemma-4-26b-a4b-it:q4_k_m"
    chat_max_tokens: int = 1024
    chat_max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    chat_timeout_s: float = 120.0
    # The client's own repeats of a failed request; the package sets 0 (D6.1-20): a repeat after a
    # time limit would queue the same work again on a server with one slot.
    chat_max_retries: int = Field(default=2, ge=0, le=5)
    # Sent as ``reasoning_effort`` to the back end openai-compatible only, for a server whose model
    # thinks unless told otherwise (Model Runner or LM Studio with gemma: "none"). Unset sends
    # nothing, as the package's CPU route needs.
    chat_reasoning_effort: str | None = None
    # For a server that wants a key: sent as the bearer token. Unset sends NO_KEY.
    chat_api_key: SecretStr | None = None

    embed_backend: Backend = "openai-compatible"
    embed_base_url: str = MODEL_RUNNER_URL
    embed_model: str = "govrag/bge-m3:q8_0"
    embed_api_key: SecretStr | None = None
    embed_dim: int = 1024
    embed_request_token_limit: int = 8192
    embed_token_budget: int = 6000
    embed_chars_per_token: float = 3.0
    embed_batch_max_texts: int = 12
    # At least one request: D4-30's retry loop makes none with 0 attempts (ruling 193).
    embed_max_attempts: int = Field(default=6, ge=1)
    embed_backoff_s: float = 10.0

    dummy_port: int = 18080
    doctoral_mock_port: int = Field(default=8090, ge=1, le=65535)
    # Where the API reports to: 127.0.0.1, or in the package's image the mock's service name
    # (D6.1-30).
    doctoral_mock_host: str = net.BIND_HOST
    # D6-10: with "on", govrag api serve reports each run's steps to the mock doctoral runtime.
    doctoral_mock_reports: Literal["on", "off"] = "off"

    telemetry: Literal["on", "off"] = "on"
    otel_endpoint: str = OTEL_ENDPOINT

    # Phase 4. The schema that holds the corpus index; tests use throwaway schemas (D4-13).
    db_schema: str = "public"
    # The corpus snapshot: relative to the directory the command runs in, or absolute.
    corpus_dir: str = Field(default="data/corpus", min_length=1)
    # Chunking (D4-06, D4-25): at most chunk_max_words; a new chunk at a heading once the current
    # one has chunk_heading_break_words; a piece under chunk_min_words joins the one before.
    chunk_max_words: int = Field(default=250, ge=50, le=1000)
    chunk_heading_break_words: int = Field(default=100, ge=1)
    chunk_min_words: int = Field(default=40, ge=1)
    # Retrieval (D4-15): the k nearest, at most n passages kept, and the similarity floor. The
    # floor was measured on the development index on 2026-12-13 by D4-15's rule (the lowest
    # similarity of an expected page in the top 5, minus 0.02, rounded down to two decimals).
    # RagSettings itself keeps 0, no floor unless given.
    rag_top_k: int = Field(default=8, ge=1, le=50)
    rag_max_passages: int = Field(default=5, ge=1)
    rag_min_similarity: float = Field(default=0.58, ge=-1.0, le=1.0)

    # Phase 5. The workflow's limits, counted per run (D5-16); a round is one pass through verify.
    agent_max_question_chars: int = Field(default=1000, ge=1, le=10000)
    agent_max_tasks: int = Field(default=4, ge=1, le=10)
    agent_max_rounds: int = Field(default=6, ge=1, le=50)
    # At least 2: one model call is always kept back for the answer.
    agent_max_model_calls: int = Field(default=10, ge=2, le=100)
    agent_max_tool_calls: int = Field(default=4, ge=1, le=50)
    agent_max_evidence: int = Field(default=6, ge=1, le=20)
    # The attempts of a tool task whose error is marked retryable (D5-10 names no figure).
    agent_max_task_attempts: int = Field(default=2, ge=1, le=5)
    # The output cap of each short call, in tokens (D5-07).
    agent_intent_max_tokens: int = Field(default=100, ge=16, le=4096)
    agent_plan_max_tokens: int = Field(default=300, ge=16, le=4096)
    agent_grade_max_tokens: int = Field(default=100, ge=16, le=4096)
    agent_answer_max_tokens: int = Field(default=500, ge=16, le=4096)
    # The seed of every chat request; -1 sends none. An empty value counts as unset, so it
    # cannot switch the seed off.
    chat_seed: int = Field(default=42, ge=-1)
    # The API (D5-17). The host accepts the loopback only (D2-09).
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    # Phase 6. The interface: the port Streamlit listens on, on 127.0.0.1 (D6-14).
    ui_port: int = Field(default=8501, ge=1, le=65535)
    # The API the page sends its questions to: plain http to 127.0.0.1 with a port (D6-13); in the
    # package's image also one service name (D6.1-07).
    ui_api_url: str = "http://127.0.0.1:8000"
    # The base of the page's Grafana links; none: the page's own host, port 13000 (D6-11). A path
    # such as /grafana leads to the host that the visitor used (D6.1-26).
    ui_grafana_url: str | None = None
    # The Host names the page accepts, with commas; used in the package's image only (D6.1-26).
    ui_allowed_hosts: Annotated[list[str], NoDecode] = Field(default_factory=list)

    postgres_host: str = Field(default="127.0.0.1", validation_alias="POSTGRES_HOST")
    postgres_port: int = Field(default=15432, validation_alias="POSTGRES_PORT")
    postgres_user: str = Field(default="govrag", validation_alias="POSTGRES_USER")
    postgres_db: str = Field(default="govrag", validation_alias="POSTGRES_DB")
    postgres_password: SecretStr | None = Field(default=None, validation_alias="POSTGRES_PASSWORD")

    @field_validator("otel_endpoint")
    @classmethod
    def _otel_endpoint_on_the_loopback(cls, url: str) -> str:
        # D2 and D3-02: telemetry goes to lgtm on 127.0.0.1, or in the package's image to the
        # service lgtm (D6.1-07). Never to a host on the internet.
        return net.check_service_url(url)

    @field_validator("doctoral_mock_host")
    @classmethod
    def _doctoral_mock_host_is_the_loopback_or_a_service(cls, host: str) -> str:
        return net.check_service_label(host)

    @field_validator("db_schema")
    @classmethod
    def _a_plain_schema_name(cls, name: str) -> str:
        # The name goes into SQL through psycopg.sql.Identifier only; this rule keeps it plain.
        # One message for every refusal, so that no part of the value is ever in it.
        if (
            not _SCHEMA_NAME.fullmatch(name)
            or name.startswith("pg_")
            or name == "information_schema"
        ):
            raise ValueError(_SCHEMA_RULE)
        return name

    @field_validator("api_host")
    @classmethod
    def _api_host_on_the_loopback(cls, host: str) -> str:
        # D2-09: every GovRAG server binds 127.0.0.1; serving the API elsewhere is out of scope.
        if host != "127.0.0.1":
            raise ValueError("must be 127.0.0.1: the API listens on the loopback only")
        return host

    @field_validator("ui_api_url")
    @classmethod
    def _ui_api_url_on_the_loopback(cls, url: str) -> str:
        # D6-13: the page sends its questions to the API on 127.0.0.1, or in the package's image to
        # the service api (D6.1-07).
        return net.check_service_url(url)

    @field_validator("ui_grafana_url")
    @classmethod
    def _ui_grafana_url_plain(cls, url: str | None) -> str | None:
        # D6-11: any host, as Phase 6.1 sets the proxy's; the value only shapes the page's links.
        return None if url is None else _plain_web_address(url)

    @field_validator("ui_allowed_hosts", mode="before")
    @classmethod
    def _split_the_allowed_hosts(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",")]
        return value

    @field_validator("ui_allowed_hosts")
    @classmethod
    def _the_allowed_hosts_are_private_names(cls, hosts: list[str]) -> list[str]:
        # T-6.1-21: a list of names only, never a wildcard, a public address or a dotted name.
        if hosts and not net.in_package_image():
            raise ValueError(_ALLOWED_HOSTS_OUTSIDE)
        if not all(_an_allowed_host(host) for host in hosts):
            raise ValueError(_ALLOWED_HOSTS_RULE)
        return hosts

    @model_validator(mode="after")
    def _check_the_bounds_between_settings(self) -> Settings:
        if not self.chunk_min_words < self.chunk_heading_break_words:
            raise ValueError(
                "GOVRAG_CHUNK_MIN_WORDS must be less than GOVRAG_CHUNK_HEADING_BREAK_WORDS"
            )
        if not self.chunk_heading_break_words <= self.chunk_max_words:
            raise ValueError(
                "GOVRAG_CHUNK_HEADING_BREAK_WORDS must not be more than GOVRAG_CHUNK_MAX_WORDS"
            )
        if not self.rag_max_passages <= self.rag_top_k:
            raise ValueError("GOVRAG_RAG_MAX_PASSAGES must not be more than GOVRAG_RAG_TOP_K")
        return self

    @model_validator(mode="after")
    def _check_back_ends(self) -> Settings:
        for part, backend in (("CHAT", self.chat_backend), ("EMBED", self.embed_backend)):
            if backend == "stand-in" and self.profile != "test":
                raise ValueError(
                    f"GOVRAG_{part}_BACKEND=stand-in: the stand-in models are for tests only: "
                    "set GOVRAG_PROFILE=test"
                )
        return self

    @classmethod
    def env_names(cls) -> dict[str, str]:
        """Field name to environment variable name, for every field."""
        prefix = cls.model_config.get("env_prefix", "")
        names = {}
        for name, field in cls.model_fields.items():
            alias = field.validation_alias
            names[name] = alias if isinstance(alias, str) else f"{prefix}{name}".upper()
        return names

    def postgres_password_value(self) -> str:
        return _reveal(self.postgres_password, "POSTGRES_PASSWORD")

    def chat_bearer(self) -> str:
        """The chat server's key as the bearer token; the fixed token NO_KEY when none is set."""
        return _optional_key(self.chat_api_key, "GOVRAG_CHAT_API_KEY")

    def embed_bearer(self) -> str:
        return _optional_key(self.embed_api_key, "GOVRAG_EMBED_API_KEY")


def _an_allowed_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        address = ipaddress.IPv4Address(host)
    except ValueError:
        return False
    first, second = address.packed[0], address.packed[1]
    # The loopback (127), and the private ranges 10, 172.16 to 172.31 and 192.168.
    private = (
        first in (10, 127) or (first == 172 and 16 <= second <= 31) or (first, second) == (192, 168)
    )
    return str(address) == host and private


def _reveal(secret: SecretStr | None, name: str) -> str:
    if secret is None:
        raise ConfigError(f"{name} is not set: {_DOTENVX_HINT}")
    value = secret.get_secret_value()
    if value.startswith("encrypted:"):
        raise ConfigError(f"{name} is still encrypted: {_DOTENVX_HINT}")
    return value


def _optional_key(secret: SecretStr | None, name: str) -> str:
    return NO_KEY if secret is None else _reveal(secret, name)


def load_settings() -> Settings:
    """Build the settings; a problem becomes one ``ConfigError`` that names variables only."""
    try:
        return Settings()
    except ValidationError as error:
        problems = [
            _describe(item["loc"], item["msg"])
            for item in error.errors(include_url=False, include_context=False, include_input=False)
        ]
    # Raised outside the except block, so the ValidationError (which holds the input) is not
    # chained to it.
    raise ConfigError("; ".join(problems))


def _describe(loc: tuple[int | str, ...], msg: str) -> str:
    msg = msg.removeprefix("Value error, ")
    if not loc:
        return msg
    names = Settings.env_names()
    key = str(loc[0])
    return f"{names.get(key, key)}: {msg}"
