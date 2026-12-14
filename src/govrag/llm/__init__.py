"""The model clients (D2-05): chat through ChatOpenAI, embeddings through the openai SDK.

Both speak the OpenAI API, so the same code reaches Docker Model Runner, the llama.cpp servers
of Phase 6.1 and a reviewer's own server by configuration alone.
"""

from __future__ import annotations

import os

from govrag.config import ConfigError

# The OpenAI client sends these to the model provider as headers when they are set (P-11).
FOREIGN_OPENAI_NAMES = ("OPENAI_ORG_ID", "OPENAI_ORGANIZATION", "OPENAI_PROJECT_ID")
# langsmith reads each switch as LANGSMITH_<name> or LANGCHAIN_<name> (langsmith.utils.get_env_var).
_LANGSMITH_PREFIXES = ("LANGSMITH", "LANGCHAIN")
LANGSMITH_OTEL_SWITCHES = tuple(
    f"{p}_{n}" for p in _LANGSMITH_PREFIXES for n in ("OTEL_ENABLED", "OTEL_ONLY")
)
LANGSMITH_MODES = tuple(f"{p}_TRACING_MODE" for p in _LANGSMITH_PREFIXES)
_OFF_WORDS = ("", "false", "0", "no", "off")


def keep_langsmith_apart() -> None:
    """Stop when langsmith would export its runs, prompt text included, through OpenTelemetry.

    Its OpenTelemetry modes send to an ``OTEL_`` endpoint or to LangSmith on their own, and
    LangSmith stays apart from GovRAG's telemetry (OBS-04). Called where the model clients are
    built and by ``telemetry.start``, whatever GOVRAG_TELEMETRY says (Fable verifier of Phase 3,
    minor 8): a caller that never starts GovRAG's telemetry is covered too.
    """
    for name in LANGSMITH_OTEL_SWITCHES:
        if os.environ.get(name, "").strip().lower() not in _OFF_WORDS:
            raise ConfigError(
                f"{name} would send LangSmith's runs through OpenTelemetry, and LangSmith stays "
                "apart from GovRAG's telemetry (OBS-04): unset it"
            )
    for name in LANGSMITH_MODES:
        if os.environ.get(name, "").strip().lower() not in ("", "langsmith"):
            raise ConfigError(
                f"{name} must be langsmith or unset: the other modes send LangSmith's runs "
                "through OpenTelemetry, and LangSmith stays apart from GovRAG's telemetry (OBS-04)"
            )


def refuse_foreign_openai_env() -> None:
    """Stop when the shell holds an OpenAI id that the client would pass on to the provider."""
    for name in FOREIGN_OPENAI_NAMES:
        if name in os.environ:
            raise ConfigError(
                f"{name} is set in this shell. GovRAG does not use it, and the OpenAI client "
                "would send it to the model provider: unset it"
            )
