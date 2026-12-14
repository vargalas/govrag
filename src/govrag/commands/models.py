"""``govrag models check``: one chat call and one embeddings call through the configured back
ends (D2-10, P-15).

This is the only module of the model code that prints. A failure in one part does not stop the
other, and each failure is one line of our own wording: the text of an SDK exception can quote a
server's reply and is never printed. A cost is shown only when the server's reply reports one.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from govrag.cli import CommandError, hand_over_traces

if TYPE_CHECKING:
    from govrag.config import Settings
    from govrag.llm.cost import CostMeter
    from govrag.telemetry import SpanFields, Telemetry

CHAT_PROMPT = "Reply with the single word: ready"
CHAT_MAX_TOKENS = 32
EMBED_TEXT = "GovRAG embedding check."
NOT_IN_REPLY = "not in the reply"


def register(subparsers: argparse._SubParsersAction) -> None:
    models = subparsers.add_parser("models", help="the chat and embedding models")
    actions = models.add_subparsers(title="actions", metavar="<action>")
    actions.required = True
    check = actions.add_parser(
        "check",
        help="one chat call and one embeddings call through the configured back ends",
    )
    check.set_defaults(func=_check)


def _check(args: argparse.Namespace) -> int:
    from govrag import telemetry
    from govrag.config import ConfigError, load_settings
    from govrag.llm.cost import CostMeter

    try:
        settings = load_settings()
        settings.chat_bearer()
        settings.embed_bearer()
        run_telemetry = telemetry.start("cli", settings, metrics=False)
    except ConfigError as error:
        raise CommandError(str(error)) from None

    meter = CostMeter()
    code = 1
    try:
        with run_telemetry.command("models.check") as run:
            chat_ok = _chat(settings, meter, run_telemetry)
            embeddings_ok = _embeddings(settings, meter, run_telemetry)
            code = 0 if chat_ok and embeddings_ok else 1
            run.outcome = "ok" if code == 0 else "failed"
    finally:
        run_telemetry.shutdown()
        # Sends the trace of this short command before the process ends (D2-08). When the
        # tracing endpoint did not take it in time, or an interrupt came during the wait, the CLI
        # entry ends the process at once, also when an exception is on its way out (plan check
        # M8; rulings 111, 186 and 188; RC-4).
        hand_over_traces()
    return code


# --- the two parts -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Answer:
    """A model call's result, printed after its span has ended.

    The record times the model call alone, and the span also covers building the client.
    """

    name: str
    latency: float
    provider: str | None
    middle: tuple[str, ...]
    cost: str
    errors: tuple[str, ...]


def _chat(settings: Settings, meter: CostMeter, telemetry: Telemetry) -> bool:
    with telemetry.span("model.call") as call:
        answer = _chat_call(settings, meter, telemetry, call)
    if answer is None:
        return False
    return _report("chat", answer)


def _chat_call(
    settings: Settings, meter: CostMeter, telemetry: Telemetry, call: SpanFields
) -> _Answer | None:
    from govrag.llm.chat import build_chat_model
    from govrag.llm.cost import reported_cost

    recorded = _recorded_model(settings.chat_backend, settings.chat_model)
    started = time.perf_counter()
    try:
        model = build_chat_model(settings, meter=meter, max_tokens=CHAT_MAX_TOKENS)
        started = time.perf_counter()
        reply = model.invoke(CHAT_PROMPT)
        latency = time.perf_counter() - started
    except Exception as error:
        _record_call(telemetry, call, "chat", recorded, _since(started), error=error)
        _error("chat", _describe(error))
        return None

    metadata: dict[str, Any] = dict(reply.response_metadata or {})
    usage = metadata.get("token_usage") or {}
    provider = _clean(metadata.get("provider"))
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    tokens = (
        f"tokens {prompt_tokens} in, {completion_tokens} out"
        if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
        else f"tokens {NOT_IN_REPLY}"
    )
    cost = reported_cost(usage)
    answered = metadata.get("model_name")
    _record_call(
        telemetry,
        call,
        "chat",
        answered if isinstance(answered, str) and answered else recorded,
        _milliseconds(latency),
        provider=provider,
        cost=cost,
        outcome="ok",
    )
    return _Answer(
        name=_clean(answered) or settings.chat_model,
        latency=latency,
        provider=provider,
        middle=(tokens,),
        cost=f"cost ${cost:.8f}" if cost is not None else f"cost {NOT_IN_REPLY}",
        errors=(),
    )


def _embeddings(settings: Settings, meter: CostMeter, telemetry: Telemetry) -> bool:
    with telemetry.span("model.call") as call:
        answer = _embeddings_call(settings, meter, telemetry, call)
    if answer is None:
        return False
    return _report("embeddings", answer)


def _embeddings_call(
    settings: Settings, meter: CostMeter, telemetry: Telemetry, call: SpanFields
) -> _Answer | None:
    from govrag.llm.embeddings import build_embeddings

    recorded = _recorded_model(settings.embed_backend, settings.embed_model)
    cost_before = meter.total_cost
    without_cost_before = meter.calls_without_cost
    started = time.perf_counter()
    try:
        client = build_embeddings(settings, meter=meter)
        started = time.perf_counter()
        vector = client.embed_query(EMBED_TEXT)
        latency = time.perf_counter() - started
    except Exception as error:
        _record_call(telemetry, call, "embeddings", recorded, _since(started), error=error)
        _error("embeddings", _describe(error))
        return None

    provider = _clean(client.last_provider)
    seen = client.max_request_tokens_seen
    tokens = f"tokens {seen}" if seen > 0 else f"tokens {NOT_IN_REPLY}"
    size = f"vector size {len(vector)}"
    without_cost = meter.calls_without_cost > without_cost_before
    cost = None if without_cost else meter.total_cost - cost_before
    wrong_size = len(vector) != settings.embed_dim
    _record_call(
        telemetry,
        call,
        "embeddings",
        client.last_model or recorded,
        _milliseconds(latency),
        provider=provider,
        cost=cost,
        outcome="wrong-size" if wrong_size else "ok",
    )
    errors = []
    if wrong_size:
        errors.append(f"the vector has {len(vector)} numbers; expected {settings.embed_dim}")
    return _Answer(
        name=settings.embed_model,
        latency=latency,
        provider=provider,
        middle=(size, tokens),
        cost=f"cost {NOT_IN_REPLY}" if cost is None else f"cost ${cost:.8f}",
        errors=tuple(errors),
    )


def _report(part: str, answer: _Answer) -> bool:
    """The printed line of one model call."""
    parts = [
        f"provider {answer.provider}" if answer.provider else f"provider {NOT_IN_REPLY}",
        f"quantisation {NOT_IN_REPLY}",
        f"latency {answer.latency:.2f} s",
        *answer.middle,
        answer.cost,
    ]
    print(" | ".join([f"{part}: model {answer.name}", *parts]), flush=True)
    for text in answer.errors:
        _error(part, text)
    return not answer.errors


def _recorded_model(backend: str, configured: str) -> str:
    """The name a call is recorded under: a stand-in reply never counts as the real model's."""
    from govrag.guard import STAND_IN_MODEL

    return STAND_IN_MODEL if backend == "stand-in" else configured


def _milliseconds(seconds: float) -> float:
    return round(seconds * 1000, 3)


def _since(started: float) -> float:
    return _milliseconds(time.perf_counter() - started)


def _record_call(
    telemetry: Telemetry,
    call: SpanFields,
    step: str,
    model: str,
    duration_ms: float,
    *,
    provider: str | None = None,
    cost: float | None = None,
    outcome: str = "failed",
    error: Exception | None = None,
) -> None:
    """The model call's span fields and its ``model.call`` event: names and numbers, no text.

    ``duration_ms`` times the model call alone.
    """
    from govrag.telemetry import label

    fields = {
        "step": step,
        "model": label(model),
        "provider": label(provider) if provider else None,
        "outcome": outcome,
        "error_type": label(type(error).__name__) if error is not None else None,
        "cost_usd": cost,
    }
    call.set(**fields)
    if outcome != "ok":
        call.mark_error()
    telemetry.event(
        "model.call",
        level="info" if outcome == "ok" else "error",
        duration_ms=duration_ms,
        **fields,
    )


# --- wording -------------------------------------------------------------------------------------


def _describe(error: Exception) -> str:
    """One line in our own wording; the SDK's text, which may quote a server, is never shown."""
    import openai

    from govrag.config import ConfigError
    from govrag.guard import StandInError
    from govrag.llm.embeddings import EmbeddingError

    if isinstance(error, StandInError | EmbeddingError | ConfigError):
        return str(error)
    if isinstance(error, openai.AuthenticationError):
        return f"the model server refused the key (HTTP {error.status_code})"
    if isinstance(error, openai.NotFoundError):
        return "the model server answered HTTP 404: check the address and the model name"
    if isinstance(error, openai.RateLimitError):
        return "the provider was busy (HTTP 429)"
    if isinstance(error, openai.APIStatusError):
        return f"HTTP {error.status_code}"
    if isinstance(error, openai.APIConnectionError):
        return "no answer from the model server"
    return f"stopped by {type(error).__name__}"


def _clean(value: object) -> str | None:
    """A name from a reply, shown on the terminal: printable, at most 80 characters."""
    if not isinstance(value, str):
        return None
    text = "".join(char for char in value if char.isprintable())[:80].strip()
    return text or None


def _error(part: str, text: str) -> None:
    print(f"error: {part}: {text}", file=sys.stderr, flush=True)
