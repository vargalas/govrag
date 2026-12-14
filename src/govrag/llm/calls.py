"""The workflow's short calls: one wrapper, its transport, the call budget and the schema check.

Every model call of the workflow goes through ``ShortCalls`` (D5-07). A decision call (intent,
plan, grade) is one message with a strict JSON schema as its reply format; the answer is a text
call. The wrapper counts each call against the run's ``CallBudget`` before it is sent, keeps one
call back for the answer, records one ``model.call`` event per call under the log rule (D5-22) and
one entry per call for the run record (S5-03), checks the reply, and asks once more after a failed
reply. A reply's text never reaches an event, an error or a ``problem``: they name the kind of
fault only.

``ChatTransport`` sends through ``build_chat_model``, so the key, the cap, the seed and the
origin check apply to every call. An error of the client ends the run as ``ModelUnavailable`` with
the error's class name; nothing is switched to a stand-in.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import openai

from govrag.guard import (
    STAND_IN_MODEL,
    StandInError,
    carries_stand_in_marker,
    check_reply_origin,
    reported_model,
)
from govrag.llm.chat import _reply_field, build_chat_model
from govrag.llm.cost import CostMeter, reported_cost
from govrag.telemetry import disabled, label, milliseconds_since

if TYPE_CHECKING:
    from govrag.config import Settings
    from govrag.llm.chat import GovragChatOpenAI
    from govrag.telemetry import Telemetry

CALL_STEPS = ("intent", "plan", "grade", "synthesise")
FAILURES = ("limit", "cut", "not_json", "schema", "check", "empty")
# One entry of the run record's ``calls`` (S5-03), in this order.
CALL_ENTRY_KEYS = ("step", "model", "provider", "outcome", "cost_usd")
CALL_OUTCOMES = ("ok", "invalid", "failed")

# The keywords of the workflow's schemas, and the types they use; no other is checked.
_KEYWORDS = frozenset(
    {"type", "properties", "required", "additionalProperties", "items", "enum", "maxLength"}
)
_TYPES = {
    "object": "an object",
    "array": "an array",
    "string": "a string",
    "integer": "an integer",
    "boolean": "a boolean",
}
_TOP = "top level"


class ModelUnavailable(Exception):
    """A model endpoint failed in a way that no repeat inside the run can mend."""

    def __init__(self, error_type: str) -> None:
        super().__init__(f"the model endpoint is unavailable ({error_type})")
        # The class name of the error as it was raised, for example OpenAITimeoutError.
        self.error_type = error_type


@dataclass(frozen=True)
class Reply:
    """One reply as the wrapper needs it; the model and the provider as the reply named them.

    A model name that is a file path is the name the call asked for (``reported_model``).
    """

    text: str
    finish_reason: str | None = None
    model: str | None = None
    provider: str | None = None
    cost: float | None = None
    stand_in: bool = False


class Transport(Protocol):
    def send(
        self, prompt: str, *, max_tokens: int, response_format: Mapping[str, Any] | None
    ) -> Reply: ...


@dataclass(frozen=True)
class CallOutcome:
    """What a request to the wrapper gave: a checked value, or the failure and its reason."""

    ok: bool
    value: Any = None  # the checked object, or the text of a text call
    failure: str | None = None  # one of FAILURES
    problem: str | None = None  # the check's own short reason; never text of the reply
    calls: int = 0  # the calls made for this request: 0, 1 or 2
    cut: bool = False  # an accepted text reply was cut at its cap


class CallBudget:
    """The model calls of one run: its limit and the calls used so far."""

    def __init__(self, limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("the call limit must be a whole number of at least 0")
        self._limit = limit
        self._used = 0

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def used(self) -> int:
        return self._used

    @property
    def left(self) -> int:
        return self._limit - self._used

    def take(self) -> None:
        """Count one call."""
        if self.left <= 0:
            raise RuntimeError("no model call is left in this run's budget")
        self._used += 1


def recorded_model(settings: Settings) -> str:
    """The name a call is recorded under when its reply names none: never the real model's for
    the stand-in back end."""
    return STAND_IN_MODEL if settings.chat_backend == "stand-in" else settings.chat_model


def json_schema_format(name: str, schema: Mapping[str, Any]) -> dict[str, Any]:
    """The reply format of a decision call: the schema, strict (D5-07)."""
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}


def schema_problem(value: Any, schema: Mapping[str, Any]) -> str | None:
    """The first fault of ``value`` against ``schema``, as ``<key>: <rule>``; None when it fits.

    The keywords checked are the workflow's: ``type`` (object, array, string, integer, boolean),
    ``properties``, ``required``, ``additionalProperties`` false, ``items``, ``enum`` and
    ``maxLength``. A schema with any other keyword raises ``ValueError``, whatever the value. A
    boolean is not an integer. The reason names a key of the schema and the rule, and never a value
    or a key of the object checked.
    """
    _check_schema(schema)
    return _problem(value, schema, "")


def _check_schema(node: object) -> None:
    """Refuse a schema that uses anything but the keywords this module checks."""
    if not isinstance(node, Mapping):
        raise ValueError("a schema and each schema inside it must be an object")
    unknown = sorted(str(keyword) for keyword in node if keyword not in _KEYWORDS)
    if unknown:
        raise ValueError(
            f"the schema uses {', '.join(unknown)}, which the short-call check does not support"
        )
    # One type per schema: a list of types (a nullable field) is refused, not checked by halves.
    if "type" in node and not (isinstance(node["type"], str) and node["type"] in _TYPES):
        raise ValueError(f"type must be one of {', '.join(_TYPES)}")
    properties = node.get("properties", {})
    if not isinstance(properties, Mapping):
        raise ValueError("properties must map each key to a schema")
    for inner in properties.values():
        _check_schema(inner)
    required = node.get("required", [])
    if not isinstance(required, list) or not all(isinstance(key, str) for key in required):
        raise ValueError("required must be a list of keys")
    if any(key not in properties for key in required):
        raise ValueError("required names a key that properties does not define")
    if "additionalProperties" in node and node["additionalProperties"] is not False:
        raise ValueError("additionalProperties is supported as false only")
    if "items" in node:
        _check_schema(node["items"])
    if "enum" in node and not (isinstance(node["enum"], list) and node["enum"]):
        raise ValueError("enum must be a non-empty list")
    if "maxLength" in node:
        length = node["maxLength"]
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("maxLength must be a whole number of at least 0")


def _is_type(value: object, kind: str) -> bool:
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, bool)


def _same(value: object, allowed: object) -> bool:
    # 1 is not True, and 0 is not False.
    return type(value) is type(allowed) and value == allowed


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _problem(value: object, node: Mapping[str, Any], path: str) -> str | None:
    where = path or _TOP
    kind = node.get("type")
    if kind is not None and not _is_type(value, kind):
        return f"{where}: not {_TYPES[kind]}"
    if "enum" in node and not any(_same(value, allowed) for allowed in node["enum"]):
        return f"{where}: not one of the allowed values"
    if isinstance(value, str) and "maxLength" in node and len(value) > node["maxLength"]:
        return f"{where}: longer than {node['maxLength']} characters"
    if isinstance(value, dict):
        properties = node.get("properties", {})
        for key in node.get("required", []):
            if key not in value:
                return f"{_join(path, key)}: required but missing"
        # The extra key itself is reply text: the reason names the object that holds it.
        if node.get("additionalProperties") is False and any(k not in properties for k in value):
            return f"{where}: holds a key that the schema does not allow"
        for key, inner in properties.items():
            if key in value and (found := _problem(value[key], inner, _join(path, key))):
                return found
    if isinstance(value, list) and "items" in node:
        for index, item in enumerate(value):
            if found := _problem(item, node["items"], f"{path}[{index}]"):
                return found
    return None


def _refuse_constant(name: str) -> None:
    raise ValueError("NaN and Infinity are not JSON")


def _json_object(text: str) -> dict[str, Any] | None:
    """The reply as one JSON object, or None."""
    try:
        value = json.loads(text, parse_constant=_refuse_constant)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


@dataclass(frozen=True)
class _Verdict:
    ok: bool
    value: Any = None
    failure: str | None = None
    problem: str | None = None
    cut: bool = False


class ShortCalls:
    """The one door of the workflow's model calls (D5-07)."""

    def __init__(
        self,
        *,
        transport: Transport,
        budget: CallBudget,
        model_name: str,
        telemetry: Telemetry | None = None,
    ) -> None:
        self._transport = transport
        self._budget = budget
        # The name an event carries when the reply names no model (recorded_model).
        self._model_name = model_name
        self._telemetry = telemetry if telemetry is not None else disabled("agent")
        self._stand_in = False
        self._log: list[dict[str, Any]] = []

    @property
    def stand_in(self) -> bool:
        """Whether a reply of this run carried the stand-in marker."""
        return self._stand_in

    @property
    def call_log(self) -> list[dict[str, Any]]:
        """A copy of the entries for the run record, one per call that was sent, in order."""
        return [dict(entry) for entry in self._log]

    def ask_json(
        self,
        step: str,
        prompt: str,
        *,
        name: str,
        schema: Mapping[str, Any],
        max_tokens: int,
        check: Callable[[Any], str | None] | None = None,
        reserve: int = 1,
    ) -> CallOutcome:
        """An object that fits ``schema`` and passes ``check``, or the failure.

        Nothing is sent while ``reserve`` calls or fewer are left: by default one call is kept
        back for the answer.
        """
        _check_step(step)
        _check_reserve(reserve)
        _check_schema(schema)

        def judge(reply: Reply) -> _Verdict:
            if reply.finish_reason == "length":
                return _Verdict(ok=False, failure="cut")
            value = _json_object(reply.text)
            if value is None:
                return _Verdict(ok=False, failure="not_json")
            problem = _problem(value, schema, "")
            if problem is not None:
                return _Verdict(ok=False, failure="schema", problem=problem)
            if check is not None and (reason := check(value)) is not None:
                return _Verdict(ok=False, failure="check", problem=reason)
            return _Verdict(ok=True, value=value)

        return self._ask(
            step,
            prompt,
            max_tokens=max_tokens,
            response_format=json_schema_format(name, schema),
            judge=judge,
            reserve=reserve,
        )

    def ask_text(
        self,
        step: str,
        prompt: str,
        *,
        max_tokens: int,
        check: Callable[[str], str | None] | None = None,
    ) -> CallOutcome:
        """A text that is not blank and passes ``check``, or the failure; it needs one call left.

        A text cut at its cap is accepted, with ``cut`` true.
        """
        _check_step(step)

        def judge(reply: Reply) -> _Verdict:
            if not reply.text.strip():
                return _Verdict(ok=False, failure="empty")
            if check is not None and (reason := check(reply.text)) is not None:
                return _Verdict(ok=False, failure="check", problem=reason)
            return _Verdict(ok=True, value=reply.text, cut=reply.finish_reason == "length")

        return self._ask(
            step, prompt, max_tokens=max_tokens, response_format=None, judge=judge, reserve=0
        )

    def _ask(
        self,
        step: str,
        prompt: str,
        *,
        max_tokens: int,
        response_format: Mapping[str, Any] | None,
        judge: Callable[[Reply], _Verdict],
        reserve: int,
    ) -> CallOutcome:
        calls = 0
        verdict = _Verdict(ok=False, failure="limit")
        # The request, and once more after a failed reply, while the budget allows it.
        for _ in range(2):
            if self._budget.left <= reserve:
                break
            self._budget.take()
            begun = time.perf_counter()
            try:
                reply = self._transport.send(
                    prompt, max_tokens=max_tokens, response_format=response_format
                )
            except ModelUnavailable as error:
                self._record_failed_call(step, error, milliseconds_since(begun))
                raise
            duration_ms = milliseconds_since(begun)
            calls += 1
            if reply.stand_in or carries_stand_in_marker([reply.model]):
                self._stand_in = True
            verdict = judge(reply)
            self._record_reply(step, reply, ok=verdict.ok, duration_ms=duration_ms)
            if verdict.ok:
                return CallOutcome(ok=True, value=verdict.value, calls=calls, cut=verdict.cut)
        return CallOutcome(ok=False, failure=verdict.failure, problem=verdict.problem, calls=calls)

    def _record_reply(self, step: str, reply: Reply, *, ok: bool, duration_ms: float) -> None:
        outcome = "ok" if ok else "invalid"
        # The run record keeps the names as the reply reported them (S5-03), a file path read as
        # the model the call asked for (the transport does that); telemetry gets them through
        # label, under the log rule.
        self._log.append(
            {
                "step": step,
                "model": reply.model or None,
                "provider": reply.provider or None,
                "outcome": outcome,
                "cost_usd": reply.cost,
            }
        )
        self._telemetry.event(
            "model.call",
            level="info" if ok else "warn",
            step=step,
            model=label(reply.model or self._model_name),
            provider=label(reply.provider) if reply.provider else None,
            outcome=outcome,
            duration_ms=duration_ms,
            cost_usd=reply.cost,
        )

    def _record_failed_call(self, step: str, error: ModelUnavailable, duration_ms: float) -> None:
        self._log.append(
            {"step": step, "model": None, "provider": None, "outcome": "failed", "cost_usd": None}
        )
        self._telemetry.event(
            "model.call",
            level="warn",
            step=step,
            model=label(self._model_name),
            outcome="failed",
            error_type=label(error.error_type),
            duration_ms=duration_ms,
        )


def _check_step(step: str) -> None:
    if step not in CALL_STEPS:
        raise ValueError(f"the step of a short call must be one of {', '.join(CALL_STEPS)}")


def _check_reserve(reserve: int) -> None:
    if isinstance(reserve, bool) or not isinstance(reserve, int) or reserve < 0:
        raise ValueError("reserve must be a whole number of at least 0")


class ChatTransport:
    """The real transport: one chat model per output cap, built by ``build_chat_model`` and kept."""

    def __init__(self, settings: Settings, *, meter: CostMeter) -> None:
        self._settings = settings
        self._meter = meter
        self._models: dict[int, GovragChatOpenAI] = {}

    def send(
        self, prompt: str, *, max_tokens: int, response_format: Mapping[str, Any] | None
    ) -> Reply:
        model = self._model(max_tokens)
        try:
            return self._send(model, prompt, response_format)
        except StandInError:
            error_type = "StandInError"
        except openai.APIError as error:
            # langchain-openai's own classes (OpenAIAPIError, OpenAIConnectionError,
            # OpenAITimeoutError, OpenAIAuthenticationError, …) are subclasses of the client's.
            error_type = type(error).__name__
        # Raised outside the handlers, so the client's error, which can hold the request, its
        # headers and the provider's message, is not chained to it.
        raise ModelUnavailable(error_type)

    def _model(self, cap: int) -> GovragChatOpenAI:
        model = self._models.get(cap)
        if model is None:
            model = build_chat_model(self._settings, meter=self._meter, max_tokens=cap)
            self._models[cap] = model
        return model

    def _send(
        self, model: GovragChatOpenAI, prompt: str, response_format: Mapping[str, Any] | None
    ) -> Reply:
        try:
            if response_format is None:
                return _reply_of(model.invoke(prompt))
            return _reply_of(model.invoke(prompt, response_format=dict(response_format)))
        except openai.LengthFinishReasonError as error:
            return self._raised_for(error.completion, "length", keep_text=True)
        except openai.ContentFilterFinishReasonError as error:
            return self._raised_for(error.completion, "content_filter", keep_text=False)

    def _raised_for(self, completion: Any, finish_reason: str, *, keep_text: bool) -> Reply:
        """A reply the client raised for (fact P5-c): checked, metered here, and returned.

        The client raises before its cost callback runs, so without this the cost report would
        lose a call that was paid for.
        """
        if completion is None:
            self._meter.add(cost=None)
            return Reply(text="", finish_reason=finish_reason)
        model = _reply_field(completion, "model")
        fingerprint = _reply_field(completion, "system_fingerprint")
        check_reply_origin(
            model=model, system_fingerprint=fingerprint, profile=self._settings.profile
        )
        cost = reported_cost(getattr(completion, "usage", None))
        self._meter.add(cost=cost)
        text = ""
        choices = getattr(completion, "choices", None) or []
        if keep_text and choices:
            content = choices[0].message.content
            text = content if isinstance(content, str) else ""
        return Reply(
            text=text,
            finish_reason=finish_reason,
            # Read as the model the call asked for when the reply names a file path; the marker
            # test runs on the reply's own name.
            model=_name(reported_model(model, self._settings.chat_model)),
            provider=_name(_reply_field(completion, "provider")),
            cost=cost,
            stand_in=carries_stand_in_marker([model, fingerprint]),
        )


def _name(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _reply_of(message: Any) -> Reply:
    """The fields of a chat reply, read from its ``response_metadata`` (fact P5-c)."""
    metadata = message.response_metadata or {}
    content = message.content
    text = content if isinstance(content, str) else str(message.text)
    model = metadata.get("model_name")
    fingerprint = metadata.get("system_fingerprint")
    return Reply(
        text=text,
        finish_reason=_name(metadata.get("finish_reason")),
        model=_name(model),
        provider=_name(metadata.get("provider")),
        cost=reported_cost(metadata.get("token_usage")),
        stand_in=carries_stand_in_marker([model, fingerprint]),
    )
