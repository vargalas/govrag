"""The chat model (D2-05): ChatOpenAI, aimed at any OpenAI-compatible server.

The bearer token is ``GOVRAG_CHAT_API_KEY`` when that is set, else the fixed token ``not-needed``
(P-06). The client always uses the Chat Completions API (P-11), and every reply's origin is
checked (P-08, P-12). Every request carries the seed of ``GOVRAG_CHAT_SEED``, unless that setting
is -1 (D5-07). The back end ``openai-compatible`` also carries ``reasoning_effort`` when
``GOVRAG_CHAT_REASONING_EFFORT`` is set.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import openai
from langchain_core.outputs import ChatResult
from langchain_openai import ChatOpenAI

from govrag.guard import check_reply_origin, reported_model
from govrag.llm import keep_langsmith_apart, refuse_foreign_openai_env
from govrag.llm.cost import CostCallback, CostMeter

if TYPE_CHECKING:
    from govrag.config import Settings


def _reply_field(response: Mapping[str, Any] | openai.BaseModel, name: str) -> Any:
    """A top-level field of a raw reply; unknown fields of an SDK object are in model_extra."""
    if isinstance(response, Mapping):
        return response.get(name)
    if name in type(response).model_fields:
        return getattr(response, name, None)
    extra = response.model_extra or {}
    return extra.get(name)


class GovragChatOpenAI(ChatOpenAI):
    """ChatOpenAI that keeps the ``provider`` that a reply names, if it names one, and checks every
    reply (P-12).

    A reply that names a file path as its model, as a local model server does, is read as the
    model the call asked for (``reported_model``).
    """

    govrag_profile: str = "dev"

    def _create_chat_result(
        self,
        response: dict | openai.BaseModel,
        generation_info: dict | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        # The origin check reads the reply itself; the name is replaced after it (reported_model).
        check_reply_origin(
            model=_reply_field(response, "model"),
            system_fingerprint=_reply_field(response, "system_fingerprint"),
            profile=self.govrag_profile,
        )
        provider = _reply_field(response, "provider")
        if result.llm_output is not None:
            if provider is not None:
                result.llm_output["provider"] = provider
            # Becomes the message's response_metadata, where every reader finds the model name.
            result.llm_output["model_name"] = reported_model(
                result.llm_output.get("model_name"), self.model_name
            )
        return result


def chat_extra_body(settings: Settings, *, max_tokens: int | None = None) -> dict[str, Any]:
    """The fields that travel in ``extra_body``: the reasoning effort when it is set, and the cap
    as ``max_tokens``."""
    body: dict[str, Any] = {}
    if settings.chat_backend == "openai-compatible" and settings.chat_reasoning_effort:
        body["reasoning_effort"] = settings.chat_reasoning_effort
    if settings.chat_max_tokens_field == "max_tokens":
        # ChatOpenAI renames its own max_tokens to max_completion_tokens (P-10).
        body["max_tokens"] = settings.chat_max_tokens if max_tokens is None else max_tokens
    return body


def build_chat_model(
    settings: Settings,
    *,
    meter: CostMeter | None = None,
    max_tokens: int | None = None,
) -> GovragChatOpenAI:
    """The chat model of the configured back end; ``meter`` receives every call's cost."""
    refuse_foreign_openai_env()
    keep_langsmith_apart()
    cap = settings.chat_max_tokens if max_tokens is None else max_tokens
    own_cap = (
        {"max_tokens": cap} if settings.chat_max_tokens_field == "max_completion_tokens" else {}
    )
    seed = {"seed": settings.chat_seed} if settings.chat_seed != -1 else {}
    return GovragChatOpenAI(
        model=settings.chat_model,
        base_url=settings.chat_base_url,
        api_key=settings.chat_bearer(),
        use_responses_api=False,
        temperature=0,
        timeout=settings.chat_timeout_s,
        max_retries=settings.chat_max_retries,
        extra_body=chat_extra_body(settings, max_tokens=max_tokens),
        govrag_profile=settings.profile,
        callbacks=[CostCallback(meter)] if meter is not None else None,
        **own_cap,
        **seed,
    )
