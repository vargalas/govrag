"""The embeddings client (D2-05, P-13): a thin layer over the openai SDK's embeddings call.

It implements LangChain's ``Embeddings`` interface. LangChain's ``OpenAIEmbeddings`` is not
used: it tokenises with tiktoken by default, may send token ids, and fetches encodings over the
network. This client sends strings only, asks for floats, keeps every request under the
server's limit, and retries a busy server.
No text is ever logged or put into an error: errors carry indexes, lengths and counts.

Every failure leaves the client as an ``EmbeddingError`` in GovRAG's own words, raised without
the SDK's error or its text, which can quote the server (M7, D4-18 as D4-30 amends it).
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import openai
from langchain_core.embeddings import Embeddings

from govrag.guard import check_reply_origin, reported_model
from govrag.llm import keep_langsmith_apart, refuse_foreign_openai_env
from govrag.llm.cost import CostMeter, reported_cost
from govrag.telemetry import label

if TYPE_CHECKING:
    from govrag.config import Settings


class EmbeddingError(Exception):
    """The embeddings could not be made."""


class EmbeddingInputTooLarge(EmbeddingError):
    """A single text is over the token budget of one request."""


class EmbeddingRateLimited(EmbeddingError):
    """The provider stayed busy for every attempt."""


class EmbeddingDimensionError(EmbeddingError):
    """A vector came back with another number of values than configured."""


class EmbeddingServerError(EmbeddingError):
    """The server failed (HTTP 5xx) at the last attempt."""


class EmbeddingNoAnswer(EmbeddingError):
    """The endpoint gave no answer: no connection after two retries, or a timeout."""


class EmbeddingRefused(EmbeddingError):
    """The endpoint refused the key or the request (HTTP 4xx)."""


# D4-30: a connection error is retried twice, after CONNECTION_WAIT_S and then after twice that
# (1 s, then 2 s), so a refused endpoint is given up within about 3 s. A timeout is not retried.
CONNECTION_RETRIES = 2
CONNECTION_WAIT_S = 1.0


def _no_answer(who: str, unanswered: int) -> str:
    return f"{who} does not answer ({unanswered} attempt{'' if unanswered == 1 else 's'})"


def _finite(value: object) -> bool:
    """A number read from a reply: an int or a float, never a bool, finite as a float."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer beyond the range of a float
        return False


def plan_batches(
    texts: Sequence[str], *, token_budget: int, chars_per_token: float, max_texts: int
) -> list[list[int]]:
    """The indexes of the texts of each request, in order, within both limits."""
    if token_budget < 1 or max_texts < 1 or chars_per_token <= 0:
        raise ValueError("token_budget, max_texts and chars_per_token must be positive")
    batches: list[list[int]] = []
    current: list[int] = []
    current_tokens = 0
    for index, text in enumerate(texts):
        estimate = math.ceil(len(text) / chars_per_token)
        if estimate > token_budget:
            raise EmbeddingInputTooLarge(
                f"text {index} has {len(text)} characters, about {estimate} tokens: "
                f"over the budget of {token_budget} per request"
            )
        if current and (current_tokens + estimate > token_budget or len(current) >= max_texts):
            batches.append(current)
            current, current_tokens = [], 0
        current.append(index)
        current_tokens += estimate
    if current:
        batches.append(current)
    return batches


def _extra(reply: Any, name: str) -> Any:
    extra = getattr(reply, "model_extra", None) or {}
    return extra.get(name)


class GovragEmbeddings(Embeddings):
    """Embeddings from an OpenAI-compatible server.

    ``last_provider``, ``last_model`` and ``last_fingerprint`` are what the last reply reported;
    ``reported`` holds every (model, system fingerprint) pair the replies reported. A writer
    checks those, not the configuration: in the test profile a stand-in's reply passes the reply
    guard (Phase 4, D4-21; Fable verifier of Phase 3, minor 1). ``reported_calls`` counts the
    replies of each of those pairs, for the run record (D4-29). A reported model that is a file
    path, as a local model server reports it, is recorded as the configured model
    (``reported_model``).
    """

    def __init__(
        self,
        *,
        client: openai.OpenAI,
        settings: Settings,
        meter: CostMeter | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._settings = settings
        self._meter = meter
        self._sleep = sleep
        self._lock = threading.Lock()
        self.last_provider: str | None = None
        self.last_model: str | None = None
        self.last_fingerprint: str | None = None
        self.reported: set[tuple[str | None, str | None]] = set()
        self.reported_calls: Counter[tuple[str | None, str | None]] = Counter()
        self.max_request_tokens_seen = 0

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        texts = list(texts)
        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"text {index} is a {type(text).__name__}, not a string")
            if not text.strip():
                raise ValueError(f"text {index} is empty or blank")
        settings = self._settings
        batches = plan_batches(
            texts,
            token_budget=settings.embed_token_budget,
            chars_per_token=settings.embed_chars_per_token,
            max_texts=settings.embed_batch_max_texts,
        )
        vectors: list[list[float]] = [[] for _ in texts]
        for batch in batches:
            reply = self._create([texts[index] for index in batch])
            for position, vector in self._read(reply, count=len(batch)).items():
                vectors[batch[position]] = vector
        return vectors

    def _create(self, inputs: list[str]) -> Any:
        """The request and its retries (D4-18 as D4-30 amends it).

        One loop of at most ``embed_max_attempts`` requests. A busy reply (429) and a server
        failure (5xx) wait ``embed_backoff_s`` times the request's number in the loop. A
        connection error is retried twice, after ``CONNECTION_WAIT_S`` and twice that; a timeout
        is not retried. When the loop runs out, the last failure decides the error. A reply body
        that is not JSON ends the call at once, and so does any other error of the SDK, named by
        its class only.
        """
        settings = self._settings
        who = "the model server"
        attempts = settings.embed_max_attempts
        unanswered = 0  # the requests of this call that got no answer
        last: str | None = None  # the last failure that is retried: busy, server or no answer
        status = 0
        not_json = False  # the reply's body could not be decoded as JSON
        for attempt in range(1, attempts + 1):
            try:
                return self._client.embeddings.create(
                    model=settings.embed_model,
                    input=inputs,
                    encoding_format="float",
                )
            except openai.RateLimitError:
                last = "busy"
            except openai.APIStatusError as error:
                code = error.status_code
                if code >= 500:
                    last, status = "server", code
                elif code in (401, 403):
                    raise EmbeddingRefused(f"{who} refused the key (HTTP {code})") from None
                else:
                    raise EmbeddingRefused(f"{who} refused the request (HTTP {code})") from None
            except openai.APITimeoutError:
                # D4-30: the request has already waited its full timeout, so it is not repeated.
                unanswered += 1
                raise EmbeddingNoAnswer(_no_answer(who, unanswered)) from None
            except openai.APIConnectionError:
                unanswered += 1
                if unanswered > CONNECTION_RETRIES:
                    raise EmbeddingNoAnswer(_no_answer(who, unanswered)) from None
                last = "no answer"
            except (json.JSONDecodeError, UnicodeDecodeError):
                # The session's ruling on M7: the SDK decodes the body of a JSON reply itself, and
                # its decode error holds the whole body, even when its bytes are not UTF-8. The
                # server did answer, so no retry. The error is raised after the loop, so the
                # decode error is not kept as its context.
                not_json = True
                break
            except openai.OpenAIError as error:
                # The session's ruling on M7: no SDK error leaves the client, since its text can
                # quote the server and the request. Its class name passes the log rule's label.
                name = label(type(error).__name__)
                raise EmbeddingError(f"the request to {who} stopped with {name}") from None
            if attempt < attempts:
                if last == "no answer":
                    self._sleep(CONNECTION_WAIT_S * unanswered)
                else:
                    self._sleep(settings.embed_backoff_s * attempt)
        if not_json:  # checked first: a failure retried earlier in the loop does not decide it
            raise EmbeddingError(f"the reply of {who} is not JSON") from None
        if last == "server":
            raise EmbeddingServerError(f"{who} failed for {attempts} attempts (HTTP {status})")
        if last == "no answer":
            raise EmbeddingNoAnswer(_no_answer(who, unanswered))
        raise EmbeddingRateLimited(f"the provider was busy for {attempts} attempts")

    def _read(self, reply: Any, *, count: int) -> dict[int, list[float]]:
        settings = self._settings
        model = getattr(reply, "model", None)
        fingerprint = _extra(reply, "system_fingerprint")
        # The origin check reads the reply itself; the name is replaced after it (reported_model).
        check_reply_origin(model=model, system_fingerprint=fingerprint, profile=settings.profile)
        model = reported_model(model, settings.embed_model)
        if self._meter is not None:
            self._meter.add(cost=reported_cost(getattr(reply, "usage", None)))
        provider = _extra(reply, "provider")
        tokens = getattr(getattr(reply, "usage", None), "prompt_tokens", None)
        with self._lock:
            self.last_model = model if isinstance(model, str) else None
            self.last_fingerprint = fingerprint if isinstance(fingerprint, str) else None
            self.reported.add((self.last_model, self.last_fingerprint))
            self.reported_calls[(self.last_model, self.last_fingerprint)] += 1
            if provider is not None:
                self.last_provider = provider
            if isinstance(tokens, int):
                self.max_request_tokens_seen = max(self.max_request_tokens_seen, tokens)

        data = getattr(reply, "data", None)
        if not isinstance(data, list) or not data:
            raise EmbeddingError("the reply holds no vectors")
        by_index: dict[int, list[float]] = {}
        for item in data:
            index = getattr(item, "index", None)
            if isinstance(index, bool) or not isinstance(index, int):
                raise EmbeddingError("the reply's vectors carry no index")
            vector = getattr(item, "embedding", None)
            if not isinstance(vector, list) or len(vector) != settings.embed_dim:
                size = len(vector) if isinstance(vector, list) else "no list of"
                raise EmbeddingDimensionError(
                    f"vector {index} has {size} numbers; expected {settings.embed_dim}"
                )
            if not all(_finite(value) for value in vector):
                raise EmbeddingError(f"vector {index} holds a value that is not a finite number")
            by_index[index] = [float(value) for value in vector]
        if sorted(by_index) != list(range(count)):
            raise EmbeddingError(f"the reply has vectors for {len(by_index)} of {count} texts")
        return by_index


def build_embeddings(
    settings: Settings,
    *,
    meter: CostMeter | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> GovragEmbeddings:
    """The embeddings client of the configured back end; the SDK's own retries are off."""
    refuse_foreign_openai_env()
    keep_langsmith_apart()
    client = openai.OpenAI(
        api_key=settings.embed_bearer(),
        base_url=settings.embed_base_url,
        max_retries=0,
        timeout=60.0,
    )
    return GovragEmbeddings(client=client, settings=settings, meter=meter, sleep=sleep)
