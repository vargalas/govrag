"""What the embedding replies of a run reported (D4-21, D4-29).

The embeddings client keeps a record of what its replies reported, before it checks a reply's
vectors: ``reported_calls`` counts the calls per pair of model and system fingerprint (plan
04-05). This module reads that record and nothing else.

- ``reply_origins(embedder)``: one ``ReplyOrigin`` per pair, with its count of calls, sorted by
  model and fingerprint (``None`` read as the empty string).
- ``origins_since(before, after)``: the pairs that grew between two readings, with the calls added.
  A job takes the growth during its own embed step, so earlier calls of the client do not count.
- ``one_model(origins)``: the one model the replies named, ``None`` without a reply. Two models,
  or a reply that named none, raise: what cannot be recorded is not written.

The reported name is not compared with the configured one (D4-21): no function here takes the
settings. A model name shown in an error goes through ``telemetry.label``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from govrag.telemetry import label


class OriginError(Exception):
    """What the embedding replies reported cannot be read or recorded; nothing is written."""


class MixedModels(OriginError):
    """The embedding replies of one run report more than one model (D4-21)."""


@dataclass(frozen=True)
class ReplyOrigin:
    """One pair that replies reported, and the number of calls that reported it (D4-29)."""

    model: str | None
    system_fingerprint: str | None
    calls: int


def _order(origin: ReplyOrigin) -> tuple[str, str]:
    return (origin.model or "", origin.system_fingerprint or "")


def reply_origins(embedder: object) -> list[ReplyOrigin]:
    """The pairs the embedder's replies reported so far, each with its count of calls."""
    record = getattr(embedder, "reported_calls", None)
    if not isinstance(record, Mapping):
        raise OriginError("the embedder keeps no record of what its replies reported")
    origins = [
        ReplyOrigin(model=model, system_fingerprint=fingerprint, calls=calls)
        for (model, fingerprint), calls in record.items()
        if calls > 0
    ]
    return sorted(origins, key=_order)


def origins_since(before: Iterable[ReplyOrigin], after: Iterable[ReplyOrigin]) -> list[ReplyOrigin]:
    """The pairs of ``after`` that grew since ``before``, each with the number of calls added."""
    earlier = {(origin.model, origin.system_fingerprint): origin.calls for origin in before}
    grown = []
    for origin in after:
        added = origin.calls - earlier.get((origin.model, origin.system_fingerprint), 0)
        if added > 0:
            grown.append(ReplyOrigin(origin.model, origin.system_fingerprint, added))
    return sorted(grown, key=_order)


def one_model(origins: Iterable[ReplyOrigin]) -> str | None:
    """The one model the replies named; ``None`` when there was no reply.

    Raises ``OriginError`` when a reply named no model and ``MixedModels`` when the replies name
    more than one.
    """
    names: set[str] = set()
    for origin in origins:
        if not isinstance(origin.model, str) or not origin.model.strip():
            replies = "reply" if origin.calls == 1 else "replies"
            raise OriginError(
                f"{origin.calls} embedding {replies} named no model; nothing was written"
            )
        names.add(origin.model)
    if len(names) > 1:
        shown = ", ".join(sorted(label(name) for name in names))
        raise MixedModels(
            f"the embedding replies report more than one model ({shown}); nothing was written"
        )
    return names.pop() if names else None
