"""The rule that decides whether a record or a line may be written at all (plan 07-03).

D7-14 asks for three things of every writer: refuse a record with ``stand_in`` true, then call
``refuse_stand_in_output`` on the whole payload, then apply the rule of the run's route. S7-01 (item
3) makes the hosted records the evidence of their own route, so what a route accepts is a function
of the route:

- ``package``: no call names a provider or a cost, every named model is the package's, and the
  embedder's pairs name the package's embedding model with no provider. A hosted record cannot be
  filed as the package's.
- ``development``: nothing more. Providers and costs are what such a record may hold, and the
  evidence names each model and provider that replied.
- ``rehearsal``: nothing more, and ``check_place`` keeps its files out of ``docs/evidence``. A
  rehearsal is never a result (D7-18).

A refusal names a closed word, and a key's name at most; it never holds a value of the payload. The
rule has no switch. The module imports ``govrag.guard`` and the standard library, and the reduction
of this package for the one rule of names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from govrag.evaluation.reduce import safe_name
from govrag.guard import refuse_stand_in_output

ROUTES = ("package", "development", "rehearsal")


class Refused(Exception):
    """A payload that may not be written. ``kind`` is a closed word.

    The text holds that word and, for a key, the key's name through ``safe_name``: a name that is
    not safe text shows as ``unlisted``.
    """

    def __init__(self, kind: str, name: object = None) -> None:
        shown = None if name is None else safe_name(name)
        super().__init__(kind if shown is None else f"{kind}: {shown}")
        self.kind = kind
        self.name = shown


@dataclass(frozen=True)
class Policy:
    """What a writer accepts: the run's route and, for the package, its two model names."""

    route: str
    chat_model: str | None = None
    embed_model: str | None = None

    def __post_init__(self) -> None:
        if self.route not in ROUTES:
            raise ValueError(f"the route must be one of {', '.join(ROUTES)}")


def policy_for(route: str, facts: Mapping[str, Any] | None) -> Policy:
    """The policy of a route. The package's needs facts of its own route that hold both model names.

    An unknown route is a ``ValueError``. The two other routes take no facts.
    """
    if route not in ROUTES:
        raise ValueError(f"the route must be one of {', '.join(ROUTES)}")
    if route != "package":
        return Policy(route)
    if not isinstance(facts, Mapping):
        raise Refused("facts_incomplete")
    if facts.get("route") != route:
        raise Refused("route_differs")
    chat_model, embed_model = facts.get("chat_model"), facts.get("embed_model")
    for model in (chat_model, embed_model):
        if not (isinstance(model, str) and model):
            raise Refused("facts_incomplete")
    return Policy(route, chat_model, embed_model)


def _entries(value: object, kind: str) -> list[Mapping[str, Any]]:
    """A list of mappings, or none; anything else is refused, since it cannot be checked."""
    if value is None:
        return []
    if not isinstance(value, list | tuple) or not all(isinstance(item, Mapping) for item in value):
        raise Refused(kind)
    return list(value)


def _package_rule(payload: Mapping[str, Any], policy: Policy) -> None:
    calls = _entries(payload.get("calls"), "calls_unreadable")
    if any(call.get("provider") is not None for call in calls):
        raise Refused("provider_named")
    if payload.get("cost_usd") is not None or any(
        call.get("cost_usd") is not None for call in calls
    ):
        raise Refused("cost_named")
    for call in calls:
        model = call.get("model")
        if model is not None and model != policy.chat_model:
            raise Refused("other_chat_model")
    reported = payload.get("embeddings_reported")
    if reported is None:
        return
    if not isinstance(reported, Mapping):
        raise Refused("embeddings_unreadable")
    for pair in _entries(reported.get("pairs"), "embeddings_unreadable"):
        model = pair.get("model")
        if model is None or model != policy.embed_model:
            raise Refused("other_embed_model")
    if reported.get("last_provider") is not None:
        raise Refused("provider_named")


def accept(payload: Mapping[str, Any], policy: Policy, *, what: str) -> None:
    """Raise unless the payload may be written. A record and a line are checked alike.

    In this order: ``stand_in`` true is ``Refused`` with the kind ``stand_in``; then
    ``refuse_stand_in_output`` on the whole payload, whose ``StandInError`` is passed on; then the
    rule of the route. ``what`` names the writer in the stand-in refusal and holds no value.
    """
    if not isinstance(payload, Mapping):
        raise Refused("not_an_object")
    if payload.get("stand_in"):
        raise Refused("stand_in")
    refuse_stand_in_output(payload, what=what)
    if policy.route == "package":
        _package_rule(payload, policy)


def check_place(path: Path, policy: Policy) -> None:
    """A rehearsal is refused a place under ``docs/evidence``: the resolved path holds ``docs``
    directly followed by ``evidence``, in any case. The other routes may write anywhere."""
    if policy.route != "rehearsal":
        return
    parts = [part.casefold() for part in Path(path).resolve().parts]
    if any(
        here == "docs" and after == "evidence"
        for here, after in zip(parts, parts[1:], strict=False)
    ):
        raise Refused("rehearsal_in_evidence")
