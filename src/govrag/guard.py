"""The stand-in marker and the two refusals that keep stand-in output out of every result.

The stand-in models of the tests mark every reply: model ``govrag-dummy``, system fingerprint
``dummy-llm`` and the response header ``x-govrag-stand-in: 1``. This module imports the standard
library only and reads no environment variable.

It holds the one rule for the model name that a reply reports, too: ``reported_model``.
"""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import pathlib
import re
import uuid
from collections import deque
from collections.abc import ItemsView, KeysView, Mapping, ValuesView
from typing import Any

STAND_IN_MODEL = "govrag-dummy"
STAND_IN_FINGERPRINT = "dummy-llm"
STAND_IN_HEADER = "x-govrag-stand-in"

_MARKERS = (STAND_IN_MODEL, STAND_IN_FINGERPRINT)

# The containers the walk opens by iterating. Another kind of collection may iterate less than it
# holds (a data frame yields its labels), so it is opened as an object instead.
_CONTAINERS = (list, tuple, set, frozenset, deque, KeysView, ValuesView, ItemsView)

# Values that hold no other value: their text is all there is to check.
_LEAVES = (
    type,
    complex,
    datetime.date,
    datetime.time,
    datetime.timedelta,
    decimal.Decimal,
    uuid.UUID,
    pathlib.PurePath,
)


class StandInError(RuntimeError):
    """Stand-in output reached a place where only a real model's output may go."""


class UnreadablePayload(TypeError):
    """The stand-in check met a value it cannot open, so it refused the payload: it fails closed.

    A ``TypeError``, so every caller that expects one still gets it. The message is for a
    developer; ``in_plain_words`` gives the sentence for a person, which ``govrag`` prints as its
    error line (04-REVIEW.md, N-8). Both name the type, the name of a Python class, and hold
    nothing of the value.
    """

    def __init__(self, type_name: str) -> None:
        super().__init__(
            f"the stand-in check cannot look inside a value of type {type_name}; pass plain data"
        )
        self.type_name = type_name

    def in_plain_words(self) -> str:
        """One line for a person: the type, that the result was refused, and whose defect it is."""
        return (
            f"the stand-in check could not read a value of type {self.type_name}, so the result "
            "was refused. This is a defect in GovRAG, not in the input."
        )


def _text_is_marked(text: str) -> bool:
    folded = text.casefold()
    return any(marker in folded for marker in _MARKERS)


def _slot_values(item: object) -> list[object]:
    values: list[object] = []
    for cls in type(item).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if name in ("__dict__", "__weakref__"):
                continue
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{cls.__name__.lstrip('_')}{name}"
            try:
                values.append(getattr(item, name))
            except AttributeError:
                continue
    return values


def _has_slots(item: object) -> bool:
    return any("__slots__" in cls.__dict__ for cls in type(item).__mro__[:-1])


def carries_stand_in_marker(payload: object) -> bool:
    """True when the payload, or anything inside it, carries the stand-in marker.

    The walk opens mappings, the built-in containers, pydantic models, dataclasses and objects with
    attributes; an object's text is checked too. A value it cannot open, such as a generator or a
    lock, raises ``UnreadablePayload``, a ``TypeError``, unless its text shows the marker: the
    check fails closed.
    """
    pending: list[object] = [payload]
    # Each visited object stays referenced until the walk ends. An id() alone can be handed on to
    # a later temporary (model_dump() makes one per model), and that object would then be skipped.
    seen: dict[int, object] = {}
    while pending:
        item = pending.pop()
        if item is None or isinstance(item, bool | int | float):
            continue
        if isinstance(item, str):
            if _text_is_marked(item):
                return True
            continue
        if isinstance(item, bytes | bytearray):
            if _text_is_marked(bytes(item).decode("utf-8", errors="replace")):
                return True
            continue
        if isinstance(item, _LEAVES):
            if _text_is_marked(str(item)):
                return True
            continue
        if id(item) in seen:
            continue
        seen[id(item)] = item
        if isinstance(item, Mapping):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif callable(getattr(item, "model_dump", None)):
            pending.append(item.model_dump())
        elif dataclasses.is_dataclass(item):
            pending.extend(getattr(item, field.name) for field in dataclasses.fields(item))
        elif isinstance(item, _CONTAINERS):
            pending.extend(item)
        elif _text_is_marked(str(item)):
            return True
        elif hasattr(item, "__dict__") or _has_slots(item):
            if hasattr(item, "__dict__"):
                pending.append(vars(item))
            pending.extend(_slot_values(item))
        else:
            raise UnreadablePayload(type(item).__name__)
    return False


def refuse_stand_in_output(payload: object, *, what: str) -> None:
    """Refuse to let stand-in output become a reported result. There is no switch.

    Rule for every later phase: each writer of a reported result (evaluation, load run, README
    numbers) calls this on the complete payload before it writes, and the payload holds the model
    name and the system fingerprint of every answer in it. A payload the walk cannot open raises
    ``UnreadablePayload``, a ``TypeError``, so the writer stops then too.
    """
    if carries_stand_in_marker(payload):
        raise StandInError(
            f"{what}: this output carries the stand-in marker and is never written as a result"
        )


def check_reply_origin(*, model: str | None, system_fingerprint: str | None, profile: str) -> None:
    """Stop a run outside the test profile when the model endpoint identifies as a stand-in."""
    if profile == "test":
        return
    if carries_stand_in_marker([model, system_fingerprint]):
        raise StandInError(
            "the model endpoint identifies itself as a stand-in; a run outside the test profile "
            "stops here"
        )


# Text that starts like a file path: a slash, a tilde, or a drive letter with a colon and a slash
# or a backslash.
_FILE_PATH = re.compile(r"[/~]|[A-Za-z]:[\\/]")


def is_file_path(text: object) -> bool:
    """True for text that starts like a file path (a slash, a tilde, or a drive letter and a colon
    and a slash or a backslash); false for anything else, a value that is no text included."""
    return isinstance(text, str) and _FILE_PATH.match(text) is not None


def reported_model(reported: Any, asked: str) -> Any:
    """The model name of a reply, as a log, a record or a span may hold it.

    A local model server reports the path of its model file as the model, and that path holds the
    home folder of whoever runs it. A name that is a file path is replaced by ``asked``, the name
    the call asked for; any other value is returned as it is.

    The stand-in decisions read the name as the reply reported it: ``check_reply_origin`` and the
    marker test of the callers run on the reply itself, before this function, and the writers
    refuse a record that carries the marker. A path that carries the marker is therefore returned
    as it is, too: replacing it would hide the marker from every check after this one.
    """
    if is_file_path(reported) and not carries_stand_in_marker(reported):
        return asked
    return reported
