"""Scripted model replies for the tests of the workflow (plans 05-02 to 05-06).

``ScriptedTransport`` takes the place of ``govrag.llm.calls.ChatTransport``: it returns its
scripted replies in order and records what it was sent, so ``ShortCalls`` and the nodes of the
workflow run without a model. Nothing in ``src/`` imports this file.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any

from govrag.llm.calls import Reply


class ScriptedTransport:
    """A transport that plays a script, one entry per call.

    A dict is sent as its JSON text and a str as it is, both with ``finish_reason`` ``stop``; a
    ``Reply`` is returned as it is; an exception is raised. A call that the script holds no
    reply for raises ``AssertionError`` with the call's number.
    """

    def __init__(self, replies: Sequence[object]) -> None:
        self._replies = list(replies)
        # One entry per call: {"prompt", "max_tokens", "response_format"}.
        self.sent: list[dict[str, Any]] = []

    def send(
        self, prompt: str, *, max_tokens: int, response_format: Mapping[str, Any] | None
    ) -> Reply:
        self.sent.append(
            {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "response_format": copy.deepcopy(dict(response_format))
                if response_format is not None
                else None,
            }
        )
        number = len(self.sent)
        if number > len(self._replies):
            raise AssertionError(
                f"the script holds no reply for call {number}: it holds {len(self._replies)}"
            )
        reply = self._replies[number - 1]
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, Reply):
            return reply
        if isinstance(reply, dict):
            return Reply(text=json.dumps(reply), finish_reason="stop")
        if isinstance(reply, str):
            return Reply(text=reply, finish_reason="stop")
        raise TypeError(
            "a scripted reply is a dict, a str, a Reply or an exception, "
            f"not a {type(reply).__name__}"
        )
