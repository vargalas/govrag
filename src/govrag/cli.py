"""The ``govrag`` command: a thin argparse front with discovered subcommands.

``hand_over_traces`` is the one place where a command hands LangSmith's traces over, such as
``govrag models check`` and ``govrag rag search`` at their end. It sets the mark when the traces
were not taken in time, and also when the wait is left early, an interrupt included. ``main`` then
ends the process at once after the command, with the command's own exit code, after a success and
after a failure alike (plan check M8; rulings 111, 186 and 188; 04-RECHECK.md, RC-4).

The guard's refusal of a payload it cannot read is printed as one ``error:`` line in GovRAG's own
words, without a traceback, from any command (04-REVIEW.md, N-8).
"""

from __future__ import annotations

import argparse
import importlib
import os
import pkgutil
import sys
import traceback
from collections.abc import Sequence

import govrag
import govrag.commands
from govrag.guard import UnreadablePayload


class CommandError(Exception):
    """A failure the user should read as one line, without a traceback."""


# Set when a command's LangSmith traces were not taken in time, or the wait for them was left
# early; main clears it when it starts.
_traces_held = False


def traces_held_up() -> None:
    """The tracing endpoint did not take this command's traces in time, or the wait was left early.

    langsmith's sender thread may still be waiting on the endpoint, and it would hold up the end
    of the process, so ``main`` ends the process at once when the command is over.
    """
    global _traces_held
    _traces_held = True


def hand_over_traces() -> None:
    """Hand this command's LangSmith traces over, within the flush's bounded wait (D2-08).

    The mark is set when the traces were not taken in time, and when anything leaves the wait, an
    interrupt included, which then goes on its way: a Ctrl-C during the wait still ends the process
    at once, with the code 130 (04-RECHECK.md, RC-4).
    """
    from govrag.llm.tracing import flush_traces

    try:
        handed_over = flush_traces()
    except BaseException:
        traces_held_up()
        raise
    if not handed_over:
        traces_held_up()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="govrag", description="GovRAG development commands.")
    parser.add_argument("--version", action="version", version=f"govrag {govrag.__version__}")
    subparsers = parser.add_subparsers(title="commands", metavar="<command>")
    for module_info in sorted(
        pkgutil.iter_modules(govrag.commands.__path__), key=lambda info: info.name
    ):
        module = importlib.import_module(f"govrag.commands.{module_info.name}")
        module.register(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    global _traces_held
    _traces_held = False  # a mark left by an earlier call in this process does not count
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "func", None)
    if handler is None:
        parser.print_help(sys.stderr)
        return 2
    try:
        code = handler(args)
    except CommandError as error:
        print(f"error: {error}", file=sys.stderr)
        code = 1
    except UnreadablePayload as error:
        # A defect a person can meet: one line that names the type, never the value. Any other
        # TypeError is a defect too, and leaves with its traceback below.
        print(f"error: {error.in_plain_words()}", file=sys.stderr)
        code = 1
    except KeyboardInterrupt:
        code = 130
    except Exception:
        if not _traces_held:
            raise
        traceback.print_exc()  # a bug still shows its traceback before the early exit
        code = 1
    if _traces_held:
        # Everything is printed: end without waiting for langsmith's sender thread.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code
