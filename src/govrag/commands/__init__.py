"""Subcommands of the ``govrag`` command.

Contract: every module in this package exposes ``register(subparsers) -> None``. It adds its
parser to ``subparsers`` and sets ``func`` to a handler ``(args: argparse.Namespace) -> int``.
At module level a command module imports only ``argparse`` and ``govrag.cli``; its handler
imports what it needs. A handler reports a failure by raising ``govrag.cli.CommandError``.
"""
