"""The UI relay of the development tooling (D6-14). It is not part of GovRAG.

It carries bytes, and nothing else, from an address of the 10 network (the owner's VPN) to the
page on 127.0.0.1, on the same port. GovRAG's own servers bind 127.0.0.1 only. The relay does not
start the page: while the page is down, its connections close. It parses nothing, logs nothing,
prints nothing while it runs, and writes no file.

scripts/dev-services.sh starts it, detached, only when DEV_SERVICES_VPN_ADDRESS in .env is a valid
address of the 10 network that this Mac holds, and keeps its pid:

    .venv/bin/python -I scripts/ui_relay.py --listen ADDRESS [--port N]

Standard library only. SIGTERM and SIGINT end it with the exit code 0. A command line outside its
one rule ends it with 2, and a bind that fails with 1; each prints one line on stderr.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import signal
import sys
from collections.abc import Callable, Sequence
from typing import NoReturn

TARGET_HOST = "127.0.0.1"
DEFAULT_PORT = 8501
MAX_CONNECTIONS = 64
CONNECT_TIMEOUT_S = 3.0
CHUNK_BYTES = 64 * 1024

ADDRESS_RULE = "the relay listens on an address of the 10 network only"
USAGE = "usage: ui_relay.py --listen ADDRESS [--port N], with N from 1024 to 65535"
BIND_FAILED = "the relay cannot listen: the port is in use, or the address is not on this machine"

# The rule of vpn_address_valid in scripts/dev-services.sh: four parts, the first 10, each 0 to
# 255, no leading zero. ASCII digits only: \d would also take the digits of other scripts.
_PART = "(0|[1-9][0-9]{0,2})"
_VPN_ADDRESS = re.compile(rf"10\.{_PART}\.{_PART}\.{_PART}")


def is_vpn_address(text: str) -> bool:
    """True for an address of the 10 network, written as scripts/dev-services.sh accepts it."""
    match = _VPN_ADDRESS.fullmatch(text)
    return match is not None and all(int(part) <= 255 for part in match.groups())


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Copy bytes in one direction; at the end of the stream, pass the end on (a half-close)."""
    while data := await reader.read(CHUNK_BYTES):
        writer.write(data)
        await writer.drain()
    writer.write_eof()


async def _carry(
    client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter, target_port: int
) -> None:
    """One accepted connection: one connection to the target, and bytes both ways until both
    directions have ended. A target that refuses, or does not answer in time, closes it."""
    try:
        target_reader, target_writer = await asyncio.wait_for(
            asyncio.open_connection(TARGET_HOST, target_port), CONNECT_TIMEOUT_S
        )
    except OSError:  # refused or unreachable; TimeoutError is an OSError too
        client_writer.close()
        return
    writers = (client_writer, target_writer)
    try:
        async with asyncio.TaskGroup() as pumps:
            pumps.create_task(_pump(client_reader, target_writer))
            pumps.create_task(_pump(target_reader, client_writer))
        for writer in writers:
            writer.close()  # sends what is still buffered, then closes
        for writer in writers:
            await writer.wait_closed()
    except* OSError:
        pass  # one side broke off: both are dropped below
    finally:
        # After an error, or when the relay stops: drop both sides with what they still buffer.
        # A side that is already closing is left to finish.
        for writer in writers:
            if not writer.transport.is_closing():
                writer.transport.abort()


async def relay(
    listen_host: str,
    listen_port: int,
    target_port: int,
    *,
    ready: Callable[[], object] | None = None,
    stop: asyncio.Event | None = None,
) -> None:
    """Forward bytes both ways between each connection accepted on listen_host:listen_port and
    TARGET_HOST:target_port, until ``stop`` is set (without ``stop``, until it is cancelled).
    ``ready`` is called once the relay listens. It installs no signal handler: run() does."""
    if stop is None:
        stop = asyncio.Event()
    connections: set[asyncio.Task[object] | None] = set()

    async def accepted(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if len(connections) >= MAX_CONNECTIONS:
            writer.close()  # over the limit: closed at once
            return
        task = asyncio.current_task()
        connections.add(task)
        try:
            await _carry(reader, writer, target_port)
        finally:
            connections.discard(task)

    server = await asyncio.start_server(accepted, listen_host, listen_port)
    try:
        if ready is not None:
            ready()
        await stop.wait()
    finally:
        # The listening socket closes at once. Open connections are dropped rather than awaited:
        # an open page would otherwise hold the relay.
        server.close()
        open_tasks = [task for task in connections if task is not None]
        for task in open_tasks:
            task.cancel()
        await asyncio.gather(*open_tasks, return_exceptions=True)


async def _until_signal(listen_host: str, port: int) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)
    await relay(listen_host, port, port, stop=stop)


def run(listen_host: str, port: int) -> int:
    """The relay as a process, in its main thread: from listen_host:port to TARGET_HOST on the
    same port, until SIGTERM or SIGINT (the exit code 0). A bind that fails is one line on stderr
    without the address (the exit code 1). It checks no address: main does, then calls it."""
    try:
        asyncio.run(_until_signal(listen_host, port))
    except OSError:
        print(BIND_FAILED, file=sys.stderr)
        return 1
    return 0


class _Refused(Exception):
    """A command line outside the relay's one rule."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _Refused  # argparse's own message would repeat the value


def _port(text: str) -> int:
    if re.fullmatch(r"[0-9]{4,5}", text) and 1024 <= int(text) <= 65535:
        return int(text)
    raise argparse.ArgumentTypeError(USAGE)


def main(argv: Sequence[str] | None = None) -> int:
    """``--listen ADDRESS`` (required, an address of the 10 network) and ``--port N``. No option
    and no environment variable names another listening address, or a target."""
    parser = _Parser(prog="ui_relay.py", add_help=False, allow_abbrev=False)
    parser.add_argument("--listen", default="")
    parser.add_argument("--port", type=_port, default=DEFAULT_PORT)
    try:
        args = parser.parse_args(argv)
    except _Refused:
        print(USAGE, file=sys.stderr)
        return 2
    if not is_vpn_address(args.listen):
        print(ADDRESS_RULE, file=sys.stderr)
        return 2
    return run(args.listen, args.port)


if __name__ == "__main__":
    sys.exit(main())
