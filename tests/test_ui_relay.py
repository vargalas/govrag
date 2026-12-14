"""The UI relay of the development tooling (plan 06-03, Task 1; D6-14).

scripts/ui_relay.py is not part of GovRAG. scripts/dev-services.sh starts it on the owner's VPN
address, and it carries bytes to the page on 127.0.0.1. Here it always listens on 127.0.0.1 and a
free port, and no test can make it listen on an address of the 10 network: the command-line tests
use the loopback, and the one test that gives main an accepted address replaces run and relay
first. Addresses other than 127.0.0.1 are put together at run time, so no project-wide search finds
them in this file.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import random
import re
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest

from lsof_helpers import lsof

ROOT = Path(__file__).resolve().parents[1]
RELAY = ROOT / "scripts" / "ui_relay.py"
ADDRESS_RULE = "the relay listens on an address of the 10 network only"
USAGE_START = "usage: ui_relay.py --listen ADDRESS"
WAIT_S = 5.0
CHUNK = 16 * 1024


def _address(*parts: int | str) -> str:
    return ".".join(str(part) for part in parts)


@pytest.fixture(scope="module")
def ui_relay() -> ModuleType:
    """scripts/ui_relay.py, loaded from its path: scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location("ui_relay", RELAY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- helpers: an echo server, the relay in a thread, and a client ------------------------------


class _EchoHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        try:
            while data := self.request.recv(65536):
                self.request.sendall(data)
        except OSError:
            pass


class _EchoServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    block_on_close = False


@contextmanager
def _echo_server(port: int = 0) -> Iterator[int]:
    """Bytes back as they come, on 127.0.0.1; at the end of the stream, the end of the stream."""
    server = _EchoServer(("127.0.0.1", port), _EchoHandler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(WAIT_S)


@contextmanager
def _relay_in_thread(module: ModuleType, listen_port: int, target_port: int) -> Iterator[int]:
    """``relay`` on 127.0.0.1:listen_port, in a thread with its own event loop; stopped after."""
    loop = asyncio.new_event_loop()
    stop = asyncio.Event()
    listening = threading.Event()
    failures: list[BaseException] = []

    def run() -> None:
        try:
            loop.run_until_complete(
                module.relay("127.0.0.1", listen_port, target_port, ready=listening.set, stop=stop)
            )
        except BaseException as exc:
            failures.append(exc)
        finally:
            leftovers = asyncio.all_tasks(loop)
            for task in leftovers:
                task.cancel()
            if leftovers:
                loop.run_until_complete(asyncio.gather(*leftovers, return_exceptions=True))
            loop.close()
            listening.set()

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert listening.wait(WAIT_S), "the relay did not listen within 5 s"
        assert failures == []
        yield listen_port
    finally:
        try:
            loop.call_soon_threadsafe(stop.set)
        except RuntimeError:  # the loop has ended already
            pass
        thread.join(WAIT_S)
    assert not thread.is_alive(), "the relay did not stop within 5 s"
    assert failures == []


def _connect(port: int) -> socket.socket:
    return socket.create_connection(("127.0.0.1", port), timeout=WAIT_S)


def _send(sock: socket.socket, payload: bytes, half_close: bool) -> None:
    for start in range(0, len(payload), CHUNK):
        sock.sendall(payload[start : start + CHUNK])
    if half_close:
        sock.shutdown(socket.SHUT_WR)


def _receive(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    received = 0
    while received < size:
        chunk = sock.recv(min(65536, size - received))
        if not chunk:
            break
        chunks.append(chunk)
        received += len(chunk)
    return b"".join(chunks)


def _round_trip(sock: socket.socket, data: bytes) -> bool:
    try:
        sock.sendall(data)
        return _receive(sock, len(data)) == data
    except OSError:
        return False


def _closed(sock: socket.socket, within: float = WAIT_S) -> bool:
    """True when the other side ends the connection within ``within`` seconds, sending nothing."""
    sock.settimeout(within)
    try:
        return sock.recv(1) == b""
    except ConnectionResetError:
        return True
    except TimeoutError:
        return False


def _served(port: int, within: float = WAIT_S) -> bool:
    """A new connection through the relay carries bytes, within ``within`` seconds."""
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        try:
            with _connect(port) as client:
                if _round_trip(client, b"made-up question"):
                    return True
        except OSError:
            pass
        time.sleep(0.05)
    return False


# --- 1. the listening address ------------------------------------------------------------------

ACCEPTED = {
    "lowest": _address(10, 0, 0, 0),
    "first-host": _address(10, 0, 0, 1),
    "made-up": _address(10, 20, 30, 40),
    "highest": _address(10, 255, 255, 255),
}
REFUSED = {
    "loopback": "127.0.0.1",
    "192.168-range": _address(192, 168, 1, 20),
    "172.16-range": _address(172, 16, 5, 4),
    "public": _address(203, 0, 113, 7),  # a documentation range (RFC 5737)
    "three-parts": _address(10, 20, 30),
    "five-parts": _address(10, 20, 30, 40, 50),
    "part-of-256": _address(10, 20, 30, 256),
    "leading-zero": _address(10, "020", 30, 40),
    "host-name": "relay.example",
    "empty": "",
    "trailing-space": _address(10, 20, 30, 40) + " ",
    "any-address": _address(0, 0, 0, 0),
    "trailing-newline": _address(10, 20, 30, 40) + "\n",
    "leading-space": " " + _address(10, 20, 30, 40),
    "wide-digit": _address(10, "２" + "0", 30, 40),
}


@pytest.mark.parametrize("text", list(ACCEPTED.values()), ids=list(ACCEPTED))
def test_1_is_vpn_address_accepts_the_10_network(ui_relay: ModuleType, text: str) -> None:
    assert ui_relay.is_vpn_address(text) is True


@pytest.mark.parametrize("text", list(REFUSED.values()), ids=list(REFUSED))
def test_1_is_vpn_address_refuses_everything_else(ui_relay: ModuleType, text: str) -> None:
    assert ui_relay.is_vpn_address(text) is False


# --- 2 to 6. bytes through the relay -----------------------------------------------------------


def test_2_bytes_go_both_ways_in_order(ui_relay: ModuleType, free_port) -> None:
    payload = random.Random(2).randbytes(1 << 20)
    with _echo_server() as echo, _relay_in_thread(ui_relay, free_port(), echo) as port:
        with _connect(port) as client:
            sender = threading.Thread(target=_send, args=(client, payload, False))
            sender.start()
            echoed = _receive(client, len(payload))
            sender.join(WAIT_S)
    assert len(echoed) == len(payload)
    assert echoed == payload


def test_3_a_half_close_still_gets_the_echo_and_then_the_end(
    ui_relay: ModuleType, free_port
) -> None:
    payload = random.Random(3).randbytes(256 * 1024)
    with _echo_server() as echo, _relay_in_thread(ui_relay, free_port(), echo) as port:
        with _connect(port) as client:
            sender = threading.Thread(target=_send, args=(client, payload, True))
            sender.start()
            echoed = _receive(client, len(payload))
            end = client.recv(1)
            sender.join(WAIT_S)
    assert echoed == payload
    assert end == b""


def test_4_two_clients_at_once_get_their_own_bytes(ui_relay: ModuleType, free_port) -> None:
    payloads = [random.Random(seed).randbytes(256 * 1024) for seed in (41, 42)]
    with _echo_server() as echo, _relay_in_thread(ui_relay, free_port(), echo) as port:
        clients = [_connect(port) for _ in payloads]
        try:
            with ThreadPoolExecutor(4) as pool:
                pairs = list(zip(clients, payloads, strict=True))
                senders = [pool.submit(_send, client, data, False) for client, data in pairs]
                readers = [pool.submit(_receive, client, len(data)) for client, data in pairs]
                echoes = [reader.result(timeout=10) for reader in readers]
                for sender in senders:
                    sender.result(timeout=10)
        finally:
            for client in clients:
                client.close()
    assert echoes[0] == payloads[0]
    assert echoes[1] == payloads[1]


def test_5_while_the_target_is_down_connections_close_and_the_relay_goes_on(
    ui_relay: ModuleType, free_port
) -> None:
    target = free_port()
    with _relay_in_thread(ui_relay, free_port(), target) as port:
        with _connect(port) as client:
            started = time.monotonic()
            assert _closed(client)
            assert time.monotonic() - started < WAIT_S
        with _echo_server(target):
            assert _served(port)


def test_6_over_the_limit_a_new_connection_is_closed_at_once(
    ui_relay: ModuleType, free_port, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ui_relay, "MAX_CONNECTIONS", 2)
    with _echo_server() as echo, _relay_in_thread(ui_relay, free_port(), echo) as port:
        first, second = _connect(port), _connect(port)
        try:
            assert _round_trip(first, b"first")
            assert _round_trip(second, b"second")
            with _connect(port) as third:
                assert _closed(third, within=2.0)
            # The two open connections are untouched.
            assert _round_trip(first, b"first again")
            assert _round_trip(second, b"second again")
            first.close()
            assert _served(port)
        finally:
            first.close()
            second.close()


# --- 7. the command line -----------------------------------------------------------------------

COMMAND_LINES = {
    "loopback": (["--listen", "127.0.0.1"], "127.0.0.1"),
    "192.168-range": (["--listen", REFUSED["192.168-range"]], REFUSED["192.168-range"]),
    "172.16-range": (["--listen", REFUSED["172.16-range"]], REFUSED["172.16-range"]),
    "host-name": (["--listen", "relay.example"], "relay.example"),
    "any-address": (["--listen", REFUSED["any-address"]], REFUSED["any-address"]),
    "missing-listen": ([], None),
    # With a refused address beside it, the usage line shows that the option rule refused first.
    "port-80": (["--listen", "127.0.0.1", "--port", "80"], "80"),
    "target-option": (["--listen", "127.0.0.1", "--target", "localhost"], "localhost"),
}
ADDRESS_CASES = {"loopback", "192.168-range", "172.16-range", "host-name", "any-address"}


@pytest.mark.parametrize("case", list(COMMAND_LINES))
def test_7_the_command_line_refuses_with_2_and_one_line(
    case: str, base_env: dict[str, str]
) -> None:
    args, value = COMMAND_LINES[case]
    result = subprocess.run(
        [sys.executable, "-I", str(RELAY), *args],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    lines = result.stderr.splitlines()
    assert len(lines) == 1, result.stderr
    if case in ADDRESS_CASES or case == "missing-listen":
        assert lines[0] == ADDRESS_RULE
    else:
        assert lines[0].startswith(USAGE_START)
        assert "--target" not in lines[0]
    if value is not None:
        assert value not in result.stderr


def test_7_main_hands_an_accepted_address_to_run(
    ui_relay: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # main's accepted path, with nothing left that could listen: run and relay are replaced.
    calls: list[tuple[str, int]] = []

    def fake_run(listen_host: str, port: int) -> int:
        calls.append((listen_host, port))
        return 7

    async def no_relay(*args: object, **kwargs: object) -> None:
        raise AssertionError("main reached relay without run")

    monkeypatch.setattr(ui_relay, "run", fake_run)
    monkeypatch.setattr(ui_relay, "relay", no_relay)
    address = ACCEPTED["made-up"]
    assert ui_relay.main(["--listen", address]) == 7
    assert ui_relay.main(["--listen", address, "--port", "9000"]) == 7
    assert calls == [(address, 8501), (address, 9000)]


# --- 8. the script file, and its end on a signal -----------------------------------------------


def _tree() -> ast.Module:
    return ast.parse(RELAY.read_text(encoding="utf-8"))


def _imported(tree: ast.Module) -> set[str]:
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            modules.add((node.module or "").split(".")[0])
    return modules


def test_8_the_relay_imports_the_standard_library_only() -> None:
    modules = _imported(_tree())
    assert {"asyncio", "argparse"} <= modules
    assert sorted(modules - set(sys.stdlib_module_names)) == []


def test_8_the_target_is_the_loopback_and_no_other_address_is_named() -> None:
    text = RELAY.read_text(encoding="utf-8")
    assert text.count('TARGET_HOST = "127.0.0.1"') == 1
    addresses = set(re.findall(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])", text))
    assert addresses == {"127.0.0.1"}


LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "log"}


def test_8_the_relay_prints_and_logs_nothing_outside_main_and_run() -> None:
    # main prints its refusals, run its one line for a bind that fails (plan check W-03-3).
    tree = _tree()
    assert "logging" not in _imported(tree)
    problems = []
    printing_functions = set()
    for top in tree.body:
        owner = getattr(top, "name", "<module>")
        for node in ast.walk(top):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id == "print":
                printing_functions.add(owner)
            elif isinstance(func, ast.Attribute):
                target = ast.unparse(func.value)
                if target in {"sys.stdout", "sys.stderr"}:
                    printing_functions.add(owner)
                elif func.attr in LOG_METHODS:
                    problems.append(f"{owner}: {ast.unparse(func)}")
    assert problems == []
    assert printing_functions == {"main", "run"}


def test_8_a_stop_ends_the_relay_while_a_connection_is_open(
    ui_relay: ModuleType, free_port
) -> None:
    with _echo_server() as echo:
        with _relay_in_thread(ui_relay, free_port(), echo) as port:
            client = _connect(port)
            assert _round_trip(client, b"made-up question")
        # Leaving the block set the stop and found the relay ended within 5 s, the connection open.
        with client:
            assert _closed(client)


# run() in a child process of the test, as main calls it after its checks (plan check W-03-3). It
# forwards to the same port, so on the loopback it would reach itself: the tests watch it listen
# through lsof and never connect to it.
RUN_CHILD = """\
import importlib.util, sys
spec = importlib.util.spec_from_file_location("ui_relay", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sys.exit(module.run("127.0.0.1", int(sys.argv[2])))
"""


def _listens(pid: int, port: int) -> bool:
    result = subprocess.run(
        [lsof(), "-nP", "-a", "-p", str(pid), "-iTCP", "-sTCP:LISTEN", "-Fn"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return f"n127.0.0.1:{port}" in result.stdout.splitlines()


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"])
def test_8_run_ends_with_0_on_a_signal(
    signum: signal.Signals, free_port, base_env: dict[str, str]
) -> None:
    port = free_port()
    process = subprocess.Popen(
        [sys.executable, "-I", "-c", RUN_CHILD, str(RELAY), str(port)],
        env=base_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while not _listens(process.pid, port):
            assert process.poll() is None, "run ended before it listened"
            assert time.monotonic() < deadline, "run did not listen within 10 s"
            time.sleep(0.05)
        process.send_signal(signum)
        out, err = process.communicate(timeout=WAIT_S)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    assert process.returncode == 0
    assert (out, err) == ("", "")


def test_8_run_ends_with_1_and_one_line_when_the_port_is_taken(base_env: dict[str, str]) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen(1)
        port = taken.getsockname()[1]
        result = subprocess.run(
            [sys.executable, "-I", "-c", RUN_CHILD, str(RELAY), str(port)],
            env=base_env,
            capture_output=True,
            text=True,
            timeout=10,
        )
    assert result.returncode == 1
    assert result.stdout == ""
    lines = result.stderr.splitlines()
    assert len(lines) == 1, result.stderr
    assert "127.0.0.1" not in lines[0]
    assert lines[0].startswith("the relay cannot listen")
