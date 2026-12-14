"""Helpers for the tests that serve the page with ``govrag ui serve`` (plan 06-02, Task 2).

- ``serving_ui`` runs the command until the block ends. It waits on Streamlit's health route,
  ``/_stcore/health``, which ``otel_helpers.serving`` cannot do: that one waits on ``/health``.
- ``handshake`` opens the page's WebSocket over a plain socket, with the headers that a browser of
  the given origin sends, and returns the status of the answer.
- ``ConnectionRecorder`` stands in for a proxy. A served process gets it in its four proxy
  variables, so an HTTP request that the process made would show up here.
"""

from __future__ import annotations

import base64
import os
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx

from lsof_helpers import lsof

HEALTH = "/_stcore/health"
STREAM = "/_stcore/stream"
PROXY_NAMES = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")
STOP_WAIT_S = 15.0


class ConnectionRecorder:
    """A listener on 127.0.0.1 that keeps the first bytes of every connection, then closes it."""

    def __init__(self) -> None:
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(16)
        self._listener.settimeout(0.1)
        self.port: int = self._listener.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._seen: list[bytes] = []
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._accept, name="proxy-recorder", daemon=True)
        self._thread.start()

    def _accept(self) -> None:
        while not self._stopped.is_set():
            try:
                connection, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with self._lock:
                self._seen.append(b"")  # counted at once, before its first bytes arrive
                index = len(self._seen) - 1
            with connection:
                connection.settimeout(1.0)
                try:
                    first = connection.recv(1024)
                except OSError:
                    first = b""
            with self._lock:
                self._seen[index] = first

    def seen(self) -> list[bytes]:
        """The first bytes of each connection so far; one entry per connection."""
        with self._lock:
            return list(self._seen)

    def proxy_env(self) -> dict[str, str]:
        return {name: self.url for name in PROXY_NAMES}

    def close(self) -> None:
        self._stopped.set()
        self._thread.join(timeout=5)
        self._listener.close()


@contextmanager
def recording_proxy() -> Iterator[ConnectionRecorder]:
    recorder = ConnectionRecorder()
    try:
        yield recorder
    finally:
        recorder.close()


def ui_env(
    base_env: Mapping[str, str], folder: Path, recorder: ConnectionRecorder, **settings: str
) -> dict[str, str]:
    """``base_env`` in the test profile, ``HOME`` in ``folder/home``, the recorder as the proxy.

    The working directory to pass to ``serving_ui`` is ``folder/work``; both are made here.
    """
    for name in ("home", "work"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    return {
        **base_env,
        "GOVRAG_PROFILE": "test",
        "HOME": str(folder / "home"),
        **recorder.proxy_env(),
        **settings,
    }


@dataclass
class Served:
    """A running ``govrag ui serve``: its process, its port and what it has printed so far."""

    process: subprocess.Popen[bytes]
    port: int
    stdout_path: Path
    stderr_path: Path

    def stdout(self) -> str:
        return self.stdout_path.read_text(encoding="utf-8", errors="replace")

    def stderr(self) -> str:
        return self.stderr_path.read_text(encoding="utf-8", errors="replace")


def _health(port: int) -> int | None:
    try:
        response = httpx.get(f"http://127.0.0.1:{port}{HEALTH}", timeout=1.0, trust_env=False)
    except httpx.TransportError:
        return None
    return response.status_code


def stop(process: subprocess.Popen[bytes], wait_s: float = STOP_WAIT_S) -> None:
    """SIGTERM, as a terminal sends it; SIGKILL only if the process outlives ``wait_s``."""
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=wait_s)


def start_ui(
    govrag_bin: Path, env: Mapping[str, str], port: int, *, cwd: Path, args: Sequence[str] = ()
) -> Served:
    """Start ``govrag ui serve --port <port>`` with its output in two files of ``cwd``."""
    stdout_path = cwd / f"ui-{port}.out"
    stderr_path = cwd / f"ui-{port}.err"
    with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
        process = subprocess.Popen(
            [str(govrag_bin), "ui", "serve", "--port", str(port), *args],
            env=dict(env),
            cwd=cwd,
            stdout=out,
            stderr=err,
        )
    return Served(process, port, stdout_path, stderr_path)


@contextmanager
def serving_ui(
    govrag_bin: Path,
    env: Mapping[str, str],
    port: int,
    *,
    cwd: Path,
    args: Sequence[str] = (),
    wait_s: float = 30.0,
) -> Iterator[Served]:
    """``govrag ui serve`` until the block ends, waited for on its health route, then stopped."""
    served = start_ui(govrag_bin, env, port, cwd=cwd, args=args)
    try:
        deadline = time.monotonic() + wait_s
        while _health(served.port) != 200:
            if served.process.poll() is not None:
                raise AssertionError(
                    f"govrag ui serve ended with {served.process.returncode}: "
                    f"{served.stderr()[-1500:]}"
                )
            if time.monotonic() > deadline:
                raise AssertionError(f"the page did not answer on {HEALTH} within {wait_s} s")
            time.sleep(0.1)
        yield served
    finally:
        stop(served.process)


def handshake(port: int, *, host: str, origin: str, timeout_s: float = 10.0) -> int:
    """The status of a WebSocket handshake on the page's stream, sent to 127.0.0.1:<port>.

    The headers are a browser's: the Host and the Origin as given, and Streamlit's subprotocol.
    """
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    request = (
        f"GET {STREAM} HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "Sec-WebSocket-Protocol: streamlit\r\n"
        f"Origin: {origin}\r\n"
        "\r\n"
    )
    answer = b""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout_s) as sock:
        sock.sendall(request.encode("ascii"))
        while b"\r\n\r\n" not in answer:
            chunk = sock.recv(4096)
            if not chunk:
                break
            answer += chunk
    status_line = answer.split(b"\r\n", 1)[0].decode("ascii", "replace")
    parts = status_line.split(" ")
    if len(parts) < 2 or not parts[0].startswith("HTTP/") or not parts[1].isdigit():
        raise AssertionError(f"the handshake got no HTTP answer: {status_line!r}")
    return int(parts[1])


def listening_pids(port: int) -> list[int]:
    """The processes that listen on the TCP port, whatever their address."""
    result = subprocess.run(
        [lsof(), "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fp"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return sorted({int(line[1:]) for line in result.stdout.splitlines() if line.startswith("p")})
