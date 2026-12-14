"""Test fences and shared fixtures.

At import time, before anything of the project, langchain or langsmith is imported, this file:

1. takes the real secrets out of the process environment and keeps them in a private holder
   whose ``repr`` shows names only;
2. removes every ``GOVRAG_*``, ``OPENAI_*``, ``LANGCHAIN_*``, ``LANGSMITH_*`` and ``OTEL_*``
   variable, switches LangSmith tracing off, and switches GovRAG's telemetry off (D3-11);
3. defines the network fence: during each test a connection to any address other than the
   loopback fails at once, unless the test is marked ``live``.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from secret_env import SecretEnv

SECRET_NAMES = (
    "LANGSMITH_API_KEY",
    "POSTGRES_PASSWORD",
    "GRAFANA_ADMIN_PASSWORD",
)
CLEARED_PREFIXES = ("GOVRAG_", "OPENAI_", "LANGCHAIN_", "LANGSMITH_", "OTEL_")
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}


class _HeldSecrets:
    """Secret values taken out of the test process. Its repr names the keys, never a value."""

    def __init__(self, values: Mapping[str, str]) -> None:
        self.__values = dict(values)

    def get(self, name: str) -> str | None:
        return self.__values.get(name)

    def __repr__(self) -> str:
        return f"<held secrets: {', '.join(sorted(self.__values)) or 'none'}>"

    __str__ = __repr__


# Every name is removed, also when its value is empty; only non-empty values are held.
_HELD = _HeldSecrets({name: value for name in SECRET_NAMES if (value := os.environ.pop(name, ""))})
for _name in [n for n in os.environ if n.startswith(CLEARED_PREFIXES)]:
    del os.environ[_name]
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["GOVRAG_TELEMETRY"] = "off"


# --- the network fence -------------------------------------------------------------------------

_REAL_CONNECT = socket.socket.connect
_REAL_CONNECT_EX = socket.socket.connect_ex


def _check_address(address: object) -> None:
    if isinstance(address, str | bytes):  # a Unix socket path
        return
    host = address[0] if isinstance(address, tuple) and address else address
    if host in LOOPBACK_HOSTS:
        return
    raise RuntimeError(
        f"network fence: this test tried to reach {host}; "
        "only a test marked live may leave the loopback"
    )


def _fenced_connect(self: socket.socket, address: object) -> None:
    _check_address(address)
    return _REAL_CONNECT(self, address)


def _fenced_connect_ex(self: socket.socket, address: object) -> int:
    _check_address(address)
    return _REAL_CONNECT_EX(self, address)


@pytest.fixture(autouse=True)
def network_fence(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any connection that leaves the loopback, unless the test is marked live."""
    if request.node.get_closest_marker("live") is not None:
        return
    monkeypatch.setattr(socket.socket, "connect", _fenced_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _fenced_connect_ex)


# --- fixtures for later plans ------------------------------------------------------------------


@pytest.fixture
def govrag_bin() -> Path:
    path = Path(sys.executable).with_name("govrag")
    assert path.exists(), "the govrag console script is not installed: run uv sync --locked"
    return path


@pytest.fixture
def base_env() -> dict[str, str]:
    """A clean environment for subprocesses: no secret and no project setting."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "LANG": "en_US.UTF-8",
        "LANGSMITH_TRACING": "false",
        "GOVRAG_TELEMETRY": "off",
    }
    if os.environ.get("TMPDIR"):
        env["TMPDIR"] = os.environ["TMPDIR"]
    return env


@pytest.fixture
def run_govrag(
    govrag_bin: Path, base_env: dict[str, str]
) -> Callable[..., subprocess.CompletedProcess[str]]:
    def _run(
        args: Sequence[str], env: Mapping[str, str] | None = None, timeout: float = 60
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(govrag_bin), *args],
            env=dict(base_env if env is None else env),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    return _run


@pytest.fixture
def free_port() -> Callable[[], int]:
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    return _free_port


def _marker_of(request: pytest.FixtureRequest) -> str | None:
    for marker in ("live", "docker"):
        if request.node.get_closest_marker(marker) is not None:
            return marker
    return None


@pytest.fixture
def held_secret(request: pytest.FixtureRequest) -> Callable[[str], str]:
    """The real value of one secret, for the one place that needs it."""

    def _get(name: str) -> str:
        if name not in SECRET_NAMES:
            raise KeyError(f"{name} is not one of the held secret names")
        value = _HELD.get(name)
        if not value:
            marker = _marker_of(request) or "live"
            pytest.fail(
                "run this test through dotenvx: "
                f"dotenvx run -q -f .env -- uv run pytest -m {marker}",
                pytrace=False,
            )
        return value

    return _get


def _require_marker(request: pytest.FixtureRequest, fixture: str) -> None:
    if _marker_of(request) is None:
        pytest.fail(f"only a test marked live or docker may use {fixture}", pytrace=False)


@pytest.fixture
def docker_env(
    request: pytest.FixtureRequest,
    base_env: dict[str, str],
    held_secret: Callable[[str], str],
) -> SecretEnv:
    """The base environment and the two service passwords; merge with ``|`` only."""
    _require_marker(request, "docker_env")
    return SecretEnv(base_env) | {
        "POSTGRES_PASSWORD": held_secret("POSTGRES_PASSWORD"),
        "GRAFANA_ADMIN_PASSWORD": held_secret("GRAFANA_ADMIN_PASSWORD"),
    }


@pytest.fixture
def live_env(request: pytest.FixtureRequest, base_env: dict[str, str]) -> SecretEnv:
    """The base environment for the local model server (Docker Model Runner); merge with ``|``.

    The local server needs no key. Model Runner's gemma thinks unless told not to, so the reasoning
    effort is ``none``, as the package's runner route sets it.
    """
    _require_marker(request, "live_env")
    return SecretEnv(base_env) | {"GOVRAG_PROFILE": "dev", "GOVRAG_CHAT_REASONING_EFFORT": "none"}


# --- telemetry (Phase 3) -----------------------------------------------------------------------


@pytest.fixture
def otel_memory():
    """GovRAG's telemetry around in-memory exporters; shut down after the test."""
    from otel_helpers import Memory

    held = Memory()
    yield held
    held.telemetry.shutdown()


@pytest.fixture
def otlp_recorder():
    """An OTLP/HTTP receiver on 127.0.0.1 that keeps every request (``.url``, ``.requests``)."""
    from govrag.net import serve_in_thread
    from otel_helpers import Recorder

    held = Recorder()
    with serve_in_thread(held.app) as url:
        held.url = url
        yield held


@pytest.fixture
def silent_port():
    """A port on 127.0.0.1 that accepts connections and never answers, like a hung lgtm."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(64)
        yield sock.getsockname()[1]
