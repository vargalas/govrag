"""Fixtures of the page's tests (plan 06-07): the page under AppTest, against the fake API.

``ui_page()`` returns an ``AppTest`` of ``src/govrag/ui/app.py`` whose runtime holds the fake
API's address and the in-memory telemetry ``ui_memory``; the runtime is reset after each test, and
the clients that the page built are closed. Every server is the fake API of ``tests/ui_fake_api.py``
on 127.0.0.1, on a free port, stopped at the test's end.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from otel_helpers import Memory
from ui_fake_api import FakeApi, fake_api

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "govrag" / "ui" / "app.py"
RECORDS = ROOT / "data" / "records"


@pytest.fixture
def ui_memory() -> Memory:
    """The page's telemetry, kept in memory."""
    return Memory("ui")


@pytest.fixture
def fake() -> Iterator[FakeApi]:
    """The fake API, with the three fictitious records and a ready ``/ready``."""
    with fake_api() as api:
        api.records = [json.loads(path.read_text()) for path in sorted(RECORDS.glob("R-*.json"))]
        yield api


def _forget_runtime() -> None:
    from govrag.ui import runtime

    for held in list(runtime._shared.values()):
        close = getattr(held, "close", None)
        if callable(close):
            close()
    runtime.reset()


@pytest.fixture
def ui_page(fake: FakeApi, ui_memory: Memory) -> Iterator[Callable[..., AppTest]]:
    """A function ``(api_url=None, grafana_url=None) -> AppTest``, set up as the command does."""
    from govrag.ui import runtime

    _forget_runtime()

    def make(api_url: str | None = None, grafana_url: str | None = None) -> AppTest:
        runtime.configure(
            runtime.UiRuntime(
                api_url=api_url or fake.url,
                grafana_url=grafana_url,
                telemetry=ui_memory.telemetry,
                profile="test",
            )
        )
        return AppTest.from_file(APP, default_timeout=30)

    try:
        yield make
    finally:
        _forget_runtime()


@pytest.fixture
def dead_url() -> str:
    """The address of a port where nothing listens."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"
