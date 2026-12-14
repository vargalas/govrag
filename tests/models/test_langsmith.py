"""Tracing with the placeholder key never breaks or holds up a call (plan 02-05, Task 3).

The LangSmith look-alike answers every request with 401, as LangSmith does for the placeholder.
langsmith reads its environment once per process, so every run is a new process. An interrupt
while the command waits for its traces ends it at once (plan 05-08, Task 1).
"""

from __future__ import annotations

import re
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[2]
CHECK_SENTENCE = "Reply with the single word: ready"
REJECTED = re.compile(r"Failed to (multipart|batch) ingest runs")


def _placeholder() -> str:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    (value,) = re.findall(r"^LANGSMITH_API_KEY=(.*)$", text, flags=re.MULTILINE)
    return value.strip()


PLACEHOLDER = _placeholder()


class FakeLangSmith:
    def __init__(self) -> None:
        self.url = ""
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def create_app(self) -> FastAPI:
        app = FastAPI()

        @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
        async def catch_all(path: str, request: Request) -> JSONResponse:
            body = await request.body()
            with self._lock:
                self.requests.append(
                    {
                        "method": request.method,
                        "path": f"/{path}",
                        "headers": {k.lower(): v for k, v in request.headers.items()},
                        "body": body,
                    }
                )
            return JSONResponse({"detail": "Invalid token"}, status_code=401)

        return app


@pytest.fixture
def fake_langsmith() -> Iterator[FakeLangSmith]:
    from govrag.net import serve_in_thread

    fake = FakeLangSmith()
    with serve_in_thread(fake.create_app()) as url:
        fake.url = url
        yield fake


@pytest.fixture
def silent_endpoint() -> Iterator[str]:
    """Takes connections and never answers (plan check M8)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(64)
        yield f"http://127.0.0.1:{server.getsockname()[1]}"


def _tracing(endpoint: str, *, on: bool = True) -> dict[str, str]:
    return {
        "LANGSMITH_TRACING": "true" if on else "false",
        "LANGSMITH_API_KEY": PLACEHOLDER,
        "LANGSMITH_ENDPOINT": endpoint,
        "LANGSMITH_PROJECT": "govrag-test",
    }


def _stand_ins(base_env: dict[str, str], stand_in_url: str) -> dict[str, str]:
    return base_env | {
        "GOVRAG_PROFILE": "test",
        "GOVRAG_CHAT_BACKEND": "stand-in",
        "GOVRAG_EMBED_BACKEND": "stand-in",
        "GOVRAG_CHAT_BASE_URL": f"{stand_in_url}/v1",
        "GOVRAG_EMBED_BASE_URL": f"{stand_in_url}/v1",
    }


def _timed(run_govrag, env: dict[str, str]):
    started = time.monotonic()
    result = run_govrag(["models", "check"], env=env, timeout=60)
    return result, time.monotonic() - started


# --- 23: flush_traces in this process ------------------------------------------------------------


def test_flush_traces_returns_at_once_when_tracing_is_off() -> None:
    from govrag.llm import tracing

    started = time.monotonic()
    assert tracing.tracing_on() is False
    assert tracing.flush_traces() is True
    assert time.monotonic() - started < 0.5


def test_tracing_on_is_false_when_langsmith_cannot_tell(monkeypatch) -> None:
    import langsmith.utils

    from govrag.llm import tracing

    def raises(*args: object, **kwargs: object) -> bool:
        raise RuntimeError("made-up failure")

    monkeypatch.setattr(langsmith.utils, "tracing_is_enabled", raises)
    assert tracing.tracing_on() is False


def test_flush_traces_never_raises_and_never_waits_long(monkeypatch) -> None:
    import langchain_core.tracers.langchain as tracers

    from govrag.llm import tracing

    monkeypatch.setattr(tracing, "tracing_on", lambda: True)

    def raises() -> None:
        raise RuntimeError("made-up failure")

    monkeypatch.setattr(tracers, "wait_for_all_tracers", raises)
    assert tracing.flush_traces(timeout_s=0.5) is False

    release = threading.Event()
    monkeypatch.setattr(tracers, "wait_for_all_tracers", lambda: release.wait(30))
    started = time.monotonic()
    assert tracing.flush_traces(timeout_s=0.5) is False
    assert time.monotonic() - started < 2
    release.set()

    monkeypatch.setattr(tracers, "wait_for_all_tracers", lambda: None)
    assert tracing.flush_traces(timeout_s=0.5) is True


# --- 24 to 26: the command with tracing on -----------------------------------------------------


def test_the_placeholder_key_is_refused_and_the_call_succeeds(
    run_govrag, base_env, stand_in_url, fake_langsmith
) -> None:
    result, _ = _timed(
        run_govrag, _stand_ins(base_env, stand_in_url) | _tracing(fake_langsmith.url)
    )
    assert result.returncode == 0
    assert result.stdout.splitlines()[0].startswith("chat: model govrag-dummy | ")
    keys = [
        r["headers"]["x-api-key"] for r in fake_langsmith.requests if "x-api-key" in r["headers"]
    ]
    assert len(keys) >= 1
    assert set(keys) == {PLACEHOLDER}
    assert REJECTED.search(result.stderr)
    assert "Authentication failed for" in result.stderr
    assert CHECK_SENTENCE not in result.stderr


def test_tracing_off_sends_nothing(run_govrag, base_env, stand_in_url, fake_langsmith) -> None:
    env = _stand_ins(base_env, stand_in_url) | _tracing(fake_langsmith.url, on=False)
    result, _ = _timed(run_govrag, env)
    assert result.returncode == 0
    assert fake_langsmith.requests == []


def test_a_closed_tracing_endpoint_holds_nothing_up(
    run_govrag, base_env, stand_in_url, free_port
) -> None:
    env = _stand_ins(base_env, stand_in_url) | _tracing(f"http://127.0.0.1:{free_port()}")
    result, elapsed = _timed(run_govrag, env)
    assert result.returncode == 0
    assert len(result.stdout.splitlines()) == 2
    assert elapsed < 30


def test_a_silent_tracing_endpoint_holds_nothing_up(
    run_govrag, base_env, stand_in_url, silent_endpoint
) -> None:
    env = _stand_ins(base_env, stand_in_url) | _tracing(silent_endpoint)
    result, elapsed = _timed(run_govrag, env)
    assert result.returncode == 0
    assert len(result.stdout.splitlines()) == 2
    assert elapsed < 30


# --- 27: the two keys stay apart -----------------------------------------------------------------


def test_the_trace_holds_the_model_but_not_the_model_server_s_key(
    run_govrag, fake_server, server_env, fake_langsmith, sentinel_key
) -> None:
    env = server_env | _tracing(fake_langsmith.url) | {"LANGSMITH_DISABLE_RUN_COMPRESSION": "true"}
    result, _ = _timed(run_govrag, env)
    assert result.returncode == 0
    to_the_model_server = [
        name
        for request in fake_server.requests
        for name, value in request["headers"].items()
        if PLACEHOLDER in value
    ]
    assert to_the_model_server == []
    bodies = [r for r in fake_langsmith.requests if r["body"]]
    assert [r["path"] for r in bodies if "content-encoding" in r["headers"]] == []
    assert any(b"govrag/gemma-4-26b-a4b-it:q4_k_m" in r["body"] for r in bodies)
    assert [r["path"] for r in bodies if sentinel_key.encode() in r["body"]] == []
    assert sentinel_key not in result.stdout + result.stderr
    assert CHECK_SENTENCE not in result.stderr


# --- an interrupt during the trace flush (plan 05-08, test 7; 04-RECHECK.md, RC-4) ---------------


def _start_interruptible(
    command: list[str], env: dict[str, str], stderr: TextIO
) -> subprocess.Popen[str]:
    """Start ``command`` so that SIGINT raises ``KeyboardInterrupt`` in it, as at a terminal.

    An ignored signal stays ignored through exec, and a test run started in the background by a
    shell without job control ignores SIGINT: the command would never see the interrupt. A handled
    signal is set back to its default by exec, and the command's Python then installs its handler.
    """
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
        )
    finally:
        signal.signal(signal.SIGINT, previous)


def test_an_interrupt_during_the_trace_flush_ends_the_command_at_once(
    govrag_bin: Path,
    base_env: dict[str, str],
    stand_in_url: str,
    silent_endpoint: str,
    tmp_path: Path,
) -> None:
    # The flush waits up to 10 s on a port that never answers, where a person presses Ctrl-C. The
    # command must then end at once with 130, not wait for langsmith's sender thread.
    env = _stand_ins(base_env, stand_in_url) | _tracing(silent_endpoint)
    lines: list[str] = []
    printed = threading.Event()
    with (tmp_path / "stderr.txt").open("w", encoding="utf-8") as stderr:
        process = _start_interruptible([str(govrag_bin), "models", "check"], env, stderr)

        def _read() -> None:
            for line in process.stdout:
                lines.append(line)
                if len(lines) == 2:  # the embeddings line, the second and last
                    break
            printed.set()

        reader = threading.Thread(target=_read, name="test-read-stdout", daemon=True)
        reader.start()
        try:
            assert printed.wait(30), "models check did not print its two lines within 30 s"
            assert len(lines) == 2, f"models check ended after {len(lines)} lines"
            time.sleep(0.5)  # well inside the flush's wait of 10 s
            process.send_signal(signal.SIGINT)
            interrupted = time.monotonic()
            try:
                code = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pytest.fail("models check was still running 5 s after the interrupt", pytrace=False)
            print(f"models check ended {time.monotonic() - interrupted:.2f} s after the interrupt")
            assert code == 130
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            reader.join(5)
            process.stdout.close()
