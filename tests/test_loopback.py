"""Every server GovRAG starts binds 127.0.0.1 only (D2-09; plan 02-02, Task 2)."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from govrag import net
from govrag.dummy import create_app
from govrag.net import BIND_HOST, serve, serve_in_thread
from lsof_helpers import lsof

SRC = Path(__file__).resolve().parents[1] / "src" / "govrag"


def test_there_is_one_bind_host_and_no_host_parameter() -> None:
    assert BIND_HOST == "127.0.0.1"
    assert list(inspect.signature(serve).parameters) == ["app", "port"]
    assert list(inspect.signature(serve_in_thread).parameters) == ["app", "port"]


def _is_a_client_target(func: ast.expr) -> bool:
    # A client's connection target, not a bind address (ruling 90: plan 02-03's db.connect, and
    # the step reporter's host, which is 127.0.0.1 or the mock's service name, D6.1-30).
    is_psycopg_connect = (
        isinstance(func, ast.Attribute)
        and func.attr == "connect"
        and isinstance(func.value, ast.Name)
        and func.value.id == "psycopg"
    )
    return is_psycopg_connect or (isinstance(func, ast.Name) and func.id == "StepReporter")


def _is_the_bind(value: ast.expr) -> bool:
    # net.py binds BIND_HOST or bind_host(): the wildcard only inside the package's image.
    return (isinstance(value, ast.Name) and value.id == "BIND_HOST") or (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "bind_host"
    )


def test_only_net_py_imports_uvicorn_and_names_a_host() -> None:
    problems = []
    for path in sorted(SRC.rglob("*.py")):
        name = path.relative_to(SRC).as_posix()
        source = path.read_text(encoding="utf-8")
        wildcard = source.count("0.0.0.0")
        if wildcard and not (name == "net.py" and wildcard == 1):
            problems.append(f"{name}: holds the wildcard address {wildcard} times")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                modules = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [(node.module or "").split(".")[0]]
            else:
                modules = []
            if "uvicorn" in modules and name != "net.py":
                problems.append(f"{name}: imports uvicorn")
            if not isinstance(node, ast.Call):
                continue
            for keyword in node.keywords:
                if keyword.arg != "host":
                    continue
                if name == "net.py":
                    if not _is_the_bind(keyword.value):
                        problems.append(f"{name}: host= is not BIND_HOST or bind_host()")
                elif not _is_a_client_target(node.func):
                    problems.append(f"{name}: passes host=")
    assert problems == []


# --- D6.1-07: the switch, the bind and the printed lines ---------------------------------------


@pytest.fixture
def marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A marker file that exists, in place of /etc/govrag-image."""
    path = tmp_path / "govrag-image"
    path.write_text("", encoding="utf-8")
    monkeypatch.setattr(net, "IMAGE_MARKER", path)
    return path


def _the_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("GOVRAG_CONTAINER", "1")


def test_the_bind_is_the_loopback_on_this_machine() -> None:
    assert not net.in_package_image()
    assert net.bind_host() == "127.0.0.1"
    assert net.streamlit_options(8501, allowed_hosts=["localhost"], theme={})["server.address"] == (
        net.bind_host()
    )


def test_on_macos_nothing_turns_the_wildcard_on(
    marker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("GOVRAG_CONTAINER", "1")
    assert marker.exists()
    assert not net.in_package_image()
    assert net.bind_host() == "127.0.0.1"


@pytest.mark.parametrize(
    ("variable", "file", "expected"),
    [(True, True, "wildcard"), (True, False, "127.0.0.1"), (False, True, "127.0.0.1")],
    ids=["both", "the variable alone", "the file alone"],
)
def test_on_linux_the_wildcard_needs_the_variable_and_the_file_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: bool, file: bool, expected: str
) -> None:
    marker_file = tmp_path / "govrag-image"
    if file:
        marker_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(net, "IMAGE_MARKER", marker_file)
    monkeypatch.setattr(sys, "platform", "linux")
    if variable:
        monkeypatch.setenv("GOVRAG_CONTAINER", "1")
    else:
        monkeypatch.delenv("GOVRAG_CONTAINER", raising=False)
    host = net.bind_host()
    assert (host != "127.0.0.1") == (expected == "wildcard")
    assert net.streamlit_options(8501, allowed_hosts=["localhost"], theme={})["server.address"] == (
        host
    )


@pytest.mark.parametrize("in_image", [False, True], ids=["outside", "inside"])
def test_serve_binds_what_bind_host_says(
    marker: Path, monkeypatch: pytest.MonkeyPatch, in_image: bool
) -> None:
    import uvicorn

    seen: dict[str, object] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: seen.update(kwargs))
    if in_image:
        _the_image(monkeypatch)
    serve(object(), 8000)
    assert seen["host"] == net.bind_host()
    assert (seen["host"] == "127.0.0.1") is (not in_image)


def test_the_printed_lines_follow_the_switch(marker: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert net.served_at(8000) == "http://127.0.0.1:8000"
    assert net.services_script() == "scripts/dev-services.sh"
    _the_image(monkeypatch)
    assert net.served_at(8000) == "port 8000 of this container"
    assert net.services_script() == "scripts/package.sh"


def test_no_command_prints_a_literal_loopback_line() -> None:
    # The commands print through served_at, so that the image's lines carry no loopback address.
    for path in sorted((SRC / "commands").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "http://127.0.0.1:{" not in text, path.name


def test_streamlit_is_started_without_a_host_parameter() -> None:
    # D6-14 (plan 06-02, Task 1): the page binds BIND_HOST, like every server of GovRAG. Imported
    # here, so that the checks above run whatever this plan has built.
    from govrag.net import serve_streamlit, streamlit_options

    assert list(inspect.signature(serve_streamlit).parameters) == [
        "script",
        "port",
        "allowed_hosts",
        "theme",
    ]
    assert list(inspect.signature(streamlit_options).parameters) == [
        "port",
        "allowed_hosts",
        "theme",
    ]


# Streamlit's server, its configuration and its address look-ups: reached from net.py only.
STREAMLIT_SERVER_PARTS = ("streamlit.web", "streamlit.config", "streamlit.net_util")
STREAMLIT_IMPORTERS = ("net.py", "ui/app.py")


def _imported_modules(node: ast.AST) -> list[str]:
    """The modules an import statement loads: ``from a import b`` loads ``a`` and maybe ``a.b``."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
    return []


def _within(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


def _streamlit_problems(name: str, source: str) -> list[str]:
    problems = []
    for node in ast.walk(ast.parse(source)):
        for module in _imported_modules(node):
            reaches_the_server = any(_within(module, part) for part in STREAMLIT_SERVER_PARTS)
            if reaches_the_server and name != "net.py":
                problems.append(f"{name}: imports {module}")
            elif _within(module, "streamlit") and name not in STREAMLIT_IMPORTERS:
                problems.append(f"{name}: imports {module}")
    return problems


def test_only_net_py_reaches_streamlit_s_server_and_two_modules_import_streamlit() -> None:
    # D6-14 and D6-15 (plan 06-02, Task 1). The rule catches each form of import:
    assert _streamlit_problems("ui/app.py", "from streamlit import config") == [
        "ui/app.py: imports streamlit.config"
    ]
    assert _streamlit_problems("ui/app.py", "import streamlit.web.bootstrap") == [
        "ui/app.py: imports streamlit.web.bootstrap"
    ]
    assert _streamlit_problems("ui/view.py", "import streamlit as st") == [
        "ui/view.py: imports streamlit"
    ]
    assert _streamlit_problems("ui/app.py", "import streamlit as st") == []
    assert _streamlit_problems("net.py", "from streamlit.web import bootstrap") == []
    problems = []
    for path in sorted(SRC.rglob("*.py")):
        name = path.relative_to(SRC).as_posix()
        problems += _streamlit_problems(name, path.read_text(encoding="utf-8"))
    assert problems == []


def _listeners(pid: int) -> list[str]:
    result = subprocess.run(
        [lsof(), "-nP", "-a", "-p", str(pid), "-iTCP", "-sTCP:LISTEN", "-Fn"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return [line[1:] for line in result.stdout.splitlines() if line.startswith("n")]


def test_a_server_in_the_test_process_listens_on_127_0_0_1() -> None:
    with serve_in_thread(create_app()) as url:
        port = int(url.rsplit(":", 1)[1])
        listeners = _listeners(os.getpid())
    assert f"127.0.0.1:{port}" in listeners
    assert [name for name in listeners if name.startswith("*:")] == []


def test_the_command_listens_on_127_0_0_1_only(
    govrag_bin: Path, base_env: dict[str, str], free_port
) -> None:
    port = free_port()
    env = {**base_env, "GOVRAG_PROFILE": "test"}
    process = subprocess.Popen(
        [str(govrag_bin), "dummy", "serve", "--port", str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
                break
            except httpx.TransportError:
                assert time.monotonic() < deadline, "the stand-in did not answer within 10 s"
                time.sleep(0.1)
        assert _listeners(process.pid) == [f"127.0.0.1:{port}"]
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_the_ui_command_listens_on_127_0_0_1_only(
    govrag_bin: Path, base_env: dict[str, str], free_port, tmp_path: Path
) -> None:
    # D6-14 (plan 06-02, Task 2): govrag ui serve passes server.address 127.0.0.1 to Streamlit.
    from ui_serve_helpers import recording_proxy, serving_ui, ui_env

    port = free_port()
    with recording_proxy() as recorder:
        env = ui_env(base_env, tmp_path, recorder)
        with serving_ui(govrag_bin, env, port, cwd=tmp_path / "work") as served:
            assert _listeners(served.process.pid) == [f"127.0.0.1:{port}"]
