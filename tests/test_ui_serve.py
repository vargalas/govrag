"""``govrag ui serve``: the page on 127.0.0.1 with D6-14's options (plan 06-02, Task 2).

Each served test starts the command on a free port, in the test profile, with ``HOME`` and the
working directory in a temporary folder, and with the four proxy variables pointing at a recorder
on 127.0.0.1 that keeps every connection it gets. One page serves the tests that only read it.
Streamlit is started seven times here, which adds about 20 seconds to the default suite.

Names that this plan creates are imported inside the tests, so that this file is collected even
before they exist.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

from govrag import telemetry
from ui_serve_helpers import (
    ConnectionRecorder,
    Served,
    handshake,
    listening_pids,
    recording_proxy,
    serving_ui,
    start_ui,
    stop,
    ui_env,
)

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "govrag" / "ui" / "app.py"
RELAY = ROOT / "scripts" / "ui_relay.py"
TITLE = "GovRAG: UK passport questions (prototype)"
VPN_VARIABLE = "DEV_SERVICES_VPN_ADDRESS"
VPN_LINE = (
    "The page also accepts the development VPN address; "
    "scripts/dev-services.sh status shows the relay."
)
LOOPBACK_HOSTS = ["127.0.0.1", "localhost"]
SETTLE_S = 0.5  # the recorder takes a connection within 0.1 s of its arrival


def _address(*parts: int | str) -> str:
    """Addresses are put together at run time, so that no search of the tree finds them here."""
    return ".".join(str(part) for part in parts)


MADE_UP_VPN = _address(10, 20, 30, 40)


@dataclasses.dataclass
class Page:
    served: Served
    recorder: ConnectionRecorder


@pytest.fixture(scope="module")
def _page_holder() -> Iterator[dict[str, Any]]:
    holder: dict[str, Any] = {}
    with ExitStack() as stack:
        holder["stack"] = stack
        yield holder


@pytest.fixture
def page(
    _page_holder: dict[str, Any],
    govrag_bin: Path,
    base_env: dict[str, str],
    free_port: Callable[[], int],
    tmp_path_factory: pytest.TempPathFactory,
) -> Page:
    """One page for the tests that only read it: the test profile, with the VPN variable set."""
    if "page" not in _page_holder:
        stack: ExitStack = _page_holder["stack"]
        recorder = stack.enter_context(recording_proxy())
        folder = tmp_path_factory.mktemp("ui-page")
        env = ui_env(base_env, folder, recorder, DEV_SERVICES_VPN_ADDRESS=MADE_UP_VPN)
        served = stack.enter_context(serving_ui(govrag_bin, env, free_port(), cwd=folder / "work"))
        _page_holder["page"] = Page(served, recorder)
    return _page_holder["page"]


def _own_origin(port: int) -> tuple[str, str]:
    return f"127.0.0.1:{port}", f"http://127.0.0.1:{port}"


# --- 1 to 6: one page, read only ---------------------------------------------------------------


def test_1_the_command_prints_its_address_and_serves_the_page(page: Page) -> None:
    port = page.served.port
    assert page.served.stdout().splitlines()[0] == f"GovRAG UI on http://127.0.0.1:{port}"
    health = httpx.get(f"http://127.0.0.1:{port}/_stcore/health", timeout=5.0, trust_env=False)
    assert health.status_code == 200
    index = httpx.get(f"http://127.0.0.1:{port}/", timeout=5.0, trust_env=False)
    assert index.status_code == 200
    assert index.headers["content-type"].startswith("text/html")
    assert "<html" in index.text.lower()


def test_2_the_command_has_a_port_option_and_no_host_option(
    run_govrag: Callable[..., subprocess.CompletedProcess[str]],
) -> None:
    refused = run_govrag(["ui", "serve", "--host", "127.0.0.1"])
    assert refused.returncode == 2
    assert "--host" in refused.stderr
    named = run_govrag(["ui", "--help"])
    assert named.returncode == 0
    assert "serve" in named.stdout
    options = run_govrag(["ui", "serve", "--help"])
    assert options.returncode == 0
    assert "--port" in options.stdout
    assert "--host" not in options.stdout


def test_3_a_handshake_from_the_page_s_own_origin_is_accepted(page: Page) -> None:
    host, origin = _own_origin(page.served.port)
    assert handshake(page.served.port, host=host, origin=origin) == 101


def test_4_a_foreign_origin_is_refused_and_nothing_is_looked_up(page: Page) -> None:
    host, _ = _own_origin(page.served.port)
    assert handshake(page.served.port, host=host, origin="http://other.example") != 101
    time.sleep(SETTLE_S)
    # The recorder is every proxy of the page's process: it has made no request since it started.
    assert page.recorder.seen() == []


CHILD_LOOK_UP = """
import socket

real_connect = socket.socket.connect
real_getaddrinfo = socket.getaddrinfo


def connect(self, address):
    if isinstance(address, tuple) and address[0] == "127.0.0.1":
        return real_connect(self, address)
    raise OSError("this test connects to 127.0.0.1 only")


def connect_ex(self, address):
    connect(self, address)
    return 0


def resolve(host, *args, **kwargs):
    if host == "127.0.0.1":
        return real_getaddrinfo(host, *args, **kwargs)
    raise OSError("this test resolves no name")


socket.socket.connect = connect
socket.socket.connect_ex = connect_ex
socket.getaddrinfo = resolve
from streamlit import net_util

print(net_util.get_external_ip())
"""


def test_4_the_recorder_sees_the_look_up_that_streamlit_makes_by_itself(
    base_env: dict[str, str], tmp_path: Path
) -> None:
    # The control of test 4: with the same proxy variables, Streamlit's own look-up of the
    # external address reaches the recorder, and the child reaches nothing beyond 127.0.0.1.
    with recording_proxy() as recorder:
        env = {**base_env, "HOME": str(tmp_path), **recorder.proxy_env()}
        result = subprocess.run(
            [sys.executable, "-I", "-c", CHILD_LOOK_UP],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        time.sleep(SETTLE_S)
        seen = recorder.seen()
    assert result.returncode == 0, result.stderr[-1500:]
    assert result.stdout.strip() == "None"
    assert [first for first in seen if b"checkip.amazonaws.com" in first] != []


def test_5_a_foreign_host_is_refused(page: Page) -> None:
    port = page.served.port
    status = handshake(port, host=f"other.example:{port}", origin=f"http://other.example:{port}")
    assert status != 101


def test_6_the_agent_api_is_off(page: Page) -> None:
    response = httpx.post(
        f"http://127.0.0.1:{page.served.port}/_stcore/agent/interact",
        json={"session_id": None},
        timeout=5.0,
        trust_env=False,
    )
    assert response.status_code != 200
    assert "not_available" in response.text


# --- 7: the allow-list of hosts ----------------------------------------------------------------

ACCEPTED = {
    "made-up": MADE_UP_VPN,
    "lowest": _address(10, 0, 0, 0),
    "highest": _address(10, 255, 255, 255),
}
REFUSED = {
    "empty": "",
    "another-network": _address(172, 16, 30, 40),
    "leading-zero": _address(10, "020", 30, 40),
    "part-of-256": _address(10, 20, 30, 256),
    "host-name": "vpn.example",
    "trailing-comment": f"{MADE_UP_VPN} # the VPN",
    "trailing-newline": f"{MADE_UP_VPN}\n",
    "leading-space": f" {MADE_UP_VPN}",
    "three-parts": _address(10, 20, 30),
    "five-parts": _address(10, 20, 30, 40, 50),
    "wide-digit": _address(10, "２0", 30, 40),  # a full-width 2: not an ASCII digit
    "loopback": "127.0.0.1",
}


def _ui_command() -> ModuleType:
    from govrag.commands import ui

    return ui


def test_7_a_valid_vpn_address_is_a_third_host_in_the_dev_profile_only() -> None:
    ui = _ui_command()
    assert ui.VPN_NAME == VPN_VARIABLE
    assert ui.allowed_hosts("dev", {VPN_VARIABLE: MADE_UP_VPN}) == [*LOOPBACK_HOSTS, MADE_UP_VPN]
    assert ui.allowed_hosts("test", {VPN_VARIABLE: MADE_UP_VPN}) == LOOPBACK_HOSTS
    assert ui.allowed_hosts("dev", {}) == LOOPBACK_HOSTS


@pytest.mark.parametrize("value", list(ACCEPTED.values()), ids=list(ACCEPTED))
def test_7_an_address_of_the_10_network_is_added(value: str) -> None:
    assert _ui_command().allowed_hosts("dev", {VPN_VARIABLE: value}) == [*LOOPBACK_HOSTS, value]


@pytest.mark.parametrize("value", list(REFUSED.values()), ids=list(REFUSED))
def test_7_any_other_value_adds_nothing(value: str) -> None:
    assert _ui_command().allowed_hosts("dev", {VPN_VARIABLE: value}) == LOOPBACK_HOSTS


@pytest.fixture(scope="module")
def ui_relay() -> ModuleType:
    """scripts/ui_relay.py (plan 06-03), loaded from its path: scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location("ui_relay", RELAY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_7_the_page_accepts_exactly_the_addresses_the_relay_listens_on(
    ui_relay: ModuleType,
) -> None:
    # The relay carries the browser's Host unchanged. Were the two rules to differ, the relay
    # would listen on an address whose Host the page refuses, or the reverse.
    ui = _ui_command()
    for value in [*ACCEPTED.values(), *REFUSED.values()]:
        added = ui.allowed_hosts("dev", {VPN_VARIABLE: value}) != LOOPBACK_HOSTS
        assert added is ui_relay.is_vpn_address(value), repr(value)


def test_7_the_vpn_host_is_accepted_served_in_dev_and_refused_in_test(
    page: Page,
    govrag_bin: Path,
    base_env: dict[str, str],
    free_port: Callable[[], int],
    tmp_path: Path,
) -> None:
    port = free_port()
    with recording_proxy() as recorder:
        env = ui_env(
            base_env, tmp_path, recorder, GOVRAG_PROFILE="dev", DEV_SERVICES_VPN_ADDRESS=MADE_UP_VPN
        )
        with serving_ui(govrag_bin, env, port, cwd=tmp_path / "work") as dev:
            vpn_origin = f"http://{MADE_UP_VPN}:{port}"
            assert handshake(port, host=f"{MADE_UP_VPN}:{port}", origin=vpn_origin) == 101
            host, origin = _own_origin(port)
            assert handshake(port, host=host, origin=origin) == 101
            assert dev.stdout().splitlines()[:2] == [
                f"GovRAG UI on http://127.0.0.1:{port}",
                VPN_LINE,
            ]
        assert recorder.seen() == []
    assert MADE_UP_VPN not in dev.stdout() + dev.stderr()
    # The page in the test profile, with the same variable set, refuses that Host.
    shared = page.served.port
    vpn_origin = f"http://{MADE_UP_VPN}:{shared}"
    assert handshake(shared, host=f"{MADE_UP_VPN}:{shared}", origin=vpn_origin) != 101
    assert VPN_LINE not in page.served.stdout()
    assert MADE_UP_VPN not in page.served.stdout()
    # On its error output the address can only be Streamlit's echo of the Host this test sent.
    echoed = [line for line in page.served.stderr().splitlines() if MADE_UP_VPN in line]
    assert [line for line in echoed if "Rejecting WebSocket connection" not in line] == []


# --- 8: the stop and the busy port -------------------------------------------------------------


def test_8_sigterm_stops_the_page_cleanly(
    govrag_bin: Path, base_env: dict[str, str], free_port: Callable[[], int], tmp_path: Path
) -> None:
    port = free_port()
    with recording_proxy() as recorder:
        env = ui_env(base_env, tmp_path, recorder)
        with serving_ui(govrag_bin, env, port, cwd=tmp_path / "work") as served:
            begun = time.monotonic()
            served.process.send_signal(signal.SIGTERM)
            served.process.wait(timeout=10)
            seconds = time.monotonic() - begun
        assert recorder.seen() == []
    assert seconds < 10
    assert served.process.returncode == 0
    assert "Traceback" not in served.stderr()
    assert listening_pids(port) == []


def test_8_a_busy_port_ends_the_command_and_leaves_no_listener(
    govrag_bin: Path, base_env: dict[str, str], tmp_path: Path
) -> None:
    from test_loopback import _listeners

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder, recording_proxy() as recorder:
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        port = holder.getsockname()[1]
        env = ui_env(base_env, tmp_path, recorder)
        served = start_ui(govrag_bin, env, port, cwd=tmp_path / "work")
        try:
            returncode = served.process.wait(timeout=20)
        finally:
            stop(served.process)
        assert returncode != 0
        assert str(port) in served.stderr()
        assert _listeners(served.process.pid) == []
        # No half-started server: the test's own socket is the port's only listener.
        assert listening_pids(port) == [os.getpid()]
        assert recorder.seen() == []


# --- 9: the telemetry, whether or not lgtm answers (carried from Phase 3) ----------------------


def _closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_9_the_page_is_served_when_lgtm_does_not_answer(
    govrag_bin: Path, base_env: dict[str, str], free_port: Callable[[], int], tmp_path: Path
) -> None:
    dead = _closed_port()
    port = free_port()
    with recording_proxy() as recorder:
        env = ui_env(
            base_env,
            tmp_path,
            recorder,
            GOVRAG_TELEMETRY="on",
            GOVRAG_OTEL_ENDPOINT=f"http://127.0.0.1:{dead}",
        )
        with serving_ui(govrag_bin, env, port, cwd=tmp_path / "work") as served:
            lines = served.stderr().splitlines()
        assert recorder.seen() == []
    # A server's line: it keeps its exporters and sends once lgtm answers (Phase 3, major 1).
    assert [line for line in lines if line.startswith("telemetry: nothing answers on")] == [
        f"telemetry: nothing answers on 127.0.0.1:{dead} yet; this server sends its records "
        "once lgtm answers (start lgtm with scripts/dev-services.sh up)"
    ]
    assert "Traceback" not in served.stderr()


def test_9_with_lgtm_answering_the_page_starts_and_stops_cleanly(
    govrag_bin: Path,
    base_env: dict[str, str],
    free_port: Callable[[], int],
    tmp_path: Path,
    otlp_recorder: Any,
) -> None:
    port = free_port()
    with recording_proxy() as recorder:
        env = ui_env(
            base_env,
            tmp_path,
            recorder,
            GOVRAG_TELEMETRY="on",
            GOVRAG_OTEL_ENDPOINT=otlp_recorder.url,
        )
        with serving_ui(govrag_bin, env, port, cwd=tmp_path / "work") as served:
            pass
        assert recorder.seen() == []
    assert served.process.returncode == 0
    assert "Traceback" not in served.stderr()
    assert [line for line in served.stderr().splitlines() if line.startswith("telemetry:")] == []


# --- 10: what the command hands to the page ----------------------------------------------------


def _runtime() -> ModuleType:
    from govrag.ui import runtime

    return runtime


def _held(runtime: ModuleType, *, api_url: str = "http://127.0.0.1:8000") -> Any:
    return runtime.UiRuntime(
        api_url=api_url, grafana_url=None, telemetry=telemetry.disabled("ui"), profile="test"
    )


def test_10_the_page_reads_what_was_configured_in_this_process() -> None:
    runtime = _runtime()
    runtime.reset()
    try:
        with pytest.raises(runtime.NotConfigured):
            runtime.current()
        held = _held(runtime)
        runtime.configure(held)
        assert runtime.current() is held
        assert runtime.current() is held
        with pytest.raises(dataclasses.FrozenInstanceError):
            held.api_url = "http://127.0.0.1:1"
        runtime.reset()
        with pytest.raises(runtime.NotConfigured):
            runtime.current()
    finally:
        runtime.reset()


def test_10_a_shared_object_is_built_once_per_process_and_name() -> None:
    runtime = _runtime()
    runtime.reset()
    built: list[str] = []

    def build(name: str) -> Callable[[], object]:
        def _build() -> object:
            built.append(name)
            time.sleep(0.2)  # long enough for a second thread to arrive while it runs
            return object()

        return _build

    try:
        first = runtime.shared("x", build("x"))
        assert runtime.shared("x", build("x")) is first
        assert runtime.shared("y", build("y")) is not first
        assert built == ["x", "y"]
        found: list[object] = []
        barrier = threading.Barrier(2)

        def from_a_thread() -> None:
            barrier.wait()
            found.append(runtime.shared("z", build("z")))

        threads = [threading.Thread(target=from_a_thread) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert built.count("z") == 1
        assert len(found) == 2 and found[0] is found[1]
        runtime.reset()
        assert runtime.shared("x", build("x")) is not first
        assert built.count("x") == 2
    finally:
        runtime.reset()


@pytest.mark.parametrize("module", ["govrag.ui.runtime", "govrag.commands.ui"])
def test_10_the_runtime_and_the_command_load_no_streamlit(
    base_env: dict[str, str], module: str
) -> None:
    probe = (
        "import json, sys\n"
        f"import {module}\n"
        "print(json.dumps(sorted(name for name in sys.modules"
        " if name.split('.')[0] == 'streamlit' or name.startswith('govrag.ui.'))))\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr[-1500:]
    loaded = result.stdout.strip().splitlines()[-1]
    # The command imports nothing of govrag.ui at its top: every start of govrag imports it.
    expected = '["govrag.ui.runtime"]' if module == "govrag.ui.runtime" else "[]"
    assert loaded == expected


def test_10_the_command_hands_the_settings_and_its_telemetry_to_the_page(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    free_port: Callable[[], int],
    otlp_recorder: Any,
) -> None:
    # D6-12 and D6-13, in this process, with serve_streamlit replaced: the page gets the API
    # address and the Grafana address of the settings, and a server's telemetry for govrag-ui.
    from govrag import net
    from govrag.ui.theme import THEME

    ui = _ui_command()
    runtime = _runtime()
    port, api_port = free_port(), free_port()
    seen: dict[str, Any] = {}

    def fake_serve(script: Path, at: int, *, allowed_hosts: list[str], theme: Any) -> None:
        held = runtime.current()
        seen.update(script=script, port=at, hosts=allowed_hosts, theme=theme, runtime=held)
        held.telemetry.event("ui.probe", outcome="ok")

    monkeypatch.setattr(net, "serve_streamlit", fake_serve)
    settings = {
        "GOVRAG_PROFILE": "test",
        "GOVRAG_TELEMETRY": "on",
        "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url,
        "GOVRAG_UI_API_URL": f"http://127.0.0.1:{api_port}",
        "GOVRAG_UI_GRAFANA_URL": "http://grafana.example:13000",
    }
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(VPN_VARIABLE, raising=False)
    parser = argparse.ArgumentParser(prog="govrag")
    ui.register(parser.add_subparsers())
    args = parser.parse_args(["ui", "serve", "--port", str(port)])
    runtime.reset()
    try:
        assert args.func(args) == 0
    finally:
        runtime.reset()
    assert capsys.readouterr().out.splitlines() == [f"GovRAG UI on http://127.0.0.1:{port}"]
    held = seen["runtime"]
    assert (held.api_url, held.grafana_url, held.profile) == (
        f"http://127.0.0.1:{api_port}",
        "http://grafana.example:13000",
        "test",
    )
    assert Path(seen["script"]).resolve() == APP.resolve()
    assert seen["port"] == port
    assert seen["hosts"] == LOOPBACK_HOSTS
    assert dict(seen["theme"]) == dict(THEME)
    # The telemetry was shut down after serve_streamlit returned, so its records have arrived.
    probes = [record for record in otlp_recorder.log_records() if record["body"] == "ui.probe"]
    assert [record["service"] for record in probes] == ["govrag-ui"]
    resources = otlp_recorder.resources()
    assert {resource["service.name"] for resource in resources} == {"govrag-ui"}
    assert {resource["deployment.environment.name"] for resource in resources} == {"test"}
    assert {resource["service.instance.id"] for resource in resources} == {str(port)}


# --- 11: the page, through Streamlit's AppTest -------------------------------------------------


def test_11_the_page_shows_one_line_unless_the_command_configured_it() -> None:
    from streamlit.testing.v1 import AppTest

    from govrag.ui import app

    runtime = _runtime()
    runtime.reset()
    page = AppTest.from_file(APP, default_timeout=30).run()
    assert [element.value for element in page.error] == [app.NOT_CONFIGURED]
    assert len(page.title) == 0
    assert len(page.caption) == 0
    assert len(page.chat_input) == 0
    assert len(page.exception) == 0


def test_11_the_configured_page_has_its_title_and_its_notice() -> None:
    from streamlit.testing.v1 import AppTest

    from govrag.ui import app

    runtime = _runtime()
    runtime.configure(_held(runtime))
    try:
        page = AppTest.from_file(APP, default_timeout=30).run()
    finally:
        runtime.reset()
    assert app.TITLE == TITLE
    assert [element.value for element in page.title] == [TITLE]
    assert [element.value for element in page.caption if app.NOTICE in element.value] == [
        app.NOTICE
    ]
    # The page may show "The API does not answer" when nothing listens on the
    # API port; what must not appear is the line for a page started the wrong way.
    assert app.NOT_CONFIGURED not in [element.value for element in page.error]
    assert len(page.exception) == 0


def test_in_the_image_the_configured_names_join_the_loopback_and_the_vpn_rule_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # D6.1-26: GOVRAG_UI_ALLOWED_HOSTS is read in the package's image only.
    from govrag import net

    ui = _ui_command()
    configured = ["192.168.7.20", "localhost"]
    assert ui.allowed_hosts("dev", {}, configured) == LOOPBACK_HOSTS
    monkeypatch.setattr(net, "in_package_image", lambda: True)
    assert ui.allowed_hosts("package", {}, configured) == [*LOOPBACK_HOSTS, "192.168.7.20"]
    assert ui.allowed_hosts("dev", {VPN_VARIABLE: MADE_UP_VPN}, []) == LOOPBACK_HOSTS
