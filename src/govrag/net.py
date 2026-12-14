"""The only place in GovRAG that starts a server. Every server binds 127.0.0.1 (D2-09), except
inside the package's image, where the one switch ``in_package_image`` lets it listen on the
container's network (D6.1-07).

Streamlit is started here as well, through its bootstrap, with the options of D6-14 as flag
options, which Streamlit applies after the user's ``config.toml`` files and variables. Streamlit
and uvicorn are imported inside the functions that need them: the settings, the page's client and
the API's module import this module too.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

BIND_HOST = "127.0.0.1"
_START_TIMEOUT_S = 10.0
# D6.1-07: the file that the package's Dockerfile makes; with GOVRAG_CONTAINER=1 on Linux it says
# "this process runs in the package's image". The one wildcard address of GovRAG is below.
IMAGE_MARKER = Path("/etc/govrag-image")
_IMAGE_ADDRESS = "0.0.0.0"
# One service name of the package's Compose network: a lower-case label without a dot.
_SERVICE_LABEL = re.compile(r"[a-z]([a-z0-9-]{0,61}[a-z0-9])?")

# D6-14: Streamlit's options that no caller can change. The list of origins is an empty tuple
# here, so that nobody adds to it; streamlit_options hands Streamlit a new list, because
# Streamlit drops an empty tuple from the flag options as "no value".
STREAMLIT_FIXED: Mapping[str, object] = MappingProxyType(
    {
        # The loopback only. With an address set, the start-up banner looks up no address.
        "server.address": BIND_HOST,
        "server.headless": True,
        "server.showEmailPrompt": False,
        "browser.gatherUsageStats": False,
        "server.enableAgentApi": False,
        # Streamlit's defaults, passed as flags so that a user's file cannot turn them off or add
        # an origin (the session's call on D6-14).
        "server.enableCORS": True,
        "server.enableXsrfProtection": True,
        "server.corsAllowedOrigins": (),
        # The viewer's menu hides the developer's items, and carries the light and dark choice
        # (2026-12-14): "minimal" would hide the menu altogether.
        "client.toolbarMode": "viewer",
        "client.showErrorDetails": "none",
        "server.fileWatcherType": "none",
        "server.runOnSave": False,
        "runner.magicEnabled": False,
        "server.enableStaticServing": False,
        # How long Streamlit keeps a session whose page lost its connection (2026-12-14). Its
        # default is 120 s: a phone that is away for longer came back to a new session, and the
        # answer that the reader had finished meanwhile was lost with the old one.
        "server.disconnectedSessionTTL": 600,
        # With development mode on, Streamlit refuses a set port.
        "global.developmentMode": False,
    }
)
# An entry of the allow-list of hosts is never a wildcard, a path, a port or white space.
_NOT_IN_A_HOST = re.compile(r"[*/:\s]")


def in_package_image() -> bool:
    """True only inside the package's image: Linux, ``GOVRAG_CONTAINER=1`` and the marker file.

    On macOS the answer is always no, whatever the environment says, so nothing on the owner's Mac
    can turn the wildcard bind or the service names on (D6.1-07).
    """
    return (
        sys.platform.startswith("linux")
        and os.environ.get("GOVRAG_CONTAINER") == "1"
        and IMAGE_MARKER.is_file()
    )


def bind_host() -> str:
    """127.0.0.1, and the container's own network only inside the package's image."""
    return _IMAGE_ADDRESS if in_package_image() else BIND_HOST


def served_at(port: int) -> str:
    """Where a server's start-up line says it listens."""
    return f"port {port} of this container" if in_package_image() else f"http://{BIND_HOST}:{port}"


def services_script() -> str:
    """The script that a hint names for starting the services."""
    return "scripts/package.sh" if in_package_image() else "scripts/dev-services.sh"


def parse_service_url(url: object) -> tuple[str, int] | None:
    """The host and port of ``http://127.0.0.1:<port>``, or in the image of ``http://<service>:<port>``.

    A service is one lower-case label without a dot. A user name, a path other than ``/``, a query,
    a fragment, a dotted name and an address outside the loopback give None, in both states, so
    that no setting can name a host on the internet (D6.1-07).
    """
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url)
        port = parts.port
    except (AttributeError, TypeError, ValueError):
        return None
    host = parts.hostname
    if host is None or port is None or not 1 <= port <= 65535:
        return None
    named = host == BIND_HOST or (in_package_image() and _SERVICE_LABEL.fullmatch(host) is not None)
    if (
        parts.scheme == "http"
        and named
        and parts.netloc == f"{host}:{port}"
        and parts.path in ("", "/")
        and not parts.query
        and not parts.fragment
    ):
        return host, port
    return None


def _service_rule(*, url: bool) -> str:
    shown = "plain http to 127.0.0.1 with a port, as in .env.example" if url else "127.0.0.1"
    if not in_package_image():
        return f"must be {shown}"
    if url:
        return "must be plain http to 127.0.0.1 or to one service name without a dot, with a port"
    return "must be 127.0.0.1 or one service name without a dot"


def check_service_url(url: str, what: str = "") -> str:
    """``http://<host>:<port>`` from a URL that ``parse_service_url`` accepts; else ``ValueError``.

    One fixed sentence for every refusal, so no part of the value is in it. ``what`` names the
    thing when the caller does not (the settings' loader adds the variable's name itself).
    """
    found = parse_service_url(url)
    if found is None:
        raise ValueError(f"{what} {_service_rule(url=True)}".strip())
    return f"http://{found[0]}:{found[1]}"


def check_service_label(host: str, what: str = "") -> str:
    """``host`` when it is 127.0.0.1, or inside the image one service name without a dot."""
    if isinstance(host, str) and (
        host == BIND_HOST or (in_package_image() and _SERVICE_LABEL.fullmatch(host) is not None)
    ):
        return host
    raise ValueError(f"{what} {_service_rule(url=False)}".strip())


def streamlit_options(
    port: int, *, allowed_hosts: Sequence[str], theme: Mapping[str, str]
) -> dict[str, object]:
    """The options of D6-14 with the port, the allow-list of hosts and the theme options.

    ``ValueError`` for anything else, so a caller adds hosts and theme options and nothing more.
    An empty allow-list would accept every Host, so it is refused too.
    """
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("the port must be a number from 1 to 65535")
    if isinstance(allowed_hosts, str):
        raise ValueError("the allowed hosts must be a list of names or addresses, not one text")
    hosts = list(allowed_hosts)
    if not hosts:
        raise ValueError("the allowed hosts must not be empty: an empty list accepts every Host")
    for host in hosts:
        if not isinstance(host, str) or not host or _NOT_IN_A_HOST.search(host):
            raise ValueError(
                "an allowed host is a plain name or address, without *, /, : or white space"
            )
    for name in theme:
        if not (isinstance(name, str) and name.startswith("theme.")):
            raise ValueError("a theme option's name must begin with theme.")
    options = {
        name: list(value) if isinstance(value, tuple) else value
        for name, value in STREAMLIT_FIXED.items()
    }
    options["server.address"] = bind_host()
    options["server.port"] = port
    options["server.allowedHosts"] = hosts
    options.update(theme)
    return options


def _no_address() -> None:
    return None


def without_address_lookups() -> None:
    """Replace Streamlit's two look-ups of this machine's addresses with ones that find none.

    ``get_external_ip`` asks checkip.amazonaws.com when a page of another origin tries the
    WebSocket (D6-14). ``get_internal_ip`` opens a UDP socket towards a public address, and the
    address it finds would be accepted as an origin. Streamlit calls both through the module, as
    ``net_util.<name>()``, so replacing them there replaces them everywhere.
    """
    from streamlit import net_util

    net_util.get_external_ip = _no_address
    net_util.get_internal_ip = _no_address


def serve_streamlit(
    script: Path, port: int, *, allowed_hosts: Sequence[str], theme: Mapping[str, str]
) -> None:
    """Serve the Streamlit ``script`` on 127.0.0.1 until the process is stopped (D6-14).

    The steps of ``streamlit run``, without its credentials prompt: the server is headless, and
    nothing is written to the user's ``~/.streamlit``.
    """
    options = streamlit_options(port, allowed_hosts=allowed_hosts, theme=theme)
    from streamlit import config
    from streamlit.web import bootstrap

    without_address_lookups()
    path = os.path.abspath(script)
    # Read when Streamlit looks for config files, so it is set before them, as its CLI does.
    config._main_script_path = path
    bootstrap.load_config_options(options)
    # The same options again: Streamlit's watcher of config.toml re-applies them on a change.
    bootstrap.run(path, False, [], options)


def serve(app: Any, port: int) -> None:
    """Serve ``app`` on ``bind_host()`` until the process is stopped."""
    import uvicorn

    uvicorn.run(app, host=bind_host(), port=port, log_level="warning", access_log=False)


@contextmanager
def serve_in_thread(app: Any, port: int = 0) -> Iterator[str]:
    """Serve ``app`` on ``bind_host()`` in a daemon thread; yields the base URL. Port 0: any."""
    import uvicorn

    config = uvicorn.Config(app, host=bind_host(), port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="govrag-server", daemon=True)
    thread.start()
    deadline = time.monotonic() + _START_TIMEOUT_S
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            server.should_exit = True
            thread.join(timeout=_START_TIMEOUT_S)
            raise RuntimeError(f"the server did not start on {BIND_HOST} within 10 s")
        time.sleep(0.01)
    try:
        bound_port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://{BIND_HOST}:{bound_port}"
    finally:
        server.should_exit = True
        thread.join(timeout=_START_TIMEOUT_S)
