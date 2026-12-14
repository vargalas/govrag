"""``govrag ui serve``: the Streamlit interface on 127.0.0.1 (D6-14)."""

from __future__ import annotations

import argparse
import re
from typing import TYPE_CHECKING

from govrag.cli import CommandError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

VPN_NAME = "DEV_SERVICES_VPN_ADDRESS"
PORT_HELP = "port on 127.0.0.1 (default: GOVRAG_UI_PORT, 8501)"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost")
VPN_LINE = (
    "The page also accepts the development VPN address; "
    "scripts/dev-services.sh status shows the relay."
)
# The rule of vpn_address_valid in scripts/dev-services.sh, which scripts/ui_relay.py applies
# too: four parts, the first 10, each 0 to 255, no leading zero, ASCII digits only.
_PART = "(0|[1-9][0-9]{0,2})"
_VPN_ADDRESS = re.compile(rf"10\.{_PART}\.{_PART}\.{_PART}")


def _is_vpn_address(value: str) -> bool:
    match = _VPN_ADDRESS.fullmatch(value)
    return match is not None and all(int(part) <= 255 for part in match.groups())


def allowed_hosts(
    profile: str, environ: Mapping[str, str], configured: Sequence[str] = ()
) -> list[str]:
    """The Hosts the page accepts: the loopback's, and the development VPN address in dev only.

    An entry on an allow-list, not a bind: outside the image the page listens on 127.0.0.1 alone,
    and the relay of scripts/ carries the VPN address to it (D6-14). Any other value of the
    variable adds nothing. Inside the package's image the names of ``GOVRAG_UI_ALLOWED_HOSTS``
    (``configured``) join the loopback's, and D6-14's own rule is off (D6.1-26).
    """
    from govrag.net import in_package_image

    hosts = list(LOOPBACK_HOSTS)
    if in_package_image():
        return hosts + [host for host in configured if host not in hosts]
    value = environ.get(VPN_NAME, "")
    if profile == "dev" and _is_vpn_address(value):
        hosts.append(value)
    return hosts


def _port(text: str) -> int:
    try:
        port = int(text)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("must be a port from 1 to 65535")
    return port


def register(subparsers: argparse._SubParsersAction) -> None:
    ui = subparsers.add_parser("ui", help="the Streamlit interface on 127.0.0.1")
    actions = ui.add_subparsers(title="actions", metavar="<action>")
    actions.required = True
    serve = actions.add_parser("serve", help="serve the interface on 127.0.0.1")
    serve.add_argument("--port", type=_port, default=None, help=PORT_HELP)
    serve.set_defaults(func=_serve)


def _serve(args: argparse.Namespace) -> int:
    from govrag import telemetry
    from govrag.config import ConfigError, load_settings

    try:
        settings = load_settings()
        port = settings.ui_port if args.port is None else args.port
        # A server's telemetry: metrics on, and its port as its instance (D5-22, D6-12). It is
        # built whether or not lgtm answers now.
        ui_telemetry = telemetry.start("ui", settings, metrics=True, instance=str(port))
    except ConfigError as error:
        raise CommandError(str(error)) from None

    import importlib.util
    import os
    from pathlib import Path

    from govrag.net import in_package_image, serve_streamlit, served_at
    from govrag.ui.runtime import UiRuntime, configure
    from govrag.ui.theme import THEME

    try:
        configure(
            UiRuntime(
                api_url=settings.ui_api_url,
                grafana_url=settings.ui_grafana_url,
                telemetry=ui_telemetry,
                profile=settings.profile,
            )
        )
        # Found without importing it: the page imports Streamlit, and this module does not.
        spec = importlib.util.find_spec("govrag.ui.app")
        if spec is None or spec.origin is None:
            raise CommandError("the page's script govrag/ui/app.py is missing")
        hosts = allowed_hosts(settings.profile, os.environ, settings.ui_allowed_hosts)
        print(f"GovRAG UI on {served_at(port)}", flush=True)
        if len(hosts) > len(LOOPBACK_HOSTS) and not in_package_image():
            print(VPN_LINE, flush=True)  # the address itself is never printed here
        serve_streamlit(Path(spec.origin), port, allowed_hosts=hosts, theme=THEME)
    finally:
        ui_telemetry.shutdown()
    return 0
