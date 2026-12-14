"""``govrag doctoral-mock serve|trigger``: the mock doctoral runtime, simulated incidents only."""

from __future__ import annotations

import argparse
import uuid
from typing import TYPE_CHECKING

from govrag.cli import CommandError

if TYPE_CHECKING:
    from govrag.telemetry import Telemetry

DASHBOARD = "http://127.0.0.1:13000/d/doctoral-mock"
PACKAGE_DASHBOARD = "/grafana/d/doctoral-mock"  # D6.1-30: through the package's proxy
PORT_HELP = "port on 127.0.0.1 (default: GOVRAG_DOCTORAL_MOCK_PORT, 8090)"


def _port(text: str) -> int:
    try:
        port = int(text)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("must be a port from 1 to 65535")
    return port


def register(subparsers: argparse._SubParsersAction) -> None:
    mock = subparsers.add_parser(
        "doctoral-mock", help="the mock doctoral runtime: simulated incidents only"
    )
    actions = mock.add_subparsers(title="actions", metavar="<action>")
    actions.required = True
    serve = actions.add_parser("serve", help="serve the mock doctoral runtime on 127.0.0.1")
    serve.add_argument("--port", type=_port, default=None, help=PORT_HELP)
    serve.set_defaults(func=_serve)
    trigger = actions.add_parser(
        "trigger", help="send one made-up run (four steps) and print its simulated incidents"
    )
    trigger.add_argument("--port", type=_port, default=None, help=PORT_HELP)
    trigger.set_defaults(func=_trigger)


def _serve(args: argparse.Namespace) -> int:
    from govrag import telemetry
    from govrag.config import ConfigError, load_settings

    try:
        settings = load_settings()
        port = settings.doctoral_mock_port if args.port is None else args.port
        # A server sends its port as its instance (D5-22); the trigger, a one-shot command, none.
        server_telemetry = telemetry.start(
            "doctoral-mock", settings, metrics=True, instance=str(port)
        )
    except ConfigError as error:
        raise CommandError(str(error)) from None

    from govrag.doctoral import create_app
    from govrag.net import serve, served_at

    print(f"mock doctoral runtime on {served_at(port)} (simulated incidents only)", flush=True)
    try:
        serve(create_app(server_telemetry), port)
    finally:
        server_telemetry.shutdown()  # stopped by the app's lifespan already, unless serve() failed
    return 0


def _trigger(args: argparse.Namespace) -> int:
    from govrag import telemetry
    from govrag.config import ConfigError, load_settings

    try:
        settings = load_settings()
        port = settings.doctoral_mock_port if args.port is None else args.port
        host = settings.doctoral_mock_host
        run_telemetry = telemetry.start("cli", settings, metrics=False)
    except ConfigError as error:
        raise CommandError(str(error)) from None

    run_id = uuid.uuid4().hex
    try:
        with run_telemetry.command("doctoral-mock.trigger"):
            count = _send_run(run_telemetry, host, port, run_id)
    finally:
        run_telemetry.shutdown()
    from govrag.net import in_package_image

    dashboard = PACKAGE_DASHBOARD if in_package_image() else DASHBOARD
    print(f"{count} simulated incidents for run {run_id}; dashboard: {dashboard}")
    return 0


def _send_run(run_telemetry: Telemetry, host: str, port: int, run_id: str) -> int:
    import httpx

    from govrag.doctoral import STEPS, incident_for

    where = f"{host}:{port}"
    with httpx.Client(base_url=f"http://{where}", timeout=5.0, trust_env=False) as client:
        for step in STEPS:
            try:
                response = client.post(
                    "/v1/steps",
                    json={"run_id": run_id, "step": step},
                    headers=run_telemetry.trace_headers(),
                )
            except httpx.TransportError:
                raise CommandError(
                    f"the mock doctoral runtime does not answer on {where} - start it with "
                    "govrag doctoral-mock serve"
                ) from None
            # The incident is fixed by run and step, so anything else came from another
            # service, and none of its text is printed.
            incident = incident_for(run_id, step)
            try:
                answer = response.json()
            except ValueError:
                answer = None
            if response.status_code != 200 or answer != incident:
                raise CommandError(
                    f"the service on {where} is not the mock doctoral runtime "
                    f"(unexpected answer to step {step})"
                )
            print(
                f"SIMULATED incident | run {incident['run_id']} | step {incident['step']} "
                f"| scenario {incident['scenario']} | policy {incident['policy_label']} "
                f"| outcome {incident['outcome']}",
                flush=True,
            )
    return len(STEPS)
