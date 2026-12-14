"""``govrag dummy serve``: the stand-in models for the tests, on 127.0.0.1 only."""

from __future__ import annotations

import argparse

from govrag.cli import CommandError


def register(subparsers: argparse._SubParsersAction) -> None:
    dummy = subparsers.add_parser(
        "dummy", help="the stand-in models for the tests (GOVRAG_PROFILE=test only)"
    )
    actions = dummy.add_subparsers(title="actions", metavar="<action>")
    actions.required = True
    serve = actions.add_parser("serve", help="serve the stand-in models on 127.0.0.1")
    serve.add_argument(
        "--port",
        type=int,
        default=None,
        help="port on 127.0.0.1 (default: GOVRAG_DUMMY_PORT, 18080)",
    )
    serve.set_defaults(func=_serve)


def _serve(args: argparse.Namespace) -> int:
    from govrag import telemetry
    from govrag.config import ConfigError, load_settings

    try:
        settings = load_settings()
        if settings.profile != "test":
            raise CommandError("the stand-in models are for tests only: set GOVRAG_PROFILE=test")
        port = settings.dummy_port if args.port is None else args.port
        # A server sends its port as its instance, so two stand-ins keep series apart (D5-22).
        server_telemetry = telemetry.start("dummy", settings, metrics=True, instance=str(port))
    except ConfigError as error:
        raise CommandError(str(error)) from None

    from govrag.dummy import create_app
    from govrag.net import serve, served_at

    print(f"stand-in models on {served_at(port)} (tests only)", flush=True)
    try:
        serve(create_app(server_telemetry), port)
    finally:
        server_telemetry.shutdown()  # stopped by the app's lifespan already, unless serve() failed
    return 0
