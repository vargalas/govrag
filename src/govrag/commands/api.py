"""``govrag api serve [--port N]``: GovRAG's API on 127.0.0.1 (plan 05-06; D5-17, D5-19, D5-22).

The early checks come first: the settings, the model keys when they are set, the PostgreSQL
password, the records and the department table, then the server's telemetry, with metrics and its
port as its instance. A failure there is one ``error:`` line, and the server never
listens. The port is ``GOVRAG_API_PORT`` (8000) unless ``--port`` is given. There is no host
option: ``net.serve`` binds 127.0.0.1, and ``GOVRAG_API_HOST`` accepts nothing else (D2-09).

The process keeps one checkpointer, one session table and one runner (D5-19).
With ``GOVRAG_DOCTORAL_MOCK_REPORTS=on`` the runner also has a reporter, which tells the mock
doctoral runtime on ``GOVRAG_DOCTORAL_MOCK_PORT`` of each run's steps (plan 06-04, D6-10); with the
default ``off`` it has none, and ``govrag ask`` never has one.
When the server stops, the app's lifespan calls the stop hook, which hands the traces over.
uvicorn re-raises SIGTERM after its graceful shutdown, so the process then ends by the signal, and
the lifespan is the last place that is reached. After Ctrl-C ``main`` returns 130.

This module imports no LangGraph, no server, no HTTP client and no part of the API at its top: the
handler imports what it uses (D5-20; S5-08, warning 5).
"""

from __future__ import annotations

import argparse

from govrag.cli import CommandError, hand_over_traces

PORT_HELP = "port on 127.0.0.1 (default: GOVRAG_API_PORT, 8000)"


def _port(text: str) -> int:
    try:
        port = int(text)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("must be a port from 1 to 65535")
    return port


def register(subparsers: argparse._SubParsersAction) -> None:
    api = subparsers.add_parser("api", help="GovRAG's API on 127.0.0.1: the workflow over HTTP")
    actions = api.add_subparsers(title="actions", metavar="<action>")
    actions.required = True
    serve = actions.add_parser(
        "serve",
        help="serve the API on 127.0.0.1 until it is stopped",
    )
    serve.add_argument("--port", type=_port, default=None, help=PORT_HELP)
    serve.set_defaults(func=_serve)


def _serve(args: argparse.Namespace) -> int:
    # govrag.agent.graph and govrag.agent.runner load LangGraph, govrag.net loads uvicorn: here,
    # never while the command parser is built (D5-20).
    from govrag import telemetry
    from govrag.agent.graph import new_checkpointer
    from govrag.agent.lookup import DepartmentTableError
    from govrag.agent.records import RecordError
    from govrag.agent.requirements import RequirementsTableError
    from govrag.agent.runner import AgentRunner, load_agent_data
    from govrag.agent.sessions import SessionTable
    from govrag.api import create_app
    from govrag.config import ConfigError, load_settings
    from govrag.net import serve, served_at

    try:
        settings = load_settings()
        settings.chat_bearer()
        settings.embed_bearer()
        settings.postgres_password_value()
        port = settings.api_port if args.port is None else args.port
        records, table, requirements = load_agent_data(settings)
        # A server sends its port as its instance, so two APIs keep their series apart (D5-22).
        server_telemetry = telemetry.start("api", settings, metrics=True, instance=str(port))
    except (ConfigError, RecordError, DepartmentTableError, RequirementsTableError) as error:
        raise CommandError(str(error)) from None

    checkpointer = new_checkpointer()
    reporter = None
    if settings.doctoral_mock_reports == "on":
        from govrag.doctoral import StepReporter

        reporter = StepReporter(settings.doctoral_mock_port, host=settings.doctoral_mock_host)
    runner = AgentRunner(
        settings,
        telemetry=server_telemetry,
        checkpointer=checkpointer,
        records=records,
        table=table,
        requirements=requirements,
        reporter=reporter,
    )
    parts = {
        "runner": runner,
        "sessions": SessionTable(checkpointer),
        "records": records,
        "telemetry": server_telemetry,
        "on_stop": hand_over_traces,
    }
    print(f"GovRAG API on {served_at(port)}", flush=True)
    if reporter is not None:
        print(
            "Reports each run's steps to the mock doctoral runtime on "
            f"http://{settings.doctoral_mock_host}:{settings.doctoral_mock_port} "
            "(simulated incidents only)",
            flush=True,
        )
    try:
        serve(create_app(settings, **parts), port)
    finally:
        server_telemetry.shutdown()  # stopped by the app's lifespan already, unless serve() failed
        if reporter is not None:
            reporter.close()
    return 0
