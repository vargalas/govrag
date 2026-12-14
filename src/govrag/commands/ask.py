"""``govrag ask "<question>" [--record ID] [--json]``: one run of the workflow in this process
(plan 05-06; D5-19, D5-20).

What it prints on standard output:

- without ``--json``, the lines of ``ask_lines``: the route, the steps with their outcome and their
  whole milliseconds, the outcome, then the answer with its citations and the corpus's
  attribution; for an unavailable model or back end, the error's type and node instead;
- with ``--json``, the run record as one line of JSON.

The return code is 1 when the run ended ``model_unavailable`` or ``backend_unavailable``, and 0
for every other outcome: an invalid request is an answer, an unreachable model or database is a
failed command (D5-20).

The early checks come first, as in ``govrag rag search``: the settings, the model keys when they
are set, the PostgreSQL password, the records and the department table, then the telemetry. A
failure there is one ``error:`` line; nothing ran.

The question and the answer are this command's result, so it prints them; it never sends them to
telemetry, which holds the command's span and event and the run's spans and counts (D5-22).
LangGraph is imported inside the handler, so building the command parser does not load it. The
command ends as ``govrag rag search`` does: it hands its traces over through
``hand_over_traces()``, and the CLI entry ends the process at once when they were not taken in
time.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from typing import Any

from govrag.cli import CommandError, hand_over_traces

# The two outcomes of a run that a model or the database ended (D5-07), which the API answers with
# 503. The same pair as govrag.api.UNAVAILABLE, kept here so that the command does not load the API.
UNAVAILABLE = ("model_unavailable", "backend_unavailable")


def register(subparsers: argparse._SubParsersAction) -> None:
    ask = subparsers.add_parser(
        "ask",
        help="run the workflow on one question: the route, the steps, the answer and its citations",
    )
    ask.add_argument("question", help="the question to answer from the corpus")
    ask.add_argument(
        "--record",
        metavar="ID",
        help="the id of a fictitious application record to check against, such as R-01",
    )
    ask.add_argument(
        "--json",
        action="store_true",
        help="print the run record as one line of JSON instead of the plain lines",
    )
    ask.set_defaults(func=_ask)


def _step_line(step: Mapping[str, Any]) -> str:
    task = f" {step['task_id']}" if step.get("task_id") else ""
    return (
        f"  {step['n']}. {step['node']}{task} - {step['outcome']} ({round(step['duration_ms'])} ms)"
    )


def _citation_line(citation: Mapping[str, Any]) -> str:
    """A passage by its source id, title and address; a tool result by its tool and task id. The
    marker is the record's own, in its square brackets."""
    if "source_id" in citation:
        where = f"{citation['source_id']} | {citation['title']} | {citation['address']}"
    else:
        where = f"{citation['tool']} | {citation['task_id']}"
    return f"  {citation['marker']} {where}"


def ask_lines(record: Mapping[str, Any]) -> list[str]:
    """The plain lines that ``govrag ask`` prints for a run record (D5-20).

    ``route: <route>`` (``-`` when the run ended before a route was decided); ``steps:`` and one
    line per step, with its task id when it has one; ``outcome: <outcome>``. For an unavailable
    model or back end, then ``error: <error type> in <node>`` and nothing more. Otherwise an empty
    line and the answer; with citations, an empty line, ``citations:`` and one line per citation;
    with an attribution, an empty line and that line.
    """
    lines = [f"route: {record.get('route') or '-'}", "steps:"]
    lines += [_step_line(step) for step in record["steps"]]
    lines.append(f"outcome: {record['outcome']}")
    if record["outcome"] in UNAVAILABLE:
        errors = record.get("errors") or [{"error_type": "-", "node": "-"}]
        lines.append(f"error: {errors[-1]['error_type']} in {errors[-1]['node']}")
        return lines
    lines += ["", *str(record["answer"]).splitlines()]
    citations = record.get("citations") or []
    if citations:
        lines += ["", "citations:", *(_citation_line(citation) for citation in citations)]
    if record.get("attribution"):
        lines += ["", record["attribution"]]
    return lines


def _ask(args: argparse.Namespace) -> int:
    # govrag.agent.graph and govrag.agent.runner load LangGraph: here, never while the command
    # parser is built (D5-20).
    import uuid

    from govrag import telemetry
    from govrag.agent.graph import new_checkpointer
    from govrag.agent.lookup import DepartmentTableError
    from govrag.agent.records import RecordError
    from govrag.agent.requirements import RequirementsTableError
    from govrag.agent.runner import AgentRunner, RunRequest, load_agent_data
    from govrag.config import ConfigError, load_settings

    try:
        settings = load_settings()
        settings.chat_bearer()
        settings.embed_bearer()
        settings.postgres_password_value()
        records, table, requirements = load_agent_data(settings)
        run_telemetry = telemetry.start("cli", settings, metrics=False)
    except (ConfigError, RecordError, DepartmentTableError, RequirementsTableError) as error:
        raise CommandError(str(error)) from None

    try:
        runner = AgentRunner(
            settings,
            telemetry=run_telemetry,
            checkpointer=new_checkpointer(),
            records=records,
            table=table,
            requirements=requirements,
        )
        with run_telemetry.command("ask") as command:
            record = runner.run(
                RunRequest(args.question, record_id=args.record), thread_id=uuid.uuid4().hex
            )
            if record["outcome"] in UNAVAILABLE:
                command.outcome = "failed"
        for line in [json.dumps(record)] if args.json else ask_lines(record):
            print(line, flush=True)
    finally:
        run_telemetry.shutdown()
        # Sends the traces of this short command before the process ends (D2-08); when they were
        # not taken in time, or an interrupt came during the wait, the CLI entry ends the process
        # at once (plan 05-08; 04-RECHECK.md, RC-4).
        hand_over_traces()
    return 1 if record["outcome"] in UNAVAILABLE else 0
