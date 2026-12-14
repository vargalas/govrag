"""One request becomes one run of the main graph, with resources of its own and one record (D5-18,
D5-19).

What a run owns: its run id; its cost meter, which also feeds the process's meter when there is
one; its call budget, its log and its short calls over its own transport; its own nodes and its own
compiled graph; and what it opens at its first retrieval, ``RunResources``: one database
connection, the store over it, the embedder and the retrieval subgraph. Compiling the graph per
run costs a few milliseconds, and no run then holds an object that another run's replies passed
through.

What the process shares: the settings, the telemetry, the in-memory checkpointer, whose threads
are the sessions (D5-06), and the session table that plan 05-06's API keeps beside it; also the
records, the department table and the requirements table, read once at the start by
``load_agent_data`` and never changed by a run.

``AgentRunner.run`` takes these steps:

1. A run id of 32 hexadecimal characters, the run's meter, a ``CallBudget`` of the model-call
   limit, a ``RunLog``, ``ShortCalls`` over the run's transport, and the run's resources.
2. ``AgentNodes`` over them, with the tools of ``build_tools`` and ``retrieve`` of the resources,
   and the graph of ``build_agent_graph`` with the process's checkpointer.
3. Inside the span ``agent.run``: the trace id of the current span, or none; the input is the run
   id, the session id, the trace id, the question and the record id; the configuration is the
   thread and the recursion limit.
4. The graph's updates, merged into one mapping without ``messages``; after each node,
   ``on_step`` gets its step. With a reporter, a step that ended is then reported to the mock
   doctoral runtime, and an incident that comes back goes to ``on_simulated`` (plan 06-04, D6-10):
   the runtime can never fail or change a run, and a run waits for it one second at most.
5. ``ModelUnavailable`` ends the run as ``model_unavailable`` and ``BackendUnavailable`` as
   ``backend_unavailable``: the failed step is in the log, and ``on_step`` gets it too. Any other
   exception leaves ``run``.
6. The record of ``build_record``, then one ``agent.run`` event with counts and no text; the span
   gets the outcome. A run that ended unavailable is marked as an error, as ``Telemetry.command``
   marks a failed command.
7. At the end, also after an exception, the resources are closed.

``RunResources`` opens nothing when it is built: an invalid request and a run that only looks up
a department need no database. Its first retrieval connects, opens the store and the embedder with
the run's meter, and builds the subgraph with the settings' retrieval settings. Each retrieval
sends the subgraph the query and nothing else (D5-05). An embedding error or a stand-in reply
becomes ``ModelUnavailable`` (D5-07), and a database error, a missing index or a schema that does
not match becomes ``BackendUnavailable``, each with the class name only and raised after the
handler, so the driver's text goes nowhere.
"""

from __future__ import annotations

import copy
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import psycopg

from govrag import db
from govrag.agent.graph import build_agent_graph, recursion_limit
from govrag.agent.lookup import load_departments
from govrag.agent.nodes import AgentNodes
from govrag.agent.records import (
    departments_file,
    load_records,
    records_folder,
    requirements_file,
)
from govrag.agent.requirements import load_requirements
from govrag.agent.runrecord import build_record
from govrag.agent.state import BackendUnavailable, Limits, OutputCaps, RunLog, is_session_id
from govrag.agent.tools import build_tools
from govrag.guard import StandInError, carries_stand_in_marker
from govrag.ingestion.identity import identity_from
from govrag.llm.calls import (
    CallBudget,
    ChatTransport,
    ModelUnavailable,
    ShortCalls,
    recorded_model,
)
from govrag.llm.cost import CostMeter
from govrag.llm.embeddings import EmbeddingError, build_embeddings
from govrag.migrations import MigrationError
from govrag.rag.graph import build_rag_subgraph
from govrag.rag.nodes import RagSettings
from govrag.rag.store import IndexMissing, PgVectorStore
from govrag.telemetry import milliseconds_since

if TYPE_CHECKING:
    from govrag.agent.lookup import DepartmentTable
    from govrag.agent.records import Record
    from govrag.agent.requirements import RequirementsTable
    from govrag.config import Settings
    from govrag.doctoral import RunReports, StepReporter
    from govrag.llm.calls import Transport
    from govrag.telemetry import Telemetry


@dataclass(frozen=True)
class RunRequest:
    """What a run is asked: the question and the ids as the caller sent them; ``validate``
    checks them."""

    question: Any
    session_id: str | None = None
    record_id: str | None = None


class _RunMeter(CostMeter):
    """The run's meter: it counts the run's calls and adds each to the process's meter too."""

    def __init__(self, process: CostMeter | None) -> None:
        super().__init__()
        self._process = process

    def add(self, *, cost: float | None) -> None:
        super().add(cost=cost)
        if self._process is not None:
            self._process.add(cost=cost)


def _pair_order(item: tuple[tuple[str | None, str | None], int]) -> tuple[Any, ...]:
    """The model, then the fingerprint; a missing name first."""
    (model, fingerprint), _ = item
    return (model is not None, model or "", fingerprint is not None, fingerprint or "")


class RunResources:
    """What one run opens at its first retrieval, and closes at its end (D5-19)."""

    def __init__(self, settings: Settings, *, meter: CostMeter, telemetry: Telemetry) -> None:
        self._settings = settings
        self._meter = meter
        self._telemetry = telemetry
        self._connection: Any = None
        self._embedder: Any = None
        self._graph: Any = None

    def retrieve(self, query: str) -> Mapping[str, Any]:
        """The subgraph's output for the query, sent alone (D5-05)."""
        try:
            if self._graph is None:
                self._graph = self._build()
            return self._graph.invoke({"query": query})
        except (EmbeddingError, StandInError) as error:
            failure: Exception = ModelUnavailable(type(error).__name__)
        except (psycopg.Error, IndexMissing, MigrationError) as error:
            failure = BackendUnavailable(type(error).__name__)
        # Raised here, after the handler: the error's text and its chain stay behind.
        raise failure

    def _open(self) -> tuple[Any, Any]:
        """The run's store and embedder. The connection is kept before the store is opened, so
        ``close`` closes it also when the index is missing."""
        identity = identity_from(self._settings)
        if self._connection is None:
            self._connection = db.connect(self._settings)
        store = PgVectorStore.open(self._connection, identity, schema=self._settings.db_schema)
        return store, build_embeddings(self._settings, meter=self._meter)

    def _build(self) -> Any:
        store, embedder = self._open()
        self._embedder = embedder
        return build_rag_subgraph(
            embedder=embedder,
            store=store,
            settings=RagSettings.from_settings(self._settings),
            telemetry=self._telemetry,
            reported_model=lambda: embedder.last_model,
        )

    def stand_in(self) -> bool:
        """Whether a reply of the run's embedder carried the stand-in marker: the embedder's own
        rule for a writer, read on the pairs of model and fingerprint its replies reported."""
        if self._embedder is None:
            return False
        return carries_stand_in_marker(self._embedder.reported)

    def embeddings_reported(self) -> dict[str, Any]:
        """What the run's embedder recorded of its replies (S5-06): each pair of model and system
        fingerprint with its count, sorted by the model and then the fingerprint, a missing name
        first; and the last provider. Without an embedder, no pair and no provider."""
        if self._embedder is None:
            return {"pairs": [], "last_provider": None}
        counted = sorted(dict(self._embedder.reported_calls).items(), key=_pair_order)
        pairs = [
            {"model": model, "system_fingerprint": fingerprint, "count": count}
            for (model, fingerprint), count in counted
        ]
        return {"pairs": pairs, "last_provider": self._embedder.last_provider}

    def close(self) -> None:
        """Close the connection if one was opened; again, nothing happens."""
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()


def step_ended(step: Mapping[str, Any]) -> bool:
    """Whether the step did its work, so that the mock doctoral runtime is told (D6-10): any step
    that did not fail; of ``execute_task`` only one that ran its tool, which is the outcome ``ok``
    (a refused or fallback step called no tool)."""
    outcome = step.get("outcome")
    if step.get("node") == "execute_task":
        return outcome == "ok"
    return outcome != "failed"


def _trace_id(headers: Mapping[str, str]) -> str | None:
    """The trace id of a ``traceparent`` header, or none."""
    parts = headers.get("traceparent", "").split("-")
    return parts[1] if len(parts) == 4 else None


class AgentRunner:
    """Runs the main graph for one request at a time per call; safe to call from several
    threads, as no run shares an object that another run changes."""

    def __init__(
        self,
        settings: Settings,
        *,
        telemetry: Telemetry,
        checkpointer: Any,
        records: Mapping[str, Record],
        table: DepartmentTable,
        requirements: RequirementsTable,
        transport: Callable[[CostMeter], Transport] | None = None,
        resources: Callable[[CostMeter], Any] | None = None,
        process_meter: CostMeter | None = None,
        reporter: StepReporter | None = None,
    ) -> None:
        self._settings = settings
        self._telemetry = telemetry
        self._checkpointer = checkpointer
        self._records = records
        self._table = table
        self._requirements = requirements
        self._transport = transport or (lambda meter: ChatTransport(settings, meter=meter))
        self._resources = resources or (
            lambda meter: RunResources(settings, meter=meter, telemetry=telemetry)
        )
        self._process_meter = process_meter
        self._reporter = reporter
        self._limits = Limits.from_settings(settings)
        self._caps = OutputCaps.from_settings(settings)
        self._model_name = recorded_model(settings)

    def run(
        self,
        request: RunRequest,
        *,
        thread_id: str,
        on_step: Callable[[dict[str, Any]], None] | None = None,
        on_simulated: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """One run on the thread ``thread_id``; its record (D5-18). ``on_simulated`` gets each
        incident that the mock doctoral runtime answered, right after its step (D6-10)."""
        begun = time.perf_counter()
        run_id = uuid.uuid4().hex
        reports = self._reporter.for_run(run_id) if self._reporter is not None else None
        meter = _RunMeter(self._process_meter)
        budget = CallBudget(self._limits.max_model_calls)
        log = RunLog(budget=budget, run_id=run_id, telemetry=self._telemetry)
        calls = ShortCalls(
            transport=self._transport(meter),
            budget=budget,
            model_name=self._model_name,
            telemetry=self._telemetry,
        )
        resources = self._resources(meter)
        try:
            nodes = AgentNodes(
                calls=calls,
                tools=build_tools(self._table),
                records=self._records,
                table=self._table,
                requirements=self._requirements,
                retrieve=resources.retrieve,
                limits=self._limits,
                caps=self._caps,
                log=log,
                telemetry=self._telemetry,
            )
            graph = build_agent_graph(nodes, checkpointer=self._checkpointer)
            with self._telemetry.span("agent.run", run_id=run_id) as span:
                trace_id = _trace_id(self._telemetry.trace_headers())
                start = {
                    "run_id": run_id,
                    "session_id": request.session_id,
                    "trace_id": trace_id,
                    "question": request.question,
                    "record_id": request.record_id,
                }
                config = {
                    "configurable": {"thread_id": thread_id},
                    "recursion_limit": recursion_limit(self._limits),
                }
                merged: dict[str, Any] = {
                    "run_id": run_id,
                    "session_id": request.session_id if is_session_id(request.session_id) else None,
                    "trace_id": trace_id,
                    "record_id": request.record_id,
                }
                failure: tuple[str, str] | None = None
                try:
                    for update in graph.stream(start, config, stream_mode="updates"):
                        for changes in update.values():
                            if not changes:
                                continue
                            merged.update(
                                (key, value) for key, value in changes.items() if key != "messages"
                            )
                            if changes.get("steps"):
                                step = changes["steps"][-1]
                                if on_step is not None:
                                    on_step(copy.deepcopy(step))
                                self._report(reports, run_id, step, on_simulated)
                except (ModelUnavailable, BackendUnavailable) as error:
                    # The outcome of a run that a node left with one of the two errors (D5-07).
                    unavailable = isinstance(error, ModelUnavailable)
                    outcome = "model_unavailable" if unavailable else "backend_unavailable"
                    failure = (outcome, error.error_type)
                    if on_step is not None and log.steps:
                        on_step(copy.deepcopy(log.steps[-1]))
                record = build_record(
                    merged,
                    log=log,
                    meter=meter,
                    stand_in=calls.stand_in or resources.stand_in(),
                    calls=calls.call_log,
                    embeddings=resources.embeddings_reported(),
                    failure=failure,
                    simulated_events=reports.events if reports is not None else (),
                    simulated_runtime=reports.status if reports is not None else "off",
                )
                counters = record["counters"]
                self._telemetry.event(
                    "agent.run",
                    level="error" if failure is not None else "info",
                    run_id=run_id,
                    outcome=record["outcome"],
                    model_calls=counters["model_calls"],
                    tool_calls=counters["tool_calls"],
                    rounds=counters["rounds"],
                    duration_ms=milliseconds_since(begun),
                    cost_usd=record["cost_usd"],
                )
                span.set(outcome=record["outcome"])
                if failure is not None:
                    span.mark_error()
            return record
        finally:
            resources.close()

    def _report(
        self,
        reports: RunReports | None,
        run_id: str,
        step: Mapping[str, Any],
        on_simulated: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        """Tell the mock doctoral runtime of a step that ended; hand on the incident it answers.
        Called inside the span ``agent.run``, so the report carries the run's trace. It never
        raises for the runtime's sake, and the first failure ends the run's reports (D6-10)."""
        if reports is None or not step_ended(step):
            return
        incident = reports.report(step["node"], self._telemetry.trace_headers())
        if incident is not None and on_simulated is not None:
            on_simulated(incident)
        failed = reports.take_failure()
        if failed is not None:
            kind, why = failed
            self._telemetry.event(
                "doctoral.report_failed", level="warn", run_id=run_id, step=kind, outcome=why
            )


def load_agent_data(
    settings: Settings,
) -> tuple[dict[str, Record], DepartmentTable, RequirementsTable]:
    """The fictitious records, the department table and the requirements table, from the
    folders beside the corpus folder; ``RecordError``, ``DepartmentTableError`` or
    ``RequirementsTableError`` when they cannot be read."""
    records = load_records(records_folder(settings.corpus_dir))
    table = load_departments(departments_file(settings.corpus_dir))
    requirements = load_requirements(requirements_file(settings.corpus_dir))
    return records, table, requirements
