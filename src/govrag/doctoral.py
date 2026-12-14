"""The mock doctoral runtime: made-up incidents from fixed synthetic fixtures (CMP-01, CMP-02).

A run reports its steps here with two values only: its run identifier and the step's name. The
runtime answers each report with one incident built from the step's fixed synthetic fixture. Its
outcome is chosen by a hash of the run and the step, so the same report always gives the same
incident. Every incident is labelled ``simulated: true`` and is sent to lgtm as a log record, a
counter point and a span. No field holds text from a run, and nothing here is a real finding
about any policy or law.

Start it with ``govrag doctoral-mock serve``; ``govrag doctoral-mock trigger`` sends one run.

The API reports its runs' steps here with ``StepReporter`` (plan 06-04, D6-10): ``send_step``
posts one run id and one step name, and accepts only the incident that ``incident_for`` gives, so
whatever else answers on the port leaves no text in a record, a log or an error. A run never fails,
and never waits long, because of this runtime.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from govrag import telemetry as telemetry_module
from govrag.telemetry import RequestTelemetry, app_lifespan

if TYPE_CHECKING:
    import httpx

    from govrag.telemetry import Telemetry

STEPS = ("route", "retrieve", "tool", "generate")
OUTCOMES = ("flagged", "redacted", "blocked")
# The paths telemetry names; any other path is recorded as "other".
ROUTES = frozenset({"/health", "/v1/steps"})
REFUSAL = (
    "the body must be exactly {run_id, step}: run_id is 32 lower-case hexadecimal characters, "
    "step is route, retrieve, tool or generate"
)
# What a run reports (D6-10). The reports go to the loopback, or in the package's image to the
# mock's service name, one second each at most.
REPORT_HOST = "127.0.0.1"
REPORT_TIMEOUT_S = 1.0
# The nodes of the workflow whose end is reported, and the step each is reported as.
KIND_OF_NODE = {
    "analyse_intent": "route",
    "rag": "retrieve",
    "execute_task": "tool",
    "synthesise": "generate",
}
# The record's ``simulated_runtime``: how the run's reports went, or ``off`` without a reporter.
SIMULATED_RUNTIME = ("reported", "unreachable", "off")


@dataclass(frozen=True)
class Fixture:
    """A synthetic incident type: a made-up scenario and a made-up policy label."""

    scenario: str
    policy_label: str


FIXTURES = {
    "route": Fixture("sim-question-outside-scope", "SIMULATED-POLICY-SCOPE"),
    "retrieve": Fixture("sim-personal-record-in-passage", "SIMULATED-POLICY-PERSONAL-DATA"),
    "tool": Fixture("sim-tool-call-without-approval", "SIMULATED-POLICY-TOOL-USE"),
    "generate": Fixture("sim-identifier-in-answer", "SIMULATED-POLICY-REDACTION"),
}


class StepReport(BaseModel):
    """Exactly the two values a run sends; anything more is refused, so no text can arrive."""

    model_config = ConfigDict(extra="forbid", strict=True)

    run_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    step: Literal["route", "retrieve", "tool", "generate"]


def incident_for(run_id: str, step: str) -> dict[str, str | bool]:
    """The simulated incident for one step of one run; the same input gives the same incident."""
    fixture = FIXTURES[step]
    digest = hashlib.sha256(f"{run_id}:{step}".encode()).digest()
    outcome = OUTCOMES[int.from_bytes(digest[:4], "big") % len(OUTCOMES)]
    return {
        "run_id": run_id,
        "step": step,
        "scenario": fixture.scenario,
        "policy_label": fixture.policy_label,
        "outcome": outcome,
        "simulated": True,
    }


def create_app(telemetry: Telemetry | None = None) -> FastAPI:
    """The runtime; with ``telemetry``, each request and incident is recorded."""
    recorder = telemetry if telemetry is not None else telemetry_module.disabled("doctoral-mock")
    incidents = recorder.counter(
        "govrag.doctoral.incidents",
        unit="{incident}",
        description="Simulated incidents of the mock doctoral runtime.",
    )
    app = FastAPI(
        title="GovRAG mock doctoral runtime (simulated incidents only)",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=app_lifespan(telemetry),
    )
    if telemetry is not None:
        app.add_middleware(RequestTelemetry, telemetry=telemetry, routes=ROUTES)

    @app.exception_handler(RequestValidationError)
    async def refuse(request: Request, error: RequestValidationError) -> JSONResponse:
        # FastAPI's own answer would quote the refused input back.
        return JSONResponse(status_code=422, content={"detail": REFUSAL})

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "simulated": True}

    @app.post("/v1/steps")
    async def steps(report: StepReport) -> dict:
        incident = incident_for(report.run_id, report.step)
        with recorder.span("doctoral.incident", **incident):
            recorder.event("doctoral.incident", level="warn", **incident)
            incidents.add(
                1, **{name: value for name, value in incident.items() if name != "run_id"}
            )
        return incident

    return app


# --- the reports of a run (plan 06-04; D6-10) ---------------------------------------------------


class MockUnreachable(Exception):
    """Nothing answered in time."""


class NotTheMock(Exception):
    """Something else answered. The message never holds a byte of its answer."""


def send_step(
    client: httpx.Client, run_id: str, step: str, headers: Mapping[str, str]
) -> dict[str, str | bool]:
    """Report one step: ``POST /v1/steps`` with exactly ``{run_id, step}`` and ``headers``.

    Returns the incident when the answer is 200 and equals ``incident_for(run_id, step)``. No
    answer in time raises ``MockUnreachable``; any other answer raises ``NotTheMock``.
    """
    import httpx

    try:
        response = client.post(
            "/v1/steps", json={"run_id": run_id, "step": step}, headers=dict(headers)
        )
    except httpx.TransportError:
        raise MockUnreachable("the mock doctoral runtime does not answer") from None
    except httpx.HTTPError:
        raise NotTheMock("the service on the port is not the mock doctoral runtime") from None
    # The incident is fixed by run and step, so anything else came from another service. What is
    # returned is GovRAG's own value, never the answer.
    incident = incident_for(run_id, step)
    try:
        answer = response.json()
    except ValueError:
        answer = None
    if response.status_code != 200 or answer != incident:
        raise NotTheMock("the service on the port is not the mock doctoral runtime")
    return incident


class RunReports:
    """The reports of one run: each kind is sent once, and the first failure ends them.

    ``status`` is ``reported`` until a report fails, then ``unreachable``; ``events`` holds the
    incidents accepted so far, in order; ``failure`` is ``unreachable`` or ``wrong_answer``. A
    lock guards the kinds already sent, so two threads of one run cannot send one twice.
    """

    def __init__(self, client: httpx.Client, run_id: str) -> None:
        self._client = client
        self._run_id = run_id
        self._lock = threading.Lock()
        self._sent: set[str] = set()
        self._failed_kind: str | None = None
        self._told = False
        self.status = "reported"
        self.events: list[dict[str, str | bool]] = []
        self.failure: str | None = None

    def report(self, node: str, headers: Mapping[str, str]) -> dict[str, str | bool] | None:
        """The incident for the end of ``node``, or none: for a node that is not reported, a kind
        already sent, a run whose report failed, and a report that fails now. Never raises."""
        kind = KIND_OF_NODE.get(node)
        if kind is None:
            return None
        with self._lock:
            if self.failure is not None or kind in self._sent:
                return None
            self._sent.add(kind)
        try:
            incident = send_step(self._client, self._run_id, kind, headers)
        except NotTheMock:
            return self._failed(kind, "wrong_answer")
        except Exception:  # no answer, and whatever else the client raised: the run goes on
            return self._failed(kind, "unreachable")
        with self._lock:
            self.events.append(incident)
        return dict(incident)

    def take_failure(self) -> tuple[str, str] | None:
        """The kind and the reason of the run's failed report, once; then none."""
        with self._lock:
            if self.failure is None or self._failed_kind is None or self._told:
                return None
            self._told = True
            return self._failed_kind, self.failure

    def _failed(self, kind: str, why: str) -> None:
        with self._lock:
            if self.failure is None:
                self.failure, self._failed_kind = why, kind
            self.status = "unreachable"
        return None


class StepReporter:
    """One per API process: a client to the runtime on the port of the setting.

    The host is 127.0.0.1, or in the package's image the mock's one service name (D6.1-30); any
    other host is refused. The client ignores the proxy variables (D6-10).
    """

    def __init__(
        self, port: int, *, host: str = REPORT_HOST, timeout_s: float = REPORT_TIMEOUT_S
    ) -> None:
        import httpx

        from govrag.net import check_service_label

        host = check_service_label(host, "the report host")
        self._client = httpx.Client(
            base_url=f"http://{host}:{port}", timeout=timeout_s, trust_env=False
        )

    def for_run(self, run_id: str) -> RunReports:
        return RunReports(self._client, run_id)

    def close(self) -> None:
        self._client.close()
