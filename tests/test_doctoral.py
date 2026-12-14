"""The mock doctoral runtime (Phase 3, D3-06; CMP-01 and CMP-02).

It takes a run identifier and a step name, nothing else, and answers with a made-up incident from
fixed synthetic fixtures. Every incident says ``simulated: true``.
"""

from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.testclient import TestClient

from govrag import doctoral, telemetry
from govrag.net import serve_in_thread
from otel_helpers import Recorder, serving
from test_loopback import _listeners

RUN_ID = "0123456789abcdef0123456789abcdef"
SENTINEL = "SENTINEL-made-up-applicant-record"
INCIDENT_FIELDS = {"run_id", "step", "scenario", "policy_label", "outcome", "simulated"}
SRC = Path(__file__).resolve().parents[1] / "src" / "govrag"


# --- the fixtures and the incidents ------------------------------------------------------------


def test_every_step_has_one_synthetic_fixture() -> None:
    assert doctoral.STEPS == ("route", "retrieve", "tool", "generate")
    assert set(doctoral.FIXTURES) == set(doctoral.STEPS)
    for fixture in doctoral.FIXTURES.values():
        assert fixture.scenario.startswith("sim-")
        assert fixture.policy_label.startswith("SIMULATED-")


def test_an_incident_carries_exactly_the_specified_fields() -> None:
    incident = doctoral.incident_for(RUN_ID, "retrieve")
    assert set(incident) == INCIDENT_FIELDS
    assert incident["simulated"] is True
    assert incident["run_id"] == RUN_ID
    assert incident["step"] == "retrieve"
    assert incident["scenario"] == doctoral.FIXTURES["retrieve"].scenario
    assert incident["policy_label"] == doctoral.FIXTURES["retrieve"].policy_label


def test_the_outcome_is_fixed_by_run_and_step() -> None:
    outcomes = [doctoral.incident_for(RUN_ID, step)["outcome"] for step in doctoral.STEPS]
    assert outcomes == ["flagged", "blocked", "redacted", "flagged"]
    assert outcomes == [doctoral.incident_for(RUN_ID, step)["outcome"] for step in doctoral.STEPS]


def test_every_outcome_occurs_over_many_runs() -> None:
    seen = {
        doctoral.incident_for(f"{number:032x}", step)["outcome"]
        for number in range(50)
        for step in doctoral.STEPS
    }
    assert seen == set(doctoral.OUTCOMES) == {"flagged", "redacted", "blocked"}


def test_nothing_in_the_runtime_claims_compliance() -> None:
    # Specification, section 4: nothing in GovRAG claims legal compliance.
    text = (SRC / "doctoral.py").read_text(encoding="utf-8").lower()
    assert "complian" not in text
    assert "simulated" in text


# --- the HTTP API ------------------------------------------------------------------------------


def test_a_step_returns_its_simulated_incident() -> None:
    response = TestClient(doctoral.create_app()).post(
        "/v1/steps", json={"run_id": RUN_ID, "step": "tool"}
    )
    assert response.status_code == 200
    assert response.json() == doctoral.incident_for(RUN_ID, "tool")
    assert response.json()["simulated"] is True


@pytest.mark.parametrize(
    "body",
    [
        {"run_id": RUN_ID, "step": "tool", "question": SENTINEL},
        {"run_id": SENTINEL, "step": "tool"},
        {"run_id": RUN_ID.upper(), "step": "tool"},
        {"run_id": RUN_ID[:31], "step": "tool"},
        {"run_id": RUN_ID, "step": SENTINEL},
        {"run_id": RUN_ID},
        {"run_id": RUN_ID, "step": ["tool"]},
        [RUN_ID, "tool"],
    ],
    ids=[
        "extra-field",
        "text-id",
        "upper-case",
        "short-id",
        "unknown-step",
        "no-step",
        "list",
        "array",
    ],
)
def test_anything_but_a_run_id_and_a_step_is_refused(body: object) -> None:
    response = TestClient(doctoral.create_app()).post("/v1/steps", json=body)
    assert response.status_code == 422
    assert response.json() == {"detail": doctoral.REFUSAL}
    assert SENTINEL not in response.text


def test_a_body_that_is_not_json_is_refused() -> None:
    response = TestClient(doctoral.create_app()).post(
        "/v1/steps", content=SENTINEL.encode(), headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    assert SENTINEL not in response.text


def test_the_health_check_answers() -> None:
    response = TestClient(doctoral.create_app()).get("/health")
    assert response.json() == {"status": "ok", "simulated": True}


# --- telemetry ---------------------------------------------------------------------------------


def test_an_incident_is_one_event_one_counter_point_and_one_span(otel_memory) -> None:
    client = TestClient(doctoral.create_app(otel_memory.telemetry))
    assert client.post("/v1/steps", json={"run_id": RUN_ID, "step": "generate"}).status_code == 200
    incident = doctoral.incident_for(RUN_ID, "generate")
    records = [r for r in otel_memory.finished_logs() if r.body == "doctoral.incident"]
    assert [dict(r.attributes) for r in records] == [incident]
    (point,) = otel_memory.points()["govrag.doctoral.incidents"]
    assert point.value == 1
    assert dict(point.attributes) == {k: v for k, v in incident.items() if k != "run_id"}
    spans = {span.name: span for span in otel_memory.finished_spans()}
    assert set(spans) == {"POST /v1/steps", "doctoral.incident"}
    assert spans["doctoral.incident"].parent.span_id == spans["POST /v1/steps"].context.span_id
    assert dict(spans["doctoral.incident"].attributes) == incident


def test_a_refused_step_records_no_incident(otel_memory) -> None:
    client = TestClient(doctoral.create_app(otel_memory.telemetry))
    client.post("/v1/steps", json={"run_id": RUN_ID, "step": SENTINEL})
    assert [r.body for r in otel_memory.finished_logs()] == ["http.request"]
    assert SENTINEL not in otel_memory.exported_text()


def test_the_caller_s_trace_continues_in_the_runtime(otel_memory) -> None:
    trace_id, parent_id = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    client = TestClient(doctoral.create_app(otel_memory.telemetry))
    client.post(
        "/v1/steps",
        json={"run_id": RUN_ID, "step": "route"},
        headers={"traceparent": f"00-{trace_id}-{parent_id}-01"},
    )
    (request,) = [s for s in otel_memory.finished_spans() if s.name == "POST /v1/steps"]
    assert f"{request.context.trace_id:032x}" == trace_id
    assert f"{request.parent.span_id:016x}" == parent_id


def test_a_malformed_traceparent_starts_a_new_trace(otel_memory) -> None:
    client = TestClient(doctoral.create_app(otel_memory.telemetry))
    response = client.post(
        "/v1/steps",
        json={"run_id": RUN_ID, "step": "route"},
        headers={"traceparent": SENTINEL},
    )
    assert response.status_code == 200
    (request,) = [s for s in otel_memory.finished_spans() if s.name == "POST /v1/steps"]
    assert request.parent is None
    assert SENTINEL not in otel_memory.exported_text()


# --- the commands ------------------------------------------------------------------------------


def test_trigger_sends_one_run_and_prints_four_simulated_incidents(run_govrag, base_env) -> None:
    with serve_in_thread(doctoral.create_app()) as url:
        port = url.rsplit(":", 1)[1]
        result = run_govrag(["doctoral-mock", "trigger", "--port", port], env=base_env)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert len(lines) == 5
    run_id = lines[0].split(" run ")[1].split(" ")[0]
    for line, step in zip(lines[:4], doctoral.STEPS, strict=True):
        incident = doctoral.incident_for(run_id, step)
        assert line == (
            f"SIMULATED incident | run {run_id} | step {step} | scenario {incident['scenario']} "
            f"| policy {incident['policy_label']} | outcome {incident['outcome']}"
        )
    assert lines[4] == (
        f"4 simulated incidents for run {run_id}; dashboard: http://127.0.0.1:13000/d/doctoral-mock"
    )


@pytest.mark.parametrize(
    "answer",
    ["not json", {"simulated": True, "scenario": SENTINEL}],
    ids=["text", "other-json"],
)
def test_trigger_accepts_only_the_runtime_s_own_incident(
    run_govrag, base_env, answer: object
) -> None:
    # Another service on the port: one line of our own wording, and none of its text.
    app = FastAPI()

    @app.post("/v1/steps")
    async def steps() -> Response:
        if isinstance(answer, str):
            return PlainTextResponse(answer)
        return JSONResponse(answer)

    with serve_in_thread(app) as url:
        port = url.rsplit(":", 1)[1]
        result = run_govrag(["doctoral-mock", "trigger", "--port", port], env=base_env)
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == (
        f"error: the service on 127.0.0.1:{port} is not the mock doctoral runtime "
        "(unexpected answer to step route)\n"
    )


def test_trigger_without_the_runtime_says_how_to_start_it(run_govrag, base_env, free_port) -> None:
    port = free_port()
    result = run_govrag(["doctoral-mock", "trigger", "--port", str(port)], env=base_env)
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == (
        f"error: the mock doctoral runtime does not answer on 127.0.0.1:{port} - start it with "
        "govrag doctoral-mock serve\n"
    )


@pytest.mark.parametrize("action", ["serve", "trigger"])
@pytest.mark.parametrize("port", ["0", "65536", "-1", "http"])
def test_the_port_must_be_a_port(run_govrag, base_env, action: str, port: str) -> None:
    result = run_govrag(["doctoral-mock", action, "--port", port], env=base_env)
    assert result.returncode == 2
    assert "argument --port: must be a port from 1 to 65535" in result.stderr


def test_serve_listens_on_127_0_0_1_only(govrag_bin, base_env, free_port) -> None:
    # Phase 2 review, M12: every phase that adds a server adds this check.
    port = free_port()
    args = ["doctoral-mock", "serve", "--port", str(port)]
    with serving(govrag_bin, args, base_env, port) as process:
        assert _listeners(process.pid) == [f"127.0.0.1:{port}"]


def test_serve_and_trigger_share_one_trace_in_lgtm(
    govrag_bin, run_govrag, base_env, free_port, otlp_recorder
) -> None:
    port = free_port()
    env = {**base_env, "GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    args = ["doctoral-mock", "serve", "--port", str(port)]
    with serving(govrag_bin, args, env, port) as process:
        result = run_govrag(["doctoral-mock", "trigger", "--port", str(port)], env=env)
        assert result.returncode == 0, result.stderr
    assert process.stderr.read() == ""
    spans = otlp_recorder.spans()
    (command,) = [s for s in spans if s["name"] == "command"]
    assert command["service"] == "govrag-cli"
    incidents = [s for s in spans if s["name"] == "doctoral.incident"]
    assert len(incidents) == 4
    assert {s["service"] for s in incidents} == {"govrag-doctoral-mock"}
    assert {s["trace_id"] for s in incidents} == {command["trace_id"]}
    records = [r for r in otlp_recorder.log_records() if r["body"] == "doctoral.incident"]
    assert len(records) == 4
    assert all(r["simulated"] is True for r in records)
    assert "govrag.doctoral.incidents" in otlp_recorder.metric_names()


def _waiting_note(port: int) -> str:
    return (
        f"telemetry: nothing answers on 127.0.0.1:{port} yet; this server sends its records "
        "once lgtm answers (start lgtm with scripts/dev-services.sh up)"
    )


def test_serve_started_before_lgtm_sends_once_lgtm_answers(govrag_bin, base_env, free_port) -> None:
    # Fable verifier of Phase 3, major 1: lgtm comes up after the server, as after a restart of
    # the services. The server's records then reach it without a restart of the server.
    port, otlp_port = free_port(), free_port()
    env = {
        **base_env,
        "GOVRAG_TELEMETRY": "on",
        "GOVRAG_OTEL_ENDPOINT": f"http://127.0.0.1:{otlp_port}",
    }
    recorder = Recorder()
    args = ["doctoral-mock", "serve", "--port", str(port)]
    with serving(govrag_bin, args, env, port) as process:
        with serve_in_thread(recorder.app, port=otlp_port):
            assert httpx.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200
            process.terminate()
            process.wait(timeout=15)
    assert process.stderr.read().splitlines()[0] == _waiting_note(otlp_port)
    assert "GET /health" in {s["name"] for s in recorder.spans()}
    records = recorder.log_records()
    assert {r["service"] for r in records} == {"govrag-doctoral-mock"}
    assert "http.request" in {r["body"] for r in records}


def test_serve_without_lgtm_stops_within_the_bound_and_says_so(
    govrag_bin, base_env, free_port
) -> None:
    # The same server when lgtm never comes: the SDK's retries stay silent, the stop is bounded,
    # and stderr holds the note at the start and the one line about lost records at the end.
    port, otlp_port = free_port(), free_port()
    env = {
        **base_env,
        "GOVRAG_TELEMETRY": "on",
        "GOVRAG_OTEL_ENDPOINT": f"http://127.0.0.1:{otlp_port}",
    }
    args = ["doctoral-mock", "serve", "--port", str(port)]
    with serving(govrag_bin, args, env, port) as process:
        assert httpx.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200
        begun = time.monotonic()
        process.terminate()
        process.wait(timeout=15)
        stopped_s = time.monotonic() - begun
    assert stopped_s < telemetry.SHUTDOWN_BOUND_S + 1.5
    assert process.stderr.read().splitlines() == [
        _waiting_note(otlp_port),
        f"telemetry: some records did not reach 127.0.0.1:{otlp_port} "
        "(is lgtm running? scripts/dev-services.sh up)",
    ]


def test_the_default_port_is_8090(run_govrag, base_env) -> None:
    result = run_govrag(["doctoral-mock", "serve", "--help"], env=base_env)
    assert "GOVRAG_DOCTORAL_MOCK_PORT, 8090" in " ".join(result.stdout.split())


def test_serve_starts_within_a_few_seconds(govrag_bin, base_env, free_port) -> None:
    port = free_port()
    begun = time.monotonic()
    args = ["doctoral-mock", "serve", "--port", str(port)]
    with serving(govrag_bin, args, base_env, port) as process:
        assert time.monotonic() - begun < 10
        response = httpx.get(f"http://127.0.0.1:{port}/health", timeout=5)
        assert response.json()["simulated"] is True
    assert process.returncode in (0, -signal.SIGTERM)


# --- the reporter of a run (plan 06-04; D6-10) -------------------------------------------------


class Seen:
    """An ASGI wrapper around the runtime: the body and the headers of each request it got."""

    def __init__(self, app: FastAPI) -> None:
        self.app = app
        self.bodies: list[bytes] = []
        self.headers: list[dict[str, str]] = []

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        chunks: list[bytes] = []

        async def spy():
            message = await receive()
            if message["type"] == "http.request":
                chunks.append(message.get("body", b""))
            return message

        self.headers.append({k.decode(): v.decode() for k, v in scope["headers"]})
        try:
            await self.app(scope, spy, send)
        finally:
            self.bodies.append(b"".join(chunks))


def _client_of(handler) -> httpx.Client:
    return httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(handler))


def _runtime_that_keeps(sent: list[dict], *, wrong_from: int | None = None) -> httpx.Client:
    """A stand-in runtime that keeps each body; from its ``wrong_from``-th request it answers
    with another service's JSON."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        if wrong_from is not None and len(sent) >= wrong_from:
            return httpx.Response(200, json={"simulated": True, "scenario": SENTINEL})
        return httpx.Response(200, json=doctoral.incident_for(body["run_id"], body["step"]))

    return _client_of(handler)


def test_a_report_sends_the_run_and_the_step_and_the_trace_and_nothing_else(otel_memory) -> None:
    seen = Seen(doctoral.create_app(otel_memory.telemetry))
    with serve_in_thread(seen) as url, httpx.Client(base_url=url, trust_env=False) as client:
        with otel_memory.telemetry.span("agent.run", run_id=RUN_ID):
            headers = otel_memory.telemetry.trace_headers()
            incidents = [doctoral.send_step(client, RUN_ID, s, headers) for s in doctoral.STEPS]
        spans = [s for s in otel_memory.finished_spans() if s.name == "doctoral.incident"]
    assert incidents == [doctoral.incident_for(RUN_ID, step) for step in doctoral.STEPS]
    assert [json.loads(body) for body in seen.bodies] == [
        {"run_id": RUN_ID, "step": step} for step in doctoral.STEPS
    ]
    assert {header["traceparent"] for header in seen.headers} == {headers["traceparent"]}
    # The runtime's span joins the run's trace, so the dashboard's incident is found from the run.
    trace_id = headers["traceparent"].split("-")[1]
    assert len(spans) == 4
    assert {f"{span.context.trace_id:032x}" for span in spans} == {trace_id}


@pytest.mark.parametrize(
    ("answer", "refused"),
    [
        (lambda request: httpx.Response(404, text=SENTINEL), doctoral.NotTheMock),
        (lambda request: httpx.Response(200, text=SENTINEL), doctoral.NotTheMock),
        (
            lambda request: httpx.Response(200, json={"simulated": True, "scenario": SENTINEL}),
            doctoral.NotTheMock,
        ),
        (
            # a true incident, but of another step
            lambda request: httpx.Response(200, json=doctoral.incident_for(RUN_ID, "retrieve")),
            doctoral.NotTheMock,
        ),
        (
            lambda request: (_ for _ in ()).throw(httpx.ConnectError(SENTINEL)),
            doctoral.MockUnreachable,
        ),
        (
            lambda request: (_ for _ in ()).throw(httpx.ReadTimeout(SENTINEL)),
            doctoral.MockUnreachable,
        ),
    ],
    ids=["404", "not-json", "other-json", "other-step", "no-connection", "timeout"],
)
def test_send_step_takes_only_the_runtime_s_own_incident(answer, refused) -> None:
    with _client_of(answer) as client:
        with pytest.raises(refused) as error:
            doctoral.send_step(client, RUN_ID, "route", {})
    assert SENTINEL not in str(error.value)  # nothing of the answer is kept


def test_each_kind_is_reported_once_and_only_for_the_four_nodes() -> None:
    sent: list[dict] = []
    reports = doctoral.RunReports(_runtime_that_keeps(sent), RUN_ID)
    nodes = ["validate", "analyse_intent", "plan", "rag", "verify", "rag", "execute_task"]
    nodes += ["execute_task", "synthesise", "no-such-node"]
    kinds = [(got or {}).get("step") for got in (reports.report(n, {}) for n in nodes)]
    assert kinds == [None, "route", None, "retrieve", None, None, "tool", None, "generate", None]
    assert [body["step"] for body in sent] == list(doctoral.STEPS)
    assert reports.events == [doctoral.incident_for(RUN_ID, step) for step in doctoral.STEPS]
    assert (reports.status, reports.failure) == ("reported", None)
    assert doctoral.SIMULATED_RUNTIME == ("reported", "unreachable", "off")


def test_the_first_failed_report_ends_the_reports_of_the_run() -> None:
    sent: list[dict] = []
    reports = doctoral.RunReports(_runtime_that_keeps(sent, wrong_from=2), RUN_ID)
    assert reports.report("analyse_intent", {}) == doctoral.incident_for(RUN_ID, "route")
    assert reports.report("rag", {}) is None
    assert (reports.status, reports.failure) == ("unreachable", "wrong_answer")
    assert reports.take_failure() == ("retrieve", "wrong_answer")
    assert reports.take_failure() is None  # told once
    assert reports.report("synthesise", {}) is None
    assert len(sent) == 2  # no third request
    assert reports.events == [doctoral.incident_for(RUN_ID, "route")]


def test_the_reporter_reaches_127_0_0_1_only_and_a_silent_runtime_costs_its_timeout(
    monkeypatch: pytest.MonkeyPatch, silent_port: int, free_port
) -> None:
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.setenv(name, f"http://127.0.0.1:{free_port()}")
    with serve_in_thread(doctoral.create_app()) as url:
        reporter = doctoral.StepReporter(int(url.rsplit(":", 1)[1]))
        try:
            got = reporter.for_run(RUN_ID).report("analyse_intent", {})
        finally:
            reporter.close()
    assert got == doctoral.incident_for(RUN_ID, "route")
    assert doctoral.REPORT_TIMEOUT_S == 1.0
    quiet = doctoral.StepReporter(silent_port, timeout_s=0.2)
    reports = quiet.for_run(RUN_ID)
    begun = time.monotonic()
    assert reports.report("analyse_intent", {}) is None
    assert time.monotonic() - begun < 1.5
    assert reports.failure == "unreachable"
    begun = time.monotonic()
    assert reports.report("rag", {}) is None  # no second wait
    assert time.monotonic() - begun < 0.1
    quiet.close()
    quiet.close()


def test_the_reporter_sends_to_the_given_host_only_when_it_is_the_mock_s_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # D6.1-30: the loopback outside the image; inside it the mock's one service name.
    from govrag import net

    assert str(doctoral.StepReporter(8090)._client.base_url).rstrip("/") == "http://127.0.0.1:8090"
    with pytest.raises(ValueError):
        doctoral.StepReporter(8090, host="doctoral-mock")
    monkeypatch.setattr(net, "in_package_image", lambda: True)
    reporter = doctoral.StepReporter(8090, host="doctoral-mock")
    try:
        assert str(reporter._client.base_url).rstrip("/") == "http://doctoral-mock:8090"
    finally:
        reporter.close()
    for host in ("mock.made-up", "Doctoral-Mock"):
        with pytest.raises(ValueError):
            doctoral.StepReporter(8090, host=host)
