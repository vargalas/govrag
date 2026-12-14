"""What GovRAG's commands and servers send to lgtm (Phase 3, D3-05 and D3-11).

The in-memory tests check the HTTP middleware and the command span. The process tests run the
real console script against an OTLP recorder on 127.0.0.1, a closed port, or a port that never
answers.
"""

from __future__ import annotations

import signal
import time

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.logs import SeverityNumber
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.trace import StatusCode

from govrag import telemetry
from govrag.cli import CommandError
from govrag.dummy import create_app as create_stand_in
from otel_helpers import Recorder, serving

SENTINEL = "SENTINEL-made-up-question-text"
ROUTES = frozenset({"/known", "/fails"})
MADE_UP_PASSWORD = "made-up-password-for-a-test"
SIGNALS = {
    "/v1/traces": (ExportTraceServiceRequest, "resource_spans"),
    "/v1/logs": (ExportLogsServiceRequest, "resource_logs"),
    "/v1/metrics": (ExportMetricsServiceRequest, "resource_metrics"),
}


# --- the HTTP middleware -----------------------------------------------------------------------


def _client(otel_memory) -> TestClient:
    app = FastAPI()

    @app.get("/known")
    async def known() -> dict:
        return {"ok": True}

    @app.post("/known")
    async def known_post(body: dict) -> dict:
        return body

    @app.get("/fails")
    async def fails() -> dict:
        raise RuntimeError(f"provider said: {SENTINEL}")

    app.add_middleware(telemetry.RequestTelemetry, telemetry=otel_memory.telemetry, routes=ROUTES)
    return TestClient(app, raise_server_exceptions=False)


def test_a_request_is_one_span_one_event_and_one_duration_point(otel_memory) -> None:
    assert _client(otel_memory).get("/known").status_code == 200
    expected = {
        "http.request.method": "GET",
        "http.route": "/known",
        "http.response.status_code": 200,
    }
    (span,) = otel_memory.finished_spans()
    assert span.name == "GET /known"
    assert dict(span.attributes) == expected
    (record,) = otel_memory.finished_logs()
    assert record.body == "http.request"
    fields = dict(record.attributes)
    assert fields.pop("duration_ms") >= 0
    assert fields == {**expected, "outcome": "ok"}
    assert record.severity_number == SeverityNumber.INFO
    assert record.trace_id == span.context.trace_id
    (point,) = otel_memory.points()["http.server.request.duration"]
    assert point.count == 1
    assert dict(point.attributes) == expected


def test_a_path_outside_the_routes_is_recorded_as_other(otel_memory) -> None:
    assert _client(otel_memory).get(f"/{SENTINEL}/x?q={SENTINEL}").status_code == 404
    (span,) = otel_memory.finished_spans()
    assert span.name == "GET other"
    assert span.attributes["http.route"] == "other"
    assert SENTINEL not in otel_memory.exported_text()


def test_an_unknown_method_is_recorded_as_other(otel_memory) -> None:
    _client(otel_memory).request("BREW", "/known")
    (span,) = otel_memory.finished_spans()
    assert span.name == "HTTP /known"
    assert span.attributes["http.request.method"] == "_OTHER"


def test_a_refused_request_is_a_warning(otel_memory) -> None:
    response = _client(otel_memory).post(
        "/known", content=b"not json", headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    (record,) = otel_memory.finished_logs()
    assert record.attributes["outcome"] == "refused"
    assert record.severity_number == SeverityNumber.WARN


def test_a_failing_route_is_an_error_without_its_message(otel_memory) -> None:
    assert _client(otel_memory).get("/fails").status_code == 500
    (span,) = otel_memory.finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    assert span.attributes["error_type"] == "RuntimeError"
    assert span.attributes["http.response.status_code"] == 500
    (record,) = otel_memory.finished_logs()
    assert record.attributes["outcome"] == "error"
    assert record.severity_number == SeverityNumber.ERROR
    assert SENTINEL not in otel_memory.exported_text()


def test_the_stand_in_server_records_its_requests(otel_memory) -> None:
    client = TestClient(create_stand_in(otel_memory.telemetry))
    assert client.get("/v1/models").status_code == 200
    (span,) = otel_memory.finished_spans()
    assert span.name == "GET /v1/models"


def test_the_stand_in_server_without_telemetry_is_unchanged() -> None:
    assert TestClient(create_stand_in()).get("/health").status_code == 200


# --- the command span --------------------------------------------------------------------------


def test_a_command_is_one_span_and_one_finished_event(otel_memory) -> None:
    with otel_memory.telemetry.command("db.check"):
        pass
    (span,) = otel_memory.finished_spans()
    assert span.name == "command"
    assert dict(span.attributes) == {"command": "db.check"}
    (record,) = otel_memory.finished_logs()
    assert record.body == "command.finished"
    fields = dict(record.attributes)
    assert fields.pop("duration_ms") >= 0
    assert fields == {"command": "db.check", "outcome": "ok"}
    assert record.severity_number == SeverityNumber.INFO
    assert record.trace_id == span.context.trace_id


def test_a_failed_command_is_an_error_event(otel_memory) -> None:
    with otel_memory.telemetry.command("models.check") as run:
        run.outcome = "failed"
    (record,) = otel_memory.finished_logs()
    assert record.attributes["outcome"] == "failed"
    assert record.severity_number == SeverityNumber.ERROR


def test_a_raising_command_keeps_its_error_type_only(otel_memory) -> None:
    with pytest.raises(CommandError):
        with otel_memory.telemetry.command("db.check"):
            raise CommandError(f"PostgreSQL said {SENTINEL}")
    (span,) = otel_memory.finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error_type"] == "CommandError"
    (record,) = otel_memory.finished_logs()
    assert record.attributes["outcome"] == "failed"
    assert record.attributes["error_type"] == "CommandError"
    assert SENTINEL not in otel_memory.exported_text()


# --- the console script, in a new process ------------------------------------------------------


def _db_env(base_env: dict[str, str], postgres_port: int, **extra: str) -> dict[str, str]:
    return {
        **base_env,
        "POSTGRES_PORT": str(postgres_port),
        "POSTGRES_PASSWORD": MADE_UP_PASSWORD,
        **extra,
    }


def test_db_check_sends_its_command_span_and_event(
    run_govrag, base_env, free_port, otlp_recorder
) -> None:
    port = free_port()
    env = _db_env(base_env, port, GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=otlp_recorder.url)
    result = run_govrag(["db", "check"], env=env)
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.splitlines() == [
        f"error: PostgreSQL does not answer on 127.0.0.1:{port} - start it with "
        "scripts/dev-services.sh up"
    ]
    assert otlp_recorder.paths() == {"/v1/traces", "/v1/logs"}
    (record,) = otlp_recorder.log_records()
    assert record["service"] == "govrag-cli"
    assert record["body"] == "command.finished"
    assert (record["command"], record["outcome"], record["error_type"]) == (
        "db.check",
        "failed",
        "CommandError",
    )
    (span,) = otlp_recorder.spans()
    assert (span["name"], span["command"]) == ("command", "db.check")
    assert MADE_UP_PASSWORD.encode() not in otlp_recorder.raw()


def test_db_check_without_lgtm_says_so_once(run_govrag, base_env, free_port) -> None:
    endpoint_port = free_port()
    env = _db_env(
        base_env,
        free_port(),
        GOVRAG_TELEMETRY="on",
        GOVRAG_OTEL_ENDPOINT=f"http://127.0.0.1:{endpoint_port}",
    )
    result = run_govrag(["db", "check"], env=env)
    lines = result.stderr.splitlines()
    assert lines[0] == (
        f"telemetry: nothing answers on 127.0.0.1:{endpoint_port}, so this run sends none "
        "(start lgtm with scripts/dev-services.sh up)"
    )
    assert lines[1].startswith("error: PostgreSQL does not answer")
    assert len(lines) == 2
    assert result.stdout == ""


def test_db_check_with_a_hung_lgtm_is_bounded(run_govrag, base_env, free_port, silent_port) -> None:
    # Advisor, Phase 3: a lgtm that takes connections and never answers.
    postgres_port = free_port()
    begun = time.monotonic()
    off = run_govrag(["db", "check"], env=_db_env(base_env, postgres_port))
    off_s = time.monotonic() - begun
    env = _db_env(
        base_env,
        postgres_port,
        GOVRAG_TELEMETRY="on",
        GOVRAG_OTEL_ENDPOINT=f"http://127.0.0.1:{silent_port}",
    )
    begun = time.monotonic()
    on = run_govrag(["db", "check"], env=env)
    on_s = time.monotonic() - begun
    assert on_s - off_s < telemetry.SHUTDOWN_BOUND_S + 1.5
    assert on.stdout == off.stdout == ""
    # The error line stays the last line (ruling 147).
    assert on.stderr.splitlines() == [
        f"telemetry: some records did not reach 127.0.0.1:{silent_port} "
        "(is lgtm running? scripts/dev-services.sh up)",
        *off.stderr.splitlines(),
    ]


def test_db_check_refuses_a_foreign_otel_variable(
    run_govrag, base_env, free_port, otlp_recorder
) -> None:
    env = _db_env(
        base_env,
        free_port(),
        GOVRAG_TELEMETRY="on",
        GOVRAG_OTEL_ENDPOINT=otlp_recorder.url,
        OTEL_EXPORTER_OTLP_HEADERS=f"authorization={SENTINEL}",
    )
    result = run_govrag(["db", "check"], env=env)
    assert result.returncode == 1
    assert result.stderr == (
        "error: OTEL_EXPORTER_OTLP_HEADERS is set in this shell. GovRAG sets up OpenTelemetry "
        "itself, and the exporters would use it: unset it, or set GOVRAG_TELEMETRY=off\n"
    )
    assert otlp_recorder.requests == []


def test_the_stand_in_command_sends_all_three_signals(
    govrag_bin, base_env, free_port, otlp_recorder
) -> None:
    port = free_port()
    env = {
        **base_env,
        "GOVRAG_PROFILE": "test",
        "GOVRAG_TELEMETRY": "on",
        "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url,
    }
    with serving(govrag_bin, ["dummy", "serve", "--port", str(port)], env, port) as process:
        assert httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=5).status_code == 200
    # uvicorn re-raises SIGTERM after its graceful shutdown; the app's lifespan has already sent
    # the telemetry by then (ruling 148).
    assert process.returncode == -signal.SIGTERM
    assert process.stderr.read() == ""
    assert otlp_recorder.paths() == {"/v1/traces", "/v1/logs", "/v1/metrics"}
    assert "GET /v1/models" in {span["name"] for span in otlp_recorder.spans()}
    assert {record["service"] for record in otlp_recorder.log_records()} == {"govrag-dummy"}
    assert "http.server.request.duration" in otlp_recorder.metric_names()
    # D5-22: the server's port is its service.instance.id on every signal.
    assert _instances(otlp_recorder, "govrag-dummy") == {path: {str(port)} for path in SIGNALS}


# --- the instance identifier (D5-22; Fable verifier of Phase 3, minor 3) -----------------------


def _instances(recorder: Recorder, service: str) -> dict[str, set[str | None]]:
    """The ``service.instance.id`` values one service sent, by signal; None where it sent none."""
    found: dict[str, set[str | None]] = {}
    for path, _kind, body in recorder.requests:
        message, field = SIGNALS[path]
        for item in getattr(message.FromString(body), field):
            attributes = {a.key: a.value.string_value for a in item.resource.attributes}
            if attributes["service.name"] == service:
                found.setdefault(path, set()).add(attributes.get("service.instance.id"))
    return found


def test_the_mock_s_server_sends_its_port_as_the_instance(
    govrag_bin, base_env, free_port, otlp_recorder
) -> None:
    port = free_port()
    env = {**base_env, "GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    args = ["doctoral-mock", "serve", "--port", str(port)]
    with serving(govrag_bin, args, env, port) as process:
        assert httpx.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200
    assert process.stderr.read() == ""
    assert _instances(otlp_recorder, "govrag-doctoral-mock") == {
        path: {str(port)} for path in SIGNALS
    }


def test_a_one_shot_command_sends_no_instance(
    run_govrag, base_env, free_port, otlp_recorder
) -> None:
    # A value per run would open one Loki stream per run, kept for good (D4). Nothing answers on
    # the port, so the trigger fails, and it still sends its command span and record.
    env = {**base_env, "GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    result = run_govrag(["doctoral-mock", "trigger", "--port", str(free_port())], env=env)
    assert result.returncode == 1
    assert _instances(otlp_recorder, "govrag-cli") == {"/v1/traces": {None}, "/v1/logs": {None}}
