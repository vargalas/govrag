"""GovRAG's own OpenTelemetry under the log rule (Phase 3, D3-02 to D3-04 and D3-11).

The in-memory tests build the pipeline with ``telemetry.build``. The ``start`` tests send real
OTLP/HTTP requests to a recorder on 127.0.0.1, never to lgtm.
"""

from __future__ import annotations

import math
import os
import socket
import time
from collections.abc import Callable

import pytest
from opentelemetry import logs as logs_api
from opentelemetry import metrics, trace
from opentelemetry.logs import SeverityNumber
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import govrag
from govrag import telemetry
from govrag.config import ConfigError, load_settings
from govrag.net import serve_in_thread
from govrag.telemetry import LogRuleError
from otel_helpers import Memory, Recorder

SENTINEL = "SENTINEL-made-up-question-text"
RUN_ID = "0123456789abcdef0123456789abcdef"
RESOURCE = {
    "service.name": "govrag-test",
    "service.namespace": "govrag",
    "service.version": govrag.__version__,
    "deployment.environment.name": "development",
}


# --- the log rule ------------------------------------------------------------------------------


def test_allowed_fields_pass_unchanged() -> None:
    fields = {
        "run_id": RUN_ID,
        "step": "retrieve",
        "duration_ms": 12.5,
        "count": 3,
        "simulated": True,
        "http.route": "/v1/steps",
        "model": "google/gemma-4-26b-a4b-it",
    }
    assert telemetry.check_fields(fields) == fields


def test_none_leaves_a_field_out() -> None:
    assert telemetry.check_fields({"outcome": "ok", "error_type": None}) == {"outcome": "ok"}


@pytest.mark.parametrize(
    "name",
    ["question", "answer", "prompt", "passage", "text", "reasoning", "password", "api_key", "body"],
)
def test_a_field_outside_the_log_rule_is_refused(name: str) -> None:
    with pytest.raises(LogRuleError) as excinfo:
        telemetry.check_fields({name: "x"})
    assert name in str(excinfo.value)


@pytest.mark.parametrize(
    "value",
    [
        f"what is the fee {SENTINEL}",
        f"{SENTINEL}\nsecond line",
        f"{SENTINEL}\tx",
        "x" * 129,
        "",
        f"fée-{SENTINEL}",
    ],
    ids=["spaces", "line-break", "tab", "too-long", "empty", "non-ascii"],
)
def test_free_text_cannot_pass_as_an_allowed_field(value: str) -> None:
    with pytest.raises(LogRuleError) as excinfo:
        telemetry.check_fields({"outcome": value})
    assert "outcome" in str(excinfo.value)
    assert SENTINEL not in str(excinfo.value)


@pytest.mark.parametrize(
    "value",
    [[1], {"a": 1}, b"bytes", math.nan, math.inf, object()],
    ids=["list", "dict", "bytes", "nan", "inf", "object"],
)
def test_other_value_types_are_refused(value: object) -> None:
    with pytest.raises(LogRuleError, match="count"):
        telemetry.check_fields({"count": value})


def test_label_keeps_a_safe_text_and_hides_anything_else() -> None:
    assert telemetry.label("DeepInfra") == "DeepInfra"
    assert telemetry.label("Deep Infra") == "unlisted"
    assert telemetry.label(f"{SENTINEL}\n") == "unlisted"
    assert telemetry.label(None) == "unlisted"
    assert telemetry.label(5) == "unlisted"


# A route is a path and passes the log rule (above), but a value read from outside is a name,
# never a path: a local model server reports the path of its model file as the model name.
# The paths are built from parts, so that no home path stands in this file.
FILE_PATHS = [
    "/".join(["", "Users", "reviewer", ".docker", "models", "0f3a", "model.gguf"]),
    "/",
    "~/.docker/models/model.gguf",
    "C:/models/model.gguf",
    "D:" + "\\" + "models" + "\\" + "model.gguf",
]


@pytest.mark.parametrize("path", FILE_PATHS)
def test_label_hides_a_file_path(path: str) -> None:
    assert telemetry.label(path) == "unlisted"


@pytest.mark.parametrize(
    "name", ["google/gemma-4-26b-a4b-it", "baai/bge-m3", "ai/gemma3:latest", "p03-0123456789ab"]
)
def test_label_keeps_a_model_name_with_a_slash_and_an_identifier(name: str) -> None:
    assert telemetry.label(name) == name


# --- the pipeline, in memory -------------------------------------------------------------------


def test_a_span_carries_exactly_govrags_resource_and_its_fields(otel_memory: Memory) -> None:
    with otel_memory.telemetry.span("model.call", model="baai/bge-m3"):
        pass
    (span,) = otel_memory.finished_spans()
    assert span.name == "model.call"
    assert dict(span.attributes) == {"model": "baai/bge-m3"}
    # Built explicitly: no telemetry.sdk.* attribute and nothing from OTEL_RESOURCE_ATTRIBUTES.
    assert dict(span.resource.attributes) == RESOURCE


# --- the instance identifier of a server (D5-22) -----------------------------------------------


def _resources_of_each_signal(**build_args: object) -> list[dict]:
    """The resource of the span, the log record and the metric that ``build`` sent, in order."""
    spans, logs, reader = (
        InMemorySpanExporter(),
        InMemoryLogRecordExporter(),
        InMemoryMetricReader(),
    )
    built = telemetry.build(
        "test", span_exporter=spans, log_exporter=logs, metric_reader=reader, **build_args
    )
    try:
        _send_one_of_each(built)
        built.flush()
        (span,) = spans.get_finished_spans()
        (record,) = logs.get_finished_logs()
        (metrics_of_the_resource,) = reader.get_metrics_data().resource_metrics
        return [
            dict(span.resource.attributes),
            dict(record.resource.attributes),
            dict(metrics_of_the_resource.resource.attributes),
        ]
    finally:
        built.shutdown()


def test_build_without_an_instance_sends_the_four_attributes_on_every_signal() -> None:
    # A one-shot command: a value per run would open one Loki stream per run, kept for good (D4).
    assert _resources_of_each_signal() == [RESOURCE, RESOURCE, RESOURCE]


def test_a_server_s_instance_is_a_fifth_attribute_on_every_signal() -> None:
    # Fable verifier of Phase 3, minor 3: two servers of one part keep Prometheus series of their
    # own once each sends its port.
    expected = {**RESOURCE, "service.instance.id": "18080"}
    assert _resources_of_each_signal(instance="18080") == [expected, expected, expected]


@pytest.mark.parametrize(
    "instance",
    [f"18080 {SENTINEL}", "", (SENTINEL * 10)[:200], 18080],
    ids=["space", "empty", "200-characters", "a-number"],
)
def test_an_instance_outside_the_log_rule_is_refused(instance: object) -> None:
    with pytest.raises(LogRuleError) as excinfo:
        telemetry.build(
            "test",
            span_exporter=InMemorySpanExporter(),
            log_exporter=InMemoryLogRecordExporter(),
            metric_reader=InMemoryMetricReader(),
            instance=instance,
        )
    assert "instance" in str(excinfo.value)
    assert SENTINEL not in str(excinfo.value)


def test_span_fields_can_be_added_later_under_the_same_rule(otel_memory: Memory) -> None:
    with otel_memory.telemetry.span("model.call") as current:
        current.set(outcome="ok", provider=telemetry.label("DeepInfra"))
        with pytest.raises(LogRuleError):
            current.set(question=SENTINEL)
    (span,) = otel_memory.finished_spans()
    assert dict(span.attributes) == {"outcome": "ok", "provider": "DeepInfra"}


def test_an_event_is_a_log_record_named_by_the_event(otel_memory: Memory) -> None:
    with otel_memory.telemetry.span("command", command="db.check"):
        otel_memory.telemetry.event("command.finished", outcome="ok", duration_ms=3.5)
    (span,) = otel_memory.finished_spans()
    (record,) = otel_memory.finished_logs()
    assert record.body == "command.finished"
    assert record.event_name == "command.finished"
    assert dict(record.attributes) == {"outcome": "ok", "duration_ms": 3.5}
    assert record.severity_number == SeverityNumber.INFO
    assert record.trace_id == span.context.trace_id
    assert record.span_id == span.context.span_id


def test_an_error_event_has_error_severity(otel_memory: Memory) -> None:
    otel_memory.telemetry.event("command.finished", level="error", outcome="failed")
    (record,) = otel_memory.finished_logs()
    assert record.severity_number == SeverityNumber.ERROR
    assert record.severity_text == "ERROR"


def test_a_failing_span_keeps_the_error_text_out(otel_memory: Memory) -> None:
    with pytest.raises(RuntimeError, match=SENTINEL):
        with otel_memory.telemetry.span("model.call", model="baai/bge-m3"):
            otel_memory.telemetry.event("model.call", outcome="failed")
            raise RuntimeError(f"provider said: {SENTINEL}")
    (span,) = otel_memory.finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None
    assert list(span.events) == []
    assert dict(span.attributes) == {"model": "baai/bge-m3", "error_type": "RuntimeError"}
    assert SENTINEL not in otel_memory.exported_text()


@pytest.mark.parametrize(
    "call",
    [
        lambda t: t.event(f"question {SENTINEL}"),
        lambda t: t.event("Command.Finished"),
        lambda t: t.span(f"bad\n{SENTINEL}").__enter__(),
        lambda t: t.counter(f"what {SENTINEL}", unit="1", description="d"),
        lambda t: t.event("command.finished", level="loud"),
    ],
    ids=["event-text", "event-case", "span-line-break", "metric-text", "level"],
)
def test_names_and_levels_follow_the_rule(otel_memory: Memory, call: Callable) -> None:
    with pytest.raises(LogRuleError) as excinfo:
        call(otel_memory.telemetry)
    assert SENTINEL not in str(excinfo.value)


def test_counters_and_histograms_record_checked_points(otel_memory: Memory) -> None:
    incidents = otel_memory.telemetry.counter(
        "govrag.doctoral.incidents", unit="1", description="simulated incidents"
    )
    duration = otel_memory.telemetry.histogram(
        "http.server.request.duration", unit="s", description="request duration"
    )
    incidents.add(1, step="retrieve", outcome="flagged", simulated=True)
    duration.record(0.25, **{"http.route": "/v1/steps", "http.request.method": "POST"})
    points = otel_memory.points()
    (incident,) = points["govrag.doctoral.incidents"]
    assert incident.value == 1
    assert dict(incident.attributes) == {
        "step": "retrieve",
        "outcome": "flagged",
        "simulated": True,
    }
    (request,) = points["http.server.request.duration"]
    assert request.count == 1
    assert dict(request.attributes) == {"http.route": "/v1/steps", "http.request.method": "POST"}


@pytest.mark.parametrize(
    "name",
    ["run_id", "trace_id", "step_id", "duration_ms", "cost_usd", "source_id", "question_number"],
)
def test_metric_fields_hold_no_identifier_timing_or_cost(otel_memory: Memory, name: str) -> None:
    # A label per run would be a series kept for 100 years (D3-11).
    incidents = otel_memory.telemetry.counter("govrag.test.count", unit="1", description="d")
    with pytest.raises(LogRuleError, match=name):
        incidents.add(1, **{name: "abc"})


@pytest.mark.parametrize("name", ["model_calls", "tool_calls", "rounds"])
def test_a_run_s_counts_are_log_fields_and_no_metric_labels(name: str) -> None:
    # D5-22: the closing record of a run carries its counts (AGT-04). The log rule allows counts
    # (specification, section 4); as a metric label each value would be a series kept for good.
    assert telemetry.check_fields({name: 0}) == {name: 0}
    assert telemetry.check_fields({name: 3}) == {name: 3}
    with pytest.raises(LogRuleError, match=name):
        telemetry.check_fields({name: 3}, allowed=telemetry.METRIC_FIELDS)


def test_route_and_steps_are_log_fields_and_no_metric_labels() -> None:
    # D6-12 (plan 06-02, Task 2): the page's event ui.question carries the run's route, one of the
    # workflow's closed words, and its number of steps. A text field still refuses free text.
    assert telemetry.check_fields({"route": "planned", "steps": 5}) == {
        "route": "planned",
        "steps": 5,
    }
    assert {"route", "steps"} <= telemetry.ALLOWED_FIELDS
    assert {"route", "steps"} & telemetry.METRIC_FIELDS == set()
    with pytest.raises(LogRuleError, match="route"):
        telemetry.check_fields({"route": "a plan"})
    with pytest.raises(LogRuleError, match="steps"):
        telemetry.check_fields({"steps": 5}, allowed=telemetry.METRIC_FIELDS)


def test_no_global_provider_is_set(otel_memory: Memory) -> None:
    # OBS-04: GovRAG's providers stay private, so nothing else reaches lgtm through them.
    with otel_memory.telemetry.span("model.call"):
        pass
    assert isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider)
    assert type(logs_api.get_logger_provider()).__name__ == "ProxyLoggerProvider"
    assert type(metrics.get_meter_provider()).__name__ == "_ProxyMeterProvider"


def test_disabled_telemetry_records_nothing_and_still_checks_fields() -> None:
    off = telemetry.disabled("test")
    assert off.exporting is False
    with off.span("model.call", model="baai/bge-m3") as current:
        current.set(outcome="ok")
    off.event("command.finished", outcome="ok")
    off.counter("govrag.test.count", unit="1", description="d").add(1, outcome="ok")
    with pytest.raises(LogRuleError):
        off.event("command.finished", question=SENTINEL)
    off.shutdown()


# --- start(): settings, environment, and real OTLP/HTTP requests -------------------------------


def test_telemetry_is_off_in_the_test_process() -> None:
    assert os.environ.get("GOVRAG_TELEMETRY") == "off"
    assert [name for name in os.environ if name.startswith("OTEL_")] == []


@pytest.fixture
def settings_with(monkeypatch: pytest.MonkeyPatch) -> Callable:
    def _settings(**values: str):
        for name, value in values.items():
            monkeypatch.setenv(name, value)
        return load_settings()

    return _settings


def _closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_start_is_off_when_the_settings_say_off(settings_with: Callable) -> None:
    started = telemetry.start("test", settings_with(GOVRAG_TELEMETRY="off"), metrics=True)
    assert started.exporting is False
    started.shutdown()


@pytest.mark.parametrize(
    "name",
    [
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_RESOURCE_ATTRIBUTES",
        "OTEL_SDK_DISABLED",
    ],
)
def test_start_refuses_foreign_otel_variables(
    settings_with: Callable, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    settings = settings_with(GOVRAG_TELEMETRY="on")
    monkeypatch.setenv(name, SENTINEL)
    with pytest.raises(ConfigError) as excinfo:
        telemetry.start("test", settings, metrics=False)
    assert name in str(excinfo.value)
    assert SENTINEL not in str(excinfo.value)


# langsmith reads each switch under both prefixes (langsmith.utils.get_env_var). Verifier,
# minor 1: the check runs whatever GOVRAG_TELEMETRY says, because GovRAG's own OTEL_ message
# suggests GOVRAG_TELEMETRY=off, and LangSmith would then export its full-text spans itself.
LANGSMITH_PREFIXES = ("LANGSMITH", "LANGCHAIN")


@pytest.mark.parametrize("switch", ["on", "off"])
@pytest.mark.parametrize(
    "name", [f"{p}_{n}" for p in LANGSMITH_PREFIXES for n in ("OTEL_ENABLED", "OTEL_ONLY")]
)
def test_start_keeps_langsmith_apart(
    settings_with: Callable, monkeypatch: pytest.MonkeyPatch, otlp_recorder, name: str, switch: str
) -> None:
    url = otlp_recorder.url
    settings = settings_with(GOVRAG_TELEMETRY=switch, GOVRAG_OTEL_ENDPOINT=url)
    monkeypatch.setenv(name, "true")
    with pytest.raises(ConfigError, match=name):
        telemetry.start("test", settings, metrics=False)
    monkeypatch.setenv(name, "false")
    telemetry.start("test", settings, metrics=False).shutdown()


@pytest.mark.parametrize("switch", ["on", "off"])
@pytest.mark.parametrize("prefix", LANGSMITH_PREFIXES)
@pytest.mark.parametrize("mode", ["otel", "hybrid", "OTEL", "unknown"])
def test_start_refuses_langsmith_s_opentelemetry_modes(
    settings_with: Callable,
    monkeypatch: pytest.MonkeyPatch,
    otlp_recorder,
    prefix: str,
    mode: str,
    switch: str,
) -> None:
    settings = settings_with(GOVRAG_TELEMETRY=switch, GOVRAG_OTEL_ENDPOINT=otlp_recorder.url)
    monkeypatch.setenv(f"{prefix}_TRACING_MODE", mode)
    with pytest.raises(ConfigError, match=f"{prefix}_TRACING_MODE") as excinfo:
        telemetry.start("test", settings, metrics=False)
    assert mode not in str(excinfo.value)


@pytest.mark.parametrize("mode", ["langsmith", "LangSmith", " "])
def test_start_accepts_langsmith_s_own_mode(
    settings_with: Callable, monkeypatch: pytest.MonkeyPatch, otlp_recorder, mode: str
) -> None:
    settings = settings_with(GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=otlp_recorder.url)
    monkeypatch.setenv("LANGSMITH_TRACING_MODE", mode)
    telemetry.start("test", settings, metrics=False).shutdown()


def test_start_without_a_listener_runs_without_telemetry(
    settings_with: Callable, capsys: pytest.CaptureFixture[str]
) -> None:
    # A one-shot command: the run is over before lgtm could come up.
    port = _closed_port()
    settings = settings_with(GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=f"http://127.0.0.1:{port}")
    started = telemetry.start("test", settings, metrics=False)
    started.event("command.finished", outcome="ok")
    started.shutdown()
    assert started.exporting is False
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [
        f"telemetry: nothing answers on 127.0.0.1:{port}, so this run sends none "
        "(start lgtm with scripts/dev-services.sh up)"
    ]


def test_a_server_started_without_a_listener_keeps_its_exporters(
    settings_with: Callable, capsys: pytest.CaptureFixture[str]
) -> None:
    # Fable verifier of Phase 3, major 1: a server outlives an lgtm that is still starting, so
    # it builds its exporters anyway and sends once lgtm answers. It says so once at the start.
    port = _closed_port()
    settings = settings_with(GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=f"http://127.0.0.1:{port}")
    started = telemetry.start("test", settings, metrics=True)
    try:
        assert started.exporting is True
        assert capsys.readouterr().err.splitlines() == [
            f"telemetry: nothing answers on 127.0.0.1:{port} yet; this server sends its records "
            "once lgtm answers (start lgtm with scripts/dev-services.sh up)"
        ]
    finally:
        started.shutdown()


def test_start_passes_a_server_s_instance_on(settings_with: Callable, otlp_recorder) -> None:
    # D5-22: plan 05-06 passes the API's port the same way.
    settings = settings_with(GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=otlp_recorder.url)
    started = telemetry.start("test", settings, metrics=True, instance="8000")
    _send_one_of_each(started)
    started.shutdown()
    resources = otlp_recorder.resources()
    assert len(resources) == 3
    assert [r.get("service.instance.id") for r in resources] == ["8000", "8000", "8000"]


def test_a_server_started_without_a_listener_keeps_its_instance(
    settings_with: Callable, capsys: pytest.CaptureFixture[str]
) -> None:
    # The exporters of a server are built before lgtm answers (Phase 3, major 1). Its records
    # carry the instance once lgtm comes up on the endpoint.
    port = _closed_port()
    settings = settings_with(GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=f"http://127.0.0.1:{port}")
    started = telemetry.start("test", settings, metrics=True, instance="8000")
    recorder = Recorder()
    try:
        with serve_in_thread(recorder.app, port):
            _send_one_of_each(started)
            started.shutdown()
    finally:
        started.shutdown()
    assert capsys.readouterr().err.splitlines() == [
        f"telemetry: nothing answers on 127.0.0.1:{port} yet; this server sends its records "
        "once lgtm answers (start lgtm with scripts/dev-services.sh up)"
    ]
    resources = recorder.resources()
    assert len(resources) == 3
    assert [r.get("service.instance.id") for r in resources] == ["8000", "8000", "8000"]


@pytest.mark.parametrize("instance", [None, "8000"])
def test_start_is_off_whatever_the_instance(settings_with: Callable, instance: str | None) -> None:
    settings = settings_with(GOVRAG_TELEMETRY="off")
    started = telemetry.start("test", settings, metrics=True, instance=instance)
    assert started.exporting is False
    started.shutdown()


@pytest.mark.parametrize(("profile", "environment"), [("dev", "development"), ("test", "test")])
def test_the_environment_name_follows_the_profile(
    settings_with: Callable, otlp_recorder, profile: str, environment: str
) -> None:
    # Fable verifier of Phase 3, minor 2: test traffic is told apart from development traffic.
    settings = settings_with(
        GOVRAG_PROFILE=profile, GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=otlp_recorder.url
    )
    started = telemetry.start("test", settings, metrics=True)
    _send_one_of_each(started)
    started.shutdown()
    resources = otlp_recorder.resources()
    assert len(resources) == 3
    assert {r["deployment.environment.name"] for r in resources} == {environment}


_ODD = type("Fehler\u00df", (Exception,), {})  # a class name outside the safe text
_LONG = type("E" * 200, (Exception,), {})


@pytest.mark.parametrize("odd", [_ODD, _LONG])
def test_a_span_sends_an_odd_error_name_as_unlisted(otel_memory, odd: type) -> None:
    # Fable verifier of Phase 3, minor 4: the error type passes the log rule like any value.
    with pytest.raises(odd), otel_memory.telemetry.span("work"):
        raise odd()
    (span,) = otel_memory.finished_spans()
    assert span.attributes["error_type"] == telemetry.UNLISTED


@pytest.mark.parametrize("odd", [_ODD, _LONG])
def test_a_command_keeps_its_own_error_when_the_error_name_is_odd(otel_memory, odd: type) -> None:
    with pytest.raises(odd), otel_memory.telemetry.command("db.check"):
        raise odd()
    (finished,) = [r for r in otel_memory.finished_logs() if r.body == "command.finished"]
    assert finished.attributes["error_type"] == telemetry.UNLISTED
    assert finished.attributes["outcome"] == "failed"


def _send_one_of_each(started: telemetry.Telemetry) -> None:
    with started.span("command", command="db.check"):
        started.event("command.finished", outcome="ok", duration_ms=1.5)
    started.counter("govrag.test.count", unit="1", description="d").add(1, outcome="ok")


def test_start_sends_each_signal_to_its_own_path(
    settings_with: Callable, otlp_recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    held, url = otlp_recorder, otlp_recorder.url
    settings = settings_with(GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=url)
    started = telemetry.start("test", settings, metrics=True)
    assert started.exporting is True
    _send_one_of_each(started)
    started.shutdown()
    assert held.paths() == {"/v1/traces", "/v1/logs", "/v1/metrics"}
    assert {kind for _, kind, _ in held.requests} == {"application/x-protobuf"}
    traces = ExportTraceServiceRequest.FromString(held.body("/v1/traces"))
    logs = ExportLogsServiceRequest.FromString(held.body("/v1/logs"))
    points = ExportMetricsServiceRequest.FromString(held.body("/v1/metrics"))
    for resource in (
        traces.resource_spans[0].resource,
        logs.resource_logs[0].resource,
        points.resource_metrics[0].resource,
    ):
        assert {a.key: a.value.string_value for a in resource.attributes} == RESOURCE
    assert capsys.readouterr().err == ""


def test_start_without_metrics_sends_no_metrics(settings_with: Callable, otlp_recorder) -> None:
    # D3-11: one-shot commands send logs and traces only.
    held, url = otlp_recorder, otlp_recorder.url
    settings = settings_with(GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=url)
    started = telemetry.start("test", settings, metrics=False)
    _send_one_of_each(started)
    started.shutdown()
    assert held.paths() == {"/v1/traces", "/v1/logs"}


def test_start_ignores_proxy_settings(
    settings_with: Callable, monkeypatch: pytest.MonkeyPatch, otlp_recorder
) -> None:
    held, url = otlp_recorder, otlp_recorder.url
    proxy = f"http://127.0.0.1:{_closed_port()}"
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    settings = settings_with(GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=url)
    started = telemetry.start("test", settings, metrics=False)
    _send_one_of_each(started)
    started.shutdown()
    assert held.paths() == {"/v1/traces", "/v1/logs"}


def test_shutdown_is_bounded_when_lgtm_hangs(
    settings_with: Callable, silent_port: int, capsys: pytest.CaptureFixture[str]
) -> None:
    url = f"http://127.0.0.1:{silent_port}"
    settings = settings_with(GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=url)
    started = telemetry.start("test", settings, metrics=True)
    _send_one_of_each(started)
    begun = time.monotonic()
    started.shutdown()
    assert time.monotonic() - begun < telemetry.SHUTDOWN_BOUND_S + 0.5
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [
        f"telemetry: some records did not reach 127.0.0.1:{silent_port} "
        "(is lgtm running? scripts/dev-services.sh up)"
    ]


# --- the package (plan 06.1-05, D6.1-07) --------------------------------------------------------


def test_in_the_image_the_check_asks_the_endpoints_service_and_the_hint_names_the_package_script(
    settings_with: Callable, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from govrag import net

    monkeypatch.setattr(net, "in_package_image", lambda: True)
    asked: list[tuple[str, int]] = []
    monkeypatch.setattr(
        telemetry, "_answers", lambda host, port: asked.append((host, port)) or False
    )
    settings = settings_with(GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT="http://lgtm:4318")
    started = telemetry.start("test", settings, metrics=False)
    started.shutdown()
    assert asked == [("lgtm", 4318)]
    assert capsys.readouterr().err.splitlines() == [
        "telemetry: nothing answers on lgtm:4318, so this run sends none "
        "(start lgtm with scripts/package.sh up)"
    ]


def test_the_package_profile_reports_as_the_environment_the_dashboards_show() -> None:
    # The package has a lgtm of its own, and the dashboards show "development" by default.
    assert telemetry.ENVIRONMENTS == {
        "dev": "development",
        "test": "test",
        "package": "development",
    }
