"""GovRAG's own OpenTelemetry: logs, metrics and traces to lgtm, under the log rule.

Decisions D3-02 to D3-04 and D3-11 of Phase 3:

- The providers belong to GovRAG and are never registered globally, so LangSmith and the
  libraries stay apart from them (OBS-04).
- Every field passes the log rule: an allowed name; a value that is a number, a boolean, or up to
  128 characters of letters, digits and ``._:/@+{}-``. Free text cannot pass, not even as an
  allowed field.
- A failing span records its error type only: no exception event and no status message, because
  error messages can carry prompts, addresses or keys.
- A one-shot command whose endpoint does not answer goes on without telemetry. A server builds
  its exporters anyway and sends once the endpoint answers (Fable verifier of Phase 3, major 1).
  An endpoint that stays away or hangs costs the shutdown ``SHUTDOWN_BOUND_S`` at most. Each
  case says so on stderr.
"""

from __future__ import annotations

import logging
import math
import os
import re
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, contextmanager
from typing import TYPE_CHECKING, Any

from opentelemetry import logs as logs_api
from opentelemetry import metrics as metrics_api
from opentelemetry import trace as trace_api
from opentelemetry.logs import SeverityNumber
from opentelemetry.trace import Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

import govrag
from govrag.config import ConfigError
from govrag.guard import is_file_path
from govrag.net import services_script

if TYPE_CHECKING:
    from opentelemetry.sdk.logs.export import LogRecordExporter
    from opentelemetry.sdk.metrics.export import MetricReader
    from opentelemetry.sdk.trace.export import SpanExporter

    from govrag.config import Settings

# The log rule (specification, section 4): identifiers, step names, timings, counts, the model,
# source and chunk identifiers, the tool and its outcome, the error type, a question number, and
# the synthetic fields of a simulated incident. Never the text of a question, an answer, a
# prompt, a passage or a record, and never a password or a key.
ALLOWED_FIELDS = frozenset(
    {
        "run_id",
        "trace_id",
        "step_id",
        "step",
        "command",
        "duration_ms",
        "count",
        "model",
        "provider",
        "source_id",
        "chunk_id",
        "tool",
        "outcome",
        "error_type",
        "question_number",
        "cost_usd",
        "http.request.method",
        "http.route",
        "http.response.status_code",
        "scenario",
        "policy_label",
        "simulated",
        # The counts of a run's closing record (D5-22, AGT-04): numbers, never metric labels.
        "model_calls",
        "tool_calls",
        "rounds",
        # The page's event per question (D6-12): the route is one of the workflow's closed words,
        # and the steps are a count. Log fields only, never metric labels.
        "route",
        "steps",
    }
)
# Metric labels: no identifier, timing or cost, since each value would be a series kept for good.
METRIC_FIELDS = frozenset(
    {
        "step",
        "command",
        "model",
        "provider",
        "tool",
        "outcome",
        "error_type",
        "http.request.method",
        "http.route",
        "http.response.status_code",
        "scenario",
        "policy_label",
        "simulated",
    }
)
UNLISTED = "unlisted"

EXPORT_TIMEOUT_S = 2.0
SHUTDOWN_BOUND_S = 3.0
CONNECT_CHECK_S = 0.5
METRIC_INTERVAL_MS = 5000
# Seconds; the boundaries the semantic conventions advise for http.server.request.duration.
DURATION_BOUNDARIES = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1, 2.5, 5, 7.5, 10)

_SAFE_TEXT = re.compile(r"[A-Za-z0-9_.:/@+{}-]{1,128}")
_SHOWN_NAME = re.compile(r"[a-z][a-z0-9_.]{0,39}")
_NAME = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*")
_SPAN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._/{}-]*")
_PART = re.compile(r"[a-z][a-z0-9-]{0,31}")
_NAME_MAX = 64
_LEVELS = {
    "info": (SeverityNumber.INFO, "INFO"),
    "warn": (SeverityNumber.WARN, "WARN"),
    "error": (SeverityNumber.ERROR, "ERROR"),
}
# deployment.environment.name by profile: test traffic is told apart in every store (Fable
# verifier of Phase 3, minor 2). The package has a store of its own, and the dashboards show
# "development" unless the reader picks another, so the package's records carry that name too.
ENVIRONMENTS = {"dev": "development", "test": "test", "package": "development"}
# W3C trace context: traceparent only. tracestate is free text a client chose, and it would be
# exported with the span.
_PROPAGATOR = TraceContextTextMapPropagator()

FieldValue = str | bool | int | float


class LogRuleError(ValueError):
    """A name or a value breaks the log rule. A programming error: the message never holds it."""


def _shown(name: object) -> str:
    """The name for an error message, if it is a plain identifier; never free text."""
    if isinstance(name, str) and _SHOWN_NAME.fullmatch(name):
        return repr(name)
    return "a name that is not an identifier"


def check_fields(
    fields: Mapping[str, object], *, allowed: frozenset[str] = ALLOWED_FIELDS
) -> dict[str, FieldValue]:
    """The fields as sent, or ``LogRuleError``. ``None`` leaves a field out."""
    checked: dict[str, FieldValue] = {}
    for name, value in fields.items():
        if name not in allowed:
            raise LogRuleError(f"the field {_shown(name)} is not allowed by the log rule")
        if value is None:
            continue
        if isinstance(value, bool | int):
            checked[name] = value
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise LogRuleError(f"the field {_shown(name)} must be a finite number")
            checked[name] = value
        elif isinstance(value, str):
            if not _SAFE_TEXT.fullmatch(value):
                raise LogRuleError(
                    f"the field {_shown(name)} holds text the log rule does not allow: up to "
                    "128 letters, digits and _.:/@+{}- without spaces"
                )
            checked[name] = value
        else:
            raise LogRuleError(f"the field {_shown(name)} must be text, a number or a boolean")
    return checked


def label(value: object) -> str:
    """A value read from outside (a reply, a header): itself if safe, else ``unlisted``.

    A file path is never a label, although its characters pass the log rule (a route is one): a
    local model server reports the path of its model file, and that holds a home folder.
    """
    if isinstance(value, str) and _SAFE_TEXT.fullmatch(value) and not is_file_path(value):
        return value
    return UNLISTED


def _check_name(name: object, pattern: re.Pattern[str], what: str) -> None:
    if not (isinstance(name, str) and len(name) <= _NAME_MAX and pattern.fullmatch(name)):
        raise LogRuleError(f"this {what} is not allowed by the log rule")


class SpanFields:
    """The open span of ``Telemetry.span``: more fields under the same rule."""

    def __init__(self, span: trace_api.Span) -> None:
        self._span = span

    def set(self, **fields: object) -> None:
        for name, value in check_fields(fields).items():
            self._span.set_attribute(name, value)

    def mark_error(self) -> None:
        """Status ERROR without a description, for a failure that raised nothing."""
        self._span.set_status(Status(StatusCode.ERROR))


class CommandRun:
    """The open command of ``Telemetry.command``: set ``outcome`` to ``failed`` for a failed run."""

    def __init__(self) -> None:
        self.outcome = "ok"


class Counter:
    def __init__(self, instrument: metrics_api.Counter) -> None:
        self._instrument = instrument

    def add(self, amount: int | float, **fields: object) -> None:
        self._instrument.add(amount, check_fields(fields, allowed=METRIC_FIELDS))


class Histogram:
    def __init__(self, instrument: metrics_api.Histogram) -> None:
        self._instrument = instrument

    def record(self, amount: int | float, **fields: object) -> None:
        self._instrument.record(amount, check_fields(fields, allowed=METRIC_FIELDS))


class _FailedExports(logging.Handler):
    """Counts the SDK's error records (failed exports) and prints none of them."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.count += 1  # handle() holds the handler's lock around emit()


_FAILURES = _FailedExports()


def _silence_the_sdk() -> None:
    sdk_logger = logging.getLogger("opentelemetry")
    if _FAILURES not in sdk_logger.handlers:
        sdk_logger.addHandler(_FAILURES)
        sdk_logger.propagate = False


class Telemetry:
    """The tracer, logger and meter of one part of GovRAG (``service.name`` = ``govrag-<part>``)."""

    def __init__(
        self,
        part: str,
        *,
        tracer_provider: trace_api.TracerProvider,
        logger_provider: logs_api.LoggerProvider,
        meter_provider: metrics_api.MeterProvider,
        stoppers: tuple[Callable[[], object], ...] = (),
        flushers: tuple[Callable[[], object], ...] = (),
        endpoint: str | None = None,
    ) -> None:
        self.part = part
        self._tracer = tracer_provider.get_tracer("govrag", govrag.__version__)
        self._logger = logger_provider.get_logger("govrag", govrag.__version__)
        self._meter = meter_provider.get_meter("govrag", govrag.__version__)
        self._stoppers = stoppers
        self._flushers = flushers
        self._endpoint = endpoint
        self._failures_at_start = _FAILURES.count
        self._closed = False

    @property
    def exporting(self) -> bool:
        """Whether records go anywhere."""
        return bool(self._stoppers)

    @contextmanager
    def span(
        self, name: str, *, traceparent: str | None = None, **fields: object
    ) -> Iterator[SpanFields]:
        """A span under the current one, or under a caller's ``traceparent`` header if valid."""
        _check_name(name, _SPAN_NAME, "span name")
        attributes = check_fields(fields)
        parent = _PROPAGATOR.extract({"traceparent": traceparent}) if traceparent else None
        with self._tracer.start_as_current_span(
            name,
            context=parent,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                yield SpanFields(span)
            except BaseException as error:
                span.set_attribute("error_type", label(type(error).__name__))
                span.set_status(Status(StatusCode.ERROR))
                raise

    def event(self, name: str, *, level: str = "info", **fields: object) -> None:
        """One log record whose body is ``name``; inside a span it carries the span's ids."""
        _check_name(name, _NAME, "event name")
        if level not in _LEVELS:
            raise LogRuleError("the level must be info, warn or error")
        severity, severity_text = _LEVELS[level]
        attributes = check_fields(fields)
        self._logger.emit(
            severity_number=severity,
            severity_text=severity_text,
            body=name,
            event_name=name,
            attributes=attributes,
        )

    def counter(self, name: str, *, unit: str, description: str) -> Counter:
        _check_name(name, _NAME, "metric name")
        return Counter(self._meter.create_counter(name, unit=unit, description=description))

    def histogram(
        self,
        name: str,
        *,
        unit: str,
        description: str,
        boundaries: tuple[float, ...] | None = None,
    ) -> Histogram:
        _check_name(name, _NAME, "metric name")
        return Histogram(
            self._meter.create_histogram(
                name,
                unit=unit,
                description=description,
                explicit_bucket_boundaries_advisory=boundaries,
            )
        )

    @contextmanager
    def command(self, name: str) -> Iterator[CommandRun]:
        """One span ``command`` and, at its end, one event ``command.finished`` with the outcome."""
        run = CommandRun()
        begun = time.perf_counter()
        error_type = None
        with self.span("command", command=name) as current:
            try:
                yield run
            except BaseException as error:
                run.outcome = "failed"
                error_type = label(type(error).__name__)
                raise
            finally:
                failed = run.outcome != "ok"
                if failed and error_type is None:
                    current.mark_error()
                self.event(
                    "command.finished",
                    level="error" if failed else "info",
                    command=name,
                    outcome=run.outcome,
                    error_type=error_type,
                    duration_ms=milliseconds_since(begun),
                )

    def trace_headers(self) -> dict[str, str]:
        """The ``traceparent`` header of the current span, for a call to another GovRAG part."""
        carrier: dict[str, str] = {}
        _PROPAGATOR.inject(carrier)
        return {"traceparent": carrier["traceparent"]} if "traceparent" in carrier else {}

    def flush(self) -> None:
        for flush in self._flushers:
            flush()

    def shutdown(self) -> None:
        """Send what is left, within ``SHUTDOWN_BOUND_S``; one stderr line if records were lost."""
        if self._closed:
            return
        self._closed = True
        workers = [
            threading.Thread(target=stop, name="govrag-telemetry-stop", daemon=True)
            for stop in self._stoppers
        ]
        for worker in workers:
            worker.start()
        deadline = time.monotonic() + SHUTDOWN_BOUND_S
        for worker in workers:
            worker.join(max(0.0, deadline - time.monotonic()))
        lost = any(worker.is_alive() for worker in workers)
        if self._endpoint and (lost or _FAILURES.count > self._failures_at_start):
            print(
                f"telemetry: some records did not reach {self._endpoint} "
                f"(is lgtm running? {services_script()} up)",
                file=sys.stderr,
                flush=True,
            )


def milliseconds_since(begun: float) -> float:
    """Milliseconds since a ``time.perf_counter()`` reading, to the microsecond."""
    return round((time.perf_counter() - begun) * 1000, 3)


_METHODS = frozenset(
    {"GET", "HEAD", "POST", "PUT", "DELETE", "CONNECT", "OPTIONS", "TRACE", "PATCH"}
)


class RequestTelemetry:
    """ASGI middleware: one span, one ``http.request`` event and one duration point per request.

    The route is the request's path when it is one of ``routes`` and ``other`` otherwise, so no
    path or query text that a client chose reaches lgtm.
    """

    def __init__(self, app: Any, *, telemetry: Telemetry, routes: frozenset[str]) -> None:
        self.app = app
        self._telemetry = telemetry
        self._routes = routes
        self._duration = telemetry.histogram(
            "http.server.request.duration",
            unit="s",
            description="Duration of HTTP server requests.",
            boundaries=DURATION_BOUNDARIES,
        )

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope["method"] if scope["method"] in _METHODS else "_OTHER"
        route = scope["path"] if scope["path"] in self._routes else "other"
        fields = {"http.request.method": method, "http.route": route}
        name = f"{'HTTP' if method == '_OTHER' else method} {route}"
        status = 500

        async def send_and_note_status(message: dict) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        traceparent = None
        for key, value in scope.get("headers", []):
            if key == b"traceparent":
                traceparent = value.decode("latin-1")
        begun = time.perf_counter()
        with self._telemetry.span(name, traceparent=traceparent, **fields) as current:
            try:
                await self.app(scope, receive, send_and_note_status)
            finally:
                seconds = time.perf_counter() - begun
                current.set(**{"http.response.status_code": status})
                if status >= 500:
                    current.mark_error()
                    outcome, level = "error", "error"
                elif status >= 400:
                    outcome, level = "refused", "warn"
                else:
                    outcome, level = "ok", "info"
                self._telemetry.event(
                    "http.request",
                    level=level,
                    outcome=outcome,
                    duration_ms=round(seconds * 1000, 3),
                    **fields,
                    **{"http.response.status_code": status},
                )
                self._duration.record(seconds, **fields, **{"http.response.status_code": status})


def app_lifespan(telemetry: Telemetry | None) -> Callable[[Any], AbstractAsyncContextManager[None]]:
    """A FastAPI lifespan that shuts ``telemetry`` down when the server stops.

    uvicorn re-raises SIGTERM after its graceful shutdown, which ends the process before any
    ``finally`` after ``serve()`` runs; the lifespan's end is the last place that is reached.
    """

    @asynccontextmanager
    async def lifespan(app: Any) -> Any:
        yield
        if telemetry is not None:
            telemetry.shutdown()

    return lifespan


def disabled(part: str) -> Telemetry:
    """Telemetry that sends nothing and still checks every name and field."""
    return Telemetry(
        part,
        tracer_provider=trace_api.NoOpTracerProvider(),
        logger_provider=logs_api.NoOpLoggerProvider(),
        meter_provider=metrics_api.NoOpMeterProvider(),
    )


def _check_instance(instance: object) -> None:
    """``LogRuleError`` unless the instance is ``None`` or safe text; the message never holds it."""
    if instance is not None and not (isinstance(instance, str) and _SAFE_TEXT.fullmatch(instance)):
        raise LogRuleError(
            "the instance identifier holds text the log rule does not allow: up to 128 letters, "
            "digits and _.:/@+{}- without spaces"
        )


def build(
    part: str,
    *,
    span_exporter: SpanExporter,
    log_exporter: LogRecordExporter,
    metric_reader: MetricReader | None,
    endpoint: str | None = None,
    environment: str = ENVIRONMENTS["dev"],
    instance: str | None = None,
) -> Telemetry:
    """GovRAG's own providers around the given exporters; no global provider is set.

    ``instance``: a server's port, sent as ``service.instance.id`` (D5-22); ``None`` for a
    one-shot command.
    """
    from opentelemetry.sdk.logs import LoggerProvider
    from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    if not _PART.fullmatch(part):
        raise LogRuleError("the part must be a short lower-case name")
    _check_instance(instance)
    _silence_the_sdk()
    # Built from these attributes only: Resource.create() would add OTEL_RESOURCE_ATTRIBUTES. Five
    # at most. The fifth, service.instance.id, is for servers only (D5-22): two servers of one part
    # then write to Prometheus series of their own. Loki makes it an index label, so a value per
    # run would open one stream per run, kept for good (D4); a server's port is stable across
    # restarts, and a one-shot command sends none.
    attributes = {
        "service.name": f"govrag-{part}",
        "service.namespace": "govrag",
        "service.version": govrag.__version__,
        "deployment.environment.name": environment,
    }
    if instance is not None:
        attributes["service.instance.id"] = instance
    resource = Resource(attributes)
    millis = SHUTDOWN_BOUND_S * 1000
    tracer_provider = TracerProvider(resource=resource, shutdown_on_exit=False)
    tracer_provider.add_span_processor(BatchSpanProcessor(span_exporter))
    logger_provider = LoggerProvider(resource=resource, shutdown_on_exit=False)
    logger_provider.add_log_record_processor(BatchLogRecordProcessor(log_exporter))
    stoppers: list[Callable[[], object]] = [
        tracer_provider.shutdown,
        lambda: logger_provider.shutdown(timeout_millis=millis),
    ]
    flushers: list[Callable[[], object]] = [
        lambda: tracer_provider.force_flush(timeout_millis=int(millis)),
        lambda: logger_provider.force_flush(timeout_millis=int(millis)),
    ]
    meter_provider: metrics_api.MeterProvider = metrics_api.NoOpMeterProvider()
    if metric_reader is not None:
        sdk_meter_provider = MeterProvider(
            metric_readers=[metric_reader], resource=resource, shutdown_on_exit=False
        )
        meter_provider = sdk_meter_provider
        stoppers.append(lambda: sdk_meter_provider.shutdown(timeout_millis=millis))
        flushers.append(lambda: sdk_meter_provider.force_flush(timeout_millis=millis))
    return Telemetry(
        part,
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
        stoppers=tuple(stoppers),
        flushers=tuple(flushers),
        endpoint=endpoint,
    )


def _refuse_foreign_env() -> None:
    for name in sorted(os.environ):
        if name.startswith("OTEL_"):
            raise ConfigError(
                f"{name} is set in this shell. GovRAG sets up OpenTelemetry itself, and the "
                "exporters would use it: unset it, or set GOVRAG_TELEMETRY=off"
            )


def _answers(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=CONNECT_CHECK_S):
            return True
    except OSError:
        return False


def _session() -> Any:
    import requests

    session = requests.Session()
    session.trust_env = False  # no proxy, no .netrc: the records go straight to 127.0.0.1
    return session


def start(
    part: str, settings: Settings, *, metrics: bool, instance: str | None = None
) -> Telemetry:
    """Telemetry for one part, as the settings say. ``metrics``: long-running servers only.

    A one-shot command whose lgtm does not answer runs without telemetry. A server builds its
    exporters anyway: it outlives an lgtm that is still starting, and the exporters send once lgtm
    answers (Fable verifier of Phase 3, major 1). ``instance``: a server passes its port (D5-22).
    """
    from govrag.llm import keep_langsmith_apart

    keep_langsmith_apart()
    if settings.telemetry == "off":
        return disabled(part)
    _refuse_foreign_env()
    _check_instance(instance)  # before any exporter or metric reader is built
    from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

    base = settings.otel_endpoint
    where = base.removeprefix("http://")
    host, _, port_text = where.rpartition(":")
    if not _answers(host, int(port_text)):
        if not metrics:
            print(
                f"telemetry: nothing answers on {where}, so this run sends none "
                f"(start lgtm with {services_script()} up)",
                file=sys.stderr,
                flush=True,
            )
            return disabled(part)
        print(
            f"telemetry: nothing answers on {where} yet; this server sends its records once lgtm "
            f"answers (start lgtm with {services_script()} up)",
            file=sys.stderr,
            flush=True,
        )
    reader = None
    if metrics:
        reader = PeriodicExportingMetricReader(
            OTLPMetricExporter(
                endpoint=f"{base}/v1/metrics", timeout=EXPORT_TIMEOUT_S, session=_session()
            ),
            export_interval_millis=METRIC_INTERVAL_MS,
            export_timeout_millis=EXPORT_TIMEOUT_S * 1000,
        )
    return build(
        part,
        span_exporter=OTLPSpanExporter(
            endpoint=f"{base}/v1/traces", timeout=EXPORT_TIMEOUT_S, session=_session()
        ),
        log_exporter=OTLPLogExporter(
            endpoint=f"{base}/v1/logs", timeout=EXPORT_TIMEOUT_S, session=_session()
        ),
        metric_reader=reader,
        endpoint=where,
        environment=ENVIRONMENTS[settings.profile],
        instance=instance,
    )
