"""Test helpers for GovRAG's telemetry: an in-memory pipeline and an OTLP/HTTP recorder.

The recorder listens on 127.0.0.1 only and keeps every request, so a test can decode what a
command or a server sent, and search the raw bytes for text that must never be there.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from govrag import telemetry


class Memory:
    """``telemetry.build`` around in-memory exporters."""

    def __init__(self, part: str = "test") -> None:
        self.spans = InMemorySpanExporter()
        self.logs = InMemoryLogRecordExporter()
        self.reader = InMemoryMetricReader()
        self.telemetry = telemetry.build(
            part, span_exporter=self.spans, log_exporter=self.logs, metric_reader=self.reader
        )

    def finished_spans(self) -> list:
        self.telemetry.flush()
        return list(self.spans.get_finished_spans())

    def finished_logs(self) -> list:
        self.telemetry.flush()
        return [item.log_record for item in self.logs.get_finished_logs()]

    def points(self) -> dict[str, list]:
        found: dict[str, list] = {}
        data = self.reader.get_metrics_data()
        for resource_metrics in data.resource_metrics if data else []:
            for scope_metrics in resource_metrics.scope_metrics:
                for metric in scope_metrics.metrics:
                    found.setdefault(metric.name, []).extend(metric.data.data_points)
        return found

    def exported_text(self) -> str:
        self.telemetry.flush()
        parts = [span.to_json() for span in self.spans.get_finished_spans()]
        parts += [item.to_json() for item in self.logs.get_finished_logs()]
        data = self.reader.get_metrics_data()
        parts.append(data.to_json() if data else "")
        return "\n".join(parts)


def _value(any_value: Any) -> object:
    kind = any_value.WhichOneof("value")
    return getattr(any_value, kind) if kind else None


def _attributes(items: Any) -> dict[str, object]:
    return {item.key: _value(item.value) for item in items}


class Recorder:
    """An OTLP/HTTP receiver that keeps every request; ``url`` is set by the fixture."""

    def __init__(self) -> None:
        self.url = ""
        self.requests: list[tuple[str, str, bytes]] = []
        self.app = FastAPI()

        @self.app.post("/v1/{signal}")
        async def receive(signal: str, request: Request) -> Response:
            body = await request.body()
            self.requests.append((request.url.path, request.headers["content-type"], body))
            return Response(status_code=200)

    def paths(self) -> set[str]:
        return {path for path, _, _ in self.requests}

    def body(self, path: str) -> bytes:
        return b"".join(body for found, _, body in self.requests if found == path)

    def raw(self) -> bytes:
        return b"".join(body for _, _, body in self.requests)

    def _bodies(self, path: str) -> list[bytes]:
        return [body for found, _, body in self.requests if found == path]

    def log_records(self) -> list[dict[str, object]]:
        """Every log record as ``{"service": …, "body": …, "severity": …, **attributes}``."""
        records = []
        for body in self._bodies("/v1/logs"):
            request = ExportLogsServiceRequest.FromString(body)
            for resource_logs in request.resource_logs:
                service = _attributes(resource_logs.resource.attributes).get("service.name")
                for scope_logs in resource_logs.scope_logs:
                    for record in scope_logs.log_records:
                        records.append(
                            {
                                "service": service,
                                "body": _value(record.body),
                                "severity": record.severity_text,
                                **_attributes(record.attributes),
                            }
                        )
        return records

    def spans(self) -> list[dict[str, object]]:
        """Every span as ``{"service": …, "name": …, "trace_id": …, **attributes}``."""
        spans = []
        for body in self._bodies("/v1/traces"):
            request = ExportTraceServiceRequest.FromString(body)
            for resource_spans in request.resource_spans:
                service = _attributes(resource_spans.resource.attributes).get("service.name")
                for scope_spans in resource_spans.scope_spans:
                    for span in scope_spans.spans:
                        spans.append(
                            {
                                "service": service,
                                "name": span.name,
                                "trace_id": span.trace_id.hex(),
                                "parent_span_id": span.parent_span_id.hex(),
                                "duration_ns": span.end_time_unix_nano - span.start_time_unix_nano,
                                "end_ns": span.end_time_unix_nano,
                                **_attributes(span.attributes),
                            }
                        )
        return spans

    def resources(self) -> list[dict[str, object]]:
        """The resource attributes of every request, whatever the signal."""
        found = []
        kinds = {
            "/v1/traces": (ExportTraceServiceRequest, "resource_spans"),
            "/v1/logs": (ExportLogsServiceRequest, "resource_logs"),
            "/v1/metrics": (ExportMetricsServiceRequest, "resource_metrics"),
        }
        for path, _, body in self.requests:
            message, field = kinds[path]
            for item in getattr(message.FromString(body), field):
                found.append(_attributes(item.resource.attributes))
        return found

    def metric_names(self) -> set[str]:
        names = set()
        for body in self._bodies("/v1/metrics"):
            request = ExportMetricsServiceRequest.FromString(body)
            for resource_metrics in request.resource_metrics:
                for scope_metrics in resource_metrics.scope_metrics:
                    names.update(metric.name for metric in scope_metrics.metrics)
        return names


@contextmanager
def serving(
    govrag_bin: Path, args: list[str], env: dict[str, str], port: int
) -> Iterator[subprocess.Popen]:
    """Run a server command until the block ends, then stop it as a terminal would (SIGTERM)."""
    process = subprocess.Popen(
        [str(govrag_bin), *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
                break
            except httpx.TransportError:
                assert time.monotonic() < deadline, "the server did not answer within 10 s"
                time.sleep(0.1)
        yield process
    finally:
        process.terminate()
        process.wait(timeout=15)
