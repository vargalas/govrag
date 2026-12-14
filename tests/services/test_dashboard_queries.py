"""The dashboards' queries in the running stores, read inside the lgtm container (D5-22).

Run: dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_dashboard_queries.py

Nothing here signs in to Grafana. Prometheus (9090) and Loki (3100) are asked inside the container
with ``docker exec <lgtm> curl``, as an argument list without a shell; neither port is published.
The stand-in servers of these tests run in the test profile, so their records stay out of the
dashboards' default view (environment development).
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from govrag.telemetry import METRIC_INTERVAL_MS
from otel_helpers import serving
from test_dashboards import UIDS, load, panels, queries

pytestmark = [pytest.mark.docker, pytest.mark.usefixtures("services_up")]

PROMETHEUS = 9090
LOKI = 3100
DEADLINE_S = 90
# The label under which Prometheus stores a server's service.instance.id: the lgtm image's
# prometheus.yaml promotes that resource attribute (read on 2026-12-13).
INSTANCE = "service_instance_id"
NAMESPACE = 'service_namespace="govrag"'
STAND_IN = f'{NAMESPACE}, service_name="govrag-dummy"'
# A variable stands for all its values, as "All" does on the page; each interval is a window that
# any store accepts.
FILLED = {
    "$__rate_interval": "1m",
    "$__interval": "1m",
    "$__auto": "1m",
    "$__range": "5m",
    "$environment": ".+",
    "$service": ".+",
}
SHARE_OF_SERVER_ERRORS = "Share of server errors (5xx) in the time range"


def _ask(inspected: dict[str, dict], port: int, path: str, **params: str) -> str:
    """The body of one GET to a store inside lgtm, with URL-encoded parameters.

    curl runs without ``-f``, so a store's error answer comes back as a body to read.
    """
    container = inspected["lgtm"]["Name"].lstrip("/")
    args = ["docker", "exec", container, "curl", "-s", "-G"]
    for name, value in params.items():
        args += ["--data-urlencode", f"{name}={value}"]
    result = subprocess.run(
        [*args, f"http://127.0.0.1:{port}{path}"], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, f"{path} did not answer inside lgtm"
    return result.stdout


def _prometheus(inspected: dict[str, dict], expr: str, **params: str) -> list[dict]:
    """The samples of an instant query."""
    answer = json.loads(_ask(inspected, PROMETHEUS, "/api/v1/query", query=expr, **params))
    assert answer["status"] == "success", answer.get("error")
    return answer["data"]["result"]


def _two_stand_ins(
    govrag_bin: Path, base_env: dict[str, str], free_port: Callable[[], int]
) -> tuple[str, str]:
    """The ports of two stand-in servers that ran with telemetry on, and have stopped.

    Each is asked ``GET /v1/models`` twice, with one metric export between: the servers' series
    are new in each run, and a rate needs two samples that differ.
    """
    env = {**base_env, "GOVRAG_TELEMETRY": "on", "GOVRAG_PROFILE": "test"}
    first = free_port()
    second = free_port()
    while second == first:
        second = free_port()
    with (
        serving(govrag_bin, ["dummy", "serve", "--port", str(first)], env, first),
        serving(govrag_bin, ["dummy", "serve", "--port", str(second)], env, second),
    ):
        for port in (first, second):
            assert httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=5).status_code == 200
        time.sleep(METRIC_INTERVAL_MS / 1000 + 1)
        for port in (first, second):
            assert httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=5).status_code == 200
    return str(first), str(second)


def test_two_servers_of_one_part_write_to_series_of_their_own(
    inspected: dict[str, dict], govrag_bin, base_env, free_port
) -> None:
    # Fable verifier of Phase 3, minor 3: two servers of one part wrote to one series, and
    # Prometheus read each alternation of the two counts as a counter reset.
    ports = _two_stand_ins(govrag_bin, base_env, free_port)
    # Evaluated at the servers' stop, so the rate's window holds their samples however long the
    # stores take to answer.
    stopped = f"{time.time():.3f}"
    ids = "|".join(ports)
    selector = f'http_server_request_duration_seconds_count{{{STAND_IN}, {INSTANCE}=~"{ids}"}}'
    count = f"count by ({INSTANCE}) ({selector})"
    rate = f"sum by ({INSTANCE}) (rate({selector}[1m]))"
    deadline = time.monotonic() + DEADLINE_S
    while True:
        named = {sample["metric"].get(INSTANCE) for sample in _prometheus(inspected, count)}
        rates = {
            sample["metric"].get(INSTANCE): float(sample["value"][1])
            for sample in _prometheus(inspected, rate, time=stopped)
        }
        fed = set(rates) == set(ports) and all(value > 0 for value in rates.values())
        if (named == set(ports) and fed) or time.monotonic() > deadline:
            break
        time.sleep(3)
    assert named == set(ports), "no series carries the servers' service_instance_id"
    # A new series alone feeds a rate: each server's two counts differ.
    assert fed, rates


# --- every query of the three dashboards ---------------------------------------------------------


def _filled(expr: str) -> str:
    for name, value in FILLED.items():
        expr = expr.replace(name, value)
    return expr


def _parse_failure(inspected: dict[str, dict], kind: str, expr: str) -> str:
    """What the store said against the query; empty when it parsed and ran it."""
    if kind == "prometheus":
        body = _ask(inspected, PROMETHEUS, "/api/v1/query", query=expr)
    elif "_over_time(" in expr:  # a range aggregation: a figure at one instant
        body = _ask(inspected, LOKI, "/loki/api/v1/query", query=expr)
    else:  # a log query, which Loki answers over a range only
        body = _ask(inspected, LOKI, "/loki/api/v1/query_range", query=expr, limit="1")
    try:
        answer = json.loads(body)
    except ValueError:
        return f"an answer that is not JSON: {body.strip()[:200]}"
    if not isinstance(answer, dict) or answer.get("status") != "success":
        shown = answer if not isinstance(answer, dict) else answer.get("error", answer)
        return f"no success: {str(shown)[:200]}"
    return ""


def test_every_panel_query_parses_in_its_store(inspected: dict[str, dict]) -> None:
    # Checked in the stores themselves, so a query that Grafana would refuse is found before the
    # phase gate's burst.
    failures = []
    for uid in UIDS:
        for panel, target, text in queries(load(uid)):
            kind = target["datasource"]["uid"]
            if kind == "tempo":
                continue
            failure = _parse_failure(inspected, kind, _filled(text))
            if failure:
                failures.append(f"{uid}, {panel['title']}: {failure}")
    assert failures == []


# --- the share of server errors (D5-22; Fable verifier of Phase 3, minor 6) ---------------------


def _narrowed(expr: str, ports: tuple[str, str]) -> str:
    """``expr`` read for the given servers only: every selector gains their instances."""
    assert NAMESPACE in expr
    ids = "|".join(ports)
    return expr.replace(NAMESPACE, f'{NAMESPACE}, {INSTANCE}=~"{ids}"')


def test_the_share_of_server_errors_has_a_row_per_service(
    inspected: dict[str, dict], govrag_bin, base_env, free_port
) -> None:
    # One figure over every service let the requests of the mock and the stand-in dilute the
    # API's errors. A service without a server error shows 0, from its own total.
    ports = _two_stand_ins(govrag_bin, base_env, free_port)
    (target,) = next(
        panel for panel in panels(load("rag-telemetry")) if panel["title"] == SHARE_OF_SERVER_ERRORS
    )["targets"]
    expr = _filled(_narrowed(target["expr"], ports))
    deadline = time.monotonic() + DEADLINE_S
    while True:
        # NaN while the service's total has not grown yet: 0 divided by 0.
        samples = _prometheus(inspected, expr)
        answered = bool(samples) and all(s["value"][1] != "NaN" for s in samples)
        if answered or time.monotonic() > deadline:
            break
        time.sleep(3)
    assert len(samples) == 1, samples
    (sample,) = samples
    assert sample["metric"] == {"service_name": "govrag-dummy"}
    # No request failed, and the service still has its row.
    assert float(sample["value"][1]) == 0
