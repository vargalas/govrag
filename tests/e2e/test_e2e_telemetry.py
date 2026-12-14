"""What a run leaves in Grafana's stores, and the three dashboards (marker e2e; see conftest.py).

A module fixture asks one question on the page (example 5, the shortest) and notes the run's id and
what the stores held before it. Each test then waits, up to a minute, since the export is batched,
for that run's own records: its log line, its trace, its simulated incidents and the rise of the
counters. A health probe or an earlier run cannot satisfy them; the one exception is the incident
counter just after a restart of the mock, which is held against the run's own incidents. The stores
are asked through Grafana's datasource proxy behind the sign-in proxy, as the anonymous viewer that
Grafana sees. The file is named to run after test_e2e_page.py, so that the dashboards show the runs
of that file.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import pytest
from e2e_helpers import (
    DASHBOARD_FILES,
    Grafana,
    ask,
    eventually,
    incident_labels,
    run_record,
    save,
)
from playwright.sync_api import Browser, Page, expect

from govrag.ui import view

pytestmark = pytest.mark.e2e

# The page sends each question to POST /v1/runs/stream; the mock runtime counts each incident.
STREAM_REQUESTS = (
    'http_server_request_duration_seconds_count{service_namespace="govrag",'
    ' service_name="govrag-api", http_route="/v1/runs/stream"}'
)
INCIDENT_COUNT = 'govrag_doctoral_incidents_total{service_namespace="govrag", simulated="true"}'
# The mock's own request counter: it climbs all the time, so a restart of the mock shows as a drop.
MOCK_REQUESTS = (
    'http_server_request_duration_seconds_count{service_namespace="govrag",'
    ' service_name="govrag-doctoral-mock"}'
)
API_LOGS = '{service_namespace="govrag", service_name="govrag-api"}'
MOCK_LOGS = '{service_namespace="govrag", service_name="govrag-doctoral-mock"}'
# The stores' clocks and this machine's may differ by seconds; the run's id makes the window exact.
CLOCK_MARGIN_S = 300
# Grafana's grid: a panel unit is 30 px high plus an 8 px margin; the page's controls take the rest.
UNIT_PX, CONTROLS_PX = 38, 170


@dataclass(frozen=True)
class Run:
    """One question as the page showed it, and what the stores held just before it."""

    run_id: str
    started: float
    outcome: str  # as the stores name it, for example not_enough_evidence
    incidents: int  # the simulated incidents the page showed for the run
    requests_before: float
    incidents_before: float

    @property
    def since(self) -> float:
        return self.started - CLOCK_MARGIN_S


@pytest.fixture(scope="module")
def run(grafana: Grafana, browser: Browser, browser_context_args: dict) -> Run:
    requests_before = grafana.prometheus(f"sum({STREAM_REQUESTS})")
    incidents_before = grafana.prometheus(f"sum({INCIDENT_COUNT})")
    started = time.time()
    context = browser.new_context(**browser_context_args)
    try:
        page = context.new_page()
        page.goto("/")
        message = ask(page, 5)
        badges = incident_labels(message)
        expect(badges.first).to_be_visible()  # Details opens, then its lines are drawn
        incidents = badges.count()
        record = run_record(message)
    finally:
        context.close()
    run_id = re.search(r'"run_id":\s*"([0-9a-f]{32})"', record)
    outcome = re.search(r'"outcome":\s*"([a-z_]+)"', record)
    assert run_id and outcome, "the run record on the page holds no run_id and outcome"
    return Run(run_id[1], started, outcome[1], incidents, requests_before, incidents_before)


def test_prometheus_counts_the_run_in_the_api_request_metrics(grafana: Grafana, run: Run) -> None:
    eventually(
        lambda: grafana.prometheus(f"sum({STREAM_REQUESTS})"),
        lambda value: value >= run.requests_before + 1,
        "http_server_request_duration_seconds_count of govrag-api",
    )


def test_loki_holds_the_api_log_line_of_the_run(grafana: Grafana, run: Run) -> None:
    query = f'{API_LOGS} |= "agent.run" | run_id="{run.run_id}"'
    lines = eventually(lambda: grafana.loki(query, run.since), bool, "the API's agent.run line")
    assert lines[0]["service_name"] == "govrag-api"
    assert lines[0]["outcome"] == run.outcome  # the outcome the page showed
    # The run's model.call lines share its trace id. A local model server reports the path of its
    # model file as the model, and that path must not reach the log: only a model's name does.
    calls_query = f'{API_LOGS} |= "model.call" | trace_id="{lines[0]["trace_id"]}"'
    calls = eventually(
        lambda: grafana.loki(calls_query, run.since),
        lambda found: len(found) >= max(1, int(lines[0]["model_calls"])),
        "the model.call lines of the run",
    )
    files = sum(line["model"].startswith(("/", "~")) for line in calls)
    assert files == 0, "a model.call line of the run names a file as the model"


def test_tempo_holds_the_api_trace_of_the_run(grafana: Grafana, run: Run) -> None:
    query = f'{{resource.service.name="govrag-api" && span.run_id="{run.run_id}"}}'
    eventually(
        lambda: grafana.tempo(query, run.since),
        lambda traces: any(trace.get("rootServiceName") == "govrag-api" for trace in traces),
        "the trace of govrag-api",
    )


def test_the_incidents_of_the_run_are_in_loki_and_prometheus_marked_simulated(
    grafana: Grafana, run: Run
) -> None:
    assert run.incidents >= 1  # the page showed some
    query = f'{MOCK_LOGS} |= "doctoral.incident" | run_id="{run.run_id}" | simulated="true"'
    lines = eventually(
        lambda: grafana.loki(query, run.since),
        lambda found: len(found) >= run.incidents,
        "the simulated incidents of the run in Loki",
    )
    assert {line["step"] for line in lines} <= {"route", "retrieve", "tool", "generate"}
    assert all(line["policy_label"].startswith("SIMULATED-POLICY-") for line in lines)

    # A restarted mock begins its counter again at zero in the same series: after a restart the sum
    # holds the run's incidents without having risen by them. Its request counter shows a restart.
    def held(read: tuple[float, float]) -> bool:
        total, resets = read
        return total >= run.incidents + (0 if resets > 0 else run.incidents_before)

    eventually(
        lambda: (
            grafana.prometheus(f"sum({INCIDENT_COUNT})"),
            grafana.prometheus(f"sum(resets({MOCK_REQUESTS}[15m]))"),
        ),
        held,
        "govrag_doctoral_incidents_total with simulated=true",
    )


@pytest.mark.parametrize("uid", [uid for _, uid in view.DASHBOARDS])
def test_a_dashboard_opens_with_all_its_panels_loaded(page: Page, uid: str) -> None:
    panels = json.loads((DASHBOARD_FILES / f"{uid}.json").read_text(encoding="utf-8"))["panels"]
    rows = max(panel["gridPos"]["y"] + panel["gridPos"]["h"] for panel in panels)
    # Grafana loads a panel when it comes into view: the window is tall enough for all of them.
    page.set_viewport_size({"width": 1440, "height": CONTROLS_PX + UNIT_PX * rows})
    page.goto(f"/grafana/d/{uid}")
    for panel in panels:
        header = page.get_by_test_id(f"data-testid Panel header {panel['title']}")
        expect(header).to_be_visible(timeout=60_000)
    expect(page.locator('[aria-label="Panel loading bar"]')).to_have_count(0, timeout=60_000)
    expect(page.locator('[data-testid="data-testid Panel status error"]')).to_have_count(0)
    save(page, f"dashboard-{uid}.png")  # fails when a home folder is on the page
