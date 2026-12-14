"""The dashboards and the retention settings on the running lgtm (Phase 3, Task 5).

Run: dotenvx run -q -f .env -- uv run pytest -m docker tests/services

The stores' own ports are not published; their settings are read inside the container. The end
to end check sends a short burst of real telemetry, then runs every panel's query through
Grafana's datasource API, over a time range that starts with the burst, until each returns this
burst's data: a value above zero, and a value for each label the query groups by.

The burst refuses to start while a GovRAG API answers on the API's port, since that API's records
would reach its check of the default view (D5-22; 03-RECHECK.md, N5). The panels that look back
with ``[$__rate_interval]`` are read for the burst's own servers only, by the port each sends as
its instance, and each of those servers is asked twice with one metric export between, so no
earlier run can feed them (03-RECHECK.md, second round). The refusal looks at the default port,
8000, only: tests/conftest.py removes every GOVRAG_ variable from the test process, so an API
started on another port is not seen here, and the phase gate's ``pgrep -f "[g]ovrag api serve"``
finds the API on any port before this file runs (ruling S5-07, W8).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from collections.abc import Iterator, Sequence

import httpx
import pytest

from burst_helpers import DEFAULT_VIEW_HINT, api_answering, api_port, own_instances, refusal
from govrag.telemetry import METRIC_INTERVAL_MS
from otel_helpers import serving
from test_dashboards import UIDS, load, panels, queries

pytestmark = [pytest.mark.docker, pytest.mark.usefixtures("services_up")]

GRAFANA = "http://127.0.0.1:13000"
PANEL_DEADLINE_S = 90
# A dashboard variable stands for all its values in the check, as "All" does on the page. Every
# process of the burst runs in the test profile (minor 2 of the Fable verifier of Phase 3), which
# the application dashboards hide unless "All" or "test" is picked.
ALL_VALUES = {"$service": ".+", "$environment": ".+"}
# Panels whose `or vector(0)` part the burst cannot fill, so they are only required to answer:
# the stand-ins have no route that fails on purpose, and a stand-in call reports no cost. The cost
# expression was checked once with a real run (03-01-SUMMARY.md, "After the verifier").
ZERO_ALLOWED = {
    ("rag-telemetry", "Share of server errors (5xx) in the time range"),
    ("rag-telemetry", "Model cost in the time range (USD)"),
}
GROUPING = re.compile(r"\bby \(([^)]*)\)")


def _inside_lgtm(inspected: dict[str, dict], port: int, path: str) -> str:
    container = inspected["lgtm"]["Name"].lstrip("/")
    result = subprocess.run(
        ["docker", "exec", container, "curl", "-s", "-f", f"http://127.0.0.1:{port}{path}"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"{path} did not answer inside lgtm"
    return result.stdout


@pytest.fixture
def grafana(held_secret) -> Iterator[httpx.Client]:
    auth = ("admin", held_secret("GRAFANA_ADMIN_PASSWORD"))
    with httpx.Client(base_url=GRAFANA, auth=auth, timeout=30) as client:
        yield client


# --- the dashboards ----------------------------------------------------------------------------


@pytest.mark.parametrize("uid", UIDS)
def test_grafana_serves_each_dashboard_at_its_fixed_path(grafana: httpx.Client, uid: str) -> None:
    response = grafana.get(f"/api/dashboards/uid/{uid}")
    assert response.status_code == 200
    body = response.json()
    assert body["dashboard"]["title"] == load(uid)["title"]
    assert body["meta"]["folderTitle"] == "GovRAG"
    assert body["meta"]["provisioned"] is True
    assert body["meta"]["url"].startswith(f"/d/{uid}/")
    assert grafana.get(f"/d/{uid}", follow_redirects=True).status_code == 200
    # What Grafana serves is the file as it is now: the end to end check runs the file's queries,
    # and a stale served copy would show other ones (Grafana re-reads changed files by itself).
    assert _shown(body["dashboard"]) == _shown(load(uid))


def _shown(board: dict) -> dict[int, tuple[str, list[str]]]:
    """Each panel's title and query texts, by panel id."""
    return {
        panel["id"]: (
            panel["title"],
            [t.get("expr") or t.get("query") or "" for t in panel.get("targets", [])],
        )
        for panel in panels(board)
    }


def test_a_provisioned_dashboard_cannot_be_saved_from_grafana(grafana: httpx.Client) -> None:
    # Posted only once Grafana says the dashboard is provisioned, so a failing run saves nothing.
    meta = grafana.get("/api/dashboards/uid/doctoral-mock").json().get("meta", {})
    assert meta.get("provisioned") is True
    board = load("doctoral-mock")
    response = grafana.post("/api/dashboards/db", json={"dashboard": board, "overwrite": True})
    assert response.status_code == 400
    assert "provisioned" in response.text.lower()


def test_the_image_s_own_dashboards_stay(grafana: httpx.Client) -> None:
    titles = {hit["title"] for hit in grafana.get("/api/search", params={"type": "dash-db"}).json()}
    assert {load(uid)["title"] for uid in UIDS} <= titles
    assert len(titles) > len(UIDS)


# --- retention ---------------------------------------------------------------------------------


def test_prometheus_keeps_every_sample(inspected: dict[str, dict]) -> None:
    flags = json.loads(_inside_lgtm(inspected, 9090, "/api/v1/status/flags"))["data"]
    assert flags["storage.tsdb.retention.time"] == "100y"
    assert flags["storage.tsdb.retention.size"] == "0B"
    assert "created-timestamp-zero-ingestion" in flags["enable-feature"].split(",")


def test_tempo_keeps_every_block(inspected: dict[str, dict]) -> None:
    config = _inside_lgtm(inspected, 3200, "/status/config")
    found = re.findall(r"^\s+block_retention: (\S+)$", config, flags=re.MULTILINE)
    assert found == ["876000h0m0s", "876000h0m0s"]


def test_loki_deletes_nothing(inspected: dict[str, dict]) -> None:
    config = _inside_lgtm(inspected, 3100, "/config")
    compactor = re.search(
        r"^compactor:\n(?:  .*\n)*?  retention_enabled: (\w+)$", config, flags=re.MULTILINE
    )
    assert compactor is not None
    assert compactor.group(1) == "false"


# --- end to end --------------------------------------------------------------------------------


def _panel_query(target: dict, *, keep_zero: bool, instances: Sequence[str]) -> dict:
    query = {key: value for key, value in target.items() if key != "refId"}
    # D5-22: a look-back of [$__rate_interval] reaches before the burst's window, so such a panel
    # is read for the burst's own servers only (03-RECHECK.md, second round).
    if "$__rate_interval" in query.get("expr", ""):
        query["expr"] = own_instances(query["expr"], instances)
    for field in ("expr", "query"):
        if field in query:
            for name, value in ALL_VALUES.items():
                query[field] = query[field].replace(name, value)
            if not keep_zero:
                query[field] = query[field].replace(" or vector(0)", "")
    return {**query, "refId": "A", "intervalMs": 15000, "maxDataPoints": 300}


def _is_list(target: dict) -> bool:
    """A list of records or traces, not figures: Tempo, and Loki without a range aggregation."""
    if target["datasource"]["uid"] == "tempo":
        return True
    return target["datasource"]["uid"] == "loki" and "_over_time(" not in target["expr"]


def _columns(result: dict) -> Iterator[tuple[dict, list]]:
    for frame in result.get("frames", []):
        yield from zip(frame["schema"]["fields"], frame["data"]["values"], strict=True)


def _label_values(result: dict) -> dict[str, set[str]]:
    """The values of each label in an answer: on a series' value field, or as a table column."""
    found: dict[str, set[str]] = {}
    for field, column in _columns(result):
        for name, value in (field.get("labels") or {}).items():
            found.setdefault(name, set()).add(value)
        if field.get("type") == "string":
            found.setdefault(field["name"], set()).update(v for v in column if isinstance(v, str))
    return found


def _shortfall(target: dict, result: dict, *, keep_zero: bool) -> str:
    """What this burst's answer still lacks; empty when the panel is fed."""
    if result.get("error"):
        return "a query error"
    columns = list(_columns(result))
    if not any(column for _field, column in columns):
        return "no rows"
    if _is_list(target) or keep_zero:
        return ""
    numbers = [
        value
        for field, column in columns
        if field.get("type") == "number"
        for value in column
        if isinstance(value, int | float) and math.isfinite(value)
    ]
    if not any(value > 0 for value in numbers):
        return "no value above zero"
    grouping = GROUPING.search(target["expr"])
    names = [n.strip() for n in grouping.group(1).split(",")] if grouping else []
    labels = _label_values(result)
    empty = [n for n in names if n != "le" and not any(v.strip() for v in labels.get(n, ()))]
    return f"no value for {', '.join(empty)}" if empty else ""


def _answer(
    grafana: httpx.Client,
    target: dict,
    begun_ms: int,
    keep_zero: bool,
    *,
    instances: Sequence[str],
) -> tuple[str, str]:
    """What the panel's answer lacks (empty when fed), and its text (for the run id check)."""
    response = grafana.post(
        "/api/ds/query",
        json={
            "from": str(begun_ms),
            "to": "now",
            "queries": [_panel_query(target, keep_zero=keep_zero, instances=instances)],
        },
    )
    if response.status_code != 200:
        return f"HTTP {response.status_code}", ""
    result = response.json()["results"]["A"]
    return _shortfall(target, result, keep_zero=keep_zero), response.text


def test_a_burst_reaches_every_panel(
    grafana: httpx.Client, govrag_bin, run_govrag, base_env, free_port
) -> None:
    # D5-22: a GovRAG API that answers would feed the check of the default view at the end. Only
    # the default port is probed (S5-07, W8; see the module's docstring).
    if api_answering(port := api_port(os.environ)):
        pytest.fail(refusal(port), pytrace=False)
    # The test profile labels every record of the burst "test" (minor 2; re-check N1). It is also
    # the one profile in which the stand-in models may answer.
    env = {**base_env, "GOVRAG_TELEMETRY": "on", "GOVRAG_PROFILE": "test"}
    dummy_port, mock_port = free_port(), free_port()
    # Each server sends its port as its instance (D5-22).
    instances = (str(dummy_port), str(mock_port))
    # Older runs before this second cannot feed a panel. A second earlier for clock rounding.
    begun_ms = int(time.time() * 1000) - 1000
    dummy = ["dummy", "serve", "--port", str(dummy_port)]
    mock = ["doctoral-mock", "serve", "--port", str(mock_port)]
    with (
        serving(govrag_bin, dummy, env, dummy_port),
        serving(govrag_bin, mock, env, mock_port),
    ):
        httpx.get(f"http://127.0.0.1:{dummy_port}/v1/models", timeout=5)
        # A refused request: the one warning of the burst (route "other", HTTP 404).
        assert httpx.get(f"http://127.0.0.1:{dummy_port}/nowhere", timeout=5).status_code == 404
        url = f"http://127.0.0.1:{dummy_port}/v1"
        models = run_govrag(
            ["models", "check"],
            env={
                **env,
                "GOVRAG_CHAT_BACKEND": "stand-in",
                "GOVRAG_CHAT_BASE_URL": url,
                "GOVRAG_EMBED_BACKEND": "stand-in",
                "GOVRAG_EMBED_BASE_URL": url,
            },
        )
        assert models.returncode == 0, models.stderr
        trigger = run_govrag(["doctoral-mock", "trigger", "--port", str(mock_port)], env=env)
        assert trigger.returncode == 0, trigger.stderr
        # D5-22: a server of the burst now writes to series of its own, which are new in each run,
        # and a rate needs two samples that differ. The pause is one metric export.
        time.sleep(METRIC_INTERVAL_MS / 1000 + 1)
        httpx.get(f"http://127.0.0.1:{dummy_port}/v1/models", timeout=5)
        httpx.get(f"http://127.0.0.1:{mock_port}/health", timeout=5)
        again = run_govrag(["doctoral-mock", "trigger", "--port", str(mock_port)], env=env)
        assert again.returncode == 0, again.stderr
    run_id = re.search(r" run ([0-9a-f]{32}) ", trigger.stdout).group(1)

    pending = {
        (uid, panel["title"]): target for uid in UIDS for panel, target, _text in queries(load(uid))
    }
    lacking: dict[tuple[str, str], str] = {}
    run_seen = False
    deadline = time.monotonic() + PANEL_DEADLINE_S
    while True:
        for key, target in list(pending.items()):
            lacks, text = _answer(
                grafana, target, begun_ms, key in ZERO_ALLOWED, instances=instances
            )
            if lacks:
                lacking[key] = lacks
            else:
                del pending[key]
                lacking.pop(key, None)
            run_seen = run_seen or (key[0] == "doctoral-mock" and run_id in text)
        if (not pending and run_seen) or time.monotonic() > deadline:
            break
        time.sleep(3)
    assert lacking == {}
    assert run_seen, "the trigger's run is on no panel of the doctoral dashboard"
    # Fable verifier of Phase 3, minor 7: the trigger's incidents are absent from the two
    # application dashboards, read again once the doctoral dashboard has shown the run.
    shown = [
        (uid, panel["title"])
        for uid in ("rag-logs", "rag-telemetry")
        for panel, target, _text in queries(load(uid))
        if run_id in _answer(grafana, target, begun_ms, keep_zero=True, instances=instances)[1]
    ]
    assert shown == []
    # Fable re-check of Phase 3, N1: the burst leaves nothing in the dashboards' default view
    # (environment development). Read on the log-lines panel, which lists every record of the
    # window; every process of the burst sends log records under the same resource as its spans
    # and metrics.
    lines = next(
        target
        for panel, target, _text in queries(load("rag-logs"))
        if panel["title"] == "GovRAG log records"
    )
    default_view = {**lines, "expr": lines["expr"].replace("$environment", "development")}
    shortfall = _answer(grafana, default_view, begun_ms, keep_zero=False, instances=instances)[0]
    # 03-RECHECK.md, N5: the check cannot tell the burst's records from any other's.
    assert shortfall == "no rows", DEFAULT_VIEW_HINT
