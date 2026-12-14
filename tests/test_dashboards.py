"""The three provisioned Grafana dashboards (Phase 3, D3-07; OBS-02 and CMP-02).

The checks on the running Grafana are in tests/services/test_observability.py.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from govrag.corpus.snapshot import FINDER_FILE

ROOT = Path(__file__).resolve().parents[1]
GRAFANA = ROOT / "observability" / "grafana"
DASHBOARDS = GRAFANA / "dashboards"
PROVIDER = GRAFANA / "provisioning" / "govrag.yaml"
UIDS = ("rag-logs", "rag-telemetry", "doctoral-mock")
DATASOURCES = {"prometheus": "prometheus", "loki": "loki", "tempo": "tempo"}
# Checked on the live stack on 2026-12-12: what GovRAG's OTLP metrics are called in Prometheus.
METRICS = {
    "http_server_request_duration_seconds_bucket",
    "http_server_request_duration_seconds_count",
    "govrag_doctoral_incidents_total",
}
MACROS = {"$__auto", "$__interval", "$__range", "$__rate_interval"}
NAMESPACE = {
    "prometheus": 'service_namespace="govrag"',
    "loki": 'service_namespace="govrag"',
    "tempo": 'resource.service.namespace="govrag"',
}


def load(uid: str) -> dict:
    return json.loads((DASHBOARDS / f"{uid}.json").read_text(encoding="utf-8"))


def panels(board: dict) -> Iterator[dict]:
    for panel in board["panels"]:
        yield panel
        yield from panel.get("panels", [])


def queries(board: dict) -> Iterator[tuple[dict, dict, str]]:
    """Each target of each panel with a query, with its panel and its query text."""
    for panel in panels(board):
        for target in panel.get("targets", []):
            yield panel, target, target.get("expr") or target.get("query") or ""


def dashboard_files(folder: Path) -> list[str]:
    """The sorted names in ``folder``, without Finder's ``.DS_Store`` (04-RECHECK.md, RC-12).

    Exactly that one name is skipped, as the snapshot check skips it in pages/ (ruling 187): Finder
    leaves it in a folder it opened, and nothing reads it. Every other name, hidden or not, counts.
    """
    return sorted(path.name for path in folder.iterdir() if path.name != FINDER_FILE)


def test_there_are_exactly_the_three_specified_dashboards() -> None:
    assert dashboard_files(DASHBOARDS) == sorted(f"{u}.json" for u in UIDS)
    assert [load(uid)["uid"] for uid in UIDS] == list(UIDS)


# Carried from Phase 4 (04-RECHECK.md, RC-12): a Finder file in the dashboards folder no longer
# fails this suite, and every other extra name still does.


def _a_folder_of_dashboards(tmp_path: Path) -> Path:
    folder = tmp_path / "dashboards"
    folder.mkdir()
    for uid in UIDS:
        (folder / f"{uid}.json").write_text("{}", encoding="utf-8")
    return folder


def test_dashboard_files_leaves_out_finder_s_file(tmp_path: Path) -> None:
    folder = _a_folder_of_dashboards(tmp_path)
    (folder / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
    assert dashboard_files(folder) == sorted(f"{uid}.json" for uid in UIDS)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        (".ds_store", "file"),
        (".DS_Store.json", "file"),
        ("._rag-logs.json", "file"),
        ("notes.txt", "file"),
        ("drafts", "folder"),
    ],
)
def test_dashboard_files_lists_every_other_name(tmp_path: Path, name: str, kind: str) -> None:
    # One extra name per fresh folder: the Mac's file system is usually case-insensitive, so
    # .ds_store beside .DS_Store would be one file.
    folder = _a_folder_of_dashboards(tmp_path)
    if kind == "folder":
        (folder / name).mkdir()
    else:
        (folder / name).write_text("", encoding="utf-8")
    assert dashboard_files(folder) == sorted([*(f"{uid}.json" for uid in UIDS), name])


@pytest.mark.parametrize("uid", UIDS)
def test_a_dashboard_is_read_only_and_matches_the_image_s_format(uid: str) -> None:
    board = load(uid)
    assert board["editable"] is False
    assert board["schemaVersion"] == 39
    assert "govrag" in board["tags"]
    assert board["title"].startswith("GovRAG")


@pytest.mark.parametrize("uid", UIDS)
def test_every_panel_has_a_title_a_unique_id_and_fits_the_grid(uid: str) -> None:
    board = load(uid)
    found = list(panels(board))
    assert found
    assert len({panel["id"] for panel in found}) == len(found)
    for panel in found:
        assert panel["title"].strip()
        grid = panel["gridPos"]
        assert grid["x"] + grid["w"] <= 24 and grid["w"] > 0 and grid["h"] > 0


@pytest.mark.parametrize("uid", UIDS)
def test_every_query_uses_a_provisioned_datasource(uid: str) -> None:
    board = load(uid)
    for panel in panels(board):
        if panel["type"] in ("text", "row"):
            assert "targets" not in panel
            continue
        source = panel["datasource"]
        assert DATASOURCES.get(source["uid"]) == source["type"]
        assert panel["targets"]
        for target in panel["targets"]:
            assert target["datasource"] == source
            assert (target.get("expr") or target.get("query") or "").strip()


@pytest.mark.parametrize("uid", UIDS)
def test_every_query_reads_govrag_s_own_telemetry_only(uid: str) -> None:
    for panel, _target, text in queries(load(uid)):
        assert NAMESPACE[panel["datasource"]["uid"]] in text, panel["title"]


@pytest.mark.parametrize("uid", UIDS)
def test_prometheus_queries_name_only_metrics_govrag_sends(uid: str) -> None:
    for panel, _target, text in queries(load(uid)):
        if panel["datasource"]["uid"] == "prometheus":
            assert set(re.findall(r"\b([a-z_][a-z0-9_]*)\{", text)) <= METRICS, panel["title"]


@pytest.mark.parametrize("uid", UIDS)
def test_every_variable_in_a_query_is_a_macro_or_defined_with_an_all_value(uid: str) -> None:
    board = load(uid)
    defined = {
        variable["name"]: variable for variable in board.get("templating", {}).get("list", [])
    }
    for variable in defined.values():
        assert variable["includeAll"] is True
        assert variable["allValue"] == ".+"
    for _panel, _target, text in queries(board):
        for name in re.findall(r"\$\{?(\w+)", text):
            assert f"${name}" in MACROS or name in defined


def test_the_doctoral_dashboard_opens_with_a_simulated_banner() -> None:
    board = load("doctoral-mock")
    assert "simulated" in board["title"].lower()
    banner = next(panel for panel in panels(board) if panel["gridPos"]["y"] == 0)
    assert banner["type"] == "text"
    assert banner["gridPos"]["w"] == 24
    assert banner["options"]["content"].startswith("**SIMULATED.**")


def test_the_doctoral_dashboard_marks_every_panel_simulated() -> None:
    for panel in panels(load("doctoral-mock")):
        assert "simulated" in panel["title"].lower(), panel["title"]


# Specification section 4: the incidents appear on the third dashboard, and the simulation stays
# visibly apart from the application (verifier, major 1). The exact filter is pinned: a misspelt
# label name in it would let every record through, and Loki would not complain.
LEAVES_OUT_SIMULATED = '| simulated != "true"'


@pytest.mark.parametrize("uid", ["rag-logs", "rag-telemetry"])
def test_simulated_incidents_stay_out_of_the_application_s_log_panels(uid: str) -> None:
    unfiltered = [
        panel["title"]
        for panel, target, text in queries(load(uid))
        if target["datasource"]["uid"] == "loki" and LEAVES_OUT_SIMULATED not in text
    ]
    assert unfiltered == []


def test_a_model_call_series_names_its_model() -> None:
    # Verifier, major 2: a stand-in call (govrag-dummy) never shares a series with a real model.
    for panel, _target, text in queries(load("rag-telemetry")):
        grouping = re.search(r"\bby \(([^)]*)\)", text)
        if '"model.call"' in text and grouping is not None:
            names = [name.strip() for name in grouping.group(1).split(",")]
            assert "model" in names, panel["title"]


# D5-22 and the Fable verifier of Phase 3, minor 6: the share of server errors is read per service,
# and the model-call panels read the API's calls too.
SHARE_OF_SERVER_ERRORS = "Share of server errors (5xx) in the time range"
COMMAND_LINE_AND_API = 'service_name=~"govrag-cli|govrag-api"'
COMMAND_LINE_ONLY = 'service_name="govrag-cli"'


def _panel(uid: str, panel_id: int) -> dict:
    return next(panel for panel in panels(load(uid)) if panel["id"] == panel_id)


def test_the_share_of_server_errors_is_one_figure_per_service() -> None:
    panel = _panel("rag-telemetry", 4)
    # The title stays: the burst's ZERO_ALLOWED names it.
    assert panel["title"] == SHARE_OF_SERVER_ERRORS
    (target,) = panel["targets"]
    assert target["expr"].count("sum by (service_name)") == 3
    # vector(0) has no service_name, so a division by service would drop it.
    assert "vector(0)" not in target["expr"]
    assert target["legendFormat"] == "{{service_name}}"


def test_each_selector_of_the_share_of_server_errors_filters_namespace_and_environment() -> None:
    (target,) = _panel("rag-telemetry", 4)["targets"]
    selectors = re.findall(r"http_server_request_duration_seconds_count\{([^}]*)\}", target["expr"])
    assert len(selectors) == 3
    for selector in selectors:
        assert NAMESPACE["prometheus"] in selector
        assert ENVIRONMENT["prometheus"] in selector


def test_the_model_call_panels_read_the_command_line_and_the_api() -> None:
    for panel_id in (5, 6, 7):
        (target,) = _panel("rag-telemetry", panel_id)["targets"]
        assert COMMAND_LINE_AND_API in target["expr"], panel_id
    only_the_command_line = [
        panel["title"]
        for panel, _target, text in queries(load("rag-telemetry"))
        if COMMAND_LINE_ONLY in text
    ]
    assert only_the_command_line == []


def test_the_commands_panel_still_reads_the_command_line_only() -> None:
    # Only commands send command.finished.
    panel = _panel("rag-logs", 3)
    assert panel["title"] == "Commands by name and outcome"
    (target,) = panel["targets"]
    assert COMMAND_LINE_ONLY in target["expr"]


@pytest.mark.parametrize("uid", UIDS)
def test_no_dashboard_claims_compliance_or_holds_an_address(uid: str) -> None:
    # Specification, section 4: nothing in GovRAG claims legal compliance.
    text = (DASHBOARDS / f"{uid}.json").read_text(encoding="utf-8")
    assert "complian" not in text.lower()
    assert re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text) == []
    assert "localhost" not in text


def test_the_provider_keeps_the_dashboards_read_only_in_one_folder() -> None:
    # Compared line by line: the dev tools are pytest and ruff only, with no YAML parser.
    text = PROVIDER.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    assert lines == [
        "apiVersion: 1",
        "providers:",
        "  - name: govrag",
        "    folder: GovRAG",
        "    type: file",
        "    disableDeletion: true",
        "    allowUiUpdates: false",
        "    options:",
        "      path: /otel-lgtm/govrag-dashboards",
    ]


# Fable verifier of Phase 3, minor 2: processes of the test profile are labelled "test", and the
# two application dashboards show one environment, "development" unless the reader picks another.
APPLICATION = ("rag-logs", "rag-telemetry")
ENVIRONMENT = {
    "prometheus": 'deployment_environment_name=~"$environment"',
    "loki": 'deployment_environment_name=~"$environment"',
    "tempo": 'resource.deployment.environment.name=~"$environment"',
}


@pytest.mark.parametrize("uid", APPLICATION)
def test_an_application_dashboard_shows_the_development_environment_by_default(uid: str) -> None:
    variables = {item["name"]: item for item in load(uid)["templating"]["list"]}
    environment = variables["environment"]
    assert environment["type"] == "custom"
    assert [option["value"] for option in environment["options"]] == ["development", "test"]
    assert environment["current"]["value"] == "development"
    assert (environment["includeAll"], environment["allValue"]) == (True, ".+")


@pytest.mark.parametrize("uid", APPLICATION)
def test_every_selector_of_an_application_dashboard_filters_the_environment(uid: str) -> None:
    for panel, target, text in queries(load(uid)):
        kind = target["datasource"]["uid"]
        selectors = text.count(NAMESPACE[kind])
        assert selectors > 0, panel["title"]
        assert text.count(ENVIRONMENT[kind]) == selectors, panel["title"]
