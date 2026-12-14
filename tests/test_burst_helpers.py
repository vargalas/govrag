"""The burst's refusal probe and its narrowing to its own servers, in the default suite (D5-22).

The burst itself (tests/services/test_observability.py) signs in to Grafana and runs once, at the
phase gate, with the API stopped. Here its helpers run against small servers on 127.0.0.1, and
the burst's file is read with ``ast``, never imported or run.
"""

from __future__ import annotations

import ast
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse

from burst_helpers import (
    API_SERVICE,
    DEFAULT_VIEW_HINT,
    INSTANCE_LABEL,
    PROBE_TIMEOUT_S,
    api_answering,
    api_port,
    own_instances,
    refusal,
)
from govrag.dummy import create_app as create_stand_in
from govrag.net import serve_in_thread
from test_dashboards import UIDS, load, queries

BURST = Path(__file__).resolve().parent / "services" / "test_observability.py"
NAMESPACE = 'service_namespace="govrag"'
RATE_INTERVAL = "$__rate_interval"
LOOK_BACK = [
    pytest.param(text, id=f"{uid}-{panel['id']}")
    for uid in UIDS
    for panel, _target, text in queries(load(uid))
    if RATE_INTERVAL in text
]


# --- the API's port ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("environ", "port"),
    [({}, 8000), ({"GOVRAG_API_PORT": "8123"}, 8123), ({"GOVRAG_API_PORT": ""}, 8000)],
    ids=["unset", "set", "empty"],
)
def test_api_port_reads_the_setting_or_the_default(environ: dict[str, str], port: int) -> None:
    assert api_port(environ) == port


@pytest.mark.parametrize("value", ["api", "0", "65536", "-1", "80 80"])
def test_api_port_refuses_what_is_not_a_port(value: str) -> None:
    with pytest.raises(ValueError):
        api_port({"GOVRAG_API_PORT": value})


# --- the refusal probe ---------------------------------------------------------------------------


def _health(status: int, body: object, *, text: bool = False) -> FastAPI:
    """An app whose /health answers ``body`` with ``status``, as JSON or as text."""
    app = FastAPI()

    @app.get("/health")
    async def health() -> object:
        if text:
            return PlainTextResponse(str(body), status_code=status)
        return JSONResponse(body, status_code=status)

    return app


@contextmanager
def _served(app: FastAPI) -> Iterator[int]:
    with serve_in_thread(app) as url:
        yield int(url.rsplit(":", 1)[1])


def test_a_govrag_api_on_the_port_is_seen() -> None:
    # The reply plan 05-06 gives the API's /health.
    with _served(_health(200, {"status": "ok", "service": API_SERVICE})) as port:
        assert api_answering(port) is True


OTHER_PROGRAMS: dict[str, Callable[[], FastAPI]] = {
    "the-stand-in": create_stand_in,
    "text": lambda: _health(200, API_SERVICE, text=True),
    "404": FastAPI,
    "an-error-with-the-api-s-body": lambda: _health(503, {"status": "ok", "service": API_SERVICE}),
    "a-json-list": lambda: _health(200, [API_SERVICE]),
}


@pytest.mark.parametrize("make", list(OTHER_PROGRAMS.values()), ids=list(OTHER_PROGRAMS))
def test_another_program_on_the_port_does_not_stop_the_burst(make: Callable[[], FastAPI]) -> None:
    with _served(make()) as port:
        assert api_answering(port) is False


def test_nothing_on_the_port_does_not_stop_the_burst(free_port: Callable[[], int]) -> None:
    assert api_answering(free_port()) is False


def test_a_port_that_never_answers_is_given_up_within_the_bound(silent_port: int) -> None:
    begun = time.monotonic()
    assert api_answering(silent_port) is False
    assert time.monotonic() - begun < PROBE_TIMEOUT_S + 1


def test_the_refusal_names_the_port_and_what_to_do() -> None:
    message = refusal(8000)
    assert "127.0.0.1:8000" in message
    assert "stop the API" in message
    assert "run this file again" in message


# --- the narrowing to the burst's own servers ----------------------------------------------------


@pytest.mark.parametrize("expr", LOOK_BACK)
def test_own_instances_narrows_every_selector_of_a_look_back_query(expr: str) -> None:
    narrowed = own_instances(expr, ["41001", "41002"])
    matcher = f'{INSTANCE_LABEL}=~"41001|41002"'
    assert narrowed.count(matcher) == narrowed.count(f"{NAMESPACE}, {matcher}")
    assert narrowed.count(matcher) == expr.count(NAMESPACE) > 0
    assert narrowed.replace(f", {matcher}", "") == expr


@pytest.mark.parametrize(
    ("expr", "ids"),
    [
        ('sum(rate(x_total{service_name="govrag-api"}[1m]))', ["41001"]),
        (f"sum(rate(x_total{{{NAMESPACE}}}[1m]))", []),
        (f"sum(rate(x_total{{{NAMESPACE}}}[1m]))", ["41001", "4100a"]),
        (f"sum(rate(x_total{{{NAMESPACE}}}[1m]))", [".+"]),
        (f"sum(rate(x_total{{{NAMESPACE}}}[1m]))", [""]),
        (f"sum(rate(x_total{{{NAMESPACE}}}[1m]))", ["٤١٠٠١"]),
    ],
    ids=["no-namespace", "no-ids", "a-letter", "a-pattern", "empty", "other-script-digits"],
)
def test_own_instances_refuses_what_it_cannot_narrow(expr: str, ids: list[str]) -> None:
    # A new panel cannot leave the narrowing without notice.
    with pytest.raises(ValueError):
        own_instances(expr, ids)


def test_own_instances_takes_a_list_of_ids_not_one_string() -> None:
    with pytest.raises(TypeError):
        own_instances(f"x_total{{{NAMESPACE}}}", "41001")


def test_exactly_four_queries_look_back_and_all_are_prometheus() -> None:
    # 03-RECHECK.md, second round: these reach before the burst's window. A fifth, or a Loki one,
    # asks for a decision on how the burst reads it.
    found = [
        (uid, panel["title"], target["datasource"]["uid"])
        for uid in UIDS
        for panel, target, text in queries(load(uid))
        if RATE_INTERVAL in text
    ]
    assert len(found) == 4, found
    assert {kind for _uid, _title, kind in found} == {"prometheus"}


def test_the_default_view_hint_names_both_causes() -> None:
    # 03-RECHECK.md, N5: the default-view check cannot tell the burst's records from others.
    assert "a process of the burst ran outside the test profile" in DEFAULT_VIEW_HINT
    assert "another GovRAG process of the development profile sent telemetry" in DEFAULT_VIEW_HINT


# --- the burst, read and not run -----------------------------------------------------------------


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    (found,) = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    return found


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    """The calls of a plain name (``name(...)``) in ``node``, in source order."""
    found = [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == name
    ]
    return sorted(found, key=lambda call: (call.lineno, call.col_offset))


def test_the_burst_refuses_first_reads_its_own_servers_and_hints() -> None:
    tree = ast.parse(BURST.read_text(encoding="utf-8"))
    burst = _function(tree, "test_a_burst_reaches_every_panel")
    probes, servers = _calls(burst, "api_answering"), _calls(burst, "serving")
    assert probes and servers
    assert probes[0].lineno < servers[0].lineno
    # The probe's failure is the refusal.
    (probe,) = [
        node
        for node in ast.walk(burst)
        if isinstance(node, ast.If) and _calls(node.test, "api_answering")
    ]
    fails = [
        call
        for call in ast.walk(probe)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "pytest.fail"
    ]
    assert fails and _calls(fails[0], "refusal")
    # The look-back panels are read for the burst's own servers.
    assert _calls(_function(tree, "_panel_query"), "own_instances")
    assert _calls(_function(tree, "_answer"), "_panel_query")
    answers = _calls(burst, "_answer")
    assert len(answers) == 3
    assert all("instances" in {keyword.arg for keyword in call.keywords} for call in answers)
    # The second round: one metric export, then the servers are asked again.
    (block,) = [node for node in ast.walk(burst) if isinstance(node, ast.With)]
    triggers = [call for call in _calls(block, "run_govrag") if "'trigger'" in ast.unparse(call)]
    pauses = [
        call
        for call in ast.walk(block)
        if isinstance(call, ast.Call)
        and ast.unparse(call.func) == "time.sleep"
        and "METRIC_INTERVAL_MS" in ast.unparse(call)
    ]
    assert len(triggers) == 2 and len(pauses) == 1
    assert triggers[0].lineno < pauses[0].lineno < triggers[1].lineno
    # The default-view check says what else can make it fail.
    last = max(
        (node for node in ast.walk(burst) if isinstance(node, ast.Assert)),
        key=lambda node: node.lineno,
    )
    assert isinstance(last.msg, ast.Name) and last.msg.id == "DEFAULT_VIEW_HINT"
