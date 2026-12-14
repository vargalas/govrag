"""The API carries the mock doctoral runtime's incidents (plan 06-04; D6-10).

Default suite. The app is built as ``tests/agent/test_api.py`` builds it, over ``scripted_runner``
with a reporter and the real mock in a thread. The last test starts ``govrag api serve`` itself,
in the test profile with no model and no database reached, and a mock of its own.

``POST /v1/runs/stream`` sends one ``simulated`` event right after the step that was reported;
``POST /v1/runs`` has no stream, and its record holds the incidents.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from agent_helpers import (
    EX1,
    WALKTHROUGHS,
    agent_data,
    reporting,
    scripted_runner,
    settings_for_tests,
)
from govrag.agent.sessions import SessionTable
from govrag.api import create_app
from govrag.doctoral import StepReporter, incident_for
from otel_helpers import serving

STEPS_OF_W1 = ["validate", "analyse_intent", "rag", "verify", "synthesise"]
MADE_UP_PASSWORD = "made-up-password-for-a-test"


def _client(reporter: StepReporter | None) -> TestClient:
    runner = scripted_runner(WALKTHROUGHS["W1"].replies, reporter=reporter)
    records, _ = agent_data()
    app = create_app(
        settings_for_tests(),
        runner=runner,
        sessions=SessionTable(runner.checkpointer),
        records=records,
    )
    return TestClient(app)


def _events(text: str) -> list[tuple[str, Any]]:
    """The stream's blocks in order: ``(<event>, <parsed data>)``; a comment is ``comment``."""
    found: list[tuple[str, Any]] = []
    for block in filter(None, text.split("\n\n")):
        lines = block.split("\n")
        if all(line.startswith(":") for line in lines):
            found.append(("comment", block))
            continue
        fields = dict(line.split(": ", 1) for line in lines)
        found.append((fields["event"], json.loads(fields["data"])))
    return found


def test_the_stream_sends_each_incident_right_after_its_step() -> None:
    with reporting() as (reporter, _):
        response = _client(reporter).post("/v1/runs/stream", json={"question": EX1})
    assert response.status_code == 200
    found = [(kind, data) for kind, data in _events(response.text) if kind != "comment"]
    assert [kind for kind, _ in found] == [
        "step",
        "step",
        "simulated",
        "step",
        "simulated",
        "step",
        "step",
        "simulated",
        "result",
    ]
    record = found[-1][1]
    run_id = record["run_id"]
    kinds = ("route", "retrieve", "generate")
    assert [data for kind, data in found if kind == "simulated"] == [
        incident_for(run_id, step) for step in kinds
    ]
    assert record["simulated_events"] == [incident_for(run_id, step) for step in kinds]
    assert record["simulated_runtime"] == "reported"
    # Each incident is the one of the step before it.
    for n, (kind, data) in enumerate(found):
        if kind == "simulated":
            assert (
                found[n - 1][1]["node"]
                == {
                    "route": "analyse_intent",
                    "retrieve": "rag",
                    "generate": "synthesise",
                }[data["step"]]
            )


def test_without_a_reporter_the_stream_keeps_its_five_steps_and_one_result() -> None:
    response = _client(None).post("/v1/runs/stream", json={"question": EX1})
    found = [(kind, data) for kind, data in _events(response.text) if kind != "comment"]
    assert [kind for kind, _ in found] == ["step"] * 5 + ["result"]
    assert [data["node"] for _, data in found[:5]] == STEPS_OF_W1
    assert (found[-1][1]["simulated_events"], found[-1][1]["simulated_runtime"]) == ([], "off")
    assert "event: simulated" not in response.text


def test_a_run_without_a_stream_holds_the_incidents_in_its_record() -> None:
    with reporting() as (reporter, mock):
        response = _client(reporter).post("/v1/runs", json={"question": EX1})
    assert response.status_code == 200
    record = response.json()
    assert [event["step"] for event in record["simulated_events"]] == [
        "route",
        "retrieve",
        "generate",
    ]
    assert record["simulated_runtime"] == "reported"
    assert mock.reports == 3


def test_a_runtime_that_is_down_leaves_the_stream_and_the_answer_as_they_are(
    free_port: Callable[[], int],
) -> None:
    reporter = StepReporter(free_port())  # nothing listens there
    try:
        response = _client(reporter).post("/v1/runs/stream", json={"question": EX1})
    finally:
        reporter.close()
    assert response.status_code == 200
    found = [(kind, data) for kind, data in _events(response.text) if kind != "comment"]
    assert [kind for kind, _ in found] == ["step"] * 5 + ["result"]
    record = found[-1][1]
    assert record["outcome"] == WALKTHROUGHS["W1"].outcome
    assert (record["simulated_events"], record["simulated_runtime"]) == ([], "unreachable")


def test_govrag_api_serve_reports_to_the_mock_only_when_the_setting_is_on(
    govrag_bin: Path, base_env: dict[str, str], free_port: Callable[[], int]
) -> None:
    from agent_helpers import CountingMock
    from govrag.net import serve_in_thread

    def api_with(reports: str | None, mock_port: int) -> tuple[list[str], dict[str, Any]]:
        """The output lines and the record of an invalid request of a started API."""
        env = {
            **base_env,
            "GOVRAG_PROFILE": "test",
            "GOVRAG_CHAT_BACKEND": "stand-in",
            "GOVRAG_EMBED_BACKEND": "stand-in",
            "POSTGRES_PASSWORD": MADE_UP_PASSWORD,
            "GOVRAG_DOCTORAL_MOCK_PORT": str(mock_port),
        }
        if reports is not None:
            env["GOVRAG_DOCTORAL_MOCK_REPORTS"] = reports
        port = free_port()
        with serving(govrag_bin, ["api", "serve", "--port", str(port)], env, port) as process:
            reply = httpx.post(
                f"http://127.0.0.1:{port}/v1/runs",
                json={"question": "   "},
                timeout=30,
                trust_env=False,
            )
            assert reply.status_code == 200
        return process.stdout.read().splitlines(), reply.json()

    with serve_in_thread(CountingMock()) as url:
        mock_port = int(url.rsplit(":", 1)[1])
        lines, record = api_with("on", mock_port)
        assert lines[0].startswith("GovRAG API on http://127.0.0.1:")
        assert lines[1] == (
            f"Reports each run's steps to the mock doctoral runtime on http://127.0.0.1:{mock_port}"
            " (simulated incidents only)"
        )
        # An invalid request ends in validate: nothing to report, and nothing failed.
        assert record["outcome"] == "invalid_request"
        assert (record["simulated_events"], record["simulated_runtime"]) == ([], "reported")
        # The default is off: no reporter, no line about it, and the record says so.
        lines, record = api_with(None, mock_port)
        assert not [line for line in lines if "mock doctoral runtime" in line]
        assert record["simulated_runtime"] == "off"
