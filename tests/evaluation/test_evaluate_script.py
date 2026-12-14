"""scripts/evaluate.py against GovRAG's real API app over a stub workflow (PwC items 10 and 11).

The app is ``govrag.api.create_app``, served on 127.0.0.1 in a thread, over a runner that answers
with the records of ``eval_records.py``. No model is called and nothing leaves the machine.
"""

from __future__ import annotations

import importlib.util
import json
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from eval_records import record_w0, record_w1

from govrag.agent.runner import RunRequest
from govrag.agent.sessions import SessionTable
from govrag.agent.state import is_session_id
from govrag.api import CHECKS, create_app
from govrag.config import Settings
from govrag.guard import STAND_IN_MODEL
from govrag.net import serve_in_thread

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "evaluate.py"
QUESTIONS = json.loads((ROOT / "data/evaluation/questions.json").read_text(encoding="utf-8"))
QUESTIONS = QUESTIONS["questions"]
QUERIES = json.loads((ROOT / "data/evaluation/load-queries.json").read_text(encoding="utf-8"))
# Put together here, so that a search of the files for the plain words finds none.
HOME_PATH = "/" + "Users" + "/"
ADDRESS = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
LOOPBACK = "127.0.0.1"


@pytest.fixture(scope="module")
def evaluate() -> ModuleType:
    """scripts/evaluate.py, loaded from its path: scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location("evaluate_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Checkpointer:
    def delete_thread(self, thread_id: str) -> None:
        return None


class StubRunner:
    """The workflow, stubbed: W1's record for every request, W0's for the unknown record R-99.

    The ``fail_call``-th request gets a record that a model failed to answer, the ``raise_call``-th
    ends in the API's plain 500 with no record. The synthesise step
    takes 5 s in every record, so it is the slowest step by far.
    """

    def __init__(
        self,
        *,
        fail_call: int | None = None,
        raise_call: int | None = None,
        stand_in: bool = False,
        pause: float = 0.0,
    ) -> None:
        self.checkpointer = Checkpointer()
        self.requests: list[RunRequest] = []
        self.peak = 0
        self._active = 0
        self._lock = threading.Lock()
        self._fail_call = fail_call
        self._raise_call = raise_call
        self._stand_in = stand_in
        self._pause = pause

    def run(self, request: RunRequest, *, thread_id: str, on_step: Any = None) -> dict[str, Any]:
        with self._lock:
            self.requests.append(request)
            number = len(self.requests)
            self._active += 1
            self.peak = max(self.peak, self._active)
        try:
            time.sleep(self._pause)
            if number == self._raise_call:
                raise RuntimeError("a defect of the stub workflow")  # the API answers 500
            record = record_w0() if request.record_id == "R-99" else record_w1()
            for step in record["steps"]:
                if step["node"] == "synthesise":
                    step["duration_ms"] = 5000.0
            if self._stand_in:
                record["calls"][0]["model"] = STAND_IN_MODEL
            if number == self._fail_call:
                record.update(outcome="model_unavailable", answer="", errors=[])
            return {**record, "session_id": request.session_id}
        finally:
            with self._lock:
                self._active -= 1


@contextmanager
def stub_api(runner: StubRunner) -> Iterator[str]:
    app = create_app(
        Settings(profile="test"),
        runner=runner,  # type: ignore[arg-type]
        sessions=SessionTable(runner.checkpointer),
        records={},
        ready=lambda: dict.fromkeys(CHECKS, "ok"),
    )
    with serve_in_thread(app) as url:
        assert url.startswith(f"http://{LOOPBACK}:")
        yield url


def assert_clean(folder: Path) -> None:
    """No file of the folder holds a home path or an address other than the loopback."""
    files = list(folder.iterdir())
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert HOME_PATH not in text and str(Path.home()) not in text, path.name
        assert not ADDRESS.findall(text.replace(LOOPBACK, "")), path.name


def test_functional_sends_each_question_once_judges_it_and_writes_the_evidence(
    evaluate: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(ROOT)
    runner = StubRunner()
    with stub_api(runner) as url:
        assert evaluate.main(["functional", "--api", url, "--out", str(tmp_path)]) == 0
    printed = capsys.readouterr().out

    # each question once, in the file's order, with its record; a fresh session per question,
    # and the one session of the set (a question and its follow-up) shared
    assert [r.question for r in runner.requests] == [q["question"] for q in QUESTIONS]
    assert [r.record_id for r in runner.requests] == [q["record_id"] for q in QUESTIONS]
    sessions = [r.session_id for r in runner.requests]
    assert all(is_session_id(session) for session in sessions)
    assert len(set(sessions)) == len(QUESTIONS) - 1
    pair = [s for q, s in zip(QUESTIONS, sessions, strict=True) if q["session"]]
    assert len(pair) == 2 and pair[0] == pair[1]

    saved = json.loads((tmp_path / "functional.json").read_text(encoding="utf-8"))
    results = saved["questions"]
    assert [r["id"] for r in results] == [q["id"] for q in QUESTIONS]
    first = results[0]
    assert first["route"] == "simple" and first["seconds"] > 0
    assert set(first["checks"]) == {"answer", "sources", "route", "tool"}
    assert "zzanswertext" in first["answer"]
    assert first["cited"] == [{"marker": "[1]", "source_id": "p02"}]
    cost = 14 * record_w1()["cost_usd"]  # W0 (E15) reports none
    assert saved["summary"]["questions"] == 15 and saved["summary"]["errors"] == 0
    assert saved["summary"]["cost"]["cost_usd"] == pytest.approx(cost)
    assert f"cost: ${cost:.4f} for the 15 runs" in printed
    assert "E01 1/15 answered" in printed and "E15 15/15 invalid_request" in printed

    summary = saved["summary"]
    report = (tmp_path / "functional.md").read_text(encoding="utf-8")
    assert f"Passed by the functions alone: {summary['passed_function']} of 15" in report
    assert "| E01 | one_fact | simple |" in report
    assert "- E01 K3: each time range is tied to the right days" in report

    # the facts a reading must settle are in marks.json, with a null mark, for the session to fill
    template = json.loads((tmp_path / "marks.json").read_text(encoding="utf-8"))
    assert ("E01", "K3") in {(m["id"], m["fact"]) for m in template["marks"]}
    assert all(m["mark"] is None for m in template["marks"])
    for mark in template["marks"]:
        mark["mark"], mark["why"] = "met", "read in the test"
    (tmp_path / "marks.json").write_text(json.dumps(template), encoding="utf-8")
    assert evaluate.main(["functional", "--rejudge", "--out", str(tmp_path)]) == 0
    again = json.loads((tmp_path / "functional.json").read_text(encoding="utf-8"))
    facts = [fact for r in again["questions"] for fact in r["facts"]]
    assert facts and not [f for f in facts if f["result"] == "to_read"]
    assert any(f["result"] == "met_by_reading" for f in facts)
    assert "None: every fact is settled." in (tmp_path / "functional.md").read_text("utf-8")
    assert len(runner.requests) == 15  # --rejudge sent nothing
    assert_clean(tmp_path)


def test_load_sends_the_warmup_first_then_the_queries_through_four_workers(
    evaluate: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(ROOT)
    runner = StubRunner(fail_call=9, pause=0.05)  # one of the first queries after the warm-up
    with stub_api(runner) as url:
        code = evaluate.main(["load", "--api", url, "--concurrency", "4", "--out", str(tmp_path)])
    printed = capsys.readouterr().out
    assert code == 0

    texts = [r.question for r in runner.requests]
    assert texts[:5] == [q["query"] for q in QUERIES["warmup"]]
    assert sorted(texts[5:]) == sorted(q["query"] for q in QUERIES["queries"])
    assert 2 <= runner.peak <= 4
    sessions = [r.session_id for r in runner.requests]
    assert len(set(sessions)) == 55 and all(is_session_id(session) for session in sessions)

    data = json.loads((tmp_path / "load.json").read_text(encoding="utf-8"))
    assert (data["queries"], data["completed"], data["errors"]) == (50, 49, 1)
    assert data["errors_by_kind"] == {"model_unavailable": 1}
    assert len(data["warmup"]) == 5 and data["warmup_cost"]["calls"] == 15
    assert [r["id"] for r in data["results"]] == [q["id"] for q in QUERIES["queries"]]
    latency = data["latency"]
    assert latency["n"] == 49 and latency["p50_s"] <= latency["p95_s"] <= latency["max_s"]
    assert latency["mean_s"] > 0 and data["throughput"]["per_minute"] > 0

    # the time per step, from the records' own steps, largest share first
    rows = data["steps"]["rows"]
    shares = [row["share"] for row in rows]
    assert shares == sorted(shares, reverse=True) and abs(sum(shares) - 1) < 1e-9
    assert rows[0]["step"] == "synthesise" == data["steps"]["bottleneck"]["step"]
    report = (tmp_path / "load.md").read_text(encoding="utf-8")
    assert "The bottleneck is `synthesise`" in report and "| synthesise |" in report
    assert "| 50 | 49 | 1 |" in report
    assert re.search(r"cost: \$0\.\d{4} for the 50 queries \(\d+ model calls", printed)
    assert "load: 50 queries, 49 completed, 1 errors" in printed
    assert_clean(tmp_path)


def test_only_the_loopback_address_is_used_and_the_script_names_no_other(
    evaluate: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(ROOT)
    for refused in (
        "http://localhost:8000",
        "http://example.invalid:8000",
        "https://127.0.0.1:8000",
        "http://127.0.0.1",
        "http://user@127.0.0.1:8000",
        "http://127.0.0.1:8000/v1/runs",
    ):
        with pytest.raises(evaluate.UsageError):
            evaluate.api_url(refused)
    assert evaluate.api_url("http://127.0.0.1:8123/") == "http://127.0.0.1:8123"

    # a refused address sends nothing and writes nothing (the stub is up, and sees no request)
    runner = StubRunner()
    with stub_api(runner):
        for command, address in (
            ("load", "http://localhost:8000"),
            ("functional", "http://example.invalid"),
        ):
            argv = [command, "--api", address, "--out", str(tmp_path)]
            assert evaluate.main(argv) == 2
    assert runner.requests == [] and list(tmp_path.iterdir()) == []
    assert "error: the API must be given as http://127.0.0.1:<port>" in capsys.readouterr().err

    source = SCRIPT.read_text(encoding="utf-8")
    assert not ADDRESS.findall(source.replace(LOOPBACK, "")) and HOME_PATH not in source


def test_a_request_that_gets_no_record_is_an_error_line_and_the_run_goes_on(
    evaluate: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(ROOT)
    runner = StubRunner(raise_call=3)
    with stub_api(runner) as url:
        assert evaluate.main(["functional", "--api", url, "--out", str(tmp_path)]) == 0
    printed = capsys.readouterr().out

    assert len(runner.requests) == 15
    saved = json.loads((tmp_path / "functional.json").read_text(encoding="utf-8"))
    failed = saved["questions"][2]
    assert failed["id"] == "E03" and failed["error"] == "http_500"
    assert failed["answer"] is None and failed["facts"] == []
    assert failed["passed"] is False and failed["passed_function"] is False
    assert all(failed["checks"][name]["passed"] is False for name in ("answer", "route"))
    assert (saved["summary"]["completed"], saved["summary"]["errors"]) == (14, 1)
    assert "E03 3/15 error http_500" in printed
    assert "| E03 | one_fact | - | error http_500 |" in (tmp_path / "functional.md").read_text(
        "utf-8"
    )


def test_the_output_of_a_stand_in_model_is_never_written_as_a_result(
    evaluate: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(ROOT)
    with stub_api(StubRunner(stand_in=True)) as url:
        assert evaluate.main(["functional", "--api", url, "--out", str(tmp_path)]) == 1
        assert evaluate.main(["load", "--api", url, "--out", str(tmp_path)]) == 1
    assert "stand-in marker" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_a_chat_model_that_names_no_provider_is_listed_without_one(evaluate: ModuleType) -> None:
    # A local server (LM Studio) reports no provider: the results must not say "via `None`".
    replied = {
        "chat": [{"model": "local-model", "provider": None, "calls": 3}],
        "embeddings": [],
        "embedding_providers": [],
    }
    assert evaluate.replied_lines(replied) == [
        "- Chat model that replied: `local-model` (3 calls)."
    ]
    replied["chat"][0]["provider"] = "DeepInfra"
    assert evaluate.replied_lines(replied) == [
        "- Chat model that replied: `local-model` via `DeepInfra` (3 calls)."
    ]
