"""``govrag ask`` (plan 05-06, Task 1; D5-19, D5-20, D5-21).

Tests 1 to 10: the parser, the plain lines of a run record (``ask_lines``) and the handler. The
records come from ``scripted_runner`` with the replies of ``WALKTHROUGHS``. The handler runs in
this process through ``govrag.cli.main``. tests/conftest.py has emptied the environment, so each
handler test sets the test profile, the stand-in back ends, a made-up PostgreSQL password and the
committed corpus folder, whose records and department table the handler reads. ``AgentRunner`` is
replaced on its own module, from which the handler imports it at call time. No test opens a
connection or calls a model. The command's module is imported inside the tests, so that a missing
command fails each test on its own.
"""

from __future__ import annotations

import ast
import copy
import functools
import json
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agent_helpers import (
    EX1,
    QUESTION_WORD,
    SENTINEL_QUESTION,
    W1_ANSWER,
    WALKTHROUGHS,
    run_walkthrough,
    scripted_runner,
)
from govrag.agent.runner import RunRequest
from govrag.agent.runrecord import RECORD_KEYS
from govrag.llm.calls import ModelUnavailable

ROOT = Path(__file__).resolve().parents[2]
ASK = ROOT / "src" / "govrag" / "commands" / "ask.py"
MADE_UP_PASSWORD = "made-up-password-for-a-test"


@functools.cache
def _walked(name: str) -> dict[str, Any]:
    walk = WALKTHROUGHS[name]
    return run_walkthrough(scripted_runner(walk.replies), walk)


def _record(name: str) -> dict[str, Any]:
    """A copy of the record of the walk-through ``name``, run once with its scripted replies."""
    return copy.deepcopy(_walked(name))


@pytest.fixture
def ask_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings of a handler test, set in this process's environment."""
    values = {
        "GOVRAG_PROFILE": "test",
        "GOVRAG_CHAT_BACKEND": "stand-in",
        "GOVRAG_EMBED_BACKEND": "stand-in",
        "GOVRAG_CORPUS_DIR": str(ROOT / "data" / "corpus"),
        "POSTGRES_PASSWORD": MADE_UP_PASSWORD,
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)


class _FakeRunner:
    """Stands in for ``AgentRunner``: notes how it was built and asked, and gives a record."""

    def __init__(self, made: list[_FakeRunner], record: Any, raises: Exception | None) -> None:
        self._record = record
        self._raises = raises
        self.options: dict[str, Any] = {}
        self.asked: list[tuple[RunRequest, str]] = []
        made.append(self)

    def run(self, request: RunRequest, *, thread_id: str, on_step: Any = None) -> dict[str, Any]:
        self.asked.append((request, thread_id))
        if self._raises is not None:
            raise self._raises
        return copy.deepcopy(self._record)


@pytest.fixture
def fake_runner(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[_FakeRunner]]:
    """``install(record, raises=None)``: the handler's runner gives ``record`` or raises."""
    from govrag.agent import runner as runner_module

    def install(record: Any = None, *, raises: Exception | None = None) -> list[_FakeRunner]:
        made: list[_FakeRunner] = []

        def build(settings: Any, **options: Any) -> _FakeRunner:
            fake = _FakeRunner(made, record, raises)
            fake.options = options
            return fake

        monkeypatch.setattr(runner_module, "AgentRunner", build)
        return made

    return install


def _step_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("  ") and " - " in line]


# --- tests 1 and 2: the parser --------------------------------------------------------------------


def test_1_the_parser_knows_ask_with_its_question_record_and_json(run_govrag: Any) -> None:
    from govrag.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["ask", "What do I need?", "--record", "R-01", "--json"])
    assert (args.question, args.record, args.json) == ("What do I need?", "R-01", True)
    plain = parser.parse_args(["ask", "What do I need?"])
    assert (plain.record, plain.json) == (None, False)
    result = run_govrag(["ask"])
    assert result.returncode == 2
    assert "the following arguments are required: question" in result.stderr


def _module_level_imports(path: Path) -> list[str]:
    """The modules a file imports outside its functions; ``from a import b`` gives ``a`` and
    ``a.b``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    inside = {
        id(node)
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        for node in ast.walk(function)
    }
    names: list[str] = []
    for node in ast.walk(tree):
        if id(node) in inside:
            continue
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names += [module, *(f"{module}.{alias.name}" for alias in node.names)]
    return names


def _names_any_of(name: str, modules: tuple[str, ...]) -> bool:
    return any(name == module or name.startswith(f"{module}.") for module in modules)


def test_2_building_the_parser_loads_no_langgraph_and_ask_imports_it_in_its_handler(
    base_env: dict[str, str],
) -> None:
    probe = (
        "import sys\n"
        "from govrag.cli import build_parser\n"
        "build_parser()\n"
        "print(sorted(name for name in sys.modules if name.split('.')[0] == 'langgraph'))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], env=base_env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "[]\n"
    imported = _module_level_imports(ASK)
    assert "govrag.cli" in imported
    banned = ("langgraph", "govrag.agent.graph", "govrag.agent.runner")
    assert [name for name in imported if _names_any_of(name, banned)] == []


# --- tests 3 to 5: the plain lines of a record ----------------------------------------------------


def test_3_ask_lines_for_w1_give_the_route_steps_answer_citations_and_attribution() -> None:
    from govrag.commands.ask import ask_lines

    record = _record("W1")
    # Durations set by hand, so that the whole milliseconds are known: rounded to the nearest.
    for step, duration in zip(record["steps"], (0.018, 12.4, 1503.6, 0.6, 7.0), strict=True):
        step["duration_ms"] = duration
    assert record["attribution"]
    lines = ask_lines(record)
    assert lines == [
        "route: simple",
        "steps:",
        "  1. validate - ok (0 ms)",
        "  2. analyse_intent - ok (12 ms)",
        "  3. rag t1 - ok (1504 ms)",
        "  4. verify t1 - ok (1 ms)",
        "  5. synthesise - ok (7 ms)",
        "outcome: answered",
        "",
        W1_ANSWER,
        "",
        "citations:",
        "  [1] p02 | Made-up title of p02 | https://www.gov.uk/made-up-p02",
        "",
        record["attribution"],
    ]
    assert len(_step_lines(lines)) == 5


def test_4_ask_lines_name_a_tool_and_its_task_and_an_invalid_request_has_no_citations() -> None:
    from govrag.commands.ask import ask_lines

    w4 = ask_lines(_record("W4"))
    start = w4.index("citations:")
    assert w4[start + 1 : start + 3] == [
        "  [T1] lookup_department | t1",
        "  [1] p01 | Made-up title of p01 | https://www.gov.uk/made-up-p01",
    ]
    w0 = _record("W0")
    assert w0["answer"] == "The question is empty."
    ms = round(w0["steps"][0]["duration_ms"])
    lines = ask_lines(w0)
    assert lines == [
        "route: invalid",
        "steps:",
        f"  1. validate - refused ({ms} ms)",
        "outcome: invalid_request",
        "",
        "The question is empty.",
    ]
    assert "citations:" not in lines


def test_5_an_unavailable_model_ends_the_lines_with_the_error_and_no_answer() -> None:
    from govrag.commands.ask import ask_lines

    runner = scripted_runner([ModelUnavailable("StandInError")])
    record = runner.run(RunRequest(EX1), thread_id=uuid.uuid4().hex)
    assert record["outcome"] == "model_unavailable"
    assert record["route"] is None  # the run failed before a route was decided
    lines = ask_lines(record)
    assert lines[0] == "route: -"
    assert [line.split(" (")[0] for line in _step_lines(lines)] == [
        "  1. validate - ok",
        "  2. analyse_intent - failed",
    ]
    assert lines[-2:] == ["outcome: model_unavailable", "error: StandInError in analyse_intent"]
    assert "" not in lines  # nothing follows the error line: no empty line and no answer


# --- tests 6 to 10: the handler -------------------------------------------------------------------


def test_6_the_handler_prints_the_lines_or_the_record_as_json_and_nothing_after_them(
    ask_env: None, fake_runner: Callable[..., list[_FakeRunner]], capsys: Any
) -> None:
    from govrag.cli import main
    from govrag.commands.ask import ask_lines

    made = fake_runner(_record("W1"))
    assert main(["ask", EX1]) == 0
    assert capsys.readouterr().out.splitlines() == ask_lines(_record("W1"))
    (runner,) = made
    ((request, thread_id),) = runner.asked
    assert (request.question, request.session_id, request.record_id) == (EX1, None, None)
    assert thread_id
    assert {"telemetry", "checkpointer", "records", "table"} <= set(runner.options)

    assert main(["ask", EX1, "--record", "R-01", "--json"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert list(json.loads(lines[0])) == list(RECORD_KEYS)
    assert made[1].asked[0][0].record_id == "R-01"
    assert made[1].asked[0][1] != thread_id  # each command runs on a new thread


@pytest.mark.parametrize(
    ("outcome", "code"),
    [
        ("model_unavailable", 1),
        ("backend_unavailable", 1),
        ("invalid_request", 0),
        ("not_enough_evidence", 0),
        ("answer_failed", 0),
        ("partly_answered", 0),
    ],
)
def test_7_the_return_value_is_1_only_for_an_unavailable_model_or_back_end(
    ask_env: None,
    fake_runner: Callable[..., list[_FakeRunner]],
    capsys: Any,
    outcome: str,
    code: int,
) -> None:
    from govrag.cli import main
    from govrag.commands.ask import ask_lines

    record = _record("W1")
    record["outcome"] = outcome
    if code == 1:
        record["errors"] = [{"node": "rag", "error_type": "OperationalError"}]
        record["answer"] = ""
    fake_runner(record)
    assert main(["ask", EX1]) == code
    lines = capsys.readouterr().out.splitlines()
    assert f"outcome: {outcome}" in lines
    assert lines == ask_lines(record)  # the record's lines and nothing after them


def test_8_a_still_encrypted_key_or_unreadable_data_is_one_error_line_before_any_run(
    ask_env: None,
    fake_runner: Callable[..., list[_FakeRunner]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: Any,
) -> None:
    from govrag.cli import main

    made = fake_runner(_record("W1"))
    # A key is optional, but one that is still encrypted is no key the server can be sent.
    for name in ("GOVRAG_CHAT_API_KEY", "GOVRAG_EMBED_API_KEY"):
        monkeypatch.setenv(name, "encrypted:made-up-value")
        assert main(["ask", EX1]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err.startswith(f"error: {name} is still encrypted")
        assert len(captured.err.splitlines()) == 1
        assert "made-up-value" not in captured.err
        monkeypatch.delenv(name)

    corpus = tmp_path / "data" / "corpus"
    corpus.mkdir(parents=True)
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", str(corpus))
    assert main(["ask", EX1]) == 1  # no records folder: RecordError
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: the records folder ")
    assert len(captured.err.splitlines()) == 1

    shutil.copytree(ROOT / "data" / "records", tmp_path / "data" / "records")
    assert main(["ask", EX1]) == 1  # no department table: DepartmentTableError
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: there is no department table at ")
    assert len(captured.err.splitlines()) == 1
    assert made == []  # no runner was built, so nothing ran


def _calls_of(tree: ast.AST, name: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == name)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == name)
        )
    ]


def _in_a_finally(tree: ast.AST, call: ast.Call) -> bool:
    return any(
        node is call
        for block in ast.walk(tree)
        if isinstance(block, ast.Try | ast.TryStar)
        for statement in block.finalbody
        for node in ast.walk(statement)
    )


def test_9_the_hand_over_comes_after_the_output_and_the_shutdown_also_after_a_failure(
    ask_env: None,
    fake_runner: Callable[..., list[_FakeRunner]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    import govrag.commands.ask as ask
    from govrag import telemetry
    from govrag.cli import main

    events: list[object] = []
    real_start = telemetry.start

    def start(part: str, settings: Any, *, metrics: bool, instance: str | None = None) -> Any:
        started = real_start(part, settings, metrics=metrics, instance=instance)
        shutdown = started.shutdown

        def noted() -> None:
            events.append("shutdown")
            shutdown()

        started.shutdown = noted
        return started

    monkeypatch.setattr(telemetry, "start", start)
    monkeypatch.setattr(
        ask, "hand_over_traces", lambda: events.append(("hand_over", capsys.readouterr().out))
    )
    fake_runner(raises=RuntimeError("made-up defect"))
    with pytest.raises(RuntimeError, match="made-up defect"):
        main(["ask", EX1])
    assert events == ["shutdown", ("hand_over", "")]

    events.clear()
    fake_runner(_record("W1"))
    assert main(["ask", EX1]) == 0
    assert events[0] == "shutdown"
    assert events[1][0] == "hand_over"
    assert events[1][1].splitlines() == ask.ask_lines(_record("W1"))
    assert len(events) == 2

    tree = ast.parse(ASK.read_text(encoding="utf-8"))
    calls = _calls_of(tree, "hand_over_traces")
    assert len(calls) == 1
    assert _in_a_finally(tree, calls[0])


def test_10_neither_the_output_nor_the_telemetry_holds_the_question(
    ask_env: None, monkeypatch: pytest.MonkeyPatch, capsys: Any, otel_memory: Any
) -> None:
    from govrag import telemetry
    from govrag.agent import runner as runner_module
    from govrag.cli import main

    def build(settings: Any, **options: Any) -> Any:
        # A real run with scripted replies over the helper's corpus: the question passes every
        # node, and the run's own telemetry is the in-memory one.
        return scripted_runner(
            WALKTHROUGHS["W1"].replies,
            settings=settings,
            telemetry=options["telemetry"],
            checkpointer=options["checkpointer"],
        )

    monkeypatch.setattr(runner_module, "AgentRunner", build)
    monkeypatch.setattr(telemetry, "start", lambda *args, **kwargs: otel_memory.telemetry)
    assert main(["ask", SENTINEL_QUESTION]) == 0
    captured = capsys.readouterr()
    assert "outcome: answered" in captured.out.splitlines()
    assert QUESTION_WORD not in captured.out + captured.err
    assert QUESTION_WORD not in otel_memory.exported_text()
    spans = otel_memory.finished_spans()
    (command,) = [span for span in spans if span.name == "command"]
    assert command.attributes["command"] == "ask"
    (run,) = [span for span in spans if span.name == "agent.run"]
    assert run.parent.span_id == command.context.span_id
    finished = [log for log in otel_memory.finished_logs() if log.body == "command.finished"]
    assert [(log.attributes["command"], log.attributes["outcome"]) for log in finished] == [
        ("ask", "ok")
    ]
