"""The locked Python project and the ``govrag`` command (plan 02-01, Task 1).

The hand-over of the traces, the early exit of ``main`` and its error line for the guard's
unreadable payload are tested here too (plan 05-08).
"""

from __future__ import annotations

import ast
import importlib.metadata
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
APPROVED = {
    "langchain-openai",
    "openai",
    "langsmith",
    "psycopg",
    "pgvector",
    "pydantic-settings",
    "fastapi",
    "uvicorn",
    "httpx",
    # Phase 3, approved by the owner on 2026-12-12 ("Yes, download them"); requests was already
    # locked and is now imported directly (telemetry's proxy-free session).
    "opentelemetry-sdk",
    "opentelemetry-exporter-otlp-proto-http",
    "requests",
    # Phase 4, approved by the owner on 2026-12-12 (D4-01): langgraph 1.3.3 and the four packages
    # it brings, pinned below.
    "langgraph",
    # Phase 6, approved by the owner on 2026-12-13 ("Yes, download it", D6-02): streamlit 1.68.0
    # and the 18 packages it brings, pinned below.
    "streamlit",
}
# The five packages of that approval, at the approved versions (D4-01).
LANGGRAPH_LOCKED = {
    "langgraph": "1.3.3",
    "langgraph-checkpoint": "4.3.2",
    "langgraph-prebuilt": "1.1.3",
    "langgraph-sdk": "0.4.17",
    "ormsgpack": "1.13.1",
}
# The 19 packages of the approval of D6-02, at the approved versions. watchdog is locked for other
# platforms only: Streamlit needs it everywhere but on macOS.
STREAMLIT_LOCKED = {
    "altair": "6.4.0",
    "attrs": "26.1.0",
    "itsdangerous": "2.2.0",
    "jinja2": "3.1.6",
    "jsonschema": "4.26.0",
    "jsonschema-specifications": "2025.9.1",
    "markupsafe": "3.0.4",
    "narwhals": "2.31.0",
    "numpy": "2.5.5",
    "pandas": "3.1.2",
    "pillow": "13.0.0",
    "pyarrow": "26.0.1",
    "pydeck": "0.9.4",
    "python-dateutil": "4.0.0",
    "python-multipart": "0.0.34",
    "referencing": "0.37.0",
    "rpds-py": "2026.9.1",
    "streamlit": "1.68.0",
    "watchdog": "7.1.1",
}
GOVRAG = Path(sys.executable).with_name("govrag")


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _name(requirement: str) -> str:
    return re.match(r"[A-Za-z0-9_.-]+", requirement).group(0).lower()


def test_interpreter_policy_prefers_the_system_python_and_fetches_one_only_if_missing() -> None:
    project = _pyproject()
    assert project["tool"]["uv"]["python-downloads"] == "automatic"
    assert project["tool"]["uv"]["python-preference"] == "system"
    assert project["project"]["requires-python"] == ">=3.12,<3.13"
    assert project["build-system"]["build-backend"] == "uv_build"
    assert not (ROOT / ".python-version").exists()


def test_direct_dependencies_are_the_approved_list() -> None:
    project = _pyproject()
    assert "langgraph" in APPROVED
    assert {_name(r) for r in project["project"]["dependencies"]} == APPROVED
    # The range the approved lock was made from (D6-02).
    streamlit = [r for r in project["project"]["dependencies"] if _name(r) == "streamlit"]
    assert streamlit == ["streamlit>=1.68.0,<1.69"]
    dev = {_name(r) for r in project["dependency-groups"]["dev"]}
    assert dev == {"pytest", "pytest-playwright", "ruff"}


def test_lock_pins_the_direct_dependencies_and_nothing_of_later_phases() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = {package["name"]: package.get("version") for package in lock["package"]}
    assert APPROVED <= set(versions)
    assert {name: versions.get(name) for name in LANGGRAPH_LOCKED} == LANGGRAPH_LOCKED
    assert {name: versions.get(name) for name in STREAMLIT_LOCKED} == STREAMLIT_LOCKED
    # 72 packages before the approval of D6-02 and 91 after it; pytest-playwright of the end-to-end
    # tests (development group only) brought 5 more: itself, playwright, greenlet, python-slugify
    # and text-unidecode. Nothing else was resolved.
    assert len(lock["package"]) == 96


def test_the_installed_streamlit_is_the_locked_one() -> None:
    # Read from the installed metadata: no Streamlit is imported.
    assert importlib.metadata.version("streamlit") == "1.68.0"


def test_runs_on_python_3_12() -> None:
    assert sys.version_info[:2] == (3, 12)


def test_version_option_prints_the_version() -> None:
    result = subprocess.run([str(GOVRAG), "--version"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0
    assert result.stdout == "govrag 0.1.0\n"


def test_no_subcommand_prints_help_on_stderr_and_exits_2() -> None:
    result = subprocess.run([str(GOVRAG)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "usage: govrag" in result.stderr


def _command_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, body: str):
    import govrag.commands

    (tmp_path / f"{name}.py").write_text(body, encoding="utf-8")
    monkeypatch.setattr(govrag.commands, "__path__", [*govrag.commands.__path__, str(tmp_path)])
    monkeypatch.delitem(sys.modules, f"govrag.commands.{name}", raising=False)
    return name


def test_a_new_command_module_is_discovered_without_editing_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = _command_folder(
        tmp_path,
        monkeypatch,
        "zz_probe_seven",
        "def register(subparsers):\n"
        "    p = subparsers.add_parser('probe-seven')\n"
        "    p.set_defaults(func=lambda args: 7)\n",
    )
    from govrag.cli import main

    try:
        assert main(["probe-seven"]) == 7
    finally:
        sys.modules.pop(f"govrag.commands.{name}", None)


def test_a_command_module_that_fails_on_import_is_not_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = _command_folder(
        tmp_path, monkeypatch, "zz_broken", "raise RuntimeError('broken command module')\n"
    )
    from govrag.cli import build_parser

    try:
        with pytest.raises(RuntimeError, match="broken command module"):
            build_parser()
    finally:
        sys.modules.pop(f"govrag.commands.{name}", None)


def test_a_command_error_prints_one_line_and_returns_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    name = _command_folder(
        tmp_path,
        monkeypatch,
        "zz_boom",
        "from govrag.cli import CommandError\n"
        "def _fail(args):\n"
        "    raise CommandError('boom')\n"
        "def register(subparsers):\n"
        "    subparsers.add_parser('boom').set_defaults(func=_fail)\n",
    )
    from govrag.cli import main

    try:
        assert main(["boom"]) == 1
    finally:
        sys.modules.pop(f"govrag.commands.{name}", None)
    err = capsys.readouterr().err
    assert err == "error: boom\n"
    assert "Traceback" not in err


# --- the trace hand-over and the early exit (plan 05-08, Task 1; 04-RECHECK.md, RC-4) -----------

COMMANDS = ROOT / "src" / "govrag" / "commands"
PROBE = "probe-hand-over"
PROBE_MODULE = "zz_probe_hand_over"


class _Exited(Exception):
    """Raised by the stand-in for ``os._exit``: the process would have ended here."""


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """``govrag.cli`` with the mark cleared; the mark is put back as it was after the test."""
    import govrag.cli

    monkeypatch.setattr(govrag.cli, "_traces_held", False)
    return govrag.cli


@pytest.fixture
def exits(monkeypatch: pytest.MonkeyPatch, cli: ModuleType) -> list[int]:
    """The codes ``os._exit`` was called with. The real one would end pytest, so it is replaced."""
    codes: list[int] = []

    def _exit(code: int) -> None:
        codes.append(code)
        raise _Exited(code)

    monkeypatch.setattr(os, "_exit", _exit)
    return codes


def _flush(monkeypatch: pytest.MonkeyPatch, answer: bool | type[BaseException]) -> list[float]:
    """Replace the trace flush on its module: it answers ``answer``, or raises it.

    Returns the list of its calls, one entry (the bound it was given) per call.
    """
    from govrag.llm import tracing

    calls: list[float] = []

    def _flush_traces(timeout_s: float = 10.0) -> bool:
        calls.append(timeout_s)
        if isinstance(answer, bool):
            return answer
        raise answer

    monkeypatch.setattr(tracing, "flush_traces", _flush_traces)
    return calls


@pytest.fixture
def probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., str]]:
    """Add the command ``probe-hand-over``: its ``finally`` hands the traces over, as the commands'.

    ``outcome`` is the one line the command runs before that; ``imports`` is added at its top.
    """

    def _make(outcome: str, *, imports: str = "") -> str:
        _command_folder(
            tmp_path,
            monkeypatch,
            PROBE_MODULE,
            "from govrag.cli import CommandError, hand_over_traces\n"
            f"{imports}\n"
            "def _run(args):\n"
            "    try:\n"
            f"        {outcome}\n"
            "    finally:\n"
            "        hand_over_traces()\n"
            "def register(subparsers):\n"
            f"    subparsers.add_parser({PROBE!r}).set_defaults(func=_run)\n",
        )
        return PROBE

    yield _make
    sys.modules.pop(f"govrag.commands.{PROBE_MODULE}", None)


def test_1_hand_over_traces_sets_the_mark_only_when_the_traces_were_not_taken(
    monkeypatch: pytest.MonkeyPatch, cli: ModuleType
) -> None:
    calls = _flush(monkeypatch, True)
    cli.hand_over_traces()
    assert len(calls) == 1
    assert cli._traces_held is False

    calls = _flush(monkeypatch, False)
    cli.hand_over_traces()
    assert len(calls) == 1
    assert cli._traces_held is True


def test_2_an_interrupt_during_the_flush_sets_the_mark_and_leaves_the_helper(
    monkeypatch: pytest.MonkeyPatch, cli: ModuleType
) -> None:
    _flush(monkeypatch, KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        cli.hand_over_traces()
    assert cli._traces_held is True


def test_3_main_ends_the_process_with_130_after_an_interrupted_flush(
    monkeypatch: pytest.MonkeyPatch,
    exits: list[int],
    probe: Callable[..., str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    command = probe("return 0")
    _flush(monkeypatch, KeyboardInterrupt)
    from govrag.cli import main

    with pytest.raises(_Exited):
        main([command])
    assert exits == [130]
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("outcome", "code", "err"),
    [
        ("return 0", 0, ""),
        ("return 3", 3, ""),
        ("raise CommandError('made-up failure')", 1, "error: made-up failure\n"),
    ],
    ids=["success", "own code", "error line"],
)
def test_4_main_ends_the_process_with_the_command_s_own_code_after_a_held_flush(
    monkeypatch: pytest.MonkeyPatch,
    exits: list[int],
    probe: Callable[..., str],
    capsys: pytest.CaptureFixture[str],
    outcome: str,
    code: int,
    err: str,
) -> None:
    command = probe(outcome)
    calls = _flush(monkeypatch, False)
    from govrag.cli import main

    with pytest.raises(_Exited):
        main([command])
    assert len(calls) == 1
    assert exits == [code]
    assert capsys.readouterr().err == err


def test_5_the_mark_of_an_earlier_call_does_not_count(
    monkeypatch: pytest.MonkeyPatch, exits: list[int], probe: Callable[..., str]
) -> None:
    command = probe("return 5")
    _flush(monkeypatch, KeyboardInterrupt)
    from govrag.cli import main

    with pytest.raises(_Exited):
        main([command])
    assert exits == [130]

    calls = _flush(monkeypatch, True)
    assert main([command]) == 5
    assert len(calls) == 1
    assert exits == [130]  # not called again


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


def test_6_the_commands_hand_their_traces_over_through_the_one_helper() -> None:
    modules = sorted(COMMANDS.glob("*.py"))
    assert {"models.py", "rag.py"} <= {path.name for path in modules}
    for path in modules:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        for name in ("flush_traces", "traces_held_up"):
            assert _calls_of(tree, name) == [], f"{path.name} calls {name}"
            assert name not in imported, f"{path.name} imports {name}"
    for name in ("models.py", "rag.py"):
        tree = ast.parse((COMMANDS / name).read_text(encoding="utf-8"))
        calls = _calls_of(tree, "hand_over_traces")
        assert len(calls) == 1, f"{name} calls hand_over_traces {len(calls)} times"
        assert _in_a_finally(tree, calls[0]), f"{name} calls hand_over_traces outside a finally"


# --- the guard's unreadable payload at the command line (plan 05-08, Task 2; 04-REVIEW.md, N-8) --

UNREADABLE = "raise UnreadablePayload('generator')"
GUARD_IMPORT = "from govrag.guard import UnreadablePayload"


def _error_line() -> str:
    from govrag.guard import UnreadablePayload

    return f"error: {UnreadablePayload('generator').in_plain_words()}\n"


def test_11_the_guard_s_unreadable_payload_is_one_error_line(
    monkeypatch: pytest.MonkeyPatch,
    exits: list[int],
    probe: Callable[..., str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    command = probe(UNREADABLE, imports=GUARD_IMPORT)
    _flush(monkeypatch, True)
    from govrag.cli import main

    assert main([command]) == 1
    err = capsys.readouterr().err
    assert err == _error_line()
    assert "Traceback" not in err
    assert exits == []


def test_12_the_error_line_comes_before_the_early_exit_after_a_held_flush(
    monkeypatch: pytest.MonkeyPatch,
    exits: list[int],
    probe: Callable[..., str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    command = probe(UNREADABLE, imports=GUARD_IMPORT)
    _flush(monkeypatch, False)
    from govrag.cli import main

    with pytest.raises(_Exited):
        main([command])
    assert exits == [1]
    assert capsys.readouterr().err == _error_line()


def test_13_any_other_type_error_still_leaves_main_with_its_traceback(
    monkeypatch: pytest.MonkeyPatch,
    exits: list[int],
    probe: Callable[..., str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    command = probe("raise TypeError('made-up defect')")
    _flush(monkeypatch, True)
    from govrag.cli import main

    with pytest.raises(TypeError, match="made-up defect") as excinfo:
        main([command])
    assert type(excinfo.value) is TypeError
    assert exits == []

    _flush(monkeypatch, False)
    with pytest.raises(_Exited):
        main([command])
    assert exits == [1]
    err = capsys.readouterr().err
    assert err.startswith("Traceback (most recent call last):\n")
    assert err.endswith("TypeError: made-up defect\n")


def test_langsmith_pytest_plugin_is_off(request: pytest.FixtureRequest) -> None:
    assert request.config.pluginmanager.get_plugin("langsmith_plugin") is None


def test_the_formatter_never_touches_markdown() -> None:
    # docs/ holds the approved specification, checked by its SHA-256, and recorded evidence.
    assert "*.md" in _pyproject()["tool"]["ruff"]["format"]["exclude"]
