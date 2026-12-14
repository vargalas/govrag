"""Each call shape of the workflow once at the local model server (plan 05-04, Task 3, test 5).

Marked ``live``: it makes the five requests of ``tests/agent/short_call_shapes.py``, at most
twelve short calls, to the local model server (Docker Model Runner on 127.0.0.1, with the runner
route's chat model), and it costs nothing. The model has to be loaded (``scripts/package.sh
models``). Run it once:
    uv run pytest -m live tests/services/test_short_calls_live.py -q

The script prints flags and counts, never a prompt or a reply. Its lines are shown with the
capture switched off before they are checked, so a failing run still shows them.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from secret_env import SecretEnv

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests" / "agent" / "short_call_shapes.py"
SHAPES = ["intent", "intent_follow_up", "plan", "grade", "answer"]


def show(capsys: pytest.CaptureFixture[str], title: str, lines: list[str]) -> None:
    with capsys.disabled():
        print(f"\n--- {title}")
        for line in lines:
            print(line)


def test_5_each_call_shape_is_answered_by_the_local_model(
    live_env: SecretEnv, capsys: pytest.CaptureFixture[str]
) -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        env=live_env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    lines = result.stdout.splitlines()
    show(capsys, "short_call_shapes.py", lines)
    assert result.returncode == 0, "the script failed: its last lines are shown above"
    assert len(lines) == len(SHAPES)
    shapes = [json.loads(line) for line in lines]
    assert [line["shape"] for line in shapes] == SHAPES
    for line in shapes:
        assert line["ok"] is True, line["shape"]
        assert 1 <= line["calls"] <= 2, line["shape"]
