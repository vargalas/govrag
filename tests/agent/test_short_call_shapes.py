"""The call-shapes script, rehearsed against the stand-in (plan 05-04, Task 3, tests 1 to 4).

Default suite (D5-07, D5-25; S5-07, finding I3). ``tests/agent/short_call_shapes.py`` sends each
call shape of the workflow once through the wrapper. Here it runs as a subprocess against the
stand-in models, which this file serves itself on 127.0.0.1. Its output holds flags and counts:
never a prompt, a passage, a question or a reply.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests" / "agent" / "short_call_shapes.py"
SHAPES = ["intent", "intent_follow_up", "plan", "grade", "answer"]
# What the stand-in's replies give: (ok, failure, calls).
EXPECTED = {
    "intent": (True, None, 1),
    "intent_follow_up": (True, None, 1),
    "plan": (True, None, 1),
    "grade": (True, None, 1),
    "answer": (True, None, 1),
}
# A phrase of the first p02 passage, of examples 1 and 3 and of the follow-up, and two of the
# stand-in's replies: none may reach the output.
ABSENT = (
    "any valid passports you have from a different country",
    "renew an adult passport",
    "is it complete for a first adult passport",
    "and for a child",
    "stand-in reply",
    "dummy",
)


@pytest.fixture(scope="module")
def stand_in_url() -> Iterator[str]:
    from govrag.dummy import create_app
    from govrag.net import serve_in_thread

    with serve_in_thread(create_app()) as url:
        yield url


def clean_env() -> dict[str, str]:
    """The environment of ``base_env`` (tests/conftest.py): no secret and no project setting."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "LANG": "en_US.UTF-8",
        "LANGSMITH_TRACING": "false",
        "GOVRAG_TELEMETRY": "off",
    }
    if os.environ.get("TMPDIR"):
        env["TMPDIR"] = os.environ["TMPDIR"]
    return env


def run_script(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT)],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.fixture(scope="module")
def rehearsal(stand_in_url: str) -> subprocess.CompletedProcess[str]:
    """One run of the script in the test profile, with the stand-in as the chat back end."""
    env = clean_env() | {
        "GOVRAG_PROFILE": "test",
        "GOVRAG_CHAT_BACKEND": "stand-in",
        "GOVRAG_CHAT_BASE_URL": f"{stand_in_url}/v1",
    }
    return run_script(env)


def shape_lines(result: subprocess.CompletedProcess[str]) -> dict[str, dict]:
    return {line["shape"]: line for line in map(json.loads, result.stdout.splitlines())}


def test_1_the_script_prints_five_shape_lines_and_nothing_else(
    rehearsal: subprocess.CompletedProcess[str],
) -> None:
    assert rehearsal.returncode == 0, rehearsal.stdout
    lines = rehearsal.stdout.splitlines()
    assert len(lines) == 5, lines
    assert [json.loads(line)["shape"] for line in lines] == SHAPES


def test_2_the_stand_ins_replies_fit_the_schemas(
    rehearsal: subprocess.CompletedProcess[str],
) -> None:
    lines = shape_lines(rehearsal)
    for name, (ok, failure, calls) in EXPECTED.items():
        line = lines[name]
        assert (line["ok"], line["failure"], line["calls"]) == (ok, failure, calls), name
        assert ("problem" in line) is (not ok), name


def test_3_the_output_holds_no_passage_no_question_and_no_reply(
    rehearsal: subprocess.CompletedProcess[str],
) -> None:
    # The run must have sent every shape, or the absence below would prove nothing.
    assert rehearsal.returncode == 0
    assert len(rehearsal.stdout.splitlines()) == 5
    text = (rehearsal.stdout + rehearsal.stderr).lower()
    for phrase in ABSENT:
        assert phrase not in text, phrase


def test_4_in_the_dev_profile_the_stand_ins_reply_stops_the_script(stand_in_url: str) -> None:
    env = clean_env() | {
        "GOVRAG_PROFILE": "dev",
        "GOVRAG_CHAT_BACKEND": "openai-compatible",
        "GOVRAG_CHAT_BASE_URL": f"{stand_in_url}/v1",
    }
    result = run_script(env)
    assert result.returncode == 1
    assert result.stdout.splitlines() == ["ModelUnavailable"]
