"""The live runs through the local model server (plan 02-05, Task 3): Docker Model Runner on
127.0.0.1, with the package's two models loaded (``scripts/package.sh models``). They cost nothing:
each makes one short chat call and one embedding of one sentence, or one tool call.

Run only through dotenvx:
``dotenvx run -q -f .env -- uv run pytest -m live tests/models/test_live.py -q``.
The local server needs no key. Model Runner's gemma thinks unless told not to, so the settings of
these runs carry ``GOVRAG_CHAT_REASONING_EFFORT=none`` (the ``live_env`` fixture sets it).
"""

from __future__ import annotations

import time

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from test_langsmith import CHECK_SENTENCE, PLACEHOLDER, REJECTED

from govrag.llm.chat import build_chat_model
from govrag.llm.cost import CostMeter

pytestmark = pytest.mark.live


def _show(capsys: pytest.CaptureFixture[str], title: str, lines: list[str]) -> None:
    with capsys.disabled():
        print(f"\n--- {title}")
        for line in lines:
            print(line)


def test_both_local_models_answer(run_govrag, live_env, capsys):
    result = run_govrag(["models", "check"], env=live_env, timeout=120)
    lines = result.stdout.splitlines()
    _show(capsys, "govrag models check, tracing off", lines)
    assert result.returncode == 0
    assert result.stderr == ""
    assert len(lines) == 2
    assert lines[0].startswith("chat: model ")
    assert lines[1].startswith("embeddings: model ")
    assert "vector size 1024" in lines[1]


def test_tracing_with_the_placeholder_key_keeps_a_live_call(run_govrag, live_env, capsys):
    env = live_env | {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": PLACEHOLDER,
        "LANGSMITH_ENDPOINT": "https://eu.api.smith.langchain.com",
        "LANGSMITH_PROJECT": "govrag-dev",
    }
    started = time.monotonic()
    result = run_govrag(["models", "check"], env=env, timeout=150)
    elapsed = time.monotonic() - started
    lines = result.stdout.splitlines()
    _show(
        capsys, f"govrag models check, tracing on with the placeholder key ({elapsed:.1f} s)", lines
    )
    assert result.returncode == 0
    assert elapsed < 120
    assert lines[0].startswith("chat: model ")
    # Plan check M10: tracing was really on, and LangSmith refused the placeholder.
    assert REJECTED.search(result.stderr), "no sign on stderr that a trace was sent and refused"
    assert CHECK_SENTENCE not in result.stderr


def look_up_passport_fee(applicant_age_group: str) -> str:
    """Look up the fee of a passport application; applicant_age_group is 'adult' or 'child'."""
    return applicant_age_group


def test_the_local_chat_model_calls_a_tool(reload_settings, capsys):
    # Phase 3, D3-01: the agent of Phase 5 calls tools through the same chat client.
    settings = reload_settings(GOVRAG_CHAT_REASONING_EFFORT="none")
    meter = CostMeter()
    model = build_chat_model(settings, meter=meter, max_tokens=128).bind_tools(
        [look_up_passport_fee], tool_choice="look_up_passport_fee"
    )
    reply = model.invoke("How much does an adult passport cost? Use the tool.")
    calls = [(call["name"], sorted(call["args"])) for call in reply.tool_calls]
    _show(
        capsys,
        "a tool call through the local chat model",
        [f"model {reply.response_metadata.get('model_name')}", f"tool calls {calls}"],
    )
    assert calls == [("look_up_passport_fee", ["applicant_age_group"])]
    assert meter.calls == 1


MADE_UP_FEE = "123.45 GBP"


def test_the_model_answers_from_a_tool_result(reload_settings, capsys):
    # Advisor, Phase 3: the model chooses the tool itself, then answers from the tool's result.
    settings = reload_settings(GOVRAG_CHAT_REASONING_EFFORT="none")
    meter = CostMeter()
    model = build_chat_model(settings, meter=meter, max_tokens=256).bind_tools(
        [look_up_passport_fee]
    )
    question = HumanMessage(
        "How much does an adult passport cost? Look the fee up with the tool, then give it."
    )
    first = model.invoke([question])
    calls = [call["name"] for call in first.tool_calls]
    answer = ""
    if calls == ["look_up_passport_fee"]:
        result = ToolMessage(f"The fee is {MADE_UP_FEE}.", tool_call_id=first.tool_calls[0]["id"])
        answer = str(model.invoke([question, first, result]).content)
    _show(
        capsys,
        "the model answers from a tool result",
        [
            f"model {first.response_metadata.get('model_name')}",
            f"tool calls {calls}",
            f"made-up fee in the answer: {MADE_UP_FEE in answer}",
            f"calls {meter.calls}",
        ],
    )
    assert calls == ["look_up_passport_fee"]
    assert MADE_UP_FEE in answer
    assert meter.calls == 2
