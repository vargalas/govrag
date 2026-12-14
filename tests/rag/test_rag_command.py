"""``govrag rag search``: its options, its lines and a closed database (plan 04-08, Task 2; D4-16).

Tests 19 to 21, default suite: no database, no model, and nothing beyond 127.0.0.1. Test 20 reads
``search_lines`` alone; tests 19 and 21 run the command as a subprocess. Test 20 imports
``search_lines`` inside the test, so that a missing action and a missing function show apart.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from typing import Any

import pytest

from embedding_helpers import TEST_MODEL

Run = Callable[..., subprocess.CompletedProcess[str]]

SENTINEL = "wombatword"  # a made-up word put into a question; no output may hold it
MADE_UP_PASSWORD = "made-up-password-for-a-rag-search-test"


def _passage(**fields: Any) -> dict[str, Any]:
    """A passage with invented defaults; ``fields`` replace them by name."""
    passage = {
        "rank": 1,
        "similarity": 0.9,
        "source_id": "p09",
        "chunk_id": "p09-0a1b2c3d4e5f",
        "title": "Made-up fees page",
        "address": "https://www.gov.uk/made-up-fees",
        "part": "",
        "heading": "",
        "text": "A made-up fee is paid in made-up money.",
    }
    unknown = sorted(set(fields) - set(passage))
    if unknown:
        raise TypeError(f"a passage has no field {', '.join(unknown)}")
    return {**passage, **fields}


def offline_env(base_env: dict[str, str], free_port: Callable[[], int]) -> dict[str, str]:
    """The back end ``openai-compatible`` and PostgreSQL on a closed port: nothing answers."""
    return {
        **base_env,
        "GOVRAG_PROFILE": "test",
        "GOVRAG_EMBED_BACKEND": "openai-compatible",
        "GOVRAG_EMBED_BASE_URL": f"http://127.0.0.1:{free_port()}/v1",
        "GOVRAG_EMBED_MODEL": TEST_MODEL,
        "POSTGRES_PORT": str(free_port()),
    }


# --- test 19: the action and its options ----------------------------------------------------------


def test_19_govrag_rag_lists_search_and_search_shows_its_question_and_source_id(
    run_govrag: Run,
) -> None:
    actions = run_govrag(["rag", "--help"])
    assert actions.returncode == 0, actions.stderr
    assert re.search(r"^\s+measure\s", actions.stdout, re.MULTILINE)
    assert re.search(r"^\s+search\s", actions.stdout, re.MULTILINE)
    options = run_govrag(["rag", "search", "--help"])
    assert options.returncode == 0, options.stderr
    assert re.search(r"^\s+question\s", options.stdout, re.MULTILINE)
    assert "--source-id" in options.stdout
    missing = run_govrag(["rag", "search"])
    assert missing.returncode == 2
    assert "question" in missing.stderr


@pytest.mark.parametrize("value", ["x1", "p1", "p001", "P01", "p0a", "p٠١", ""])
def test_19_a_source_id_other_than_p_and_two_digits_exits_with_2(
    run_govrag: Run, value: str
) -> None:
    result = run_govrag(["rag", "search", "A made-up question?", "--source-id", value])
    assert result.returncode == 2
    assert "--source-id" in result.stderr
    assert "Traceback" not in result.stderr


# --- test 20: the lines ---------------------------------------------------------------------------


def test_20_search_lines_give_the_lines_of_the_context_section() -> None:
    from govrag.commands.rag import search_lines

    result = {
        "passages": [
            _passage(
                rank=1,
                similarity=0.7131,
                source_id="p02",
                chunk_id="p02-3f2a9c1d0b7e",
                title="Renew or replace your adult passport",
                address="https://www.gov.uk/renew-adult-passport/renew",
                part="Renew",
                heading="What you need",
                text="## What you need\nA made-up line about a made-up form.",
            ),
            _passage(
                rank=2,
                similarity=0.688,
                source_id="p02",
                chunk_id="p02-91c04e77aa12",
                title="Renew or replace your adult passport",
                address="https://www.gov.uk/renew-adult-passport/renew",
                part="Renew",
                heading="What you need > Made-up lower heading",
                text="### Made-up lower heading\nA second made-up line.\n- A made-up list item",
            ),
        ],
        "status": "found",
        "message": "2 passages found",
    }
    assert search_lines(result) == [
        "status: found - 2 passages found",
        "",
        "1. similarity 0.713 | source p02 | chunk p02-3f2a9c1d0b7e",
        "   title: Renew or replace your adult passport",
        "   address: https://www.gov.uk/renew-adult-passport/renew",
        "   part: Renew",
        "   heading: What you need",
        "   text:",
        "   ## What you need",
        "   A made-up line about a made-up form.",
        "",
        "2. similarity 0.688 | source p02 | chunk p02-91c04e77aa12",
        "   title: Renew or replace your adult passport",
        "   address: https://www.gov.uk/renew-adult-passport/renew",
        "   part: Renew",
        "   heading: What you need > Made-up lower heading",
        "   text:",
        "   ### Made-up lower heading",
        "   A second made-up line.",
        "   - A made-up list item",
    ]


def test_20_a_passage_without_part_and_heading_shows_a_dash_for_both() -> None:
    from govrag.commands.rag import search_lines

    result = {"passages": [_passage()], "status": "found", "message": "1 passage found"}
    assert search_lines(result) == [
        "status: found - 1 passage found",
        "",
        "1. similarity 0.900 | source p09 | chunk p09-0a1b2c3d4e5f",
        "   title: Made-up fees page",
        "   address: https://www.gov.uk/made-up-fees",
        "   part: -",
        "   heading: -",
        "   text:",
        "   A made-up fee is paid in made-up money.",
    ]


def test_20_a_result_without_passages_gives_the_one_status_line() -> None:
    from govrag.commands.rag import search_lines

    result = {
        "passages": [],
        "status": "nothing_relevant",
        "message": "nothing relevant was found in the corpus index",
    }
    assert search_lines(result) == [
        "status: nothing_relevant - nothing relevant was found in the corpus index"
    ]


# --- test 21: a closed database -------------------------------------------------------------------


def test_21_a_closed_postgresql_port_gives_one_line(
    run_govrag: Run, base_env: dict[str, str], free_port: Callable[[], int]
) -> None:
    env = offline_env(base_env, free_port) | {"POSTGRES_PASSWORD": MADE_UP_PASSWORD}
    question = f"How long does a made-up {SENTINEL} renewal take?"
    result = run_govrag(["rag", "search", question], env=env, timeout=30)
    assert result.returncode == 1
    assert result.stderr == (
        f"error: PostgreSQL does not answer on 127.0.0.1:{env['POSTGRES_PORT']}"
        " - start it with scripts/dev-services.sh up\n"
    )
    assert result.stdout == ""
    assert SENTINEL not in result.stdout + result.stderr
    assert MADE_UP_PASSWORD not in result.stdout + result.stderr


def test_21_without_the_postgresql_password_one_line(
    run_govrag: Run, base_env: dict[str, str], free_port: Callable[[], int]
) -> None:
    # The early checks come first, and nothing is opened, as in govrag rag measure.
    question = f"How long does a made-up {SENTINEL} renewal take?"
    result = run_govrag(["rag", "search", question], env=offline_env(base_env, free_port))
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("error: POSTGRES_PASSWORD is not set")
    assert result.stdout == ""
    assert SENTINEL not in result.stdout + result.stderr
    assert "Traceback" not in result.stdout + result.stderr
