"""The questions of the retrieval measurement.

Tests 26 and 28, default suite. tests/fixtures/retrieval/questions.json holds 20 questions in
order, each with the page of its expected passage, and six questions clearly outside the corpus.
"""

from __future__ import annotations

import json
from pathlib import Path

from govrag.rag.measure import Question, load_questions

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "tests" / "fixtures" / "retrieval" / "questions.json"
OUTSIDE = (
    "How long should I boil an egg so that the yolk stays soft?",
    "What causes thunder during a storm?",
    "How many players does one team have on the field in a football match?",
    "How do I fix a dripping kitchen tap?",
    "Which river is the longest in South America?",
    "How do I cast on stitches to start knitting a scarf?",
)


def answerable() -> list[Question]:
    return [question for question in load_questions(QUESTIONS) if question.expected_source_id]


def outside() -> list[Question]:
    return [question for question in load_questions(QUESTIONS) if not question.expected_source_id]


def test_26_the_file_loads_with_20_answerable_and_6_outside_questions() -> None:
    assert [question.number for question in answerable()] == list(range(1, 21))
    assert [question.number for question in outside()] == list(range(21, 27))
    text = QUESTIONS.read_text(encoding="utf-8")
    assert text == json.dumps(json.loads(text), ensure_ascii=False, indent=2) + "\n"


def test_28_the_six_outside_questions_and_none_names_a_passport() -> None:
    questions = outside()
    assert [question.text for question in questions] == list(OUTSIDE)
    assert [question.number for question in questions if "passport" in question.text.lower()] == []
