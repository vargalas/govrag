"""``govrag rag measure``: ranks, the proposed floor and the search timing (plan 04-07, Task 2;
D4-12, D4-15).

Tests 11 to 20 and 32, default suite. The designed vectors of tests/rag_helpers.py stand for the
model and the index, and a made-up clock stands for the time: no test here calls a model or
reaches a database. Every question text is made up, and the made-up word ``SENTINEL`` stands in
each one, where a careless message, line or payload would quote a question.

The designed index holds one chunk per page, each on its own axis. With ``RagSettings(3, 2)`` the
six questions of ``QUESTIONS`` give: q01 rank 1 (similarity 1.0), q02 rank 2 (0.6), q03 not in
the top 3, q04 rank 3 (0.330), q05 outside with a top similarity of 0, q06 outside with 0.9.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from embedding_helpers import TEST_MODEL
from govrag.guard import StandInError, carries_stand_in_marker
from govrag.ingestion.identity import IndexIdentity
from govrag.ingestion.origins import ReplyOrigin
from govrag.rag.measure import (
    FLOOR_MARGIN,
    Measurement,
    MeasurementNotWritten,
    Question,
    QuestionResult,
    QuestionsError,
    load_questions,
    measure,
    measurement_lines,
    measurement_payload,
    percentile,
    propose_floor,
    result_for,
    write_measurement,
)
from govrag.rag.nodes import RagSettings
from govrag.rag.store import IndexRecord
from rag_helpers import DIM, FakeEmbedder, MemoryStore, axis, candidate, stored

SENTINEL = "quokkaword"  # a made-up word in every question; no message, line or payload holds it
MADE_UP_PASSWORD = "made-up-password-for-a-measure-test"
REFUSED = (
    "the retrieval measurement: this output carries the stand-in marker and is never written "
    "as a result"
)
PAYLOAD_KEYS = [
    "format",
    "date",
    "identity",
    "chunks",
    "corpus_hash",
    "reported",
    "index_reported_models",
    "top_k",
    "max_passages",
    "questions",
    "answerable",
    "first",
    "in_top_n",
    "in_top_k",
    "outside",
    "outside_highest_similarity",
    "lowest_expected_similarity",
    "lowest_expected_number",
    "proposed_floor",
    "outside_returning_nothing",
    "search_ms",
]
QUESTION_KEYS = [
    "number",
    "expected_source_id",
    "rank",
    "expected_similarity",
    "top_source_id",
    "top_similarity",
    "search_ms",
]
IDENTITY = IndexIdentity(
    embed_model=TEST_MODEL,
    embed_backend="openai-compatible",
    served_by="127.0.0.1:9",
    embed_dim=1024,
    pipeline_version=1,
    chunk_max_words=250,
    chunk_heading_break_words=100,
    chunk_min_words=40,
)
RECORD = IndexRecord(index_id=7, chunks=4, corpus_hash="c" * 64, reported_models=("made-up-model",))

Run = Callable[..., Any]


# --- the designed index, questions and clock -----------------------------------------------------


def mix(weights: dict[int, float]) -> list[float]:
    """A unit vector with the given weights on the given axes."""
    vector = [0.0] * DIM
    for index, weight in weights.items():
        vector[index] = weight
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector]


CHUNKS = [
    stored(
        axis(index),
        source_id=f"p0{index + 1}",
        chunk_id=f"p0{index + 1}-00000000000{index}",
        text=f"Made-up passage of the made-up page {index + 1}.",
    )
    for index in range(4)
]
SETTINGS = RagSettings(top_k=3, max_passages=2, min_similarity=0.0)

# (number, expected page or None, vector)
DESIGN = (
    (1, "p01", axis(0)),
    (2, "p02", mix({2: 0.8, 1: 0.6})),
    (3, "p04", axis(9)),
    (4, "p03", mix({0: 0.8, 1: 0.5, 2: 0.33})),
    (5, None, axis(10)),
    (6, None, mix({0: 0.9, 11: math.sqrt(1 - 0.81)})),
)
QUESTIONS = tuple(
    Question(
        number=number,
        text=f"Made-up question {number} about a {SENTINEL}?",
        expected_source_id=expected,
    )
    for number, expected, _ in DESIGN
)
VECTORS = {
    question.text: vector for question, (_, _, vector) in zip(QUESTIONS, DESIGN, strict=True)
}
STEPS_MS = (3.0, 1.0, 4.0, 1.5, 5.0, 9.0)  # the timed search of each question, in order


class Clock:
    """A made-up ``perf_counter``: each search takes its step of ``STEPS_MS``."""

    def __init__(self, steps_ms: tuple[float, ...] = STEPS_MS) -> None:
        self.times: list[float] = []
        for second, step in enumerate(steps_ms):
            self.times += [float(second), second + step / 1000]
        self.calls = 0

    def __call__(self) -> float:
        value = self.times[self.calls]
        self.calls += 1
        return value


def designed(
    questions: tuple[Question, ...] = QUESTIONS, settings: RagSettings = SETTINGS
) -> tuple[Measurement, FakeEmbedder, MemoryStore, Clock]:
    embedder = FakeEmbedder(VECTORS)
    store = MemoryStore(CHUNKS)
    clock = Clock(tuple(STEPS_MS[question.number - 1] for question in questions))
    result = measure(questions, embedder=embedder, store=store, settings=settings, clock=clock)
    return result, embedder, store, clock


# --- test 11: the questions file -----------------------------------------------------------------


def answerable(number: int, expected: str = "p01", text: str | None = None) -> dict[str, Any]:
    question = f"Made-up question {number} about a {SENTINEL}?" if text is None else text
    return {"number": number, "question": question, "expected_source_id": expected}


def outside(number: int, text: str | None = None) -> dict[str, Any]:
    question = f"Made-up outside question {number} about a {SENTINEL}?" if text is None else text
    return {"number": number, "question": question}


def questions_data(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "format": 1,
        "answerable": [answerable(2, "p02"), answerable(1, "p01")],
        "outside": [outside(4), outside(3)],
    }
    data.update(changes)
    return data


def write_questions(folder: Path, data: Any, name: str = "questions.json") -> Path:
    path = folder / name
    text = data if isinstance(data, str) else json.dumps(data)
    path.write_text(text, encoding="utf-8")
    return path


def test_11_load_questions_reads_the_file_and_returns_the_questions_in_number_order(
    tmp_path: Path,
) -> None:
    questions = load_questions(write_questions(tmp_path, questions_data()))
    assert all(isinstance(question, Question) for question in questions)
    assert [(question.number, question.expected_source_id) for question in questions] == [
        (1, "p01"),
        (2, "p02"),
        (3, None),
        (4, None),
    ]
    assert questions[0].text == answerable(1)["question"]
    assert questions[3].text == outside(4)["question"]


# (the file's data, the number the message must name, or None)
REFUSED_FILES: dict[str, tuple[Any, int | None]] = {
    "another-format": (questions_data(format=2), None),
    "format-true": (questions_data(format=True), None),
    "a-number-used-twice": (questions_data(outside=[outside(1), outside(3)]), 1),
    "an-expected-id-of-one-digit": (questions_data(answerable=[answerable(1, "p1")]), 1),
    "an-expected-id-in-capitals": (questions_data(answerable=[answerable(1, "P01")]), 1),
    "an-expected-id-of-three-digits": (questions_data(answerable=[answerable(1, "p001")]), 1),
    "an-expected-id-that-is-not-text": (questions_data(answerable=[answerable(1, 1)]), 1),
    "a-blank-question": (questions_data(answerable=[answerable(1, text="  ")]), 1),
    "an-empty-question": (questions_data(answerable=[answerable(1, text="")]), 1),
    "an-outside-question-with-an-expected-id": (
        questions_data(outside=[{**outside(3), "expected_source_id": "p01"}]),
        3,
    ),
    "an-answerable-question-without-an-expected-id": (
        questions_data(answerable=[{"number": 5, "question": f"Made-up {SENTINEL}?"}]),
        5,
    ),
    "a-number-given-as-text": (questions_data(answerable=[{**answerable(1), "number": "1"}]), None),
    "a-number-of-zero": (questions_data(answerable=[answerable(0)]), None),
    "a-number-that-is-true": (questions_data(answerable=[{**answerable(1), "number": True}]), None),
    "an-entry-that-is-not-an-object": (questions_data(outside=[f"made-up {SENTINEL}"]), None),
    "a-list-that-is-not-a-list": (questions_data(outside={"number": 3}), None),
    "a-missing-list": ({"format": 1, "answerable": [answerable(1)]}, None),
    "an-unknown-key": (questions_data(note=f"made-up {SENTINEL}"), None),
    "no-question-at-all": (questions_data(answerable=[], outside=[]), None),
    "not-an-object": ([answerable(1)], None),
    "not-json": (f"made-up {SENTINEL}", None),
}


@pytest.mark.parametrize("name", list(REFUSED_FILES))
def test_11_a_broken_questions_file_is_refused_by_number_and_never_by_text(
    name: str, tmp_path: Path
) -> None:
    data, number = REFUSED_FILES[name]
    with pytest.raises(QuestionsError) as caught:
        load_questions(write_questions(tmp_path, data))
    message = str(caught.value)
    if number is not None:
        assert f"question {number}" in message
    assert SENTINEL not in message


def test_11_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(QuestionsError) as caught:
        load_questions(tmp_path / "missing.json")
    assert "missing.json" in str(caught.value)


def test_11_a_file_that_is_not_utf_8_is_refused_without_its_bytes(tmp_path: Path) -> None:
    path = tmp_path / "questions.json"
    path.write_bytes(b'{"format": 1, "answerable": [{"number": 1, "question": "\xff' + b'"}]}')
    with pytest.raises(QuestionsError) as caught:
        load_questions(path)
    assert "questions.json" in str(caught.value)
    assert "\\xff" not in str(caught.value)


# --- test 12: one question's result --------------------------------------------------------------

CANDIDATES = [
    candidate(source_id="p02", chunk_id="p02-000000000001", similarity=0.9),
    candidate(source_id="p01", chunk_id="p01-000000000002", similarity=0.8),
    candidate(source_id="p01", chunk_id="p01-000000000003", similarity=0.7),
    candidate(source_id="p03", chunk_id="p03-000000000004", similarity=0.6),
]


def test_12_the_rank_is_the_place_of_the_first_candidate_from_the_expected_page() -> None:
    question = Question(number=1, text="Made-up question?", expected_source_id="p01")
    assert result_for(question, CANDIDATES, search_ms=1.5) == QuestionResult(
        number=1,
        expected_source_id="p01",
        rank=2,
        expected_similarity=0.8,
        top_source_id="p02",
        top_similarity=0.9,
        search_ms=1.5,
    )


def test_12_a_question_whose_page_is_not_among_the_candidates_has_no_rank() -> None:
    question = Question(number=2, text="Made-up question?", expected_source_id="p05")
    result = result_for(question, CANDIDATES, search_ms=2.0)
    assert (result.rank, result.expected_similarity) == (None, None)
    assert (result.top_source_id, result.top_similarity) == ("p02", 0.9)


def test_12_an_outside_question_has_no_rank_and_still_its_top_source_and_similarity() -> None:
    question = Question(number=21, text="Made-up question?", expected_source_id=None)
    result = result_for(question, CANDIDATES, search_ms=0.5)
    assert result == QuestionResult(
        number=21,
        expected_source_id=None,
        rank=None,
        expected_similarity=None,
        top_source_id="p02",
        top_similarity=0.9,
        search_ms=0.5,
    )


def test_12_no_candidate_gives_no_top() -> None:
    question = Question(number=3, text="Made-up question?", expected_source_id="p01")
    result = result_for(question, [], search_ms=0.5)
    assert (result.rank, result.top_source_id, result.top_similarity) == (None, None, None)


# --- test 13: the proposed floor -----------------------------------------------------------------


def result_of(
    number: int, *, rank: int | None, similarity: float, expected: str | None = "p01"
) -> QuestionResult:
    return QuestionResult(
        number=number,
        expected_source_id=expected,
        rank=rank,
        expected_similarity=similarity if rank is not None else None,
        top_source_id="p01",
        top_similarity=similarity,
        search_ms=1.0,
    )


@pytest.mark.parametrize(("lowest", "floor"), [(0.602, 0.58), (0.52, 0.50), (0.5, 0.48)])
def test_13_the_floor_is_the_lowest_expected_similarity_minus_0_02_rounded_down(
    lowest: float, floor: float
) -> None:
    results = [
        result_of(1, rank=1, similarity=0.9),
        result_of(2, rank=5, similarity=lowest),
        result_of(3, rank=2, similarity=0.7),
        result_of(4, rank=None, similarity=0.1, expected=None),  # an outside question
    ]
    assert propose_floor(results, max_passages=5) == floor
    assert FLOOR_MARGIN == 0.02


def test_13_a_result_with_rank_6_does_not_count_when_max_passages_is_5() -> None:
    results = [result_of(1, rank=1, similarity=0.9), result_of(2, rank=6, similarity=0.3)]
    assert propose_floor(results, max_passages=5) == 0.88


def test_13_no_answerable_result_within_max_passages_proposes_no_floor() -> None:
    results = [
        result_of(1, rank=6, similarity=0.6),
        result_of(2, rank=None, similarity=0.5),
        result_of(3, rank=None, similarity=0.95, expected=None),
    ]
    assert propose_floor(results, max_passages=5) is None
    assert propose_floor([], max_passages=5) is None


# --- test 14: the percentile ---------------------------------------------------------------------


def test_14_the_percentile_is_the_nearest_rank() -> None:
    values = [float(value) for value in (*range(14, 27), *range(1, 14))]  # 1 to 26, unsorted
    assert percentile(values, 50) == 13
    assert percentile(values, 95) == 25
    assert percentile([7.5], 50) == 7.5
    assert percentile([7.5], 95) == 7.5
    assert percentile([2.0, 1.0], 50) == 1.0
    assert percentile([2.0, 1.0], 95) == 2.0
    with pytest.raises(ValueError):
        percentile([], 50)


# --- test 15: one measurement --------------------------------------------------------------------


def test_15_measure_embeds_once_warms_up_once_and_times_each_search() -> None:
    result, embedder, store, clock = designed()
    assert embedder.calls == [("embed_documents", tuple(question.text for question in QUESTIONS))]
    vectors = [VECTORS[question.text] for question in QUESTIONS]
    # One search before the questions, with the first vector, and one per question.
    assert [call["vector"] for call in store.calls] == [vectors[0], *vectors]
    assert [(call["k"], call["source_ids"]) for call in store.calls] == [(3, None)] * 7
    assert clock.calls == 12  # the warm-up is not timed
    assert [item.search_ms for item in result.results] == pytest.approx(list(STEPS_MS))


def test_15_measure_gives_the_designed_numbers() -> None:
    result, _, _, _ = designed()
    assert [item.number for item in result.results] == [1, 2, 3, 4, 5, 6]
    assert [item.rank for item in result.results] == [1, 2, None, 3, None, None]
    assert (result.top_k, result.max_passages) == (3, 2)
    assert (result.answerable, result.first, result.in_top_n, result.in_top_k) == (4, 1, 2, 3)
    assert (result.outside, result.outside_returning_nothing) == (2, 1)
    assert result.outside_highest_similarity == pytest.approx(0.9)
    assert result.lowest_expected_similarity == pytest.approx(0.6)
    assert result.lowest_expected_number == 2
    assert result.proposed_floor == 0.58
    assert (result.p50_ms, result.p95_ms) == pytest.approx((3.0, 9.0))
    # With the proposed floor, every answerable question that reached its page keeps it.
    reached = [
        item
        for item in result.results
        if item.rank is not None and item.rank <= result.max_passages
    ]
    assert reached
    assert all(item.expected_similarity >= result.proposed_floor for item in reached)


# --- test 16: the lines --------------------------------------------------------------------------

LINES = [
    "index: made-up index description (id 7, 4 chunks)",
    "models: questions embedded by made-up-model; index built with made-up-model",
    "q01 expected p01: rank 1, similarity 1.000",
    "q02 expected p02: rank 2, similarity 0.600",
    "q03 expected p04: not in the top 3",
    "q04 expected p03: rank 3, similarity 0.330",
    "q05 outside: top p01, similarity 0.000",
    "q06 outside: top p01, similarity 0.900",
    "answerable: 4 questions; expected page first for 1, in the top 2 for 2, in the top 3 for 3",
    "outside: 2 questions; highest similarity 0.900",
    "floor: lowest similarity of an expected page in the top 2 is 0.600 (q02); proposed floor 0.58",
    "with the floor 0.58: 2 of 4 answerable questions keep their expected page; 1 of 2 outside "
    "questions return nothing",
    "database search alone: p50 3.0 ms, p95 9.0 ms over 6 queries, exact search over 4 chunks",
]


def test_16_measurement_lines_give_the_lines_of_the_context_section() -> None:
    result, _, _, _ = designed()
    lines = measurement_lines(
        result,
        described="made-up index description",
        record=RECORD,
        questions_model="made-up-model",
    )
    assert lines == LINES
    assert [line for line in lines if SENTINEL in line] == []


def test_16_without_an_expected_page_in_the_top_n_the_floor_line_says_so() -> None:
    questions = (QUESTIONS[1], QUESTIONS[4])  # q02, rank 2; q05, outside
    result, _, _, _ = designed(questions, RagSettings(top_k=3, max_passages=1))
    assert result.proposed_floor is None
    # Without a floor, an outside question returns nothing only when no candidate came back.
    assert result.outside_returning_nothing == 0
    lines = measurement_lines(
        result, described="made-up", record=RECORD, questions_model="made-up-model"
    )
    assert lines[2:] == [
        "q02 expected p02: rank 2, similarity 0.600",
        "q05 outside: top p01, similarity 0.000",
        "answerable: 1 question; expected page first for 0, in the top 1 for 0, in the top 3 for 1",
        "outside: 1 question; highest similarity 0.000",
        "floor: no expected page in the top 1; no floor is proposed",
        "database search alone: p50 1.0 ms, p95 5.0 ms over 2 queries, exact search over 4 chunks",
    ]


def test_16_no_reported_model_and_no_outside_question_have_their_own_words() -> None:
    questions = (QUESTIONS[0],)  # q01 alone: rank 1, similarity 1.0
    result, _, _, _ = designed(questions)
    assert (result.outside, result.outside_highest_similarity) == (0, None)
    record = IndexRecord(index_id=3, chunks=1, corpus_hash=None, reported_models=())
    lines = measurement_lines(result, described="made-up", record=record, questions_model=None)
    assert lines == [
        "index: made-up (id 3, 1 chunk)",
        "models: questions embedded by no reported model; index built with no reported model",
        "q01 expected p01: rank 1, similarity 1.000",
        "answerable: 1 question; expected page first for 1, in the top 2 for 1, in the top 3 for 1",
        "outside: 0 questions; highest similarity none",
        "floor: lowest similarity of an expected page in the top 2 is 1.000 (q01); proposed "
        "floor 0.98",
        "with the floor 0.98: 1 of 1 answerable questions keep their expected page; 0 of 0 "
        "outside questions return nothing",
        "database search alone: p50 3.0 ms, p95 3.0 ms over 1 query, exact search over 1 chunk",
    ]


def test_16_two_index_models_are_named_in_order() -> None:
    result, _, _, _ = designed((QUESTIONS[0],))
    record = IndexRecord(index_id=3, chunks=4, corpus_hash=None, reported_models=("m-a", "m-b"))
    lines = measurement_lines(result, described="made-up", record=record, questions_model="m-a")
    assert lines[1] == "models: questions embedded by m-a; index built with m-a, m-b"


# --- tests 17 and 18: the written measurement ----------------------------------------------------

TEST_ORIGINS = [ReplyOrigin(model=TEST_MODEL, system_fingerprint=None, calls=1)]


def payload_of(origins: list[ReplyOrigin] = TEST_ORIGINS) -> dict[str, Any]:
    result, _, _, _ = designed()
    return measurement_payload(
        result, identity=IDENTITY, record=RECORD, origins=origins, date="2026-12-13"
    )


def test_17_the_payload_is_plain_data_with_the_keys_of_the_context_section() -> None:
    payload = payload_of()
    assert list(payload) == PAYLOAD_KEYS
    assert json.loads(json.dumps(payload)) == payload  # plain data: no tuple, no object
    assert payload["format"] == 1
    assert payload["date"] == "2026-12-13"
    assert payload["identity"] == {
        "embed_model": TEST_MODEL,
        "embed_backend": "openai-compatible",
        "served_by": "127.0.0.1:9",
        "embed_dim": 1024,
        "pipeline_version": 1,
        "chunk_max_words": 250,
        "chunk_heading_break_words": 100,
        "chunk_min_words": 40,
    }
    assert (payload["chunks"], payload["corpus_hash"]) == (4, "c" * 64)
    assert payload["reported"] == [{"model": TEST_MODEL, "system_fingerprint": None, "calls": 1}]
    assert payload["index_reported_models"] == ["made-up-model"]
    assert (payload["top_k"], payload["max_passages"]) == (3, 2)
    assert [list(entry) for entry in payload["questions"]] == [QUESTION_KEYS] * 6
    assert [entry["rank"] for entry in payload["questions"]] == [1, 2, None, 3, None, None]
    assert [payload[name] for name in ("answerable", "first", "in_top_n", "in_top_k")] == [
        4,
        1,
        2,
        3,
    ]
    assert (payload["outside"], payload["outside_returning_nothing"]) == (2, 1)
    assert payload["lowest_expected_number"] == 2
    assert payload["proposed_floor"] == 0.58
    assert list(payload["search_ms"]) == ["p50", "p95", "queries"]
    assert payload["search_ms"]["queries"] == 6
    assert SENTINEL not in json.dumps(payload)


def test_17_the_stand_in_marker_shows_through_the_reported_pairs() -> None:
    assert carries_stand_in_marker(payload_of()) is False
    marked = [*TEST_ORIGINS, ReplyOrigin(model="govrag-dummy", system_fingerprint=None, calls=2)]
    payload = payload_of(marked)
    assert payload["reported"][1] == {
        "model": "govrag-dummy",
        "system_fingerprint": None,
        "calls": 2,
    }
    assert carries_stand_in_marker(payload) is True


def test_18_a_plain_payload_is_written_as_json_with_indent_2_and_a_final_newline(
    tmp_path: Path,
) -> None:
    path = tmp_path / "measurement.json"
    payload = payload_of()
    write_measurement(path, payload)
    text = path.read_text(encoding="utf-8")
    assert text == json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    assert json.loads(text) == payload


def test_18_a_marked_payload_raises_before_the_file_is_opened(tmp_path: Path) -> None:
    path = tmp_path / "measurement.json"
    marked = payload_of(
        [ReplyOrigin(model="govrag-dummy", system_fingerprint="dummy-llm", calls=6)]
    )
    with pytest.raises(StandInError) as caught:
        write_measurement(path, marked)
    assert str(caught.value) == REFUSED
    assert not path.exists()


def test_18_a_payload_that_holds_a_generator_raises_type_error_and_writes_no_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "measurement.json"
    payload = {**payload_of(), "questions": (number for number in range(3))}
    with pytest.raises(TypeError):
        write_measurement(path, payload)
    assert not path.exists()


def test_18_a_folder_that_does_not_exist_gives_its_own_error(tmp_path: Path) -> None:
    path = tmp_path / "missing-folder" / "measurement.json"
    with pytest.raises(MeasurementNotWritten) as caught:
        write_measurement(path, payload_of())
    assert str(caught.value).startswith(f"the measurement cannot be written to {path}")
    assert not path.parent.exists()


# --- tests 19, 20 and 32: the command without a database -----------------------------------------


def test_19_govrag_rag_lists_measure_and_measure_shows_its_two_options(run_govrag: Run) -> None:
    listing = run_govrag(["--help"])
    assert listing.returncode == 0, listing.stderr
    assert re.search(r"^\s+rag\s", listing.stdout, re.MULTILINE)
    actions = run_govrag(["rag", "--help"])
    assert actions.returncode == 0, actions.stderr
    assert re.search(r"^\s+measure\s", actions.stdout, re.MULTILINE)
    options = run_govrag(["rag", "measure", "--help"])
    assert options.returncode == 0, options.stderr
    assert "--questions" in options.stdout
    assert "--out" in options.stdout
    missing = run_govrag(["rag", "measure"])
    assert missing.returncode == 2
    assert "--questions" in missing.stderr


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


def test_20_a_closed_postgresql_port_gives_one_line(
    run_govrag: Run, base_env: dict[str, str], free_port: Callable[[], int], tmp_path: Path
) -> None:
    file = write_questions(tmp_path, questions_data())
    env = offline_env(base_env, free_port) | {"POSTGRES_PASSWORD": MADE_UP_PASSWORD}
    result = run_govrag(["rag", "measure", "--questions", str(file)], env=env, timeout=30)
    assert result.returncode == 1
    assert result.stderr == (
        f"error: PostgreSQL does not answer on 127.0.0.1:{env['POSTGRES_PORT']}"
        " - start it with scripts/dev-services.sh up\n"
    )
    assert result.stdout == ""
    assert MADE_UP_PASSWORD not in result.stdout + result.stderr
    assert SENTINEL not in result.stdout + result.stderr


def test_32_without_the_postgresql_password_one_line(
    run_govrag: Run, base_env: dict[str, str], free_port: Callable[[], int], tmp_path: Path
) -> None:
    file = write_questions(tmp_path, questions_data())
    env = offline_env(base_env, free_port)
    result = run_govrag(["rag", "measure", "--questions", str(file)], env=env, timeout=30)
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("error: POSTGRES_PASSWORD is not set")
    assert result.stdout == ""
    assert "Traceback" not in result.stdout + result.stderr
