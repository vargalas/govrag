"""The retrieval measurement of ``govrag rag measure`` (plan 04-07; D4-12, D4-15).

``measure`` embeds the texts of all questions with one call, searches once with the first vector
to warm the connection and the database up (not timed; the result is discarded), then times
``store.search`` alone for each question with ``clock``: the time of the database search, not of
the model call. A question's rank is the position, from 1, of the first candidate from its
expected page among the ``top_k`` nearest chunks; a question whose page is not among them has no
rank.

The proposed floor (D4-15): the lowest similarity of an expected page among the answerable
questions whose rank is at most ``max_passages``, minus ``FLOOR_MARGIN``, rounded down to two
decimals. So every answerable question that reached its page keeps it. An outside question
"returns nothing" when its highest similarity is below the floor; without a floor, only when no
candidate came back.

What this module returns, prints and writes holds numbers and ids, never a question's text; a
``QuestionsError`` names a question by its number. ``write_measurement`` passes the payload
through the stand-in guard before it opens the file. The module imports no LangGraph.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from govrag.guard import refuse_stand_in_output

if TYPE_CHECKING:
    from govrag.ingestion.identity import IndexIdentity
    from govrag.ingestion.origins import ReplyOrigin
    from govrag.rag.nodes import RagSettings
    from govrag.rag.schemas import Candidate
    from govrag.rag.store import IndexRecord

FORMAT = 1
FLOOR_MARGIN = 0.02
WHAT = "the retrieval measurement"
NO_MODEL = "no reported model"

_SOURCE_ID = re.compile(r"p[0-9]{2}")
_FILE_KEYS = frozenset({"format", "answerable", "outside"})
_ANSWERABLE_KEYS = frozenset({"number", "question", "expected_source_id"})
_OUTSIDE_KEYS = frozenset({"number", "question"})


class QuestionsError(Exception):
    """The questions file cannot be read or breaks its format; a question is named by number."""


class MeasurementNotWritten(Exception):
    """The measurement file cannot be written."""


@dataclass(frozen=True)
class Question:
    number: int
    text: str
    expected_source_id: str | None  # None: outside the corpus


@dataclass(frozen=True)
class QuestionResult:
    number: int
    expected_source_id: str | None
    rank: int | None  # of the first candidate from the expected page, from 1
    expected_similarity: float | None  # that candidate's similarity
    top_source_id: str | None
    top_similarity: float | None
    search_ms: float


@dataclass(frozen=True)
class Measurement:
    results: tuple[QuestionResult, ...]
    top_k: int
    max_passages: int
    answerable: int
    first: int
    in_top_n: int
    in_top_k: int
    outside: int
    outside_highest_similarity: float | None
    lowest_expected_similarity: float | None
    lowest_expected_number: int | None
    proposed_floor: float | None
    outside_returning_nothing: int
    p50_ms: float
    p95_ms: float


class _Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class _Store(Protocol):
    def search(
        self, vector: Sequence[float], *, k: int, source_ids: Sequence[str] | None = None
    ) -> list[Candidate]: ...


# --- the questions file ---------------------------------------------------------------------------


def load_questions(path: str | Path) -> tuple[Question, ...]:
    """The questions of the file at ``path``, format 1, in number order; else ``QuestionsError``.

    ``{"format": 1, "answerable": [{"number", "question", "expected_source_id"}, …],
    "outside": [{"number", "question"}, …]}``: numbers are whole numbers of at least 1, each used
    once; an expected source id is ``p`` and two digits; no question is blank.
    """
    path = Path(path)
    where = f"the questions file {path}"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise QuestionsError(f"{where} does not exist") from None
    except OSError:
        raise QuestionsError(f"{where} cannot be read") from None
    except (ValueError, RecursionError):  # not UTF-8, or not JSON; the decoder's text stays out
        raise QuestionsError(f"{where} is not JSON in UTF-8") from None
    if not isinstance(data, dict):
        raise QuestionsError(f"{where} holds no JSON object")
    if not set(data) <= _FILE_KEYS:
        raise QuestionsError(f"{where} has a key other than format, answerable and outside")
    file_format = data.get("format")
    if type(file_format) is not int or file_format != FORMAT:
        raise QuestionsError(f"{where} is not of format {FORMAT}")
    questions: list[Question] = []
    for key, outside in (("answerable", False), ("outside", True)):
        entries = data.get(key)
        if not isinstance(entries, list):
            raise QuestionsError(f"{where} has no list {key}")
        questions.extend(
            _question(entry, key=key, outside=outside, where=where) for entry in entries
        )
    if not questions:
        raise QuestionsError(f"{where} holds no question")
    seen: set[int] = set()
    for question in questions:
        if question.number in seen:
            raise QuestionsError(f"{where}: question {question.number} is used twice")
        seen.add(question.number)
    return tuple(sorted(questions, key=lambda question: question.number))


def _question(entry: object, *, key: str, outside: bool, where: str) -> Question:
    if not isinstance(entry, dict):
        raise QuestionsError(f"{where}: an entry of {key} is not an object")
    number = entry.get("number")
    if type(number) is not int or number < 1:
        raise QuestionsError(f"{where}: an entry of {key} has no number of 1 or more")
    name = f"{where}: question {number}"
    if outside and "expected_source_id" in entry:
        raise QuestionsError(f"{name} is an outside question and has an expected source id")
    if not outside and "expected_source_id" not in entry:
        raise QuestionsError(f"{name} has no expected source id")
    allowed = _OUTSIDE_KEYS if outside else _ANSWERABLE_KEYS
    if not set(entry) <= allowed:
        raise QuestionsError(f"{name} has a key other than {', '.join(sorted(allowed))}")
    text = entry.get("question")
    if not isinstance(text, str) or not text.strip():
        raise QuestionsError(f"{name} is empty or blank")
    expected = None
    if not outside:
        expected = entry["expected_source_id"]
        if not (isinstance(expected, str) and _SOURCE_ID.fullmatch(expected)):
            raise QuestionsError(f"{name}: the expected source id is not p and two digits")
    return Question(number=number, text=text, expected_source_id=expected)


# --- one question, the floor and the timing -------------------------------------------------------


def result_for(
    question: Question, candidates: Sequence[Candidate], *, search_ms: float
) -> QuestionResult:
    """The rank and similarity of the expected page among ``candidates``, and the top one."""
    rank: int | None = None
    expected_similarity: float | None = None
    if question.expected_source_id is not None:
        for place, candidate in enumerate(candidates, start=1):
            if candidate["source_id"] == question.expected_source_id:
                rank, expected_similarity = place, float(candidate["similarity"])
                break
    top = candidates[0] if candidates else None
    return QuestionResult(
        number=question.number,
        expected_source_id=question.expected_source_id,
        rank=rank,
        expected_similarity=expected_similarity,
        top_source_id=None if top is None else top["source_id"],
        top_similarity=None if top is None else float(top["similarity"]),
        search_ms=search_ms,
    )


def _reached(results: Iterable[QuestionResult], max_passages: int) -> list[QuestionResult]:
    """The answerable results whose expected page is in the top ``max_passages``."""
    return [
        result
        for result in results
        if result.expected_source_id is not None
        and result.rank is not None
        and result.rank <= max_passages
        and result.expected_similarity is not None
    ]


def propose_floor(results: Iterable[QuestionResult], *, max_passages: int) -> float | None:
    """The lowest expected similarity within ``max_passages``, minus 0.02, rounded down to two
    decimals; ``None`` when no answerable question reached its page there (D4-15)."""
    similarities = [
        result.expected_similarity
        for result in _reached(results, max_passages)
        if result.expected_similarity is not None
    ]
    if not similarities:
        return None
    return math.floor(round((min(similarities) - FLOOR_MARGIN) * 100, 6)) / 100


def percentile(values: Iterable[float], q: float) -> float:
    """The ``q``-th percentile of ``values`` by nearest rank."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("a percentile needs at least one value")
    if not 0 < q <= 100:
        raise ValueError("q must be above 0 and at most 100")
    rank = max(1, math.ceil(round(q * len(ordered) / 100, 9)))
    return float(ordered[rank - 1])


def _returns_nothing(result: QuestionResult, floor: float | None) -> bool:
    if result.top_similarity is None:
        return True
    return floor is not None and result.top_similarity < floor


# --- the measurement ------------------------------------------------------------------------------


def measure(
    questions: Sequence[Question],
    *,
    embedder: _Embedder,
    store: _Store,
    settings: RagSettings,
    clock: Callable[[], float] = time.perf_counter,
) -> Measurement:
    """Embed all questions with one call, warm up with one untimed search, then time one search
    per question; the ranks, the counts, the proposed floor and the percentiles."""
    questions = tuple(questions)
    if not questions:
        raise QuestionsError("there is no question to measure")
    vectors = embedder.embed_documents([question.text for question in questions])
    if len(vectors) != len(questions):
        raise ValueError(f"the embedder gave {len(vectors)} vectors for {len(questions)} texts")
    store.search(vectors[0], k=settings.top_k)  # the warm-up: not timed, its result discarded
    results = []
    for question, vector in zip(questions, vectors, strict=True):
        started = clock()
        candidates = store.search(vector, k=settings.top_k)
        search_ms = (clock() - started) * 1000.0
        results.append(result_for(question, candidates, search_ms=search_ms))
    return _summarise(tuple(results), top_k=settings.top_k, max_passages=settings.max_passages)


def _summarise(
    results: tuple[QuestionResult, ...], *, top_k: int, max_passages: int
) -> Measurement:
    answerable = [result for result in results if result.expected_source_id is not None]
    outside = [result for result in results if result.expected_source_id is None]
    reached = _reached(answerable, max_passages)
    lowest = min(
        (
            (result.expected_similarity, result.number)
            for result in reached
            if result.expected_similarity is not None
        ),
        default=None,
    )
    floor = propose_floor(results, max_passages=max_passages)
    highest = [result.top_similarity for result in outside if result.top_similarity is not None]
    times = [result.search_ms for result in results]
    return Measurement(
        results=results,
        top_k=top_k,
        max_passages=max_passages,
        answerable=len(answerable),
        first=sum(1 for result in answerable if result.rank == 1),
        in_top_n=len(reached),
        in_top_k=sum(
            1 for result in answerable if result.rank is not None and result.rank <= top_k
        ),
        outside=len(outside),
        outside_highest_similarity=max(highest, default=None),
        lowest_expected_similarity=None if lowest is None else lowest[0],
        lowest_expected_number=None if lowest is None else lowest[1],
        proposed_floor=floor,
        outside_returning_nothing=sum(1 for result in outside if _returns_nothing(result, floor)),
        p50_ms=percentile(times, 50),
        p95_ms=percentile(times, 95),
    )


# --- the lines and the written measurement --------------------------------------------------------


def _count(number: int, one: str, many: str | None = None) -> str:
    return f"{number} {one if number == 1 else (many or one + 's')}"


def _similarity(value: float | None) -> str:
    return "none" if value is None else f"{value:.3f}"


def _question_line(result: QuestionResult, *, top_k: int) -> str:
    name = f"q{result.number:02d}"
    if result.expected_source_id is None:
        if result.top_source_id is None:
            return f"{name} outside: no candidate"
        return (
            f"{name} outside: top {result.top_source_id}, "
            f"similarity {_similarity(result.top_similarity)}"
        )
    if result.rank is None:
        return f"{name} expected {result.expected_source_id}: not in the top {top_k}"
    return (
        f"{name} expected {result.expected_source_id}: rank {result.rank}, "
        f"similarity {_similarity(result.expected_similarity)}"
    )


def measurement_lines(
    measurement: Measurement,
    *,
    described: str,
    record: IndexRecord,
    questions_model: str | None,
) -> list[str]:
    """The lines of ``govrag rag measure``: the index, the models, one line per question, then
    the summary; numbers and ids only. ``questions_model`` is the model the question embeddings
    reported (``one_model``)."""
    m = measurement
    index_models = ", ".join(record.reported_models) or NO_MODEL
    lines = [
        f"index: {described} (id {record.index_id}, {_count(record.chunks, 'chunk')})",
        f"models: questions embedded by {questions_model or NO_MODEL}; "
        f"index built with {index_models}",
    ]
    lines += [_question_line(result, top_k=m.top_k) for result in m.results]
    lines.append(
        f"answerable: {_count(m.answerable, 'question')}; expected page first for {m.first}, "
        f"in the top {m.max_passages} for {m.in_top_n}, in the top {m.top_k} for {m.in_top_k}"
    )
    lines.append(
        f"outside: {_count(m.outside, 'question')}; "
        f"highest similarity {_similarity(m.outside_highest_similarity)}"
    )
    if m.proposed_floor is None:
        lines.append(f"floor: no expected page in the top {m.max_passages}; no floor is proposed")
    else:
        floor = m.proposed_floor
        kept = sum(
            1
            for result in _reached(m.results, m.max_passages)
            if result.expected_similarity is not None and result.expected_similarity >= floor
        )
        lines.append(
            f"floor: lowest similarity of an expected page in the top {m.max_passages} is "
            f"{_similarity(m.lowest_expected_similarity)} (q{m.lowest_expected_number:02d}); "
            f"proposed floor {floor:.2f}"
        )
        lines.append(
            f"with the floor {floor:.2f}: {kept} of {m.answerable} answerable questions keep "
            f"their expected page; {m.outside_returning_nothing} of {m.outside} outside "
            "questions return nothing"
        )
    lines.append(
        f"database search alone: p50 {m.p50_ms:.1f} ms, p95 {m.p95_ms:.1f} ms over "
        f"{_count(len(m.results), 'query', 'queries')}, exact search over "
        f"{_count(record.chunks, 'chunk')}"
    )
    return lines


def measurement_payload(
    measurement: Measurement,
    *,
    identity: IndexIdentity,
    record: IndexRecord,
    origins: Iterable[ReplyOrigin],
    date: str,
) -> dict[str, Any]:
    """The measurement as plain data, for ``--out``; each reported pair with its calls (D4-29)."""
    m = measurement
    return {
        "format": FORMAT,
        "date": date,
        "identity": asdict(identity),
        "chunks": record.chunks,
        "corpus_hash": record.corpus_hash,
        "reported": [
            {
                "model": origin.model,
                "system_fingerprint": origin.system_fingerprint,
                "calls": origin.calls,
            }
            for origin in origins
        ],
        "index_reported_models": list(record.reported_models),
        "top_k": m.top_k,
        "max_passages": m.max_passages,
        "questions": [asdict(result) for result in m.results],
        "answerable": m.answerable,
        "first": m.first,
        "in_top_n": m.in_top_n,
        "in_top_k": m.in_top_k,
        "outside": m.outside,
        "outside_highest_similarity": m.outside_highest_similarity,
        "lowest_expected_similarity": m.lowest_expected_similarity,
        "lowest_expected_number": m.lowest_expected_number,
        "proposed_floor": m.proposed_floor,
        "outside_returning_nothing": m.outside_returning_nothing,
        "search_ms": {"p50": m.p50_ms, "p95": m.p95_ms, "queries": len(m.results)},
    }


def write_measurement(path: str | Path, payload: Mapping[str, Any]) -> None:
    """The stand-in guard first, then the file: JSON with indent 2 and a final newline."""
    refuse_stand_in_output(payload, what=WHAT)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path = Path(path)
    try:
        path.write_text(text, encoding="utf-8")
    except OSError as error:
        reason = error.strerror or "the system refused the write"
        raise MeasurementNotWritten(
            f"the measurement cannot be written to {path}: {reason}"
        ) from None
