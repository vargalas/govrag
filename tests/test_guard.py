"""The stand-in marker and the refusals (plan 02-02, Task 1).

The guard's own error for a payload it cannot read is tested here too (plan 05-08, Task 2).
"""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import inspect
import json
import threading
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from pydantic import BaseModel

from govrag.guard import (
    STAND_IN_FINGERPRINT,
    STAND_IN_HEADER,
    STAND_IN_MODEL,
    StandInError,
    UnreadablePayload,
    carries_stand_in_marker,
    check_reply_origin,
    is_file_path,
    refuse_stand_in_output,
    reported_model,
)

RECORDED = Path(__file__).parent / "fixtures" / "model_server" / "chat_reply.json"


def _recorded_reply() -> dict:
    return json.loads(RECORDED.read_text(encoding="utf-8"))


class MarkedModel(BaseModel):
    model: str = "govrag-dummy"


@dataclasses.dataclass
class MarkedRecord:
    answer: str
    system_fingerprint: str = "dummy-llm"


def test_the_marker_constants() -> None:
    assert STAND_IN_MODEL == "govrag-dummy"
    assert STAND_IN_FINGERPRINT == "dummy-llm"
    assert STAND_IN_HEADER == "x-govrag-stand-in"


MARKED = {
    "model field": {"model": "govrag-dummy"},
    "nested fingerprint": {"meta": {"system_fingerprint": "dummy-llm"}},
    "last of a list": [{"model": "google/gemma-4-26b-a4b-it"}, {"model": "govrag-dummy"}],
    "JSON text": json.dumps({"model": "govrag-dummy"}),
    "JSON bytes": json.dumps({"model": "govrag-dummy"}).encode(),
    "mapping key": {"govrag-dummy": 1},
    "upper case": {"model": "GOVRAG-DUMMY"},
    "pydantic model": MarkedModel(),
    "dataclass": MarkedRecord(answer="text"),
    "tuple": ("a", "dummy-llm"),
    "set": {"a", "govrag-dummy"},
}


@pytest.mark.parametrize("payload", MARKED.values(), ids=MARKED.keys())
def test_marked_payloads_are_recognised(payload: object) -> None:
    assert carries_stand_in_marker(payload) is True


UNMARKED = {
    "recorded reply": _recorded_reply(),
    "real model": {"model": "google/gemma-4-26b-a4b-it", "system_fingerprint": None},
    "None": None,
    "zero": 0,
    "empty text": "",
    "empty list": [],
    "dataclass class": MarkedRecord,
    "pydantic class": MarkedModel,
}


@pytest.mark.parametrize("payload", UNMARKED.values(), ids=UNMARKED.keys())
def test_unmarked_payloads_pass(payload: object) -> None:
    assert carries_stand_in_marker(payload) is False


def test_marked_output_is_refused_without_showing_the_payload() -> None:
    payload = {"model": "govrag-dummy", "answer": "SENTINEL-ANSWER-TEXT"}
    with pytest.raises(StandInError) as excinfo:
        refuse_stand_in_output(payload, what="evaluation results")
    assert "evaluation results" in str(excinfo.value)
    assert "SENTINEL-ANSWER-TEXT" not in str(excinfo.value)
    assert refuse_stand_in_output(_recorded_reply(), what="evaluation results") is None


def test_the_refusal_has_no_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    assert list(inspect.signature(refuse_stand_in_output).parameters) == ["payload", "what"]
    monkeypatch.setenv("GOVRAG_PROFILE", "test")
    with pytest.raises(StandInError):
        refuse_stand_in_output({"model": "govrag-dummy"}, what="load results")


def _write_result(payload: object, path: Path) -> None:
    refuse_stand_in_output(payload, what="test results")
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_a_writer_that_calls_the_guard_first_writes_nothing_for_marked_output(
    tmp_path: Path,
) -> None:
    marked, real = tmp_path / "marked.json", tmp_path / "real.json"
    with pytest.raises(StandInError):
        _write_result({"model": "govrag-dummy"}, marked)
    _write_result(_recorded_reply(), real)
    assert not marked.exists()
    assert real.exists()


@pytest.mark.parametrize(
    ("model", "fingerprint"), [("govrag-dummy", None), ("some-model", "dummy-llm")]
)
def test_a_marked_reply_stops_a_run_outside_the_test_profile(
    model: str, fingerprint: str | None
) -> None:
    with pytest.raises(StandInError, match="identifies itself as a stand-in"):
        check_reply_origin(model=model, system_fingerprint=fingerprint, profile="dev")
    assert check_reply_origin(model=model, system_fingerprint=fingerprint, profile="test") is None


def test_a_real_reply_passes_in_both_profiles() -> None:
    reply = _recorded_reply()
    for profile in ("dev", "test"):
        assert (
            check_reply_origin(
                model=reply["model"],
                system_fingerprint=reply["system_fingerprint"],
                profile=profile,
            )
            is None
        )
    assert check_reply_origin(model=None, system_fingerprint=None, profile="dev") is None


# --- the model name of a reply: a file path never goes into a log or a record ---------------------
# A local model server reports the path of its model file as the model name. The paths below are
# built from parts, so that no home path stands in this file.

ASKED = "google/gemma-4-26b-a4b-it"
MODEL_FILE = "/".join(["", "Users", "reviewer", ".docker", "models", "0f3a", "model.gguf"])
FILE_PATHS = {
    "absolute": MODEL_FILE,
    "root": "/",
    "home": "~/.docker/models/model.gguf",
    "drive and slash": "C:/models/model.gguf",
    "drive and backslash": "D:" + "\\" + "models" + "\\" + "model.gguf",
    "small drive letter": "e:/m",
}
MODEL_NAMES = [
    ASKED,
    "baai/bge-m3",
    "BAAI/bge-m3",
    "hf.co/org/model:Q4_K_M",
    "ai/gemma3:latest",
    "govrag-dummy",
    "c:model",
    "",
]


@pytest.mark.parametrize("text", FILE_PATHS.values(), ids=FILE_PATHS.keys())
def test_text_that_starts_like_a_file_path_is_one(text: str) -> None:
    assert is_file_path(text)
    assert reported_model(text, ASKED) == ASKED


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_a_model_name_is_not_a_file_path_and_stays_as_it_is(name: str) -> None:
    assert not is_file_path(name)
    assert reported_model(name, ASKED) == name


@pytest.mark.parametrize("value", [None, 5, b"/models/m.gguf", ["/models/m.gguf"]])
def test_a_value_that_is_no_text_is_no_file_path_and_stays_as_it_is(value: object) -> None:
    assert not is_file_path(value)
    assert reported_model(value, ASKED) is value


@pytest.mark.parametrize("marker", [STAND_IN_MODEL, STAND_IN_FINGERPRINT, "GOVRAG-DUMMY"])
def test_a_file_path_with_the_stand_in_marker_is_not_replaced_so_that_every_check_sees_it(
    marker: str,
) -> None:
    # The stand-in decisions read the name as the reply reported it, and the writers read the
    # record that holds it: a path that carries the marker is kept, so none of them loses it.
    marked = "/".join(["", "models", marker, "model.gguf"])
    assert is_file_path(marked)
    assert reported_model(marked, ASKED) == marked
    assert carries_stand_in_marker(reported_model(marked, ASKED))
    with pytest.raises(StandInError):
        check_reply_origin(model=marked, system_fingerprint=None, profile="dev")


# --- several typed objects in one payload (review C1), objects the walk must open (M5) ------------

REAL = "google/gemma-4-26b-a4b-it"


class Answer(BaseModel):
    question_number: int = 1
    model: str = REAL
    system_fingerprint: str | None = None
    text: str = "An answer."


class RunSettings(BaseModel):
    profile: str = "dev"
    chat_model: str = REAL
    top_k: int = 5


@dataclasses.dataclass
class AnswerRecord:
    question_number: int = 1
    model: str = REAL
    system_fingerprint: str | None = None
    text: str = "An answer."


@dataclasses.dataclass
class SettingsRecord:
    profile: str = "dev"
    chat_model: str = REAL


def _marked(number: int = 1) -> Answer:
    return Answer(
        question_number=number, model=STAND_IN_MODEL, system_fingerprint=STAND_IN_FINGERPRINT
    )


def _marked_record(number: int = 1) -> AnswerRecord:
    return AnswerRecord(
        question_number=number, model=STAND_IN_MODEL, system_fingerprint=STAND_IN_FINGERPRINT
    )


def _real(numbers: range) -> list[Answer]:
    return [Answer(question_number=number) for number in numbers]


SEVERAL_TYPED: dict[str, Callable[[], object]] = {
    "marked model, then unmarked model": lambda: [_marked(), Answer()],
    "unmarked model, then marked model": lambda: [Answer(), _marked()],
    "marked, unmarked, unmarked": lambda: [_marked(), Answer(), Answer()],
    "ten answers, the first a stand-in": lambda: [_marked(), *_real(range(2, 11))],
    "ten answers, the fifth a stand-in": lambda: [
        *_real(range(1, 5)),
        _marked(5),
        *_real(range(6, 11)),
    ],
    "marked answers, then settings": lambda: {
        "answers": [_marked(1), _marked(2), _marked(3)],
        "settings": RunSettings(),
    },
    "settings, then marked answers": lambda: {
        "settings": RunSettings(),
        "answers": [_marked(1), _marked(2), _marked(3)],
    },
    "one stand-in among real answers, settings last": lambda: {
        "answers": [Answer(question_number=1), _marked(2), Answer(question_number=3)],
        "settings": RunSettings(),
    },
    "dataclasses: marked, then unmarked": lambda: [_marked_record(), AnswerRecord()],
    "dataclasses: marked answers and settings": lambda: {
        "answers": [_marked_record(1), _marked_record(2), _marked_record(3)],
        "settings": SettingsRecord(),
    },
    "marked dataclass, then unmarked model": lambda: [_marked_record(), Answer()],
    "marked model, then unmarked dataclass": lambda: [_marked(), AnswerRecord()],
    "tuple: marked model, unmarked model": lambda: (_marked(), Answer()),
}


@pytest.mark.parametrize("build", SEVERAL_TYPED.values(), ids=SEVERAL_TYPED.keys())
def test_a_payload_with_several_typed_objects_is_recognised_every_time(
    build: Callable[[], object],
) -> None:
    # Review C1: a walk that remembers objects by id() alone takes a freed temporary's address
    # for an object it has seen, and skips every typed object after the first unmarked one.
    assert [carries_stand_in_marker(build()) for _ in range(50)] == [True] * 50
    with pytest.raises(StandInError):
        refuse_stand_in_output(build(), what="evaluation results")


def test_several_real_typed_objects_pass() -> None:
    payload = {
        "answers": _real(range(1, 11)),
        "settings": RunSettings(),
        "records": [AnswerRecord(), SettingsRecord()],
    }
    assert carries_stand_in_marker(payload) is False


class PlainAnswer:
    """Neither a pydantic model nor a dataclass."""

    def __init__(self, model: str) -> None:
        self.model = model


class SlottedAnswer:
    __slots__ = ("model",)

    def __init__(self, model: str) -> None:
        self.model = model


@pytest.mark.parametrize("kind", [PlainAnswer, SlottedAnswer], ids=["plain object", "slots"])
def test_an_object_is_opened_not_judged_by_its_text(kind: type) -> None:
    # Review M5: str() of such an object reads "<… object at 0x…>" and never shows the marker.
    assert carries_stand_in_marker([kind(STAND_IN_MODEL)]) is True
    assert carries_stand_in_marker([kind(REAL)]) is False


@pytest.mark.parametrize(
    "payload",
    [{"lock": threading.Lock()}, (text for text in [STAND_IN_MODEL])],
    ids=["lock", "generator"],
)
def test_a_value_the_walk_cannot_open_is_refused_not_passed(payload: object) -> None:
    with pytest.raises(TypeError, match="cannot look inside a value of type") as excinfo:
        carries_stand_in_marker(payload)
    assert STAND_IN_MODEL not in str(excinfo.value)


# --- the guard's own error for a payload it cannot read (plan 05-08, Task 2; 04-REVIEW.md, N-8) --


@pytest.mark.parametrize(
    ("payload", "type_name"),
    [({"lock": threading.Lock()}, "lock"), ((text for text in [STAND_IN_MODEL]), "generator")],
    ids=["lock", "generator"],
)
def test_8_the_walk_refuses_a_value_it_cannot_open_with_its_own_error(
    payload: object, type_name: str
) -> None:
    assert issubclass(UnreadablePayload, TypeError)
    with pytest.raises(UnreadablePayload) as excinfo:
        carries_stand_in_marker(payload)
    assert excinfo.value.type_name == type_name
    assert str(excinfo.value) == (
        f"the stand-in check cannot look inside a value of type {type_name}; pass plain data"
    )


def test_9_the_plain_words_name_the_type_and_whose_defect_it_is_and_nothing_of_the_value() -> None:
    sentinel = "SENTINEL-PAYLOAD-WORD-0009"
    with pytest.raises(UnreadablePayload) as excinfo:
        carries_stand_in_marker({"answer": (word for word in [sentinel])})
    words = excinfo.value.in_plain_words()
    assert words == (
        "the stand-in check could not read a value of type generator, so the result was refused. "
        "This is a defect in GovRAG, not in the input."
    )
    assert "\n" not in words
    assert sentinel not in words
    assert sentinel not in str(excinfo.value)


def test_10_a_writer_stops_at_a_payload_the_walk_cannot_open(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    with pytest.raises(UnreadablePayload):
        _write_result({"lock": threading.Lock()}, path)
    assert not path.exists()


def test_common_plain_values_pass() -> None:
    payload = {
        "when": datetime.datetime(2026, 12, 12, 1, 30, tzinfo=datetime.UTC),
        "day": datetime.date(2026, 12, 12),
        "took": datetime.timedelta(seconds=3),
        "cost": decimal.Decimal("0.00000219"),
        "id": uuid.UUID(int=1),
        "file": Path("results.json"),
        "pair": 1 + 2j,
    }
    assert carries_stand_in_marker(payload) is False


class LabelledTable:
    """Iterates its column labels only, as a data frame does; the cells sit elsewhere."""

    def __init__(self, cells: dict[str, list[str]]) -> None:
        self._cells = cells

    def __len__(self) -> int:
        return len(self._cells)

    def __iter__(self) -> Iterator[str]:
        return iter(self._cells)

    def __contains__(self, label: object) -> bool:
        return label in self._cells


@pytest.mark.parametrize(
    "payload",
    [
        [LabelledTable({"model": [REAL, STAND_IN_MODEL]})],
        {"error": ValueError(STAND_IN_MODEL)},
    ],
    ids=["table that iterates its labels", "exception message"],
)
def test_an_unknown_kind_of_value_is_never_passed_on_its_labels_alone(payload: object) -> None:
    # Advisor on review M5: a generic collection walk saw the labels only, and an object walk by
    # vars() alone lost what str() used to show.
    assert carries_stand_in_marker(payload) is True
