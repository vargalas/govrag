"""The fictitious records of data/records (plan 05-01, Task 1, tests 7 to 12).

Default suite (D5-14). A record is a committed file with exactly eight keys, labelled synthetic,
holding no name of anyone, and reached by its id in the mapping that ``load_records`` returns.
Each rule of the loader is shown on a file in a temporary folder; its error names the file and
the rule and never quotes a value of the file, which a sentinel value in each bad field shows.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import pytest

from govrag.agent.records import (
    Record,
    RecordError,
    data_root,
    departments_file,
    load_records,
    records_folder,
)

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "data" / "records"
KEYS = ["record_id", "synthetic", "label", "case", "route", "born_in", "date_of_birth", "documents"]
# The plan's table of the three records, word for word.
EXPECTED: dict[str, dict[str, Any]] = {
    "R-01": {
        "record_id": "R-01",
        "synthetic": True,
        "label": "Fictitious application 1: first adult passport, paper form,"
        " applicant born in the UK in 1990",
        "case": "first_adult_passport",
        "route": "paper",
        "born_in": "uk",
        "date_of_birth": "1990-05-14",
        "documents": ["birth_or_adoption_certificate", "printed_photos"],
    },
    "R-02": {
        "record_id": "R-02",
        "synthetic": True,
        "label": "Fictitious application 2: first adult passport, paper form,"
        " applicant born in the UK in 1975",
        "case": "first_adult_passport",
        "route": "paper",
        "born_in": "uk",
        "date_of_birth": "1975-03-02",
        "documents": ["birth_or_adoption_certificate", "printed_photos"],
    },
    "R-03": {
        "record_id": "R-03",
        "synthetic": True,
        "label": "Fictitious application 3: first adult passport, paper form,"
        " applicant born in the UK in 1975, complete",
        "case": "first_adult_passport",
        "route": "paper",
        "born_in": "uk",
        "date_of_birth": "1975-03-02",
        "documents": ["birth_or_adoption_certificate", "printed_photos", "countersignatory_part"],
    },
}
SENTINEL = "zz-sentinel-" + "value-of-the-file"


def write(folder: Path, name: str, data: object) -> Path:
    path = folder / name
    text = data if isinstance(data, str) else json.dumps(data, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def valid(record_id: str = "R-04") -> dict[str, Any]:
    """A record that keeps every rule, as the file ``<record_id>.json``."""
    record = json.loads(json.dumps(EXPECTED["R-01"]))
    record["record_id"] = record_id
    return record


def changed(**changes: Any) -> dict[str, Any]:
    return valid() | changes


def without(key: str) -> dict[str, Any]:
    record = valid()
    del record[key]
    return record


# --- test 7: the three committed records ----------------------------------------------------------


def test_7_the_committed_folder_holds_r01_r02_and_r03() -> None:
    records = load_records(RECORDS)
    assert list(records) == ["R-01", "R-02", "R-03"]
    for record_id, record in records.items():
        expected = EXPECTED[record_id]
        assert isinstance(record, Record)
        assert record.record_id == record_id
        assert record.synthetic is True
        assert record.label == expected["label"]
        assert record.label.startswith("Fictitious application")
        assert (record.case, record.route, record.born_in) == (
            expected["case"],
            expected["route"],
            expected["born_in"],
        )
        assert record.date_of_birth == datetime.date.fromisoformat(expected["date_of_birth"])
        assert record.documents == tuple(expected["documents"])


# --- test 8: as_dict is the file ------------------------------------------------------------------


def test_8_as_dict_gives_the_files_keys_and_the_file_equals_it() -> None:
    for record_id, record in load_records(RECORDS).items():
        as_dict = record.as_dict()
        assert list(as_dict) == KEYS
        assert as_dict["date_of_birth"] == record.date_of_birth.isoformat()
        assert isinstance(as_dict["date_of_birth"], str)
        assert isinstance(as_dict["documents"], list)
        text = (RECORDS / f"{record_id}.json").read_text(encoding="utf-8")
        assert json.loads(text) == as_dict
        # Two spaces of indentation, the keys in the order of the plan's table, a final newline.
        assert text == json.dumps(as_dict, indent=2) + "\n"


# --- test 9: each rule of a record file -----------------------------------------------------------

# Each case: the file's content, a word of the rule its error must name, and a value of the file
# that the error must not quote.
REFUSED = [
    pytest.param(changed(name=SENTINEL), "eight keys", SENTINEL, id="a-ninth-key"),
    pytest.param(without("born_in"), "eight keys", SENTINEL, id="a-missing-key"),
    pytest.param(changed(synthetic=False), "synthetic", "false", id="synthetic-false"),
    pytest.param(changed(synthetic=SENTINEL), "synthetic", SENTINEL, id="synthetic-as-text"),
    pytest.param(changed(record_id="R-05"), "file's name", "R-05", id="record-id-not-the-stem"),
    pytest.param(changed(record_id=SENTINEL), "R- and two digits", SENTINEL, id="record-id-other"),
    pytest.param(changed(record_id="R-4"), "R- and two digits", "R-4", id="record-id-one-digit"),
    pytest.param(changed(record_id=4), "R- and two digits", SENTINEL, id="record-id-a-number"),
    pytest.param(changed(case=SENTINEL), "case", SENTINEL, id="case-outside-the-list"),
    pytest.param(changed(case=[SENTINEL]), "case", SENTINEL, id="case-a-list"),
    pytest.param(changed(route=SENTINEL), "route", SENTINEL, id="route-outside-the-list"),
    pytest.param(changed(born_in=SENTINEL), "born_in", SENTINEL, id="place-outside-the-list"),
    pytest.param(
        changed(date_of_birth="14/05/" + "1990"), "ISO date", "14/05/", id="date-day-month-year"
    ),
    pytest.param(
        changed(date_of_birth="1990" + "0514"), "ISO date", "19900514", id="date-basic-form"
    ),
    pytest.param(changed(date_of_birth="1990-W20-1"), "ISO date", "W20", id="date-week-form"),
    pytest.param(changed(date_of_birth="1990-13-01"), "ISO date", "1990-13", id="date-month-13"),
    pytest.param(changed(date_of_birth=19900514), "ISO date", "19900514", id="date-a-number"),
    pytest.param(
        changed(documents=["printed_photos", SENTINEL]),
        "vocabulary",
        SENTINEL,
        id="type-outside-the-vocabulary",
    ),
    pytest.param(
        changed(documents=["printed_photos", "printed_photos"]),
        "twice",
        "printed_photos",
        id="type-twice",
    ),
    pytest.param(changed(documents=SENTINEL), "list", SENTINEL, id="documents-not-a-list"),
    pytest.param(changed(label=SENTINEL), "Fictitious application", SENTINEL, id="label-other"),
    pytest.param(changed(label=7), "Fictitious application", SENTINEL, id="label-a-number"),
    pytest.param([valid()], "JSON object", "first_adult_passport", id="not-an-object"),
    pytest.param("{" + SENTINEL, "JSON object", SENTINEL, id="not-json"),
]


@pytest.mark.parametrize(("data", "rule", "value"), REFUSED)
def test_9_a_record_that_breaks_a_rule_is_refused(
    tmp_path: Path, data: object, rule: str, value: str
) -> None:
    write(tmp_path, "R-04.json", data)
    with pytest.raises(RecordError) as caught:
        load_records(tmp_path)
    message = str(caught.value)
    assert message.startswith("R-04.json: "), message
    assert rule in message, message
    assert value not in message, message
    assert EXPECTED["R-01"]["label"] not in message


def test_9_the_valid_record_of_the_refusals_is_loaded(tmp_path: Path) -> None:
    write(tmp_path, "R-04.json", valid())
    assert load_records(tmp_path)["R-04"].as_dict() == valid()


# --- test 10: the folder --------------------------------------------------------------------------


def test_10_a_folder_without_a_record_or_missing_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    readme_only = tmp_path / "readme-only"
    readme_only.mkdir()
    (readme_only / "README.md").write_text("Fictitious records.\n", encoding="utf-8")
    a_file = write(tmp_path, "R-05.json", valid("R-05"))
    for folder in (empty, readme_only, tmp_path / "missing", a_file):
        with pytest.raises(RecordError):
            load_records(folder)


def test_10_a_file_other_than_json_and_a_folder_inside_are_ignored(tmp_path: Path) -> None:
    folder = tmp_path / "records"
    folder.mkdir()
    write(folder, "R-04.json", valid())
    (folder / "README.md").write_text("{ not a record\n", encoding="utf-8")
    nested = folder / "nested"
    nested.mkdir()
    write(nested, "R-05.json", "{ not a record")
    # A folder whose name looks like a record's file: glob("*.json") matches it.
    (folder / "R-09.json").mkdir()
    write(folder / "R-09.json", "R-09.json", "{ not a record")
    assert list(load_records(folder)) == ["R-04"]


def test_10_the_records_come_in_the_order_of_the_file_names(tmp_path: Path) -> None:
    for record_id in ("R-12", "R-02", "R-07"):
        write(tmp_path, f"{record_id}.json", valid(record_id))
    assert list(load_records(tmp_path)) == ["R-02", "R-07", "R-12"]


# --- test 11: the folders beside the corpus folder ------------------------------------------------


def test_11_the_data_folders_are_beside_the_corpus_folder(tmp_path: Path) -> None:
    assert data_root("data/corpus") == Path("data")
    assert records_folder("data/corpus") == Path("data/records")
    assert departments_file("data/corpus") == Path("data/lookup/departments.json")
    corpus = tmp_path / "data" / "corpus"
    assert data_root(corpus) == tmp_path / "data"
    assert records_folder(corpus) == tmp_path / "data" / "records"
    assert departments_file(str(corpus)) == tmp_path / "data" / "lookup" / "departments.json"
    assert records_folder(ROOT / "data" / "corpus") == RECORDS


# --- test 12: the committed records hold nothing else ---------------------------------------------


def test_12_the_committed_records_hold_the_eight_keys_and_the_plans_labels() -> None:
    names = sorted(path.name for path in RECORDS.iterdir() if not path.name.startswith("."))
    assert names == ["R-01.json", "R-02.json", "R-03.json", "README.md"]
    for record_id, expected in EXPECTED.items():
        data = json.loads((RECORDS / f"{record_id}.json").read_text(encoding="utf-8"))
        assert list(data) == KEYS
        assert data["label"] == expected["label"]
        assert data == expected
    readme = (RECORDS / "README.md").read_text(encoding="utf-8")
    for phrase in ("fictitious", "no real person", "no name", "src/govrag/agent/vocabulary.py"):
        assert phrase in readme, phrase
    assert "never takes a record's fields from a request" in readme
