"""The requirements table, data/lookup/requirements.json (the document check without a model).

Default suite. The table is hand-made from the text of the stored pages and labelled synthetic,
like the department table. Each row is one requirement of the case ``first_adult_passport``: the
document types of which any one satisfies it, the conditions under which the page requires it,
the chunk of the passage that states it and a short quote of that passage. The rows are tied to
the corpus: the chunk of each row is one that GovRAG's own chunker cuts from ``data/corpus/``, and
the chunk holds the row's quote. Loader errors name the file and the row, never a value.
"""

from __future__ import annotations

import copy
import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from govrag.agent.records import requirements_file
from govrag.agent.requirements import (
    RequirementRow,
    RequirementsTable,
    RequirementsTableError,
    load_requirements,
)
from govrag.agent.vocabulary import CASES, CONDITION_CODES, TYPE_IDS
from govrag.corpus.snapshot import load_snapshot
from govrag.ingestion.chunking import ChunkingRule
from govrag.ingestion.plan import build_corpus_plan, normalise

ROOT = Path(__file__).resolve().parents[2]
TABLE_FILE = ROOT / "data" / "lookup" / "requirements.json"
CORPUS = ROOT / "data" / "corpus"
SENTINEL = "zebrasentinelvalue"

PARENT_GROUP = [
    "parent_uk_birth_certificate",
    "parent_registration_or_naturalisation_certificate",
    "parent_british_passport",
    "parent_immigration_status_evidence",
]
DOCUMENTS = "p01-7d5d31bb4fb2"
PAPER_FORM = "p01-2412143fc97a"
COUNTERSIGNATORY = "p01-25007ec33530"
ONLINE = "p01-b1d1f9ed602b"
# The table's rows, in order: the case, the types, the conditions and the chunk of each.
ROWS = [
    ("first_adult_passport", ["birth_or_adoption_certificate"], ["born_in_uk"], DOCUMENTS),
    (
        "first_adult_passport",
        ["printed_photos"],
        ["born_in_uk", "paper_application"],
        PAPER_FORM,
    ),
    ("first_adult_passport", PARENT_GROUP, ["born_in_uk", "born_after_1982"], DOCUMENTS),
    (
        "first_adult_passport",
        ["countersignatory_part"],
        ["born_in_uk", "paper_application"],
        COUNTERSIGNATORY,
    ),
    (
        "first_adult_passport",
        ["parents_marriage_certificate"],
        ["born_in_uk", "born_after_1982", "parent_document_is_fathers"],
        DOCUMENTS,
    ),
    (
        "first_adult_passport",
        ["digital_photo"],
        ["born_in_uk", "online_application"],
        ONLINE,
    ),
    (
        "first_adult_passport",
        ["identity_confirmed_online"],
        ["born_in_uk", "online_application"],
        ONLINE,
    ),
]

GOOD_ROW: dict[str, Any] = {
    "case": "first_adult_passport",
    "any_of": ["printed_photos"],
    "only_if": ["paper_application"],
    "chunk_id": PAPER_FORM,
    "quote": "2 identical printed passport photos",
}
GOOD: dict[str, Any] = {
    "format": 1,
    "synthetic": True,
    "note": "Hand-made by this project from the text of the stored GOV.UK pages.",
    "rows": [GOOD_ROW],
}


@cache
def _table() -> RequirementsTable:
    return load_requirements(TABLE_FILE)


@cache
def _chunks() -> dict[str, str]:
    """The kept chunks that GovRAG's chunker cuts from the committed corpus, by chunk id."""
    plan = build_corpus_plan(load_snapshot(CORPUS), ChunkingRule())
    return {chunk.chunk_id: chunk.text for page in plan.pages for chunk in page.chunks}


def _written(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "requirements.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _with_row(**changes: Any) -> dict[str, Any]:
    data = copy.deepcopy(GOOD)
    data["rows"][0].update(changes)
    return data


# --- the committed table ----------------------------------------------------------------------


def test_the_committed_table_holds_the_seven_rows_of_the_first_adult_passport() -> None:
    table = _table()
    assert [
        (row.case, list(row.any_of), list(row.only_if), row.chunk_id) for row in table.rows
    ] == ROWS
    assert table.rows_of("first_adult_passport") == table.rows
    assert table.rows_of("adult_renewal") == ()
    assert table.rows_of("first_child_passport") == ()
    assert set(CASES) >= {row.case for row in table.rows}


def test_a_row_becomes_the_item_that_resolve_requirements_reads() -> None:
    row = _table().rows[2]
    item = row.as_item()
    assert item == {
        "any_of": PARENT_GROUP,
        "only_if": ["born_in_uk", "born_after_1982"],
        "chunk_id": DOCUMENTS,
    }
    item["any_of"].append("changed")
    assert list(row.any_of) == PARENT_GROUP


def test_rows_of_an_unknown_case_is_a_key_error() -> None:
    with pytest.raises(KeyError):
        _table().rows_of("not_a_case")
    with pytest.raises(KeyError):
        _table().rows_of(None)  # type: ignore[arg-type]


def test_every_row_has_its_chunk_among_the_chunks_of_the_corpus_and_its_quote_in_it() -> None:
    chunks = _chunks()
    for number, row in enumerate(_table().rows, start=1):
        assert row.chunk_id in chunks, f"row {number}: the chunk is not cut from the corpus"
        assert normalise(row.quote) in normalise(chunks[row.chunk_id]), f"row {number}"
        assert row.chunk_id.startswith("p01-"), f"row {number}"


def test_every_quote_is_short_and_says_what_the_row_needs() -> None:
    needles = {
        1: "birth certificate or adoption certificate",
        2: "printed passport photos",
        3: "either",
        4: "section 10",
        5: "marriage certificate",
        6: "digital photo",
        7: "confirm your identity",
    }
    for number, row in enumerate(_table().rows, start=1):
        assert 0 < len(row.quote) <= 200, f"row {number}"
        assert needles[number] in row.quote, f"row {number}"


def test_the_note_says_the_table_is_hand_made_synthetic_and_for_a_uk_born_applicant() -> None:
    data = json.loads(TABLE_FILE.read_text(encoding="utf-8"))
    assert list(data) == ["format", "synthetic", "note", "rows"]
    assert (data["format"], data["synthetic"]) == (1, True)
    note = data["note"].lower()
    for word in ("hand-made", "not an official", "born or adopted in the uk"):
        assert word in note, word
    for row in data["rows"]:
        assert list(row) == ["case", "any_of", "only_if", "chunk_id", "quote"]


def test_the_requirements_file_is_found_beside_the_corpus_folder() -> None:
    assert requirements_file("data/corpus") == Path("data/lookup/requirements.json")
    assert requirements_file(CORPUS) == TABLE_FILE


# --- the loader --------------------------------------------------------------------------------


def test_a_valid_table_loads(tmp_path: Path) -> None:
    table = load_requirements(_written(tmp_path, GOOD))
    assert isinstance(table, RequirementsTable)
    (row,) = table.rows
    assert isinstance(row, RequirementRow)
    assert (row.case, row.any_of, row.only_if, row.chunk_id) == (
        "first_adult_passport",
        ("printed_photos",),
        ("paper_application",),
        PAPER_FORM,
    )
    assert row.quote == "2 identical printed passport photos"
    assert table.rows_of("first_adult_passport") == (row,)
    assert table.rows_of("adult_renewal") == ()


def test_a_missing_file_is_refused_with_its_path(tmp_path: Path) -> None:
    with pytest.raises(RequirementsTableError, match="there is no requirements table at"):
        load_requirements(tmp_path / "requirements.json")


@pytest.mark.parametrize(
    "text",
    ["", "{not json", "[]", "null", '"text"'],
    ids=["empty", "broken", "list", "null", "str"],
)
def test_a_file_that_is_not_a_json_object_is_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / "requirements.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(RequirementsTableError, match="requirements.json"):
        load_requirements(path)


def test_a_file_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "requirements.json"
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(RequirementsTableError, match="cannot be read as UTF-8"):
        load_requirements(path)


def _top(**changes: Any) -> dict[str, Any]:
    return {**copy.deepcopy(GOOD), **changes}


@pytest.mark.parametrize(
    ("data", "rule"),
    [
        (_top(format=2), "the format must be 1"),
        (_top(format=True), "the format must be 1"),
        (_top(format="1"), "the format must be 1"),
        (_top(synthetic=False), "labelled synthetic"),
        (_top(synthetic="true"), "labelled synthetic"),
        (_top(extra=1), "the keys must be exactly"),
        ({key: GOOD[key] for key in ("format", "synthetic", "rows")}, "the keys must be exactly"),
        (_top(note="  "), "the note must not be blank"),
        (_top(note=3), "the note must not be blank"),
        (_top(rows=[]), "the rows must be a non-empty list"),
        (_top(rows={}), "the rows must be a non-empty list"),
    ],
    ids=[
        "format_2",
        "format_bool",
        "format_text",
        "not_synthetic",
        "synthetic_text",
        "extra_key",
        "missing_key",
        "blank_note",
        "note_not_text",
        "no_rows",
        "rows_not_a_list",
    ],
)
def test_a_table_that_breaks_a_top_level_rule_is_refused(
    tmp_path: Path, data: dict[str, Any], rule: str
) -> None:
    with pytest.raises(RequirementsTableError, match=rule) as caught:
        load_requirements(_written(tmp_path, data))
    assert "requirements.json" in str(caught.value)


BAD_ROWS = [
    ("not_an_object", "the row must have exactly the keys", ["text"]),
    ("missing_key", "the row must have exactly the keys", None),
    ("unknown_case", "the case is not one of the cases", {"case": SENTINEL}),
    ("case_not_text", "the case is not one of the cases", {"case": 3}),
    ("no_types", "any_of must list document types", {"any_of": []}),
    ("types_not_a_list", "any_of must list document types", {"any_of": "printed_photos"}),
    ("unknown_type", "any_of must list document types", {"any_of": [SENTINEL]}),
    ("type_twice", "a document type is listed twice", {"any_of": ["printed_photos"] * 2}),
    ("unknown_code", "only_if must list condition codes", {"only_if": [SENTINEL]}),
    ("codes_not_a_list", "only_if must list condition codes", {"only_if": "born_in_uk"}),
    ("code_twice", "a condition code is listed twice", {"only_if": ["born_in_uk"] * 2}),
    ("chunk_not_text", "the chunk id must be", {"chunk_id": 7}),
    ("chunk_shape", "the chunk id must be", {"chunk_id": "p01-" + SENTINEL}),
    ("chunk_short_hash", "the chunk id must be", {"chunk_id": "p01-2412143fc97"}),
    ("chunk_upper_case", "the chunk id must be", {"chunk_id": "p01-2412143FC97A"}),
    ("quote_blank", "the quote must not be blank", {"quote": " \n"}),
    ("quote_not_text", "the quote must not be blank", {"quote": None}),
    ("quote_too_long", "the quote must be at most 200 characters", {"quote": "a" * 201}),
]


@pytest.mark.parametrize(
    ("changes", "rule"),
    [(changes, rule) for _, rule, changes in BAD_ROWS],
    ids=[name for name, _, _ in BAD_ROWS],
)
def test_a_row_that_breaks_a_rule_is_refused_with_its_number_and_without_its_value(
    tmp_path: Path, changes: Any, rule: str
) -> None:
    data = copy.deepcopy(GOOD)
    data["rows"] = [copy.deepcopy(GOOD_ROW), copy.deepcopy(GOOD_ROW)]
    if changes is None:
        del data["rows"][1]["quote"]
    elif isinstance(changes, list):
        data["rows"][1] = changes
    else:
        data["rows"][1].update(changes)
    with pytest.raises(RequirementsTableError, match=rule) as caught:
        load_requirements(_written(tmp_path, data))
    message = str(caught.value)
    assert message.startswith("requirements.json, row 2: "), message
    assert SENTINEL not in message


def test_the_closed_lists_are_the_vocabulary_of_the_workflow(tmp_path: Path) -> None:
    for type_id in TYPE_IDS:
        load_requirements(_written(tmp_path, _with_row(any_of=[type_id])))
    for code in CONDITION_CODES:
        load_requirements(_written(tmp_path, _with_row(only_if=[code])))
    for case in CASES:
        table = load_requirements(_written(tmp_path, _with_row(case=case)))
        assert len(table.rows_of(case)) == 1
    load_requirements(_written(tmp_path, _with_row(only_if=[])))
