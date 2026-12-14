"""The department table, data/lookup/departments.json (plan 05-01, Task 1, tests 13 to 18).

Default suite (D5-13, D5-26). The table is hand-made from the text of the stored pages and
labelled synthetic. Each row is tied to the snapshot: its source id is a page of the manifest,
its address is that page's address, and the page's stored text names the office. No row holds a
contact detail; the counter-examples of that rule are built from parts at run time, so they are
no contact detail of anyone.
"""

from __future__ import annotations

import copy
import json
import re
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from govrag.agent.lookup import (
    DepartmentRow,
    DepartmentTable,
    DepartmentTableError,
    load_departments,
)

ROOT = Path(__file__).resolve().parents[2]
TABLE_FILE = ROOT / "data" / "lookup" / "departments.json"
MANIFEST = ROOT / "data" / "corpus" / "manifest.json"
DATA_SOURCES = ROOT / "docs" / "DATA_SOURCES.md"

NOTE = (
    "Hand-made by this project from the text of the stored GOV.UK pages."
    " It is not an official directory."
)
# The plan's eight categories, in its order, with their descriptions.
CATEGORIES = [
    (
        "passport_advice_and_complaints",
        "advice about a British passport issued in the UK,"
        " or a complaint about a passport application",
    ),
    (
        "certificate_copies",
        "a copy of a birth, adoption, death, marriage or civil partnership certificate",
    ),
    (
        "birth_or_death_registered_abroad",
        "a copy of the record of a birth or death that was registered abroad",
    ),
    (
        "paper_form_or_application_check",
        "having a passport application checked before it is sent, on paper or at a Post Office",
    ),
    ("visas_and_immigration", "questions about visas or immigration"),
    ("urgent_passport", "getting a passport urgently"),
    ("application_progress", "the progress of a passport application that has been sent"),
    ("lost_or_stolen_passport", "a passport that has been lost or stolen"),
]
# The plan's 13 rows, in its order: category, office, how, source id, and the phrase that the
# row's page names, read without regard to capitals.
ROWS = [
    (
        "passport_advice_and_complaints",
        "HM Passport Office, through the Passport Adviceline",
        "HM Passport Office gives advice by web chat, by its online enquiry form, by phone or by"
        " post, and takes complaints by the enquiry form or by post.",
        "p13",
        "Passport Adviceline",
    ),
    (
        "certificate_copies",
        "General Register Office, for England and Wales",
        "A copy is ordered on the General Register Office website after registering there, and"
        " it can be sent to HM Passport Office for a passport application.",
        "p12",
        "General Register Office",
    ),
    (
        "certificate_copies",
        "The local register office where the birth, death or marriage was registered",
        "A certificate can also be ordered from the local register office where the event was"
        " registered.",
        "p12",
        "local register office",
    ),
    (
        "certificate_copies",
        "The separate process for certificates in Scotland",
        "Scotland has a different process for getting certificates, which the page links to.",
        "p12",
        "Scotland",
    ),
    (
        "certificate_copies",
        "The separate process for certificates in Northern Ireland",
        "Northern Ireland has a different process for getting certificates, which the page links"
        " to.",
        "p12",
        "Northern Ireland",
    ),
    (
        "birth_or_death_registered_abroad",
        "Overseas Registration Unit of the Foreign, Commonwealth and Development Office",
        "The General Register Office cannot issue a copy until the November of the following"
        " year, so a copy needed sooner is asked for from the unit.",
        "p12",
        "Overseas Registration Unit",
    ),
    (
        "paper_form_or_application_check",
        "Post Office, Passport Check and Send",
        "A Post Office that offers the service checks a passport application before it is sent:"
        " a paper form, or an online application that the staff help to fill in and take the"
        " photo for.",
        "p14",
        "Check and Send",
    ),
    (
        "visas_and_immigration",
        "UK Visas and Immigration",
        "Questions about visas or immigration go to UK Visas and Immigration, not to HM Passport"
        " Office.",
        "p13",
        "UK Visas and Immigration",
    ),
    (
        "urgent_passport",
        "A passport office appointment with the 1 week Fast Track service",
        "The service is applied for, paid and booked online, and the new passport is delivered"
        " 1 week after the appointment.",
        "p11",
        "1 week fast track",
    ),
    (
        "urgent_passport",
        "A passport office appointment with the 1 day Premium service",
        "The service is applied for, paid and booked online, renews an adult passport only, and"
        " the new passport is collected from the passport office 4 hours after the appointment.",
        "p11",
        "1 day premium",
    ),
    (
        "application_progress",
        "The online tracking service",
        "An application made online with a digital photo, or at a Post Office with the Digital"
        " Check and Send service, is tracked online.",
        "p15",
        "track your application",
    ),
    (
        "application_progress",
        "The Passport Adviceline, for paper applications",
        "An application made by filling in a paper form, or at a Post Office using Check and"
        " Send with a paper form, is tracked by calling the Passport Adviceline.",
        "p15",
        "Passport Adviceline",
    ),
    (
        "lost_or_stolen_passport",
        "HM Passport Office's service to cancel a lost or stolen passport",
        "A lost or stolen passport must be cancelled as soon as possible with the service on the"
        " page, also for someone who cannot do it themselves.",
        "p16",
        "cancel a lost or stolen passport",
    ),
]
POINTER = (
    "The table is in `data/lookup/departments.json`. The tool `lookup_department` reads it, and"
    " each row names the page it was taken from."
)
# A mailbox, a telephone number and a postal box, built from parts: none is anyone's.
AT_SIGN = chr(64)
THREE_DIGITS = "".join(str(digit) for digit in (4, 5, 6))
POSTAL_BOX = "P" + "O Box"
CONTACT = re.compile(r"@|[0-9]{3}|po box", re.IGNORECASE)
SENTINEL = "zz-sentinel-" + "text-of-the-row"


@cache
def manifest_pages() -> dict[str, dict[str, Any]]:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {page["source_id"]: page for page in data["pages"]}


def page_text(source_id: str) -> str:
    return (MANIFEST.parent / manifest_pages()[source_id]["file"]).read_text(encoding="utf-8")


def committed() -> dict[str, Any]:
    return json.loads(TABLE_FILE.read_text(encoding="utf-8"))


def write(folder: Path, data: object) -> Path:
    path = folder / "departments.json"
    text = data if isinstance(data, str) else json.dumps(data, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def with_row_3(**changes: Any) -> dict[str, Any]:
    """The committed table with row 3 changed; a value of None removes the key."""
    data = copy.deepcopy(committed())
    row = data["rows"][2]
    for key, value in changes.items():
        if value is None:
            del row[key]
        else:
            row[key] = value
    return data


def with_top(**changes: Any) -> dict[str, Any]:
    """The committed table with top-level keys changed; a value of None removes the key."""
    data = copy.deepcopy(committed())
    for key, value in changes.items():
        if value is None:
            del data[key]
        else:
            data[key] = value
    return data


# --- test 13: the plan's categories and rows ------------------------------------------------------


def test_13_the_table_holds_the_eight_categories_and_the_13_rows_in_order() -> None:
    table = load_departments(TABLE_FILE)
    assert isinstance(table, DepartmentTable)
    assert list(table.categories.items()) == CATEGORIES
    assert all(isinstance(row, DepartmentRow) for row in table.rows)
    assert [(row.category, row.office, row.how, row.source_id) for row in table.rows] == [
        row[:4] for row in ROWS
    ]
    data = committed()
    assert list(data) == ["format", "synthetic", "note", "categories", "rows"]
    assert data["format"] == 1
    assert data["synthetic"] is True
    assert data["note"] == NOTE
    assert all(
        list(row) == ["category", "office", "how", "source_id", "address"] for row in data["rows"]
    )
    # Two spaces of indentation, the keys in the order of the plan's tables, a final newline.
    assert TABLE_FILE.read_text(encoding="utf-8") == json.dumps(data, indent=2) + "\n"


# --- test 14: rows_of -----------------------------------------------------------------------------


def test_14_rows_of_gives_every_row_of_a_category() -> None:
    table = load_departments(TABLE_FILE)
    copies = table.rows_of("certificate_copies")
    assert len(copies) == 4
    assert {row.source_id for row in copies} == {"p12"}
    assert copies == tuple(row for row in table.rows if row.category == "certificate_copies")
    assert len(table.rows_of("urgent_passport")) == 2
    assert len(table.rows_of("application_progress")) == 2
    for category in table.categories:
        assert table.rows_of(category), category
    for unknown in ("lost_birth_certificate", "", "CERTIFICATE_COPIES"):
        with pytest.raises(KeyError):
            table.rows_of(unknown)


# --- test 15: each row is tied to the snapshot ----------------------------------------------------


def test_15_each_row_is_named_on_its_page_of_the_snapshot() -> None:
    pages = manifest_pages()
    table = load_departments(TABLE_FILE)
    phrases = [row[4] for row in ROWS]
    assert len(table.rows) == len(phrases) == 13
    for number, (row, phrase) in enumerate(zip(table.rows, phrases, strict=True), start=1):
        assert row.source_id in pages, number
        assert row.address == pages[row.source_id]["address"], number
        assert phrase.lower() in page_text(row.source_id).lower(), number
    # The check can fail: p12 does not name the unit of row 6 under another name.
    assert "overseas registration office" not in page_text("p12").lower()


# --- test 16: no contact detail -------------------------------------------------------------------


def test_16_no_row_of_the_committed_table_holds_a_contact_detail() -> None:
    assert CONTACT.search(f"write to {POSTAL_BOX} 12")
    assert CONTACT.search(f"call {THREE_DIGITS}")
    assert CONTACT.search(f"mail desk{AT_SIGN}example.invalid")
    assert not CONTACT.search("1 week, 4 hours and 10 years")
    table = load_departments(TABLE_FILE)
    for number, row in enumerate(table.rows, start=1):
        assert not CONTACT.search(row.office), number
        assert not CONTACT.search(row.how), number


@pytest.mark.parametrize(
    "changes",
    [
        {"how": f"Write to desk{AT_SIGN}example.invalid."},
        {"office": f"The office on {THREE_DIGITS} line"},
        {"how": f"Call {THREE_DIGITS} {THREE_DIGITS} for help."},
        {"office": f"The office at {AT_SIGN}service"},
    ],
    ids=["at-sign-in-how", "three-digits-in-office", "three-digits-in-how", "at-sign-in-office"],
)
def test_16_the_loader_refuses_a_row_with_a_contact_detail(
    tmp_path: Path, changes: dict[str, str]
) -> None:
    with pytest.raises(DepartmentTableError) as caught:
        load_departments(write(tmp_path, with_row_3(**changes)))
    message = str(caught.value)
    assert "row 3" in message and "contact detail" in message, message
    assert not any(value in message for value in changes.values())


# --- test 17: each rule of the file ---------------------------------------------------------------

ROW_3 = ROWS[2]
# Each case: what is changed ("top" keys of the file, keys of row 3, or the "raw" file content),
# the change (None removes a key), and the words that the error must name.
REFUSED = [
    pytest.param("top", {"synthetic": False}, ["synthetic"], id="synthetic-false"),
    pytest.param("top", {"synthetic": None}, ["synthetic"], id="synthetic-absent"),
    pytest.param("top", {"synthetic": "true"}, ["synthetic"], id="synthetic-as-text"),
    pytest.param("top", {"format": 2}, ["format"], id="format-2"),
    pytest.param("top", {"format": True}, ["format"], id="format-true"),
    pytest.param("top", {"format": "1"}, ["format"], id="format-as-text"),
    pytest.param("top", {"made_up": SENTINEL}, ["keys"], id="a-sixth-top-key"),
    pytest.param("top", {"note": " "}, ["note"], id="blank-note"),
    pytest.param("top", {"rows": []}, ["rows"], id="no-row"),
    pytest.param("top", {"categories": []}, ["categories"], id="categories-not-an-object"),
    pytest.param("row", {"telephone": SENTINEL}, ["row 3", "keys"], id="row-key-outside-the-five"),
    pytest.param("row", {"how": None}, ["row 3", "keys"], id="row-key-missing"),
    pytest.param("row", {"category": SENTINEL}, ["row 3", "category"], id="category-unknown"),
    pytest.param(
        "row", {"category": ["certificate_copies"]}, ["row 3", "category"], id="category-a-list"
    ),
    pytest.param("row", {"source_id": "q12"}, ["row 3", "source id"], id="source-id-q"),
    pytest.param("row", {"source_id": "p1"}, ["row 3", "source id"], id="source-id-one-digit"),
    pytest.param("row", {"source_id": 12}, ["row 3", "source id"], id="source-id-a-number"),
    pytest.param(
        "row", {"address": "http://www.gov.uk/x"}, ["row 3", "address"], id="address-http"
    ),
    pytest.param(
        "row",
        {"address": f"https://example.org/{SENTINEL}"},
        ["row 3", "address"],
        id="address-other-site",
    ),
    pytest.param(
        "row",
        {"address": "https://www.gov.uk.example.org/x"},
        ["row 3", "address"],
        id="address-lookalike",
    ),
    pytest.param("row", {"address": 7}, ["row 3", "address"], id="address-a-number"),
    pytest.param("row", {"office": "  "}, ["row 3", "office"], id="blank-office"),
    pytest.param("row", {"office": 5}, ["row 3", "office"], id="office-a-number"),
    pytest.param(
        "row", {"how": f"{SENTINEL} without a stop"}, ["row 3", "full stop"], id="how-no-stop"
    ),
    pytest.param("row", {"how": ["A list."]}, ["row 3", "full stop"], id="how-a-list"),
    pytest.param("raw", [], ["JSON object"], id="not-an-object"),
    pytest.param("raw", "{" + SENTINEL, ["JSON"], id="not-json"),
]


@pytest.mark.parametrize(("target", "change", "rule"), REFUSED)
def test_17_a_table_that_breaks_a_rule_is_refused(
    tmp_path: Path, target: str, change: Any, rule: list[str]
) -> None:
    if target == "top":
        data = with_top(**change)
    elif target == "row":
        data = with_row_3(**change)
    else:
        data = change
    with pytest.raises(DepartmentTableError) as caught:
        load_departments(write(tmp_path, data))
    message = str(caught.value)
    assert all(word in message for word in rule), message
    assert "departments.json" in message, message
    assert SENTINEL not in message
    # The error never quotes the row: neither its office, nor its how, nor its address.
    assert ROW_3[1] not in message and ROW_3[2] not in message
    assert "order-copy" not in message


def test_17_a_category_without_a_row_is_refused_by_its_number(tmp_path: Path) -> None:
    data = committed()
    data["categories"]["zz_sentinel_category"] = "a kind of request that no row serves"
    with pytest.raises(DepartmentTableError) as caught:
        load_departments(write(tmp_path, data))
    message = str(caught.value)
    assert "category 9" in message and "no row" in message, message
    assert "zz_sentinel_category" not in message


def test_17_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DepartmentTableError):
        load_departments(tmp_path / "departments.json")


def test_17_the_committed_table_keeps_every_rule(tmp_path: Path) -> None:
    table = load_departments(write(tmp_path, committed()))
    assert table == load_departments(TABLE_FILE)


# --- test 18: the pointer in docs/DATA_SOURCES.md -------------------------------------------------


def test_18_data_sources_points_to_the_table_file() -> None:
    text = DATA_SOURCES.read_text(encoding="utf-8")
    assert "The final table is written with the tool in Phase 5." not in text
    lines = [line for line in text.splitlines() if "data/lookup/departments.json" in line]
    assert lines == [POINTER]
    section = text.split("## Department lookup data", 1)[1].split("\n## ", 1)[0]
    assert POINTER in section
