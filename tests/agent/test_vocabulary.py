"""The document vocabulary and the seven condition codes (plan 05-01, Task 1, tests 1 to 6).

Default suite (D5-14, D5-15). The 19 document types, their descriptions, ``when`` values and
pages are the plan's table, word for word: the prompts of plan 05-04 show the descriptions to the
model. Each type is tied to the stored snapshot: its phrase is found, without regard to capitals,
in the stored text of the first page that names it. The conditions are settled by code from a
record's route, place and date of birth; ``parent_document_is_fathers`` is settled by no record.
"""

from __future__ import annotations

import ast
import datetime
import json
import re
import sys
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from govrag.agent import vocabulary
from govrag.agent.vocabulary import (
    BORN_IN,
    CASES,
    CONDITION_CODES,
    CONDITIONS,
    DOCUMENT_TYPES,
    IF_APPLICABLE,
    ROUTES,
    TYPE_IDS,
    DocumentType,
    describe,
    settle,
)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "corpus" / "manifest.json"

# The plan's table: type id, description, when, the pages whose lists name it, and the phrase that
# ties the type to the stored text of the first of those pages.
TYPES = [
    (
        "birth_or_adoption_certificate",
        "the applicant's full birth certificate or adoption certificate"
        " (for a child passport, the child's)",
        "always",
        ("p01", "p03"),
        "full birth certificate or adoption certificate",
    ),
    (
        "parent_uk_birth_certificate",
        "a parent's full UK birth certificate",
        "always",
        ("p01",),
        "full UK birth certificate",
    ),
    (
        "parent_registration_or_naturalisation_certificate",
        "a parent's Home Office certificate of registration or naturalisation",
        "always",
        ("p01",),
        "certificate of registration or naturalisation",
    ),
    (
        "parent_british_passport",
        "a British passport of a parent that was valid when the applicant was born,"
        " or that passport's number",
        "always",
        ("p01",),
        "British passport belonging to one of your parents",
    ),
    (
        "parent_immigration_status_evidence",
        "evidence of a parent's immigration status in the UK when the applicant was born,"
        " such as a foreign passport of a parent that was valid then",
        "always",
        ("p01",),
        "immigration status in the UK",
    ),
    (
        "parents_marriage_certificate",
        "the parents' marriage certificate",
        "always",
        ("p01",),
        "marriage certificate",
    ),
    (
        "own_registration_or_naturalisation_certificate",
        "the applicant's own naturalisation or registration certificate",
        "always",
        ("p01",),
        "naturalisation or registration certificate",
    ),
    (
        "passport_used_to_enter_uk",
        "the passport the applicant used to come into the UK,"
        " or the foreign passport the applicant is included on",
        "always",
        ("p01",),
        "passport you used to come into the UK",
    ),
    (
        "printed_photos",
        "2 identical printed passport photos",
        "always",
        ("p01", "p02", "p03"),
        "2 identical printed passport photos",
    ),
    (
        "digital_photo",
        "a digital photo",
        "always",
        ("p01", "p02", "p03"),
        "digital photo",
    ),
    (
        "countersignatory_part",
        "the countersignatory's part: section 10 of the form filled in,"
        " and one photo signed and dated",
        "always",
        ("p01", "p03"),
        "section 10",
    ),
    (
        "identity_confirmed_online",
        "another person's confirmation of the applicant's identity online",
        "always",
        ("p01", "p03"),
        "confirm your identity",
    ),
    (
        "old_passport",
        # Plan 05-07, miss protocol round 1 (r02.check): a first passport has no last passport.
        "the applicant's last British passport, which a renewal sends; a first passport has none",
        "always",
        ("p02", "p03"),
        "your old passport",
    ),
    (
        "other_country_passport",
        # Plan 05-07, miss protocol rounds 1 and 2 (r02.check): p02 and p03 ask for it, not p01.
        "any valid passport from another country, which the renewal and child passport pages ask"
        " for and the first adult passport page does not: the passport, or a colour photocopy of"
        " every page",
        "if_applicable",
        ("p02", "p03"),
        "passports you have from a different country",
    ),
    (
        "proof_of_british_nationality",
        "proof of the child's British nationality, such as a British registration certificate,"
        " or a parent's passport details or birth certificate",
        "always",
        ("p03",),
        "British nationality",
    ),
    (
        "court_orders",
        "any court orders about the child",
        "if_applicable",
        ("p03",),
        "court orders",
    ),
    (
        "parental_responsibility_letter",
        "a signed and dated letter from everyone with parental responsibility"
        " that confirms the change of name",
        "if_applicable",
        ("p03",),
        "everyone with parental responsibility",
    ),
    (
        "deed_poll",
        "a deed poll",
        "if_applicable",
        ("p03",),
        "deed poll",
    ),
    (
        "evidence_of_new_name",
        "at least one piece of evidence that the new name is in use",
        "if_applicable",
        ("p03",),
        "new name being used",
    ),
]
PHRASES = {row[0]: row[4] for row in TYPES}

# D5-15's seven codes, in its order, with the descriptions that the prompts of plan 05-04 show.
CONDITION_TABLE = [
    ("born_before_1983", "the applicant was born before 1 January 1983"),
    ("born_after_1982", "the applicant was born on or after 1 January 1983"),
    ("born_in_uk", "the applicant was born or adopted in the UK"),
    ("born_abroad", "the applicant was born outside the UK"),
    ("paper_application", "the application is made with a paper form"),
    ("online_application", "the application is made online"),
    (
        "parent_document_is_fathers",
        "the parent's document that is sent relates to the applicant's father",
    ),
]

LAST_DAY_OF_1982 = datetime.date(1982, 12, 31)
FIRST_DAY_OF_1983 = datetime.date(1983, 1, 1)


@cache
def manifest_pages() -> dict[str, dict[str, Any]]:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {page["source_id"]: page for page in data["pages"]}


def page_text(source_id: str) -> str:
    return (MANIFEST.parent / manifest_pages()[source_id]["file"]).read_text(encoding="utf-8")


def facts(**changes: Any) -> dict[str, Any]:
    return {
        "route": "paper",
        "born_in": "uk",
        "date_of_birth": datetime.date(1990, 5, 14),
    } | changes


# --- test 1: the 19 types of the plan's table -----------------------------------------------------


def test_1_the_vocabulary_is_the_plans_table() -> None:
    assert len(DOCUMENT_TYPES) == 19
    assert all(isinstance(entry, DocumentType) for entry in DOCUMENT_TYPES)
    assert [
        (entry.type_id, entry.description, entry.when, entry.named_on) for entry in DOCUMENT_TYPES
    ] == [row[:4] for row in TYPES]
    assert TYPE_IDS == tuple(row[0] for row in TYPES)
    assert len(set(TYPE_IDS)) == 19
    for type_id in TYPE_IDS:
        assert re.fullmatch(r"[a-z][a-z_]*", type_id), type_id
        assert "form" not in type_id and "payment" not in type_id, type_id
    assert {entry.when for entry in DOCUMENT_TYPES} == {"always", "if_applicable"}


# --- test 2: each type is tied to the stored snapshot ---------------------------------------------


def test_2_each_type_is_named_on_a_page_of_the_snapshot() -> None:
    pages = manifest_pages()
    assert len(pages) == 16
    for entry in DOCUMENT_TYPES:
        assert entry.named_on, entry.type_id
        assert all(source_id in pages for source_id in entry.named_on), entry.type_id
        text = page_text(entry.named_on[0]).lower()
        assert PHRASES[entry.type_id].lower() in text, entry.type_id
    # The check can fail: a phrase that the first page does not hold.
    assert "a phrase that no page holds" not in page_text("p01").lower()


# --- test 3: the seven condition codes ------------------------------------------------------------


def test_3_the_seven_condition_codes_in_the_order_of_d5_15() -> None:
    assert CONDITIONS == tuple(CONDITION_TABLE)
    assert CONDITION_CODES == tuple(code for code, _ in CONDITION_TABLE)
    assert all(description.strip() for _, description in CONDITIONS)
    assert CASES == ("first_adult_passport", "adult_renewal", "first_child_passport")
    assert ROUTES == ("paper", "online")
    assert BORN_IN == ("uk", "abroad")
    assert IF_APPLICABLE == "applies_only_in_some_circumstances"
    assert IF_APPLICABLE not in CONDITION_CODES


# --- test 4: settle -------------------------------------------------------------------------------


def test_4_settle_reads_the_record_and_leaves_the_fathers_document_open() -> None:
    assert settle("born_before_1983", **facts(date_of_birth=LAST_DAY_OF_1982)) is True
    assert settle("born_before_1983", **facts(date_of_birth=FIRST_DAY_OF_1983)) is False
    assert settle("born_after_1982", **facts(date_of_birth=LAST_DAY_OF_1982)) is False
    assert settle("born_after_1982", **facts(date_of_birth=FIRST_DAY_OF_1983)) is True
    assert settle("born_in_uk", **facts(born_in="uk")) is True
    assert settle("born_in_uk", **facts(born_in="abroad")) is False
    assert settle("born_abroad", **facts(born_in="abroad")) is True
    assert settle("born_abroad", **facts(born_in="uk")) is False
    assert settle("paper_application", **facts(route="paper")) is True
    assert settle("paper_application", **facts(route="online")) is False
    assert settle("online_application", **facts(route="online")) is True
    assert settle("online_application", **facts(route="paper")) is False
    for route in ROUTES:
        for born_in in BORN_IN:
            for day in (LAST_DAY_OF_1982, FIRST_DAY_OF_1983):
                assert (
                    settle(
                        "parent_document_is_fathers",
                        route=route,
                        born_in=born_in,
                        date_of_birth=day,
                    )
                    is None
                )
    for code in ("born_on_a_tuesday", IF_APPLICABLE, ""):
        with pytest.raises(KeyError):
            settle(code, **facts())
    # A route or a place outside its closed list is not read as a fact.
    with pytest.raises(ValueError):
        settle("paper_application", **facts(route="Paper"))
    with pytest.raises(ValueError):
        settle("born_in_uk", **facts(born_in="UK"))


# --- test 5: describe -----------------------------------------------------------------------------


def test_5_describe_gives_the_description_of_a_type() -> None:
    for type_id, description, *_ in TYPES:
        assert describe(type_id) == description
    for unknown in ("application_form", "payment", ""):
        with pytest.raises(KeyError):
            describe(unknown)


# --- test 6: the standard library only ------------------------------------------------------------


def imports_outside_the_standard_library(source: str) -> list[str]:
    """Every module the source imports that is not of the standard library; a relative import
    counts, since it is the project's own code."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = ["." * node.level + (node.module or "")]
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            if name.startswith(".") or (top not in sys.stdlib_module_names and top != "__future__"):
                found.append(name)
    return found


def test_6_the_vocabulary_imports_the_standard_library_only() -> None:
    assert imports_outside_the_standard_library(
        "import json\nfrom pydantic import BaseModel\nfrom . import tools\nimport govrag.db\n"
    ) == ["pydantic", ".", "govrag.db"]
    assert (
        imports_outside_the_standard_library(
            "from __future__ import annotations\nimport datetime\nfrom dataclasses import field\n"
        )
        == []
    )
    source = Path(vocabulary.__file__).read_text(encoding="utf-8")
    assert imports_outside_the_standard_library(source) == []
