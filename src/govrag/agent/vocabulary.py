"""The closed document vocabulary and the seven condition codes (D5-14, D5-15).

The 19 document types are written from the document lists of the stored pages p01 (first adult
passport), p02 (renewal) and p03 (child passport). There is no type for the application form or
for the payment: a record of the route ``paper`` is the form, and a payment is not a document.
The descriptions are the words of the statement that ``check_summary`` writes for a document
check, so they stay as written.

``when`` is ``if_applicable`` for a document that the pages ask for only in a circumstance that
no record states: the applicant holds one, or the name differs from the birth certificate. The
condition codes cannot say that; ``resolve_requirements`` in ``tools.py`` gives a requirement
whose types are all ``if_applicable`` the marker ``IF_APPLICABLE`` in its ``depends_on``, so an
unsupplied one is conditional, not missing.

The conditions are settled by code from a record's route, place and date of birth;
``parent_document_is_fathers`` is settled by no record. Standard library only.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass

ALWAYS = "always"
WHEN_APPLICABLE = "if_applicable"


@dataclass(frozen=True)
class DocumentType:
    """A document type: its id, its plain description, whether the pages always ask for it or
    only in some circumstances (``when``), and the source ids of the pages whose lists name it."""

    type_id: str
    description: str
    when: str
    named_on: tuple[str, ...]


DOCUMENT_TYPES: tuple[DocumentType, ...] = (
    DocumentType(
        "birth_or_adoption_certificate",
        "the applicant's full birth certificate or adoption certificate"
        " (for a child passport, the child's)",
        ALWAYS,
        ("p01", "p03"),
    ),
    DocumentType(
        "parent_uk_birth_certificate",
        "a parent's full UK birth certificate",
        ALWAYS,
        ("p01",),
    ),
    DocumentType(
        "parent_registration_or_naturalisation_certificate",
        "a parent's Home Office certificate of registration or naturalisation",
        ALWAYS,
        ("p01",),
    ),
    DocumentType(
        "parent_british_passport",
        "a British passport of a parent that was valid when the applicant was born,"
        " or that passport's number",
        ALWAYS,
        ("p01",),
    ),
    DocumentType(
        "parent_immigration_status_evidence",
        "evidence of a parent's immigration status in the UK when the applicant was born,"
        " such as a foreign passport of a parent that was valid then",
        ALWAYS,
        ("p01",),
    ),
    DocumentType(
        "parents_marriage_certificate",
        "the parents' marriage certificate",
        ALWAYS,
        ("p01",),
    ),
    DocumentType(
        "own_registration_or_naturalisation_certificate",
        "the applicant's own naturalisation or registration certificate",
        ALWAYS,
        ("p01",),
    ),
    DocumentType(
        "passport_used_to_enter_uk",
        "the passport the applicant used to come into the UK,"
        " or the foreign passport the applicant is included on",
        ALWAYS,
        ("p01",),
    ),
    DocumentType(
        "printed_photos",
        "2 identical printed passport photos",
        ALWAYS,
        ("p01", "p02", "p03"),
    ),
    DocumentType(
        "digital_photo",
        "a digital photo",
        ALWAYS,
        ("p01", "p02", "p03"),
    ),
    DocumentType(
        "countersignatory_part",
        "the countersignatory's part: section 10 of the form filled in,"
        " and one photo signed and dated",
        ALWAYS,
        ("p01", "p03"),
    ),
    DocumentType(
        "identity_confirmed_online",
        "another person's confirmation of the applicant's identity online",
        ALWAYS,
        ("p01", "p03"),
    ),
    DocumentType(
        "old_passport",
        "the applicant's last British passport, which a renewal sends; a first passport has none",
        ALWAYS,
        ("p02", "p03"),
    ),
    DocumentType(
        "other_country_passport",
        "any valid passport from another country, which the renewal and child passport pages ask"
        " for and the first adult passport page does not: the passport, or a colour photocopy of"
        " every page",
        WHEN_APPLICABLE,
        ("p02", "p03"),
    ),
    DocumentType(
        "proof_of_british_nationality",
        "proof of the child's British nationality, such as a British registration certificate,"
        " or a parent's passport details or birth certificate",
        ALWAYS,
        ("p03",),
    ),
    DocumentType(
        "court_orders",
        "any court orders about the child",
        WHEN_APPLICABLE,
        ("p03",),
    ),
    DocumentType(
        "parental_responsibility_letter",
        "a signed and dated letter from everyone with parental responsibility"
        " that confirms the change of name",
        WHEN_APPLICABLE,
        ("p03",),
    ),
    DocumentType(
        "deed_poll",
        "a deed poll",
        WHEN_APPLICABLE,
        ("p03",),
    ),
    DocumentType(
        "evidence_of_new_name",
        "at least one piece of evidence that the new name is in use",
        WHEN_APPLICABLE,
        ("p03",),
    ),
)
TYPE_IDS: tuple[str, ...] = tuple(entry.type_id for entry in DOCUMENT_TYPES)
_BY_ID = {entry.type_id: entry for entry in DOCUMENT_TYPES}

# D5-15's seven codes, in its order, with the descriptions that the statement of a check shows.
CONDITIONS: tuple[tuple[str, str], ...] = (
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
)
CONDITION_CODES: tuple[str, ...] = tuple(code for code, _ in CONDITIONS)

CASES = ("first_adult_passport", "adult_renewal", "first_child_passport")
ROUTES = ("paper", "online")
BORN_IN = ("uk", "abroad")
# The marker that resolve_requirements puts in depends_on for a requirement whose types are all
# if_applicable. It is not a condition code: no row of the requirements table may name it.
IF_APPLICABLE = "applies_only_in_some_circumstances"

_FIRST_DAY_OF_1983 = datetime.date(1983, 1, 1)


def describe(type_id: str) -> str:
    """The plain description of a document type; ``KeyError`` for an id outside the vocabulary."""
    entry = _BY_ID.get(type_id) if isinstance(type_id, str) else None
    if entry is None:
        raise KeyError("not a document type of the vocabulary")
    return entry.description


def is_if_applicable(type_id: str) -> bool:
    """Whether the pages ask for the type only in a circumstance that no record states."""
    entry = _BY_ID.get(type_id) if isinstance(type_id, str) else None
    if entry is None:
        raise KeyError("not a document type of the vocabulary")
    return entry.when == WHEN_APPLICABLE


def settle(code: str, *, route: str, born_in: str, date_of_birth: datetime.date) -> bool | None:
    """Whether the condition holds for a record with these facts.

    ``True`` or ``False`` when the record settles it; ``None`` when no record can, which is the
    case of ``parent_document_is_fathers``. ``KeyError`` for a code outside the seven, and
    ``ValueError`` for a route or a place outside its closed list or a date that is not a date.
    """
    if not isinstance(code, str) or code not in CONDITION_CODES:
        raise KeyError("not one of the seven condition codes")
    if route not in ROUTES or born_in not in BORN_IN:
        raise ValueError("the route or the place of birth is outside its closed list")
    if not isinstance(date_of_birth, datetime.date) or isinstance(date_of_birth, datetime.datetime):
        raise ValueError("the date of birth must be a date")
    match code:
        case "born_before_1983":
            return date_of_birth < _FIRST_DAY_OF_1983
        case "born_after_1982":
            return date_of_birth >= _FIRST_DAY_OF_1983
        case "born_in_uk":
            return born_in == "uk"
        case "born_abroad":
            return born_in == "abroad"
        case "paper_application":
            return route == "paper"
        case "online_application":
            return route == "online"
        case _:
            # parent_document_is_fathers: no record says whose document is sent.
            return None
