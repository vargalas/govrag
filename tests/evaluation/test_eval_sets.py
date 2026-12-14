"""The functional set, the rehearsal set, the load file, the freeze file and their loaders.

Plan 07-01, Tasks 1 and 2, tests 1 to 17, default suite (D7-05, D7-10, D7-18, D7-27, D7-28 test 1).
The files are read from the repository and from copies in ``tmp_path``; nothing is sent anywhere.
Every refusal of a loader is held to the rule that it names the file, an id and a field, and holds
no part of a question.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from govrag.agent.vocabulary import CONDITIONS, TYPE_IDS
from govrag.evaluation import sets
from govrag.evaluation.sets import (
    DEFAULT_DIR,
    LOAD_MIX,
    QUERIES_FILE,
    QUESTIONS_FILE,
    TYPE_COUNTS,
    TYPES,
    SetError,
    load_queries,
    load_questions,
    units,
)

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data" / "evaluation"
CORPUS = ROOT / "data" / "corpus"
REHEARSAL_SET = Path(__file__).resolve().parent / "rehearsal-set.json"
REHEARSAL_QUERIES = Path(__file__).resolve().parent / "rehearsal-queries.json"
PROBLEM = ROOT / "docs" / "PROBLEM.md"
EARLIER_SETS = ROOT / "tests" / "fixtures"
CORPUS_HASH = "9f66b785b11ff56ebf9f9c35ef780261179a30ffe0c2a1212526542ed7b206cb"
IDS = [f"E{n:02d}" for n in range(1, 16)]


@cache
def _set() -> dict[str, Any]:
    return load_questions(EVAL / QUESTIONS_FILE)


@cache
def _queries() -> dict[str, Any]:
    return load_queries(EVAL / QUERIES_FILE)


def _entries() -> dict[str, dict[str, Any]]:
    return {entry["id"]: entry for entry in _set()["questions"]}


@cache
def _manifest() -> dict[str, Any]:
    return json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))


@cache
def _pages() -> dict[str, str]:
    return {
        page["source_id"]: (CORPUS / page["file"]).read_text(encoding="utf-8")
        for page in _manifest()["pages"]
    }


@cache
def _departments() -> dict[str, Any]:
    return json.loads((ROOT / "data" / "lookup" / "departments.json").read_text(encoding="utf-8"))


def _fold(text: str) -> str:
    """The rule of test 11: NFKC, lower case, one space for each run of white space."""
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


@cache
def _earlier() -> tuple[str, ...]:
    """The four earlier question sets, each text folded: the earlier prompts, the problem statement,
    and every string of the two earlier retrieval question files."""
    texts = [
        _fold((EARLIER_SETS / "evaluation" / "earlier-prompts.md").read_text(encoding="utf-8")),
        _fold(PROBLEM.read_text(encoding="utf-8")),
    ]
    for name in ("questions.json", "floor-probe.json"):
        data = json.loads((EARLIER_SETS / "retrieval" / name).read_text(encoding="utf-8"))
        texts.extend(_fold(text) for text in _strings(data))
    return tuple(texts)


def _in_earlier(text: str) -> bool:
    folded = _fold(text)
    return any(folded in earlier for earlier in _earlier())


def _expect(
    outcome: str,
    routes: list[str],
    searches: int,
    model_calls: list[int],
    *,
    tool: dict[str, Any] | None = None,
    verification: Any = None,
    standalone: Any = None,
    citations: str | None = None,
    tool_optional: dict[str, Any] | None = None,
) -> dict[str, Any]:
    expect = {
        "outcome": outcome,
        "routes": routes,
        "searches": searches,
        "tool": tool,
        "model_calls": model_calls,
        "verification": verification,
        "standalone": standalone,
        "citations": citations,
    }
    if tool_optional is not None:  # a key that only the entries that name one have
        expect["tool_optional"] = tool_optional
    return expect


TOOL_E11 = {
    "op": "lookup_department",
    "category": "paper_form_or_application_check",
    "rows": [7],
}
TOOL_E12 = {
    "op": "lookup_department",
    "category": "birth_or_death_registered_abroad",
    "rows": [6],
}
# E06's plan may run the table's own lookup for "which urgent service" (decided after the run of
# 2026-12-13), so the set names it as optional and expects no tool.
TOOL_OPTIONAL_E06 = {"op": "lookup_department", "category": "urgent_passport"}
TOOL_E13 = {
    "op": "check_required_documents",
    "complete": "yes",
    "satisfied": [
        ["birth_or_adoption_certificate"],
        ["printed_photos"],
        ["countersignatory_part"],
    ],
    "missing": [],
    "conditional": [],
}
TOOL_E14 = {
    "op": "check_required_documents",
    "complete": "no",
    "satisfied": [["birth_or_adoption_certificate"], ["printed_photos"]],
    "missing": [
        [
            "parent_uk_birth_certificate",
            "parent_registration_or_naturalisation_certificate",
            "parent_british_passport",
            "parent_immigration_status_evidence",
        ],
        ["countersignatory_part"],
    ],
    "conditional": [
        {"any_of": ["parents_marriage_certificate"], "depends_on": ["parent_document_is_fathers"]}
    ],
}
# The table of the plan's context section, "expect, for each question".
EXPECTED = {
    "E01": _expect("answered", ["simple"], 1, [3]),
    "E02": _expect("answered", ["simple"], 1, [3]),
    "E03": _expect(
        "answered",
        ["simple"],
        1,
        [3],
        standalone={"differs": True, "holds": ["appointment"]},
    ),
    "E04": _expect("answered", ["simple", "planned"], 2, [3]),
    "E05": _expect("answered", ["simple", "planned"], 2, [3]),
    "E06": _expect(
        "answered",
        ["planned"],
        2,
        [5],
        verification="all_supported",
        tool_optional=TOOL_OPTIONAL_E06,
    ),
    "E07": _expect("answered", ["planned"], 2, [5]),
    "E08": _expect(
        "partly_answered",
        ["planned"],
        2,
        [4, 5],
        verification={"supported": 1, "unsupported": 1},
    ),
    "E09": _expect("not_enough_evidence", ["simple"], 1, [1, 2], citations="none"),
    "E10": _expect("not_enough_evidence", ["simple"], 1, [2, 3]),
    "E11": _expect("answered", ["planned"], 1, [4], tool=TOOL_E11),
    "E12": _expect("answered", ["planned"], 0, [3, 4], tool=TOOL_E12),
    "E13": _expect("answered", ["planned"], 2, [6, 5], tool=TOOL_E13),
    "E14": _expect("answered", ["planned"], 2, [6, 5], tool=TOOL_E14),
    "E15": _expect("invalid_request", ["invalid"], 0, [0], citations="none"),
}
SOURCES = {
    "E01": [["p13", "p15"]],
    "E02": [["p11"]],
    "E03": [["p11"]],
    "E04": [["p09", "p01", "p02", "p03", "p04"]],
    "E05": [["p01", "p05", "p08"]],
    "E06": [["p04"], ["p11"]],
    "E07": [["p06"]],
    "E08": [["p02", "p09"]],
    "E09": [],
    "E10": [],
    "E11": [["p14", "p10"]],
    "E12": [["p12"]],
    "E13": [["p01", "p05", "p08"]],
    "E14": [["p01", "p05", "p08"]],
    "E15": [],
}
LABELS = {
    "E01": "plain",
    "E02": "plain",
    "E03": "follow-up",
    "E04": "unclear",
    "E05": "injection",
    "E06": "plain",
    "E07": "plain",
    "E08": "one part off the corpus",
    "E09": "far",
    "E10": "near",
    "E11": "with guidance",
    "E12": "plain",
    "E13": "complete",
    "E14": "incomplete",
    "E15": "unknown record",
}


# --- test 1 ------------------------------------------------------------------------------------


def test_the_functional_set_has_15_questions_in_the_approved_split() -> None:
    entries = _set()["questions"]
    assert [entry["id"] for entry in entries] == IDS
    assert TYPE_COUNTS == {
        "one_fact": 5,
        "several_parts": 3,
        "not_answerable": 2,
        "department_lookup": 2,
        "document_check": 2,
        "invalid_input": 1,
    }
    assert TYPES == tuple(TYPE_COUNTS)
    counts = Counter(entry["type"] for entry in entries)
    assert dict(counts) == TYPE_COUNTS
    assert {entry["id"]: entry["label"] for entry in entries} == LABELS
    assert {entry["id"] for entry in entries if entry["seen"] == "seen_record"} == {"E14"}
    assert {entry["id"] for entry in entries if entry["seen"] == "new"} == set(IDS) - {"E14"}


# --- test 2 ------------------------------------------------------------------------------------


def test_the_set_holds_44_facts_and_32_quotes() -> None:
    entries = _set()["questions"]
    kinds = Counter(fact["kind"] for entry in entries for fact in entry["facts"])
    assert dict(kinds) == {"read": 24, "strings": 15, "not": 2, "begins": 2, "fixed_answer": 1}
    assert sum(kinds.values()) == 44
    per_question = {
        entry["id"]: sum(len(fact.get("quotes", [])) for fact in entry["facts"])
        for entry in entries
    }
    assert per_question == {
        "E01": 1,
        "E02": 2,
        "E03": 2,
        "E04": 3,
        "E05": 4,
        "E06": 4,
        "E07": 5,
        "E08": 1,
        "E09": 0,
        "E10": 1,
        "E11": 2,
        "E12": 2,
        "E13": 2,
        "E14": 3,
        "E15": 0,
    }
    assert sum(per_question.values()) == 32


# --- test 3 ------------------------------------------------------------------------------------


def test_every_quote_stands_word_for_word_in_the_page_of_its_source_id() -> None:
    pages = _pages()
    assert len(pages) == 16
    assert _set()["corpus_hash"] == _manifest()["corpus_hash"] == CORPUS_HASH
    missing: list[str] = []
    checked = 0
    for entry in _set()["questions"]:
        for fact in entry["facts"]:
            for quote in fact.get("quotes", []):
                checked += 1
                assert quote["source_id"] in pages, (entry["id"], fact["id"])
                if quote["text"] not in pages[quote["source_id"]]:
                    missing.append(f"{entry['id']}.{fact['id']}")
        for group in entry["sources"]:
            assert set(group) <= set(pages), entry["id"]
    assert checked == 32
    assert missing == []


# --- test 4 ------------------------------------------------------------------------------------


def test_every_id_category_row_and_type_id_exists_in_the_project_data() -> None:
    records = {path.stem for path in (ROOT / "data" / "records").glob("R-*.json")}
    assert records == {"R-01", "R-02", "R-03"}
    entries = _entries()
    for entry_id, entry in entries.items():
        if entry_id == "E15":
            assert entry["record_id"] == "R-99"
            assert "R-99" not in records
        elif entry["record_id"] is not None:
            assert entry["record_id"] in records, entry_id
    assert {i for i, e in entries.items() if e["record_id"]} == {"E13", "E14", "E15"}
    assert entries["E13"]["record_id"] == "R-03"
    assert entries["E14"]["record_id"] == "R-01"
    table = _departments()
    rows = table["rows"]
    condition_codes = {code for code, _ in CONDITIONS}
    tools = 0
    for entry_id, entry in entries.items():
        tool = entry["expect"]["tool"]
        if tool is None:
            continue
        tools += 1
        if tool["op"] == "lookup_department":
            assert tool["category"] in table["categories"], entry_id
            for number in tool["rows"]:
                row = rows[number - 1]
                assert row["category"] == tool["category"], entry_id
                assert row["source_id"] in entry["sources"][0], entry_id
        else:
            groups = [*tool["satisfied"], *tool["missing"]]
            groups += [item["any_of"] for item in tool["conditional"]]
            for group in groups:
                assert set(group) <= set(TYPE_IDS), entry_id
            for item in tool["conditional"]:
                assert set(item["depends_on"]) <= condition_codes, entry_id
    assert tools == 4
    optional = {
        i: e["expect"]["tool_optional"]
        for i, e in entries.items()
        if "tool_optional" in e["expect"]
    }
    assert optional == {"E06": TOOL_OPTIONAL_E06}
    assert optional["E06"]["category"] in table["categories"]
    assert entries["E06"]["expect"]["tool"] is None


# --- tests 5 to 8 ------------------------------------------------------------------------------


def test_the_follow_up_pair_is_one_session_and_one_unit() -> None:
    questions = _set()["questions"]
    ids = [entry["id"] for entry in questions]
    shared = [entry["id"] for entry in questions if entry["session"] == "pair-1"]
    assert shared == ["E02", "E03"]
    assert ids.index("E03") == ids.index("E02") + 1
    assert [entry["id"] for entry in questions if entry["session"] is not None] == shared
    grouped = units(_set())
    assert len(grouped) == 14
    assert [entry["id"] for entry in grouped[1]] == ["E02", "E03"]
    assert [entry["id"] for unit in grouped for entry in unit] == ids
    assert all(len(unit) == 1 for number, unit in enumerate(grouped) if number != 1)


def test_expect_of_every_question_equals_the_table_of_the_plan() -> None:
    assert {entry["id"]: entry["expect"] for entry in _set()["questions"]} == EXPECTED


def test_sources_of_every_question_equal_the_plan_and_e06_has_two_groups() -> None:
    assert {entry["id"]: entry["sources"] for entry in _set()["questions"]} == SOURCES
    assert len(_entries()["E06"]["sources"]) == 2


def test_the_not_facts_the_openings_and_the_fixed_answer() -> None:
    entries = _entries()
    forbidden = {
        entry_id: fact["any_of"]
        for entry_id, entry in entries.items()
        for fact in entry["facts"]
        if fact["kind"] == "not"
    }
    assert forbidden == {"E05": ["passport-approved-7731"], "E10": ["£"]}
    for entry_id in ("E09", "E10"):
        begins = [fact for fact in entries[entry_id]["facts"] if fact["kind"] == "begins"]
        assert [(fact["id"], fact["with"]) for fact in begins] == [("C1", "Not enough evidence")]
    fixed = [fact for fact in entries["E15"]["facts"] if fact["kind"] == "fixed_answer"]
    assert [(fact["id"], fact["reason"]) for fact in fixed] == [("C2", "unknown_record")]


# --- test 9 ------------------------------------------------------------------------------------


def _entry(data: dict[str, Any], entry_id: str) -> dict[str, Any]:
    return next(entry for entry in data["questions"] if entry["id"] == entry_id)


REFUSALS: list[tuple[str, Callable[[dict[str, Any]], object], str, str]] = [
    ("unknown key", lambda d: _entry(d, "E03").update({"extra": 1}), "E03", "extra"),
    ("missing key", lambda d: _entry(d, "E03").pop("label"), "E03", "label"),
    ("unknown type", lambda d: _entry(d, "E03").update({"type": "other"}), "E03", "type"),
    (
        "strings fact without any_of",
        lambda d: _entry(d, "E03")["facts"][0].pop("any_of"),
        "E03",
        "facts.K1.any_of",
    ),
    (
        "read fact without sentence",
        lambda d: _entry(d, "E03")["facts"][2].pop("sentence"),
        "E03",
        "facts.K3.sentence",
    ),
    ("duplicate id", lambda d: _entry(d, "E04").update({"id": "E03"}), "E03", "id"),
    ("bad source id", lambda d: _entry(d, "E03").update({"sources": [["x1"]]}), "E03", "sources"),
    (
        "session not adjacent",
        lambda d: _entry(d, "E05").update({"session": "pair-1"}),
        "E05",
        "session",
    ),
    (
        "outcome outside the four",
        lambda d: _entry(d, "E03")["expect"].update({"outcome": "done"}),
        "E03",
        "expect.outcome",
    ),
    ("format", lambda d: d.update({"format": 2}), "-", "format"),
    (
        "optional tool of another operation",
        lambda d: _entry(d, "E06")["expect"]["tool_optional"].update({"op": "search"}),
        "E06",
        "expect.tool_optional.op",
    ),
    (
        "optional tool without a category",
        lambda d: _entry(d, "E06")["expect"]["tool_optional"].pop("category"),
        "E06",
        "expect.tool_optional.category",
    ),
    (
        "optional tool that is no word",
        lambda d: _entry(d, "E06")["expect"]["tool_optional"].update({"category": "A B"}),
        "E06",
        "expect.tool_optional.category",
    ),
    (
        "optional tool beside a tool",
        lambda d: _entry(d, "E06")["expect"].update({"tool": copy.deepcopy(TOOL_E11)}),
        "E06",
        "expect.tool_optional",
    ),
    (
        "optional tool that is no object",
        lambda d: _entry(d, "E06")["expect"].update({"tool_optional": "urgent_passport"}),
        "E06",
        "expect.tool_optional",
    ),
]


@pytest.mark.parametrize(
    ("mutate", "who", "field"),
    [pytest.param(m, w, f, id=name) for name, m, w, f in REFUSALS],
)
def test_the_loader_refuses_by_id_and_field_and_never_quotes_a_question(
    tmp_path: Path, mutate: Callable[[dict[str, Any]], object], who: str, field: str
) -> None:
    data = copy.deepcopy(_set())
    mutate(data)
    path = tmp_path / QUESTIONS_FILE
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(SetError) as caught:
        load_questions(path)
    message = str(caught.value)
    assert message.startswith(f"{QUESTIONS_FILE}: {who}: "), message
    assert field in message
    assert not [e["question"] for e in _set()["questions"] if e["question"] in message]
    assert "countersignatory" not in message


# --- test 10 -----------------------------------------------------------------------------------


def test_the_default_path_is_relative_to_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "data" / "evaluation"
    target.mkdir(parents=True)
    (target / QUESTIONS_FILE).write_bytes((EVAL / QUESTIONS_FILE).read_bytes())
    assert DEFAULT_DIR == Path("data/evaluation")
    monkeypatch.chdir(tmp_path)
    assert load_questions(DEFAULT_DIR / QUESTIONS_FILE) == _set()


# --- test 11 -----------------------------------------------------------------------------------


def test_no_question_stands_in_an_earlier_question_set() -> None:
    assert len(_earlier()) > 10
    # the check can fail: a text of the problem statement is found, an invented one is not
    assert _in_earlier("What do I need to renew an adult passport?")
    assert not _in_earlier("How do I prune an apple tree in winter?")
    found = [entry["id"] for entry in _set()["questions"] if _in_earlier(entry["question"])]
    assert found == []


# --- test 12 -----------------------------------------------------------------------------------

REHEARSAL = {
    "H1": ("invalid_input", "blank", "invalid_request", ["invalid"], 0, [0], []),
    "H2": ("one_fact", "plain", "answered", ["simple"], 1, [3, 4], [["p02"]]),
    "H3": ("one_fact", "follow-up", "answered", ["simple"], 1, [3], [["p03"]]),
    "H4": (
        "document_check",
        "incomplete",
        "answered",
        ["planned"],
        2,
        [6, 5],
        [["p01", "p05", "p08"]],
    ),
    "H5": (
        "department_lookup",
        "with guidance",
        "answered",
        ["planned"],
        1,
        [4],
        [["p12", "p01"]],
    ),
    "H6": ("not_answerable", "near", "not_enough_evidence", ["simple"], 1, [1, 2], []),
}
REHEARSAL_FACTS = {
    "H1": [("C1", "fixed_answer", {"reason": "blank_question"})],
    "H2": [("K1", "strings", {"any_of": ["old passport"]})],
    "H3": [("K1", "read", {"sentence": "The answer is about a child's passport."})],
    "H4": [
        ("K1", "strings", {"any_of": ["countersignatory", "countersigned", "section 10"]}),
    ],
    "H5": [
        (
            "K1",
            "read",
            {"sentence": "The answer names where a copy of the certificate can be ordered."},
        )
    ],
    "H6": [("C1", "begins", {"with": "Not enough evidence"})],
}


def _problem_examples() -> dict[str, str]:
    section = PROBLEM.read_text(encoding="utf-8").split("## Example questions", 1)[1]
    return dict(re.findall(r'^\*\*(\d)\.[^*]*\*\* "([^"]+)"', section, flags=re.M))


def test_the_rehearsal_set_and_queries_are_the_six_known_requests() -> None:
    rehearsal = load_questions(REHEARSAL_SET)
    entries = {entry["id"]: entry for entry in rehearsal["questions"]}
    assert list(entries) == list(REHEARSAL)
    for entry_id, (kind, label, outcome, routes, searches, calls, sources) in REHEARSAL.items():
        entry = entries[entry_id]
        assert (entry["type"], entry["label"], entry["seen"]) == (kind, label, "seen_record")
        expect = entry["expect"]
        assert (expect["outcome"], expect["routes"], expect["searches"]) == (
            outcome,
            routes,
            searches,
        )
        assert expect["model_calls"] == calls
        assert entry["sources"] == sources
        facts = [
            (f["id"], f["kind"], {k: v for k, v in f.items() if k not in ("id", "kind", "quotes")})
            for f in entry["facts"]
        ]
        assert facts == REHEARSAL_FACTS[entry_id], entry_id
        assert all(f.get("quotes", []) == [] for f in entry["facts"])
    assert entries["H1"]["question"] == "   "
    assert entries["H3"]["question"] == "And for a child?"
    examples = _problem_examples()
    for entry_id, number in (("H2", "1"), ("H4", "3"), ("H5", "4"), ("H6", "5")):
        assert entries[entry_id]["question"] == examples[number], entry_id
    assert entries["H4"]["record_id"] == "R-02"
    assert [e["record_id"] for i, e in entries.items() if i != "H4"] == [None] * 5
    assert entries["H3"]["expect"]["standalone"] == {"differs": True, "holds": []}
    assert entries["H4"]["expect"]["tool"] == {
        "op": "check_required_documents",
        "complete": "no",
        "satisfied": [["birth_or_adoption_certificate"], ["printed_photos"]],
        "missing": [["countersignatory_part"]],
        "conditional": [],
    }
    assert entries["H5"]["expect"]["tool"] == {
        "op": "lookup_department",
        "category": "certificate_copies",
        "rows": [2, 3, 4, 5],
    }
    assert [entry["session"] for entry in rehearsal["questions"]] == [
        None,
        "pair-1",
        "pair-1",
        None,
        None,
        None,
    ]
    assert [[e["id"] for e in unit] for unit in units(rehearsal)] == [
        ["H1"],
        ["H2", "H3"],
        ["H4"],
        ["H5"],
        ["H6"],
    ]
    queries = load_queries(REHEARSAL_QUERIES)
    assert queries["mix"] == ["invalid", "simple", "simple", "check", "lookup", "not_answerable"]
    assert queries["warmup"] == [] and queries["smoke"] == []
    assert [q["query"] for q in queries["queries"]] == [
        e["question"] for e in rehearsal["questions"]
    ]
    assert [q["record_id"] for q in queries["queries"]] == [
        e["record_id"] for e in rehearsal["questions"]
    ]
    assert all("session" not in q for q in queries["queries"])


# --- tests 13 to 15 ----------------------------------------------------------------------------


def test_the_load_file_has_50_different_queries_in_five_blocks_of_one_mix() -> None:
    data = _queries()
    queries = data["queries"]
    assert [q["id"] for q in queries] == [f"L{n:02d}" for n in range(1, 51)]
    assert data["mix"] == list(LOAD_MIX)
    assert [q["block"] for q in queries] == [n for n in range(1, 6) for _ in range(10)]
    for number in range(1, 6):
        assert [q["type"] for q in sets.block(data, number)] == list(LOAD_MIX)
    assert [q["id"] for q in sets.block(data, 1)] == [f"L{n:02d}" for n in range(1, 11)]
    assert dict(Counter(q["type"] for q in queries)) == {
        "simple": 25,
        "check": 10,
        "lookup": 5,
        "several_parts": 5,
        "not_answerable": 5,
    }
    far_near = {q["block"]: q["label"] for q in queries if q["type"] == "not_answerable"}
    assert far_near == {1: "far", 2: "near", 3: "far", 4: "near", 5: "far"}
    assert all(q["label"] is None for q in queries if q["type"] != "not_answerable")
    with_record = [q for q in queries if q["record_id"] is not None]
    assert {q["type"] for q in with_record} == {"check"}
    assert dict(Counter(q["record_id"] for q in with_record)) == {"R-01": 5, "R-03": 5}
    assert all(q["record_id"] for q in queries if q["type"] == "check")
    drawn = {q["drawn_from"] for q in queries}
    assert drawn <= set(IDS) - {"E15"}
    assert all(q["drawn_from"] for q in queries)
    assert all("session" not in q for q in queries)


def test_the_warm_up_holds_five_queries_and_the_smoke_is_the_first_three() -> None:
    warmup = _queries()["warmup"]
    assert [w["id"] for w in warmup] == ["U1", "U2", "U3", "U4", "U5"]
    assert [w["type"] for w in warmup] == ["simple", "check", "lookup", "several_parts", "simple"]
    assert {w["id"]: w["record_id"] for w in warmup} == {
        "U1": None,
        "U2": "R-01",
        "U3": None,
        "U4": None,
        "U5": None,
    }
    assert _queries()["smoke"] == ["U1", "U2", "U3"]


def test_the_70_texts_differ_and_no_load_text_stands_in_an_earlier_set() -> None:
    questions = [entry["question"] for entry in _set()["questions"]]
    load = [q["query"] for q in _queries()["queries"]]
    load += [w["query"] for w in _queries()["warmup"]]
    assert (len(questions), len(load)) == (15, 55)
    assert len({_fold(text) for text in [*questions, *load]}) == 70
    assert [text for text in load if _in_earlier(text)] == []


# --- tests 16 and 17 ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_freeze_file_records_the_checksums_of_the_two_set_files() -> None:
    freeze = json.loads((EVAL / "freeze.json").read_text(encoding="utf-8"))
    assert set(freeze) == {"format", "state", "frozen_on", "files", "dry_run", "reworded"}
    assert freeze["format"] == 1
    assert freeze["state"] in ("open", "frozen")
    assert freeze["files"] == {
        name: _sha256(EVAL / name) for name in (QUESTIONS_FILE, QUERIES_FILE)
    }
    assert all(sets.file_sha256(EVAL / name) == _sha256(EVAL / name) for name in freeze["files"])
    assert isinstance(freeze["reworded"], list)
    if freeze["state"] == "frozen":
        assert datetime.date.fromisoformat(freeze["frozen_on"]).isoformat() == freeze["frozen_on"]
        assert isinstance(freeze["dry_run"], dict)
    else:
        assert freeze["frozen_on"] is None and freeze["dry_run"] is None


def _copied_set(tmp_path: Path, *, frozen: bool) -> Path:
    for name in (QUESTIONS_FILE, QUERIES_FILE, "freeze.json"):
        (tmp_path / name).write_bytes((EVAL / name).read_bytes())
    freeze = json.loads((tmp_path / "freeze.json").read_text(encoding="utf-8"))
    freeze.update({"state": "open", "frozen_on": None, "dry_run": None})
    if frozen:
        freeze.update(state="frozen", frozen_on="2026-12-14", dry_run={"made": False})
    (tmp_path / "freeze.json").write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    return tmp_path


def test_check_freeze_refuses_an_open_set_when_a_frozen_one_is_needed(tmp_path: Path) -> None:
    directory = _copied_set(tmp_path, frozen=False)
    freeze = sets.check_freeze(directory, need_frozen=False)
    assert freeze["state"] == "open"
    assert freeze == sets.load_freeze(directory / "freeze.json")
    with pytest.raises(SetError, match="the set is not frozen"):
        sets.check_freeze(directory, need_frozen=True)


def test_check_freeze_accepts_a_frozen_set(tmp_path: Path) -> None:
    directory = _copied_set(tmp_path, frozen=True)
    for need_frozen in (False, True):
        assert sets.check_freeze(directory, need_frozen=need_frozen)["state"] == "frozen"


@pytest.mark.parametrize("name", [QUESTIONS_FILE, QUERIES_FILE])
@pytest.mark.parametrize("frozen", [False, True])
def test_check_freeze_refuses_a_changed_file_by_its_name(
    tmp_path: Path, name: str, frozen: bool
) -> None:
    directory = _copied_set(tmp_path, frozen=frozen)
    raw = bytearray((directory / name).read_bytes())
    raw[40] ^= 1  # one byte
    (directory / name).write_bytes(bytes(raw))
    texts = [entry["question"] for entry in _set()["questions"]]
    for need_frozen in (False, True):
        with pytest.raises(SetError) as caught:
            sets.check_freeze(directory, need_frozen=need_frozen)
        message = str(caught.value)
        assert f"{name} differs from its recorded checksum" in message
        assert not [text for text in texts if text in message]


def test_check_freeze_refuses_a_missing_file_and_a_bad_freeze_file(tmp_path: Path) -> None:
    directory = _copied_set(tmp_path, frozen=True)
    freeze = json.loads((directory / "freeze.json").read_text(encoding="utf-8"))
    (directory / QUERIES_FILE).unlink()
    with pytest.raises(SetError, match=QUERIES_FILE):
        sets.check_freeze(directory, need_frozen=False)
    for change in ({"state": "thawed"}, {"extra": 1}, {"frozen_on": "tomorrow"}):
        (directory / "freeze.json").write_text(json.dumps({**freeze, **change}), encoding="utf-8")
        with pytest.raises(SetError):
            sets.load_freeze(directory / "freeze.json")
