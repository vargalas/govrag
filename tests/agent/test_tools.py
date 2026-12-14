"""The two structured tools, the envelope, and the code that resolves and compares a list of
required documents (plan 05-01, Task 2, tests 19 to 42).

Default suite (D5-12, D5-13, D5-15). ``TABLE`` is the committed department table, ``TOOLS`` its
tools, and the records are the committed ones. ``ITEMS`` is a requirement list of seven items, in
the form that a row of the requirements table gives (``RequirementRow.as_item``); the table itself
is tested in ``test_requirements_table.py``. Its two chunk ids are made up for the test.

A tool whose function records its calls shows that invalid arguments never reach the function.
A sentinel in each bad value, and in a key, shows that no error quotes the arguments.
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
from typing import Any

import pydantic
import pytest
from langchain_core.tools import StructuredTool

from govrag.agent import tools as tools_module
from govrag.agent.lookup import DepartmentRow, DepartmentTable, load_departments
from govrag.agent.records import Record, load_records
from govrag.agent.tools import (
    CHECK,
    LOOKUP,
    build_tools,
    failed,
    ok,
    resolve_requirements,
    run_tool,
)
from govrag.agent.vocabulary import CONDITION_CODES, IF_APPLICABLE

ROOT = Path(__file__).resolve().parents[2]
TABLE = load_departments(ROOT / "data" / "lookup" / "departments.json")
TOOLS = build_tools(TABLE)
RECORDS = load_records(ROOT / "data" / "records")

CHUNKS = ["p01-aaaaaaaaaaa1", "p01-aaaaaaaaaaa2"]
ITEMS = [
    {"any_of": ["birth_or_adoption_certificate"], "only_if": [], "chunk_id": CHUNKS[0]},
    {
        "any_of": [
            "parent_uk_birth_certificate",
            "parent_registration_or_naturalisation_certificate",
            "parent_british_passport",
            "parent_immigration_status_evidence",
        ],
        "only_if": ["born_in_uk", "born_after_1982"],
        "chunk_id": CHUNKS[0],
    },
    {
        "any_of": ["parents_marriage_certificate"],
        "only_if": ["born_after_1982", "parent_document_is_fathers"],
        "chunk_id": CHUNKS[0],
    },
    {"any_of": ["printed_photos"], "only_if": ["paper_application"], "chunk_id": CHUNKS[1]},
    {"any_of": ["countersignatory_part"], "only_if": ["paper_application"], "chunk_id": CHUNKS[1]},
    {"any_of": ["digital_photo"], "only_if": ["online_application"], "chunk_id": CHUNKS[1]},
    {
        "any_of": ["identity_confirmed_online"],
        "only_if": ["online_application"],
        "chunk_id": CHUNKS[1],
    },
]
CERTIFICATE = ["birth_or_adoption_certificate"]
PARENT_GROUP = ITEMS[1]["any_of"]
MARRIAGE = ["parents_marriage_certificate"]
PRINTED = ["printed_photos"]
COUNTERSIGNATORY = ["countersignatory_part"]
DIGITAL = ["digital_photo"]
ONLINE_IDENTITY = ["identity_confirmed_online"]
P12 = "https://www.gov.uk/order-copy-birth-death-marriage-certificate"
SENTINEL = "zz-sentinel-" + "argument"


def facts(record: Record) -> dict[str, Any]:
    return {"route": record.route, "born_in": record.born_in, "date_of_birth": record.date_of_birth}


def resolved_for(record: Record) -> tuple[list[dict[str, Any]], int]:
    return resolve_requirements(ITEMS, **facts(record))


def check(record: Record, supplied: list[str] | None = None) -> dict[str, Any]:
    resolved, _ = resolved_for(record)
    documents = list(record.documents) if supplied is None else supplied
    return run_tool(TOOLS, CHECK, {"supplied": documents, "requirements": resolved})


def groups(items: list[dict[str, Any]]) -> set[frozenset[str]]:
    """The items as the sets of their any_of groups, the form Phase 7 stores (D5-15)."""
    return {frozenset(item["any_of"]) for item in items}


def spies(calls: list[dict[str, Any]]) -> dict[str, StructuredTool]:
    """The two tools with the committed schemas and a function that records its calls."""

    def record_call(**arguments: Any) -> dict[str, Any]:
        calls.append(arguments)
        return ok({}, [])

    return {
        name: StructuredTool.from_function(
            func=record_call,
            name=name,
            description="Records its calls.",
            args_schema=tool.args_schema,
        )
        for name, tool in TOOLS.items()
    }


def raising(error: BaseException) -> dict[str, StructuredTool]:
    """The lookup with the committed schema and a function that raises ``error``."""

    def fail(**arguments: Any) -> dict[str, Any]:
        raise error

    return {
        LOOKUP: StructuredTool.from_function(
            func=fail, name=LOOKUP, description="Fails.", args_schema=TOOLS[LOOKUP].args_schema
        )
    }


def requirement(**changes: Any) -> dict[str, Any]:
    return {"any_of": COUNTERSIGNATORY, "chunk_id": CHUNKS[1], "depends_on": []} | changes


def requirement_without(key: str) -> dict[str, Any]:
    item = requirement()
    del item[key]
    return item


# --- test 19: two structured tools ----------------------------------------------------------------


def test_19_build_tools_gives_the_two_structured_tools() -> None:
    assert (LOOKUP, CHECK) == ("lookup_department", "check_required_documents")
    assert set(TOOLS) == {LOOKUP, CHECK} and len(TOOLS) == 2
    for name, tool in TOOLS.items():
        assert isinstance(tool, StructuredTool)
        assert tool.name == name
        assert tool.description.strip()
        assert "synthetic" in tool.description
        schema = tool.args_schema
        assert isinstance(schema, type) and issubclass(schema, pydantic.BaseModel)
        assert schema.model_config.get("extra") == "forbid"
    assert set(TOOLS[LOOKUP].args_schema.model_fields) == {"category"}
    assert set(TOOLS[CHECK].args_schema.model_fields) == {"supplied", "requirements"}


# --- test 20: the envelope ------------------------------------------------------------------------


def test_20_ok_and_failed_give_the_two_envelopes() -> None:
    envelope = ok({"answer": "yes"}, [CHUNKS[0]])
    assert envelope == {
        "status": "ok",
        "result": {"answer": "yes"},
        "evidence": [CHUNKS[0]],
        "error": None,
        "synthetic": True,
    }
    error = failed("the reason", retryable=False)
    assert error == {
        "status": "error",
        "result": None,
        "evidence": [],
        "error": {"description": "the reason", "retryable": False},
        "synthetic": True,
    }
    for made in (envelope, error):
        assert list(made) == ["status", "result", "evidence", "error", "synthetic"]
    assert failed("again", retryable=True)["error"]["retryable"] is True


# --- test 21: an unknown tool ---------------------------------------------------------------------


def test_21_an_unknown_tool_gives_an_error_that_is_not_retryable_and_calls_nothing() -> None:
    calls: list[dict[str, Any]] = []
    tools = spies(calls)
    for name in ("prepare_referral", SENTINEL, "LOOKUP_DEPARTMENT"):
        envelope = run_tool(tools, name, {"category": "certificate_copies"})
        assert envelope["status"] == "error"
        assert envelope["error"]["retryable"] is False
        assert envelope["error"]["description"].startswith("unknown tool")
        assert (envelope["result"], envelope["evidence"], envelope["synthetic"]) == (None, [], True)
        assert name not in json.dumps(envelope)
    assert calls == []
    # The spies do run with a right name and right arguments.
    assert run_tool(tools, LOOKUP, {"category": "certificate_copies"})["status"] == "ok"
    assert calls == [{"category": "certificate_copies"}]


# --- test 22: invalid arguments never reach the function ------------------------------------------

GOOD = [requirement()]
# Each case: the tool, the arguments, and the field names that the description lists.
INVALID = [
    pytest.param(LOOKUP, {}, "category", id="lookup-category-missing"),
    pytest.param(LOOKUP, {"category": SENTINEL}, "category", id="lookup-category-unknown"),
    pytest.param(LOOKUP, {"category": ["urgent_passport"]}, "category", id="lookup-category-list"),
    pytest.param(
        LOOKUP,
        {"category": "certificate_copies", "name": SENTINEL},
        "unknown_field",
        id="lookup-extra-key",
    ),
    pytest.param(
        LOOKUP,
        {"category": "certificate_copies", f"{SENTINEL} key": 1},
        "unknown_field",
        id="lookup-extra-key-of-free-text",
    ),
    pytest.param(
        LOOKUP,
        {"type": "tool_call", "name": LOOKUP, "args": {"category": "urgent_passport"}, "id": "x"},
        "category, unknown_field",
        id="lookup-arguments-shaped-as-a-tool-call",
    ),
    pytest.param(CHECK, {"requirements": GOOD}, "supplied", id="check-supplied-missing"),
    pytest.param(
        CHECK,
        {"supplied": ["printed_photos", SENTINEL], "requirements": GOOD},
        "supplied",
        id="check-supplied-unknown-type",
    ),
    pytest.param(
        CHECK,
        {"supplied": ["printed_photos", "printed_photos"], "requirements": GOOD},
        "supplied",
        id="check-supplied-twice",
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [requirement(any_of=[])]},
        "requirements.any_of",
        id="check-any-of-empty",
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [requirement(any_of=["printed_photos", SENTINEL])]},
        "requirements.any_of",
        id="check-any-of-unknown-type",
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [requirement(depends_on=[SENTINEL])]},
        "requirements.depends_on",
        id="check-depends-on-unknown-code",
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [requirement(depends_on=["born_on_a_tuesday"])]},
        "requirements.depends_on",
        id="check-depends-on-other-code",
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [requirement(chunk_id=SENTINEL)]},
        "requirements.chunk_id",
        id="check-chunk-id-other",
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [requirement(chunk_id="p01-AAAAAAAAAAA1")]},
        "requirements.chunk_id",
        id="check-chunk-id-capitals",
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [requirement(chunk_id="p1-aaaaaaaaaaaa")]},
        "requirements.chunk_id",
        id="check-chunk-id-one-digit",
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [requirement(chunk_id="p01-aaaaaaaaaaa")]},
        "requirements.chunk_id",
        id="check-chunk-id-eleven-hex-digits",
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [requirement(chunk_id=CHUNKS[1] + "\n")]},
        "requirements.chunk_id",
        id="check-chunk-id-with-a-newline",
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [requirement_without("depends_on")]},
        "requirements.depends_on",
        id="check-depends-on-missing",
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [requirement(note=SENTINEL)]},
        "requirements.unknown_field",
        id="check-extra-key-in-a-requirement",
    ),
    pytest.param(
        CHECK, {"supplied": [], "requirements": []}, "requirements", id="check-requirements-empty"
    ),
    pytest.param(
        CHECK,
        {"supplied": [], "requirements": [SENTINEL]},
        "requirements",
        id="check-requirement-not-an-object",
    ),
    pytest.param(
        CHECK,
        {"supplied": [SENTINEL], "requirements": [], "extra": SENTINEL},
        "requirements, supplied, unknown_field",
        id="check-three-faults",
    ),
]


@pytest.mark.parametrize(("name", "arguments", "fields"), INVALID)
def test_22_invalid_arguments_give_an_error_and_never_reach_the_function(
    name: str, arguments: dict[str, Any], fields: str
) -> None:
    calls: list[dict[str, Any]] = []
    envelope = run_tool(spies(calls), name, arguments)
    assert calls == []
    assert envelope == {
        "status": "error",
        "result": None,
        "evidence": [],
        "error": {"description": f"invalid arguments: {fields}", "retryable": False},
        "synthetic": True,
    }
    assert SENTINEL not in json.dumps(envelope)
    assert run_tool(TOOLS, name, arguments) == envelope


def test_22_the_seven_codes_and_the_marker_are_valid_in_depends_on() -> None:
    calls: list[dict[str, Any]] = []
    depends_on = [*CONDITION_CODES, IF_APPLICABLE]
    arguments = {"supplied": [], "requirements": [requirement(depends_on=depends_on)]}
    assert run_tool(spies(calls), CHECK, arguments)["status"] == "ok"
    assert len(calls) == 1


# --- test 23: a failing function ------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [OSError(SENTINEL), FileNotFoundError(2, SENTINEL), ConnectionResetError(SENTINEL)],
    ids=["os-error", "file-not-found", "connection-reset"],
)
def test_23_an_os_error_gives_a_retryable_error_with_its_class_name_only(
    error: OSError,
) -> None:
    envelope = run_tool(raising(error), LOOKUP, {"category": "certificate_copies"})
    assert envelope == {
        "status": "error",
        "result": None,
        "evidence": [],
        "error": {"description": type(error).__name__, "retryable": True},
        "synthetic": True,
    }
    assert SENTINEL not in json.dumps(envelope)


@pytest.mark.parametrize(
    "error",
    [RuntimeError(SENTINEL), KeyError(SENTINEL), ValueError(SENTINEL)],
    ids=["runtime-error", "key-error", "value-error"],
)
def test_23_any_other_exception_leaves_run_tool_as_it_is(error: Exception) -> None:
    with pytest.raises(type(error)) as caught:
        run_tool(raising(error), LOOKUP, {"category": "certificate_copies"})
    assert caught.value is error


# --- test 24: no client, no file, and a result that survives JSON ---------------------------------

BANNED_MODULES = (
    "langgraph",
    "openai",
    "langchain_openai",
    "httpx",
    "requests",
    "aiohttp",
    "urllib3",
    "urllib.request",
    "http.client",
    "socket",
    "psycopg",
    "psycopg2",
    "psycopg_pool",
    "govrag.llm",
    "govrag.db",
    "govrag.rag",
)
BANNED_CALLS = ("open", "print", "read_text", "read_bytes")


def breaches(source: str) -> list[str]:
    """The banned modules the source imports and the banned functions it calls."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            modules = []
        for module in modules:
            if any(module == name or module.startswith(f"{name}.") for name in BANNED_MODULES):
                found.append(f"imports {module}")
        if isinstance(node, ast.Call):
            func = node.func
            called = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else ""
            )
            if called in BANNED_CALLS:
                found.append(f"calls {called}")
    return found


def test_24_tools_py_imports_no_client_and_opens_nothing() -> None:
    assert breaches(
        "import langgraph.graph\nfrom openai import OpenAI\nimport httpx\n"
        "from psycopg import connect\nfrom govrag.llm.chat import x\n"
        "open('f')\nprint(1)\nPath('f').read_text()\n"
    ) == [
        "imports langgraph.graph",
        "imports openai",
        "imports httpx",
        "imports psycopg",
        "imports govrag.llm.chat",
        "calls open",
        "calls print",
        "calls read_text",
    ]
    assert breaches("import json\nfrom langchain_core.tools import StructuredTool\n") == []
    assert breaches(Path(tools_module.__file__).read_text(encoding="utf-8")) == []


def test_24_a_result_survives_json() -> None:
    envelopes = [run_tool(TOOLS, LOOKUP, {"category": category}) for category in TABLE.categories]
    envelopes += [check(record) for record in RECORDS.values()]
    for envelope in envelopes:
        assert envelope["status"] == "ok"
        assert json.loads(json.dumps(envelope)) == envelope


# --- tests 25 to 27: lookup_department ------------------------------------------------------------


def test_25_certificate_copies_gives_the_four_rows_and_p12_once() -> None:
    envelope = run_tool(TOOLS, LOOKUP, {"category": "certificate_copies"})
    assert (envelope["status"], envelope["error"], envelope["synthetic"]) == ("ok", None, True)
    result = envelope["result"]
    assert list(result) == ["category", "rows"]
    assert result["category"] == "certificate_copies"
    assert result["rows"] == [
        {"office": row.office, "how": row.how, "source_id": row.source_id, "address": row.address}
        for row in TABLE.rows_of("certificate_copies")
    ]
    assert [row["office"] for row in result["rows"]] == [
        "General Register Office, for England and Wales",
        "The local register office where the birth, death or marriage was registered",
        "The separate process for certificates in Scotland",
        "The separate process for certificates in Northern Ireland",
    ]
    assert all(list(row) == ["office", "how", "source_id", "address"] for row in result["rows"])
    assert envelope["evidence"] == [{"source_id": "p12", "address": P12}]


def test_26_urgent_passport_gives_two_rows_and_every_category_one_at_least() -> None:
    envelope = run_tool(TOOLS, LOOKUP, {"category": "urgent_passport"})
    assert len(envelope["result"]["rows"]) == 2
    assert envelope["evidence"] == [
        {"source_id": "p11", "address": "https://www.gov.uk/get-a-passport-urgently"}
    ]
    assert len(TABLE.categories) == 8
    for category in TABLE.categories:
        envelope = run_tool(TOOLS, LOOKUP, {"category": category})
        assert envelope["status"] == "ok", category
        assert envelope["result"]["rows"], category


def test_26_the_evidence_names_each_page_once_in_row_order() -> None:
    def row(source_id: str, address: str) -> DepartmentRow:
        return DepartmentRow("mixed", "An office", "It is reached on the page.", source_id, address)

    p13 = "https://www.gov.uk/passport-advice-line"
    table = DepartmentTable(
        categories={"mixed": "a request that two pages answer"},
        rows=(row("p13", p13), row("p12", P12), row("p13", p13)),
    )
    tools = build_tools(table)
    envelope = run_tool(tools, LOOKUP, {"category": "mixed"})
    assert [item["source_id"] for item in envelope["result"]["rows"]] == ["p13", "p12", "p13"]
    assert envelope["evidence"] == [
        {"source_id": "p13", "address": p13},
        {"source_id": "p12", "address": P12},
    ]
    # The lookup's categories are the categories of its own table.
    refused = run_tool(tools, LOOKUP, {"category": "certificate_copies"})
    assert refused["error"] == {"description": "invalid arguments: category", "retryable": False}


def test_27_the_lookup_is_repeatable_and_a_changed_result_leaves_the_table() -> None:
    first = run_tool(TOOLS, LOOKUP, {"category": "certificate_copies"})
    second = run_tool(TOOLS, LOOKUP, {"category": "certificate_copies"})
    assert first == second
    kept = copy.deepcopy(second)
    first["result"]["rows"][0]["office"] = SENTINEL
    first["result"]["rows"].pop()
    first["evidence"].clear()
    assert run_tool(TOOLS, LOOKUP, {"category": "certificate_copies"}) == kept
    assert TABLE.rows_of("certificate_copies")[0].office == kept["result"]["rows"][0]["office"]


# --- tests 30 to 35: resolve_requirements ---------------------------------------------------------


def test_30_r01_keeps_five_items_and_drops_the_two_online_ones() -> None:
    resolved, dropped = resolved_for(RECORDS["R-01"])
    assert dropped == 2
    assert resolved == [
        {"any_of": CERTIFICATE, "chunk_id": CHUNKS[0], "depends_on": []},
        {"any_of": PARENT_GROUP, "chunk_id": CHUNKS[0], "depends_on": []},
        {"any_of": MARRIAGE, "chunk_id": CHUNKS[0], "depends_on": ["parent_document_is_fathers"]},
        {"any_of": PRINTED, "chunk_id": CHUNKS[1], "depends_on": []},
        {"any_of": COUNTERSIGNATORY, "chunk_id": CHUNKS[1], "depends_on": []},
    ]
    assert all(list(item) == ["any_of", "chunk_id", "depends_on"] for item in resolved)


def test_31_r02_also_drops_the_parent_group_and_the_marriage_certificate() -> None:
    resolved, dropped = resolved_for(RECORDS["R-02"])
    assert dropped == 4
    assert resolved == [
        {"any_of": CERTIFICATE, "chunk_id": CHUNKS[0], "depends_on": []},
        {"any_of": PRINTED, "chunk_id": CHUNKS[1], "depends_on": []},
        {"any_of": COUNTERSIGNATORY, "chunk_id": CHUNKS[1], "depends_on": []},
    ]


def test_32_an_online_record_keeps_the_online_items_and_drops_the_paper_ones() -> None:
    online = facts(RECORDS["R-01"]) | {"route": "online"}
    resolved, dropped = resolve_requirements(ITEMS, **online)
    kinds = [item["any_of"] for item in resolved]
    assert kinds == [CERTIFICATE, PARENT_GROUP, MARRIAGE, DIGITAL, ONLINE_IDENTITY]
    assert dropped == 2


def test_33_a_settled_condition_never_appears_in_depends_on() -> None:
    items = [
        {
            "any_of": MARRIAGE,
            "only_if": [
                "born_after_1982",
                "parent_document_is_fathers",
                "paper_application",
                "born_in_uk",
            ],
            "chunk_id": CHUNKS[0],
        }
    ]
    resolved, dropped = resolve_requirements(items, **facts(RECORDS["R-01"]))
    assert (resolved[0]["depends_on"], dropped) == (["parent_document_is_fathers"], 0)
    # depends_on keeps the order of only_if, and the marker of an if_applicable item comes last.
    items = [
        {
            "any_of": ["court_orders"],
            "only_if": ["born_in_uk", "parent_document_is_fathers"],
            "chunk_id": CHUNKS[0],
        }
    ]
    resolved, _ = resolve_requirements(items, **facts(RECORDS["R-01"]))
    assert resolved[0]["depends_on"] == ["parent_document_is_fathers", IF_APPLICABLE]
    for record in RECORDS.values():
        for resolved_item in resolved_for(record)[0]:
            assert set(resolved_item["depends_on"]) <= {"parent_document_is_fathers"}


def test_34_an_item_of_if_applicable_types_only_is_marked_as_such() -> None:
    r01 = facts(RECORDS["R-01"])
    chunk = "p02-bbbbbbbbbbb1"
    resolved, dropped = resolve_requirements(
        [{"any_of": ["other_country_passport"], "only_if": [], "chunk_id": chunk}], **r01
    )
    assert (resolved, dropped) == (
        [
            {
                "any_of": ["other_country_passport"],
                "chunk_id": chunk,
                "depends_on": ["applies_only_in_some_circumstances"],
            }
        ],
        0,
    )
    both, _ = resolve_requirements(
        [{"any_of": ["deed_poll", "evidence_of_new_name"], "only_if": [], "chunk_id": chunk}],
        **r01,
    )
    assert both[0]["depends_on"] == [IF_APPLICABLE]
    mixed, _ = resolve_requirements(
        [{"any_of": ["other_country_passport", "old_passport"], "only_if": [], "chunk_id": chunk}],
        **r01,
    )
    assert mixed[0]["depends_on"] == []


def test_35_two_items_with_the_same_types_and_depends_on_resolve_to_the_first() -> None:
    pair = ["parent_uk_birth_certificate", "parent_british_passport"]
    items = [
        {"any_of": pair, "only_if": [], "chunk_id": CHUNKS[0]},
        {"any_of": pair[::-1], "only_if": ["born_in_uk"], "chunk_id": CHUNKS[1]},
        {"any_of": pair, "only_if": ["parent_document_is_fathers"], "chunk_id": CHUNKS[1]},
    ]
    resolved, dropped = resolve_requirements(items, **facts(RECORDS["R-01"]))
    assert resolved == [
        {"any_of": pair, "chunk_id": CHUNKS[0], "depends_on": []},
        {"any_of": pair, "chunk_id": CHUNKS[1], "depends_on": ["parent_document_is_fathers"]},
    ]
    # A merged repeat is not dropped by a condition: plan 05-04 records the count under
    # dropped_by_condition, 2 for R-01 (W3).
    assert dropped == 0
    twice, by_condition = resolve_requirements(ITEMS + ITEMS, **facts(RECORDS["R-01"]))
    assert (twice, by_condition) == (resolved_for(RECORDS["R-01"])[0], 4)


# --- tests 36 to 42: check_required_documents -----------------------------------------------------


def test_36_r01_is_not_complete() -> None:
    envelope = check(RECORDS["R-01"])
    assert (envelope["status"], envelope["error"], envelope["synthetic"]) == ("ok", None, True)
    result = envelope["result"]
    assert list(result) == ["complete", "satisfied", "missing", "conditional"]
    assert result["complete"] == "no"
    assert result["missing"] == [
        {"any_of": PARENT_GROUP, "chunk_id": CHUNKS[0]},
        {"any_of": COUNTERSIGNATORY, "chunk_id": CHUNKS[1]},
    ]
    assert result["conditional"] == [
        {
            "any_of": MARRIAGE,
            "depends_on": ["parent_document_is_fathers"],
            "chunk_id": CHUNKS[0],
        }
    ]
    assert result["satisfied"] == [
        {"any_of": CERTIFICATE, "supplied": "birth_or_adoption_certificate", "chunk_id": CHUNKS[0]},
        {"any_of": PRINTED, "supplied": "printed_photos", "chunk_id": CHUNKS[1]},
    ]
    assert envelope["evidence"] == ["p01-aaaaaaaaaaa1", "p01-aaaaaaaaaaa2"]
    assert groups(result["missing"]) == {frozenset(PARENT_GROUP), frozenset(COUNTERSIGNATORY)}
    assert groups(result["conditional"]) == {frozenset(MARRIAGE)}


def test_37_r02_misses_the_countersignatorys_part_only() -> None:
    result = check(RECORDS["R-02"])["result"]
    assert result["missing"] == [{"any_of": COUNTERSIGNATORY, "chunk_id": CHUNKS[1]}]
    assert result["conditional"] == []
    assert result["complete"] == "no"
    assert groups(result["satisfied"]) == {frozenset(CERTIFICATE), frozenset(PRINTED)}


def test_38_r03_is_complete() -> None:
    envelope = check(RECORDS["R-03"])
    result = envelope["result"]
    assert (result["missing"], result["conditional"], result["complete"]) == ([], [], "yes")
    assert groups(result["satisfied"]) == {
        frozenset(CERTIFICATE),
        frozenset(PRINTED),
        frozenset(COUNTERSIGNATORY),
    }
    assert envelope["evidence"] == CHUNKS


def test_39_complete_depends_when_only_a_conditional_item_is_left() -> None:
    record = RECORDS["R-01"]
    supplied = [*record.documents, "parent_uk_birth_certificate", "countersignatory_part"]
    result = check(record, supplied)["result"]
    assert result["missing"] == []
    assert groups(result["conditional"]) == {frozenset(MARRIAGE)}
    assert result["complete"] == "depends"
    # A group is satisfied by its first type that was supplied, in the group's order.
    supplied = [*record.documents, "parent_british_passport", "parent_uk_birth_certificate"]
    satisfied = check(record, supplied)["result"]["satisfied"]
    assert {
        "any_of": PARENT_GROUP,
        "supplied": "parent_uk_birth_certificate",
        "chunk_id": CHUNKS[0],
    } in satisfied


def test_40_a_supplied_type_satisfies_a_conditional_item() -> None:
    record = RECORDS["R-01"]
    result = check(record, [*record.documents, "parents_marriage_certificate"])["result"]
    assert {
        "any_of": MARRIAGE,
        "supplied": "parents_marriage_certificate",
        "chunk_id": CHUNKS[0],
    } in result["satisfied"]
    assert result["conditional"] == []
    assert result["complete"] == "no"
    depends_on = [IF_APPLICABLE, "parent_document_is_fathers"]
    arguments = {
        "supplied": ["court_orders"],
        "requirements": [requirement(any_of=["court_orders"], depends_on=depends_on)],
    }
    result = run_tool(TOOLS, CHECK, arguments)["result"]
    assert (len(result["satisfied"]), result["complete"]) == (1, "yes")


def test_41_another_countrys_passport_is_conditional_unless_supplied() -> None:
    items = [
        {"any_of": ["old_passport"], "only_if": [], "chunk_id": "p02-cccccccccc01"},
        {"any_of": ["other_country_passport"], "only_if": [], "chunk_id": "p02-cccccccccc01"},
    ]
    resolved, _ = resolve_requirements(items, **facts(RECORDS["R-01"]))
    arguments = {"supplied": ["old_passport"], "requirements": resolved}
    result = run_tool(TOOLS, CHECK, arguments)["result"]
    assert result["missing"] == []
    assert result["conditional"] == [
        {
            "any_of": ["other_country_passport"],
            "depends_on": [IF_APPLICABLE],
            "chunk_id": "p02-cccccccccc01",
        }
    ]
    assert result["complete"] == "depends"
    arguments["supplied"] = ["old_passport", "other_country_passport"]
    result = run_tool(TOOLS, CHECK, arguments)["result"]
    assert (len(result["satisfied"]), result["conditional"], result["complete"]) == (2, [], "yes")


def test_42_the_check_reads_nothing_but_its_two_arguments() -> None:
    resolved, _ = resolved_for(RECORDS["R-01"])
    arguments = {"supplied": list(RECORDS["R-01"].documents), "requirements": resolved}
    before = copy.deepcopy(arguments)
    first = run_tool(TOOLS, CHECK, arguments)
    assert run_tool(TOOLS, CHECK, arguments) == first
    assert arguments == before
    other = DepartmentTable(
        categories={"only_one": "a single kind of request"},
        rows=(
            DepartmentRow(
                "only_one",
                "An office",
                "It is reached on the page.",
                "p13",
                "https://www.gov.uk/passport-advice-line",
            ),
        ),
    )
    assert run_tool(build_tools(other), CHECK, arguments) == first
    assert first["result"]["complete"] == "no"
