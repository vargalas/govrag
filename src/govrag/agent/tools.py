"""The two tools of the workflow, their envelope, and the code around the completeness check.

Both tools are LangChain structured tools with a Pydantic argument schema that forbids extra
fields: arguments are checked before a tool runs, and a tool with invalid arguments does not run
(specification, section 2, "Tools"; D5-12). Each returns the same envelope, ``status``,
``result``, ``evidence``, ``error`` and ``synthetic: true``, since every result comes from the
hand-made table or a fictitious record. A result is data, not an instruction: the graph keeps the
route and the limits.

- ``lookup_department`` returns every row of one category of the department table: the office
  or service, how it is reached, and the page that names it (D5-13).
- ``check_required_documents`` compares the document types supplied in a fictitious record with
  the requirements of its case, each tied to the chunk that requires it. It searches nothing and
  calls no model, which makes it the tool beyond retrieval (D-07, D5-15).

The required list is settled in two steps (D5-15). ``resolve_requirements`` settles the
conditions of the rows of the requirements table (``requirements.py``) for the record, by code;
then the check compares. No model draws the list. Neither tool opens a file: the loaders read the
data once and hand it over.
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, get_args

from langchain_core.tools import StructuredTool
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    create_model,
)

from govrag.agent.lookup import DepartmentTable
from govrag.agent.vocabulary import (
    CONDITION_CODES,
    IF_APPLICABLE,
    TYPE_IDS,
    is_if_applicable,
    settle,
)

LOOKUP = "lookup_department"
CHECK = "check_required_documents"
# A chunk id of the index: the page's source id, a hyphen and 12 hex digits (ingestion/plan.py).
CHUNK_ID_PATTERN = r"^p[0-9]{2}-[0-9a-f]{12}$"
# What an error names in place of a key that no schema declares, so that it quotes no key.
UNKNOWN_FIELD = "unknown_field"

TypeId = Literal[*TYPE_IDS]
DependsOn = Literal[*CONDITION_CODES, IF_APPLICABLE]


# --- the envelope (D5-12) -------------------------------------------------------------------------


def ok(result: Mapping[str, Any], evidence: Sequence[Any]) -> dict[str, Any]:
    """The envelope of a tool that ran."""
    return {
        "status": "ok",
        "result": dict(result),
        "evidence": list(evidence),
        "error": None,
        "synthetic": True,
    }


def failed(description: str, *, retryable: bool) -> dict[str, Any]:
    """The envelope of a tool that did not run, or did not finish."""
    return {
        "status": "error",
        "result": None,
        "evidence": [],
        "error": {"description": description, "retryable": retryable},
        "synthetic": True,
    }


# --- the argument schemas -------------------------------------------------------------------------


def _without_repeats(types: list[str]) -> list[str]:
    if len(set(types)) != len(types):
        raise ValueError("a document type is listed twice")
    return types


class Requirement(BaseModel):
    """A requirement of the check: satisfied by any one of its document types."""

    model_config = ConfigDict(extra="forbid")

    any_of: list[TypeId] = Field(
        min_length=1, description="The document types, any one of which satisfies it."
    )
    chunk_id: str = Field(
        pattern=CHUNK_ID_PATTERN, description="The chunk of the passage that requires it."
    )
    depends_on: list[DependsOn] = Field(
        description="The conditions that the record cannot settle; empty when it always applies."
    )


class CheckArguments(BaseModel):
    """The arguments of check_required_documents."""

    model_config = ConfigDict(extra="forbid")

    supplied: Annotated[list[TypeId], AfterValidator(_without_repeats)] = Field(
        description="The document types supplied in the fictitious record, each once."
    )
    requirements: list[Requirement] = Field(
        min_length=1, description="The requirements of the record's case, resolved for it."
    )


def _lookup_arguments(table: DepartmentTable) -> type[BaseModel]:
    """The arguments of lookup_department: one category of this table."""
    return create_model(
        "LookupArguments",
        __config__=ConfigDict(extra="forbid"),
        category=(
            Literal[*table.categories],
            Field(description="The category of the request, one of the table's categories."),
        ),
    )


# --- the tools ------------------------------------------------------------------------------------


def build_tools(table: DepartmentTable) -> dict[str, StructuredTool]:
    """The two tools; the lookup reads ``table``, which its schema's categories come from."""

    def lookup_department(category: str) -> dict[str, Any]:
        rows = [
            {
                "office": row.office,
                "how": row.how,
                "source_id": row.source_id,
                "address": row.address,
            }
            for row in table.rows_of(category)
        ]
        pages = dict.fromkeys((row["source_id"], row["address"]) for row in rows)
        evidence = [{"source_id": source_id, "address": address} for source_id, address in pages]
        return ok({"category": category, "rows": rows}, evidence)

    def check_required_documents(
        supplied: list[str], requirements: list[Requirement]
    ) -> dict[str, Any]:
        result, evidence = _compare(supplied, [item.model_dump() for item in requirements])
        return ok(result, evidence)

    return {
        LOOKUP: StructuredTool.from_function(
            func=lookup_department,
            name=LOOKUP,
            description=(
                "Returns every office or service that the stored GOV.UK pages name for one"
                " category of request, each with how it is reached and the page that names it,"
                " from a hand-made table, so the result is labelled synthetic."
            ),
            args_schema=_lookup_arguments(table),
        ),
        CHECK: StructuredTool.from_function(
            func=check_required_documents,
            name=CHECK,
            description=(
                "Compares the document types supplied in a fictitious record with the required"
                " documents of its case, each tied to its passage, and returns the satisfied,"
                " missing and conditional ones and whether the application is complete, a"
                " result labelled synthetic."
            ),
            args_schema=CheckArguments,
        ),
    }


def run_tool(
    tools: Mapping[str, StructuredTool], name: str, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    """Run the tool ``name`` with ``arguments`` and return its envelope.

    The arguments are checked against the tool's schema before LangChain sees them, so invalid
    ones reach neither the function nor a callback, and arguments shaped like a LangChain tool
    call are refused as extra keys instead of being unwrapped. Invalid arguments give an error
    that is not retryable and names the fields at fault; an ``OSError`` of the function gives a
    retryable error with its class name only. Any other exception leaves this function.
    """
    tool = tools.get(name) if isinstance(name, str) else None
    if tool is None:
        return failed(f"unknown tool: the tools are {', '.join(sorted(tools))}", retryable=False)
    if not isinstance(arguments, Mapping):
        return failed("invalid arguments: not a mapping of names to values", retryable=False)
    arguments = dict(arguments)
    schema = tool.args_schema
    try:
        schema.model_validate(arguments)
    except ValidationError as error:
        return failed(_invalid_arguments(error, schema), retryable=False)
    try:
        return tool.invoke(arguments)
    except OSError as error:
        return failed(type(error).__name__, retryable=True)


def _field_names(model: type[BaseModel]) -> frozenset[str]:
    """The names of the fields that the model and the models inside it declare."""
    names = set(model.model_fields)
    for field in model.model_fields.values():
        for inner in get_args(field.annotation):
            if isinstance(inner, type) and issubclass(inner, BaseModel):
                names |= _field_names(inner)
    return frozenset(names)


def _invalid_arguments(error: ValidationError, schema: type[BaseModel]) -> str:
    """``invalid arguments: `` and the fields at fault, sorted, joined with commas.

    The error's own text is not used, because it quotes the input. A field is named by its path
    of declared names without list positions, for example ``requirements.chunk_id``; a key that
    no schema declares is named ``unknown_field``, so not even a key of the input is quoted.
    """
    declared = _field_names(schema)
    names = set()
    for detail in error.errors(include_url=False, include_context=False, include_input=False):
        parts = [
            part if part in declared else UNKNOWN_FIELD
            for part in detail["loc"]
            if isinstance(part, str)
        ]
        names.add(".".join(parts) or "arguments")
    return "invalid arguments: " + ", ".join(sorted(names))


def _compare(
    supplied: Sequence[str], requirements: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, Any], list[str]]:
    """The comparison (D5-15): two lists in, no search and no model.

    A requirement is satisfied when one of its types is supplied; otherwise it is conditional
    when its ``depends_on`` is not empty, and missing when it is. ``complete`` is ``no`` when
    anything is missing, ``depends`` when only conditional items remain, ``yes`` otherwise. The
    evidence is the chunk ids of the requirements, each once, in order.
    """
    have = set(supplied)
    satisfied: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    conditional: list[dict[str, Any]] = []
    for item in requirements:
        any_of = list(item["any_of"])
        chunk_id = item["chunk_id"]
        given = next((type_id for type_id in any_of if type_id in have), None)
        if given is not None:
            satisfied.append({"any_of": any_of, "supplied": given, "chunk_id": chunk_id})
        elif item["depends_on"]:
            depends_on = list(item["depends_on"])
            conditional.append({"any_of": any_of, "depends_on": depends_on, "chunk_id": chunk_id})
        else:
            missing.append({"any_of": any_of, "chunk_id": chunk_id})
    complete = "no" if missing else "depends" if conditional else "yes"
    result = {
        "complete": complete,
        "satisfied": satisfied,
        "missing": missing,
        "conditional": conditional,
    }
    return result, list(dict.fromkeys(item["chunk_id"] for item in requirements))


# --- the step before the check (D5-15) ------------------------------------------------------------


def resolve_requirements(
    items: Sequence[Mapping[str, Any]],
    *,
    route: str,
    born_in: str,
    date_of_birth: datetime.date,
) -> tuple[list[dict[str, Any]], int]:
    """Code and no model: the requirements that apply to the record, and the number dropped by
    a condition.

    ``items`` are ``{"any_of": [types], "only_if": [codes], "chunk_id": id}``, which a row of the
    requirements table gives with ``RequirementRow.as_item``. An item whose settled conditions do
    not all hold is dropped and counted. A condition that the record cannot settle goes into
    ``depends_on``, in the order of ``only_if``; a settled one never does. An item whose types are
    all ``if_applicable`` gets ``IF_APPLICABLE`` after them. Two items with the same set of types
    and the same ``depends_on`` resolve to the first; the repeat is not counted, since no
    condition dropped it.
    """
    resolved: list[dict[str, Any]] = []
    seen: set[tuple[frozenset[str], frozenset[str]]] = set()
    dropped_by_condition = 0
    for item in items:
        depends_on: list[str] = []
        holds = True
        for code in item["only_if"]:
            settled = settle(code, route=route, born_in=born_in, date_of_birth=date_of_birth)
            if settled is None:
                if code not in depends_on:
                    depends_on.append(code)
            elif not settled:
                holds = False
        if not holds:
            dropped_by_condition += 1
            continue
        any_of = list(item["any_of"])
        if all(is_if_applicable(type_id) for type_id in any_of):
            depends_on.append(IF_APPLICABLE)
        key = (frozenset(any_of), frozenset(depends_on))
        if key in seen:
            continue
        seen.add(key)
        resolved.append({"any_of": any_of, "chunk_id": item["chunk_id"], "depends_on": depends_on})
    return resolved, dropped_by_condition
