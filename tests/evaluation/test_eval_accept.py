"""The acceptance rule by route (plan 07-03, Task 2, tests 12 to 16).

Default suite. The records are those of ``eval_records``, in the package's form where the package's
rule is tried. Nothing is written but folders under ``tmp_path`` for the symbolic-link case.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from eval_records import (
    ROWS,
    SENTINELS,
    package_form,
    record_w1,
    record_w3,
    record_w4,
    record_w5,
)

from govrag.evaluation.accept import ROUTES, Policy, Refused, accept, check_place, policy_for
from govrag.evaluation.reduce import reduce_record
from govrag.guard import StandInError

PACKAGE = Policy("package", "chat-a", "embed-a")
DEVELOPMENT = Policy("development")
REHEARSAL = Policy("rehearsal")
POLICIES = {"package": PACKAGE, "development": DEVELOPMENT, "rehearsal": REHEARSAL}
WHAT = "a test file"


def line_of(record: dict[str, Any]) -> dict[str, Any]:
    return reduce_record(
        record,
        question_id="E01",
        attempt=1,
        segment=1,
        start_s=0.0,
        seconds=1.0,
        http_status=200,
        failure=None,
        rows=ROWS,
    )


# --- test 12 -----------------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["record", "line"])
@pytest.mark.parametrize("route", ROUTES)
def test_12_a_stand_in_is_refused_in_every_route_and_the_refusal_holds_no_value(
    route: str, form: str
) -> None:
    policy = POLICIES[route]
    make = (lambda r: r) if form == "record" else line_of
    good = package_form(record_w3())
    accept(make(good), policy, what=WHAT)

    flagged = copy.deepcopy(good)
    flagged["stand_in"] = True
    with pytest.raises(Refused) as flag:
        accept(make(flagged), policy, what=WHAT)
    assert flag.value.kind == "stand_in"

    model = copy.deepcopy(good)
    model["calls"][0]["model"] = "govrag-dummy"
    pair = copy.deepcopy(good)
    pair["embeddings_reported"]["pairs"][0]["system_fingerprint"] = "dummy-llm"
    refusals = [str(flag.value)]
    for marked in (model, pair):
        with pytest.raises(StandInError) as stand_in:
            accept(make(marked), policy, what=WHAT)
        refusals.append(str(stand_in.value))
    for text in refusals:
        for word in [*SENTINELS.values(), "govrag-dummy", "dummy-llm"]:
            assert word not in text


@pytest.mark.parametrize("route", ROUTES)
def test_12_the_flag_is_read_before_the_marker_and_the_marker_before_the_route(route: str) -> None:
    policy = POLICIES[route]
    both = package_form(record_w1())
    both["stand_in"] = True
    both["calls"][0]["model"] = "govrag-dummy"
    with pytest.raises(Refused) as error:
        accept(both, policy, what=WHAT)
    assert error.value.kind == "stand_in"
    hosted_and_marked = record_w1()
    hosted_and_marked["calls"][0]["model"] = "govrag-dummy"
    with pytest.raises(StandInError):
        accept(hosted_and_marked, policy, what=WHAT)


def test_12_a_payload_that_is_no_object_is_refused() -> None:
    with pytest.raises(Refused) as error:
        accept(["not", "a", "record"], DEVELOPMENT, what=WHAT)  # type: ignore[arg-type]
    assert error.value.kind == "not_an_object"


# --- test 13 -----------------------------------------------------------------------------------


def _provider(record: dict[str, Any]) -> None:
    record["calls"][0]["provider"] = "HostA"


def _call_cost(record: dict[str, Any]) -> None:
    record["calls"][0]["cost_usd"] = 0.0001


def _record_cost(record: dict[str, Any]) -> None:
    record["cost_usd"] = 0.0003


def _other_chat(record: dict[str, Any]) -> None:
    record["calls"][1]["model"] = "other-chat"


def _other_embed(record: dict[str, Any]) -> None:
    record["embeddings_reported"]["pairs"][0]["model"] = "other-embed"


def _embed_without_model(record: dict[str, Any]) -> None:
    record["embeddings_reported"]["pairs"][0]["model"] = None


def _last_provider(record: dict[str, Any]) -> None:
    record["embeddings_reported"]["last_provider"] = "HostE"


PACKAGE_RULES: dict[str, tuple[Callable[[dict[str, Any]], None], str]] = {
    "provider": (_provider, "provider_named"),
    "call_cost": (_call_cost, "cost_named"),
    "record_cost": (_record_cost, "cost_named"),
    "other_chat": (_other_chat, "other_chat_model"),
    "other_embed": (_other_embed, "other_embed_model"),
    "embed_without_model": (_embed_without_model, "other_embed_model"),
    "last_provider": (_last_provider, "provider_named"),
}


@pytest.mark.parametrize("form", ["record", "line"])
@pytest.mark.parametrize("rule", list(PACKAGE_RULES))
def test_13_the_package_route_refuses_what_a_hosted_record_holds(rule: str, form: str) -> None:
    make = (lambda r: r) if form == "record" else line_of
    change, kind = PACKAGE_RULES[rule]
    accept(make(package_form(record_w3())), PACKAGE, what=WHAT)
    record = package_form(record_w3())
    change(record)
    with pytest.raises(Refused) as error:
        accept(make(record), PACKAGE, what=WHAT)
    assert error.value.kind == kind
    assert str(error.value) == kind


@pytest.mark.parametrize("make", [record_w1, record_w3, record_w4])
def test_13_a_hosted_record_cannot_be_filed_as_the_packages(make: Callable[[], Any]) -> None:
    with pytest.raises(Refused) as error:
        accept(make(), PACKAGE, what=WHAT)
    assert error.value.kind == "provider_named"


@pytest.mark.parametrize("make", [record_w1, record_w3, record_w4, record_w5])
def test_13_the_packages_form_of_every_record_is_accepted(make: Callable[[], Any]) -> None:
    accept(package_form(make()), PACKAGE, what=WHAT)


def test_13_a_record_whose_only_call_failed_with_no_model_is_accepted() -> None:
    record = package_form(record_w5())
    record["calls"] = [
        {"step": "intent", "model": None, "provider": None, "outcome": "failed", "cost_usd": None}
    ]
    record["embeddings_reported"] = {"pairs": [], "last_provider": None}
    record["outcome"] = "model_unavailable"
    accept(record, PACKAGE, what=WHAT)
    accept(line_of(record), PACKAGE, what=WHAT)


def test_13_a_run_without_calls_is_accepted_and_an_unreadable_one_is_not() -> None:
    record = package_form(record_w5())
    record["calls"] = []
    del record["embeddings_reported"]
    accept(record, PACKAGE, what=WHAT)
    record["calls"] = "not a list"
    with pytest.raises(Refused) as error:
        accept(record, PACKAGE, what=WHAT)
    assert error.value.kind == "calls_unreadable"
    record["calls"] = []
    record["embeddings_reported"] = ["not", "an", "object"]
    with pytest.raises(Refused) as error:
        accept(record, PACKAGE, what=WHAT)
    assert error.value.kind == "embeddings_unreadable"


def test_13_a_package_policy_without_model_names_refuses_every_named_model() -> None:
    bare = Policy("package")
    with pytest.raises(Refused) as error:
        accept(package_form(record_w1()), bare, what=WHAT)
    assert error.value.kind == "other_chat_model"


# --- test 14 -----------------------------------------------------------------------------------


@pytest.mark.parametrize("policy", [DEVELOPMENT, REHEARSAL], ids=["development", "rehearsal"])
@pytest.mark.parametrize("make", [record_w1, record_w3, record_w4, record_w5])
def test_14_the_other_routes_accept_providers_costs_and_any_model(
    policy: Policy, make: Callable[[], Any]
) -> None:
    record = make()
    accept(record, policy, what=WHAT)
    accept(line_of(record), policy, what=WHAT)
    record["calls"][0]["model"] = "another/model-9"
    record["calls"][0]["provider"] = "AnotherHost"
    record["embeddings_reported"]["last_provider"] = "AnotherHost"
    accept(record, policy, what=WHAT)


@pytest.mark.parametrize("policy", [DEVELOPMENT, REHEARSAL], ids=["development", "rehearsal"])
def test_14_the_other_routes_still_refuse_a_stand_in(policy: Policy) -> None:
    record = record_w1()
    record["stand_in"] = True
    with pytest.raises(Refused):
        accept(record, policy, what=WHAT)
    record = record_w1()
    record["calls"][1]["model"] = "govrag-dummy"
    with pytest.raises(StandInError):
        accept(record, policy, what=WHAT)


# --- test 15 -----------------------------------------------------------------------------------

FACTS = {"route": "package", "chat_model": "chat-a", "embed_model": "embed-a", "more": 1}


def test_15_the_packages_policy_comes_from_facts_of_its_own_route() -> None:
    assert policy_for("package", FACTS) == PACKAGE
    with pytest.raises(Refused) as differs:
        policy_for("package", {**FACTS, "route": "development"})
    assert differs.value.kind == "route_differs"


@pytest.mark.parametrize(
    "facts",
    [
        {"route": "package", "chat_model": "chat-a"},
        {"route": "package", "embed_model": "embed-a"},
        {"route": "package", "chat_model": 5, "embed_model": "embed-a"},
        {"route": "package", "chat_model": "chat-a", "embed_model": ""},
        {"route": "package", "chat_model": None, "embed_model": None},
        None,
        "package",
    ],
)
def test_15_facts_without_both_model_names_as_text_are_incomplete(facts: object) -> None:
    with pytest.raises(Refused) as error:
        policy_for("package", facts)  # type: ignore[arg-type]
    assert error.value.kind == "facts_incomplete"


def test_15_the_route_is_read_before_the_models() -> None:
    with pytest.raises(Refused) as error:
        policy_for("package", {"route": "development"})
    assert error.value.kind == "route_differs"


def test_15_the_other_routes_take_no_facts() -> None:
    assert policy_for("development", None) == DEVELOPMENT
    assert policy_for("rehearsal", None) == REHEARSAL
    assert policy_for("development", FACTS) == DEVELOPMENT
    assert DEVELOPMENT.chat_model is None and DEVELOPMENT.embed_model is None


@pytest.mark.parametrize("route", ["other", "hosted", "", "Package", "local"])
def test_15_an_unknown_route_is_a_value_error(route: str) -> None:
    with pytest.raises(ValueError):
        policy_for(route, None)
    with pytest.raises(ValueError):
        Policy(route)


def test_15_the_three_routes() -> None:
    assert ROUTES == ("package", "development", "rehearsal")


# --- test 16 -----------------------------------------------------------------------------------


def test_16_a_rehearsal_cannot_be_placed_under_docs_evidence(tmp_path: Path) -> None:
    for path in (
        Path("docs/evidence/load/pass-1.jsonl"),
        tmp_path / "work" / "docs" / "evidence" / "load" / "pass-1.jsonl",
        Path("docs/evidence/x.json"),
        Path("docs/evidence"),
        Path("Docs/Evidence/load/pass-1.jsonl"),
        Path("docs/../docs/evidence/x.json"),
    ):
        with pytest.raises(Refused) as error:
            check_place(path, REHEARSAL)
        assert error.value.kind == "rehearsal_in_evidence"
        assert str(error.value) == "rehearsal_in_evidence"


def test_16_other_places_pass_for_a_rehearsal(tmp_path: Path) -> None:
    for path in (
        tmp_path / "rehearsal" / "pass-1.jsonl",
        tmp_path / "docs" / "other" / "evidence" / "x.json",
        tmp_path / "evidence" / "docs" / "x.json",
        Path("docs/x.json"),
    ):
        check_place(path, REHEARSAL)


def test_16_the_other_routes_may_place_a_file_anywhere(tmp_path: Path) -> None:
    for policy in (PACKAGE, DEVELOPMENT):
        for path in (
            Path("docs/evidence/load/pass-1.jsonl"),
            tmp_path / "work" / "docs" / "evidence" / "load" / "pass-1.jsonl",
            Path("docs/evidence/x.json"),
            tmp_path / "rehearsal" / "pass-1.jsonl",
        ):
            check_place(path, policy)


def test_16_a_link_into_the_evidence_folder_is_followed(tmp_path: Path) -> None:
    evidence = tmp_path / "docs" / "evidence"
    evidence.mkdir(parents=True)
    (tmp_path / "elsewhere").symlink_to(evidence, target_is_directory=True)
    with pytest.raises(Refused) as error:
        check_place(tmp_path / "elsewhere" / "pass-1.jsonl", REHEARSAL)
    assert error.value.kind == "rehearsal_in_evidence"
