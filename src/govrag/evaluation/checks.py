"""The four checks of the functional evaluation and the view per node (plan 07-02; D7-04, D7-06).

Pure functions over plain dicts: an entry of the set (plan 07-01's form), a line of a run file
(plan 07-03's form) and the answer row with the same id. No model is called, and nothing here
imports the agent: the marker pattern and the fixed answers of the workflow are not imported, the
fixed answers are an argument. A result holds ids, closed words and booleans, never an answer, a
question or a quote.

A check's result is ``{"applies", "passed", "items": [{"item", "ok"}, ...]}``. ``passed`` is true
when every item is ok, and null when the check does not apply. For a line with an ``error`` every
check that applies has ``passed`` false and the one item ``not_error``. A key that a line lacks is
a ``KeyError``: the line's form is the runner's contract, and a check does not paper over it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from govrag.evaluation.marks import answer_id, mark_of
from govrag.evaluation.matching import begins, holds, stands_in

CHECKS = ("answer", "sources", "route", "tool")
SIMPLE_PATH = ("validate", "analyse_intent", "rag", "verify", "synthesise")

_FUNCTION_MET = ("met_by_function", "absent")
_MET = ("met_by_function", "met_by_reading", "absent")
_FAILED = ("not_met", "forbidden_present")


def _not_applicable() -> dict[str, Any]:
    return {"applies": False, "passed": None, "items": []}


def _failed_by_error() -> dict[str, Any]:
    return {"applies": True, "passed": False, "items": [{"item": "not_error", "ok": False}]}


def _result(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"applies": True, "passed": all(item["ok"] for item in items), "items": items}


def _item(name: str, ok: bool) -> dict[str, Any]:
    return {"item": name, "ok": bool(ok)}


# --- check 1: the answer -----------------------------------------------------------------------


def fact_results(
    entry: Mapping[str, Any],
    line: Mapping[str, Any],
    answer: str,
    *,
    fixed_answers: Mapping[str, str],
) -> list[dict[str, str]]:
    """One ``{"id", "kind", "result"}`` for each fact of the entry; the result is a closed word.

    ``strings``: ``met_by_function`` or ``to_read``. ``read``: ``to_read``. ``not``: ``absent`` or
    ``forbidden_present``. ``begins``: ``met_by_function`` or ``not_met``. ``fixed_answer``:
    ``met_by_function`` when the answer equals ``fixed_answers[reason]`` exactly, else ``not_met``
    (also when the reason has no entry).
    """
    results: list[dict[str, str]] = []
    for fact in entry["facts"]:
        kind = fact["kind"]
        if kind == "strings":
            found = any(stands_in(alternative, answer) for alternative in fact["any_of"])
            result = "met_by_function" if found else "to_read"
        elif kind == "read":
            result = "to_read"
        elif kind == "not":
            present = any(holds(string, answer) for string in fact["any_of"])
            result = "forbidden_present" if present else "absent"
        elif kind == "begins":
            result = "met_by_function" if begins(answer, fact["with"]) else "not_met"
        else:  # fixed_answer
            expected = fixed_answers.get(fact["reason"])
            result = "met_by_function" if expected is not None and answer == expected else "not_met"
        results.append({"id": fact["id"], "kind": kind, "result": result})
    return results


def answer_result(
    function_facts: Sequence[Mapping[str, str]], marked_facts: Sequence[Mapping[str, str]]
) -> dict[str, Any]:
    """Check 1 from the facts as the function left them and the facts after the marks.

    ``passed_function``: every fact that is not a ``read`` fact is met by the function (a ``not``
    fact is absent). ``passed``: null while a fact is still ``to_read``, else true when no fact is
    ``not_met`` or ``forbidden_present``.
    """
    items = [_item(fact["id"], fact["result"] in _MET) for fact in marked_facts]
    by_function = all(
        fact["result"] in _FUNCTION_MET for fact in function_facts if fact["kind"] != "read"
    )
    if any(fact["result"] == "to_read" for fact in marked_facts):
        passed: bool | None = None
    else:
        passed = not any(fact["result"] in _FAILED for fact in marked_facts)
    return {"applies": True, "passed": passed, "passed_function": by_function, "items": items}


def check_answer(
    entry: Mapping[str, Any],
    line: Mapping[str, Any],
    answer_row: Mapping[str, Any] | None,
    *,
    fixed_answers: Mapping[str, str],
) -> dict[str, Any]:
    """Check 1. It always applies; the result carries ``passed`` and ``passed_function``."""
    if line["error"] is not None:
        return {**_failed_by_error(), "passed_function": False}
    if answer_row is None:
        raise KeyError("answer_row")
    facts = fact_results(entry, line, answer_row["answer"], fixed_answers=fixed_answers)
    return answer_result(facts, facts)


# --- check 2: the sources ----------------------------------------------------------------------


def _tasks(line: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {task["task_id"]: task for task in line["tasks"]}


def _pages(citation: Mapping[str, Any], tasks: Mapping[str, Mapping[str, Any]]) -> set[str]:
    """A passage citation has the page of its source id; a tool citation has the pages of the
    tool's result."""
    if "chunk_id" in citation:
        return {citation["source_id"]}
    task = tasks.get(citation["task_id"])
    if task is None or task["tool"] is None:
        return set()
    return set(task["tool"]["sources"])


def check_sources(entry: Mapping[str, Any], line: Mapping[str, Any]) -> dict[str, Any]:
    """Check 2. It applies when the entry has at least one group of expected pages."""
    groups = entry["sources"]
    if not groups:
        return _not_applicable()
    if line["error"] is not None:
        return _failed_by_error()
    retrieved = {passage["chunk_id"] for passage in line["retrieved"]}
    tasks = _tasks(line)
    citations = line["citations"]

    def resolves(citation: Mapping[str, Any]) -> bool:
        if "chunk_id" in citation:
            return citation["chunk_id"] in retrieved
        task = tasks.get(citation["task_id"])
        return task is not None and task["tool"] is not None and task["tool"]["status"] == "ok"

    pages: set[str] = set()
    for citation in citations:
        pages |= _pages(citation, tasks)
    items = [_item("citations_resolve", bool(citations) and all(map(resolves, citations)))]
    items += [_item(f"group_{n}", bool(pages & set(group))) for n, group in enumerate(groups, 1)]
    return _result(items)


# --- check 3: the route ------------------------------------------------------------------------


def _planned_path(entry: Mapping[str, Any], line: Mapping[str, Any]) -> bool:
    nodes = list(line["nodes"])
    if nodes[:3] != ["validate", "analyse_intent", "plan"] or nodes[-1:] != ["synthesise"]:
        return False
    middle = nodes[3:-1]
    if len(nodes) < 4 or len(middle) % 2:
        return False
    if any(
        a not in ("rag", "execute_task") or b != "verify"
        for a, b in zip(middle[::2], middle[1::2], strict=True)
    ):
        return False
    executed = {s["task_id"] for s in line["steps"] if s["node"] == "execute_task"}
    searched = {s["task_id"] for s in line["steps"] if s["node"] == "rag"}
    wanted = 1 if entry["expect"]["tool"] is not None else 0
    tools_ok = len(executed) == wanted or _optional_tool_ran(entry["expect"], executed, line)
    return tools_ok and abs(len(searched) - entry["expect"]["searches"]) <= 1


def _optional_tool_ran(
    expect: Mapping[str, Any], executed: set[str], line: Mapping[str, Any]
) -> bool:
    """The one executed task is the entry's optional lookup: its operation and its category."""
    optional = expect.get("tool_optional")
    ran = [task for task in line["tasks"] if task["task_id"] in executed]
    return (
        optional is not None
        and len(executed) == 1
        and len(ran) == 1
        and ran[0]["op"] == optional["op"]
        and ran[0]["category"] == optional["category"]
    )


def _path_ok(entry: Mapping[str, Any], line: Mapping[str, Any]) -> bool:
    route = line["route"]
    if route == "invalid":
        return list(line["nodes"]) == ["validate"]
    if route == "simple":
        return tuple(line["nodes"]) == SIMPLE_PATH
    return route == "planned" and _planned_path(entry, line)


def _verdicts_ok(expected: Any, line: Mapping[str, Any]) -> bool:
    verdicts = [task["verdict"] for task in line["tasks"]]
    if expected == "all_supported":
        return bool(verdicts) and all(verdict == "supported" for verdict in verdicts)
    return all(verdicts.count(word) == expected[word] for word in ("supported", "unsupported"))


def _folded(text: str) -> str:
    return " ".join(text.lower().split())


def _standalone_ok(
    expected: Mapping[str, Any], entry: Mapping[str, Any], answer_row: Mapping[str, Any] | None
) -> bool:
    standalone = (answer_row or {}).get("standalone_question") or ""
    if not standalone:
        return False
    if expected["differs"] and _folded(standalone) == _folded(entry["question"]):
        return False
    return all(word.lower() in standalone.lower() for word in expected["holds"])


def check_route(
    entry: Mapping[str, Any], line: Mapping[str, Any], answer_row: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Check 3. It always applies. The items follow the context section of the plan; those that
    the entry does not ask for are left out, not marked ok."""
    if line["error"] is not None:
        return _failed_by_error()
    expect = entry["expect"]
    items = [
        _item("not_degraded", not line["degraded"]),
        _item("outcome", line["outcome"] == expect["outcome"]),
        _item("route", line["route"] in expect["routes"]),
        _item("path", _path_ok(entry, line)),
    ]
    if "invalid" in expect["routes"]:
        reason = next((f["reason"] for f in entry["facts"] if f["kind"] == "fixed_answer"), None)
        first = line["steps"][0] if line["steps"] else None
        refused = first is not None and first["outcome"] == "refused"
        items.append(
            _item("refused_step", refused and reason is not None and first["refusal"] == reason)
        )
        counters = line["counters"]
        nothing = not (line["retrieved"] or line["tasks"] or line["citations"] or line["calls"])
        items.append(
            _item(
                "nothing_ran",
                nothing and counters["model_calls"] == 0 and counters["tool_calls"] == 0,
            )
        )
    if expect["verification"] is not None:
        items.append(_item("verification", _verdicts_ok(expect["verification"], line)))
    if expect["standalone"] is not None:
        items.append(_item("standalone", _standalone_ok(expect["standalone"], entry, answer_row)))
    if expect["citations"] == "none":
        items.append(_item("no_citation", not line["citations"]))
    return _result(items)


# --- check 4: the tool -------------------------------------------------------------------------


def _groups(groups: Sequence[Sequence[str]]) -> set[frozenset[str]]:
    return {frozenset(group) for group in groups}


def _conditions(items: Sequence[Mapping[str, Any]]) -> set[tuple[frozenset[str], frozenset[str]]]:
    return {(frozenset(i["any_of"]), frozenset(i["depends_on"])) for i in items}


def _same_result(expected: Mapping[str, Any], tool: Mapping[str, Any]) -> bool:
    if expected["op"] == "lookup_department":
        return tool["category"] == expected["category"] and set(tool["rows"]) == set(
            expected["rows"]
        )
    return (
        tool["complete"] == expected["complete"]
        and _groups(tool["satisfied"]) == _groups(expected["satisfied"])
        and _groups(tool["missing"]) == _groups(expected["missing"])
        and _conditions(tool["conditional"]) == _conditions(expected["conditional"])
    )


def _tool_items(expected: Mapping[str, Any], line: Mapping[str, Any]) -> dict[str, bool]:
    """The three items of check 4, without the error rule: the task it reads is the last task
    whose ``op`` is the expected one."""
    matching = [task for task in line["tasks"] if task["op"] == expected["op"]]
    task = matching[-1] if matching else None
    tool = task["tool"] if task is not None else None
    ran = tool is not None and tool["status"] == "ok"
    return {
        "tool_ran": ran,
        "result": ran and _same_result(expected, tool),
        "marker": task is not None
        and any(c.get("task_id") == task["task_id"] for c in line["citations"]),
    }


def check_tool(entry: Mapping[str, Any], line: Mapping[str, Any]) -> dict[str, Any]:
    """Check 4. It applies when the entry expects a tool."""
    expected = entry["expect"]["tool"]
    if expected is None:
        return _not_applicable()
    if line["error"] is not None:
        return _failed_by_error()
    return _result([_item(name, ok) for name, ok in _tool_items(expected, line).items()])


# --- the view per node -------------------------------------------------------------------------


def node_view(entry: Mapping[str, Any], line: Mapping[str, Any]) -> dict[str, bool | None]:
    """Six keys, each true, false, or null when the node was not reached or the entry gives
    nothing to compare (D7-04)."""
    nodes = set(line["nodes"])
    expect = entry["expect"]
    tool = expect["tool"]
    wanted = {page for group in entry["sources"] for page in group}
    tasks = _tasks(line)
    view: dict[str, bool | None] = dict.fromkeys(
        ("route_chosen", "tool_planned", "page_retrieved", "page_kept", "tool_result", "page_cited")
    )
    if "analyse_intent" in nodes:
        view["route_chosen"] = line["route"] in expect["routes"]
    if "plan" in nodes and tool is not None:
        view["tool_planned"] = any(task["op"] == tool["op"] for task in line["tasks"])
    if "rag" in nodes and wanted:
        view["page_retrieved"] = any(p["source_id"] in wanted for p in line["retrieved"])
    if "verify" in nodes and wanted:
        view["page_kept"] = any(p["kept"] and p["source_id"] in wanted for p in line["retrieved"])
    if "execute_task" in nodes and tool is not None:
        view["tool_result"] = _tool_items(tool, line)["result"]
    if "synthesise" in nodes and wanted:
        cited: set[str] = set()
        for citation in line["citations"]:
            cited |= _pages(citation, tasks)
        view["page_cited"] = bool(cited & wanted)
    return view


# --- the result of one question ----------------------------------------------------------------


def _with_marks(
    question_id: str,
    facts: Sequence[Mapping[str, str]],
    answer: str,
    marks: Mapping[str, Any] | None,
) -> list[dict[str, str]]:
    """The fact results after the marks (D7-07). A ``to_read`` fact with the mark ``met`` becomes
    ``met_by_reading``, with ``not met`` it becomes ``not_met``, and without a usable mark it stays
    ``to_read``. A mark counts only for the answer whose id it carries."""
    wanted = answer_id(answer)
    meaning = {"met": "met_by_reading", "not met": "not_met"}
    marked: list[dict[str, str]] = []
    for fact in facts:
        result = fact["result"]
        if result == "to_read":
            result = meaning.get(mark_of(marks, question_id, fact["id"], wanted) or "", "to_read")
        marked.append({**fact, "result": result})
    return marked


def assess(
    entry: Mapping[str, Any],
    line: Mapping[str, Any],
    answer_row: Mapping[str, Any] | None,
    *,
    fixed_answers: Mapping[str, str],
    marks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The result of one question: what the function found, and what rests on a reading (D7-08).

    ``passed_function`` is true when every check that applies passes, check 1 by its
    ``passed_function``. ``passed`` is the same with check 1's ``passed``; it is false as soon as
    another check has failed, and null while check 1 waits for a mark and nothing else has failed.
    For a line with an ``error`` both are false and ``facts`` is empty. A completed line without
    its answer row is a ``KeyError``: a completed run always has one.
    """
    if line["error"] is None:
        if answer_row is None:
            raise KeyError("answer_row")
        answer = answer_row["answer"]
        by_function = fact_results(entry, line, answer, fixed_answers=fixed_answers)
        facts = _with_marks(entry["id"], by_function, answer, marks)
        first = answer_result(by_function, facts)
    else:
        facts = []
        first = {**_failed_by_error(), "passed_function": False}
    checks = {
        "answer": first,
        "sources": check_sources(entry, line),
        "route": check_route(entry, line, answer_row),
        "tool": check_tool(entry, line),
    }
    others = [checks[name] for name in CHECKS[1:] if checks[name]["applies"]]
    passed_function = first["passed_function"] and all(check["passed"] for check in others)
    passed: bool | None
    if any(check["passed"] is False for check in others):
        passed = False
    else:
        passed = first["passed"]
    return {
        "id": entry["id"],
        "type": entry["type"],
        "label": entry["label"],
        "seen": entry["seen"],
        "error": line["error"],
        "degraded": list(line["degraded"]),
        "repaired": line["repaired"],
        "outcome": line["outcome"],
        "route": line["route"],
        "model_calls": line["counters"]["model_calls"],
        "facts": facts,
        "checks": checks,
        "nodes": node_view(entry, line),
        "passed_function": passed_function,
        "passed": passed,
    }
