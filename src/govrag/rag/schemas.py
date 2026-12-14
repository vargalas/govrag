"""The input, output and state of the RAG subgraph, and the check of its input (D4-14, RAG-02).

- Input (``RagInput``): the query, and optionally the context of the task it belongs to. The
  context may limit the search to listed source ids (``source_ids``); anything else in it is
  passed through to the output unchanged.
- Output (``RagOutput``): the passages, closest first, each with its text, source id, chunk id,
  page title, address, part, heading, similarity and rank; the status ``found`` or
  ``nothing_relevant``; a short message; and the context, when one was given.
- State (``RagState``): the input, the output, and the working values ``query_vector`` and
  ``candidates``, which are not part of the output.

This module has no ``from __future__ import annotations``: with it, Python 3.12 reads a key marked
``NotRequired`` as required, and LangGraph reads these classes as the subgraph's schemas (plan
04-08). Typing and checks only: it imports nothing of the project.
"""

from collections.abc import Mapping
from typing import Any, NotRequired, TypedDict

FOUND = "found"
NOTHING_RELEVANT = "nothing_relevant"


class RagInputError(ValueError):
    """The input of the RAG subgraph cannot be searched. The message never holds the query."""


class Candidate(TypedDict):
    """A chunk that a search found: its similarity to the query and its citation tags.

    ``title`` is the page title (a guide's title for each of its parts); ``address`` is the
    passage's own address (a part's for a guide); ``part`` is the part title, ``""`` on a page
    without parts; ``heading`` is the heading path joined by `` > ``, ``""`` before any heading.
    """

    similarity: float
    source_id: str
    chunk_id: str
    title: str
    address: str
    part: str
    heading: str
    text: str


class Passage(Candidate):
    """A selected chunk and its rank: 1 for the closest."""

    rank: int


class RagInput(TypedDict):
    query: str
    context: NotRequired[dict[str, Any]]


class RagOutput(TypedDict):
    passages: list[Passage]
    status: str  # FOUND or NOTHING_RELEVANT
    message: str
    context: NotRequired[dict[str, Any]]


class RagState(TypedDict, total=False):
    query: str
    context: dict[str, Any]
    query_vector: list[float]  # working value, not part of the output
    candidates: list[Candidate]  # working value, not part of the output
    passages: list[Passage]
    status: str
    message: str


def check_input(value: Mapping[str, Any]) -> tuple[str, list[str] | None]:
    """The query, and the context's source ids or ``None``; ``RagInputError`` otherwise.

    The query must be text that is not blank. A context, when given, must be a mapping; its
    ``source_ids``, when given, a non-empty list of source ids that are text and not blank. An
    empty list is an error, not "no limit". Other keys of ``value`` and of the context are not
    checked: they are the working values of the state, or are passed through.
    """
    if not isinstance(value, Mapping):
        raise RagInputError("the input of the RAG subgraph must be a mapping that holds a query")
    if "query" not in value:
        raise RagInputError("the input of the RAG subgraph holds no query")
    query = value["query"]
    if not isinstance(query, str):
        raise RagInputError("the query must be text")
    if not query.strip():
        raise RagInputError("the query is blank")
    if "context" not in value:
        return query, None
    context = value["context"]
    if not isinstance(context, Mapping):
        raise RagInputError("the context must be a mapping")
    if "source_ids" not in context:
        return query, None
    source_ids = context["source_ids"]
    if not isinstance(source_ids, list):
        raise RagInputError("the context's source_ids must be a list of source ids")
    if not source_ids:
        raise RagInputError("the context's source_ids is empty: leave it out to search every page")
    if not all(isinstance(item, str) and item.strip() for item in source_ids):
        raise RagInputError("each of the context's source_ids must be text that is not blank")
    return query, list(source_ids)
