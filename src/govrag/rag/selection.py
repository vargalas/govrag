"""The selection rule of D4-15, and the status and message of a result.

``select`` reads the candidates of a search in the order given (closest first) and keeps that
order. In this order of rules:

1. the floor: a candidate whose similarity is below ``min_similarity`` is dropped, one exactly at
   it is kept, and a similarity that is not a number never passes;
2. repeated texts: a candidate whose normalised text (``govrag.ingestion.plan.normalise``: NFC,
   white space collapsed, letter case kept) equals that of a candidate kept before it is dropped;
3. the cap: at most ``max_passages`` are kept.

The kept candidates are numbered from 1 as ``rank``, in new dicts: the input is never changed.
"""

from __future__ import annotations

from collections.abc import Sequence

from govrag.ingestion.plan import normalise
from govrag.rag.schemas import FOUND, NOTHING_RELEVANT, Candidate, Passage

NOTHING_RELEVANT_MESSAGE = "nothing relevant was found in the corpus index"


def select(
    candidates: Sequence[Candidate], *, min_similarity: float, max_passages: int
) -> list[Passage]:
    """The passages that the rule of D4-15 keeps, ranked 1, 2, … in the order given."""
    if isinstance(max_passages, bool) or not isinstance(max_passages, int) or max_passages < 1:
        raise ValueError("max_passages must be a whole number of at least 1")
    kept: list[Candidate] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate["similarity"] >= min_similarity:  # also drops a similarity of NaN
            continue
        text = normalise(candidate["text"])
        if text in seen:
            continue
        seen.add(text)
        kept.append(candidate)
        if len(kept) == max_passages:
            break
    return [Passage(**{**candidate, "rank": rank}) for rank, candidate in enumerate(kept, start=1)]


def result_of(passages: Sequence[Passage]) -> tuple[str, str]:
    """The status and the message: ``nothing_relevant`` for no passage, else ``found``."""
    count = len(passages)
    if count == 0:
        return NOTHING_RELEVANT, NOTHING_RELEVANT_MESSAGE
    return FOUND, f"{count} passage found" if count == 1 else f"{count} passages found"
