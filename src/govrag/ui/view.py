"""The view of the interface: what the page shows, as plain data and text (D6-04 to D6-13, D6-15).

D6-07: every ASCII punctuation character of model text is escaped before Streamlit sees it, so the
only Markdown on the page that is made of model text is GovRAG's own: paragraphs, bullet lists and
bold. Every other text of the model, the corpus or the API is shown as plain text, a table cell or
JSON, and every link comes from an address of the corpus, the Grafana base or the licence.

Streamlit 1.68 turns an address, a ``www.`` name, an e-mail address, ``:streamlit:`` and
``:material_<name>:`` into a link or a picture after the Markdown is parsed, also when their
punctuation was escaped. A word that holds one of ``ACTIVE_MARKS`` is therefore written as an
inline code span, which none of those transforms reads (S6-01, point 1).

This module imports no Streamlit and nothing of the agent, the retrieval, the database or the
model client: the page of plan 06-07 draws what these functions return. A record came over HTTP
from whatever answers on the API's port, so every function reads it with ``get`` and checks each
value's type: a key that is missing or of another type gives an empty part of the display.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
import string
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from govrag.corpus.sources import ATTRIBUTION, LICENCE_URL, is_corpus_address

# --- the page's words -----------------------------------------------------------------------------

NODE_WORDS = {
    "validate": "Request check",
    "analyse_intent": "Intent analysis",
    "plan": "Planning",
    "rag": "Retrieval",
    "execute_task": "Tool",
    "verify": "Verification",
    "synthesise": "Synthesis",
}
STEP_OUTCOME_WORDS = {
    "ok": "done",
    "fallback": "fell back after a failed model call",
    "refused": "refused",
    "failed": "failed",
}
OUTCOME_WORDS = {
    "answered": "answered",
    "partly_answered": "partly answered",
    "not_enough_evidence": "not enough evidence",
    "invalid_request": "invalid request",
    "answer_failed": "the answer failed",
    "model_unavailable": "the model is unavailable",
    "backend_unavailable": "the database is unavailable",
}
ROUTE_WORDS = {"simple": "simple", "planned": "planned", "invalid": "invalid"}
# The step of the simulated runtime that each node reports (06-04).
KIND_OF_NODE = {
    "analyse_intent": "route",
    "rag": "retrieve",
    "execute_task": "tool",
    "synthesise": "generate",
}
TOOL_WORDS = {
    "lookup_department": "department lookup",
    "check_required_documents": "document check",
}
VERDICT_WORDS = {
    "supported": "supported",
    "unsupported": "no supporting evidence",
    "failed": "failed",
    "not_run": "not run",
}
# The closed words of a refused request (D5-21) and of a refused document check.
REASON_WORDS = {
    "not_text": "the question is not text",
    "blank_question": "the question is empty",
    "too_long": "the question is too long",
    "control_characters": "the question holds control characters",
    "unknown_record": "no fictitious record has this id",
    "bad_session_id": "the session id is not valid",
    "no_requirements_for_case": "the requirements table has no rows for this case",
    "nothing_applies": "no requirement applies to this application",
    "no_record": "no record is attached",
}
# The kind of each outcome's notice; ``answered`` has none.
NOTICE_KINDS = {
    "partly_answered": "warning",
    "not_enough_evidence": "info",
    "invalid_request": "warning",
    "answer_failed": "error",
    "model_unavailable": "error",
    "backend_unavailable": "error",
}
FAILURE_OUTCOMES = ("answer_failed", "model_unavailable", "backend_unavailable")
SECTION_TITLES = (
    "Steps",
    "Plan and tasks",
    "Retrieved passages",
    "Model calls",
    "Limits",
    "Simulated compliance runtime",
    "Run record",
)
DETAILS = "Details"
SIMULATED_NOTE = "Simulated: this outcome does not change the answer"
RUNTIME_SILENT = (
    "Compliance unavailable. The simulated runtime did not answer; "
    "this run has no simulated incidents"
)
RUNTIME_STOPPED = (
    "Compliance unavailable. The simulated runtime stopped answering during this run; "
    "the incidents shown are the ones it sent before that"
)
REPORTS_OFF = "Reports to the simulated runtime are off"
NOTHING_REPORTED = "Nothing was reported for this run"
STAND_IN = "Stand-in model: not a real answer"
SYNTHETIC = "Synthetic data"
UNDERSTOOD_AS = "Understood as: "
PASSAGE_TEXT = "Passage text"
INPUT_AND_RESULT = "Input and result"
GOV_LINK_LABEL = "Open the page on GOV.UK"
LICENCE_LABEL = "Open Government Licence v3.0"
NO_LIMIT = "No limit was reached"
NO_STEP = "No step was recorded"
NO_TASK = "No task was set"
NO_PASSAGE = "No passage was retrieved"
NO_CALL = "No model was called"
COST_NOT_REPORTED = "cost not reported"

# The side panel, the links and the messages (D6-05, D6-06, D6-11, D6-13).
EMPTY_STATE = (
    "GovRAG answers questions about UK passport applications, from 16 GOV.UK pages.",
    "The compliance runtime on this page is a simulation.",
)
FICTITIOUS = "Fictitious, made for this prototype"
API_DOWN = "The API does not answer at {address}. Start it with `govrag api serve`."
BUSY = "A question is still running in this conversation"
ENDED_EARLY = "The run's stream ended early"
STILL_RUNNING = (
    "The last question is still running on the server, and its answer will not appear here. "
    "Ask again in a moment, or start a new conversation."
)
API_READY = "The API is ready"
API_NOT_READY = "The API is not ready"
BACKEND_DOWN = "The backend is unavailable"
API_SILENT = "The API does not answer"
UNREADABLE = "The API could not use this request"
INTERNAL_ERROR = "The API reported an internal error"
NO_RUN_YET = "This session: no run yet"
RECORD_FIELDS = (
    ("Record", "record_id"),
    ("Label", "label"),
    ("Case", "case"),
    ("Route", "route"),
    ("Born in", "born_in"),
    ("Date of birth", "date_of_birth"),
    ("Documents", "documents"),
)
# The three dashboards: each link's label and the dashboard's uid in observability/grafana.
DASHBOARDS = (
    ("Logs", "rag-logs"),
    ("Telemetry", "rag-telemetry"),
    ("Simulated incidents", "doctoral-mock"),
)
GRAFANA_PORT = 13000

# --- the safe answer text (D6-07) -----------------------------------------------------------------

# A word whose lower-case form holds one of these is written as a code span. Streamlit's autolink
# reads "://", "www." and "@", and two transforms of its own read ":streamlit:" and
# ":material_<name>:", on the text after the parse. The frontend rewrites ":material/" as
# ":material_" before it parses, so both forms are marks.
ACTIVE_MARKS = ("://", "www.", "@", ":streamlit:", ":material/", ":material_")
_PUNCTUATION = frozenset(string.punctuation)
_NUMBERED = re.compile(r"[0-9]+\. ")
_SPACE = re.compile(r"(\s+)")
_BACKTICKS = re.compile(r"`+")


def _clean(text: str) -> str:
    """The text with each line break as ``\\n``, each tab as a space and no other control
    character. It runs before a text is cut into lines and words, so a dropped character cannot
    join two words into one that holds a mark."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(
        " " if char == "\t" else char
        for char in text
        if char in "\n\t" or unicodedata.category(char) != "Cc"
    )


def escape(text: str) -> str:
    """The text with a backslash before every ASCII punctuation character. Control characters are
    dropped but for a line break, and a tab becomes a space; nothing else changes."""
    return "".join("\\" + char if char in _PUNCTUATION else char for char in _clean(text))


def code_span(word: str) -> str:
    """The word, which holds no white space, in an inline code span that no backtick of it can
    end: a fence one longer than its longest run of backticks, with a space inside each end when
    the word begins or ends with a backtick."""
    fence = "`" * (max((len(run) for run in _BACKTICKS.findall(word)), default=0) + 1)
    pad = " " if word.startswith("`") or word.endswith("`") else ""
    return f"{fence}{pad}{word}{pad}{fence}"


@dataclass(frozen=True)
class Plain:
    """Model text, escaped when it is written."""

    text: str


@dataclass(frozen=True)
class Code:
    """A word that holds an active mark, written as an inline code span."""

    text: str


@dataclass(frozen=True)
class Bold:
    """GovRAG's bold, around plain text and code spans."""

    pieces: tuple[Plain | Code, ...]


Inline = Plain | Code | Bold


@dataclass(frozen=True)
class Paragraph:
    """Lines of inline pieces, written one under the other."""

    lines: tuple[tuple[Inline, ...], ...]


@dataclass(frozen=True)
class Bullets:
    """A bullet list: one line of inline pieces per bullet."""

    items: tuple[tuple[Inline, ...], ...]


Part = Paragraph | Bullets


def _marked(word: str) -> bool:
    lowered = word.lower()
    return any(mark in lowered for mark in ACTIVE_MARKS)


def _words(text: str) -> tuple[Plain | Code, ...]:
    """Plain text, with each word that holds a mark, cut at white space, as a code span."""
    pieces: list[Plain | Code] = []
    plain: list[str] = []
    for word in _SPACE.split(text):
        if word and not word.isspace() and _marked(word):
            if plain:
                pieces.append(Plain("".join(plain)))
                plain = []
            pieces.append(Code(word))
        elif word:
            plain.append(word)
    if plain:
        pieces.append(Plain("".join(plain)))
    return tuple(pieces)


def _bold_spans(line: str) -> list[tuple[int, int]]:
    """Where the line holds ``**words**``: the index of each opening and closing ``**``.

    The words hold no ``*`` and neither begin nor end with white space. The scan reads each
    stretch between two stars a fixed number of times, so a long line costs linear time.
    """
    spans: list[tuple[int, int]] = []
    opening = line.find("**")
    while opening >= 0:
        closing = line.find("*", opening + 2)
        if closing < 0:
            break
        words = line[opening + 2 : closing]
        if (
            line.startswith("**", closing)
            and words
            and not words[0].isspace()
            and not words[-1].isspace()
        ):
            spans.append((opening, closing))
            opening = line.find("**", closing + 2)
        else:
            opening = line.find("**", opening + 1)
    return spans


def _inline(line: str) -> tuple[Inline, ...]:
    pieces: list[Inline] = []
    start = 0
    for opening, closing in _bold_spans(line):
        pieces += _words(line[start:opening])
        pieces.append(Bold(_words(line[opening + 2 : closing])))
        start = closing + 2
    pieces += _words(line[start:])
    return tuple(pieces)


def _bullet(line: str) -> str | None:
    """The text of a bullet line, or None. The number of a numbered line stays in its text."""
    if line.startswith(("- ", "* ")):
        return line[2:].strip()
    if _NUMBERED.match(line):
        return line
    return None


def answer_parts(text: str) -> tuple[Part, ...]:
    """The answer as paragraphs and bullet lists of inline pieces (D6-07).

    Lines are read with their white space at both ends removed. A blank line ends a paragraph or
    a list; a line that begins with ``- ``, ``* `` or digits, a full stop and a space is a bullet,
    and bullets that follow each other are one list; every other line belongs to a paragraph.
    """
    if not isinstance(text, str):
        return ()
    parts: list[Part] = []
    lines: list[tuple[Inline, ...]] = []
    items: list[tuple[Inline, ...]] = []

    def close() -> None:
        if lines:
            parts.append(Paragraph(tuple(lines)))
            lines.clear()
        if items:
            parts.append(Bullets(tuple(items)))
            items.clear()

    for raw in _clean(text).split("\n"):
        line = raw.strip()
        item = _bullet(line)
        if not line:
            close()
        elif item is None:
            if items:
                close()
            lines.append(_inline(line))
        else:
            if lines:
                close()
            items.append(_inline(item))
    close()
    return tuple(parts)


def _piece_markdown(piece: Inline) -> str:
    if isinstance(piece, Plain):
        return escape(piece.text)
    if isinstance(piece, Code):
        return code_span(piece.text)
    return "**" + "".join(_piece_markdown(inner) for inner in piece.pieces) + "**"


def _line_markdown(pieces: tuple[Inline, ...]) -> str:
    return "".join(_piece_markdown(piece) for piece in pieces)


def answer_markdown(text: str) -> str:
    """The Markdown of ``answer_parts``: the only Markdown that is made of model text.

    A paragraph's lines are joined by line breaks, a list is written as lines that begin with
    ``- ``, and a blank line stands between any two parts.
    """
    written = []
    for part in answer_parts(text):
        if isinstance(part, Paragraph):
            written.append("\n".join(_line_markdown(line) for line in part.lines))
        else:
            written.append("\n".join("- " + _line_markdown(item) for item in part.items))
    return "\n\n".join(written)


# --- the display model: what the page draws, and how ----------------------------------------------


@dataclass(frozen=True)
class Text:
    """Plain text, drawn with ``st.text``: nothing in it is read as Markdown."""

    body: str


@dataclass(frozen=True)
class Markdown:
    """Markdown made by ``answer_markdown`` only."""

    body: str


@dataclass(frozen=True)
class Caption:
    """GovRAG's own fixed words, with numbers filled in."""

    body: str


@dataclass(frozen=True)
class Notice:
    """A notice of the kind ``info``, ``warning`` or ``error``, in fixed words."""

    kind: str
    body: str


@dataclass(frozen=True)
class Link:
    """A fixed label, and an address made by ``gov_link``, ``licence_link`` or
    ``dashboard_links`` only."""

    label: str
    url: str


Cell = str | int | float | bool | None


@dataclass(frozen=True)
class Table:
    """Rows of plain values under named columns, drawn with ``st.dataframe``: in Streamlit 1.68,
    ``st.table`` reads Markdown in its cells."""

    columns: tuple[str, ...]
    rows: tuple[tuple[Cell, ...], ...]


@dataclass(frozen=True)
class Json:
    """A value drawn with ``st.json``."""

    value: object


@dataclass(frozen=True)
class Simulated:
    """An incident of the simulated runtime, under the label SIMULATED: the line is plain text,
    the note fixed words."""

    line: str
    note: str


@dataclass(frozen=True)
class Section:
    """A folded section with a fixed title."""

    title: str
    blocks: tuple[Block, ...]
    expanded: bool = False


Block = Text | Markdown | Caption | Notice | Link | Table | Json | Simulated | Section


def walk(blocks: Iterable[Block]) -> Iterator[Block]:
    """Every block, also those inside sections, in the order of the page."""
    for block in blocks:
        yield block
        if isinstance(block, Section):
            yield from walk(block.blocks)


def gov_link(address: object) -> Link | None:
    """A link to a page of the corpus, or none when the address breaks the corpus's rule."""
    if isinstance(address, str) and is_corpus_address(address):
        return Link(GOV_LINK_LABEL, address)
    return None


def licence_link() -> Link:
    return Link(LICENCE_LABEL, LICENCE_URL)


def attribution_blocks() -> tuple[Block, ...]:
    """The corpus's attribution line and the licence's link."""
    return (Text(ATTRIBUTION), licence_link())


# --- reading a record -----------------------------------------------------------------------------


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _items(value: object) -> list[Mapping[str, Any]]:
    """The mappings of a list; anything else gives none."""
    if not isinstance(value, (list, tuple)):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _texts(value: object) -> list[str]:
    """The non-empty texts of a list; anything else gives none."""
    if not isinstance(value, (list, tuple)):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _word(table: Mapping[str, str], value: object) -> str | None:
    return table.get(value) if isinstance(value, str) else None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _count(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _json_text(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        return "(a value that cannot be shown)"


def _cell(value: object) -> str | None:
    """A text cell: text as it is, none as none, any other value as compact JSON text."""
    if value is None or isinstance(value, str):
        return value
    return _json_text(value)


def _seconds(milliseconds: object) -> float | None:
    value = _number(milliseconds)
    return round(value / 1000, 3) if value is not None and value >= 0 else None


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _capital(words: str) -> str:
    return words[:1].upper() + words[1:]


def _squashed(text: str) -> str:
    return " ".join(text.split())


# --- a run (D6-04, D6-08, D6-10) ------------------------------------------------------------------

_STEP_BASE = {
    "plan": "the tasks are set",
    "rag": "passages retrieved",
    "verify": "the evidence is checked",
}
_ROUTE_STEP_WORDS = {"simple": "a simple question", "planned": "a plan is needed"}
_LIMIT_OF_COUNTER = {
    "model_calls": "max_model_calls",
    "tool_calls": "max_tool_calls",
    "rounds": "max_rounds",
}


def _why(detail: Mapping[str, Any]) -> str:
    """The limit and the reason of a refused step, in words."""
    limit = _text(detail.get("limit"))
    reason = detail.get("reason")
    words = [
        f"the limit {limit} was reached" if limit else "",
        _word(REASON_WORDS, reason) or _text(reason),
    ]
    return ", ".join(word for word in words if word)


def _step_words(node: str, outcome: object, detail: Mapping[str, Any]) -> str:
    if node == "validate":
        if outcome == "refused":
            why = _why(detail)
            return f"the request is not valid, {why}" if why else "the request is not valid"
        base = "the request is valid"
    elif node == "analyse_intent":
        base = _word(_ROUTE_STEP_WORDS, detail.get("route")) or "the intent is read"
    elif node == "execute_task":
        tool = detail.get("tool")
        base = _word(TOOL_WORDS, tool) or _text(tool) or "a tool is called"
    elif node == "synthesise":
        failed = detail.get("result") == "answer_failed"
        base = "no answer was written" if failed else "the answer is written"
    else:
        base = _STEP_BASE[node]
    if outcome == "fallback":
        return f"{base}, {STEP_OUTCOME_WORDS['fallback']}"
    if outcome == "refused":
        why = _why(detail)
        head = f"{base}, refused" if node == "execute_task" else "refused"
        return f"{head}, {why}" if why else head
    if outcome == "failed":
        error_type = _text(detail.get("error_type"))
        tail = f"failed with {error_type}" if error_type else "failed"
        return f"{base}, {tail}" if node == "execute_task" else tail
    return base


def step_line(step: Mapping[str, Any]) -> str:
    """One step in plain words: ``Intent analysis: a plan is needed · 0.8 s``. A task id
    follows in brackets; a node this module does not know is shown by its name."""
    step = _mapping(step)
    node, outcome = step.get("node"), step.get("outcome")
    name = _word(NODE_WORDS, node)
    if name is None:
        name = _text(node) or "A step"
        words = _word(STEP_OUTCOME_WORDS, outcome) or _text(outcome)
    else:
        words = _step_words(node, outcome, _mapping(step.get("detail")))
    line = f"{name}: {words}" if words else name
    task_id = _text(step.get("task_id"))
    if task_id:
        line += f" ({task_id})"
    duration = _number(step.get("duration_ms"))
    if duration is not None and duration >= 0:
        line += f" · {duration / 1000:.1f} s"
    return line


def simulated_line(incident: Mapping[str, Any]) -> str:
    """An incident's step, scenario, policy label and outcome, as plain text."""
    incident = _mapping(incident)
    step, scenario, policy, outcome = (
        _text(incident.get(key)) for key in ("step", "scenario", "policy_label", "outcome")
    )
    return f"{step}: {scenario} · policy {policy} · outcome {outcome}"


def step_blocks(steps: object, incidents: object) -> tuple[Block, ...]:
    """A line per step, each incident under the first step of its kind, and the incidents of no
    step shown after the last one. The page calls it while a run streams and for a run that ended
    early; ``run_blocks`` calls it for a record."""
    shown = _items(steps)
    under: list[list[Block]] = [[] for _ in shown]
    after: list[Block] = []
    for incident in _items(incidents):
        block = Simulated(simulated_line(incident), SIMULATED_NOTE)
        kind = incident.get("step")
        for index, step in enumerate(shown):
            if isinstance(kind, str) and _word(KIND_OF_NODE, step.get("node")) == kind:
                under[index].append(block)
                break
        else:
            after.append(block)
    blocks: list[Block] = []
    for step, incidents_of_step in zip(shown, under, strict=True):
        blocks.append(Text(step_line(step)))
        blocks += incidents_of_step
    return tuple(blocks + after)


def _limits_reached(record: Mapping[str, Any]) -> list[str]:
    """The limits the run reached: from ``verification``, then from refused steps."""
    names = _texts(_mapping(record.get("verification")).get("limits_reached"))
    names += [
        _text(_mapping(step.get("detail")).get("limit")) for step in _items(record.get("steps"))
    ]
    reached: list[str] = []
    for name in names:
        if name and name not in reached:
            reached.append(name)
    return reached


def _not_supported(record: Mapping[str, Any]) -> str:
    """The tasks that are not supported and the limits reached, from ``verification``."""
    tasks = []
    for entry in _items(_mapping(record.get("verification")).get("tasks")):
        verdict = entry.get("verdict")
        if verdict == "supported":
            continue
        task_id = _text(entry.get("task_id")) or "a task"
        tasks.append(
            f"{task_id} ({_word(VERDICT_WORDS, verdict) or _text(verdict) or 'no verdict'})"
        )
    sentences = []
    if tasks:
        sentences.append(f"Not supported: {', '.join(tasks)}.")
    limits = _limits_reached(record)
    if limits:
        sentences.append(f"Limits reached: {', '.join(limits)}.")
    return " ".join(sentences)


def _error_type(record: Mapping[str, Any]) -> str:
    for entry in reversed(_items(record.get("errors"))):
        error_type = _text(entry.get("error_type"))
        if error_type:
            return error_type
    return ""


def answer_blocks(record: Mapping[str, Any], question: str) -> tuple[Block, ...]:
    """The stand-in banner, the rewritten question, the outcome's notice and the answer."""
    record = _mapping(record)
    blocks: list[Block] = []
    if record.get("stand_in") is True:
        blocks.append(Notice("warning", STAND_IN))
    standalone = _text(record.get("standalone_question"))
    if standalone.strip() and _squashed(standalone) != _squashed(_text(question)):
        blocks.append(Text(UNDERSTOOD_AS + standalone))
    outcome = record.get("outcome")
    answer = _text(record.get("answer"))
    kind = _word(NOTICE_KINDS, outcome)
    if kind is not None:
        blocks.append(Notice(kind, _capital(OUTCOME_WORDS[outcome])))
    if outcome == "partly_answered":
        unsupported = _not_supported(record)
        if unsupported:
            blocks.append(Text(unsupported))
    if outcome == "invalid_request":
        if answer.strip():
            blocks.append(Text(answer))
    elif isinstance(outcome, str) and outcome in FAILURE_OUTCOMES:
        error_type = _error_type(record)
        if error_type:
            blocks.append(Text(f"Error type: {error_type}"))
    elif answer.strip():
        blocks.append(Markdown(answer_markdown(answer)))
    return tuple(blocks)


def _first_by(items: object, key: str) -> dict[str, Mapping[str, Any]]:
    found: dict[str, Mapping[str, Any]] = {}
    for item in _items(items):
        value = item.get(key)
        if isinstance(value, str):
            found.setdefault(value, item)
    return found


def source_blocks(record: Mapping[str, Any]) -> tuple[Block, ...]:
    """The numbered sources: each cited passage with its link and its text, each cited tool
    result with its input and result, then the attribution once when a passage was listed."""
    record = _mapping(record)
    passages = _first_by(record.get("retrieved"), "chunk_id")
    tasks = _first_by(record.get("tasks"), "task_id")
    blocks: list[Block] = []
    passage_listed = False
    for citation in _items(record.get("citations")):
        marker = _text(citation.get("marker"))
        chunk_id, task_id = citation.get("chunk_id"), citation.get("task_id")
        if isinstance(chunk_id, str):
            passage = passages.get(chunk_id, {})
            title = _text(citation.get("title")) or _text(passage.get("title"))
            names = (title, _text(passage.get("part")), _text(passage.get("heading")))
            line = " · ".join(name for name in names if name)
            blocks.append(Text(f"{marker} {line}".strip()))
            link = gov_link(citation.get("address", passage.get("address")))
            if link is not None:
                blocks.append(link)
            text = _text(passage.get("text"))
            if text.strip():
                blocks.append(Section(PASSAGE_TEXT, (Text(text),)))
            passage_listed = True
        elif isinstance(task_id, str):
            task = tasks.get(task_id, {})
            tool = citation.get("tool", task.get("op"))
            words = _word(TOOL_WORDS, tool) or _text(tool) or "a tool"
            blocks.append(Text(f"{marker} Tool: {words}".strip()))
            result = task.get("tool_result")
            if isinstance(result, Mapping) and result.get("synthetic") is True:
                blocks.append(Caption(SYNTHETIC))
            blocks.append(Section(INPUT_AND_RESULT, (Json(task.get("tool_input")), Json(result))))
    if passage_listed:
        blocks += attribution_blocks()
    return tuple(blocks)


def _span(steps: object) -> float | None:
    """The seconds from the first step's start to the last step's end."""
    starts, ends = [], []
    for step in _items(steps):
        start = _number(step.get("started_ms"))
        if start is None or start < 0:
            continue
        duration = _number(step.get("duration_ms"))
        starts.append(start)
        ends.append(start + duration if duration is not None and duration >= 0 else start)
    return (max(ends) - min(starts)) / 1000 if starts else None


def summary_line(record: Mapping[str, Any], *, seconds: float | None = None) -> str:
    """``Route: planned · Outcome: answered · 10 steps · 6 model calls · 1 tool call · 3 rounds
    · 12.3 s · $0.0021``: the time is ``seconds`` when given, else the span of the steps."""
    record = _mapping(record)
    counters = _mapping(record.get("counters"))
    model_calls = _count(counters.get("model_calls"))
    if model_calls is None:
        model_calls = len(_items(record.get("calls")))
    tool_calls = _count(counters.get("tool_calls")) or 0
    rounds = _count(counters.get("rounds")) or 0
    time = _number(seconds)
    if time is None or time < 0:
        time = _span(record.get("steps"))
    cost = _number(record.get("cost_usd"))
    return " · ".join(
        (
            f"Route: {_word(ROUTE_WORDS, record.get('route')) or 'not known'}",
            f"Outcome: {_word(OUTCOME_WORDS, record.get('outcome')) or 'not known'}",
            _plural(len(_items(record.get("steps"))), "step"),
            _plural(model_calls, "model call"),
            _plural(tool_calls, "tool call"),
            _plural(rounds, "round"),
            f"{time:.1f} s" if time is not None else "time not known",
            f"${cost:.4f}" if cost is not None and cost >= 0 else COST_NOT_REPORTED,
        )
    )


def _steps_section(record: Mapping[str, Any]) -> tuple[Block, ...]:
    rows = tuple(
        (
            _count(step.get("n")),
            _cell(step.get("node")),
            _cell(step.get("task_id")),
            _seconds(step.get("started_ms")),
            _seconds(step.get("duration_ms")),
            _cell(step.get("outcome")),
            _cell(step.get("detail")),
        )
        for step in _items(record.get("steps"))
    )
    if not rows:
        return (Text(NO_STEP),)
    columns = ("n", "node", "task", "start (s)", "duration (s)", "outcome", "detail")
    return (Table(columns, rows),)


def _is_tool(op: object) -> bool:
    return _word(TOOL_WORDS, op) is not None


def _retrieval_text(task: Mapping[str, Any]) -> str | None:
    retrieval = task.get("retrieval")
    if not isinstance(retrieval, Mapping):
        return None
    status = _text(retrieval.get("status")) or "no status"
    found = retrieval.get("chunk_ids")
    kept = task.get("evidence")
    words = [status]
    if isinstance(found, (list, tuple)):
        words.append(_plural(len(found), "passage"))
    if isinstance(kept, (list, tuple)):
        words.append(f"{len(kept)} kept")
    return ", ".join(words)


def _task_row(task: Mapping[str, Any]) -> tuple[Cell, ...]:
    op = task.get("op")
    if _is_tool(op):
        kind, asked = "tool", _word(TOOL_WORDS, op)
        result = _cell(task.get("tool_result"))
    else:
        kind = "retrieval" if op == "retrieve" else _cell(op)
        asked, result = _cell(task.get("query")), _retrieval_text(task)
    status, error = _text(task.get("status")), _text(task.get("error"))
    return (
        _cell(task.get("task_id")),
        kind,
        asked,
        _cell(task.get("tool_input")),
        result,
        f"{status}: {error}" if error else status or None,
    )


def _plan_section(record: Mapping[str, Any]) -> tuple[Block, ...]:
    tasks = _items(record.get("tasks"))
    blocks: list[Block] = []
    if any(_is_tool(task.get("op")) for task in tasks) or _text(record.get("record_id")):
        blocks.append(Caption(SYNTHETIC))
    case = _text(_mapping(record.get("plan")).get("case"))
    if case.strip():
        blocks.append(Text(f"Case: {case}"))
    rows = tuple(_task_row(task) for task in tasks)
    if rows:
        columns = ("task", "kind", "query or tool", "input", "result", "status")
        blocks.append(Table(columns, rows))
    else:
        blocks.append(Text(NO_TASK))
    return tuple(blocks)


def _passages_section(record: Mapping[str, Any]) -> tuple[Block, ...]:
    rows = []
    for passage in _items(record.get("retrieved")):
        names = (_text(passage.get("title")), _text(passage.get("part")))
        similarity = _number(passage.get("similarity"))
        kept = passage.get("kept")
        rows.append(
            (
                _count(passage.get("rank")),
                " · ".join(name for name in names if name) or None,
                _cell(passage.get("heading")),
                round(similarity, 3) if similarity is not None else None,
                kept if isinstance(kept, bool) else None,
                _cell(passage.get("task_id")),
            )
        )
    if not rows:
        return (Text(NO_PASSAGE),)
    columns = ("rank", "page", "heading", "similarity", "kept", "task")
    return (Table(columns, tuple(rows)), *attribution_blocks())


def _cost_text(value: object) -> str:
    cost = _number(value)
    return f"${cost:.6f}" if cost is not None and cost >= 0 else "not reported"


def _calls_section(record: Mapping[str, Any]) -> tuple[Block, ...]:
    rows = tuple(
        (
            _cell(call.get("step")),
            _cell(call.get("model")),
            _cell(call.get("provider")),
            _cell(call.get("outcome")),
            _cost_text(call.get("cost_usd")),
        )
        for call in _items(record.get("calls"))
    )
    if not rows:
        return (Text(NO_CALL),)
    return (Table(("step", "model", "provider", "outcome", "cost"), rows),)


def _limits_section(record: Mapping[str, Any]) -> tuple[Block, ...]:
    limits = _mapping(record.get("limits"))
    rows = []
    for name, used in _mapping(record.get("counters")).items():
        if not isinstance(name, str):
            continue
        limit = _LIMIT_OF_COUNTER.get(name)
        rows.append((name, _count(used), _count(limits.get(limit)) if limit else None))
    blocks: list[Block] = [Table(("counter", "used", "limit"), tuple(rows))] if rows else []
    reached = _limits_reached(record)
    blocks.append(Text(f"Limits reached: {', '.join(reached)}") if reached else Text(NO_LIMIT))
    return tuple(blocks)


def _runtime_notice(record: Mapping[str, Any]) -> Notice | None:
    """The notice of a simulated runtime that did not answer, or stopped answering (D6-10)."""
    if record.get("simulated_runtime") != "unreachable":
        return None
    stopped = bool(_items(record.get("simulated_events")))
    return Notice("warning", RUNTIME_STOPPED if stopped else RUNTIME_SILENT)


def _runtime_section(record: Mapping[str, Any]) -> tuple[Block, ...]:
    blocks: list[Block] = []
    notice = _runtime_notice(record)
    if notice is not None:
        blocks.append(notice)
    incidents = _items(record.get("simulated_events"))
    blocks += [Simulated(simulated_line(incident), SIMULATED_NOTE) for incident in incidents]
    runtime = record.get("simulated_runtime")
    if runtime == "off":
        blocks.append(Text(REPORTS_OFF))
    elif runtime == "reported" and not incidents:
        blocks.append(Text(NOTHING_REPORTED))
    return tuple(blocks)


def sections(record: Mapping[str, Any]) -> tuple[Section, ...]:
    """The seven folded sections of D6-04, in its order."""
    data = _mapping(record)
    parts = (
        _steps_section(data),
        _plan_section(data),
        _passages_section(data),
        _calls_section(data),
        _limits_section(data),
        _runtime_section(data),
        (Json(record),),
    )
    return tuple(
        Section(title, blocks) for title, blocks in zip(SECTION_TITLES, parts, strict=True)
    )


def run_blocks(
    record: Mapping[str, Any], question: str, *, seconds: float | None = None
) -> tuple[Block, ...]:
    """A finished run, read as a chat message: the answer blocks and nothing else. All the rest is
    in one folded ``Details``: the sources with the licence line that ends them, the summary, the
    notice of a simulated runtime that did not answer, the step lines with their simulated
    incidents, then the seven sections."""
    data = _mapping(record)
    notice = _runtime_notice(data)
    steps = step_blocks(data.get("steps"), data.get("simulated_events"))
    return (
        *answer_blocks(record, question),
        Section(
            DETAILS,
            (
                *source_blocks(record),
                Text(summary_line(record, seconds=seconds)),
                *((notice,) if notice is not None else ()),
                *steps,
                *sections(record),
            ),
        ),
    )


# --- the side panel, the links and the messages (D6-05, D6-06, D6-11, D6-13) ----------------------


@dataclass(frozen=True)
class Example:
    """An example question of docs/PROBLEM.md, and the fictitious record it chooses."""

    number: int
    question: str
    record_id: str | None = None


EXAMPLES = (
    Example(1, "What do I need to renew an adult passport?"),
    Example(
        2,
        "My daughter is 12 and needs her first passport. The surname she uses is not the one on "
        "her birth certificate. What proof of her name do I send, and how much does the passport "
        "cost?",
    ),
    Example(
        3,
        "This application has a birth certificate and two photos. Is it complete for a first "
        "adult passport?",
        "R-01",
    ),
    Example(4, "Which office deals with a lost birth certificate that I need for the application?"),
    Example(5, "What is the fee for a Hungarian visa?"),
)
_RECORD_ID = re.compile(r"R-[0-9]{2}")
_HOST = re.compile(r"(?P<host>[0-9.]+|localhost)(?::[0-9]{1,5})?", re.IGNORECASE)


def record_choices(records: object) -> tuple[str, ...]:
    """The ids of the entries that are mappings with a ``record_id`` of the form ``R-`` and two
    digits, each once, in their order."""
    choices: list[str] = []
    for entry in _items(records):
        record_id = entry.get("record_id")
        if isinstance(record_id, str) and _RECORD_ID.fullmatch(record_id):
            if record_id not in choices:
                choices.append(record_id)
    return tuple(choices)


def record_blocks(record: object) -> tuple[Block, ...]:
    """The label that the record is fictitious, and a table of its fields."""
    if not isinstance(record, Mapping):
        return ()
    rows = []
    for name, key in RECORD_FIELDS:
        value = record.get(key)
        if key == "documents" and isinstance(value, (list, tuple)):
            shown = ", ".join(_cell(item) or "" for item in value)
        else:
            shown = _cell(value)
        rows.append((name, shown))
    return (Caption(FICTITIOUS), Table(("field", "value"), tuple(rows)))


def grafana_base(host_header: object, override: object) -> str:
    """Grafana's base address: the override when it is set; else the host of the page's own
    Host header with the port 13000, when that host is an IPv4 address in its plain form or
    ``localhost``; else the loopback address. An IPv6 host falls back too (D6-11)."""
    if isinstance(override, str) and override.strip():
        return override.strip()
    fallback = f"http://127.0.0.1:{GRAFANA_PORT}"
    match = _HOST.fullmatch(host_header) if isinstance(host_header, str) else None
    if match is None:
        return fallback
    host = match["host"].lower()
    if host == "localhost":
        return f"http://localhost:{GRAFANA_PORT}"
    try:
        plain = str(ipaddress.IPv4Address(host)) == host
    except ValueError:
        plain = False
    return f"http://{host}:{GRAFANA_PORT}" if plain else fallback


def dashboard_links(base: str) -> tuple[Link, ...]:
    """The links to the three dashboards: logs, telemetry and simulated incidents."""
    root = base.rstrip("/") if isinstance(base, str) else grafana_base(None, None)
    return tuple(Link(label, f"{root}/d/{uid}") for label, uid in DASHBOARDS)


def session_cost(records: object) -> str:
    """``This session: $0.0042 in 3 runs``, with the runs that reported no cost counted."""
    runs = _items(records)
    if not runs:
        return NO_RUN_YET
    costs = [_number(run.get("cost_usd")) for run in runs]
    reported = [cost for cost in costs if cost is not None and cost >= 0]
    words = f"This session: ${sum(reported):.4f} in {_plural(len(runs), 'run')}"
    missing = len(runs) - len(reported)
    return f"{words} ({missing} without a reported cost)" if missing else words


def readiness_blocks(state: object, checks: object) -> tuple[Block, ...]:
    """Whether the API is ready: ``ready``, ``not_ready`` with the failed checks, or ``down``."""
    if state == "ready":
        return (Caption(API_READY),)
    if state == "down":
        return (Notice("error", API_SILENT),)
    if state != "not_ready":
        return ()
    failed = [
        name
        for name, value in _mapping(checks).items()
        if isinstance(name, str) and value == "failed"
    ]
    notice = (
        Notice("error", BACKEND_DOWN) if "database" in failed else Notice("warning", API_NOT_READY)
    )
    return (notice, Text(f"Failed checks: {', '.join(failed)}")) if failed else (notice,)


def error_event_blocks(data: object) -> tuple[Block, ...]:
    """An error event of the stream: an unreadable payload with its detail as plain text, and
    anything else as an internal error, without the event's text."""
    data = _mapping(data)
    if data.get("error") == "UnreadablePayload":
        detail = _cell(data.get("detail"))
        notice = Notice("error", UNREADABLE)
        return (notice, Text(detail)) if detail else (notice,)
    return (Notice("error", INTERNAL_ERROR),)
