"""A Content API reply to the text of one page (D4-03, D4-04).

``page_from_reply`` turns the reply of the GOV.UK Content API for one page into a ``PageText``:
the page's title, its lines in the snapshot's format, the parts of a guide and the page's two
dates. The rules are closed. A reply is read in exactly one of three shapes:

- a guide: ``details.parts``, a list of parts, each with ``slug``, ``title`` and ``body``. Each
  part gives ``# `` and its title, then the lines of its body;
- a page with a body: ``details.body``;
- the start page of a service: ``details.introductory_paragraph``, ``details.more_information``
  and ``details.other_ways_to_apply``, in this order, the last one under the heading
  ``## Other ways to apply``. That heading is the page's own section title as the D1 passages of
  page 12 record it, and the only text of a snapshot that does not come from a reply.

A body, of a page or of a part, and each key of a start page is HTML, or a list of
``{content_type, content}`` objects of which exactly one is ``text/html``. The HTML becomes lines
through ``html_to_lines``.

A key of ``details`` or of a part that holds markup and is in neither ``CONVERTED_KEYS`` nor
``IGNORED_KEYS`` refuses the page, and so does a reply that holds more than one of the three
shapes: a shape that the rules do not know is never converted by guess. The check runs on every
reply, before the text is read. Plan 04-07 grows the two lists, test first, from the kept raw
replies.

An error names the page's path, its schema name, its document type and key names, never a value of
the reply. The schema name, the document type and a key name are shown only when they are
lower-case letters, digits and underscores, at most 64 of them.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime

from govrag.corpus.html_text import HtmlTextError, html_to_lines

CONVERTED_KEYS = (
    "parts",
    "body",
    "introductory_paragraph",
    "more_information",
    "other_ways_to_apply",
)
IGNORED_KEYS = ("headings",)
OTHER_WAYS_HEADING = "## Other ways to apply"

_START_PAGE_KEYS = ("introductory_paragraph", "more_information", "other_ways_to_apply")
_PART_KEYS = ("slug", "title", "body")
_MARKUP = re.compile(r"<[a-zA-Z][^>]*>")
_NAME = re.compile(r"[a-z0-9_]{1,64}")
_SLUG = re.compile(r"[a-z0-9-]+")
# RFC 3339: a date, ``T``, a time with seconds, an optional fraction and a time zone.
_DATE_TIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?"
    r"(?:Z|[+-][0-9]{2}:[0-9]{2})"
)
_REMOVED = dict.fromkeys((0x200B, 0xFEFF))


class PageShapeError(Exception):
    """A reply of a shape that the rules do not know, or one that holds no text."""


@dataclass(frozen=True)
class Part:
    """One part of a guide: its slug, the last segment of its address, and its title."""

    slug: str
    title: str


@dataclass(frozen=True)
class PageText:
    """The text of one page, as the snapshot stores it."""

    title: str
    lines: tuple[str, ...]
    parts: tuple[Part, ...]
    public_updated_at: str | None
    updated_at: str | None


def date_time(value: object) -> str | None:
    """``value`` when it is a date-time string as the Content API gives one, otherwise None.

    A date-time is ``YYYY-MM-DDTHH:MM:SS``, an optional fraction of a second and a time zone, ``Z``
    or an offset such as ``+01:00``, and it names a real moment.
    """
    if not isinstance(value, str) or not _DATE_TIME.fullmatch(value):
        return None
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return None
    return value


def page_from_reply(reply: Mapping, *, path: str) -> PageText:
    """The text of the page at ``path`` from its Content API reply; ``PageShapeError`` otherwise.

    ``HtmlTextError`` is raised, naming the page and the key, when the HTML of a key cannot become
    lines.
    """
    if not isinstance(reply, Mapping):
        raise PageShapeError(f"{path}: the reply is not a JSON object")
    where = _where(reply, path)
    if reply.get("base_path") != path:
        raise PageShapeError(f"{where}: base_path is not the path of the page")
    title = _title(reply.get("title"), "title", where)
    details = reply.get("details")
    if not isinstance(details, Mapping):
        raise PageShapeError(
            f"{where}: the reply has no body: details is missing or is not an object"
        )
    _refuse_unknown_markup(details, CONVERTED_KEYS + IGNORED_KEYS, "details", where)

    shapes = [
        name
        for name, held in (
            ("parts", _holds(details.get("parts"))),
            ("body", _holds(details.get("body"))),
            ("the keys of a start page", any(_holds(details.get(k)) for k in _START_PAGE_KEYS)),
        )
        if held
    ]
    if len(shapes) > 1:
        raise PageShapeError(
            f"{where}: details holds {' and '.join(shapes)}, and a page is read in one shape only"
        )

    parts: tuple[Part, ...] = ()
    if _holds(details.get("parts")):
        lines, parts = _guide(details["parts"], where)
    elif _holds(details.get("body")):
        lines = _field_lines(details, "body", where)
    else:
        lines = [
            *_field_lines(details, "introductory_paragraph", where),
            *_field_lines(details, "more_information", where),
        ]
        other_ways = _field_lines(details, "other_ways_to_apply", where)
        if other_ways:
            lines += [OTHER_WAYS_HEADING, *other_ways]
    if not lines:
        raise PageShapeError(f"{where}: the reply has no body")
    return PageText(
        title=title,
        lines=tuple(lines),
        parts=parts,
        public_updated_at=date_time(reply.get("public_updated_at")),
        updated_at=date_time(reply.get("updated_at")),
    )


def shape_of(reply: Mapping) -> str:
    """The schema name, the document type and the key names of ``details``; never a value."""
    if not isinstance(reply, Mapping):
        return "not a JSON object"
    details = reply.get("details")
    if details is None:
        keys = "(none)"
    elif isinstance(details, Mapping):
        keys = _key_names(details)
    else:
        keys = "(not an object)"
    return (
        f"schema {_shown(reply.get('schema_name'))}, "
        f"document type {_shown(reply.get('document_type'))}, details keys: {keys}"
    )


# --- names, never values -------------------------------------------------------------------------


def _shown(value: object) -> str:
    if value is None:
        return "(none)"
    if isinstance(value, str) and _NAME.fullmatch(value):
        return value
    return "(not shown)"


def _where(reply: Mapping, path: str) -> str:
    return (
        f"{path} (schema {_shown(reply.get('schema_name'))}, "
        f"document type {_shown(reply.get('document_type'))})"
    )


def _key_names(keys: Iterable[object]) -> str:
    """The names in the order of the alphabet, and how many names are not shown."""
    keys = list(keys)
    shown = sorted(key for key in keys if isinstance(key, str) and _NAME.fullmatch(key))
    hidden = len(keys) - len(shown)
    if hidden == 1:
        shown.append("1 key whose name is not shown")
    elif hidden:
        shown.append(f"{hidden} keys whose names are not shown")
    return ", ".join(shown) if shown else "(none)"


# --- the closed rules ----------------------------------------------------------------------------


def _holds_markup(value: object) -> bool:
    """Whether a string in ``value``, through nested lists and objects, holds markup."""
    waiting = [value]
    while waiting:
        item = waiting.pop()
        if isinstance(item, str):
            if _MARKUP.search(item):
                return True
        elif isinstance(item, Mapping):
            waiting.extend(item.values())
        elif isinstance(item, list | tuple):
            waiting.extend(item)
    return False


def _refuse_unknown_markup(fields: Mapping, known: tuple[str, ...], name: str, where: str) -> None:
    unknown = [key for key in fields if key not in known and _holds_markup(fields[key])]
    if unknown:
        raise PageShapeError(
            f"{where}: {name} holds markup under keys that no rule converts: {_key_names(unknown)}"
        )


def _holds(value: object) -> bool:
    """Whether a key holds something: not missing, not null, not empty."""
    return value is not None and value != "" and value != [] and value != {}


# --- the text ------------------------------------------------------------------------------------


def _collapse(text: str) -> str:
    """Without U+200B and U+FEFF, each run of whitespace one space, in NFC, stripped."""
    collapsed = " ".join(text.translate(_REMOVED).split())
    return unicodedata.normalize("NFC", collapsed).strip()


def _title(value: object, key: str, where: str) -> str:
    title = _collapse(value) if isinstance(value, str) else ""
    if not title:
        raise PageShapeError(f"{where}: {key} is missing or blank")
    if _MARKUP.search(title):
        raise PageShapeError(f"{where}: {key} holds markup")
    return title


def _html(value: object, key: str, where: str) -> str:
    """The HTML of a key: the string itself, or the one ``text/html`` entry of a list."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        entries = [
            entry.get("content")
            for entry in value
            if isinstance(entry, Mapping) and entry.get("content_type") == "text/html"
        ]
        if (
            all(isinstance(entry, Mapping) for entry in value)
            and len(entries) == 1
            and isinstance(entries[0], str)
        ):
            return entries[0]
        raise PageShapeError(
            f"{where}: {key} is not a list of content types with exactly one text/html entry"
        )
    raise PageShapeError(f"{where}: {key} is neither HTML nor a list of content types")


def _lines(value: object, key: str, where: str) -> list[str]:
    try:
        return html_to_lines(_html(value, key, where))
    except HtmlTextError as error:
        raise HtmlTextError(f"{where}: {key}: {error}") from None


def _field_lines(details: Mapping, name: str, where: str) -> list[str]:
    value = details.get(name)
    return _lines(value, f"details.{name}", where) if _holds(value) else []


def _guide(value: object, where: str) -> tuple[list[str], tuple[Part, ...]]:
    if not isinstance(value, list):
        raise PageShapeError(f"{where}: details.parts is not a list of parts")
    lines: list[str] = []
    parts: list[Part] = []
    for index, part in enumerate(value):
        key = f"details.parts[{index}]"
        if not isinstance(part, Mapping):
            raise PageShapeError(f"{where}: {key} is not an object")
        _refuse_unknown_markup(part, _PART_KEYS, key, where)
        slug = part.get("slug")
        if not isinstance(slug, str) or not _SLUG.fullmatch(slug):
            raise PageShapeError(
                f"{where}: {key}.slug is missing or is not lower-case letters, digits and hyphens"
            )
        if any(slug == earlier.slug for earlier in parts):
            raise PageShapeError(f"{where}: {key}.slug repeats the slug of an earlier part")
        title = _title(part.get("title"), f"{key}.title", where)
        body = part.get("body")
        if not _holds(body):
            raise PageShapeError(f"{where}: {key} has no body")
        body_lines = _lines(body, f"{key}.body", where)
        if not body_lines:
            raise PageShapeError(f"{where}: {key} has no body: its HTML gives no line")
        lines += [f"# {title}", *body_lines]
        parts.append(Part(slug=slug, title=title))
    return lines, tuple(parts)
