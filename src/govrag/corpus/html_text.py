"""HTML to the lines of a page text (D4-04, D4-32, D4-34).

``html_to_lines`` reads HTML with the standard library's parser and returns the lines of the
snapshot's format, the line format of the D1 passages:

- ``## `` and the text of an ``h1`` or ``h2``; ``### `` and the text of an ``h3`` or deeper. The two
  levels stay apart, because the chunker breaks at both (D4-34);
- ``- `` and the text of a list item, indented by two spaces per level below the first. An item's
  line is its text up to its first nested list; text after a nested list is a further line of the
  same level;
- a table row as its cells joined by `` | `` and then stripped; a caption as a line of its own;
- every other block (a paragraph, a term, a description, ``pre``) as one line.

Inside a list item, a table cell, a caption or a heading, an element that would end a line adds a
space instead. ``# `` and a part title mark the parts of a guide and are written by the caller, so
a line of text that starts with ``# `` is refused.

Only text is kept. Dropped with everything inside them are: the elements ``img``, ``figure``,
``script``, ``style``, ``nav``, ``svg``, ``iframe``, ``noscript``, ``template`` and ``title``; an
element with a class token that holds ``contents-list``; and an element whose role names
``navigation``. The ``hidden`` attribute and inline styles are not read: an element that a browser
hides through them is read like any other. A link keeps its text and loses its target, and no
attribute value reaches a line. Elements are dropped, words never: service contact details that a
page publishes, such as an advice line's number and hours, stay as published (D4-32). Whitespace
is every character for which ``str.isspace()`` is true, and each run of it becomes one space;
U+200B and U+FEFF are removed; every line is in NFC.

An error names what is wrong, never the text of the page. This module imports the standard library
only.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from html.parser import HTMLParser


class HtmlTextError(Exception):
    """The HTML cannot become lines of the snapshot's format."""


# Elements that end the current line (D4-04); every other element is inline.
_BLOCKS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "aside",
        "header",
        "footer",
        "main",
        "blockquote",
        "pre",
        "address",
        "dl",
        "dt",
        "dd",
        "ul",
        "ol",
        "li",
        "table",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "caption",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "details",
        "summary",
        "form",
        "fieldset",
    }
)
# Elements that keep the words on either side apart: the blocks, a table's cells, and the two
# dropped elements that are blocks.
_BREAKS = _BLOCKS | {"td", "th", "nav", "figure"}
_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
# Elements without content: they never wait for an end tag.
_VOID = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
# Dropped with everything inside them. ``template`` and ``title`` are never shown by a browser.
# An element is dropped as well when a token of its class holds ``contents-list``, or when its
# role is ``navigation``.
_DROPPED = frozenset(
    {
        "img",
        "figure",
        "script",
        "style",
        "nav",
        "svg",
        "iframe",
        "noscript",
        "template",
        "title",
    }
)
# Read as raw text, as a browser reads them (noscript with scripting on): no tag inside them is
# parsed, so nothing inside them can end them early. html.parser does so for script and style.
_RAW_TEXT = frozenset({"script", "style", "iframe", "noscript"})
# HTML ignores the slash of these two when self-closed: their text runs to the end tag. The list
# is GovRAG's own, not html.parser's CDATA_CONTENT_ELEMENTS, which newer Python releases extend
# (with iframe among others), so that a self-closed iframe reads the same on every release.
_SLASH_IGNORED = frozenset({"script", "style"})

# --- which open elements a tag closes, after the HTML standard's tree construction ---------------
# Kept to what the lines need: the scopes, the "special" category, and the implied end tags of
# p, li, dt, dd and the parts of a table.
_SPECIAL = frozenset(
    {
        "address",
        "applet",
        "area",
        "article",
        "aside",
        "base",
        "basefont",
        "bgsound",
        "blockquote",
        "body",
        "br",
        "button",
        "caption",
        "center",
        "col",
        "colgroup",
        "dd",
        "details",
        "dir",
        "div",
        "dl",
        "dt",
        "embed",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "frame",
        "frameset",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "head",
        "header",
        "hgroup",
        "hr",
        "html",
        "iframe",
        "img",
        "input",
        "keygen",
        "li",
        "link",
        "listing",
        "main",
        "marquee",
        "menu",
        "meta",
        "nav",
        "noembed",
        "noframes",
        "noscript",
        "object",
        "ol",
        "p",
        "param",
        "plaintext",
        "pre",
        "script",
        "search",
        "section",
        "select",
        "source",
        "style",
        "summary",
        "table",
        "tbody",
        "td",
        "template",
        "textarea",
        "tfoot",
        "th",
        "thead",
        "title",
        "tr",
        "track",
        "ul",
        "wbr",
        "xmp",
    }
)
_SCOPE = frozenset(
    {"applet", "caption", "html", "table", "td", "th", "marquee", "object", "template"}
)
_LIST_ITEM_SCOPE = _SCOPE | {"ol", "ul"}
_BUTTON_SCOPE = _SCOPE | {"button"}
_TABLE_SCOPE = frozenset({"html", "table", "template"})
_TABLE_TAGS = frozenset({"table", "caption", "thead", "tbody", "tfoot", "tr", "td", "th"})
# Start tags that close an open paragraph.
_CLOSE_P = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "center",
        "details",
        "dialog",
        "dir",
        "div",
        "dl",
        "dd",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hgroup",
        "hr",
        "li",
        "listing",
        "main",
        "menu",
        "nav",
        "ol",
        "p",
        "pre",
        "search",
        "section",
        "summary",
        "table",
        "ul",
        "xmp",
    }
)

# --- the role of an open element -----------------------------------------------------------------
_INLINE = "inline"  # its text joins the current line
_BLOCK = "block"  # ends the current line, or adds a space inside a line that blocks do not break
_DROP = "drop"  # dropped: nothing inside it is read
_INNER = "inner"  # an element inside a dropped one
_HEADING = "heading"
_LIST = "list"
_ITEM = "item"
_TABLE = "table"
_SECTION = "section"  # thead, tbody or tfoot of a table
_ROW = "row"
_CELL = "cell"
_CAPTION = "caption"
# Containers decide where text goes and how its line is marked.
_CONTAINERS = frozenset({_HEADING, _LIST, _ITEM, _TABLE, _SECTION, _ROW, _CELL, _CAPTION})
# Inside these, an element that would end a line adds a space instead.
_ONE_LINE = frozenset({_HEADING, _ITEM, _CELL, _CAPTION})

_REMOVED = dict.fromkeys((0x200B, 0xFEFF))


@dataclass(eq=False)
class _Open:
    """An open element."""

    tag: str
    role: str
    level: int = 0  # an item's level of nesting, from 1
    row: _Open | None = None  # a cell's row
    cells: list[str] = field(default_factory=list)  # a row's cells, as clean text
    text: list[str] = field(default_factory=list)  # a cell's text, as it arrives


def _clean(text: str) -> str:
    """Without U+200B and U+FEFF, each run of whitespace one space, in NFC, stripped."""
    collapsed = " ".join(text.translate(_REMOVED).split())
    return unicodedata.normalize("NFC", collapsed).strip()


def _is_navigation(attrs: list[tuple[str, str | None]]) -> bool:
    for name, value in attrs:
        if value is None:
            continue
        if name == "class" and any("contents-list" in token for token in value.split()):
            return True
        if name == "role" and "navigation" in value.lower().split():
            return True
    return False


class _Lines(HTMLParser):
    """Collects the lines of one HTML text; ``finish`` returns them."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._stack: list[_Open] = []
        self._dropped = 0  # the depth counter: open dropped elements, inside which nothing is read
        self._parts: list[str] = []  # the text of the line being built

    # --- the parser's calls ----------------------------------------------------------------------

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._start(tag, attrs)
        if tag in _RAW_TEXT:
            self.set_cdata_mode(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # A void element (<br/>) has no end. HTML ignores the slash of <script/> and <style/>:
        # what follows is their text up to the end tag, dropped with them. Any other <x/>, a
        # self-closed iframe or noscript included, is an empty element, so no word after it is lost.
        self._start(tag, attrs)
        if tag in _SLASH_IGNORED:
            self.set_cdata_mode(tag)
        elif tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag == "br":
            self._start("br", [])  # HTML reads </br> as <br>
            return
        if tag in _VOID:
            return
        index = self._find_open(tag)
        if index is not None:
            self._pop_to(index)
        elif tag == "p" and not self._dropped:
            self._boundary()  # HTML reads a </p> without its <p> as an empty paragraph

    def handle_data(self, data: str) -> None:
        if not self._dropped:
            self._target().append(data)

    def finish(self) -> list[str]:
        self._pop_to(0)
        self._flush()
        return self.lines

    # --- opening and closing ---------------------------------------------------------------------

    def _start(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._close_implied(tag)
        if tag in _VOID:
            if not self._dropped:
                if tag == "br":
                    self._space()
                elif tag == "hr":
                    self._boundary()
            return
        if self._dropped:
            self._stack.append(_Open(tag, _INNER))
            return
        if tag in _DROPPED or _is_navigation(attrs):
            if tag in _BREAKS:
                self._boundary()
            self._dropped += 1
            self._stack.append(_Open(tag, _DROP))
            return
        self._open(tag)

    def _open(self, tag: str) -> None:
        container = self._container()
        context = container.role if container is not None else None
        if context in _ONE_LINE and not (context == _ITEM and tag in ("ul", "ol", "table")):
            role = _BLOCK if tag in _BREAKS else _INLINE
        elif context in (_TABLE, _SECTION, _ROW) and tag in _TABLE_TAGS and tag != "table":
            role = {"tr": _ROW, "td": _CELL, "th": _CELL, "caption": _CAPTION}.get(tag, _SECTION)
        elif tag in _HEADINGS:
            role = _HEADING
        elif tag in ("ul", "ol"):
            role = _LIST
        elif tag == "li":
            role = _ITEM
        elif tag == "table":
            role = _TABLE
        elif tag in _BREAKS:
            role = _BLOCK
        else:
            role = _INLINE

        element = _Open(tag, role)
        if role == _BLOCK:
            self._boundary()
        elif role in (_HEADING, _LIST, _ITEM, _TABLE, _CAPTION, _ROW):
            self._flush()
        if role == _ITEM:
            element.level = max(1, sum(1 for open_ in self._stack if open_.role == _LIST))
        elif role == _CELL:
            if container is not None and context == _ROW:
                element.row = container
            else:  # a cell outside a row gets a row, as in HTML
                element.row = _Open("tr", _ROW)
                self._flush()
                self._stack.append(element.row)
        self._stack.append(element)

    def _finish_element(self, element: _Open) -> None:
        """What the end of an open element does; it is still on the stack."""
        role = element.role
        if role == _DROP:
            self._dropped -= 1
            if element.tag in _BREAKS:
                self._boundary()
        elif role == _BLOCK:
            self._boundary()
        elif role == _CELL:
            if element.row is not None:
                element.row.cells.append(_clean("".join(element.text)))
        elif role == _ROW:
            self._flush()
            if any(element.cells):
                line = " | ".join(element.cells).strip()
                self._emit(unicodedata.normalize("NFC", line))
        elif role in (_HEADING, _LIST, _ITEM, _TABLE, _CAPTION):
            self._flush()

    def _pop_to(self, index: int) -> None:
        """Close the open elements from the top down to ``index``, that one included."""
        while len(self._stack) > index:
            self._finish_element(self._stack[-1])
            self._stack.pop()

    def _close_implied(self, tag: str) -> None:
        """Close what the start of ``tag`` ends: an open p, li, dt, dd, cell, row or section."""
        if tag in _CLOSE_P:
            self._close_in_scope(frozenset({"p"}), _BUTTON_SCOPE)
        if tag == "li":
            self._close_item(frozenset({"li"}))
        elif tag in ("dt", "dd"):
            self._close_item(frozenset({"dt", "dd"}))
        elif tag in ("td", "th"):
            self._close_in_scope(frozenset({"td", "th"}), _TABLE_SCOPE)
        elif tag == "tr":
            self._close_in_scope(frozenset({"tr"}), _TABLE_SCOPE)
        elif tag in ("thead", "tbody", "tfoot", "caption"):
            self._clear_to_table()

    # The three walks below stop at a dropped element after checking its name: a tag that starts
    # inside a dropped element cannot close it, or anything outside it, and so let its text out.
    # A sibling of the same name still closes it: a dropped li ends where the next li starts.

    def _close_in_scope(self, names: frozenset[str], scope: frozenset[str]) -> None:
        for index in range(len(self._stack) - 1, -1, -1):
            element = self._stack[index]
            if element.tag in names:
                self._pop_to(index)
                return
            if element.tag in scope or element.role == _DROP:
                return

    def _close_item(self, names: frozenset[str]) -> None:
        for index in range(len(self._stack) - 1, -1, -1):
            element = self._stack[index]
            if element.tag in names:
                self._pop_to(index)
                return
            if element.role == _DROP or (
                element.tag in _SPECIAL and element.tag not in ("address", "div", "p")
            ):
                return

    def _clear_to_table(self) -> None:
        for index in range(len(self._stack) - 1, -1, -1):
            element = self._stack[index]
            if element.tag == "table":
                self._pop_to(index + 1)
                return
            if element.role == _DROP:
                return

    def _find_open(self, tag: str) -> int | None:
        """The index of the open element that the end tag ``tag`` closes, or None."""
        names = _HEADINGS if tag in _HEADINGS else frozenset({tag})
        if self._dropped:
            # Inside a dropped element nothing is read: the nearest element of the name ends.
            scope: frozenset[str] = frozenset()
        elif tag in _TABLE_TAGS:
            scope = _TABLE_SCOPE
        elif tag == "li":
            scope = _LIST_ITEM_SCOPE
        elif tag == "p":
            scope = _BUTTON_SCOPE
        else:
            scope = _SCOPE
        stop_at_special = not self._dropped and tag not in _SPECIAL
        for index in range(len(self._stack) - 1, -1, -1):
            open_tag = self._stack[index].tag
            if open_tag in names:
                return index
            if open_tag in scope or (stop_at_special and open_tag in _SPECIAL):
                return None
        return None

    # --- text and lines --------------------------------------------------------------------------

    def _container(self) -> _Open | None:
        for element in reversed(self._stack):
            if element.role in _CONTAINERS:
                return element
        return None

    def _target(self) -> list[str]:
        container = self._container()
        if container is not None and container.role == _CELL:
            return container.text
        return self._parts

    def _space(self) -> None:
        self._target().append(" ")

    def _boundary(self) -> None:
        """Where a block starts or ends: the end of the line, or a space in a one-line context."""
        if self._dropped:
            return
        container = self._container()
        if container is not None and container.role in _ONE_LINE:
            self._space()
        else:
            self._flush()

    def _flush(self) -> None:
        text = _clean("".join(self._parts))
        self._parts.clear()
        if not text:
            return
        container = self._container()
        marker = ""
        if container is not None and container.role == _ITEM:
            marker = "  " * (container.level - 1) + "- "
        elif container is not None and container.role == _HEADING:
            marker = "## " if container.tag in ("h1", "h2") else "### "
        self._emit(marker + text)

    def _emit(self, line: str) -> None:
        if line.startswith("# "):
            raise HtmlTextError(
                "a line of the text starts with '# ', the mark of a part of a guide"
            )
        self.lines.append(line)


def html_to_lines(html: str) -> list[str]:
    """The lines of ``html`` in the snapshot's format; ``HtmlTextError`` when that cannot be."""
    parser = _Lines()
    try:
        parser.feed(html)
        parser.close()
    except AssertionError:
        # html.parser reports markup it cannot read this way, quoting the markup.
        raise HtmlTextError("the HTML holds markup that the parser cannot read") from None
    return parser.finish()
