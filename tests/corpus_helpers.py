"""Invented Content API replies and small corpora for the corpus tests (plan 04-02).

Every title, heading and word here is invented: no text of a published page stands here. The
replies have the shape that the context section of plan 04-02 recalls (``base_path``, ``title``,
``schema_name``, ``document_type``, ``locale``, ``public_updated_at``, ``updated_at`` and
``details``); plan 04-07 checks that shape against the real replies.

- ``guide_reply``, ``body_reply`` and ``start_page_reply`` build one reply each.
- ``FixturePage`` is one invented page: its entry of ``sources.json`` and its reply. The reply is
  kept as JSON text, so every ``reply`` is a fresh dict and no test can change a shared page.
  ``FixturePage.of`` builds a page from a reply; ``with_reply`` gives a variant of a page.
- ``SMALL_CORPUS``: three pages, a guide with two parts, a page with a table and a short start
  page. Each part of the guide and the table page have a ``##`` or ``###`` heading after more than
  100 words, so the chunker of plan 04-03 cuts them into several chunks; no block repeats. Plan
  04-03 pins the chunks of this corpus, so a change of its text changes that pin.
- ``write_sources``, ``converted_pages`` and ``write_corpus`` write a corpus into a folder.
- ``words(n, seed)``: ``n`` filler words, the same on every run and every machine.
- ``content_api_app(replies)`` (Task 3): a look-alike of the Content API for 127.0.0.1, which
  records what it received; ``Answer`` says how it answers a path other than with a plain reply.
- ``write_raw`` writes kept raw replies, in the form ``govrag corpus fetch --keep-raw`` writes them,
  and ``raw_file_name`` names each file as the fetch names it.
- For the ingest tests (plan 04-06): ``SHARED_BLOCK_CORPUS``, two pages that hold one equal block,
  and ``without_shared_block``, which takes it out of one page; the variants of a corpus
  ``with_changed_line``, ``with_new_page`` and ``without_page``.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

from govrag.corpus.pages import page_from_reply
from govrag.corpus.snapshot import ConvertedPage, Snapshot, load_snapshot, write_snapshot
from govrag.corpus.sources import LICENCE, Source

SITE = "https://www.gov.uk"
# The route of D4-03, written into ``fetched_from`` of an invented page. No test requests it.
CONTENT_API = "https://www.gov.uk/api/content"
OFFICE = "Made-up Office"
PUBLIC_UPDATED_AT = "2026-01-02T03:04:05.000+00:00"
UPDATED_AT = "2026-02-03T04:05:06.000+00:00"
TODAY = "2026-12-12"

_VOCABULARY = (
    "amber",
    "acorn",
    "basket",
    "birch",
    "candle",
    "cedar",
    "clover",
    "copper",
    "daisy",
    "dune",
    "ember",
    "fennel",
    "fern",
    "garnet",
    "harbour",
    "hazel",
    "indigo",
    "iris",
    "juniper",
    "kestrel",
    "lagoon",
    "lantern",
    "linen",
    "maple",
    "marble",
    "meadow",
    "nectar",
    "nutmeg",
    "olive",
    "orchard",
    "pebble",
    "pepper",
    "quartz",
    "quill",
    "raven",
    "ribbon",
    "saffron",
    "sorrel",
    "thistle",
    "timber",
    "tulip",
    "umber",
    "velvet",
    "violet",
    "walnut",
    "willow",
    "yarrow",
    "zinnia",
)


def words(n: int, seed: object) -> str:
    """``n`` lower-case filler words joined by single spaces; the same seed gives the same words.

    The words are chosen through SHA-256, not ``random``, so that they never change with Python.
    """
    chosen = []
    for index in range(n):
        digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
        chosen.append(_VOCABULARY[int.from_bytes(digest[:4], "big") % len(_VOCABULARY)])
    return " ".join(chosen)


# --- replies -------------------------------------------------------------------------------------


def _reply(path: str, title: str, schema: str, details: dict[str, Any]) -> dict[str, Any]:
    return {
        "base_path": path,
        "title": title,
        "schema_name": schema,
        "document_type": schema,
        "locale": "en",
        "public_updated_at": PUBLIC_UPDATED_AT,
        "updated_at": UPDATED_AT,
        "details": details,
    }


def guide_reply(path: str, title: str, parts: Sequence[tuple[str, str, Any]]) -> dict[str, Any]:
    """A guide: ``details.parts``, a ``{slug, title, body}`` for each ``(slug, title, html)``."""
    return _reply(
        path,
        title,
        "guide",
        {"parts": [{"slug": slug, "title": name, "body": html} for slug, name, html in parts]},
    )


def body_reply(path: str, title: str, html: Any) -> dict[str, Any]:
    """A page with ``details.body``: HTML, or a list of ``{content_type, content}`` objects."""
    return _reply(path, title, "answer", {"body": html})


def start_page_reply(
    path: str,
    title: str,
    intro_html: Any,
    more_html: Any,
    other_ways_html: Any,
) -> dict[str, Any]:
    """The start page of a service; a part given as None is left out of ``details``."""
    fields = (
        ("introductory_paragraph", intro_html),
        ("more_information", more_html),
        ("other_ways_to_apply", other_ways_html),
    )
    return _reply(
        path, title, "transaction", {key: html for key, html in fields if html is not None}
    )


# --- pages ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FixturePage:
    """One invented page: its entry of ``sources.json`` and the Content API reply it gives."""

    number: int
    path: str
    reply_json: str
    publishing_office: str = OFFICE
    topics: tuple[str, ...] = ("made-up-topic",)

    @classmethod
    def of(
        cls,
        number: int,
        reply: dict[str, Any],
        *,
        path: str | None = None,
        publishing_office: str = OFFICE,
        topics: tuple[str, ...] | None = None,
    ) -> FixturePage:
        """A page from its reply; the path is the reply's ``base_path`` unless given."""
        return cls(
            number=number,
            path=reply["base_path"] if path is None else path,
            reply_json=json.dumps(reply, ensure_ascii=False),
            publishing_office=publishing_office,
            topics=(f"made-up-topic-{number}",) if topics is None else topics,
        )

    @property
    def reply(self) -> dict[str, Any]:
        """A fresh copy of the reply: changing it changes no page."""
        return json.loads(self.reply_json)

    def with_reply(self, reply: dict[str, Any]) -> FixturePage:
        """The same page with another reply; its path stays."""
        return replace(self, reply_json=json.dumps(reply, ensure_ascii=False))

    @property
    def source_id(self) -> str:
        return f"p{self.number:02d}"

    @property
    def address(self) -> str:
        return SITE + self.path

    @property
    def source(self) -> Source:
        return Source(
            number=self.number,
            source_id=self.source_id,
            address=self.address,
            publishing_office=self.publishing_office,
            licence=LICENCE,
            topics=self.topics,
        )


_GUIDE = FixturePage.of(
    1,
    guide_reply(
        "/made-up-guide",
        "Made-up guide",
        (
            (
                "made-up-overview",
                "Made-up overview",
                f"<p>{words(70, 'p01-overview-1')}.</p>"
                f"<ul><li>{words(15, 'p01-overview-2')}</li>"
                f"<li>{words(15, 'p01-overview-3')}</li></ul>"
                "<h2>Made-up first heading</h2>"
                f"<p>{words(70, 'p01-overview-4')}.</p>"
                f"<p>{words(60, 'p01-overview-5')}.</p>"
                "<h3>Made-up lower heading</h3>"
                f"<p>{words(50, 'p01-overview-6')}.</p>",
            ),
            (
                "made-up-details",
                "Made-up details",
                f"<p>{words(65, 'p01-details-1')}.</p>"
                f"<p>{words(50, 'p01-details-2')}.</p>"
                "<h2>Made-up second heading</h2>"
                f"<p>{words(45, 'p01-details-3')}.</p>"
                f"<ol><li>{words(8, 'p01-details-4')}</li>"
                f"<li>{words(8, 'p01-details-5')}</li>"
                f"<li>{words(8, 'p01-details-6')}</li></ol>",
            ),
        ),
    ),
    topics=("made-up-guide",),
)
_TABLE_PAGE = FixturePage.of(
    2,
    body_reply(
        "/made-up-table-page",
        "Made-up table page – costs",
        f"<p>{words(60, 'p02-1')}.</p>"
        f"<p>{words(50, 'p02-2')}.</p>"
        "<h2>Made-up table heading</h2>"
        "<table><thead><tr><th>Made-up kind</th><th>Made-up cost</th></tr></thead><tbody>"
        f"<tr><td>{words(3, 'p02-3')}</td><td>£10</td></tr>"
        f"<tr><td>{words(3, 'p02-4')}</td><td>£20.50</td></tr>"
        f"<tr><td>{words(3, 'p02-5')}</td><td>£30</td></tr>"
        "</tbody></table>"
        f"<p>{words(40, 'p02-6')}.</p>",
    ),
    topics=("made-up-table",),
)
_START_PAGE = FixturePage.of(
    3,
    start_page_reply(
        "/made-up-start-page",
        "Made-up start page",
        f"<p>{words(40, 'p03-1')}.</p>",
        f"<h2>Made-up before you start</h2><p>{words(45, 'p03-2')}.</p>",
        f"<p>{words(30, 'p03-3')}.</p>",
    ),
    topics=("made-up-start",),
)
SMALL_CORPUS: tuple[FixturePage, ...] = (_GUIDE, _TABLE_PAGE, _START_PAGE)


# --- corpora in a folder -------------------------------------------------------------------------


def write_sources(corpus_dir: Path, pages: Sequence[FixturePage]) -> None:
    """Write ``sources.json`` for ``pages``, in the form of ``data/corpus/sources.json``.

    The folder is made when it is missing; a file that already holds this text is left as it is.
    """
    data = {
        "format": 1,
        "sources": [
            {
                "number": page.number,
                "source_id": page.source_id,
                "address": page.address,
                "publishing_office": page.publishing_office,
                "licence": LICENCE,
                "topics": list(page.topics),
            }
            for page in pages
        ],
    }
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    corpus_dir = Path(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    path = corpus_dir / "sources.json"
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def converted_pages(pages: Sequence[FixturePage], today: str = TODAY) -> list[ConvertedPage]:
    """Each page's reply through ``page_from_reply``, as the fetch passes it on to the snapshot."""
    return [
        ConvertedPage(
            source=page.source,
            page=page_from_reply(page.reply, path=page.path),
            fetched_from=CONTENT_API + page.path,
            date_fetched=today,
        )
        for page in pages
    ]


def write_corpus(
    corpus_dir: Path, pages: Sequence[FixturePage] = SMALL_CORPUS, today: str = TODAY
) -> Snapshot:
    """Write ``sources.json`` and the snapshot of ``pages``; return the loaded snapshot."""
    corpus_dir = Path(corpus_dir)
    write_sources(corpus_dir, pages)
    write_snapshot(corpus_dir, converted_pages(pages, today))
    return load_snapshot(corpus_dir)


# --- a look-alike of the Content API, and kept raw replies (Task 3) ------------------------------

# The ``fetched_from`` of a raw file that a test writes: a closed port on 127.0.0.1, as a fetch
# against the look-alike would record it. Nothing requests it: such files are only converted.
RAW_API_BASE = "http://127.0.0.1:9/api/content"
RAW_FETCHED_AT = "2026-12-01T09:30:00Z"
COOKIE = ("made_up_session", "made-up-cookie-value")


@dataclass(frozen=True)
class Answer:
    """How the look-alike answers one path, when not simply with a reply.

    ``reply`` is sent as JSON unless ``body`` gives the bytes. ``content_type`` None sends no
    content type. ``delay_s`` waits before the answer and stops waiting once the client has gone.
    ``location`` is the header of a redirect. ``pieces`` above 0 sends the body in that many
    pieces, ``pause_s`` apart, without a Content-Length. ``packed`` sends the body gzip-compressed
    and says so in Content-Encoding.
    """

    reply: dict[str, Any] | None = None
    status: int = 200
    content_type: str | None = "application/json"
    body: bytes | None = None
    delay_s: float = 0.0
    location: str | None = None
    pieces: int = 0
    pause_s: float = 0.0
    packed: bool = False

    def payload(self) -> bytes:
        if self.body is not None:
            return self.body
        if self.reply is None:
            return b""
        return json.dumps(self.reply, ensure_ascii=False).encode("utf-8")


@dataclass(frozen=True)
class Call:
    """One request the look-alike received: the page's path and the request's headers."""

    path: str
    headers: dict[str, str]


class ContentApi:
    """A look-alike of the GOV.UK Content API, to serve on 127.0.0.1 (``app``).

    It answers ``/api/content<path>`` from ``answers``, which a test may change between two runs: a
    reply (a dict) is sent as JSON with status 200, an ``Answer`` says how else to answer, and a
    path it does not know gets 404. Every reply sets a cookie. ``calls`` holds each request in the
    order it arrived; ``most_at_once`` is the greatest number of requests it served at one time.
    """

    def __init__(self, answers: Mapping[str, dict[str, Any] | Answer]) -> None:
        self.answers: dict[str, dict[str, Any] | Answer] = dict(answers)
        self.calls: list[Call] = []
        self.most_at_once = 0
        self._serving = 0
        self.app = FastAPI()

        @self.app.get("/api/content/{path:path}")
        async def content(path: str, request: Request) -> Response:
            return await self._answer(f"/{path}", request)

    def paths(self) -> list[str]:
        """The path of each request, in the order the requests arrived."""
        return [call.path for call in self.calls]

    def reset(self, answers: Mapping[str, dict[str, Any] | Answer]) -> None:
        """New answers and nothing received yet, for a look-alike that several tests share.

        It first waits, up to 5 s, until no request of an earlier test is still being served.
        """
        deadline = time.monotonic() + 5
        while self._serving and time.monotonic() < deadline:
            time.sleep(0.01)
        self.answers = dict(answers)
        self.calls.clear()
        self.most_at_once = 0

    async def _answer(self, path: str, request: Request) -> Response:
        self.calls.append(Call(path=path, headers=dict(request.headers)))
        self._serving += 1
        self.most_at_once = max(self.most_at_once, self._serving)
        try:
            answer = self.answers.get(path)
            if answer is None:
                response = Response(status_code=404)
            else:
                if not isinstance(answer, Answer):
                    answer = Answer(reply=answer)
                if answer.delay_s and not await _wait(request, answer.delay_s):
                    return Response(status_code=204)  # the client has gone; nobody reads this
                response = _response(answer)
            response.set_cookie(*COOKIE)
            return response
        finally:
            self._serving -= 1


def content_api_app(replies: Mapping[str, dict[str, Any] | Answer]) -> ContentApi:
    """The look-alike for ``replies``, by page path; serve ``.app`` with ``serve_in_thread``."""
    return ContentApi(replies)


def answers_for(pages: Sequence[FixturePage]) -> dict[str, dict[str, Any] | Answer]:
    """Each page's reply by its path, for ``content_api_app``."""
    return {page.path: page.reply for page in pages}


async def _wait(request: Request, seconds: float) -> bool:
    """Wait ``seconds``; False as soon as the client has gone, so a server stops without delay."""
    loop = asyncio.get_running_loop()
    end = loop.time() + seconds
    while (left := end - loop.time()) > 0:
        if await request.is_disconnected():
            return False
        await asyncio.sleep(min(0.05, left))
    return True


def _response(answer: Answer) -> Response:
    body = answer.payload()
    headers: dict[str, str] = {}
    if answer.location is not None:
        headers["location"] = answer.location
    if answer.packed:
        body = gzip.compress(body)
        headers["content-encoding"] = "gzip"
    if answer.pieces:
        return StreamingResponse(
            _in_pieces(body, answer.pieces, answer.pause_s),
            status_code=answer.status,
            headers=headers,
            media_type=answer.content_type,
        )
    return Response(
        body, status_code=answer.status, headers=headers, media_type=answer.content_type
    )


async def _in_pieces(body: bytes, count: int, pause_s: float) -> AsyncIterator[bytes]:
    size = max(1, -(-len(body) // count))
    for start in range(0, len(body), size):
        if start and pause_s:
            await asyncio.sleep(pause_s)
        yield body[start : start + size]


def raw_file_name(page: FixturePage) -> str:
    """The name of a page's kept raw reply: ``<NN>-<slug>.json``."""
    return f"{page.number:02d}-{page.path.rsplit('/', 1)[-1]}.json"


def write_raw(
    raw_dir: Path,
    pages: Sequence[FixturePage],
    *,
    fetched_at: str = RAW_FETCHED_AT,
    api_base: str = RAW_API_BASE,
) -> None:
    """Write a kept raw reply for each page, in the form ``govrag corpus fetch`` keeps it."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for page in pages:
        data = {
            "source_id": page.source_id,
            "path": page.path,
            "fetched_from": api_base + page.path,
            "fetched_at": fetched_at,
            "reply": page.reply,
        }
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        (raw_dir / raw_file_name(page)).write_text(text, encoding="utf-8")


# --- variants of a corpus for the ingest tests (plan 04-06) --------------------------------------

SHARED_HEADING = "Made-up shared heading"
# One block of 60 words under its own heading, 64 words in all. On both pages it follows a
# paragraph of more than 100 words, so its heading starts a new chunk, and it is long enough not to
# join: on each page the block is one chunk of its own, at position 1, as the pair of pages of
# test 28 in tests/ingestion/test_corpus_plan.py.
SHARED_BLOCK = f"<h2>{SHARED_HEADING}</h2><p>{words(60, 'shared-block')}.</p>"
_FIRST_HOLDER = FixturePage.of(
    1,
    body_reply(
        "/made-up-first-holder",
        "Made-up first holder",
        f"<p>{words(110, 'holder-1-1')}.</p>{SHARED_BLOCK}",
    ),
    topics=("made-up-first-holder",),
)
_SECOND_HOLDER = FixturePage.of(
    2,
    body_reply(
        "/made-up-second-holder",
        "Made-up second holder",
        f"<p>{words(120, 'holder-2-1')}.</p>{SHARED_BLOCK}<p>{words(200, 'holder-2-3')}.</p>",
    ),
    topics=("made-up-second-holder",),
)
# Deduplication keeps the block on page 1 and skips the copy of page 2 (D4-08, D4-26).
SHARED_BLOCK_CORPUS: tuple[FixturePage, ...] = (_FIRST_HOLDER, _SECOND_HOLDER)


def _with_page_changed(
    pages: Sequence[FixturePage], source_id: str, change: Any
) -> tuple[FixturePage, ...]:
    """``pages`` with the one page of ``source_id`` replaced by ``change(page)``."""
    if sum(page.source_id == source_id for page in pages) != 1:
        raise ValueError(f"the pages hold no single page {source_id}")
    return tuple(change(page) if page.source_id == source_id else page for page in pages)


def without_shared_block(pages: Sequence[FixturePage], source_id: str) -> tuple[FixturePage, ...]:
    """``pages`` with ``SHARED_BLOCK`` taken out of the page of ``source_id``; its other text stays.

    The page's file changes; another page that holds the block keeps its own file.
    """

    def change(page: FixturePage) -> FixturePage:
        reply = page.reply
        body = reply["details"].get("body")
        if not isinstance(body, str) or SHARED_BLOCK not in body:
            raise ValueError(f"the page {source_id} does not hold the shared block")
        details = {**reply["details"], "body": body.replace(SHARED_BLOCK, "")}
        return page.with_reply({**reply, "details": details})

    return _with_page_changed(pages, source_id, change)


def with_changed_line(
    pages: Sequence[FixturePage], source_id: str, *, word: str = "made-up-change"
) -> tuple[FixturePage, ...]:
    """``pages`` with one line of the page of ``source_id`` changed: ``word`` starts its first
    paragraph. The page's other lines and every other page stay as they are."""

    def change(page: FixturePage) -> FixturePage:
        if "<p>" not in page.reply_json:
            raise ValueError(f"the page {source_id} holds no paragraph")
        return replace(page, reply_json=page.reply_json.replace("<p>", f"<p>{word} ", 1))

    return _with_page_changed(pages, source_id, change)


def with_new_page(pages: Sequence[FixturePage]) -> tuple[FixturePage, ...]:
    """``pages`` and one more page, numbered after the last: two chunks of invented words."""
    number = max(page.number for page in pages) + 1
    new = FixturePage.of(
        number,
        body_reply(
            f"/made-up-new-page-{number}",
            f"Made-up new page {number}",
            f"<p>{words(120, f'new-{number}-1')}.</p>"
            "<h2>Made-up new heading</h2>"
            f"<p>{words(70, f'new-{number}-2')}.</p>",
        ),
    )
    return (*pages, new)


def without_page(pages: Sequence[FixturePage], source_id: str) -> tuple[FixturePage, ...]:
    """``pages`` without the page of ``source_id``: it leaves the sources and the manifest."""
    if sum(page.source_id == source_id for page in pages) != 1:
        raise ValueError(f"the pages hold no single page {source_id}")
    return tuple(page for page in pages if page.source_id != source_id)
