"""The fetch of the corpus pages from the GOV.UK Content API: the only code that reaches GOV.UK.

D4-03, D4-35 and D4-36. ``fetch_all`` requests ``<api_base><path>`` for each source, in page order,
one at a time, with a pause of ``PAUSE_S`` between two requests. Each request gets a new client, so
no cookie passes from one request to the next; the client reads nothing from the environment (no
proxy), follows no redirect, and its User-Agent names the project only. A reply is taken when its
status is 200, its content type is
``application/json``, its body is at most ``MAX_REPLY_BYTES`` and arrives within the timeout, it is
a JSON object, its ``base_path`` is the page's path and its ``locale``, when present, is ``en``.

The fetch is one round (D4-36). Each page is requested exactly once: a page that fails is noted as
a ``PageFailure`` and the round goes on, and after the last page ``FetchError`` names every page
that failed. There is no retry and no second round. A page that failed is requested again only by a
new run with the same ``raw_dir``, and that is the owner's decision, never this code's.

With ``raw_dir``, each reply that passes the checks is kept at once as
``<raw_dir>/<NN>-<slug>.json``, outside Git (D4-35), and a page whose file is already there is read
from it and not requested.
``load_raw`` reads those files, so that the snapshot can be converted again without a request.

A reason or a message names source ids, paths, files, HTTP statuses, the class names of errors and
our own words; never a reply's text.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

import govrag
from govrag.corpus.sources import Source

CONTENT_API = "https://www.gov.uk/api/content"
# The project and its version only: no person, email or address (D4-03).
USER_AGENT = f"govrag/{govrag.__version__}"
PAUSE_S = 1.0
TIMEOUT_S = 20.0
CONNECT_TIMEOUT_S = 10.0
MAX_REPLY_BYTES = 5 * 1024 * 1024

_RAW_KEYS = ("source_id", "path", "fetched_from", "fetched_at", "reply")
_FETCHED_AT = "%Y-%m-%dT%H:%M:%SZ"
_UTC_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_ADDRESS = re.compile(r"https?://\S+")


@dataclass(frozen=True)
class PageFailure:
    """A page that failed in one run. ``reason`` is our own wording, never a reply's text."""

    source_id: str
    path: str
    reason: str


class FetchError(Exception):
    """The fetch failed, or kept raw replies cannot be used.

    ``failures`` holds the pages that failed in one run of ``fetch_all``, in page order; it is
    ``()`` for every other error.
    """

    def __init__(self, message: str, failures: Sequence[PageFailure] = ()) -> None:
        super().__init__(message)
        self.failures: tuple[PageFailure, ...] = tuple(failures)


@dataclass(frozen=True)
class RawReply:
    """One page's reply as the fetch took it, where it came from and when (UTC, ending in Z)."""

    source_id: str
    path: str
    fetched_from: str
    fetched_at: str
    reply: dict[str, Any]


class _Refused(Exception):
    """A page fails; the message is the reason, in our own words."""


def raw_file_name(source: Source) -> str:
    """The name of a page's kept raw reply: ``<NN>-<slug>.json``."""
    return f"{source.number:02d}-{source.slug}.json"


def fetch_all(
    sources: Sequence[Source],
    *,
    api_base: str | None = None,
    raw_dir: Path | None = None,
    sleep: Callable[[float], object] = time.sleep,
    timeout_s: float | None = None,
) -> list[RawReply]:
    """The replies of ``sources``, in page order; one request per page that has no kept file.

    ``api_base`` and ``timeout_s`` default to ``CONTENT_API`` and ``TIMEOUT_S``, and ``PAUSE_S``
    is read too, when the function is called. ``FetchError`` after the last page when a page
    failed, with every failed page in ``failures``; before the first request when ``raw_dir``
    cannot be made or a file kept there breaks a rule.
    """
    api_base = CONTENT_API if api_base is None else api_base
    timeout_s = TIMEOUT_S if timeout_s is None else timeout_s
    kept: dict[str, RawReply] = {}
    if raw_dir is not None:
        raw_dir = Path(raw_dir)
        try:
            raw_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise FetchError(f"the folder for the raw replies cannot be made: {raw_dir}") from None
        # Every kept file is checked before the first request: a broken one stops the run.
        for source in sources:
            file = raw_dir / raw_file_name(source)
            if file.exists() or file.is_symlink():
                kept[source.source_id] = _read_raw(file, source)

    replies: list[RawReply] = []
    failures: list[PageFailure] = []
    requested = False
    for source in sources:
        if source.source_id in kept:
            replies.append(kept[source.source_id])
            continue
        if requested:
            sleep(PAUSE_S)
        requested = True
        url = f"{api_base}{source.path}"
        try:
            data = _request(url, source.path, timeout_s)
        except _Refused as refused:
            failures.append(PageFailure(source.source_id, source.path, str(refused)))
            continue
        reply = RawReply(
            source_id=source.source_id,
            path=source.path,
            fetched_from=url,
            fetched_at=datetime.now(UTC).strftime(_FETCHED_AT),
            reply=data,
        )
        if raw_dir is not None:
            try:
                _keep(raw_dir / raw_file_name(source), reply)
            except (OSError, ValueError):
                reason = "the reply could not be kept in the raw folder"
                failures.append(PageFailure(source.source_id, source.path, reason))
                continue
        replies.append(reply)

    if failures:
        count = len(sources)
        named = "; ".join(f"{f.source_id} {f.path}: {f.reason}" for f in failures)
        raise FetchError(
            f"the fetch failed for {len(failures)} of {count} page{'' if count == 1 else 's'}: "
            f"{named}",
            failures,
        )
    return replies


def load_raw(raw_dir: Path, sources: Sequence[Source]) -> list[RawReply]:
    """The kept raw replies of ``sources``, in page order; ``FetchError`` for any broken file."""
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FetchError(f"there is no folder of raw replies at {raw_dir}")
    return [_read_raw(raw_dir / raw_file_name(source), source) for source in sources]


# --- one request ----------------------------------------------------------------------------------


def _request(url: str, path: str, timeout_s: float) -> dict[str, Any]:
    """The reply at ``url`` when every check holds; ``_Refused`` with the reason otherwise."""
    try:
        body = _body(url, timeout_s)
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        # No answer, a timeout, a broken reply or an address httpx refuses: the class name only.
        raise _Refused(type(error).__name__) from None
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise _Refused("the body is not JSON") from None
    problem = _reply_problem(data, path)
    if problem is not None:
        raise _Refused(problem)
    return data


def _body(url: str, timeout_s: float) -> bytes:
    """The body of a 200 reply of JSON, read up to ``MAX_REPLY_BYTES`` and within ``timeout_s``."""
    deadline = time.monotonic() + timeout_s
    with (
        httpx.Client(
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(timeout_s, connect=CONNECT_TIMEOUT_S),
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        ) as client,
        client.stream("GET", url) as response,
    ):
        if response.status_code != 200:
            raise _Refused(f"HTTP {response.status_code}")
        media_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if media_type != "application/json":
            raise _Refused("the content type is not application/json")
        over = f"the body is over {MAX_REPLY_BYTES} bytes"
        declared = response.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_REPLY_BYTES:
            raise _Refused(over)
        body = bytearray()
        # Decoded bytes are counted, so a packed reply is held to the same bound.
        for chunk in response.iter_bytes():
            body += chunk
            if len(body) > MAX_REPLY_BYTES:
                raise _Refused(over)
            # The timeout bounds each wait; this bounds the whole reply, which may trickle in.
            if time.monotonic() > deadline:
                raise _Refused(f"the reply did not arrive within {timeout_s:g} s")
        return bytes(body)


def _reply_problem(reply: object, path: str) -> str | None:
    """Why a reply cannot be the page at ``path``, in our own words; None when it can."""
    if not isinstance(reply, dict):
        return "the reply is not a JSON object"
    if reply.get("base_path") != path:
        return "base_path is not the path of the page"
    if "locale" in reply and reply["locale"] != "en":
        return "locale is not en"
    return None


# --- kept raw replies -----------------------------------------------------------------------------


def _keep(file: Path, reply: RawReply) -> None:
    """Write the raw reply to a temporary name in its folder, then move it into place."""
    data = {
        "source_id": reply.source_id,
        "path": reply.path,
        "fetched_from": reply.fetched_from,
        "fetched_at": reply.fetched_at,
        "reply": reply.reply,
    }
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    temporary = file.with_name(f".{file.name}.{secrets.token_hex(6)}.tmp")
    try:
        with open(temporary, "x", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, file)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _read_raw(file: Path, source: Source) -> RawReply:
    """The raw reply kept in ``file`` for ``source``; ``FetchError`` naming the rule it breaks."""

    def broken(rule: str) -> FetchError:
        return FetchError(f"{source.source_id} {file}: {rule}")

    try:
        data = json.loads(file.read_bytes().decode("utf-8"))
    except FileNotFoundError:
        raise broken("the file is missing") from None
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        raise broken("the file is not JSON in UTF-8") from None
    if not isinstance(data, dict) or set(data) != set(_RAW_KEYS):
        raise broken(
            f"the file is not an object with the keys {', '.join(_RAW_KEYS[:-1])} "
            f"and {_RAW_KEYS[-1]}"
        )
    if data["source_id"] != source.source_id:
        raise broken("source_id is not the page's source id")
    if data["path"] != source.path:
        raise broken("path is not the page's path")
    fetched_from = data["fetched_from"]
    if not (
        isinstance(fetched_from, str)
        and _ADDRESS.fullmatch(fetched_from)
        and fetched_from.endswith(source.path)
    ):
        raise broken("fetched_from is not an address that ends with the page's path")
    if not _is_utc_time(data["fetched_at"]):
        raise broken("fetched_at is not a UTC time of the form YYYY-MM-DDTHH:MM:SSZ")
    problem = _reply_problem(data["reply"], source.path)
    if problem is not None:
        raise broken(problem)
    return RawReply(
        source_id=source.source_id,
        path=source.path,
        fetched_from=fetched_from,
        fetched_at=data["fetched_at"],
        reply=data["reply"],
    )


def _is_utc_time(value: object) -> bool:
    if not isinstance(value, str) or not _UTC_TIME.fullmatch(value):
        return False
    try:
        datetime.strptime(value, _FETCHED_AT)
    except ValueError:
        return False
    return True
