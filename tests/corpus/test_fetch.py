"""The fetch client, against a look-alike of the Content API on 127.0.0.1 (plan 04-02, Task 3).

Tests 47 to 56, default suite; D4-03, D4-35 and D4-36. Every request goes to ``content_api_app`` of
tests/corpus_helpers.py on 127.0.0.1, or to a closed port there, and the network fence of
tests/conftest.py lets nothing else through. An autouse fixture points ``CONTENT_API`` at a closed
port on 127.0.0.1 in every test, so a call that forgets its address can neither look up nor reach
GOV.UK (T-04-13). ``sleep`` is replaced in every call, so no test waits for the pause of 1 s.

One look-alike serves the whole module, because starting and stopping a server costs about 0.2 s;
each test gives it its own answers through the fixture ``look_alike``, which clears what it
received before.

A made-up word stands in each refused reply, where a careless message would quote it: in a body,
a ``base_path``, a ``locale``, a content type or a redirect's address.
"""

from __future__ import annotations

import ast
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

import govrag
from corpus_helpers import (
    SMALL_CORPUS,
    Answer,
    ContentApi,
    answers_for,
    content_api_app,
    raw_file_name,
    write_raw,
)
from govrag.corpus import fetch
from govrag.corpus.fetch import (
    CONTENT_API,
    MAX_REPLY_BYTES,
    PAUSE_S,
    TIMEOUT_S,
    FetchError,
    PageFailure,
    fetch_all,
    load_raw,
)
from govrag.net import serve_in_thread

ROOT = Path(__file__).resolve().parents[2]
FETCH_PY = ROOT / "src" / "govrag" / "corpus" / "fetch.py"
P1, P2, P3 = SMALL_CORPUS
SOURCES = tuple(page.source for page in SMALL_CORPUS)
PATHS = [P1.path, P2.path, P3.path]
WORD = "wombatword"
UTC_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
OLD_NS = 1_000_000_000_000_000_000  # a time in 2001, in nanoseconds
# The request headers httpx sends with the two that the fetch sets: none names the machine.
REQUEST_HEADERS = {"host", "accept", "accept-encoding", "connection", "user-agent"}

LookAlike = Callable[[dict[str, Any]], tuple[ContentApi, str]]


@pytest.fixture(autouse=True)
def _content_api_is_a_closed_port(monkeypatch: pytest.MonkeyPatch, free_port) -> None:
    """``CONTENT_API`` is a closed port on 127.0.0.1 here: no test can reach GOV.UK (T-04-13)."""
    monkeypatch.setattr(fetch, "CONTENT_API", f"http://127.0.0.1:{free_port()}/api/content")


@pytest.fixture(scope="module")
def _server() -> Iterator[tuple[ContentApi, str]]:
    api = content_api_app({})
    with serve_in_thread(api.app) as url:
        yield api, f"{url}/api/content"


@pytest.fixture
def look_alike(_server: tuple[ContentApi, str]) -> LookAlike:
    """Give the module's look-alike its answers; it returns the look-alike and its address."""
    api, base = _server

    def serve(answers: dict[str, Any]) -> tuple[ContentApi, str]:
        api.reset(answers)
        return api, base

    return serve


def _no_pause(_seconds: float) -> None:
    return None


def _tree(folder: Path) -> dict[str, tuple[bytes, int]]:
    """Every file under ``folder``: its bytes and ``st_mtime_ns``, by its path in the folder."""
    return {
        path.relative_to(folder).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _age(folder: Path) -> None:
    for path in folder.rglob("*"):
        if path.is_file():
            os.utime(path, ns=(OLD_NS, OLD_NS))


def _raw_names(*pages: Any) -> list[str]:
    return sorted(raw_file_name(page) for page in pages)


# --- test 47: one request per page, in page order, one at a time ---------------------------------


def test_47_one_request_per_page_in_page_order_one_at_a_time_with_a_pause_between(
    look_alike: LookAlike,
) -> None:
    # Each reply takes a moment, so two requests at once would overlap at the look-alike.
    api, base = look_alike(
        {page.path: Answer(reply=page.reply, delay_s=0.05) for page in SMALL_CORPUS}
    )
    pauses: list[tuple[float, int]] = []
    begun = datetime.now(UTC).replace(microsecond=0)
    replies = fetch_all(
        SOURCES, api_base=base, sleep=lambda seconds: pauses.append((seconds, len(api.calls)))
    )
    ended = datetime.now(UTC)
    assert api.paths() == PATHS
    assert api.most_at_once == 1
    # A pause after the first and after the second request: never before the first or after the
    # last.
    assert pauses == [(1.0, 1), (1.0, 2)]
    assert [reply.source_id for reply in replies] == ["p01", "p02", "p03"]
    for reply, page in zip(replies, SMALL_CORPUS, strict=True):
        assert reply.path == page.path
        assert reply.fetched_from == base + page.path
        assert reply.reply == page.reply
        assert UTC_TIME.fullmatch(reply.fetched_at)
        moment = datetime.strptime(reply.fetched_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
        assert begun <= moment <= ended


# --- test 48: the User-Agent, no cookie, no authorization ----------------------------------------


def test_48_the_user_agent_names_the_project_and_no_cookie_or_authorization_is_sent(
    look_alike: LookAlike,
) -> None:
    api, base = look_alike(answers_for(SMALL_CORPUS))
    with httpx.Client(trust_env=False) as probe:
        set_cookie = probe.get(base + P1.path).headers.get("set-cookie", "")
    api.calls.clear()
    fetch_all(SOURCES, api_base=base, sleep=_no_pause)
    assert set_cookie.startswith("made_up_session=")  # the look-alike sets a cookie on each reply
    user_agent = f"govrag/{govrag.__version__}"
    assert re.fullmatch(r"govrag/[0-9][0-9A-Za-z.+-]*", user_agent)
    assert api.paths() == PATHS
    for call in api.calls:
        assert call.headers["user-agent"] == user_agent
        assert call.headers["accept"] == "application/json"
        assert "cookie" not in call.headers
        assert "authorization" not in call.headers
        assert set(call.headers) <= REQUEST_HEADERS


def test_48_a_client_kept_across_requests_would_send_the_cookie_back(
    look_alike: LookAlike,
) -> None:
    # The check above can fail: one client for two requests sends the look-alike's cookie back.
    api, base = look_alike(answers_for(SMALL_CORPUS))
    with httpx.Client(trust_env=False) as client:
        client.get(base + P1.path)
        client.get(base + P2.path)
    assert "cookie" not in api.calls[0].headers
    assert api.calls[1].headers["cookie"] == "made_up_session=made-up-cookie-value"


# --- test 49: proxies in the environment are ignored ---------------------------------------------


def _proxies_to(monkeypatch: pytest.MonkeyPatch, port: int) -> None:
    for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{port}")
    # The lower-case names win over the upper-case ones, and NO_PROXY could exempt 127.0.0.1.
    for name in ("https_proxy", "http_proxy", "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)


def test_49_proxies_in_the_environment_are_ignored(
    look_alike: LookAlike, monkeypatch: pytest.MonkeyPatch, silent_port: int
) -> None:
    _proxies_to(monkeypatch, silent_port)
    api, base = look_alike(answers_for(SMALL_CORPUS))
    begun = time.monotonic()
    replies = fetch_all(SOURCES, api_base=base, sleep=_no_pause, timeout_s=3.0)
    took = time.monotonic() - begun
    assert took < 5
    assert [reply.source_id for reply in replies] == ["p01", "p02", "p03"]
    assert api.paths() == PATHS


def test_49_a_client_that_trusts_the_environment_would_go_to_the_silent_proxy(
    look_alike: LookAlike, monkeypatch: pytest.MonkeyPatch, silent_port: int
) -> None:
    # The check above can fail: with these variables, a client that reads them waits on the proxy.
    _proxies_to(monkeypatch, silent_port)
    api, base = look_alike(answers_for(SMALL_CORPUS))
    with httpx.Client(timeout=0.5) as client, pytest.raises(httpx.ReadTimeout):
        client.get(base + P1.path)
    assert api.calls == []


# --- test 50: a page fails, named by its source id, its path and the reason ----------------------


def _reply_of_p2(**changes: Any) -> dict[str, Any]:
    reply = P2.reply
    reply.update(changes)
    return reply


def _json(data: object) -> bytes:
    return json.dumps(data).encode("utf-8")


def _padded(size: int) -> bytes:
    """A valid reply of p02 whose JSON is exactly ``size`` bytes, with the made-up word inside."""
    reply = _reply_of_p2(made_up_padding=WORD)
    reply["made_up_padding"] = WORD + "x" * (size - len(_json(reply)))
    data = _json(reply)
    assert len(data) == size
    return data


TARGET = f"/made-up-target-{WORD}"
# Each case: how p02 is answered, the reason, and the timeout_s passed (None: the default).
REFUSED: dict[str, tuple[Callable[[], Answer], str, float | None]] = {
    "status 404": (
        lambda: Answer(status=404, content_type="text/html", body=f"<p>{WORD}</p>".encode()),
        "HTTP 404",
        None,
    ),
    "status 301": (
        lambda: Answer(status=301, location=f"/api/content{TARGET}", body=b""),
        "HTTP 301",
        None,
    ),
    "status 503": (lambda: Answer(status=503, body=_json({"error": WORD})), "HTTP 503", None),
    "status 200 with the content type text/html": (
        lambda: Answer(reply=P2.reply, content_type=f"text/html; made-up={WORD}"),
        "the content type is not application/json",
        None,
    ),
    "status 200 without a content type": (
        lambda: Answer(reply=P2.reply, content_type=None),
        "the content type is not application/json",
        None,
    ),
    "a content type that only starts with application/json": (
        lambda: Answer(reply=P2.reply, content_type=f"application/json-{WORD}"),
        "the content type is not application/json",
        None,
    ),
    "a body that is not JSON": (
        lambda: Answer(body=f'{{"base_path": "{P2.path}", "{WORD}"'.encode()),
        "the body is not JSON",
        None,
    ),
    "a body that is not UTF-8": (
        lambda: Answer(body=_json({"base_path": P2.path, "made_up": WORD}).replace(b"w", b"\xff")),
        "the body is not JSON",
        None,
    ),
    "a JSON array": (
        lambda: Answer(body=_json([WORD, P2.path])),
        "the reply is not a JSON object",
        None,
    ),
    "a base_path other than the requested path": (
        lambda: Answer(reply=_reply_of_p2(base_path=f"/{WORD}")),
        "base_path is not the path of the page",
        None,
    ),
    "a locale other than en": (
        lambda: Answer(reply=_reply_of_p2(locale=WORD)),
        "locale is not en",
        None,
    ),
    "a body over MAX_REPLY_BYTES": (
        lambda: Answer(body=_padded(MAX_REPLY_BYTES + 1)),
        f"the body is over {MAX_REPLY_BYTES} bytes",
        None,
    ),
    "a body over MAX_REPLY_BYTES, sent without a length": (
        lambda: Answer(body=_padded(MAX_REPLY_BYTES + 1), pieces=4),
        f"the body is over {MAX_REPLY_BYTES} bytes",
        None,
    ),
    "a body over MAX_REPLY_BYTES once unpacked": (
        lambda: Answer(body=_padded(MAX_REPLY_BYTES + 1), packed=True),
        f"the body is over {MAX_REPLY_BYTES} bytes",
        None,
    ),
    "a server that does not answer within timeout_s": (
        lambda: Answer(reply=P2.reply, delay_s=1.5),
        "ReadTimeout",
        0.5,
    ),
    "a reply that trickles in for longer than timeout_s": (
        lambda: Answer(reply=P2.reply, pieces=10, pause_s=0.2),
        "the reply did not arrive within 0.5 s",
        0.5,
    ),
}


@pytest.mark.parametrize("case", list(REFUSED))
def test_50_a_page_fails_named_by_source_id_path_and_reason(
    look_alike: LookAlike, case: str
) -> None:
    answer, reason, timeout_s = REFUSED[case]
    api, base = look_alike({P2.path: answer(), TARGET: P2.reply})
    with pytest.raises(FetchError) as caught:
        fetch_all([P2.source], api_base=base, sleep=_no_pause, timeout_s=timeout_s)
    error = caught.value
    assert error.failures == (PageFailure(source_id="p02", path=P2.path, reason=reason),)
    assert str(error) == f"the fetch failed for 1 of 1 page: p02 {P2.path}: {reason}"
    assert WORD not in str(error)
    # One request, and none to the redirect's target.
    assert api.paths() == [P2.path]


def test_50_a_port_where_nothing_listens_fails_the_page(free_port) -> None:
    base = f"http://127.0.0.1:{free_port()}/api/content"
    with pytest.raises(FetchError) as caught:
        fetch_all([P2.source], api_base=base, sleep=_no_pause)
    assert caught.value.failures == (PageFailure("p02", P2.path, "ConnectError"),)
    assert str(caught.value) == f"the fetch failed for 1 of 1 page: p02 {P2.path}: ConnectError"


def test_50_an_address_that_httpx_refuses_fails_the_page_and_the_round_goes_on(
    look_alike: LookAlike,
) -> None:
    # httpx.InvalidURL is not an httpx.HTTPError: it must not escape fetch_all as a traceback.
    api, base = look_alike(answers_for(SMALL_CORPUS))
    with pytest.raises(FetchError) as caught:
        fetch_all(SOURCES, api_base=base + "\x00", sleep=_no_pause)
    assert api.calls == []
    assert caught.value.failures == tuple(
        PageFailure(page.source_id, page.path, "InvalidURL") for page in SMALL_CORPUS
    )


@pytest.mark.parametrize("how", ["with a length", "without a length", "packed"])
def test_50_a_reply_of_exactly_max_reply_bytes_is_taken(look_alike: LookAlike, how: str) -> None:
    body = _padded(MAX_REPLY_BYTES)
    answer = {
        "with a length": Answer(body=body),
        "without a length": Answer(body=body, pieces=4),
        "packed": Answer(body=body, packed=True),
    }[how]
    _api, base = look_alike({P2.path: answer})
    (reply,) = fetch_all([P2.source], api_base=base, sleep=_no_pause)
    assert len(_json(reply.reply)) == MAX_REPLY_BYTES


@pytest.mark.parametrize(
    "content_type", ["application/json", "application/json; charset=utf-8", "Application/JSON"]
)
def test_50_a_json_content_type_is_taken(look_alike: LookAlike, content_type: str) -> None:
    _api, base = look_alike({P2.path: Answer(reply=P2.reply, content_type=content_type)})
    (reply,) = fetch_all([P2.source], api_base=base, sleep=_no_pause)
    assert reply.reply == P2.reply


# --- test 51: one request per page, whatever the other pages did (D4-36) -------------------------


def test_51_a_failed_page_is_noted_and_the_round_goes_on_to_the_last_page(
    look_alike: LookAlike,
) -> None:
    api, base = look_alike({**answers_for(SMALL_CORPUS), P2.path: Answer(status=503)})
    pauses: list[float] = []
    with pytest.raises(FetchError) as caught:
        fetch_all(SOURCES, api_base=base, sleep=pauses.append)
    # The first and the third page are requested, once each; the second is not requested again.
    assert api.paths() == PATHS
    assert pauses == [1.0, 1.0]  # a failed request is still a request
    assert caught.value.failures == (PageFailure("p02", P2.path, "HTTP 503"),)
    assert str(caught.value) == f"the fetch failed for 1 of 3 pages: p02 {P2.path}: HTTP 503"


def test_51_two_failing_pages_are_both_named_in_page_order(look_alike: LookAlike) -> None:
    api, base = look_alike(
        {**answers_for(SMALL_CORPUS), P1.path: Answer(status=503), P3.path: Answer(status=404)}
    )
    with pytest.raises(FetchError) as caught:
        fetch_all(SOURCES, api_base=base, sleep=_no_pause)
    assert api.paths() == PATHS
    assert caught.value.failures == (
        PageFailure("p01", P1.path, "HTTP 503"),
        PageFailure("p03", P3.path, "HTTP 404"),
    )
    assert str(caught.value) == (
        f"the fetch failed for 2 of 3 pages: p01 {P1.path}: HTTP 503; p03 {P3.path}: HTTP 404"
    )


# --- test 52: the raw replies are kept at once ----------------------------------------------------


def test_52_each_reply_is_kept_at_once_in_a_folder_made_with_its_parents(
    look_alike: LookAlike, tmp_path: Path
) -> None:
    raw = tmp_path / "build" / "corpus-raw"
    seen: list[list[str]] = []
    _api, base = look_alike(answers_for(SMALL_CORPUS))
    replies = fetch_all(
        SOURCES, api_base=base, raw_dir=raw, sleep=lambda _: seen.append(sorted(os.listdir(raw)))
    )
    # Each file is in place before the next request, not at the end of the run.
    assert seen == [_raw_names(P1), _raw_names(P1, P2)]
    assert sorted(os.listdir(raw)) == _raw_names(P1, P2, P3)  # and no temporary file is left
    for page, reply in zip(SMALL_CORPUS, replies, strict=True):
        assert json.loads((raw / raw_file_name(page)).read_text(encoding="utf-8")) == {
            "source_id": page.source_id,
            "path": page.path,
            "fetched_from": base + page.path,
            "fetched_at": reply.fetched_at,
            "reply": page.reply,
        }


def test_52_after_a_failure_the_replies_that_arrived_are_kept(
    look_alike: LookAlike, tmp_path: Path
) -> None:
    raw = tmp_path / "build" / "corpus-raw"
    api, base = look_alike({**answers_for(SMALL_CORPUS), P2.path: Answer(status=503)})
    with pytest.raises(FetchError):
        fetch_all(SOURCES, api_base=base, raw_dir=raw, sleep=_no_pause)
    assert api.paths() == PATHS
    assert sorted(os.listdir(raw)) == _raw_names(P1, P3)


def test_52_a_reply_that_cannot_be_kept_fails_its_page_and_the_round_goes_on(
    look_alike: LookAlike, tmp_path: Path
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    raw.chmod(0o555)
    api, base = look_alike(answers_for(SMALL_CORPUS))
    try:
        with pytest.raises(FetchError) as caught:
            fetch_all(SOURCES, api_base=base, raw_dir=raw, sleep=_no_pause)
    finally:
        raw.chmod(0o755)
    assert api.paths() == PATHS
    reason = "the reply could not be kept in the raw folder"
    assert caught.value.failures == tuple(
        PageFailure(page.source_id, page.path, reason) for page in SMALL_CORPUS
    )
    assert os.listdir(raw) == []


def test_52_a_raw_folder_that_cannot_be_made_stops_the_run_before_any_request(
    look_alike: LookAlike, tmp_path: Path
) -> None:
    raw = tmp_path / "a-file"
    raw.write_text("made up\n", encoding="utf-8")
    api, base = look_alike(answers_for(SMALL_CORPUS))
    with pytest.raises(FetchError) as caught:
        fetch_all(SOURCES, api_base=base, raw_dir=raw, sleep=_no_pause)
    assert api.calls == []
    assert caught.value.failures == ()
    assert str(caught.value) == f"the folder for the raw replies cannot be made: {raw}"


# --- test 53: a new run with the same raw_dir requests only the missing pages --------------------


def test_53_a_new_run_with_the_same_raw_dir_requests_only_the_pages_without_a_raw_file(
    look_alike: LookAlike, tmp_path: Path
) -> None:
    raw = tmp_path / "build" / "corpus-raw"
    api, base = look_alike({**answers_for(SMALL_CORPUS), P2.path: Answer(status=503)})
    with pytest.raises(FetchError):
        fetch_all(SOURCES, api_base=base, raw_dir=raw, sleep=_no_pause)
    kept_at = {
        name: json.loads((raw / name).read_text(encoding="utf-8"))["fetched_at"]
        for name in _raw_names(P1, P3)
    }
    _age(raw)
    before = _tree(raw)

    # The owner's decision, never the code's: a new run with the same folder.
    api.answers[P2.path] = P2.reply
    api.calls.clear()
    pauses: list[float] = []
    replies = fetch_all(SOURCES, api_base=base, raw_dir=raw, sleep=pauses.append)
    assert api.paths() == [P2.path]
    assert pauses == []  # one request, so no pause

    # Every page has its file now: a further run makes no request at all.
    api.calls.clear()
    again = fetch_all(SOURCES, api_base=base, raw_dir=raw, sleep=pauses.append)
    assert api.calls == []
    assert pauses == []

    assert [reply.source_id for reply in replies] == ["p01", "p02", "p03"]
    assert [reply.reply for reply in replies] == [page.reply for page in SMALL_CORPUS]
    assert replies[0].fetched_at == kept_at[raw_file_name(P1)]
    assert replies[2].fetched_at == kept_at[raw_file_name(P3)]
    assert again == replies
    after = _tree(raw)
    assert {name: after[name] for name in before} == before  # the kept files are as they were
    assert sorted(after) == _raw_names(P1, P2, P3)


def test_53_a_kept_file_that_breaks_a_rule_stops_the_run_before_any_request(
    look_alike: LookAlike, tmp_path: Path
) -> None:
    raw = tmp_path / "raw"
    write_raw(raw, [P3])
    file = raw / raw_file_name(P3)
    data = json.loads(file.read_text(encoding="utf-8"))
    data["path"] = P1.path
    file.write_text(json.dumps(data), encoding="utf-8")
    api, base = look_alike(answers_for(SMALL_CORPUS))
    with pytest.raises(FetchError) as caught:
        fetch_all(SOURCES, api_base=base, raw_dir=raw, sleep=_no_pause)
    assert api.calls == []
    assert caught.value.failures == ()
    assert str(caught.value) == f"p03 {file}: path is not the page's path"


# --- test 54: load_raw ----------------------------------------------------------------------------


def test_54_load_raw_returns_the_kept_replies_in_page_order(tmp_path: Path) -> None:
    write_raw(tmp_path, list(reversed(SMALL_CORPUS)), api_base="http://127.0.0.1:9/made-up")
    replies = load_raw(tmp_path, SOURCES)
    assert [
        (reply.source_id, reply.path, reply.fetched_from, reply.fetched_at) for reply in replies
    ] == [
        (
            page.source_id,
            page.path,
            "http://127.0.0.1:9/made-up" + page.path,
            "2026-12-01T09:30:00Z",
        )
        for page in SMALL_CORPUS
    ]
    assert [reply.reply for reply in replies] == [page.reply for page in SMALL_CORPUS]


def _set(key: str, value: object) -> Callable[[Path], None]:
    def change(file: Path) -> None:
        data = json.loads(file.read_text(encoding="utf-8"))
        data[key] = value
        file.write_text(json.dumps(data), encoding="utf-8")

    return change


def _set_in_reply(key: str, value: object) -> Callable[[Path], None]:
    def change(file: Path) -> None:
        data = json.loads(file.read_text(encoding="utf-8"))
        data["reply"][key] = value
        file.write_text(json.dumps(data), encoding="utf-8")

    return change


def _write(text: str) -> Callable[[Path], None]:
    return lambda file: file.write_text(text, encoding="utf-8")


def _add_key(file: Path) -> None:
    data = json.loads(file.read_text(encoding="utf-8"))
    data["made_up"] = WORD
    file.write_text(json.dumps(data), encoding="utf-8")


KEYS_RULE = (
    "the file is not an object with the keys source_id, path, fetched_from, fetched_at and reply"
)
TIME_RULE = "fetched_at is not a UTC time of the form YYYY-MM-DDTHH:MM:SSZ"
# Each case breaks the raw file of p02 in one way; the first three are the plan's.
RAW_CASES: dict[str, tuple[Callable[[Path], None], str]] = {
    "a missing file": (lambda file: file.unlink(), "the file is missing"),
    "a file whose path is not the source's": (
        _set("path", f"/{WORD}"),
        "path is not the page's path",
    ),
    "a reply whose base_path is not the path": (
        _set_in_reply("base_path", f"/{WORD}"),
        "base_path is not the path of the page",
    ),
    "a file that is not JSON": (_write(f'{{"{WORD}"'), "the file is not JSON in UTF-8"),
    "a file that is not UTF-8": (
        lambda file: file.write_bytes(b'{"made_up": "\xff"}'),
        "the file is not JSON in UTF-8",
    ),
    "a file that is not an object": (_write(json.dumps([WORD])), KEYS_RULE),
    "a file with a further key": (_add_key, KEYS_RULE),
    "a file of another source": (_set("source_id", "p09"), "source_id is not the page's source id"),
    "a fetched_from that does not end with the path": (
        _set("fetched_from", f"http://127.0.0.1:9/{WORD}"),
        "fetched_from is not an address that ends with the page's path",
    ),
    "a fetched_from that is not an address": (
        _set("fetched_from", f"{WORD} {P2.path}"),
        "fetched_from is not an address that ends with the page's path",
    ),
    "a fetched_at that is not a UTC time": (_set("fetched_at", f"2026-12-01 {WORD}"), TIME_RULE),
    "a fetched_at with an offset": (_set("fetched_at", "2026-12-01T09:30:00+01:00"), TIME_RULE),
    "a fetched_at that names no real moment": (
        _set("fetched_at", "2026-02-30T09:30:00Z"),
        TIME_RULE,
    ),
    "a reply that is not an object": (_set("reply", [WORD]), "the reply is not a JSON object"),
    "a reply in another locale": (_set_in_reply("locale", WORD), "locale is not en"),
}


@pytest.mark.parametrize("case", list(RAW_CASES))
def test_54_load_raw_refuses_a_raw_file_that_breaks_a_rule(tmp_path: Path, case: str) -> None:
    change, rule = RAW_CASES[case]
    write_raw(tmp_path, SMALL_CORPUS)
    file = tmp_path / raw_file_name(P2)
    change(file)
    with pytest.raises(FetchError) as caught:
        load_raw(tmp_path, SOURCES)
    assert caught.value.failures == ()
    assert str(caught.value) == f"p02 {file}: {rule}"
    assert WORD not in str(caught.value)


def test_54_load_raw_without_its_folder(tmp_path: Path) -> None:
    with pytest.raises(FetchError) as caught:
        load_raw(tmp_path / "missing", SOURCES)
    assert caught.value.failures == ()
    assert str(caught.value) == f"there is no folder of raw replies at {tmp_path / 'missing'}"


# --- test 55: the constants, read when fetch_all is called ---------------------------------------


def test_55_the_constants() -> None:
    # The values as imported, before the autouse fixture replaced CONTENT_API for the test.
    assert CONTENT_API == "https://www.gov.uk/api/content"
    assert PAUSE_S == 1.0
    assert TIMEOUT_S == 20.0
    assert MAX_REPLY_BYTES == 5 * 1024 * 1024
    assert fetch.USER_AGENT == f"govrag/{govrag.__version__}"


def test_55_fetch_all_reads_content_api_pause_s_and_timeout_s_when_it_is_called(
    look_alike: LookAlike, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api, base = look_alike({P1.path: P1.reply, P2.path: Answer(reply=P2.reply, delay_s=1.5)})
    monkeypatch.setattr(fetch, "CONTENT_API", base)
    monkeypatch.setattr(fetch, "TIMEOUT_S", 0.5)
    monkeypatch.setattr(fetch, "PAUSE_S", 0.25)
    pauses: list[float] = []
    with pytest.raises(FetchError) as caught:
        fetch_all([P1.source, P2.source], raw_dir=tmp_path, sleep=pauses.append)
    assert api.paths() == [P1.path, P2.path]
    assert pauses == [0.25]
    assert caught.value.failures == (PageFailure("p02", P2.path, "ReadTimeout"),)
    kept = json.loads((tmp_path / raw_file_name(P1)).read_text(encoding="utf-8"))
    assert kept["fetched_from"] == base + P1.path


# --- test 56: the client --------------------------------------------------------------------------

REQUEST_HELPERS = {"get", "post", "put", "patch", "delete", "head", "options", "request", "stream"}


def client_rule_problems(source: str) -> list[str]:
    """The ways ``source`` could reach the network other than through a client that reads nothing
    from the environment and follows no redirect."""
    problems: list[str] = []
    clients = 0
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "httpx":
            problems.append("imports names from httpx")
        if isinstance(node, ast.Import) and any(
            alias.name.split(".")[0] == "httpx" and (alias.asname or alias.name) != "httpx"
            for alias in node.names
        ):
            problems.append("imports httpx under another name")
        if not isinstance(node, ast.Call):
            continue
        if any(keyword.arg == "http_client" for keyword in node.keywords):
            problems.append("passes http_client")
        func = node.func
        if not (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "httpx"
        ):
            continue
        if func.attr in REQUEST_HELPERS or func.attr == "AsyncClient":
            problems.append(f"calls httpx.{func.attr}")
        if func.attr == "Client":
            clients += 1
            keywords = {keyword.arg: keyword.value for keyword in node.keywords}
            for name in ("trust_env", "follow_redirects"):
                value = keywords.get(name)
                if not (isinstance(value, ast.Constant) and value.value is False):
                    problems.append(f"builds a client without {name}=False")
    if clients == 0:
        problems.append("builds no client")
    return problems


def test_56_fetch_py_builds_its_client_without_the_environment_and_without_redirects() -> None:
    assert client_rule_problems(FETCH_PY.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    ("source", "problem"),
    [
        ("import httpx\nhttpx.get(url)\n", "calls httpx.get"),
        ("import httpx\nhttpx.stream('GET', url)\n", "calls httpx.stream"),
        ("import httpx\nhttpx.Client()\n", "builds a client without trust_env=False"),
        (
            "import httpx\nhttpx.Client(trust_env=False)\n",
            "builds a client without follow_redirects=False",
        ),
        (
            "import httpx\nhttpx.Client(trust_env=False, follow_redirects=True)\n",
            "builds a client without follow_redirects=False",
        ),
        ("from httpx import Client\n", "imports names from httpx"),
        ("import httpx as h\n", "imports httpx under another name"),
        ("x(http_client=c)\n", "passes http_client"),
        ("import json\n", "builds no client"),
    ],
)
def test_56_the_rule_can_fail(source: str, problem: str) -> None:
    assert problem in client_rule_problems(source)


def test_56_a_new_client_for_each_request_closed_after_it(
    look_alike: LookAlike, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[tuple[dict[str, Any], httpx.Client]] = []

    class Recording(httpx.Client):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            made.append((kwargs, self))

    _api, base = look_alike(answers_for(SMALL_CORPUS))
    monkeypatch.setattr(httpx, "Client", Recording)
    fetch_all(SOURCES, api_base=base, sleep=_no_pause)
    assert len(made) == 3
    for kwargs, client in made:
        assert kwargs["trust_env"] is False
        assert kwargs["follow_redirects"] is False
        assert client.is_closed
