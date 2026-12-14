"""``govrag corpus fetch`` and ``govrag corpus verify`` (plan 04-02, Task 3; D4-03, D4-05, D4-17,
D4-36).

Tests 57 to 70, default suite. A command that only reads files runs as a subprocess, as the owner
runs it: ``corpus verify`` and ``corpus fetch --from-raw``. Every run of ``corpus fetch`` without
``--from-raw`` happens in the test process, through ``govrag.cli.main``, where the network fence
holds and ``CONTENT_API`` is replaced: by the look-alike of tests/corpus_helpers.py, or else by a
closed port on 127.0.0.1, which an autouse fixture sets. Test 69 holds that rule on the sources of
the test files.

The autouse fixture also moves each test into its own ``tmp_path`` and sets ``GOVRAG_CORPUS_DIR``
there, so neither a subprocess nor ``main`` can write into ``data/corpus``.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from corpus_helpers import (
    RAW_API_BASE,
    SMALL_CORPUS,
    Answer,
    ContentApi,
    FixturePage,
    answers_for,
    body_reply,
    content_api_app,
    guide_reply,
    raw_file_name,
    start_page_reply,
    write_corpus,
    write_raw,
    write_sources,
)
from govrag.cli import build_parser, main
from govrag.corpus.pages import page_from_reply
from govrag.corpus.snapshot import load_snapshot, verify_snapshot
from govrag.net import serve_in_thread

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
P1, P2, P3 = SMALL_CORPUS
PATHS = [P1.path, P2.path, P3.path]
F2 = "pages/02-made-up-table-page.md"
WORD = "numbatword"
HASH = re.compile(r"corpus hash: [0-9a-f]{64}")
OLD_NS = 1_000_000_000_000_000_000  # a time in 2001, in nanoseconds


@pytest.fixture(autouse=True)
def _a_folder_of_its_own_and_no_way_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, free_port
) -> None:
    """The test runs in ``tmp_path``; ``CONTENT_API`` is a closed port on 127.0.0.1 (T-04-13)."""
    from govrag.corpus import fetch

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", str(tmp_path / "no-corpus-here"))
    monkeypatch.setattr(fetch, "CONTENT_API", f"http://127.0.0.1:{free_port()}/api/content")
    monkeypatch.setattr(fetch, "PAUSE_S", 0)


@contextmanager
def _serving(answers: dict[str, Any]) -> Iterator[tuple[ContentApi, str]]:
    """The look-alike on 127.0.0.1, and its address, which replaces ``CONTENT_API``."""
    api = content_api_app(answers)
    with serve_in_thread(api.app) as url:
        yield api, f"{url}/api/content"


def _env(base_env: dict[str, str], corpus: Path, **extra: str) -> dict[str, str]:
    return {**base_env, "GOVRAG_CORPUS_DIR": str(corpus), **extra}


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


def _written(page: FixturePage) -> str:
    """The line of a written page: its lines, and its words counted as D1 counts them."""
    text = page_from_reply(page.reply, path=page.path)
    words = sum(len(line.split()) for line in text.lines)
    return (
        f"{page.source_id} {page.source.file_name}: written, {len(text.lines)} lines, {words} words"
    )


def _unchanged(page: FixturePage) -> str:
    return f"{page.source_id} {page.source.file_name}: unchanged"


def _pages_with_the_word() -> tuple[FixturePage, ...]:
    """The paths and shapes of SMALL_CORPUS, with the made-up word in every title and block."""
    return (
        FixturePage.of(
            1,
            guide_reply(
                P1.path,
                f"Made-up {WORD} guide",
                [
                    (
                        "made-up-overview",
                        f"Made-up {WORD} overview",
                        f"<p>Made-up {WORD} one.</p><h2>{WORD} heading</h2><p>{WORD} two.</p>",
                    ),
                    ("made-up-details", f"Made-up {WORD} details", f"<p>{WORD} three.</p>"),
                ],
            ),
        ),
        FixturePage.of(
            2,
            body_reply(
                P2.path,
                f"Made-up {WORD} table page",
                f"<p>{WORD} four.</p><table><tr><td>{WORD}</td><td>{WORD} five</td></tr></table>",
            ),
        ),
        FixturePage.of(
            3,
            start_page_reply(
                P3.path,
                f"Made-up {WORD} start page",
                f"<p>{WORD} six.</p>",
                f"<p>{WORD} seven.</p>",
                f"<p>{WORD} eight.</p>",
            ),
        ),
    )


def _subparser(parser: argparse.ArgumentParser, *names: str) -> argparse.ArgumentParser:
    for name in names:
        (action,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        parser = action.choices[name]
    return parser


# --- tests 57 to 59: govrag corpus verify ---------------------------------------------------------


def test_57_verify_prints_four_lines_and_exits_with_0(run_govrag, base_env, tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    snapshot = write_corpus(corpus)
    result = run_govrag(["corpus", "verify"], env=_env(base_env, corpus))
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout.splitlines() == [
        f"snapshot: 3 pages in {corpus}",
        "checked: 3 files against their SHA-256, 1 guide against its parts",
        f"corpus hash: {snapshot.corpus_hash}",
        "corpus verify passed",
    ]
    assert HASH.fullmatch(result.stdout.splitlines()[2])


def test_58_an_edited_page_file_fails_with_one_problem_line(
    run_govrag, base_env, tmp_path: Path
) -> None:
    corpus = tmp_path / "corpus"
    write_corpus(corpus)
    page = corpus / F2
    page.write_text(page.read_text(encoding="utf-8") + "made up\n", encoding="utf-8")
    result = run_govrag(["corpus", "verify"], env=_env(base_env, corpus))
    assert result.returncode == 1
    assert result.stdout == f"snapshot: 3 pages in {corpus}\n"
    assert result.stderr.splitlines() == [
        f"problem: {F2}: the SHA-256 of the file does not match its manifest entry",
        f"error: the snapshot in {corpus} failed verification with 1 problem",
    ]


def test_59_a_folder_without_sources_json(run_govrag, base_env, tmp_path: Path) -> None:
    corpus = tmp_path / "empty"
    corpus.mkdir()
    result = run_govrag(["corpus", "verify"], env=_env(base_env, corpus))
    assert result.returncode == 1
    assert result.stdout == ""
    (line,) = result.stderr.splitlines()
    assert line.startswith("error: no corpus sources in")


# --- tests 60 to 63: govrag corpus fetch --from-raw -----------------------------------------------


def test_60_from_raw_makes_no_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Runs before the subprocesses of tests 60 to 62, which are outside the network fence.
    from govrag.corpus import fetch

    def no_request(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("--from-raw went to the network")

    monkeypatch.setattr(fetch, "fetch_all", no_request)
    monkeypatch.setattr(httpx, "Client", no_request)
    corpus, raw = tmp_path / "corpus", tmp_path / "raw"
    write_sources(corpus, SMALL_CORPUS)
    write_raw(raw, SMALL_CORPUS)
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", str(corpus))
    assert main(["corpus", "fetch", "--from-raw", str(raw), "--shapes"]) == 0
    assert main(["corpus", "fetch", "--from-raw", str(raw)]) == 0
    assert verify_snapshot(corpus) == []
    capsys.readouterr()


def test_60_fetch_from_raw_writes_the_snapshot_with_the_dates_of_the_raw_files(
    run_govrag, base_env, tmp_path: Path
) -> None:
    corpus, raw = tmp_path / "corpus", tmp_path / "raw"
    write_sources(corpus, SMALL_CORPUS)
    write_raw(raw, SMALL_CORPUS)  # fetched at 2026-12-01T09:30:00Z
    result = run_govrag(["corpus", "fetch", "--from-raw", str(raw)], env=_env(base_env, corpus))
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    snapshot = load_snapshot(corpus)
    assert result.stdout.splitlines() == [
        *(_written(page) for page in SMALL_CORPUS),
        "snapshot: 3 pages, 3 written, 0 unchanged, 0 removed",
        f"corpus hash: {snapshot.corpus_hash}",
    ]
    assert verify_snapshot(corpus) == []
    for entry, page in zip(snapshot.entries, SMALL_CORPUS, strict=True):
        # The day of the raw file, not the day of the conversion; the address the reply came from.
        assert entry.date_fetched == "2026-12-01"
        assert entry.fetched_from == RAW_API_BASE + page.path


def test_61_the_same_conversion_again_rewrites_no_file(
    run_govrag, base_env, tmp_path: Path
) -> None:
    corpus, raw = tmp_path / "corpus", tmp_path / "raw"
    write_sources(corpus, SMALL_CORPUS)
    write_raw(raw, SMALL_CORPUS)
    command = ["corpus", "fetch", "--from-raw", str(raw)]
    first = run_govrag(command, env=_env(base_env, corpus))
    assert first.returncode == 0, first.stderr
    _age(corpus)
    before = _tree(corpus)
    again = run_govrag(command, env=_env(base_env, corpus))
    assert again.returncode == 0, again.stderr
    assert again.stderr == ""
    assert again.stdout.splitlines() == [
        *(_unchanged(page) for page in SMALL_CORPUS),
        "snapshot: 3 pages, all unchanged; no file was rewritten",
        first.stdout.splitlines()[-1],
    ]
    assert _tree(corpus) == before


def test_61_a_source_taken_out_of_the_list_is_named_as_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus, raw = tmp_path / "corpus", tmp_path / "raw"
    write_corpus(corpus)
    write_sources(corpus, (P1, P2))
    write_raw(raw, (P1, P2))
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", str(corpus))
    assert main(["corpus", "fetch", "--from-raw", str(raw)]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert out.splitlines()[:-1] == [
        _unchanged(P1),
        _unchanged(P2),
        "p03: removed",
        "snapshot: 2 pages, 0 written, 2 unchanged, 1 removed",
    ]
    assert verify_snapshot(corpus) == []


def test_61_a_rewritten_readme_is_not_reported_as_no_file_rewritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus, raw = tmp_path / "corpus", tmp_path / "raw"
    write_sources(corpus, SMALL_CORPUS)
    write_raw(raw, SMALL_CORPUS)
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", str(corpus))
    assert main(["corpus", "fetch", "--from-raw", str(raw)]) == 0
    (corpus / "README.md").write_text("made up\n", encoding="utf-8")
    capsys.readouterr()
    assert main(["corpus", "fetch", "--from-raw", str(raw)]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    # Every page is unchanged, but a file was rewritten, so the summary says no more than that.
    assert out.splitlines()[:-1] == [
        *(_unchanged(page) for page in SMALL_CORPUS),
        "snapshot: 3 pages, 0 written, 3 unchanged, 0 removed",
    ]
    assert verify_snapshot(corpus) == []


def test_60_a_problem_found_after_the_write_fails_the_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus, raw = tmp_path / "corpus", tmp_path / "raw"
    write_sources(corpus, SMALL_CORPUS)
    write_raw(raw, SMALL_CORPUS)
    (corpus / "pages").mkdir()
    (corpus / "pages" / "made-up.txt").write_text("made up\n", encoding="utf-8")
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", str(corpus))
    assert main(["corpus", "fetch", "--from-raw", str(raw)]) == 1
    out, err = capsys.readouterr()
    assert HASH.fullmatch(out.splitlines()[-1])
    assert err.splitlines() == [
        "problem: pages/made-up.txt: a file that the manifest does not list",
        f"error: the snapshot in {corpus} failed verification with 1 problem",
    ]


def test_62_shapes_prints_one_line_per_page_and_writes_no_file(
    run_govrag, base_env, tmp_path: Path
) -> None:
    corpus, raw = tmp_path / "corpus", tmp_path / "raw"
    pages = _pages_with_the_word()
    write_sources(corpus, pages)
    write_raw(raw, pages)
    before = _tree(tmp_path)
    result = run_govrag(
        ["corpus", "fetch", "--from-raw", str(raw), "--shapes"], env=_env(base_env, corpus)
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout.splitlines() == [
        f"p01 {P1.path}: schema guide, document type guide, details keys: parts",
        f"p02 {P2.path}: schema answer, document type answer, details keys: body",
        f"p03 {P3.path}: schema transaction, document type transaction, details keys: "
        "introductory_paragraph, more_information, other_ways_to_apply",
    ]
    assert WORD not in result.stdout + result.stderr
    assert _tree(tmp_path) == before


def test_63_a_raw_reply_of_an_unknown_shape_is_named_and_nothing_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus, raw = tmp_path / "corpus", tmp_path / "raw"
    odd = P2.reply
    odd["details"]["extra_notes"] = f"<p>{WORD}</p>"
    pages = (P1, P2.with_reply(odd), P3)
    write_sources(corpus, pages)
    write_raw(raw, pages)
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", str(corpus))
    assert main(["corpus", "fetch", "--from-raw", str(raw)]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.splitlines() == [
        f"error: p02 {P2.path} (schema answer, document type answer): details holds markup under "
        "keys that no rule converts: extra_notes"
    ]
    assert WORD not in err
    assert sorted(os.listdir(corpus)) == ["sources.json"]


# --- test 64: the network path, in the test process -----------------------------------------------


def test_64_the_network_path_writes_the_snapshot_and_the_raw_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from govrag.corpus import fetch

    corpus, raw = tmp_path / "corpus", tmp_path / "build" / "corpus-raw"
    write_sources(corpus, SMALL_CORPUS)
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", str(corpus))
    with _serving(answers_for(SMALL_CORPUS)) as (api, base):
        monkeypatch.setattr(fetch, "CONTENT_API", base)
        monkeypatch.setattr(fetch, "PAUSE_S", 0)
        code = main(["corpus", "fetch", "--keep-raw", str(raw)])
    out, err = capsys.readouterr()
    assert code == 0, err
    assert err == ""
    assert api.paths() == PATHS
    assert sorted(os.listdir(raw)) == sorted(raw_file_name(page) for page in SMALL_CORPUS)
    assert verify_snapshot(corpus) == []
    snapshot = load_snapshot(corpus)
    assert out.splitlines() == [
        *(_written(page) for page in SMALL_CORPUS),
        "snapshot: 3 pages, 3 written, 0 unchanged, 0 removed",
        f"corpus hash: {snapshot.corpus_hash}",
    ]
    for entry, page in zip(snapshot.entries, SMALL_CORPUS, strict=True):
        kept = json.loads((raw / raw_file_name(page)).read_text(encoding="utf-8"))
        assert entry.fetched_from == base + page.path == kept["fetched_from"]
        assert entry.date_fetched == kept["fetched_at"][:10]


# --- tests 65, 66 and 68: the command line --------------------------------------------------------


def test_65_fetch_help_shows_the_three_options_and_none_takes_an_address(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["corpus", "fetch", "--help"])
    assert caught.value.code == 0
    out = capsys.readouterr().out
    for option in ("--keep-raw DIR", "--from-raw DIR", "--shapes"):
        assert option in out
    assert "://" not in out
    fetch_parser = _subparser(build_parser(), "corpus", "fetch")
    # The address of the Content API is a constant: no option and no argument changes it.
    assert set(fetch_parser._option_string_actions) == {
        "-h",
        "--help",
        "--keep-raw",
        "--from-raw",
        "--shapes",
    }
    assert [action.dest for action in fetch_parser._actions if not action.option_strings] == []


def test_66_from_raw_together_with_keep_raw_is_refused_by_the_parser(
    run_govrag, base_env, tmp_path: Path
) -> None:
    command = [
        "corpus",
        "fetch",
        "--from-raw",
        str(tmp_path / "a"),
        "--keep-raw",
        str(tmp_path / "b"),
    ]
    result = run_govrag(command, env=_env(base_env, tmp_path / "corpus"))
    assert result.returncode == 2
    assert result.stdout == ""
    assert "argument --keep-raw: not allowed with argument --from-raw" in result.stderr
    assert sorted(os.listdir(tmp_path)) == []


@pytest.mark.parametrize("extra", [[], ["--keep-raw", "raw"]])
def test_66_shapes_without_from_raw_is_refused_by_the_parser(
    extra: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["corpus", "fetch", "--shapes", *extra])
    assert caught.value.code == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.splitlines()[-1] == (
        "govrag corpus fetch: error: --shapes needs --from-raw: it reads the kept replies and "
        "makes no request"
    )
    assert sorted(os.listdir(tmp_path)) == []


def test_68_corpus_help_lists_fetch_and_verify_and_corpus_alone_exits_with_2(
    run_govrag, base_env
) -> None:
    shown = run_govrag(["corpus", "--help"], env=base_env)
    assert shown.returncode == 0
    assert re.search(r"^\s+fetch\s", shown.stdout, flags=re.MULTILINE)
    assert re.search(r"^\s+verify\s", shown.stdout, flags=re.MULTILINE)
    alone = run_govrag(["corpus"], env=base_env)
    assert alone.returncode == 2
    assert alone.stdout == ""
    assert "the following arguments are required: <action>" in alone.stderr


# --- test 67: telemetry ---------------------------------------------------------------------------


def test_67_verify_sends_its_command_span_and_one_verified_event(
    run_govrag, base_env, tmp_path: Path, otlp_recorder
) -> None:
    corpus = tmp_path / "corpus"
    write_corpus(corpus, _pages_with_the_word())
    env = _env(base_env, corpus, GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=otlp_recorder.url)
    result = run_govrag(["corpus", "verify"], env=env)
    assert result.returncode == 0, result.stderr
    (span,) = otlp_recorder.spans()
    assert (span["service"], span["name"], span["command"]) == (
        "govrag-cli",
        "command",
        "corpus.verify",
    )
    records = otlp_recorder.log_records()
    assert [
        (r["body"], r["count"], r["outcome"]) for r in records if r["body"] != "command.finished"
    ] == [("corpus.verified", 3, "ok")]
    assert [(r["command"], r["outcome"]) for r in records if r["body"] == "command.finished"] == [
        ("corpus.verify", "ok")
    ]
    assert WORD.encode() not in otlp_recorder.raw()


def test_67_fetch_from_raw_sends_one_page_event_per_page(
    run_govrag, base_env, tmp_path: Path, otlp_recorder
) -> None:
    corpus, raw = tmp_path / "corpus", tmp_path / "raw"
    pages = _pages_with_the_word()
    write_sources(corpus, pages)
    write_raw(raw, pages)
    env = _env(base_env, corpus, GOVRAG_TELEMETRY="on", GOVRAG_OTEL_ENDPOINT=otlp_recorder.url)
    result = run_govrag(["corpus", "fetch", "--from-raw", str(raw)], env=env)
    assert result.returncode == 0, result.stderr
    (span,) = otlp_recorder.spans()
    assert (span["name"], span["command"]) == ("command", "corpus.fetch")
    events = [
        (r["source_id"], r["outcome"], r["count"])
        for r in otlp_recorder.log_records()
        if r["body"] == "corpus.page"
    ]
    lines = [len(page_from_reply(page.reply, path=page.path).lines) for page in pages]
    assert events == [
        ("p01", "written", lines[0]),
        ("p02", "written", lines[1]),
        ("p03", "written", lines[2]),
    ]
    assert WORD.encode() not in otlp_recorder.raw()


@pytest.mark.parametrize(("failing", "count"), [(False, 3), (True, 2)])
def test_67_the_requests_span_carries_the_number_of_replies(
    failing: bool,
    count: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    otel_memory,
) -> None:
    from govrag import telemetry
    from govrag.corpus import fetch

    corpus = tmp_path / "corpus"
    write_sources(corpus, SMALL_CORPUS)
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", str(corpus))
    monkeypatch.setattr(telemetry, "start", lambda *_args, **_kwargs: otel_memory.telemetry)
    answers = answers_for(SMALL_CORPUS)
    if failing:
        answers[P2.path] = Answer(status=503)
    with _serving(answers) as (_api, base):
        monkeypatch.setattr(fetch, "CONTENT_API", base)
        code = main(["corpus", "fetch"])
    capsys.readouterr()
    assert code == (1 if failing else 0)
    spans = {span.name: span for span in otel_memory.spans.get_finished_spans()}
    assert set(spans) == {"command", "corpus.requests"}
    requests = spans["corpus.requests"]
    assert requests.attributes["count"] == count
    assert requests.parent.span_id == spans["command"].context.span_id
    assert requests.attributes.get("error_type") == ("FetchError" if failing else None)


# --- test 69: no subprocess starts corpus fetch without --from-raw --------------------------------


def _call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _strings(nodes: list[ast.AST]) -> set[str]:
    return {
        node.value
        for root in nodes
        for node in ast.walk(root)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def subprocess_fetch_problems(source: str) -> list[str]:
    """Each place in ``source`` that may start ``corpus fetch`` outside the test process without
    ``--from-raw``.

    Two rules: a call of ``run_govrag`` that holds ``"fetch"`` holds ``"--from-raw"`` (the plan's);
    and a list or tuple that holds ``"corpus"`` and ``"fetch"`` without ``"--from-raw"`` stands only
    as the first argument of ``main(...)``, which runs in the test process, behind the fence.
    """
    tree = ast.parse(source)
    in_main = {
        id(node.args[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _call_name(node.func) == "main" and node.args
    }
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node.func) == "run_govrag":
            words = _strings([*node.args, *(keyword.value for keyword in node.keywords)])
            if "fetch" in words and "--from-raw" not in words:
                problems.append(f"line {node.lineno}: run_govrag runs fetch without --from-raw")
        if isinstance(node, ast.List | ast.Tuple) and id(node) not in in_main:
            words = _strings(list(node.elts))
            if {"corpus", "fetch"} <= words and "--from-raw" not in words:
                problems.append(f"line {node.lineno}: corpus fetch without --from-raw outside main")
    return problems


def test_69_no_test_file_starts_corpus_fetch_as_a_subprocess_without_from_raw() -> None:
    files = sorted(TESTS.rglob("*.py"))
    assert Path(__file__).resolve() in files
    found = {
        str(path.relative_to(ROOT)): problems
        for path in files
        if (problems := subprocess_fetch_problems(path.read_text(encoding="utf-8")))
    }
    assert found == {}


@pytest.mark.parametrize(
    "source",
    [
        'run_govrag(["corpus", "fetch"])\n',
        'run_govrag(["corpus", "fetch", "--keep-raw", raw], env=env)\n',
        'run_govrag(args + ["fetch"])\n',
        'command = ["corpus", "fetch"]\nrun_govrag(command)\n',
        'subprocess.run([str(govrag_bin), "corpus", "fetch"])\n',
        'serving(govrag_bin, ("corpus", "fetch", "--shapes"), env, port)\n',
    ],
)
def test_69_the_rule_finds_a_subprocess_fetch(source: str) -> None:
    assert subprocess_fetch_problems(source) != []


@pytest.mark.parametrize(
    "source",
    [
        'run_govrag(["corpus", "fetch", "--from-raw", raw])\n',
        'run_govrag(["corpus", "fetch", "--from-raw", raw, "--shapes"], env=env)\n',
        'main(["corpus", "fetch", "--keep-raw", raw])\n',
        'cli.main(["corpus", "fetch", "--help"])\n',
        'run_govrag(["corpus", "verify"])\n',
        'text = "corpus fetch"\n',
    ],
)
def test_69_the_rule_lets_these_through(source: str) -> None:
    assert subprocess_fetch_problems(source) == []


# --- test 70: no second round (D4-36) -------------------------------------------------------------


def test_70_no_second_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from govrag.corpus import fetch

    corpus, raw = tmp_path / "corpus", tmp_path / "build" / "corpus-raw"
    pages = _pages_with_the_word()
    write_sources(corpus, pages)
    monkeypatch.setenv("GOVRAG_CORPUS_DIR", str(corpus))
    answers = answers_for(pages)
    answers[P2.path] = Answer(reply=pages[1].reply, delay_s=1.5)
    with _serving(answers) as (api, base):
        monkeypatch.setattr(fetch, "CONTENT_API", base)
        monkeypatch.setattr(fetch, "PAUSE_S", 0)
        monkeypatch.setattr(fetch, "TIMEOUT_S", 0.5)
        code = main(["corpus", "fetch", "--keep-raw", str(raw)])
    out, err = capsys.readouterr()
    assert code == 1
    # One request for each page, three in all: the page that timed out was not requested again,
    # and the page after it was still requested.
    assert api.paths() == PATHS
    lines = err.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("failed: p02 ")
    assert lines[0] == f"failed: p02 {P2.path}: ReadTimeout"
    assert lines[1] == (
        f"error: the fetch failed for 1 of 3 pages: p02; the replies that arrived are kept in {raw}"
    )
    assert out == ""
    assert sorted(os.listdir(raw)) == sorted(raw_file_name(page) for page in (P1, P3))
    assert sorted(os.listdir(corpus)) == ["sources.json"]
    assert WORD not in out + err
