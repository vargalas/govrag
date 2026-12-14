"""``govrag rag search`` on a throwaway schema (plan 04-08, Task 2; D4-16, D4-17, D4-22).

Tests 22 to 29 are marked ``docker``, one test each, and test 29 has a second one for a search that
fails (rulings 186 and 188). Each migrates a throwaway schema, which is
dropped afterwards (D4-13), ingests the small corpus with the test embedder on 127.0.0.1, and runs
the command as a subprocess with ``embedder_env``; no paid model is called:
    dotenvx run -q -f .env -- uv run pytest -m docker tests/services/test_rag_command_db.py

``embedder_env`` pins ``GOVRAG_RAG_MIN_SIMILARITY=0`` (plan 04-06), so these tests do not depend on
the default floor, which plan 04-09 sets from the live measurement. A question is the embedding
text of a chunk of the small corpus, which the bag-of-words test embedder ranks first with the
similarity 1; the outside question is made of words that no page holds. The expected passage
lines are built from the corpus plan, as the context section of plan 04-08 gives them.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from embedding_helpers import TEST_MODEL, EmbedderServer
from govrag.corpus.snapshot import load_snapshot
from govrag.ingestion.chunking import ChunkingRule
from govrag.ingestion.plan import CorpusPlan, PlannedChunk, build_corpus_plan
from secret_env import SecretEnv

pytestmark = [pytest.mark.docker, pytest.mark.usefixtures("services_up")]

ROOT = Path(__file__).resolve().parents[2]
SENTINEL = "wombatword"  # a made-up word put into a question; no output or record may hold it
OUTSIDE = "Zeppelin harmonica trombone?"
NOTHING_RELEVANT_LINE = "status: nothing_relevant - nothing relevant was found in the corpus index"
STATUS = re.compile(r"status: found - (\d+) passages? found")
HEADER = re.compile(
    r"(\d+)\. similarity (-?\d\.\d{3}) \| source (p\d\d) \| chunk (p\d\d-[0-9a-f]{12})"
)
TEXT_WORD = re.compile(r"[a-z]{5,}")

Run = Callable[..., subprocess.CompletedProcess[str]]


def _placeholder() -> str:
    """The LangSmith key of .env.example, a placeholder, as tests/models/test_langsmith.py reads
    it."""
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    (value,) = re.findall(r"^LANGSMITH_API_KEY=(.*)$", text, flags=re.MULTILINE)
    return value.strip()


def migrate(run_govrag: Run, env: SecretEnv) -> None:
    result = run_govrag(["db", "migrate"], env=env)
    assert result.returncode == 0, result.stderr


def ingest(run_govrag: Run, env: SecretEnv) -> None:
    result = run_govrag(["ingest"], env=env)
    assert result.returncode == 0, result.stderr


def corpus_plan(corpus_dir: Path) -> CorpusPlan:
    return build_corpus_plan(load_snapshot(corpus_dir), ChunkingRule())


def first_chunk(plan: CorpusPlan, source_id: str) -> PlannedChunk:
    (page,) = [page for page in plan.pages if page.entry.source_id == source_id]
    return page.chunks[0]


def chunk_ids(plan: CorpusPlan, source_id: str) -> set[str]:
    (page,) = [page for page in plan.pages if page.entry.source_id == source_id]
    return {chunk.chunk_id for chunk in page.chunks}


def search(run_govrag: Run, env: SecretEnv, question: str, *source_ids: str, **options: Any):
    args = ["rag", "search", question]
    for source_id in source_ids:
        args += ["--source-id", source_id]
    return run_govrag(args, env=env, **options)


def headers(stdout: str) -> list[tuple[str, str, str, str]]:
    """The rank, similarity, source id and chunk id of each printed passage, in order."""
    return [match.groups() for line in stdout.splitlines() if (match := HEADER.fullmatch(line))]


def block(rank: str, similarity: str, title: str, chunk: PlannedChunk) -> list[str]:
    """The lines of one passage as the context section of plan 04-08 gives them."""
    return [
        f"{rank}. similarity {similarity} | source {chunk.source_id} | chunk {chunk.chunk_id}",
        f"   title: {title}",
        f"   address: {chunk.address}",
        f"   part: {chunk.part_title or '-'}",
        f"   heading: {' > '.join(chunk.heading_path) or '-'}",
        "   text:",
        *(f"   {line}" for line in chunk.text.splitlines()),
    ]


# --- test 22: success criterion 2 through the command ---------------------------------------------


def test_22_search_prints_the_ranked_passages_with_their_ids(
    run_govrag: Run,
    embedder_env: SecretEnv,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
) -> None:
    migrate(run_govrag, embedder_env)
    ingest(run_govrag, embedder_env)
    plan = corpus_plan(corpus_dir)
    asked = first_chunk(plan, "p02")
    before = len(embedder_server.requests)
    result = search(run_govrag, embedder_env, asked.embedding_text)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    found = STATUS.fullmatch(lines[0])
    assert found is not None, lines[0]
    printed = headers(result.stdout)
    assert len(printed) == int(found.group(1)) == 5
    assert [rank for rank, _, _, _ in printed] == ["1", "2", "3", "4", "5"]
    _, similarity, source_id, chunk_id = printed[0]
    assert (source_id, chunk_id, similarity) == ("p02", asked.chunk_id, "1.000")
    assert re.fullmatch(r"p02-[0-9a-f]{12}", chunk_id)
    values = [float(value) for _, value, _, _ in printed]
    assert values == sorted(values, reverse=True)
    # The whole output, character for character, from the corpus plan and the printed numbers.
    known = {
        chunk.chunk_id: (page.entry.title, chunk) for page in plan.pages for chunk in page.chunks
    }
    expected = [lines[0]]
    for rank, value, _, printed_id in printed:
        title, chunk = known[printed_id]
        expected += ["", *block(rank, value, title, chunk)]
    assert lines == expected
    assert embedder_server.requests[before:] == [1]  # one model call, for the question


# --- test 23: the context's source ids ------------------------------------------------------------


def test_23_source_ids_limit_the_passages_to_their_pages(
    run_govrag: Run, embedder_env: SecretEnv, corpus_dir: Path
) -> None:
    migrate(run_govrag, embedder_env)
    ingest(run_govrag, embedder_env)
    plan = corpus_plan(corpus_dir)
    question = first_chunk(plan, "p02").embedding_text
    one = search(run_govrag, embedder_env, question, "p03")
    assert one.returncode == 0, one.stderr
    printed = headers(one.stdout)
    assert {source for _, _, source, _ in printed} == {"p03"}
    assert {chunk for _, _, _, chunk in printed} == chunk_ids(plan, "p03")
    both = chunk_ids(plan, "p02") | chunk_ids(plan, "p03")
    assert len(both) <= 5  # within max_passages, so every chunk of the two pages comes back
    two = search(run_govrag, embedder_env, question, "p02", "p03")
    assert two.returncode == 0, two.stderr
    printed = headers(two.stdout)
    assert {source for _, _, source, _ in printed} == {"p02", "p03"}
    assert {chunk for _, _, _, chunk in printed} == both


# --- test 24: nothing relevant --------------------------------------------------------------------


def test_24_nothing_relevant_is_a_result_with_exit_code_0(
    run_govrag: Run, embedder_env: SecretEnv
) -> None:
    migrate(run_govrag, embedder_env)
    ingest(run_govrag, embedder_env)
    result = search(run_govrag, embedder_env | {"GOVRAG_RAG_MIN_SIMILARITY": "0.99"}, OUTSIDE)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [NOTHING_RELEVANT_LINE]
    assert headers(result.stdout) == []


# --- test 25: the settings ------------------------------------------------------------------------


def test_25_top_k_and_max_passages_reach_the_search_and_the_selection(
    run_govrag: Run, embedder_env: SecretEnv, corpus_dir: Path, otlp_recorder: Any
) -> None:
    migrate(run_govrag, embedder_env)
    ingest(run_govrag, embedder_env)
    question = first_chunk(corpus_plan(corpus_dir), "p02").embedding_text
    env = embedder_env | {
        "GOVRAG_RAG_TOP_K": "3",
        "GOVRAG_RAG_MAX_PASSAGES": "2",
        "GOVRAG_TELEMETRY": "on",
        "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url,
    }
    result = search(run_govrag, env, question)
    assert result.returncode == 0, result.stderr
    printed = headers(result.stdout)
    # With the floor at 0, all three candidates pass it and the cap keeps two.
    assert len(printed) == 2
    assert result.stdout.splitlines()[0] == "status: found - 2 passages found"
    searched = [span for span in otlp_recorder.spans() if span["name"] == "rag.search"]
    assert [span["count"] for span in searched] == [3]  # the store was asked for 3


# --- test 26: no migration, no index --------------------------------------------------------------


def test_26_a_schema_without_migration_or_index_names_the_command_that_fixes_it(
    run_govrag: Run, embedder_env: SecretEnv, embedder_server: EmbedderServer
) -> None:
    question = "How long does a made-up renewal take?"
    unmigrated = search(run_govrag, embedder_env, question)
    assert unmigrated.returncode == 1
    lines = unmigrated.stderr.splitlines()
    assert len(lines) == 1, lines
    assert lines[0].startswith("error: ")
    assert "govrag db migrate" in lines[0]
    assert unmigrated.stdout == ""
    migrate(run_govrag, embedder_env)
    unindexed = search(run_govrag, embedder_env, question)
    assert unindexed.returncode == 1
    lines = unindexed.stderr.splitlines()
    assert len(lines) == 1, lines
    assert lines[0].startswith("error: no index for govrag-test-embedder via openai-compatible/")
    assert lines[0].endswith(" - run govrag ingest")
    assert unindexed.stdout == ""
    assert embedder_server.requests == []  # neither run called the model


# --- test 27: telemetry ---------------------------------------------------------------------------


def test_27_telemetry_holds_the_three_spans_and_the_ids_and_no_text(
    run_govrag: Run,
    embedder_env: SecretEnv,
    corpus_dir: Path,
    otlp_recorder: Any,
    held_secret: Callable[[str], str],
) -> None:
    migrate(run_govrag, embedder_env)
    ingest(run_govrag, embedder_env)
    question = f"{first_chunk(corpus_plan(corpus_dir), 'p02').embedding_text} {SENTINEL}"
    telemetry = {"GOVRAG_TELEMETRY": "on", "GOVRAG_OTEL_ENDPOINT": otlp_recorder.url}
    result = search(run_govrag, embedder_env | telemetry, question)
    assert result.returncode == 0, result.stderr
    assert SENTINEL not in result.stdout + result.stderr
    printed = headers(result.stdout)
    assert printed

    spans = otlp_recorder.spans()
    commands = [span for span in spans if span["name"] == "command"]
    assert [span["command"] for span in commands] == ["rag.search"]
    steps = sorted(
        (span for span in spans if str(span["name"]).startswith("rag.")),
        key=lambda span: span["end_ns"],
    )
    assert [span["name"] for span in steps] == ["rag.embed_query", "rag.search", "rag.select"]
    assert {span["trace_id"] for span in steps} == {commands[0]["trace_id"]}
    assert len({span["parent_span_id"] for span in steps}) == 1
    assert steps[0]["model"] == TEST_MODEL
    records = otlp_recorder.log_records()
    passages = [record for record in records if record["body"] == "rag.passage"]
    assert [(record["source_id"], record["chunk_id"]) for record in passages] == [
        (source_id, chunk_id) for _, _, source_id, chunk_id in printed
    ]
    finished = [record for record in records if record["body"] == "command.finished"]
    assert [(record["command"], record["outcome"]) for record in finished] == [("rag.search", "ok")]

    raw = otlp_recorder.raw()
    assert SENTINEL.encode() not in raw
    text_lines = [
        line[3:]
        for line in result.stdout.splitlines()
        if line.startswith("   ")
        and not line.startswith(("   title:", "   address:", "   part:", "   heading:"))
        and line != "   text:"
    ]
    assert text_lines
    assert [line for line in text_lines if line.encode() in raw] == []
    words = {word for line in text_lines for word in TEXT_WORD.findall(line)}
    assert words
    assert sorted(word for word in words if word.encode() in raw) == []
    leaked = held_secret("POSTGRES_PASSWORD").encode() in raw
    assert not leaked, "the PostgreSQL password reached the telemetry"


# --- test 28: langsmith's OpenTelemetry modes (D4-22) ---------------------------------------------


def test_28_langsmith_s_opentelemetry_switch_stops_the_command_before_any_call(
    run_govrag: Run,
    embedder_env: SecretEnv,
    embedder_server: EmbedderServer,
    corpus_dir: Path,
) -> None:
    migrate(run_govrag, embedder_env)
    ingest(run_govrag, embedder_env)
    question = first_chunk(corpus_plan(corpus_dir), "p02").embedding_text
    before = len(embedder_server.requests)
    result = search(run_govrag, embedder_env | {"LANGSMITH_OTEL_ENABLED": "true"}, question)
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert len(lines) == 1, lines
    assert lines[0].startswith("error: LANGSMITH_OTEL_ENABLED ")
    assert result.stdout == ""  # stopped among the early checks: nothing was opened
    assert embedder_server.requests[before:] == []


# --- test 29: a tracing endpoint that does not answer ---------------------------------------------


def test_29_tracing_toward_a_closed_or_silent_port_does_not_hold_the_command(
    run_govrag: Run,
    embedder_env: SecretEnv,
    corpus_dir: Path,
    free_port: Callable[[], int],
    silent_port: int,
) -> None:
    migrate(run_govrag, embedder_env)
    ingest(run_govrag, embedder_env)
    question = first_chunk(corpus_plan(corpus_dir), "p02").embedding_text
    # A closed port, as tests/models/test_langsmith.py does it; then a port that takes the
    # connection and never answers, which only the bounded flush and the early exit end.
    for endpoint in (f"http://127.0.0.1:{free_port()}", f"http://127.0.0.1:{silent_port}"):
        tracing = {
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": _placeholder(),
            "LANGSMITH_ENDPOINT": endpoint,
            "LANGSMITH_PROJECT": "govrag-test",
        }
        started = time.monotonic()
        result = search(run_govrag, embedder_env | tracing, question, timeout=60)
        elapsed = time.monotonic() - started
        assert result.returncode == 0, result.stderr
        assert len(headers(result.stdout)) == 5
        assert elapsed < 30, endpoint


def test_29_a_failed_search_toward_a_silent_tracing_port_ends_with_its_error_line(
    run_govrag: Run,
    embedder_env: SecretEnv,
    embedder_server: EmbedderServer,
    silent_port: int,
) -> None:
    # The failure path (review M-6; rulings 186 and 188). A blank question passes the command and
    # is refused in the subgraph's first node, after LangGraph started a traced run, so the trace
    # waits on a port that takes the connection and never answers. A closed port would not catch a
    # missing early exit (04-08's probe H5). The process must still end, with its error line and
    # the exit code 1; the timeout makes a hang fail this test instead of the run.
    migrate(run_govrag, embedder_env)
    ingest(run_govrag, embedder_env)
    before = len(embedder_server.requests)
    tracing = {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": _placeholder(),
        "LANGSMITH_ENDPOINT": f"http://127.0.0.1:{silent_port}",
        "LANGSMITH_PROJECT": "govrag-test",
    }
    started = time.monotonic()
    try:
        result = search(run_govrag, embedder_env | tracing, "   ", timeout=60)
    except subprocess.TimeoutExpired as timeout:
        so_far = timeout.stderr or b""  # what it printed before it was stopped
        if isinstance(so_far, bytes):
            so_far = so_far.decode("utf-8", errors="replace")
        printed = "error: the query is blank" in so_far.splitlines()
        pytest.fail(
            "the failed search did not end within 60 s; its error line was "
            f"{'already' if printed else 'not yet'} printed",
            pytrace=False,
        )
    elapsed = time.monotonic() - started
    assert result.returncode == 1
    assert "error: the query is blank" in result.stderr.splitlines()
    assert result.stdout == ""
    assert embedder_server.requests[before:] == []  # refused before the embedder
    # The flush waited out its bound of 10 s, so a traced run did reach the silent port, and the
    # early exit, not an empty queue, ended the process.
    assert elapsed >= 9, "the trace flush did not wait: no traced run reached the silent port"
    assert elapsed < 30
