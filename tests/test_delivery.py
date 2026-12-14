"""Delivery checks over every file that Git tracks (PwC items 12 and 13).

Five rules, read from the tracked files at run time:

1. no address of the author's private network and no home path;
2. no string shaped like a key (a hosted model service's, Neon, dotenvx);
3. no part of the author's name (read from the last commit, so that a reviewer's own Git
   identity never makes this suite fail);
4. the four documents (README.md, ARCHITECTURE.md, TESTING.md and OPERATIONS.md) name only
   commands, flags and paths that exist, and between them every command of ``scripts/package.sh``;
   the README is short, has the five sections, links the other documents and states the figures
   of the evidence files, and DISCLAIMER.md holds the licence address and the attribution;
5. no secret and no local file is tracked, and the test workflow runs the default suite and the
   lint checks on pull requests to main and on pushes to it.

Each checker also runs on made-up text, so a checker that cannot fail is caught. The patterns are
put together at run time, so that no project-wide search finds them in this file. The files that
hold a pattern on purpose are skipped: their own tests name it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from govrag.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ("README.md", "ARCHITECTURE.md", "TESTING.md", "OPERATIONS.md")
DISCLAIMER = ROOT / "DISCLAIMER.md"
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"
LICENCE_ADDRESS = "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
ATTRIBUTION = (
    "Contains public sector information licensed under the Open Government Licence v3.0. "
    "Source: GOV.UK, HM Passport Office. © Crown copyright."
)
START_SCRIPT = ROOT / "start.sh"
PACKAGE_SCRIPT = ROOT / "scripts" / "package.sh"
EVALUATE_SCRIPT = ROOT / "scripts" / "evaluate.py"

PRIVATE_RANGE = "10." + "0.0."
HOME_PATHS = ("/Us" + "ers/", "/ho" + "me/")
KEYS = {
    "hosted model key": re.compile(r"sk-or-v1-[0-9A-Za-z]{16,}"),
    "Neon key": re.compile(r"(?<![0-9A-Za-z_])napi_[0-9A-Za-z]{32,}"),
    "dotenvx private key": re.compile(r"DOTENV_PRIVATE_KEY\w*\W{1,6}[0-9a-fA-F]{64}"),
}
# Tests that name an address, a home path or a name on purpose, as the thing they look for.
HOLD_PATTERNS = frozenset({"tests/corpus/test_records.py", "tests/test_delivery.py"})
HOLD_NAME = HOLD_PATTERNS
REPO_PATH = re.compile(
    r"(?<![\w/.-])((?:docs|data|src|scripts|deploy|tests|observability)/[\w.\-/]*\w)"
)
# Folders that the package makes when it runs, which a fresh clone does not hold yet.
OUTPUT_FOLDERS = frozenset({"docs/evidence/package"})


def _git(*args: str) -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    done = subprocess.run([git, "-C", str(ROOT), *args], capture_output=True)
    if done.returncode != 0:
        return None
    return done.stdout.decode("utf-8", errors="surrogateescape")


@pytest.fixture(scope="module")
def tracked() -> dict[str, str]:
    """Every tracked text file: its path from the root, and its text."""
    listed = _git("ls-files", "-z")
    if not listed:
        pytest.skip("this folder is not a Git checkout")
    files: dict[str, str] = {}
    for name in listed.split("\0"):
        path = ROOT / name
        if not name or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:  # a picture, not text
            continue
        files[name] = data.decode("utf-8", errors="replace")
    return files


def address_problems(text: str) -> list[str]:
    found = []
    if re.search(r"(?<![\d.])" + re.escape(PRIVATE_RANGE), text):
        found.append("address of the private network")
    found += [f"home path {prefix}" for prefix in HOME_PATHS if prefix in text]
    return found


def key_problems(text: str) -> list[str]:
    return [name for name, pattern in KEYS.items() if pattern.search(text)]


def name_parts(full_name: str) -> list[str]:
    return [part for part in re.split(r"[\s,.\-]+", full_name) if len(part) >= 4]


def author_name_parts(author: str) -> list[str]:
    """The parts of a person's name to look for, and none for a service's name: the merge commit
    that a hosted runner checks out, and a bot's commit, name GitHub and no person."""
    if author.lower() in ("github", "web-flow") or author.endswith("[bot]"):
        return []
    return name_parts(author)


def name_problems(text: str, parts: list[str]) -> list[str]:
    lowered = text.lower()
    return [part for part in parts if part.lower() in lowered]


def _scan(
    files: dict[str, str], skip: frozenset[str], check: Callable[[str], list[str]]
) -> list[str]:
    return [
        f"{name}: {problem}"
        for name, text in files.items()
        if name not in skip
        for problem in check(text)
    ]


def test_the_checkers_find_what_they_look_for() -> None:
    assert address_problems("host " + PRIVATE_RANGE + "7 here") == [
        "address of the private network"
    ]
    assert address_problems("a" + HOME_PATHS[0] + "someone/x") == [f"home path {HOME_PATHS[0]}"]
    assert address_problems("see " + HOME_PATHS[1] + "dev") == [f"home path {HOME_PATHS[1]}"]
    assert address_problems("1" + PRIVATE_RANGE + "7 and 127.0.0.1 and 192.0.2.7") == []
    assert key_problems("GOVRAG_CHAT_API_KEY=sk-or-v1-" + "ab12" * 8) == ["hosted model key"]
    assert key_problems("key napi_" + "a1" * 30) == ["Neon key"]
    assert key_problems('DOTENV_PRIVATE_KEY_DEV="' + "0f" * 32 + '"') == ["dotenvx private key"]
    assert key_problems("openapi_url=None, sk-or-v1-[0-9a-f]{16,}, DOTENV_PRIVATE_KEY=") == []
    assert name_parts("Ada Lovelace-King") == ["Lovelace", "King"]
    assert name_parts("Li Wu") == []
    assert author_name_parts("Ada Lovelace-King") == ["Lovelace", "King"]
    assert author_name_parts("GitHub") == []
    assert author_name_parts("dependabot[bot]") == []
    assert name_problems("by LOVELACE, 1843", ["Lovelace", "King"]) == ["Lovelace"]
    assert name_problems("nothing here", ["Lovelace"]) == []


def test_no_private_address_and_no_home_path_in_any_tracked_file(tracked: dict[str, str]) -> None:
    assert _scan(tracked, HOLD_PATTERNS, address_problems) == []


def test_no_key_shaped_string_in_any_tracked_file(tracked: dict[str, str]) -> None:
    assert _scan(tracked, frozenset(), key_problems) == []


def test_no_part_of_the_authors_name_in_any_tracked_file(tracked: dict[str, str]) -> None:
    parts = author_name_parts((_git("log", "-1", "--format=%an") or "").strip())
    if not parts:
        pytest.skip("the last commit has no author name to look for")
    assert _scan(tracked, HOLD_NAME, lambda text: name_problems(text, parts)) == []


def test_shell_scripts_keep_unix_line_endings_in_every_checkout(tracked: dict[str, str]) -> None:
    """A clone made on Windows would turn a script's line endings into CRLF, which bash cannot
    run: .gitattributes keeps them as LF there, and no tracked script holds a CR now."""
    scripts = sorted(name for name in tracked if name.endswith(".sh"))
    assert {"start.sh", "scripts/package.sh"} <= set(scripts)
    assert [name for name in scripts if "\r" in tracked[name]] == []
    answer = _git("check-attr", "eol", "--", *scripts)
    assert answer is not None
    lines = answer.splitlines()
    assert len(lines) == len(scripts)
    assert [line for line in lines if not line.endswith(": eol: lf")] == []


# What belongs to a working copy, or holds a secret, and must never be tracked. The public
# .gitignore keeps the setup's files out of Git; the rest lives in each working copy's own
# .git/info/exclude, so that a test of what Git tracks is the check that holds for everyone.
LOCAL_FILES = (
    ".env",
    ".env.keys",
    ".env.reviewer-password",
    "handoff.md",
    "docs/PWC_ORIGINAL_EMAIL.txt",
    "docs/PWC_SPECIFICATION_ORIGINAL_TEXT.txt",
    "docs/DECISIONS.md",
    "docs/DEVELOPMENT.md",
    "docs/TEST_STRATEGY.md",
    "compose.route-lan.yaml",
    "compose.route-vpn.yaml",
)
LOCAL_FOLDERS = (
    ".planning/",
    ".claude/",
    ".superpowers/",
    "docs/evidence/d1/",
    "docs/evidence/model-check/",
    "docs/evidence/workflow-check/",
    "docs/evidence/retrieval-check/",
    "docs/evidence/package/",
)


def local_file_problems(names: list[str]) -> list[str]:
    return [
        name
        for name in names
        if name in LOCAL_FILES
        or name.startswith(LOCAL_FOLDERS)
        or (name.startswith(".env.") and name != ".env.example")
        or name.endswith(".gguf")
        or (name.startswith("docs/") and name.lower().endswith(".pdf"))
    ]


def test_the_checker_of_local_files_finds_what_it_looks_for() -> None:
    names = [
        ".env",
        ".env.keys",
        ".env.example",
        "handoff.md",
        ".planning/STATE.md",
        "docs/task.pdf",
        "models/m.gguf",
        "docs/DECISIONS.md",
        "docs/evidence/d1/RESULTS.md",
        "docs/evidence/package/RESULTS.md",
        "compose.route-lan.yaml",
        "docs/INFRASTRUCTURE.md",
        "docs/evidence/e2e/RESULTS.md",
        "src/govrag/config.py",
    ]
    assert local_file_problems(names) == [
        ".env",
        ".env.keys",
        "handoff.md",
        ".planning/STATE.md",
        "docs/task.pdf",
        "models/m.gguf",
        "docs/DECISIONS.md",
        "docs/evidence/d1/RESULTS.md",
        "docs/evidence/package/RESULTS.md",
        "compose.route-lan.yaml",
    ]


def test_no_secret_and_no_local_file_is_tracked() -> None:
    listed = _git("ls-files", "-z")
    if not listed:
        pytest.skip("this folder is not a Git checkout")
    assert local_file_problems([name for name in listed.split("\0") if name]) == []


def test_the_workflow_runs_the_default_suite_and_the_lint_checks_on_pulls_and_pushes() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 reads the key `on` as True
    assert triggers == {"pull_request": {"branches": ["main"]}, "push": {"branches": ["main"]}}
    assert workflow["permissions"] == {"contents": "read"}
    steps = workflow["jobs"]["tests"]["steps"]
    commands = [line.strip() for step in steps for line in step.get("run", "").splitlines()]
    assert "uv sync --frozen" in commands
    assert "uv run --no-sync ruff check --no-cache ." in commands
    assert "uv run --no-sync ruff format --check --no-cache ." in commands
    # No marker option: pyproject.toml leaves out live, docker and e2e, which need a model server
    # and a running package that the runner does not have.
    assert "uv run --no-sync pytest -p no:cacheprovider" in commands


def _documents() -> dict[str, str]:
    """The four documents of the repository's root, by file name."""
    return {name: (ROOT / name).read_text(encoding="utf-8") for name in DOCUMENTS}


def _all_text() -> str:
    return "\n".join(_documents().values())


def _package_commands() -> list[str]:
    """The commands of ``scripts/package.sh``: its ``cmd_<name>`` functions, with a usage line."""
    script = PACKAGE_SCRIPT.read_text(encoding="utf-8")
    assert "usage: scripts/package.sh" in script, "the script has no usage line"
    return re.findall(r"^cmd_([a-z]+)\(\)", script, re.M)


def test_the_documents_name_every_package_command_and_no_other() -> None:
    defined = _package_commands()
    assert len(defined) >= 6
    used = re.findall(r"scripts/package\.sh +([a-z][\w-]*)", _all_text())
    assert sorted(set(used)) == sorted(defined)


def test_the_documents_name_only_evaluate_commands_and_flags_that_exist() -> None:
    script = EVALUATE_SCRIPT.read_text(encoding="utf-8")
    text = _all_text()
    calls = re.findall(r"scripts/evaluate\.py +([a-z]+)(.*)", text)
    through_package = re.findall(r"scripts/package\.sh +evaluate +(functional|load)\b", text)
    assert {command for command, _ in calls} | set(through_package) == {"functional", "load"}
    for command, rest in calls:
        assert f'"{command}"' in script
        for flag in re.findall(r"(?<!\S)(--[a-z-]+)", rest):
            assert f'"{flag}"' in script, flag


def _govrag_command_exists(first: str, second: str | None) -> bool:
    commands = {}
    for action in build_parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            commands = dict(action.choices)
    if first not in commands:
        return False
    for action in commands[first]._actions:
        if isinstance(action, argparse._SubParsersAction):
            return second in action.choices
    return True


def test_the_documents_name_only_govrag_commands_that_exist() -> None:
    found = re.findall(r"\bgovrag ([a-z][\w-]*)(?: ([a-z][\w-]*))?", _all_text())
    assert found
    for first, second in found:
        assert _govrag_command_exists(first, second or None), f"govrag {first} {second}"


def test_the_documents_name_only_files_and_pictures_that_exist() -> None:
    text = _all_text()
    paths = set(REPO_PATH.findall(text)) | set(re.findall(r"\]\(([^)#]+\.jpg)\)", text))
    assert len(paths) > 40
    assert {"docs/images/ui-steps.jpg", "docs/images/ui-answer.jpg"} <= paths
    missing = [path for path in sorted(paths) if not (ROOT / path).exists()]
    assert [path for path in missing if path not in OUTPUT_FOLDERS] == []


def test_the_documents_link_each_other_and_the_files_they_name_exist() -> None:
    for name, text in _documents().items():
        for target in re.findall(r"\]\(([\w./-]+\.(?:md|jpg))(?:#[\w-]*)?\)", text):
            assert (ROOT / target).is_file(), f"{name} links {target}"
        for anchor in re.findall(r"\]\(#([\w-]+)\)", text):
            headings = re.findall(r"^#{1,6} (.+)$", text, re.M)
            slugs = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
            assert anchor in slugs, f"{name} links #{anchor}, which no heading has"


def test_the_start_command_exists_and_the_readme_names_it() -> None:
    assert START_SCRIPT.is_file()
    assert os.access(START_SCRIPT, os.X_OK)
    readme = _documents()["README.md"]
    assert "./start.sh" in readme
    assert "./start.sh" in _documents()["OPERATIONS.md"]


def _without_links(text: str) -> str:
    """The text with each Markdown link reduced to its words, as a reader sees it."""
    return re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)


def test_the_readme_is_short_has_five_sections_and_links_the_other_documents() -> None:
    readme = _documents()["README.md"]
    assert readme.count("```") == 2, "one command block"
    assert len(readme.split()) <= 600, f"{len(readme.split())} words"
    assert re.findall(r"^#{1,2} (.+)$", readme, re.M) == [
        "GovRAG",
        "Start it",
        "Use it",
        "Architecture and design rationale",
        "Results",
        "Documents",
    ]
    for name in ("DISCLAIMER.md", *DOCUMENTS[1:]):
        assert f"]({name})" in readme, name
    for name in (
        "PWC_REQUIREMENTS.md",
        "REQUIREMENTS_MATRIX.md",
        "INFRASTRUCTURE.md",
    ):
        assert f"](docs/{name})" in readme, name
    # PwC item 13, each part in the README itself, in short form: the problem and its objective in
    # the opening, the design and the results in their sections, installation and running in two.
    for part in ("LangGraph", "not an official service", "./start.sh", "https://localhost:8443/"):
        assert part in readme, part
    # The attribution of the corpus (docs/DATA_SOURCES.md), word for word, with the licence link.
    assert ATTRIBUTION in _without_links(readme)
    assert f"]({LICENCE_ADDRESS})" in readme


def test_the_disclaimer_holds_the_licence_address_and_the_attribution() -> None:
    disclaimer = DISCLAIMER.read_text(encoding="utf-8")
    assert LICENCE_ADDRESS in disclaimer
    assert ATTRIBUTION in disclaimer
    for part in (
        "not an official service",
        "https://www.gov.uk/help/terms-conditions",
        "13 December 2026",
        "gemma-4-26B-A4B-it",
        "bge-m3",
        "Claude Code",
        "OpenRouter",
        "No open-source licence is granted with this repository",
        "without any warranty",
    ):
        assert part.lower() in disclaimer.lower(), part
    for name in (
        "README.md",
        "OPERATIONS.md",
        "TESTING.md",
        "docs/DATA_SOURCES.md",
    ):
        assert f"]({name}" in disclaimer, name


def test_architecture_links_the_disclaimer_where_it_tells_the_tools_and_the_licences() -> None:
    architecture = _documents()["ARCHITECTURE.md"]
    assert architecture.count("](DISCLAIMER.md)") >= 2


def test_the_readme_and_testing_state_the_figures_of_the_evidence_files() -> None:
    functional = json.loads((ROOT / "docs/evidence/evaluation/functional.json").read_text())
    load = json.loads((ROOT / "docs/evidence/load/load.json").read_text())
    summary = functional["summary"]
    figures = [
        f"{summary['passed']} of {summary['questions']}",
        f"{load['latency']['p50_s']:.1f} s",
        f"{load['latency']['p95_s']:.1f} s",
        f"{load['throughput']['per_minute']:.1f}",
    ]
    documents = _documents()
    for name in ("README.md", "TESTING.md"):
        for figure in figures:
            assert figure in documents[name], f"{name} lacks {figure}"


def test_testing_names_every_pytest_marker_of_the_project() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    markers = [
        line.split(":")[0].strip() for line in config["tool"]["pytest"]["ini_options"]["markers"]
    ]
    assert markers
    testing = _documents()["TESTING.md"]
    assert [name for name in markers if f"`{name}`" not in testing] == []


def test_testing_shows_the_setup_and_the_command_of_the_end_to_end_tests() -> None:
    testing = _documents()["TESTING.md"]
    # Playwright's browser is not installed by uv sync: without this step the tests error.
    assert "uv run playwright install chromium" in testing
    assert "uv run pytest -m e2e tests/e2e" in testing
    assert (ROOT / "docs/evidence/e2e/RESULTS.md").is_file()
    assert "docs/evidence/e2e/RESULTS.md" in testing


def test_the_documents_say_where_the_package_was_tried_and_what_to_do_elsewhere() -> None:
    documents = _documents()
    package = PACKAGE_SCRIPT.read_text(encoding="utf-8")
    # The setting that the documents name is the one that the script reads, from the shell.
    assert "${PACKAGE_RUNNER_STORE:-$HOME/.docker/models}" in package
    for name in ("README.md", "OPERATIONS.md"):
        for part in ("Apple silicon", "64 GB", "19.3 GB", "WSL2", "not tried"):
            assert part in documents[name], f"{name} lacks {part}"
    operations = documents["OPERATIONS.md"]
    for part in (
        "PACKAGE_RUNNER_STORE=<folder> ./start.sh",
        "PACKAGE_MODEL_ROUTE=cpu ./start.sh",
        "PACKAGE_PUBLISHED_PORT=<another port> ./start.sh",
        "`.gitattributes`",
        "is not the one pinned in `deploy/models.json`",
    ):
        assert part in operations, part


def test_the_download_is_about_19_gb_in_the_readme_the_operations_and_the_start_script() -> None:
    documents = _documents()
    start = START_SCRIPT.read_text(encoding="utf-8")
    assert "about 19 GB" in start
    for name in ("README.md", "OPERATIONS.md"):
        assert "about 19 GB" in documents[name], name
    # The CPU route fetches the two files of the manifest only, and the documents say so.
    assert "about 17 GB on the CPU route" in documents["OPERATIONS.md"]
    assert "about 17 GB" not in documents["README.md"]
