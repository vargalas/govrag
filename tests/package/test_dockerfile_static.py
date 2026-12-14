"""The Dockerfile and its allow-list, read as text (D6.1-02, D6.1-03, D6.1-07, D6.1-13).

No Docker is needed and nothing is built: the image is built and run in plan 06.1-04. These tests
pin what the file says, so that a later edit cannot add a download, a shell, a root user or a path
that the build context was never meant to hold.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = ROOT / "Dockerfile"
DOCKERIGNORE = ROOT / ".dockerignore"

BASE_IMAGE = (
    "python:3.12.16-slim-trixie"
    "@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
)
ALLOW_LIST = [
    "*",
    "!build/package/requirements.txt",
    "!build/package/dist/",
    "!data/corpus/",
    "!data/records/",
    "!data/lookup/",
]
MOUNT_POINTS = ["/models", "/certs", "/app/docs/evidence", "/app/data/evaluation"]


def instructions() -> list[tuple[str, str]]:
    """The Dockerfile's instructions as (KEYWORD, rest): continued lines joined, comments gone."""
    found: list[tuple[str, str]] = []
    pending = ""
    for raw in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("#") or (not line and not pending):
            continue  # a comment, also inside a continued instruction, or a blank line
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        text = (pending + line).strip()
        pending = ""
        keyword, _, rest = text.partition(" ")
        found.append((keyword.upper(), rest.strip()))
    return found


def run_commands() -> list[list[str]]:
    """Every shell command of every RUN, split at && and ;, as words."""
    commands = []
    for keyword, rest in instructions():
        if keyword != "RUN":
            continue
        rest = re.sub(r"^(--\S+\s+)+", "", rest)  # the --mount flags are not commands
        for part in re.split(r"&&|;", rest):
            if part.strip():
                commands.append(shlex.split(part))
    return commands


def option(words: list[str], name: str) -> str | None:
    for index, word in enumerate(words):
        if word == name and index + 1 < len(words):
            return words[index + 1]
        if word.startswith(name + "="):
            return word.split("=", 1)[1]
    return None


# --- 1. the one base image, and no syntax line -------------------------------------------------


def test_the_only_from_is_the_pinned_base_image() -> None:
    assert re.fullmatch(r"python:3\.12\.16-slim-trixie@sha256:[0-9a-f]{64}", BASE_IMAGE)
    assert [rest for keyword, rest in instructions() if keyword == "FROM"] == [BASE_IMAGE]


def test_there_is_no_syntax_line() -> None:
    for line in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        assert not re.match(r"\s*#\s*syntax\s*=", line, re.IGNORECASE), line


# --- 2. what is installed ----------------------------------------------------------------------


def test_exactly_two_runs_install_and_nothing_else_does() -> None:
    steps = instructions()
    runs = [rest for keyword, rest in steps if keyword == "RUN"]
    installs = [run for run in runs if "pip install" in run or "pip3 install" in run]
    assert len(installs) == 2
    assert sum(run.count("install") for run in runs) == 2  # no second install in either line
    requirements, wheel = installs
    assert "--mount=type=cache,target=/root/.cache/pip" in requirements
    assert re.search(
        r"python -m pip install --require-hashes --only-binary=:all: --no-deps "
        r"-r \S*requirements\.txt",
        requirements,
    )
    assert re.search(r"python -m pip install --no-deps --no-index \S*\.whl", wheel)
    for run in runs:
        assert not re.search(r"--(extra-)?index-url|--trusted-host|--find-links", run)
    for words in run_commands():
        assert words[0] not in {"apt", "apt-get", "aptitude", "apk", "dpkg", "curl", "wget"}
        assert words[0] not in {"uv", "uvx", "pipx", "conda", "poetry", "npm"}
    assert not any(keyword == "ADD" for keyword, _ in steps)


# --- 3. the user, the work folder, the entry point ---------------------------------------------


def test_the_user_is_uid_10001_without_shell_or_home() -> None:
    commands = {words[0]: words for words in run_commands()}
    group, user = commands["groupadd"], commands["useradd"]
    assert option(group, "--gid") == "10001"
    assert group[-1] == "govrag"
    assert option(user, "--uid") == "10001"
    assert option(user, "--gid") == "10001"
    assert option(user, "--shell") == "/usr/sbin/nologin"
    assert "--no-create-home" in user
    assert not {"--create-home", "-m"} & set(user)
    assert user[-1] == "govrag"


def test_the_container_runs_as_that_user_in_app_with_the_govrag_entry_point() -> None:
    steps = instructions()
    keywords = [keyword for keyword, _ in steps]
    assert [rest for keyword, rest in steps if keyword == "USER"] == ["10001:10001"]
    assert [rest for keyword, rest in steps if keyword == "WORKDIR"] == ["/app"]
    entry = [rest for keyword, rest in steps if keyword == "ENTRYPOINT"]
    assert [json.loads(rest) for rest in entry] == [["govrag"]]
    assert "HEALTHCHECK" not in keywords
    # Nothing that needs root comes after the switch to the user.
    last_root_step = max(i for i, word in enumerate(keywords) if word in {"RUN", "COPY", "ADD"})
    assert keywords.index("USER") > last_root_step


# --- 4. the switch, the folders ----------------------------------------------------------------


def test_env_sets_the_container_switch_and_the_python_and_pip_settings() -> None:
    env: dict[str, str] = {}
    for keyword, rest in instructions():
        if keyword == "ENV":
            for word in shlex.split(rest):
                name, _, value = word.partition("=")
                env[name] = value
    assert env["GOVRAG_CONTAINER"] == "1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["PIP_DISABLE_PIP_VERSION_CHECK"] == "1"


def test_the_marker_file_and_the_mount_points_are_made_and_owned_by_the_user() -> None:
    commands = run_commands()
    touched = [words[1:] for words in commands if words[0] == "touch"]
    assert ["/etc/govrag-image"] in touched
    made = [set(words[1:]) for words in commands if words[0] == "mkdir"]
    assert any(set(MOUNT_POINTS) <= folders for folders in made)
    owned = [words[1:] for words in commands if words[0] == "chown"]
    assert any(words[0] == "10001:10001" and set(MOUNT_POINTS) <= set(words) for words in owned)


# --- 5. the labels and the data ----------------------------------------------------------------


def test_the_labels_come_from_build_arguments_and_the_data_is_copied() -> None:
    steps = instructions()
    arguments = [rest.split("=")[0] for keyword, rest in steps if keyword == "ARG"]
    assert "GOVRAG_REVISION" in arguments
    assert "GOVRAG_TREE" in arguments
    labels = " ".join(rest for keyword, rest in steps if keyword == "LABEL")
    assert re.search(r'org\.opencontainers\.image\.revision="?\$\{?GOVRAG_REVISION\}?"?', labels)
    assert re.search(r'org\.govrag\.tree="?\$\{?GOVRAG_TREE\}?"?', labels)
    # The arguments come after every RUN, so a new revision changes no layer of the installs.
    keywords = [keyword for keyword, _ in steps]
    first_argument = keywords.index("ARG")
    assert first_argument > max(i for i, word in enumerate(keywords) if word == "RUN")
    copies = [shlex.split(rest) for keyword, rest in steps if keyword == "COPY"]
    for name in ("corpus", "records", "lookup"):
        assert any(
            [word.rstrip("/") for word in words] == [f"data/{name}", f"/app/data/{name}"]
            for words in copies
        ), name


def test_the_inputs_of_the_two_installs_are_copied_and_removed() -> None:
    steps = instructions()
    copies = [shlex.split(rest) for keyword, rest in steps if keyword == "COPY"]
    sources = [words[0].rstrip("/") for words in copies]
    assert "build/package/requirements.txt" in sources
    assert "build/package/dist" in sources
    runs = " ".join(rest for keyword, rest in steps if keyword == "RUN")
    assert re.search(r"rm -f \S*requirements\.txt", runs)
    assert re.search(r"rm -rf \S+", runs)


# --- 6. the allow-list -------------------------------------------------------------------------


def test_dockerignore_is_the_star_and_exactly_five_exceptions() -> None:
    lines = [
        line.strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines == ALLOW_LIST
    assert sum(line.startswith("!") for line in lines) == 5


def test_every_copy_source_is_let_in_by_the_allow_list() -> None:
    allowed = [line[1:].rstrip("/") for line in ALLOW_LIST if line.startswith("!")]
    for keyword, rest in instructions():
        if keyword != "COPY":
            continue
        for source in shlex.split(rest)[:-1]:
            source = source.rstrip("/")
            assert any(source == path or source.startswith(path + "/") for path in allowed), source
    for folder in ("data/corpus", "data/records", "data/lookup"):
        assert (ROOT / folder).is_dir()
