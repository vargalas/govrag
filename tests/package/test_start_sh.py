"""start.sh against stand-in programs (Phase 8, verification).

start.sh runs in a temporary git folder, under /bin/bash (3.2 on a Mac), with the made-up docker,
dotenvx, curl, sleep, openssl and uv of test_package_sh.py first on PATH and nothing but the
system's own tools behind them (Sandbox.hermetic). The real Docker, the real dotenvx, the real
uv, the real installers, the real .env and Docker Desktop's settings are therefore never reached:
`docker desktop enable model-runner` is a stand-in that only leaves a note, and the installers
of dotenvx and uv are stand-ins that copy a fake program into the folder they are given. The
tests read what the script printed and the calls it made.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_package_sh import (
    CHAT,
    CHAT_FILE,
    EMBED,
    EMBED_FILE,
    ROOT,
    SECRET_NAMES,
    Sandbox,
)

START = ROOT / "start.sh"
DOCKER_DESKTOP = "https://www.docker.com/products/docker-desktop/"
BLOCK = "GovRAG is running"
PLAIN = ("PACKAGE_PUBLISHED_PORT", "PACKAGE_NAMES", "PACKAGE_EVIDENCE_DIR", "PACKAGE_MODEL_ROUTE")
PASSWORD = "a-made-up-password-that-must-never-be-printed"


class Start(Sandbox):
    """A sandbox that holds start.sh too, and finds the fakes and the system's tools only."""

    def __init__(self, root: Path, ignore: str) -> None:
        super().__init__(root, ignore)
        shutil.copy(START, root / "start.sh")
        self.hermetic()

    def start(self, **extra: str) -> subprocess.CompletedProcess[str]:
        return self.execute(["/bin/bash", "start.sh"], **extra)

    def only_tools(self, *names: str) -> None:
        """From now on a run finds these system tools and nothing else (no git, no docker)."""
        folder = self.root / "only"
        folder.mkdir()
        for name in names:
            found = shutil.which(name, path="/usr/bin:/bin")
            assert found, f"{name} is needed"
            (folder / name).symlink_to(found)
        self.path = str(folder)

    def set_up(self, **plain: str) -> None:
        """A .env that holds every value of the package, and the sign-in password's file."""
        values = {
            "PACKAGE_PUBLISHED_PORT": "8443",
            "PACKAGE_NAMES": "localhost,127.0.0.1",
            "PACKAGE_EVIDENCE_DIR": "docs/evidence/package",
            "PACKAGE_MODEL_ROUTE": "runner",
            **plain,
        }
        lines = ['DOTENV_PUBLIC_KEY="made-up"']
        lines += [f'{name}="encrypted:MADEUP-{name}"' for name in SECRET_NAMES]
        lines += [f'{name}="{value}"' for name, value in values.items()]
        (self.root / ".env").write_text("\n".join(lines) + "\n")
        (self.root / ".env.reviewer-password").write_text(PASSWORD + "\n")

    def hold_both_models(self) -> None:
        """Model Runner holds the two models, each with its file in the store."""
        files = self.use_manifest_of_the_repository()
        self.hold(CHAT, 32768, files[CHAT_FILE]["sha256"])
        self.hold(EMBED, 8192, files[EMBED_FILE]["sha256"])

    def env_text(self) -> str:
        return (self.root / ".env").read_text()

    def call_index(self, needle: str) -> int:
        """The place of the first call that holds the text, which has to be there."""
        for number, line in enumerate(self.calls_text().splitlines()):
            if needle in line:
                return number
        raise AssertionError(f"no call holds {needle!r}:\n{self.calls_text()}")


@pytest.fixture
def box(tmp_path: Path) -> Start:
    return Start(tmp_path, (ROOT / ".gitignore").read_text())


def _block(done: subprocess.CompletedProcess[str]) -> str:
    assert done.returncode == 0, done.stderr
    assert BLOCK in done.stdout, done.stdout
    return done.stdout[done.stdout.index(BLOCK) :]


def _route_in(block: str) -> str:
    found = re.search(r"^\s*Model route\s+(\w+)$", block, re.MULTILINE)
    assert found, block
    return found.group(1)


def _compose_lines(box: Start, word: str) -> list[str]:
    return [c for c in box.calls_of("docker compose") if re.search(rf" {word} ", c)]


# --- the script itself ---------------------------------------------------------------------


def test_the_script_is_executable_bash_3_2_and_holds_nothing_unsafe() -> None:
    assert START.stat().st_mode & 0o100
    text = START.read_text()
    assert text.startswith("#!/usr/bin/env bash\n")
    assert subprocess.run(["/bin/bash", "-n", str(START)]).returncode == 0
    for newer_than_3_2 in (
        "declare -A",
        "mapfile",
        "readarray",
        ",,}",
        "^^}",
        "&>>",
        "|&",
        "[[ -v ",
        "coproc",
    ):
        assert newer_than_3_2 not in text, newer_than_3_2
    for unsafe in (
        "set -x",
        "printenv",
        "curl -v",
        "curl -u",
        "dotenvx decrypt",
        "dotenvx get",
        "down -v",
        "--volumes",
        "prune",
        "0.0.0.0",
        "10.0." + "0.",  # a VPN address
        "/Us" + "ers/",  # a home path
        "/ho" + "me/",
    ):
        assert unsafe not in text, unsafe
    # The one call that changes Docker Desktop's settings is made at one place only (the other
    # lines that name it are words that the script prints).
    calls = [ln for ln in text.splitlines() if "docker desktop enable" in ln and "echo" not in ln]
    assert len(calls) == 1


def test_it_takes_no_argument(box: Start) -> None:
    done = box.execute(["/bin/bash", "start.sh", "--help"])
    assert done.returncode == 2
    assert "no argument" in done.stderr
    assert box.calls_text() == ""


# --- git -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["absent", "does-not-run"])
def test_without_a_working_git_it_says_so_in_one_line_before_anything_else(
    box: Start, how: str
) -> None:
    if how == "absent":
        box.only_tools("dirname")  # no git, and no docker either: git is the one that is named
    else:  # what a Mac without its developer tools has at /usr/bin/git
        stub = box.root / "bin" / "git"
        stub.write_text('#!/bin/sh\necho "xcode-select: error: no developer tools" >&2\nexit 1\n')
    done = box.start(FAKE_NO_DAEMON="1")
    assert done.returncode == 1
    (line,) = done.stderr.strip().splitlines()
    assert "git is not installed" in line and "./start.sh" in line
    assert box.calls_text() == ""  # no program of the fakes was started


def test_a_folder_that_is_not_a_git_checkout_stops_the_run_in_one_line(box: Start) -> None:
    shutil.rmtree(box.root / ".git")  # what a ZIP download looks like
    done = box.start(FAKE_NO_DAEMON="1")  # docker would complain next: git is named first
    assert done.returncode == 1
    (line,) = done.stderr.strip().splitlines()
    assert "not a git checkout" in line and "./start.sh" in line
    assert box.calls_text() == ""


def test_a_folder_inside_another_repository_is_not_a_checkout_of_its_own(tmp_path: Path) -> None:
    outer = tmp_path / "outer"
    outer.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=outer, check=True)
    inner = outer / "govrag"
    inner.mkdir()
    nested = Start(inner, (ROOT / ".gitignore").read_text())
    shutil.rmtree(inner / ".git")  # the files without their history, inside someone else's repo
    done = nested.start()
    assert done.returncode == 1 and "not a git checkout" in done.stderr
    assert nested.calls_text() == ""


# --- Docker --------------------------------------------------------------------------------------


def test_without_docker_it_says_where_to_get_docker_desktop_and_does_nothing(box: Start) -> None:
    if not box.lacks_system_tool("docker"):
        pytest.skip("docker is among the system's own tools here")
    (box.root / "bin" / "docker").unlink()
    done = box.start()
    assert done.returncode == 1
    assert "Docker is not installed" in done.stderr and DOCKER_DESKTOP in done.stderr
    assert box.calls_text() == ""  # no program of the fakes was started


def test_a_docker_whose_daemon_does_not_answer_gets_the_same_help(box: Start) -> None:
    done = box.start(FAKE_NO_DAEMON="1")
    assert done.returncode == 1
    assert "does not answer" in done.stderr and "Start Docker Desktop" in done.stderr
    assert DOCKER_DESKTOP in done.stderr
    assert box.calls_of("dotenvx") == [] and box.calls_of("curl") == []
    assert box.calls_of("docker compose") == ["docker compose version"]


def test_a_docker_without_compose_v2_gets_the_same_help(box: Start) -> None:
    done = box.start(FAKE_NO_COMPOSE="1")
    assert done.returncode == 1
    assert "Compose v2 is missing" in done.stderr and DOCKER_DESKTOP in done.stderr
    assert box.calls_of("dotenvx") == [] and box.calls_of("curl") == []


# --- dotenvx -------------------------------------------------------------------------------------


def test_a_missing_dotenvx_is_installed_pinned_into_the_local_folder_and_found_again(
    box: Start,
) -> None:
    box.set_up()
    box.hold_both_models()
    (box.root / "bin" / "dotenvx").unlink()
    local = box.root / "home" / ".local" / "bin"
    done = box.start(FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    # The official installer, told the version and the folder on its command line, not in the
    # address (a path in a URL would reach the server), with that folder on PATH as it demands.
    assert box.calls_of("curl -sfS https://dotenvx.sh") == ["curl -sfS https://dotenvx.sh"]
    assert box.calls_of("installer") == [f"installer version=1.49.0 directory={local}"]
    assert (local / "dotenvx").is_file()
    assert "dotenvx is missing" in done.stdout
    assert "1.49.0" in done.stdout and "~/.local/bin" in done.stdout
    # The run went on with it: init found everything stored, so it was the package's own calls that
    # used the new dotenvx.
    assert box.calls_of("dotenvx run")
    # A second run finds it in the folder and installs nothing.
    box.calls.write_text("")
    again = box.start(FAKE_RUNNER="1")
    assert again.returncode == 0, again.stderr
    assert box.calls_of("installer") == [] and box.calls_of("curl -sfS") == []
    assert "dotenvx is missing" not in again.stdout


def test_a_failed_install_of_dotenvx_stops_with_the_way_to_do_it_by_hand(box: Start) -> None:
    (box.root / "bin" / "dotenvx").unlink()
    done = box.start(FAKE_INSTALL_FAIL="1")
    assert done.returncode == 1
    assert "dotenvx 1.49.0" in done.stderr and "https://dotenvx.sh" in done.stderr
    assert box.calls_of("docker model") == [] and box.calls_of("docker compose") == [
        "docker compose version"
    ]


def test_a_dotenvx_that_is_there_is_not_installed_again(box: Start) -> None:
    box.set_up()
    box.hold_both_models()
    assert box.start(FAKE_RUNNER="1").returncode == 0
    assert box.calls_of("curl -sfS") == [] and box.calls_of("installer") == []


# --- uv ------------------------------------------------------------------------------------------

UV_INSTALLER = "https://astral.sh/uv/0.7.21/install.sh"


def _without_uv(box: Start) -> None:
    if not box.lacks_system_tool("uv"):
        pytest.skip("uv is among the system's own tools here")
    (box.root / "bin" / "uv").unlink()


def test_a_missing_uv_is_installed_pinned_into_the_local_folder_before_the_models(
    box: Start,
) -> None:
    _without_uv(box)
    box.set_up()
    box.hold_both_models()
    local = box.root / "home" / ".local" / "bin"
    done = box.start(FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    # uv's own installer, at the address of the pinned version, told the folder in its environment
    # and not to touch the shell profiles (the stand-in edits ~/.profile when it is not told).
    assert box.calls_of("curl -LsSf") == [f"curl -LsSf {UV_INSTALLER}"]
    assert box.calls_of("uv-installer") == [f"uv-installer folder={local}"]
    assert (local / "uv").is_file()
    assert not (box.root / "home" / ".profile").exists()
    assert "uv is missing" in done.stdout
    assert "0.7.21" in done.stdout and "~/.local/bin" in done.stdout
    # Before the models: they take long to download, and the build of the images needs uv.
    assert box.call_index("uv-installer") < box.call_index("docker model inspect")
    # A second run finds it in the folder and installs nothing.
    box.calls.write_text("")
    again = box.start(FAKE_RUNNER="1")
    assert again.returncode == 0, again.stderr
    assert box.calls_of("uv-installer") == [] and box.calls_of("curl -LsSf") == []
    assert "uv is missing" not in again.stdout


def test_a_failed_install_of_uv_stops_before_the_models_with_the_way_to_do_it_by_hand(
    box: Start,
) -> None:
    _without_uv(box)
    done = box.start(FAKE_UV_INSTALL_FAIL="1")
    assert done.returncode == 1
    assert "uv 0.7.21" in done.stderr and "https://docs.astral.sh/uv/" in done.stderr
    assert box.calls_of("docker model") == [] and box.calls_of("docker desktop") == []
    assert box.calls_of("docker compose") == ["docker compose version"]


def test_a_uv_that_is_there_is_not_installed_again(box: Start) -> None:
    box.set_up()
    box.hold_both_models()
    assert box.start(FAKE_RUNNER="1").returncode == 0
    assert box.calls_of("curl -LsSf") == [] and box.calls_of("uv-installer") == []


def test_missing_dotenvx_and_uv_are_both_installed_into_the_local_folder(box: Start) -> None:
    _without_uv(box)
    (box.root / "bin" / "dotenvx").unlink()
    box.set_up()
    box.hold_both_models()
    local = box.root / "home" / ".local" / "bin"
    done = box.start(FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    assert (local / "dotenvx").is_file() and (local / "uv").is_file()
    assert box.call_index("installer version=") < box.call_index("uv-installer")


# --- Docker Model Runner -------------------------------------------------------------------------


def test_a_running_model_runner_is_left_alone(box: Start) -> None:
    box.set_up()
    box.hold_both_models()
    done = box.start(FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    assert box.calls_of("docker desktop") == []
    assert "Model Runner is off" not in done.stdout and "CPU route" not in done.stdout


def test_a_model_runner_that_is_off_is_turned_on_with_the_docker_desktop_cli(box: Start) -> None:
    box.hold_both_models()
    done = box.start()  # fresh clone, Model Runner off; the stand-in enable command works
    block = _block(done)
    assert box.calls_of("docker desktop") == ["docker desktop enable model-runner"]
    assert "turning it on" in done.stdout and "docker desktop enable model-runner" in done.stdout
    assert "CPU route" not in done.stdout
    # It runs now, so init stores the fast route and everything after it uses it.
    assert 'PACKAGE_MODEL_ROUTE="runner"' in box.env_text()
    assert _route_in(block) == "runner"
    assert "compose.runner.yaml" in _compose_lines(box, "up")[0]


@pytest.mark.parametrize("mode", ["fail", "missing", "noop"])
def test_a_model_runner_that_cannot_be_turned_on_gives_one_line_about_the_cpu_route_and_goes_on(
    box: Start, mode: str
) -> None:
    done = box.start(FAKE_ENABLE=mode)  # fails / no such command (Linux) / succeeds, nothing runs
    block = _block(done)
    (line,) = [ln for ln in done.stdout.splitlines() if "CPU route" in ln]
    assert "minutes" in line
    assert "Docker Desktop, Settings, AI" in line and "Enable Docker Model Runner" in line
    assert box.calls_of("docker desktop") == ["docker desktop enable model-runner"]
    # The package took the route it said: no runner file, the files of the models in a volume.
    assert _route_in(block) == "cpu"
    assert all("compose.runner.yaml" not in c for c in _compose_lines(box, "up"))
    assert any("model-fetch" in c for c in box.calls_of("docker compose"))
    assert 'PACKAGE_MODEL_ROUTE="cpu"' in box.env_text()
    sleeps = len(box.calls_of("sleep"))
    if mode == "noop":
        assert 0 < sleeps <= 20  # a bounded wait for a Model Runner that never reports running
    else:
        assert sleeps == 0  # a command that failed is not waited for


def test_a_stale_runner_route_gives_way_for_this_run_when_model_runner_cannot_run(
    box: Start,
) -> None:
    box.set_up(PACKAGE_MODEL_ROUTE="runner")
    before = box.env_text()
    done = box.start(FAKE_ENABLE="fail")
    block = _block(done)
    assert _route_in(block) == "cpu"
    assert all("compose.runner.yaml" not in c for c in _compose_lines(box, "up"))
    assert box.env_text() == before  # the stored value is not touched by a run that cannot use it


# --- a route that the shell names ----------------------------------------------------------------


def test_a_cpu_route_of_the_shell_is_used_as_given_though_model_runner_runs(box: Start) -> None:
    box.set_up(PACKAGE_MODEL_ROUTE="runner")
    before = box.env_text()
    done = box.start(FAKE_RUNNER="1", PACKAGE_MODEL_ROUTE="cpu")
    block = _block(done)
    assert _route_in(block) == "cpu"
    assert "PACKAGE_MODEL_ROUTE=cpu" in done.stdout and "shell" in done.stdout
    assert all("compose.runner.yaml" not in c for c in _compose_lines(box, "up"))
    assert any("model-fetch" in c for c in box.calls_of("docker compose"))
    # start.sh neither turned anything on nor wrote the route: .env keeps what it held.
    assert box.calls_of("docker desktop") == [] and box.calls_of("dotenvx set") == []
    assert box.env_text() == before


def test_a_runner_route_of_the_shell_is_used_as_given_and_env_is_not_switched(box: Start) -> None:
    box.set_up(PACKAGE_MODEL_ROUTE="cpu")  # .env says cpu: for this run the shell's word counts
    box.hold_both_models()
    before = box.env_text()
    done = box.start(FAKE_RUNNER="1", PACKAGE_MODEL_ROUTE="runner")
    assert _route_in(_block(done)) == "runner"
    assert all("compose.runner.yaml" in c for c in _compose_lines(box, "up"))
    assert box.env_text() == before and box.calls_of("dotenvx set") == []
    assert not [c for c in box.calls_of("docker compose") if c.endswith(" down")]
    assert box.calls_of("docker desktop") == []


def test_a_runner_route_of_the_shell_does_not_turn_model_runner_on(box: Start) -> None:
    box.set_up()
    done = box.start(PACKAGE_MODEL_ROUTE="runner")  # Model Runner is off, and stays off
    assert done.returncode == 1
    assert "Docker Model Runner is not running" in done.stderr  # package.sh says so
    assert box.calls_of("docker desktop") == []


def test_a_cpu_route_of_the_shell_does_not_try_to_turn_model_runner_on(box: Start) -> None:
    box.set_up()
    done = box.start(PACKAGE_MODEL_ROUTE="cpu")  # Model Runner is off
    assert _route_in(_block(done)) == "cpu"
    assert box.calls_of("docker desktop") == []
    assert "Model Runner is off" not in done.stdout and "CPU route" not in done.stdout


@pytest.mark.parametrize("value", ["gpu", "Runner", "cpu ", "1"])
def test_any_other_route_of_the_shell_fails_in_one_line_before_any_work(
    box: Start, value: str
) -> None:
    done = box.start(PACKAGE_MODEL_ROUTE=value)
    assert done.returncode == 1
    (line,) = done.stderr.strip().splitlines()
    assert "PACKAGE_MODEL_ROUTE" in line and "runner, cpu or endpoint" in line
    assert box.calls_text() == ""


def test_an_empty_route_of_the_shell_counts_as_none(box: Start) -> None:
    box.set_up()
    box.hold_both_models()
    done = box.start(FAKE_RUNNER="1", PACKAGE_MODEL_ROUTE="")
    assert _route_in(_block(done)) == "runner"


# --- init only when it is needed -----------------------------------------------------------------


def test_a_fresh_clone_runs_init_models_up_and_ingest_in_that_order(box: Start) -> None:
    box.hold_both_models()
    (box.root / ".env").unlink()  # a fresh clone has no .env at all
    done = box.start(FAKE_RUNNER="1")
    block = _block(done)
    env_text = box.env_text()
    for name in SECRET_NAMES:
        assert f'{name}="encrypted:' in env_text
    for name in PLAIN:
        assert f"{name}=" in env_text
    assert (box.root / ".env.reviewer-password").is_file()
    order = [
        box.call_index("dotenvx set"),  # init
        box.call_index("docker model inspect"),  # models, on the runner route
        box.call_index(" up -d --pull never"),  # up
        box.call_index("-T ingest ingest"),  # ingest
    ]
    assert order == sorted(order) and len(set(order)) == 4
    assert _route_in(block) == "runner"


def test_a_set_up_env_is_not_touched_and_init_is_not_run(box: Start) -> None:
    box.set_up()
    box.hold_both_models()
    env_before = box.env_text()
    password_before = (box.root / ".env.reviewer-password").read_text()
    done = box.start(FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    assert box.calls_of("dotenvx set") == [] and not (box.root / "state" / "set-values").exists()
    assert not (box.root / "state" / "n").exists()  # openssl made no password
    assert box.calls_of("docker run") == []  # nor a hash of one
    assert box.env_text() == env_before  # no secret, no password, no value changed
    assert (box.root / ".env.reviewer-password").read_text() == password_before
    assert "left unchanged" in done.stdout
    # The three that follow ran, in order.
    order = [
        box.call_index("docker model inspect"),
        box.call_index(" up -d --pull never"),
        box.call_index("-T ingest ingest"),
    ]
    assert order == sorted(order)


@pytest.mark.parametrize("name", [*SECRET_NAMES, *PLAIN])
def test_a_value_that_is_missing_makes_init_run_and_it_leaves_the_stored_secrets_alone(
    box: Start, name: str
) -> None:
    box.set_up()
    box.hold_both_models()
    lines = box.env_text().splitlines()
    kept = [ln for ln in lines if not ln.startswith(f"{name}=")]
    assert len(kept) == len(lines) - 1
    (box.root / ".env").write_text("\n".join(kept) + "\n")
    password_before = (box.root / ".env.reviewer-password").read_text()
    done = box.start(FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    stored = (box.root / "state" / "set-values").read_text()
    assert f"{name}=" in stored  # init put or stored it again
    assert len(stored.splitlines()) == 1  # and nothing else: every other value stays as it was
    after = box.env_text().splitlines()
    assert [ln for ln in after if not ln.startswith(f"{name}=")] == kept
    assert (box.root / ".env.reviewer-password").read_text() == password_before


def test_without_the_sign_in_password_file_it_stops_before_it_downloads_anything(
    box: Start,
) -> None:
    box.set_up()
    (box.root / ".env.reviewer-password").unlink()
    done = box.start(FAKE_RUNNER="1")
    assert done.returncode == 1
    assert ".env.reviewer-password" in done.stderr and "PACKAGE_REVIEWER_HASH_B64" in done.stderr
    assert box.calls_of("docker model inspect") == []


# --- the route follows Model Runner --------------------------------------------------------------


def test_a_cpu_route_in_env_is_switched_to_runner_when_model_runner_runs(box: Start) -> None:
    box.set_up(PACKAGE_MODEL_ROUTE="cpu")
    box.hold_both_models()
    done = box.start(FAKE_RUNNER="1")
    block = _block(done)
    # Stored, replacing the old value, as a plain value, by dotenvx.
    assert box.env_text().count("PACKAGE_MODEL_ROUTE=") == 1
    assert 'PACKAGE_MODEL_ROUTE="runner"' in box.env_text()
    assert (box.root / "state" / "set-values").read_text().splitlines() == [
        "PACKAGE_MODEL_ROUTE=runner"
    ]
    assert re.search(r"cpu.*runner", done.stdout)
    assert _route_in(block) == "runner"
    # The package that ran on the cpu route is stopped, so that its two model servers do not stay
    # (the runner route starts neither), then models, up and ingest run on the new route.
    order = [
        box.call_index("--profile * down"),
        box.call_index("docker model inspect"),
        box.call_index(" up -d --pull never"),
        box.call_index("-T ingest ingest"),
    ]
    assert order == sorted(order) and len(set(order)) == 4
    assert all("compose.runner.yaml" in c for c in _compose_lines(box, "up"))
    assert box.calls_of("docker desktop") == []


def test_a_route_that_is_runner_already_is_not_written_again(box: Start) -> None:
    box.set_up(PACKAGE_MODEL_ROUTE="runner")
    box.hold_both_models()
    assert box.start(FAKE_RUNNER="1").returncode == 0
    assert box.calls_of("dotenvx set") == []
    assert box.calls_of("docker compose")
    assert not [c for c in box.calls_of("docker compose") if c.endswith(" down")]


def test_a_cpu_route_stays_when_model_runner_cannot_be_turned_on(box: Start) -> None:
    box.set_up(PACKAGE_MODEL_ROUTE="cpu")
    before = box.env_text()
    done = box.start(FAKE_ENABLE="fail")
    assert _route_in(_block(done)) == "cpu"
    assert box.env_text() == before and box.calls_of("dotenvx set") == []
    assert not [c for c in box.calls_of("docker compose") if c.endswith(" down")]


# --- the start itself ----------------------------------------------------------------------------


def test_it_says_before_models_that_the_first_run_downloads_about_19_gb_on_the_runner_route(
    box: Start,
) -> None:
    box.set_up()
    box.hold_both_models()
    done = box.start(FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    # Model Runner pulls the chat model with its vision projector (17.99 GB) and then the
    # embedding model (0.63 GB).
    assert "about 19 GB" in done.stdout and "17 GB" not in done.stdout
    # package.sh's own lines about the models come after the note.
    assert done.stdout.index("19 GB") < done.stdout.index(": present, file ")


def test_it_says_about_17_gb_on_the_cpu_route_which_downloads_the_two_files_only(
    box: Start,
) -> None:
    box.set_up(PACKAGE_MODEL_ROUTE="cpu")
    done = box.start(FAKE_ENABLE="fail")
    assert done.returncode == 0, done.stderr
    assert "about 17 GB" in done.stdout and "19 GB" not in done.stdout
    assert done.stdout.index("17 GB") < done.stdout.index(BLOCK)


def test_models_up_and_ingest_get_the_values_of_env_through_package_sh(box: Start) -> None:
    box.set_up(PACKAGE_PUBLISHED_PORT="9443")
    box.hold_both_models()
    assert box.start(FAKE_RUNNER="1").returncode == 0
    assert "port=9443" in "\n".join(box.calls_of("env disable=1"))
    assert "dotenvx run" in box.calls_text()


# --- waiting for the proxy and the block of addresses --------------------------------------------


def test_it_waits_until_the_proxy_answers_401_and_then_prints(box: Start) -> None:
    box.set_up()
    box.hold_both_models()
    done = box.start(FAKE_RUNNER="1", FAKE_CURL_FAILS="3")  # refused three times, then 401
    _block(done)
    assert len(box.calls_of("curl")) == 4 and len(box.calls_of("sleep")) == 3
    # The proxy's certificate is its own, so the probe does not check it; it sends no login.
    probes = box.calls_of("curl")
    assert all(c.startswith("curl -ks ") for c in probes)
    assert all(c.endswith("https://127.0.0.1:8443/grafana/api/health") for c in probes)
    assert not any(" -u" in c or "Authorization" in c or " -v" in c for c in probes)


def test_a_200_for_the_grafana_health_page_also_counts_as_an_answer(box: Start) -> None:
    box.set_up()
    box.hold_both_models()
    _block(box.start(FAKE_RUNNER="1", FAKE_HTTP="200"))
    assert box.calls_of("sleep") == []


@pytest.mark.parametrize("extra", [{"FAKE_CURL_FAILS": "9999"}, {"FAKE_HTTP": "502"}])
def test_a_proxy_that_never_answers_stops_the_run_with_the_way_to_look(
    box: Start, extra: dict[str, str]
) -> None:
    box.set_up()
    box.hold_both_models()
    done = box.start(FAKE_RUNNER="1", **extra)
    assert done.returncode == 1
    assert BLOCK not in done.stdout
    assert "8443" in done.stderr and "scripts/package.sh status" in done.stderr
    assert 0 < len(box.calls_of("sleep")) <= 120


def test_the_block_is_built_from_env_and_shows_no_password(box: Start) -> None:
    box.set_up(PACKAGE_PUBLISHED_PORT="9443", PACKAGE_NAMES="127.0.0.1,localhost")
    box.hold_both_models()
    done = box.start(FAKE_RUNNER="1")
    block = _block(done)
    base = "https://127.0.0.1:9443"
    assert re.findall(r"https://\S+", block) == [
        f"{base}/",
        f"{base}/grafana/",
        f"{base}/grafana/d/rag-logs",
        f"{base}/grafana/d/rag-telemetry",
        f"{base}/grafana/d/doctoral-mock",
    ]
    # The three dashboards by name, at the uids of the dashboards that the package provisions.
    dashboards = (ROOT / "observability" / "grafana" / "dashboards").glob("*.json")
    uids = {json.loads(path.read_text())["uid"] for path in dashboards}
    assert uids == {"rag-logs", "rag-telemetry", "doctoral-mock"}
    for label, uid in (
        ("Logs", "rag-logs"),
        ("Telemetry", "rag-telemetry"),
        ("Simulated incidents", "doctoral-mock"),
    ):
        (line,) = [ln for ln in block.splitlines() if ln.rstrip().endswith(f"/grafana/d/{uid}")]
        assert label in line
    # The sign-in: the user, and the file that holds the password, never the password.
    assert "reviewer" in block and ".env.reviewer-password" in block
    assert PASSWORD not in done.stdout and PASSWORD not in done.stderr
    assert _route_in(block) == "runner"
    # How to stop, run the tests and run the evaluation: one line each.
    assert re.search(r"^\s*Stop\s+scripts/package\.sh down$", block, re.MULTILINE)
    assert re.search(r"^\s*Tests\s+uv run pytest$", block, re.MULTILINE)
    (evaluation,) = [ln for ln in block.splitlines() if "scripts/package.sh evaluate" in ln]
    assert "functional" in evaluation and "load" in evaluation
    # Pasted into a shell, a pipe would run the first and look for a command called load.
    assert "|" not in evaluation
    assert "localhost:8443" not in block and "localhost:9443" not in block


def test_the_block_shows_the_first_name_of_package_names_and_the_default_port(box: Start) -> None:
    box.set_up()
    box.hold_both_models()
    block = _block(box.start(FAKE_RUNNER="1"))
    assert "https://localhost:8443/grafana/d/rag-logs" in block


def test_an_image_of_another_commit_is_built_again_before_the_package_starts(box: Start) -> None:
    box.set_up()
    box.hold_both_models()
    stale = "5fcaa028d3314b0ce889de334a0ca7aa2b68a9d8"
    done = box.start(FAKE_RUNNER="1", FAKE_IMAGE_REVISION=stale)
    _block(done)
    (line,) = [ln for ln in done.stdout.splitlines() if ln.startswith("building ")]
    assert "was built from 5fcaa02" in line
    assert len(box.calls_of("docker build")) == 1
    assert box.call_index("docker build") < box.call_index(" up -d --pull never")


# --- running it again ----------------------------------------------------------------------------


def test_a_second_run_changes_nothing_and_prints_the_same_block(box: Start) -> None:
    box.hold_both_models()
    first = box.start(FAKE_RUNNER="1")
    first_block = _block(first)
    env_before = box.env_text()
    password_before = (box.root / ".env.reviewer-password").read_text()
    made_before = (box.root / "state" / "n").read_text()  # what the first run's openssl made
    calls_before = box.calls_text()
    second = box.start(FAKE_RUNNER="1")
    assert _block(second) == first_block
    assert box.env_text() == env_before
    assert (box.root / ".env.reviewer-password").read_text() == password_before
    again = box.calls_text()[len(calls_before) :]
    # No init, no write to .env, no installer, no change of Docker Desktop, no wait, no stop.
    forbidden_calls = (
        "dotenvx set",
        "docker desktop",
        "curl -sfS",
        "curl -LsSf",
        "sleep",
        "docker run",
        "docker build",
    )
    for forbidden in forbidden_calls:
        assert forbidden not in again, forbidden
    assert (box.root / "state" / "n").read_text() == made_before  # no password was made
    assert not [c for c in again.splitlines() if c.endswith(" down")]
    assert " up -d --pull never" in again  # up and ingest run: each finds its work done
    assert "-T ingest ingest" in again
