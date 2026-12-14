"""The endpoint route of the package: the models are on a server of your own (Phase 8).

scripts/package.sh and start.sh run against the made-up programs of test_package_sh.py, in a
temporary git folder, so no real Docker, no real .env and no real key is touched. The tests read
what the scripts print and the calls they make: the route's validation, the one line that names a
missing value, the absence of any model step, the key that is never printed, and start.sh's way of
keeping a route that .env names. The Compose side is in test_endpoint_static.py.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
from test_package_sh import PROJECT_FILES, ROOT, SCRIPT, Sandbox
from test_start_sh import Start

ENDPOINT_FILE = "-f compose.endpoint.yaml"
RUNNER_FILE = "-f compose.runner.yaml"
VALUES = {
    "PACKAGE_CHAT_URL": "https://models.example.test/v1",
    "PACKAGE_CHAT_MODEL": "their-chat-model",
    "PACKAGE_EMBED_URL": "https://models.example.test/v1",
    "PACKAGE_EMBED_MODEL": "their-embedding-model",
}
KEYS = {
    "PACKAGE_CHAT_KEY": "chat-key-SENTINEL-8841",
    "PACKAGE_EMBED_KEY": "embed-key-SENTINEL-8842",
}
ROUTE = {"PACKAGE_MODEL_ROUTE": "endpoint"}


@pytest.fixture
def sandbox(tmp_path: Path) -> Sandbox:
    return Sandbox(tmp_path, (ROOT / ".gitignore").read_text())


@pytest.fixture
def box(tmp_path: Path) -> Start:
    return Start(tmp_path, (ROOT / ".gitignore").read_text())


def _model_route(done: subprocess.CompletedProcess[str]) -> str:
    assert done.returncode == 0, done.stderr
    found = re.search(r"^model route: (\w+)$", done.stdout, re.MULTILINE)
    assert found, done.stdout
    return found.group(1)


def _started(sandbox: Sandbox) -> list[str]:
    """The calls that start something or run a job; the listing that ends `up` is not one."""
    return [c for c in sandbox.calls_text().splitlines() if re.search(r" (up|run) ", c)]


# --- the route and its files ---------------------------------------------------------------------


def test_the_route_is_taken_only_when_it_is_named_by_the_shell_or_env(sandbox: Sandbox) -> None:
    assert _model_route(sandbox.run("status", PACKAGE_MODEL_ROUTE="endpoint")) == "endpoint"
    # Model Runner runs and nothing names a route: the runner route, never the endpoint route.
    assert _model_route(sandbox.run("status", FAKE_RUNNER="1")) == "runner"
    assert _model_route(sandbox.run("status")) == "cpu"
    sandbox.env_has('PACKAGE_MODEL_ROUTE="endpoint"')
    assert _model_route(sandbox.run("status", FAKE_RUNNER="1")) == "endpoint"
    assert _model_route(sandbox.run("status", PACKAGE_MODEL_ROUTE="cpu")) == "cpu"


def test_any_other_route_is_refused_with_the_three_names(sandbox: Sandbox) -> None:
    refused = sandbox.run("status", PACKAGE_MODEL_ROUTE="hosted")
    assert refused.returncode == 1
    assert "must be runner, cpu or endpoint" in refused.stderr


def test_the_endpoint_file_goes_to_what_starts_and_the_runner_file_does_not(
    sandbox: Sandbox,
) -> None:
    for command in (["up", "postgres"], ["ingest", "--limit", "3"]):
        done = sandbox.run(*command, **ROUTE, **VALUES)
        assert done.returncode == 0, done.stderr
    calls = sandbox.calls_text()
    assert (
        f"docker compose {PROJECT_FILES} {ENDPOINT_FILE} --profile package --profile ui up -d"
        " --pull never --wait --wait-timeout 1500 postgres" in calls
    )
    assert (
        f"{PROJECT_FILES} {ENDPOINT_FILE} --profile package run --rm -T ingest ingest --limit 3"
        in calls
    )
    assert len(_started(sandbox)) == 2
    assert not any("compose.runner.yaml" in c for c in _started(sandbox))


def test_down_and_status_need_no_value_and_down_names_the_endpoint_file(sandbox: Sandbox) -> None:
    done = sandbox.run("down", **ROUTE)
    assert done.returncode == 0, done.stderr
    down = [c for c in sandbox.calls_text().splitlines() if c.endswith(" down")]
    assert down == [
        f"docker compose {PROJECT_FILES} {RUNNER_FILE} {ENDPOINT_FILE} --profile * down"
    ]
    assert _model_route(sandbox.run("status", **ROUTE)) == "endpoint"


# --- the four values -----------------------------------------------------------------------------


def _missing_in(done: subprocess.CompletedProcess[str]) -> str:
    assert done.returncode == 1
    (line,) = done.stderr.strip().splitlines()
    assert line.startswith("error: PACKAGE_MODEL_ROUTE is endpoint")
    return line.split("not set: ")[1].split(" (")[0]


@pytest.mark.parametrize("command", [["models"], ["up", "postgres"], ["ingest"]])
def test_one_line_names_every_missing_value_before_anything_starts(
    sandbox: Sandbox, command: list[str]
) -> None:
    some = {name: VALUES[name] for name in ("PACKAGE_CHAT_URL", "PACKAGE_EMBED_URL")}
    done = sandbox.run(*command, **ROUTE, **some)
    assert _missing_in(done) == "PACKAGE_CHAT_MODEL, PACKAGE_EMBED_MODEL"
    assert sandbox.run(*command, **ROUTE).returncode == 1
    assert sandbox.calls_of("docker compose") == []
    assert sandbox.calls_of("docker model") == []
    assert sandbox.calls_of("docker pull") == [] and sandbox.calls_of("docker build") == []


def test_all_four_names_are_given_when_none_is_set(sandbox: Sandbox) -> None:
    done = sandbox.run("up", **ROUTE)
    assert _missing_in(done) == (
        "PACKAGE_CHAT_URL, PACKAGE_CHAT_MODEL, PACKAGE_EMBED_URL, PACKAGE_EMBED_MODEL"
    )


def test_a_value_counts_from_the_shell_from_env_plain_and_from_env_encrypted(
    sandbox: Sandbox,
) -> None:
    sandbox.env_has('PACKAGE_CHAT_URL="https://models.example.test/v1"')
    sandbox.env_has('PACKAGE_CHAT_MODEL="encrypted:MADEUP"')
    done = sandbox.run("up", "postgres", **ROUTE, PACKAGE_EMBED_URL="x", PACKAGE_EMBED_MODEL="y")
    assert done.returncode == 0, done.stderr
    # An empty value is no value.
    sandbox.env_has('PACKAGE_CHAT_URL=""')
    done = sandbox.run("up", "postgres", **ROUTE, PACKAGE_EMBED_URL="x", PACKAGE_EMBED_MODEL="y")
    assert _missing_in(done) == "PACKAGE_CHAT_URL"


# --- no model step -------------------------------------------------------------------------------


def test_models_on_the_endpoint_route_says_so_and_does_nothing(sandbox: Sandbox) -> None:
    sandbox.use_manifest_of_the_repository()
    done = sandbox.run("models", FAKE_RUNNER="1", **ROUTE, **VALUES)
    assert done.returncode == 0, done.stderr
    assert "endpoint route fetches and loads no model" in done.stdout
    assert sandbox.calls_of("docker model") == [] and sandbox.calls_of("docker compose") == []
    assert sandbox.calls_of("docker pull") == [] and sandbox.calls_of("docker build") == []


def test_up_and_ingest_start_no_model_step_and_pull_no_llama_image(sandbox: Sandbox) -> None:
    for command in (["up"], ["ingest"]):
        done = sandbox.run(*command, FAKE_MISSING="llama.cpp", **ROUTE, **VALUES)
        assert done.returncode == 0, done.stderr
    calls = sandbox.calls_text()
    assert sandbox.calls_of("docker pull") == []
    assert sandbox.calls_of("docker model") == []
    assert "model-fetch" not in calls and "model-verify" not in calls
    assert "model-gateway" not in calls


# --- the keys ------------------------------------------------------------------------------------


def test_a_key_is_never_printed_or_put_on_a_command_line(sandbox: Sandbox) -> None:
    sandbox.env_has('PACKAGE_CHAT_KEY="encrypted:MADEUP"')
    seen = []
    for command in (["models"], ["up"], ["ingest"], ["status"], ["down"]):
        done = sandbox.run(*command, **ROUTE, **VALUES, **KEYS)
        assert done.returncode == 0, done.stderr
        seen += [done.stdout, done.stderr]
    text = "\n".join(seen) + sandbox.calls_text()
    for value in KEYS.values():
        assert value not in text


def test_the_script_names_a_key_in_comments_only() -> None:
    names = ("PACKAGE_CHAT_KEY", "PACKAGE_EMBED_KEY")
    lines = [line for line in SCRIPT.read_text().splitlines() if any(n in line for n in names)]
    assert lines and all(line.lstrip().startswith("#") for line in lines), lines


# --- start.sh ------------------------------------------------------------------------------------


def _block_route(done: subprocess.CompletedProcess[str]) -> str:
    assert done.returncode == 0, done.stderr
    found = re.search(r"^\s*Model route\s+(\w+)$", done.stdout, re.MULTILINE)
    assert found, done.stdout
    return found.group(1)


def test_a_route_that_env_names_as_endpoint_is_kept_and_model_runner_is_left_alone(
    box: Start,
) -> None:
    box.set_up(**ROUTE, **VALUES)
    before = box.env_text()
    done = box.start(FAKE_RUNNER="1")  # Model Runner runs, and is not used
    assert _block_route(done) == "endpoint"
    assert ".env names the endpoint route" in done.stdout
    assert "downloads no model file" in done.stdout and "GB" not in done.stdout
    assert box.calls_of("docker desktop") == [] and box.calls_of("docker model") == []
    assert box.calls_of("dotenvx set") == [] and box.env_text() == before
    started = [c for c in box.calls_of("docker compose") if re.search(r" (up|run) ", c)]
    assert len(started) == 2
    assert all("compose.endpoint.yaml" in c and "compose.runner.yaml" not in c for c in started)
    assert not [c for c in box.calls_of("docker compose") if c.endswith(" down")]


def test_the_endpoint_route_of_the_shell_is_used_as_given(box: Start) -> None:
    box.set_up(**VALUES)  # .env says runner: for this run the shell's word counts
    before = box.env_text()
    done = box.start(PACKAGE_MODEL_ROUTE="endpoint")
    assert _block_route(done) == "endpoint"
    assert "PACKAGE_MODEL_ROUTE=endpoint is set in the shell" in done.stdout
    assert box.calls_of("docker desktop") == [] and box.calls_of("docker model") == []
    assert box.env_text() == before


def test_a_missing_value_stops_start_sh_in_one_line_before_anything_starts(box: Start) -> None:
    box.set_up(**ROUTE, PACKAGE_CHAT_URL=VALUES["PACKAGE_CHAT_URL"])
    done = box.start()
    assert done.returncode == 1
    (line,) = done.stderr.strip().splitlines()
    assert "PACKAGE_CHAT_MODEL, PACKAGE_EMBED_URL, PACKAGE_EMBED_MODEL" in line
    assert [c for c in box.calls_of("docker compose") if re.search(r" (up|run) ", c)] == []


def test_a_fresh_clone_with_the_route_and_values_in_env_runs_init_once_and_keeps_the_route(
    box: Start,
) -> None:
    (box.root / ".env").write_text(
        "\n".join(f'{name}="{value}"' for name, value in {**ROUTE, **VALUES}.items()) + "\n"
    )
    done = box.start()
    assert _block_route(done) == "endpoint"
    assert "running scripts/package.sh init" in done.stdout
    assert 'PACKAGE_MODEL_ROUTE="endpoint"' in box.env_text()
    assert box.env_text().count("PACKAGE_MODEL_ROUTE=") == 1
