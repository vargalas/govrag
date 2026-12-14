"""Static checks of the Model Runner route: compose.runner.yaml and the gateway's Caddyfile.

The route serves the two models from Docker Desktop's Model Runner, through one Caddy container, the
model gateway. These tests parse the files and ask Compose, with made-up secrets, which services
each route starts and which networks they are on. Nothing is started, and no test prints a resolved
file: a resolved file holds the secrets that Compose was given.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
import yaml

from govrag.config import Settings

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "compose.yaml"
FRONT = ROOT / "compose.front.yaml"
RUNNER = ROOT / "compose.runner.yaml"
CADDYFILE = ROOT / "deploy" / "gateway" / "Caddyfile"
PACKAGE_SCRIPT = ROOT / "scripts" / "package.sh"
CPU_ONLY = {"llm", "embed", "model-verify"}
THREE_ENDPOINTS = "/engines/v1/models /engines/v1/chat/completions /engines/v1/embeddings"


class _Loader(yaml.SafeLoader):
    """A SafeLoader that reads a Compose tag (!override, !reset) as the plain value it marks.

    It builds lists, mappings and strings only; no tag makes it build an object.
    """


def _tagged(loader: yaml.SafeLoader, _suffix: str, node: yaml.Node) -> Any:
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)  # type: ignore[arg-type]


_Loader.add_multi_constructor("!", _tagged)


def _load(path: Path) -> dict[str, Any]:
    assert path.exists(), f"{path.name} is missing"
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)


def _services(path: Path) -> dict[str, dict[str, Any]]:
    return _load(path)["services"]


def _compose(
    base_env: dict[str, str], files: list[str], *args: str
) -> subprocess.CompletedProcess[str]:
    if shutil.which("docker") is None:
        pytest.skip("the docker command-line tool is not installed")
    if subprocess.run(["docker", "compose", "version"], capture_output=True).returncode != 0:
        pytest.skip("the docker compose plugin is not installed")
    environment = {
        **base_env,
        "COMPOSE_DISABLE_ENV_FILE": "1",
        "PACKAGE_STACK": "package",
        "PACKAGE_UID": "1000",
        "PACKAGE_GID": "1000",
        "PACKAGE_PUBLISHED_PORT": "8443",
        "PACKAGE_EVIDENCE_DIR": "docs/evidence",
        "PACKAGE_NAMES": "localhost,127.0.0.1",
        "POSTGRES_PASSWORD": "made-up-database-secret",
        "GRAFANA_ADMIN_PASSWORD": "made-up-grafana-secret",
        "PACKAGE_REVIEWER_HASH_B64": "bWFkZS11cA==",
        "PACKAGE_SESSION_TOKEN": "made-up-session-token",
    }
    command = ["docker", "compose", *[part for f in files for part in ("-f", f)], *args]
    result = subprocess.run(
        command, cwd=ROOT, env=environment, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, "docker compose failed: " + result.stderr[-300:]
    return result


RUNNER_FILES = ["compose.yaml", "compose.front.yaml", "compose.runner.yaml"]
CPU_FILES = ["compose.yaml", "compose.front.yaml"]
UP = ["--profile", "package", "--profile", "ui"]  # what `scripts/package.sh up` enables


def _resolved(base_env: dict[str, str], files: list[str]) -> dict[str, Any]:
    result = _compose(base_env, files, *UP, "--profile", "jobs", "config", "--format", "json")
    config = json.loads(result.stdout)
    assert isinstance(config, dict)
    return config


def _started(base_env: dict[str, str], files: list[str]) -> set[str]:
    return set(_compose(base_env, files, *UP, "config", "--services").stdout.split())


def test_the_runner_file_adds_a_gateway_and_one_bridge_network_and_publishes_no_port() -> None:
    config = _load(RUNNER)
    assert set(config) == {"x-stack", "x-runner-env", "services", "networks"}
    assert config["x-stack"].startswith("${PACKAGE_STACK:?")
    assert set(config["services"]) == {"model-gateway", "api", "ingest", *CPU_ONLY}
    assert config["networks"] == {"runner": {"driver": "bridge"}}
    for name, service in config["services"].items():
        assert "ports" not in service and "container_name" not in service, name
    assert "ports:" not in RUNNER.read_text(encoding="utf-8")


def test_the_cpu_services_move_to_a_profile_that_replaces_theirs_and_nothing_enables() -> None:
    text = RUNNER.read_text(encoding="utf-8")
    for name in CPU_ONLY:
        assert _services(RUNNER)[name] == {"profiles": ["cpu"]}, name
        # A list given without the tag would be added to the profile `package` of compose.yaml.
        assert re.search(rf"^  {name}:\n    profiles: !override \[cpu\]$", text, re.MULTILINE), name
    assert "- cpu" not in text and "--profile cpu" not in PACKAGE_SCRIPT.read_text(encoding="utf-8")


def test_the_cpu_servers_and_their_check_start_in_the_cpu_route_and_not_in_the_runner_route(
    base_env: dict[str, str],
) -> None:
    runner = _started(base_env, RUNNER_FILES)
    cpu = _started(base_env, CPU_FILES)
    assert CPU_ONLY <= cpu and "model-gateway" not in cpu
    assert not CPU_ONLY & runner and "model-gateway" in runner
    assert cpu - CPU_ONLY == runner - {"model-gateway"}  # everything else starts in both
    # The jobs of `ingest` and `models` do not bring the CPU servers back either.
    jobs = _resolved(base_env, RUNNER_FILES)["services"]
    assert not CPU_ONLY & set(jobs)


def test_the_gateway_is_on_the_model_and_runner_networks_only_and_alone_on_the_runner_one(
    base_env: dict[str, str],
) -> None:
    config = _resolved(base_env, RUNNER_FILES)
    services = config["services"]
    on = {
        name: {n for n in config["networks"] if n in (body.get("networks") or {})}
        for name, body in services.items()
    }
    assert on["model-gateway"] == {"model", "runner"}
    assert {name for name, nets in on.items() if "runner" in nets} == {"model-gateway"}
    assert {name for name, nets in on.items() if "model" in nets} == {
        "api",
        "ingest",
        "model-gateway",
    }
    assert config["networks"]["runner"].get("internal") is not True
    assert config["networks"]["model"]["internal"] is True
    assert "ports" not in services["model-gateway"]


def test_api_and_ingest_are_on_internal_networks_only_in_both_routes(
    base_env: dict[str, str],
) -> None:
    for files in (RUNNER_FILES, CPU_FILES):
        config = _resolved(base_env, files)
        for name in ("api", "ingest"):
            nets = set(config["services"][name]["networks"])
            assert nets == {"data", "model", "telemetry"} | ({"app"} if name == "api" else set())
            assert all(config["networks"][n].get("internal") is True for n in nets), (name, nets)
    # The runner file gives them no network of their own, so the check above is no accident.
    assert all("networks" not in _services(RUNNER)[name] for name in ("api", "ingest"))


def test_no_host_port_is_published_but_the_proxys_in_either_route(base_env: dict[str, str]) -> None:
    for files in (RUNNER_FILES, CPU_FILES):
        services = _resolved(base_env, files)["services"]
        published = {name for name, body in services.items() if body.get("ports")}
        assert published == {"proxy"}
        (port,) = services["proxy"]["ports"]
        assert port["host_ip"] == "127.0.0.1" and port["published"] == "8443"


def test_the_gateway_is_the_proxys_caddy_run_with_the_same_limits_on_a_read_only_root() -> None:
    gateway = _services(RUNNER)["model-gateway"]
    proxy = _services(FRONT)["proxy"]
    for key in (
        "image",
        "pull_policy",
        "user",
        "read_only",
        "tmpfs",
        "cap_drop",
        "cap_add",
        "security_opt",
        "restart",
        "logging",
    ):
        assert gateway[key] == proxy[key], key
    assert gateway["pull_policy"] == "never" and gateway["read_only"] is True
    assert gateway["cap_drop"] == ["ALL"] and gateway["cap_add"] == ["NET_BIND_SERVICE"]
    # Caddy's binary has a file capability, and its exec fails when every capability is dropped.
    assert gateway["mem_limit"] == gateway["memswap_limit"] == "128m"
    assert gateway["cpus"] == 0.5
    assert gateway["volumes"] == ["./deploy/gateway/Caddyfile:/etc/caddy/Caddyfile:ro"]
    assert gateway["command"] == [
        "caddy",
        "run",
        "--config",
        "/etc/caddy/Caddyfile",
        "--adapter",
        "caddyfile",
    ]
    assert gateway["networks"] == ["model", "runner"]
    # Healthy only when the whole way to Model Runner is open: its list of models answers.
    health = gateway["healthcheck"]["test"]
    assert health[:4] == ["CMD", "wget", "-q", "-O"]
    assert health[-1] == "http://127.0.0.1:12434/engines/v1/models"


def test_api_and_ingest_reach_both_models_through_the_gateway_and_chat_without_thinking() -> None:
    config = _load(RUNNER)
    env = config["x-runner-env"]
    assert env["GOVRAG_CHAT_BASE_URL"] == "http://model-gateway:12434/engines/v1"
    assert env["GOVRAG_EMBED_BASE_URL"] == "http://model-gateway:12434/engines/v1"
    assert env["GOVRAG_CHAT_BACKEND"] == env["GOVRAG_EMBED_BACKEND"] == "openai-compatible"
    assert env["GOVRAG_CHAT_MODEL"] == "govrag/gemma-4-26b-a4b-it:q4_k_m"
    assert env["GOVRAG_EMBED_MODEL"] == "govrag/bge-m3:q8_0"
    assert env["GOVRAG_CHAT_REASONING_EFFORT"] == "none"
    # A call may be slow when four long prompts arrive at once (92 s) or a model has to load (16 s).
    assert env["GOVRAG_CHAT_TIMEOUT_S"] == "${PACKAGE_CHAT_TIMEOUT_S:-300}"
    services = config["services"]
    assert services["api"] == {"environment": env}
    assert services["ingest"]["environment"] == env
    assert services["ingest"]["depends_on"] == {"model-gateway": {"condition": "service_healthy"}}
    assert "depends_on" not in services["api"]  # live at once, ready when the gateway answers


def test_the_resolved_runner_route_gives_api_and_ingest_the_gateways_urls_only(
    base_env: dict[str, str],
) -> None:
    services = _resolved(base_env, RUNNER_FILES)["services"]
    for name in ("api", "ingest"):
        env = services[name]["environment"]
        assert env["GOVRAG_CHAT_BASE_URL"] == "http://model-gateway:12434/engines/v1", name
        assert env["GOVRAG_EMBED_BASE_URL"] == "http://model-gateway:12434/engines/v1", name
        assert env["GOVRAG_CHAT_REASONING_EFFORT"] == "none", name
        assert env["GOVRAG_CHAT_MAX_RETRIES"] == "0", name  # the base file's value is kept
        assert not {"GOVRAG_CHAT_API_KEY", "GOVRAG_EMBED_API_KEY"} & set(env), name  # no key
        assert {"llm", "embed"}.isdisjoint(str(env.values())), name
    assert services["ingest"]["depends_on"]["model-gateway"]["condition"] == "service_healthy"
    assert "llm" not in services["ingest"]["depends_on"]


def test_the_development_defaults_of_the_settings_are_the_runner_routes_models() -> None:
    # Development calls Docker Model Runner on the host with what the container gets through the
    # gateway: the same two models, the same engines path and port, and the same back end.
    env = _load(RUNNER)["x-runner-env"]
    settings = Settings()
    assert settings.chat_backend == env["GOVRAG_CHAT_BACKEND"]
    assert settings.embed_backend == env["GOVRAG_EMBED_BACKEND"]
    assert settings.chat_model == env["GOVRAG_CHAT_MODEL"]
    assert settings.embed_model == env["GOVRAG_EMBED_MODEL"]
    for own, theirs in (
        (settings.chat_base_url, env["GOVRAG_CHAT_BASE_URL"]),
        (settings.embed_base_url, env["GOVRAG_EMBED_BASE_URL"]),
    ):
        assert (urlsplit(own).port, urlsplit(own).path) == (
            urlsplit(theirs).port,
            urlsplit(theirs).path,
        )
    # What the settings leave unset the route sets: Model Runner's gemma thinks unless told not to.
    assert env["GOVRAG_CHAT_REASONING_EFFORT"] == "none"


def test_the_model_names_of_the_file_are_those_scripts_package_sh_gives_the_models() -> None:
    script = PACKAGE_SCRIPT.read_text(encoding="utf-8")
    block = re.search(r"^RUNNER_MODELS=\(\n(.*?)\n\)$", script, re.MULTILINE | re.DOTALL)
    assert block, "RUNNER_MODELS is missing"
    rows = [line.strip().strip('"').split() for line in block.group(1).splitlines()]
    names = {file: name for file, name, _ in rows}
    contexts = {file: int(context) for file, _, context in rows}
    env = _load(RUNNER)["x-runner-env"]
    assert names["gemma-4-26B-A4B-it-Q4_K_M.gguf"] == env["GOVRAG_CHAT_MODEL"]
    assert names["bge-m3-q8_0.gguf"] == env["GOVRAG_EMBED_MODEL"]
    # The two files are those of deploy/models.json, and nothing else.
    manifest = json.loads((ROOT / "deploy" / "models.json").read_text(encoding="utf-8"))
    assert set(names) == {entry["file"] for entry in manifest["files"]}
    # Four slots share the chat model's cache, so it holds four prompts of 8,192 tokens.
    assert contexts["gemma-4-26B-A4B-it-Q4_K_M.gguf"] == 4 * 8192
    assert contexts["bge-m3-q8_0.gguf"] == 8192


def _caddy_lines() -> list[str]:
    kept = [line.strip() for line in CADDYFILE.read_text(encoding="utf-8").splitlines()]
    return [line for line in kept if line and not line.startswith("#")]


def test_the_gateway_forwards_three_endpoints_to_model_runner_and_refuses_the_rest() -> None:
    lines = _caddy_lines()
    assert lines[:4] == ["{", "admin off", "auto_https off", "}"]
    assert lines[4] == ":12434 {"
    assert f"@inference path {THREE_ENDPOINTS}" in lines
    proxies = [line for line in lines if line.startswith("reverse_proxy")]
    assert proxies == ["reverse_proxy http://model-runner.docker.internal:80 {"]
    assert "header_up Host {upstream_hostport}" in lines
    # The way in is a handle for the three endpoints; every other path gets a 404 and no forward.
    assert lines[lines.index("handle @inference {") + 1 :].count("handle {") == 1
    assert [line for line in lines if line.startswith("respond")] == [
        'respond "The gateway serves the model endpoints only." 404'
    ]
    text = CADDYFILE.read_text(encoding="utf-8")
    assert not re.search(r"0\.0\.0\.0|https?://(?!model-runner\.docker\.internal)", text)
    assert not re.search(r"[0-9a-f]{32,}|\$\{|\{\$", text), "no secret and no variable here"


def test_the_gateways_health_path_is_one_that_it_forwards() -> None:
    health = _services(RUNNER)["model-gateway"]["healthcheck"]["test"][-1]
    path = health.removeprefix("http://127.0.0.1:12434")
    assert path in THREE_ENDPOINTS.split()
    assert ":12434" in _caddy_lines()[4]


def test_every_image_the_runner_file_names_is_pinned_and_one_the_package_already_pulls() -> None:
    services = _services(RUNNER)
    images = {name: body["image"] for name, body in services.items() if "image" in body}
    assert images == {"model-gateway": _services(FRONT)["proxy"]["image"]}
    assert re.search(r"@sha256:[0-9a-f]{64}$", images["model-gateway"])
