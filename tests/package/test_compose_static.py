"""Static checks of the package's Compose files (plan 06.1-02, task 1; D6.1-06, D6.1-09 to D6.1-17).

They parse the YAML and read the text. Nothing is started, and no test prints a resolved file:
a resolved file holds the secrets that Compose was given.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "compose.yaml"
FRONT = ROOT / "compose.front.yaml"
SEED = ROOT / "compose.seed.yaml"
RUNNER = ROOT / "compose.runner.yaml"
DEV_SERVICES = ROOT / "compose.dev.yaml"

LLAMA = (
    "ghcr.io/ggml-org/llama.cpp:server-b13151"
    "@sha256:a43fd2e2f8bb0caf7cf5ba80cbd017e4ba350ee72cfa91dcde8777b6950b444b"
)
CADDY = "caddy:2-alpine@sha256:5f5c8640aae01df9654968d946d8f1a56c497f1dd5c5cda4cf95ab7c14d58648"
PGVECTOR = (
    "pgvector/pgvector:1.0.0-pg17"
    "@sha256:5b07d56d9dff59b4dcfa6bb385f1870c9c4a2f30389bab4444e8d361e0739061"
)
LGTM = (
    "grafana/otel-lgtm:0.43.0"
    "@sha256:6e5adca86c16a083ab3b0b64a2b023e0edf2ab4aafd2135482fabc2e0e443de2"
)
PINNED = {
    "postgres": PGVECTOR,
    "lgtm": LGTM,
    "llm": LLAMA,
    "embed": LLAMA,
    "proxy": CADDY,
}
APP_SERVICES = {
    "doctoral-mock",
    "dummy-llm",
    "api",
    "migrate",
    "ingest",
    "model-fetch",
    "model-verify",
    "proxy-cert",
}
JOBS = {"migrate", "ingest", "model-fetch", "model-verify", "proxy-cert"}
SERVICES_OF_COMPOSE = {
    "postgres",
    "lgtm",
    "doctoral-mock",
    "llm",
    "embed",
    "dummy-llm",
    "api",
    "migrate",
    "ingest",
    "model-fetch",
    "model-verify",
}
SECRETS = (
    "POSTGRES_PASSWORD",
    "GRAFANA_ADMIN_PASSWORD",
    "PACKAGE_REVIEWER_HASH_B64",
    "PACKAGE_SESSION_TOKEN",
)
LANGSMITH_KEY = "your-langsmith-api-key"
# A model key set to a value in a file. A file may name the variable that a key comes from.
MODEL_KEYS = ("GOVRAG_CHAT_API_KEY", "GOVRAG_EMBED_API_KEY")
LITERAL_KEY = re.compile(r"GOVRAG_(?:CHAT|EMBED)_API_KEY\s*[:=]\s*(?!\$\{PACKAGE_)\S")


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _services(*paths: Path) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for path in paths:
        if path.exists():
            found.update(_load(path).get("services", {}))
    return found


def _delivered() -> list[Path]:
    """The files of the delivered default (D6.1-31): the development file is not one."""
    return [path for path in (COMPOSE, FRONT, SEED, RUNNER) if path.exists()]


def _default(value: Any) -> str:
    """The text of a value, or the default of a `${NAME:-default}` reference."""
    match = re.fullmatch(r"\$\{[A-Z0-9_]+:-([^}]*)\}", str(value))
    return match.group(1) if match else str(value)


def _gib(value: Any) -> float:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([bkmg]?)", _default(value).lower())
    assert match, "a memory cap that is not a number with a unit"
    scale = {"": 2**-30, "b": 2**-30, "k": 2**-20, "m": 2**-10, "g": 1.0}
    return float(match.group(1)) * scale[match.group(2)]


def _network_names(service: dict[str, Any]) -> set[str]:
    networks = service.get("networks") or []
    return set(networks)


def test_every_image_is_pinned_and_never_pulled() -> None:
    assert COMPOSE.exists(), "compose.yaml is missing"
    services = _services(COMPOSE, FRONT)
    expected = SERVICES_OF_COMPOSE | ({"proxy", "proxy-cert", "ui"} if FRONT.exists() else set())
    assert set(services) == expected
    for name, service in services.items():
        assert service.get("pull_policy") == "never", name
        if name in APP_SERVICES:
            assert service["image"] == "govrag-app:local", name
        elif name == "ui":
            assert service["image"] == "govrag-ui:local", name
        else:
            assert service["image"] == PINNED[name], name
    text = COMPOSE.read_text(encoding="utf-8")
    assert len(re.findall(r"@sha256:[0-9a-f]{64}", text)) >= 4


def test_no_service_publishes_a_port_or_names_a_container() -> None:
    for path in (COMPOSE, SEED):
        assert path.exists(), f"{path.name} is missing"
        assert "container_name" not in path.read_text(encoding="utf-8"), path.name
        for name, service in _services(path).items():
            assert "ports" not in service, f"{path.name}: {name}"
            assert "container_name" not in service, f"{path.name}: {name}"


def test_the_networks_their_kinds_and_members_are_those_of_d6_1_12() -> None:
    kinds = {
        "edge": "bridge",
        "front": "internal",
        "dash": "internal",
        "app": "internal",
        "data": "internal",
        "model": "internal",
        "telemetry": "internal",
        "provision": "bridge",
    }
    members = {
        "edge": {"proxy"},
        "front": {"proxy", "ui"},
        "dash": {"proxy", "lgtm"},
        "app": {"ui", "api"},
        "data": {"api", "postgres", "migrate", "ingest"},
        "model": {"api", "ingest", "llm", "embed", "dummy-llm"},
        "telemetry": {"api", "doctoral-mock", "lgtm", "ingest"},
        "provision": {"model-fetch"},
    }
    services = _services(COMPOSE, FRONT)
    defined: dict[str, Any] = dict(_load(COMPOSE).get("networks", {}))
    if FRONT.exists():
        defined.update(_load(FRONT).get("networks", {}))
    expected = {name for name in kinds if members[name] & set(services)}
    assert set(defined) == expected
    for name, config in defined.items():
        internal = bool((config or {}).get("internal"))
        assert internal == (kinds[name] == "internal"), name
        if kinds[name] == "bridge":
            assert (config or {}).get("driver") == "bridge", name
        actual = {service for service, body in services.items() if name in _network_names(body)}
        assert actual == members[name] & set(services), name
    for name in ("model-verify", "proxy-cert"):
        if name in services:
            assert services[name].get("network_mode") == "none", name
            assert "networks" not in services[name], name


def test_every_service_has_its_caps_cpus_bounded_logs_and_restart_rule() -> None:
    services = _services(COMPOSE, FRONT)
    assert set(services) >= SERVICES_OF_COMPOSE, "compose.yaml is missing or incomplete"
    big = {"llm", "embed"}
    for name, service in services.items():
        assert service["mem_limit"] == service["memswap_limit"], name
        assert "cpus" in service, name
        size = "50m" if name in big else "10m"
        assert service["logging"] == {
            "driver": "json-file",
            "options": {"max-size": size, "max-file": "3"},
        }, name
        assert service["restart"] == ("no" if name in JOBS else "on-failure:3"), name


def test_the_caps_of_what_runs_at_once_with_one_job_add_up_to_31_gib_at_most() -> None:
    services = _services(COMPOSE, FRONT)
    running = [
        name
        for name, body in services.items()
        if name not in JOBS and "test" not in (body.get("profiles") or [])
    ]
    jobs = [_gib(services[name]["mem_limit"]) for name in services if name in JOBS]
    total = sum(_gib(services[name]["mem_limit"]) for name in running) + max(jobs)
    assert 20 < total <= 31
    assert max(jobs) <= 2


def test_the_delivered_files_read_no_application_variable_and_require_their_secrets() -> None:
    reference = re.compile(r"(?<!\$)\$\{([A-Za-z_][A-Za-z0-9_]*)([^}]*)\}")
    for path in _delivered():
        text = path.read_text(encoding="utf-8")
        names = {match.group(1) for match in reference.finditer(text)}
        bad = {n for n in names if n.startswith(("GOVRAG_", "LANGSMITH_"))}
        assert bad == set(), f"{path.name} reads {sorted(bad)}"
        assert "${PACKAGE_STACK:?" in text, f"{path.name} does not require PACKAGE_STACK"
        for match in reference.finditer(text):
            if match.group(1) == "PACKAGE_STACK" or match.group(1) in SECRETS:
                assert match.group(2).startswith(":?"), f"{path.name}: {match.group(1)}"
    text = COMPOSE.read_text(encoding="utf-8")
    for secret in SECRETS[:2]:
        assert "${" + secret + ":?" in text, secret


def test_the_delivered_files_name_no_hosted_endpoint_and_no_key() -> None:
    root_url = re.compile(r"https://localhost:\$\{PACKAGE_PUBLISHED_PORT[^}]*\}/grafana/")
    assert COMPOSE in _delivered(), "compose.yaml is missing"
    for path in _delivered():
        text = path.read_text(encoding="utf-8")
        assert not LITERAL_KEY.search(text), path.name
        assert "https://" not in root_url.sub("", text), path.name


def test_the_literal_key_check_can_fail() -> None:
    assert LITERAL_KEY.search("      GOVRAG_CHAT_API_KEY: made-up-value")
    assert LITERAL_KEY.search("GOVRAG_EMBED_API_KEY=made-up-value")
    assert not LITERAL_KEY.search("      GOVRAG_CHAT_API_KEY: ${PACKAGE_CHAT_KEY:-}")
    assert not LITERAL_KEY.search("the settings GOVRAG_EMBED_API_KEY and GOVRAG_CHAT_API_KEY")


def _config_json(base_env: dict[str, str]) -> dict[str, Any]:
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
    files = ["-f", "compose.yaml"] + (["-f", "compose.front.yaml"] if FRONT.exists() else [])
    result = subprocess.run(
        ["docker", "compose", *files, "--profile", "jobs", "config", "--format", "json"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, "docker compose config failed: " + result.stderr[-300:]
    assert not any(name in result.stdout for name in MODEL_KEYS), (
        "the resolved default has a model key"
    )
    config = json.loads(result.stdout)
    assert isinstance(config, dict)
    return config


def test_the_resolved_default_uses_the_local_servers_and_needs_no_hosted_name(
    base_env: dict[str, str],
) -> None:
    if shutil.which("docker") is None:
        pytest.skip("the docker command-line tool is not installed")
    probe = subprocess.run(["docker", "compose", "version"], capture_output=True, timeout=30)
    if probe.returncode != 0:
        pytest.skip("the docker compose plugin is not installed")
    services = _config_json(base_env)["services"]
    for name in ("api", "ingest"):
        env = services[name]["environment"]
        assert env["GOVRAG_CHAT_BACKEND"] == "openai-compatible", name
        assert env["GOVRAG_EMBED_BACKEND"] == "openai-compatible", name
        assert env["GOVRAG_CHAT_BASE_URL"] == "http://llm:8080/v1", name
        assert env["GOVRAG_EMBED_BASE_URL"] == "http://embed:8080/v1", name
    assert services["api"]["environment"]["GOVRAG_PROFILE"] == "package"
    for name, service in services.items():
        names = service.get("environment", {})
        assert not set(MODEL_KEYS) & set(names), name  # the local servers need no key


def test_api_and_ingest_carry_the_langsmith_literals_and_nothing_more() -> None:
    services = _services(COMPOSE)
    for name in ("api", "ingest"):
        env = services[name]["environment"]
        assert env["LANGSMITH_TRACING"] == "false", name
        assert env["LANGSMITH_API_KEY"] == LANGSMITH_KEY, name
        assert "LANGSMITH_ENDPOINT" not in env and "LANGSMITH_PROJECT" not in env, name
        assert env["GOVRAG_DOCTORAL_MOCK_REPORTS"] == "on", name
    assert services["api"]["environment"] == services["ingest"]["environment"]
    # A service gets only what it uses: these start without the database password (D6.1-09).
    for name in ("doctoral-mock", "dummy-llm", "model-fetch", "model-verify"):
        assert "POSTGRES_PASSWORD" not in str(services[name].get("environment", {})), name
    assert services["migrate"]["environment"]["GOVRAG_TELEMETRY"] == "off"


def _words(command: Any) -> list[str]:
    return str(command).split()


def test_each_servers_alias_names_its_file_and_the_flags_are_written_out() -> None:
    services = _services(COMPOSE)
    for name in ("llm", "embed"):
        words = _words(services[name]["command"])
        path = words[words.index("-m") + 1]
        alias = words[words.index("--alias") + 1]
        assert path.endswith(".gguf"), name
        assert alias == Path(path).name.removesuffix(".gguf"), name
    llm = str(services["llm"]["command"])
    flags = re.search(r"\$\{PACKAGE_LLM_FLAGS:-([^}]*)\}", llm)
    assert flags, "the tunable flags of llm are missing"
    for needed in ("-np 1", "--no-cache-prompt", "--cache-ram 0"):
        assert needed in flags.group(1), needed
    assert "-t ${PACKAGE_LLM_CPUS:-8}" in llm
    assert services["llm"]["cpus"] == "${PACKAGE_LLM_CPUS:-8}"
    assert services["llm"]["mem_limit"] == "${PACKAGE_LLM_MEMORY:-20g}"
    embed = str(services["embed"]["command"])
    assert re.search(r"\$\{PACKAGE_EMBED_FLAGS:-[^}]*-np 1[^}]*\}", embed)
    assert "--embeddings" in embed and "--pooling cls" in embed
    assert "-t ${PACKAGE_EMBED_CPUS:-8}" in embed
    embed_flags = re.search(r"\$\{PACKAGE_EMBED_FLAGS:-([^}]*)\}", embed)
    assert embed_flags and "-t" not in embed_flags.group(1).split()  # threads come from the CPUs


def test_only_the_two_model_servers_ask_for_more_than_two_cpus_and_each_asks_by_variable() -> None:
    """Docker refuses a CPU limit above its VM's CPU count, so a fixed 8 would stop a smaller
    Docker from starting the package. scripts/package.sh lowers the two variables to that count."""
    services = _services(COMPOSE, FRONT)
    variable = {"llm": "PACKAGE_LLM_CPUS", "embed": "PACKAGE_EMBED_CPUS"}
    for name, service in services.items():
        if name in variable:
            assert service["cpus"] == "${" + variable[name] + ":-8}", name
        else:
            assert float(service["cpus"]) <= 2, name


def test_the_retention_flags_of_lgtm_equal_development() -> None:
    package = _services(COMPOSE)["lgtm"]["environment"]
    development = _services(DEV_SERVICES)["lgtm"]["environment"]
    names = ("LOKI", "TEMPO", "PYROSCOPE", "PROMETHEUS")
    for prefix in names:
        key = f"{prefix}_EXTRA_ARGS"
        assert package[key] == development[key], key
    assert package["GF_AUTH_ANONYMOUS_ORG_ROLE"] == "Viewer"
    assert package["GF_AUTH_BASIC_ENABLED"] == "false"
    assert package["GF_LIVE_MAX_CONNECTIONS"] == "0"
