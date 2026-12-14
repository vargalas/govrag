"""Static checks of the endpoint route: compose.endpoint.yaml (Phase 8, owner request).

The route serves the two models from a server of the person's own, so the package starts no model
container and no gateway, and only the API and the ingest job get a network with a route out.
These tests parse the file and ask Compose, with made-up values, which services the route starts
and which networks they are on. Nothing is started, and no test prints a resolved file: a resolved
file holds the values that Compose was given.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from test_runner_static import (
    CPU_FILES,
    CPU_ONLY,
    RUNNER_FILES,
    _compose,
    _load,
    _resolved,
    _services,
    _started,
)

ROOT = Path(__file__).resolve().parents[2]
ENDPOINT = ROOT / "compose.endpoint.yaml"
ENDPOINT_FILES = ["compose.yaml", "compose.front.yaml", "compose.endpoint.yaml"]
VALUES = {
    "PACKAGE_CHAT_URL": "https://models.example.test/v1",
    "PACKAGE_CHAT_MODEL": "their-chat-model",
    "PACKAGE_EMBED_URL": "https://embeddings.example.test/v1",
    "PACKAGE_EMBED_MODEL": "their-embedding-model",
}
CHAT_KEY = "made-up-chat-key-9921"
EMBED_KEY = "made-up-embed-key-9922"


def test_the_endpoint_file_adds_one_bridge_network_and_no_image_no_port_no_literal_key() -> None:
    config = _load(ENDPOINT)
    assert set(config) == {"x-stack", "x-endpoint-env", "services", "networks"}
    assert config["x-stack"].startswith("${PACKAGE_STACK:?")
    assert set(config["services"]) == {"api", "ingest", *CPU_ONLY}
    assert config["networks"] == {"egress": {"driver": "bridge"}}
    text = ENDPOINT.read_text(encoding="utf-8")
    assert "ports:" not in text and "image:" not in text and "container_name" not in text
    env = config["x-endpoint-env"]
    # Every value is a reference to a PACKAGE_ value: no address, no model name, no key is written.
    assert env["GOVRAG_CHAT_API_KEY"] == "${PACKAGE_CHAT_KEY:-}"
    assert env["GOVRAG_EMBED_API_KEY"] == "${PACKAGE_EMBED_KEY:-}"
    assert all(value.startswith("${") for key, value in env.items() if "BACKEND" not in key)
    assert not re.search(r"https?://", re.sub(r"^\s*#.*$", "", text, flags=re.MULTILINE))


def test_the_cpu_services_move_to_a_profile_that_replaces_theirs_and_nothing_enables() -> None:
    text = ENDPOINT.read_text(encoding="utf-8")
    for name in CPU_ONLY:
        assert _services(ENDPOINT)[name] == {"profiles": ["cpu"]}, name
        assert re.search(rf"^  {name}:\n    profiles: !override \[cpu\]$", text, re.MULTILINE), name
    assert "- cpu" not in text


def test_the_endpoint_route_starts_no_model_container_and_no_gateway(
    base_env: dict[str, str],
) -> None:
    env = {**base_env, **VALUES}
    endpoint = _started(env, ENDPOINT_FILES)
    assert not CPU_ONLY & endpoint and "model-gateway" not in endpoint
    # Everything else starts as it does on the runner route.
    assert endpoint == _started(base_env, RUNNER_FILES) - {"model-gateway"}
    jobs = _resolved(env, ENDPOINT_FILES)["services"]
    assert "model-gateway" not in jobs
    assert not CPU_ONLY & set(jobs)


def test_api_and_ingest_alone_have_the_route_out_and_every_other_service_keeps_its_networks(
    base_env: dict[str, str],
) -> None:
    config = _resolved({**base_env, **VALUES}, ENDPOINT_FILES)
    cpu = _resolved(base_env, CPU_FILES)

    def on(resolved: dict[str, Any]) -> dict[str, set[str]]:
        return {n: set(s.get("networks") or {}) for n, s in resolved["services"].items()}

    now, before = on(config), on(cpu)
    assert {name for name, nets in now.items() if "egress" in nets} == {"api", "ingest"}
    assert config["networks"]["egress"].get("internal") is not True
    for name in set(now) & set(before) - {"api", "ingest"}:
        assert now[name] == before[name], name
    for name in ("api", "ingest"):
        assert now[name] == before[name] | {"egress"}, name

    # The route adds the one network with a route out; every other network is as it was.
    def outward(resolved: dict[str, Any]) -> set[str]:
        return {n for n, net in resolved["networks"].items() if net.get("internal") is not True}

    assert outward(config) == outward(cpu) | {"egress"}


def test_the_resolved_route_gives_api_and_ingest_the_servers_values_and_sends_no_reasoning_effort(
    base_env: dict[str, str],
) -> None:
    services = _resolved({**base_env, **VALUES}, ENDPOINT_FILES)["services"]
    for name in ("api", "ingest"):
        env = services[name]["environment"]
        assert env["GOVRAG_CHAT_BACKEND"] == env["GOVRAG_EMBED_BACKEND"] == "openai-compatible"
        assert env["GOVRAG_CHAT_BASE_URL"] == VALUES["PACKAGE_CHAT_URL"], name
        assert env["GOVRAG_EMBED_BASE_URL"] == VALUES["PACKAGE_EMBED_URL"], name
        assert env["GOVRAG_CHAT_MODEL"] == VALUES["PACKAGE_CHAT_MODEL"], name
        assert env["GOVRAG_EMBED_MODEL"] == VALUES["PACKAGE_EMBED_MODEL"], name
        assert env["GOVRAG_CHAT_API_KEY"] == "" and env["GOVRAG_EMBED_API_KEY"] == "", name
        assert env["GOVRAG_CHAT_REASONING_EFFORT"] == "", name  # empty: the settings ignore it


def test_the_two_keys_reach_api_and_ingest_under_their_settings_names(
    base_env: dict[str, str],
) -> None:
    given = {**base_env, **VALUES, "PACKAGE_CHAT_KEY": CHAT_KEY, "PACKAGE_EMBED_KEY": EMBED_KEY}
    for name, service in _resolved(given, ENDPOINT_FILES)["services"].items():
        if name in ("api", "ingest"):
            assert service["environment"]["GOVRAG_CHAT_API_KEY"] == CHAT_KEY, name
            assert service["environment"]["GOVRAG_EMBED_API_KEY"] == EMBED_KEY, name
        else:
            assert CHAT_KEY not in str(service) and EMBED_KEY not in str(service), name


def test_a_reasoning_effort_that_is_named_reaches_api_and_ingest(base_env: dict[str, str]) -> None:
    given = {**base_env, **VALUES, "PACKAGE_CHAT_REASONING_EFFORT": "none"}
    services = _resolved(given, ENDPOINT_FILES)["services"]
    for name in ("api", "ingest"):
        assert services[name]["environment"]["GOVRAG_CHAT_REASONING_EFFORT"] == "none", name


@pytest.mark.parametrize("name", list(VALUES))
def test_a_missing_value_stops_compose_and_names_the_variable(
    base_env: dict[str, str], name: str
) -> None:
    given = {key: value for key, value in {**base_env, **VALUES}.items() if key != name}
    with pytest.raises(AssertionError) as stopped:
        _compose(given, ENDPOINT_FILES, "config", "--services")
    assert f"{name} is not set" in str(stopped.value)
