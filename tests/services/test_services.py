"""Checks on the running development services (plan 02-03, Task 2). They start nothing.

Run: dotenvx run -q -f .env -- uv run pytest -m docker tests/services
"""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path

import httpx
import psycopg
import pytest

from lsof_helpers import lsof
from secret_env import SecretEnv

pytestmark = [pytest.mark.docker, pytest.mark.usefixtures("services_up")]

ROOT = Path(__file__).resolve().parents[2]
GRAFANA = "http://127.0.0.1:13000"
PUBLISHED = {
    "postgres": {"5432/tcp": "15432"},
    "lgtm": {"3000/tcp": "13000", "4317/tcp": "4317", "4318/tcp": "4318"},
}
# What the owner's VPN address gets as well (D2 record, 2026-12-12). The telemetry intake has
# no login and stays on the loopback.
ON_THE_VPN = {"5432/tcp", "3000/tcp"}


def _hosts(port: str, vpn_address: str | None) -> set[str]:
    return {"127.0.0.1"} | ({vpn_address} if vpn_address and port in ON_THE_VPN else set())


def test_both_containers_are_healthy(inspected: dict[str, dict]) -> None:
    assert sorted(inspected) == ["lgtm", "postgres"]
    assert {name: c["State"]["Health"]["Status"] for name, c in inspected.items()} == {
        "lgtm": "healthy",
        "postgres": "healthy",
    }


def test_every_binding_is_on_the_loopback_or_the_vpn_address(
    inspected: dict[str, dict], vpn_address: str | None
) -> None:
    bindings: dict[str, dict[str, set[tuple[str, str]]]] = {}
    for service, container in inspected.items():
        for port, binds in (container["NetworkSettings"]["Ports"] or {}).items():
            for bind in binds or []:
                found = bindings.setdefault(service, {}).setdefault(port, set())
                found.add((bind["HostIp"], bind["HostPort"]))
    assert bindings == {
        service: {
            port: {(address, host) for address in _hosts(port, vpn_address)}
            for port, host in ports.items()
        }
        for service, ports in PUBLISHED.items()
    }
    lgtm_ports = inspected["lgtm"]["NetworkSettings"]["Ports"]
    assert [p for p in ("3200/tcp", "4040/tcp", "9090/tcp") if lgtm_ports.get(p)] == []


@pytest.mark.parametrize(
    ("service", "port", "expected"),
    [
        ("postgres", "5432", "127.0.0.1:15432"),
        ("lgtm", "3000", "127.0.0.1:13000"),
        ("lgtm", "4317", "127.0.0.1:4317"),
        ("lgtm", "4318", "127.0.0.1:4318"),
    ],
)
def test_compose_reports_a_published_port(
    docker_env: SecretEnv, vpn_address: str | None, service: str, port: str, expected: str
) -> None:
    result = subprocess.run(
        ["docker", "compose", "-f", "compose.dev.yaml", "port", service, port],
        cwd=ROOT,
        env=docker_env | {"COMPOSE_DISABLE_ENV_FILE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    # With two bindings for one port, Compose names one of them; the order is not promised.
    host_port = expected.rsplit(":", 1)[1]
    allowed = {f"{address}:{host_port}" for address in _hosts(f"{port}/tcp", vpn_address)}
    assert result.stdout.strip() in allowed


@pytest.mark.parametrize("path", ["/api/org", "/api/search", "/api/dashboards/home"])
def test_grafana_refuses_anonymous_calls(path: str) -> None:
    assert httpx.get(f"{GRAFANA}{path}", timeout=10).status_code == 401


def test_grafana_refuses_the_default_password() -> None:
    assert httpx.get(f"{GRAFANA}/api/org", auth=("admin", "admin"), timeout=10).status_code == 401


def test_grafana_accepts_the_generated_password(held_secret) -> None:
    response = httpx.get(
        f"{GRAFANA}/api/org", auth=("admin", held_secret("GRAFANA_ADMIN_PASSWORD")), timeout=10
    )
    assert response.status_code == 200
    assert "id" in response.json()


def test_both_containers_are_capped_at_4g(inspected: dict[str, dict]) -> None:
    assert {name: c["HostConfig"]["Memory"] for name, c in inspected.items()} == {
        "lgtm": 4294967296,
        "postgres": 4294967296,
    }


def test_the_named_volumes_are_mounted(inspected: dict[str, dict]) -> None:
    mounts = {
        name: {(m.get("Name"), m["Destination"]) for m in c["Mounts"] if m["Type"] == "volume"}
        for name, c in inspected.items()
    }
    assert mounts == {
        "postgres": {("govrag-dev_pgdata", "/var/lib/postgresql/data")},
        "lgtm": {("govrag-dev_lgtm-data", "/data")},
    }


def test_no_model_or_tracing_variable_reaches_a_container(inspected: dict[str, dict]) -> None:
    names = [n for c in inspected.values() for n in c["Config"]["Env"]]
    assert names
    model_or_tracing = ("GOVRAG_CHAT_API_KEY", "GOVRAG_EMBED_API_KEY", "LANGSMITH")
    assert [n for n in names if any(word in n for word in model_or_tracing)] == []


@pytest.mark.parametrize("port", [4317, 4318])
def test_the_telemetry_intake_listens_on_the_loopback(port: int) -> None:
    with socket.create_connection(("127.0.0.1", port), timeout=5):
        pass


def test_no_grafana_plugin_was_downloaded(inspected: dict[str, dict]) -> None:
    container = inspected["lgtm"]["Name"].lstrip("/")
    result = subprocess.run(
        [
            "docker",
            "exec",
            container,
            "sh",
            "-c",
            "ls -A /data/grafana/plugins 2>/dev/null | wc -l",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.stdout.strip() == "0"


USAGE_FLAGS = {
    "loki": "-reporting.enabled=false",
    "tempo": "-reporting.enabled=false",
    "pyroscope": "-usage-stats.enabled=false",
}


def test_no_component_runs_with_usage_reports_on(inspected: dict[str, dict]) -> None:
    # Ruling 107. Only booleans are compared, so a failure prints no command line.
    container = inspected["lgtm"]["Name"].lstrip("/")
    result = subprocess.run(
        [
            "docker",
            "exec",
            container,
            "sh",
            "-c",
            "for f in /proc/[0-9]*/cmdline; do tr '\\000' ' ' < \"$f\"; echo; done 2>/dev/null",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = result.stdout.splitlines()
    started = {name: any(f"./{name}/{name} " in line for line in lines) for name in USAGE_FLAGS}
    switched_off = {
        name: any(f"./{name}/{name} " in line and flag in line.split() for line in lines)
        for name, flag in USAGE_FLAGS.items()
    }
    assert started == dict.fromkeys(USAGE_FLAGS, True)
    assert switched_off == dict.fromkeys(USAGE_FLAGS, True)


def test_the_mac_listens_on_the_loopback_and_the_vpn_address_only(
    vpn_address: str | None,
) -> None:
    result = subprocess.run(
        [lsof(), "-nP", "-iTCP", "-sTCP:LISTEN", "-Fn"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    names = [line[1:] for line in result.stdout.splitlines() if line.startswith("n")]
    hosts = {
        port: {n.rsplit(":", 1)[0] for n in names if n.rsplit(":", 1)[-1] == str(port)}
        for port in (15432, 13000, 4317, 4318)
    }
    container_port = {15432: "5432/tcp", 13000: "3000/tcp", 4317: "4317/tcp", 4318: "4318/tcp"}
    assert hosts == {port: _hosts(cport, vpn_address) for port, cport in container_port.items()}


def test_postgresql_asks_for_its_password(held_secret) -> None:
    common = {
        "host": "127.0.0.1",
        "port": 15432,
        "user": "govrag",
        "dbname": "govrag",
        "connect_timeout": 5,
    }
    with pytest.raises(psycopg.OperationalError) as excinfo:
        psycopg.connect(**common, password="wrong-made-up-password").close()
    assert "password authentication failed" in str(excinfo.value)
    # A failed connect is reported by name only: psycopg keeps the password in its arguments.
    try:
        conn = psycopg.connect(**common, password=held_secret("POSTGRES_PASSWORD"))
    except psycopg.Error as exc:
        pytest.fail(f"PostgreSQL did not take the connection ({type(exc).__name__})", pytrace=False)
    with conn:
        assert conn.execute("SELECT 1").fetchone() == (1,)
