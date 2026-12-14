"""Text checks of the development services' files; no Docker needed (plan 02-03)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "compose.dev.yaml"
# The owner's VPN route for PostgreSQL and Grafana (D2 record, 2026-12-12): a second file that
# only scripts/dev-services.sh adds, and only when .env sets the address.
VPN_COMPOSE = ROOT / "compose.dev.vpn.yaml"
VPN_NAME = "DEV_SERVICES_VPN_ADDRESS"
PG_IMAGE = (
    "pgvector/pgvector:1.0.0-pg17"
    "@sha256:5b07d56d9dff59b4dcfa6bb385f1870c9c4a2f30389bab4444e8d361e0739061"
)
LGTM_IMAGE = (
    "grafana/otel-lgtm:0.43.0"
    "@sha256:6e5adca86c16a083ab3b0b64a2b023e0edf2ab4aafd2135482fabc2e0e443de2"
)


def _compose() -> str:
    return COMPOSE.read_text(encoding="utf-8")


def _vpn_compose() -> str:
    return VPN_COMPOSE.read_text(encoding="utf-8") if VPN_COMPOSE.exists() else ""


def _example_names() -> set[str]:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    return set(re.findall(r"^([A-Z][A-Z0-9_]*)=", text, flags=re.MULTILINE))


def test_the_images_are_pinned_by_digest() -> None:
    images = re.findall(r"^\s*image:\s*(\S+)\s*$", _compose(), flags=re.MULTILINE)
    assert images == [PG_IMAGE, LGTM_IMAGE]


def test_every_port_is_published_on_the_loopback() -> None:
    mappings = re.findall(r'"([^"]*:\d+:\d+)"', _compose())
    assert sorted(mappings) == sorted(
        [
            "127.0.0.1:15432:5432",
            "127.0.0.1:13000:3000",
            "127.0.0.1:4317:4317",
            "127.0.0.1:4318:4318",
        ]
    )


def test_the_vpn_file_publishes_postgresql_and_grafana_only() -> None:
    # The telemetry intake has no login, so it stays on the loopback. An empty host would mean
    # every address, so each mapping refuses to work without the address.
    text = _vpn_compose()
    mappings = re.findall(r'"([^"]*:\d+:\d+)"', text)
    assert sorted(mapping.rsplit("}:", 1)[-1] for mapping in mappings) == [
        "13000:3000",
        "15432:5432",
    ]
    guard = "${" + VPN_NAME + ":?"
    assert [mapping for mapping in mappings if not mapping.startswith(guard)] == []
    forbidden = ["0.0.0.0", "4317", "4318", "image:", "network_mode", "privileged", "docker.sock"]
    assert [word for word in forbidden if word in text] == []


def test_nothing_unsafe_and_no_model_key_is_named() -> None:
    text = _compose()
    forbidden = [
        "0.0.0.0",
        "network_mode",
        "privileged",
        "docker.sock",
        "GOVRAG_CHAT_API_KEY",
        "GOVRAG_EMBED_API_KEY",
        "LANGSMITH",
    ]
    assert [word for word in forbidden if word in text] == []


def test_grafana_is_locked_and_passwords_come_from_the_environment() -> None:
    text = _compose()
    assert 'GF_AUTH_ANONYMOUS_ENABLED: "false"' in text
    assert "GF_SECURITY_ADMIN_PASSWORD: ${GRAFANA_ADMIN_PASSWORD:?" in text
    assert "POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:?" in text
    passwords = re.findall(r"^\s*([A-Z_]*PASSWORD):\s*(.*)$", text, flags=re.MULTILINE)
    assert len(passwords) == 2
    assert [key for key, value in passwords if not value.startswith("${")] == []


TEMPO_ARGS = (
    'TEMPO_EXTRA_ARGS: "-reporting.enabled=false'
    " -backend-scheduler.provider.work.compaction.block-retention=876000h"
    ' -backend-worker.compaction.block-retention=876000h"'
)
PROMETHEUS_ARGS = (
    'PROMETHEUS_EXTRA_ARGS: "--storage.tsdb.retention.time=100y'
    ' --enable-feature=created-timestamp-zero-ingestion"'
)


def test_no_component_sends_usage_reports() -> None:
    # Ruling 107: Loki, Tempo and Pyroscope report usage to Grafana Labs unless told not to.
    text = _compose()
    expected = [
        'GF_ANALYTICS_REPORTING_ENABLED: "false"',
        'LOKI_EXTRA_ARGS: "-reporting.enabled=false"',
        TEMPO_ARGS,
        'PYROSCOPE_EXTRA_ARGS: "-usage-stats.enabled=false"',
    ]
    assert [line for line in expected if line not in text] == []
    assert "ENABLE_OBI" not in text


def test_nothing_is_deleted_automatically() -> None:
    # D4 and D3-08: on the pinned image Prometheus keeps 15 days and Tempo 336 hours unless
    # told otherwise. Loki deletes nothing while its compactor retention is off (the default).
    text = _compose()
    assert [line for line in (TEMPO_ARGS, PROMETHEUS_ARGS) if line not in text] == []
    assert "retention" not in text.split("LOKI_EXTRA_ARGS", 1)[1].split("\n", 1)[0]


DASHBOARD_MOUNTS = [
    "- ./observability/grafana/provisioning/govrag.yaml:"
    "/otel-lgtm/grafana/conf/provisioning/dashboards/govrag.yaml:ro",
    "- ./observability/grafana/dashboards:/otel-lgtm/govrag-dashboards:ro",
]


def test_the_dashboards_are_mounted_read_only() -> None:
    # D3-07: next to the image's own dashboards, which stay.
    text = _compose()
    assert [line for line in DASHBOARD_MOUNTS if line not in text] == []
    assert re.findall(r"^\s*(- \./\S+)$", text, flags=re.MULTILINE) == DASHBOARD_MOUNTS


def test_project_name_caps_volumes_and_health_checks() -> None:
    text = _compose()
    assert re.search(r"^name: govrag-dev$", text, flags=re.MULTILINE)
    assert len(re.findall(r"^\s*mem_limit: 4g$", text, flags=re.MULTILINE)) == 2
    assert "- pgdata:/var/lib/postgresql/data" in text
    assert "- lgtm-data:/data" in text
    assert len(re.findall(r"^\s*healthcheck:$", text, flags=re.MULTILINE)) == 2


def test_every_variable_is_named_in_the_example_file() -> None:
    used = set(re.findall(r"(?<!\$)\$\{([A-Z][A-Z0-9_]*)", _compose() + _vpn_compose()))
    assert VPN_NAME in used
    assert used - _example_names() == set()


# --- scripts/dev-services.sh (Task 2) ----------------------------------------------------------
# Behaviours 11 to 15 run the script in a temporary folder with made-up programs named docker,
# dotenvx, openssl and lsof first on PATH. The real Docker and the real .env are never touched.

import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Iterator  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import pytest  # noqa: E402

SCRIPT = ROOT / "scripts" / "dev-services.sh"
RELAY_SCRIPT = ROOT / "scripts" / "ui_relay.py"
UP_CALL = "docker compose -f compose.dev.yaml up -d --pull never --wait --wait-timeout 240"
MADE_UP_HEX = "0123456789abcdef" * 3

FAKES = {
    "docker": r"""#!/bin/bash
echo "docker $*" >> "$FAKE_CALLS"
if [[ -e "$FAKE_STATE/unreachable" ]]; then
  echo "Cannot connect to the Docker daemon. Is the docker daemon running?" >&2
  exit 1
fi
if [[ $1 == compose ]]; then
  flag=${COMPOSE_DISABLE_ENV_FILE:-unset}
  inherited=${POSTGRES_PASSWORD:+set}
  echo "compose-env COMPOSE_DISABLE_ENV_FILE=$flag inherited-password=$inherited" >> "$FAKE_CALLS"
  if [[ ${POSTGRES_PASSWORD:-} == unused && ${GRAFANA_ADMIN_PASSWORD:-} == unused ]]; then
    echo "compose-passwords placeholders" >> "$FAKE_CALLS"
  fi
  echo "compose-vpn ${DEV_SERVICES_VPN_ADDRESS:-unset}" >> "$FAKE_CALLS"
  # Whether a fake UI relay of this sandbox still runs while Compose works (plan 06-03).
  relay=none
  if [[ -e "$FAKE_STATE/relay-pids" ]]; then
    while read -r pid; do
      if [[ $(ps -p "$pid" -o command= 2>/dev/null) == *"sandbox=$FAKE_STATE"* ]]; then
        relay=running
      fi
    done < "$FAKE_STATE/relay-pids"
  fi
  echo "compose-relay $relay" >> "$FAKE_CALLS"
  if [[ -e "$FAKE_STATE/compose-fails" ]]; then exit 1; fi
  exit 0
fi
case "$1 $2" in
  "volume inspect") [[ -e "$FAKE_STATE/volume-$3" ]]; exit $? ;;
  "image inspect") [[ ! -e "$FAKE_STATE/missing-image" ]]; exit $? ;;
esac
if [[ $1 == ps && -e "$FAKE_STATE/ps" ]]; then cat "$FAKE_STATE/ps"; fi
exit 0
""",
    "dotenvx": r"""#!/bin/bash
echo "dotenvx $*" >> "$FAKE_CALLS"
if [[ $1 == set ]]; then echo "$2=\"encrypted:MADEUP\"" >> .env; exit 0; fi
if [[ $1 == run ]]; then
  while [[ $# -gt 0 && $1 != -- ]]; do shift; done
  shift
  exec "$@"
fi
exit 0
""",
    "openssl": f"""#!/bin/bash
echo "openssl $*" >> "$FAKE_CALLS"
echo "{MADE_UP_HEX}"
""",
    "lsof": r"""#!/bin/bash
echo "lsof $*" >> "$FAKE_CALLS"
if [[ -e "$FAKE_STATE/busy-port" ]]; then
  port=$(cat "$FAKE_STATE/busy-port")
  if [[ " $* " == *" -iTCP:$port "* ]]; then
    echo "made-up 1 user 3u IPv4 TCP 127.0.0.1:$port (LISTEN)"
    exit 0
  fi
fi
exit 1
""",
    # The Mac's interfaces: the loopback, a VPN interface while state/vpn-address exists, and
    # then whatever state/ifconfig-tail holds (more interfaces).
    "ifconfig": r"""#!/bin/bash
echo "ifconfig $*" >> "$FAKE_CALLS"
printf 'lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384\n'
printf '\tinet 127.0.0.1 netmask 0xff000000\n'
if [[ -e "$FAKE_STATE/vpn-address" ]]; then
  address=$(cat "$FAKE_STATE/vpn-address")
  printf 'vpn0: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1380\n'
  printf '\tinet %s --> %s netmask 0xffffff00\n' "$address" "$address"
fi
if [[ -e "$FAKE_STATE/ifconfig-tail" ]]; then
  cat "$FAKE_STATE/ifconfig-tail"
fi
""",
}

# The project's interpreter, .venv/bin/python, with which the script starts the UI relay (plan
# 06-03, D6-14). It logs its arguments, notes its pid for the fixture's finalizer, and becomes a
# long sleep whose command line is the relay's start line (the interpreter, -I, then
# scripts/ui_relay.py --listen …), so that ps shows a relay. The sandbox's own folder ends that
# command line: the finalizer signals no process of anyone else, and never the owner's relay.
# With state/relay-fails it ends at once, as a relay that cannot bind.
FAKE_RELAY_PYTHON = r"""#!/bin/bash
echo "relay-python $*" >> "$FAKE_CALLS"
if [[ -e "$FAKE_STATE/relay-fails" ]]; then exit 1; fi
echo "$$" >> "$FAKE_STATE/relay-pids"
exec -a "python $* sandbox=$FAKE_STATE" /bin/sleep 300
"""


@dataclass
class Sandbox:
    root: Path
    env: dict[str, str]

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def pid_file(self) -> Path:
        return self.root / "build" / "ui-relay.pid"

    def relay_calls(self) -> list[str]:
        return [call for call in self.calls() if call.startswith("relay-python")]

    def write_env(self, *names: str) -> None:
        lines = ["#/ made-up file for a test", 'GOVRAG_CHAT_API_KEY="encrypted:MADEUP"']
        lines += [f'{name}="encrypted:MADEUP"' for name in names]
        (self.root / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(self, *args: str, **extra_env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(self.root / "scripts" / "dev-services.sh"), *args],
            cwd=self.root,
            env={**self.env, **extra_env},
            capture_output=True,
            text=True,
            timeout=30,
        )

    def calls(self) -> list[str]:
        path = self.root / "calls.log"
        return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def _command_of(pid: int) -> str:
    # -ww lifts the width limit. On Linux ps cuts its output at COLUMNS even into a pipe, and a
    # pytest run loads the readline module, which as GNU readline puts COLUMNS=80 into the C
    # environment (os.environ shows nothing) that every child inherits. The sandbox's folder ends
    # the fake relay's command line, and 80 columns cut it off.
    result = subprocess.run(
        ["/bin/ps", "-ww", "-p", str(pid), "-o", "command="],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result.stdout.strip()


def _is_fake_relay(sandbox: Sandbox, pid: int) -> bool:
    """The process is a fake relay that this sandbox started, and it still runs."""
    return f"sandbox={sandbox.state}" in _command_of(pid)


def _gone_within(sandbox: Sandbox, pid: int, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while _is_fake_relay(sandbox, pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _fake_relay_pids(sandbox: Sandbox) -> list[int]:
    path = sandbox.state / "relay-pids"
    return [int(word) for word in path.read_text(encoding="utf-8").split()] if path.exists() else []


def _end_fake_relays(sandbox: Sandbox) -> None:
    """The fixture's clean-up: the relay named in the sandbox's own pid file ends, and so does
    every other fake relay the sandbox started; each by its pid, and only while its command line
    holds this sandbox's folder, so nothing else is ever signalled."""
    pids = set(_fake_relay_pids(sandbox))
    with contextlib.suppress(FileNotFoundError, ValueError):
        pids.add(int(sandbox.pid_file.read_text(encoding="utf-8")))
    for pid in sorted(pids):
        if _is_fake_relay(sandbox, pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
            assert _gone_within(sandbox, pid), f"the fake relay {pid} did not end"


@pytest.fixture
def sandbox(tmp_path: Path, base_env: dict[str, str]) -> Iterator[Sandbox]:
    (tmp_path / "scripts").mkdir()
    shutil.copy2(SCRIPT, tmp_path / "scripts" / "dev-services.sh")
    shutil.copy2(RELAY_SCRIPT, tmp_path / "scripts" / "ui_relay.py")
    shutil.copy2(COMPOSE, tmp_path / "compose.dev.yaml")
    (tmp_path / "state").mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in FAKES.items():
        (bin_dir / name).write_text(text, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").write_text(FAKE_RELAY_PYTHON, encoding="utf-8")
    (venv_bin / "python").chmod(0o755)
    env = {
        **base_env,
        "PATH": f"{bin_dir}{os.pathsep}{base_env['PATH']}",
        "FAKE_CALLS": str(tmp_path / "calls.log"),
        "FAKE_STATE": str(tmp_path / "state"),
    }
    box = Sandbox(tmp_path, env)
    box.write_env()
    yield box
    _end_fake_relays(box)


def test_the_script_parses_and_is_executable() -> None:
    assert subprocess.run(["bash", "-n", str(SCRIPT)], timeout=10).returncode == 0
    assert os.access(SCRIPT, os.X_OK)


def test_the_script_prints_no_secret_and_pulls_nothing() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    forbidden = [
        "set -x",
        "dotenvx get",
        "dotenvx decrypt",
        ".env.keys",
        "compose pull",
        "--pull always",
        "--pull missing",
        "prune",
    ]
    assert [word for word in forbidden if word in text] == []


def test_every_dotenvx_set_discards_its_output() -> None:
    lines = [
        line for line in SCRIPT.read_text(encoding="utf-8").splitlines() if "dotenvx set" in line
    ]
    assert lines
    assert [line for line in lines if ">/dev/null 2>&1" not in line] == []


@pytest.mark.parametrize("args", [["sideways"], ["reset"]], ids=["unknown", "reset-unconfirmed"])
def test_unknown_or_unconfirmed_commands_print_the_usage(sandbox: Sandbox, args: list[str]) -> None:
    result = sandbox.run(*args)
    assert result.returncode == 2
    assert result.stderr.startswith("usage: scripts/dev-services.sh")
    assert [call for call in sandbox.calls() if call.startswith("docker")] == []


def test_secrets_generates_both_passwords_once(sandbox: Sandbox) -> None:
    result = sandbox.run("secrets")
    assert result.returncode == 0, result.stderr
    stored = [call.split() for call in sandbox.calls() if call.startswith("dotenvx set")]
    assert [words[2] for words in stored] == ["POSTGRES_PASSWORD", "GRAFANA_ADMIN_PASSWORD"]
    assert all(re.fullmatch(r"[0-9a-f]{48}", words[3]) for words in stored)
    assert all(words[4:] == ["-f", ".env"] for words in stored)
    assert result.stdout.splitlines() == [
        "POSTGRES_PASSWORD: generated and stored encrypted",
        "GRAFANA_ADMIN_PASSWORD: generated and stored encrypted",
    ]
    assert MADE_UP_HEX not in result.stdout + result.stderr


def test_secrets_leaves_stored_passwords_unchanged(sandbox: Sandbox) -> None:
    sandbox.write_env("POSTGRES_PASSWORD", "GRAFANA_ADMIN_PASSWORD")
    result = sandbox.run("secrets")
    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        "POSTGRES_PASSWORD: already stored, left unchanged",
        "GRAFANA_ADMIN_PASSWORD: already stored, left unchanged",
    ]
    assert [call for call in sandbox.calls() if call.startswith("dotenvx set")] == []


@pytest.mark.parametrize(
    ("missing", "present", "volume"),
    [
        ("POSTGRES_PASSWORD", "GRAFANA_ADMIN_PASSWORD", "govrag-dev_pgdata"),
        ("GRAFANA_ADMIN_PASSWORD", "POSTGRES_PASSWORD", "govrag-dev_lgtm-data"),
    ],
)
def test_secrets_refuses_a_new_password_for_existing_data(
    sandbox: Sandbox, missing: str, present: str, volume: str
) -> None:
    sandbox.write_env(present)
    (sandbox.state / f"volume-{volume}").touch()
    result = sandbox.run("secrets")
    assert result.returncode == 1
    assert result.stderr.strip() == (
        f"error: the volume {volume} exists but .env has no {missing}. "
        "A new password would not match the data. Nothing was changed."
    )
    assert [call for call in sandbox.calls() if call.startswith("dotenvx set")] == []


def test_up_pulls_nothing_when_an_image_is_missing(sandbox: Sandbox) -> None:
    sandbox.write_env("POSTGRES_PASSWORD", "GRAFANA_ADMIN_PASSWORD")
    (sandbox.state / "missing-image").touch()
    result = sandbox.run("up")
    assert result.returncode == 1
    assert "This script pulls nothing." in result.stderr
    assert [call for call in sandbox.calls() if call.startswith("docker compose")] == []


DOCKER_DOWN = "Docker is not running (or not installed). Start Docker Desktop and run this again."


def test_up_says_when_docker_is_not_running(sandbox: Sandbox) -> None:
    # Review I1: the image check answered "not on this machine" when Docker was stopped.
    sandbox.write_env("POSTGRES_PASSWORD", "GRAFANA_ADMIN_PASSWORD")
    (sandbox.state / "unreachable").touch()
    result = sandbox.run("up")
    assert result.returncode == 1
    assert result.stderr.strip() == f"error: {DOCKER_DOWN} Nothing was started."
    assert [call for call in sandbox.calls() if call.startswith("docker compose")] == []


def test_secrets_generates_nothing_while_docker_is_not_running(sandbox: Sandbox) -> None:
    # Review I1: with Docker stopped the volume check failed open and passwords were generated.
    (sandbox.state / "unreachable").touch()
    result = sandbox.run("secrets")
    assert result.returncode == 1
    assert result.stderr.strip() == f"error: {DOCKER_DOWN} Nothing was changed."
    assert [call for call in sandbox.calls() if call.startswith(("dotenvx set", "openssl"))] == []


def test_secrets_needs_no_docker_when_both_passwords_are_stored(sandbox: Sandbox) -> None:
    sandbox.write_env("POSTGRES_PASSWORD", "GRAFANA_ADMIN_PASSWORD")
    (sandbox.state / "unreachable").touch()
    result = sandbox.run("secrets")
    assert result.returncode == 0, result.stderr
    assert [call for call in sandbox.calls() if call.startswith("docker")] == []


def test_up_needs_both_passwords(sandbox: Sandbox) -> None:
    sandbox.write_env("POSTGRES_PASSWORD")
    result = sandbox.run("up")
    assert result.returncode == 1
    assert "scripts/dev-services.sh secrets" in result.stderr
    assert [call for call in sandbox.calls() if call.startswith("docker compose")] == []


def test_up_refuses_a_port_in_use(sandbox: Sandbox) -> None:
    sandbox.write_env("POSTGRES_PASSWORD", "GRAFANA_ADMIN_PASSWORD")
    (sandbox.state / "busy-port").write_text("13000", encoding="utf-8")
    result = sandbox.run("up")
    assert result.returncode == 1
    assert result.stderr.strip() == (
        "error: port 13000 is in use by another program. Nothing was started."
    )
    assert [call for call in sandbox.calls() if call.startswith("docker compose")] == []


def test_up_starts_through_dotenvx_without_reading_env_by_itself(sandbox: Sandbox) -> None:
    sandbox.write_env("POSTGRES_PASSWORD", "GRAFANA_ADMIN_PASSWORD")
    result = sandbox.run("up", POSTGRES_PASSWORD="inherited-made-up-value")
    assert result.returncode == 0, result.stderr
    calls = sandbox.calls()
    assert f"dotenvx run -q -f .env -- {UP_CALL}" in calls
    assert UP_CALL in calls
    # Compose never reads .env (encrypted) itself, and an inherited value never reaches it.
    assert "compose-env COMPOSE_DISABLE_ENV_FILE=1 inherited-password=" in calls


def test_up_leaves_running_services_alone(sandbox: Sandbox) -> None:
    sandbox.write_env("POSTGRES_PASSWORD", "GRAFANA_ADMIN_PASSWORD")
    (sandbox.state / "ps").write_text(
        "govrag-dev-postgres-1\trunning\tUp 5 minutes (healthy)\n"
        "govrag-dev-lgtm-1\trunning\tUp 5 minutes (healthy)\n",
        encoding="utf-8",
    )
    result = sandbox.run("up")
    assert result.returncode == 0
    assert result.stdout.splitlines()[0] == "already running"
    assert [call for call in sandbox.calls() if call.startswith("docker compose")] == []


def _write_lines(sandbox: Sandbox, *lines: str) -> None:
    text = "#/ made-up file for a test\n" + "\n".join(lines) + "\n"
    (sandbox.root / ".env").write_text(text, encoding="utf-8")


EXAMPLE_LINES = ("POSTGRES_PASSWORD=", "GRAFANA_ADMIN_PASSWORD=")


def test_secrets_generates_over_the_empty_lines_of_the_example_file(sandbox: Sandbox) -> None:
    # Review M4: an empty NAME= line, as copied from .env.example, counted as a stored password.
    _write_lines(sandbox, *EXAMPLE_LINES)
    result = sandbox.run("secrets")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "POSTGRES_PASSWORD: generated and stored encrypted",
        "GRAFANA_ADMIN_PASSWORD: generated and stored encrypted",
    ]


def test_up_does_not_take_an_empty_line_for_a_password(sandbox: Sandbox) -> None:
    _write_lines(sandbox, *EXAMPLE_LINES)
    result = sandbox.run("up")
    assert result.returncode == 1
    assert result.stderr.strip() == (
        "error: POSTGRES_PASSWORD is not stored in .env - run scripts/dev-services.sh secrets"
    )
    assert [call for call in sandbox.calls() if call.startswith("docker compose")] == []


@pytest.mark.parametrize("command", ["secrets", "up"])
def test_a_password_in_plain_text_is_named_not_taken(sandbox: Sandbox, command: str) -> None:
    _write_lines(
        sandbox,
        "POSTGRES_PASSWORD=made-up-plain-0042",
        'GRAFANA_ADMIN_PASSWORD="encrypted:MADEUP"',
    )
    result = sandbox.run(command)
    assert result.returncode == 1
    assert result.stderr.strip().startswith(
        "error: POSTGRES_PASSWORD is in .env as plain text. "
        "Encrypt it with dotenvx encrypt -f .env -k POSTGRES_PASSWORD."
    )
    assert "made-up-plain-0042" not in result.stdout + result.stderr
    calls = sandbox.calls()
    assert [call for call in calls if call.startswith(("dotenvx set", "docker compose"))] == []


# --- the VPN address of the owner's Mac (D2 record, 2026-12-12) -------------------------------
# Made-up addresses are put together at run time, so no project-wide search finds them here.

MADE_UP_VPN = ".".join(["10", "20", "30", "40"])
VPN_UP_CALL = (
    "docker compose -f compose.dev.yaml -f compose.dev.vpn.yaml "
    "up -d --pull never --wait --wait-timeout 240"
)
PASSWORD_LINES = (
    'POSTGRES_PASSWORD="encrypted:MADEUP"',
    'GRAFANA_ADMIN_PASSWORD="encrypted:MADEUP"',
)
VPN_REFUSED = (
    f"error: {VPN_NAME} in .env must be a 10.x.x.x address in plain text, "
    "as .env.example shows. Nothing was started."
)
RESTARTING_LOOPBACK = "restarting: publishing on 127.0.0.1 only"
RESTARTING_BOTH = f"restarting: publishing on 127.0.0.1 and {MADE_UP_VPN}"
DISCONNECTED_NOTE = (
    f"note: {MADE_UP_VPN} is not on this Mac now (is the VPN connected?); "
    "publishing on 127.0.0.1 only"
)


def _vpn_on_this_mac(sandbox: Sandbox, address: str = MADE_UP_VPN) -> None:
    (sandbox.state / "vpn-address").write_text(address, encoding="utf-8")


def _running(sandbox: Sandbox, *vpn_ports: str) -> None:
    """Both containers up and healthy, published on the loopback and on the given VPN ports."""
    extra = {port: f", {MADE_UP_VPN}:{port}->{port}" for port in vpn_ports}
    (sandbox.state / "ps").write_text(
        "govrag-dev-postgres-1\trunning\tUp 5 minutes (healthy)\t"
        f"127.0.0.1:15432->5432/tcp{extra.get('15432', '')}\n"
        "govrag-dev-lgtm-1\trunning\tUp 5 minutes (healthy)\t"
        f"127.0.0.1:4317-4318->4317-4318/tcp, 127.0.0.1:13000->3000/tcp{extra.get('13000', '')}\n",
        encoding="utf-8",
    )


def test_up_also_publishes_on_the_vpn_address_set_in_env(sandbox: Sandbox) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    _vpn_on_this_mac(sandbox)
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    calls = sandbox.calls()
    assert f"dotenvx run -q -f .env -- {VPN_UP_CALL}" in calls
    assert f"compose-vpn {MADE_UP_VPN}" in calls


@pytest.mark.parametrize(
    "line", [None, f"{VPN_NAME}=", f'{VPN_NAME}=""'], ids=["absent", "empty", "empty-quoted"]
)
def test_up_without_a_vpn_address_publishes_on_the_loopback_only(
    sandbox: Sandbox, line: str | None
) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, *([line] if line else []))
    _vpn_on_this_mac(sandbox)
    # A value inherited from the shell never switches the route on: only .env does.
    result = sandbox.run("up", **{VPN_NAME: MADE_UP_VPN})
    assert result.returncode == 0, result.stderr
    calls = sandbox.calls()
    assert f"dotenvx run -q -f .env -- {UP_CALL}" in calls
    assert "compose-vpn unset" in calls
    assert [call for call in calls if "compose.dev.vpn.yaml" in call] == []


@pytest.mark.parametrize(
    "value",
    [
        ".".join(["0"] * 4),
        "192.0.2." + "10",
        "mac.example",
        MADE_UP_VPN.rsplit(".", 1)[0],
        MADE_UP_VPN.rsplit(".", 1)[0] + ".256",
        MADE_UP_VPN.replace(".20.", ".020.", 1),
        f"{MADE_UP_VPN} # a comment",
        "encrypted:MADEUP",
    ],
    ids=[
        "any-address",
        "outside-the-10-network",
        "host-name",
        "incomplete",
        "out-of-range",
        "leading-zero",
        "trailing-text",
        "encrypted",
    ],
)
def test_up_refuses_any_other_value(sandbox: Sandbox, value: str) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{value}"')
    _vpn_on_this_mac(sandbox, value)
    result = sandbox.run("up")
    assert result.returncode == 1
    assert result.stderr.strip() == VPN_REFUSED
    assert [call for call in sandbox.calls() if call.startswith("docker")] == []


def test_up_publishes_on_the_loopback_only_while_the_vpn_is_disconnected(
    sandbox: Sandbox,
) -> None:
    # The code on the Mac needs the loopback only; a disconnected VPN must not stop the work.
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    assert result.stderr.strip() == DISCONNECTED_NOTE
    calls = sandbox.calls()
    assert f"dotenvx run -q -f .env -- {UP_CALL}" in calls
    assert "compose-vpn unset" in calls


def test_up_finds_the_vpn_address_in_a_long_list_of_interfaces(sandbox: Sandbox) -> None:
    # The script runs with pipefail. A check that stops reading at the first match, while
    # ifconfig is still writing, would read a connected VPN as a disconnected one.
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    _vpn_on_this_mac(sandbox)
    (sandbox.state / "ifconfig-tail").write_text(
        "bridge9: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500\n" * 20000,
        encoding="utf-8",
    )
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    assert DISCONNECTED_NOTE not in result.stderr
    calls = sandbox.calls()
    assert f"dotenvx run -q -f .env -- {VPN_UP_CALL}" in calls
    assert f"compose-vpn {MADE_UP_VPN}" in calls


@pytest.mark.parametrize(
    ("connected", "running_on", "stderr"),
    [(True, ("15432", "13000"), ""), (False, (), DISCONNECTED_NOTE)],
    ids=["vpn-connected", "vpn-disconnected"],
)
def test_up_leaves_services_alone_on_the_addresses_set_in_env(
    sandbox: Sandbox, connected: bool, running_on: tuple[str, ...], stderr: str
) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    if connected:
        _vpn_on_this_mac(sandbox)
    _running(sandbox, *running_on)
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    assert result.stderr.strip() == stderr
    assert result.stdout.splitlines()[0] == "already running"
    assert [call for call in sandbox.calls() if call.startswith("docker compose")] == []


@pytest.mark.parametrize(
    ("in_env", "running_on", "message", "expected"),
    [
        (True, (), RESTARTING_BOTH, VPN_UP_CALL),
        (False, ("15432", "13000"), RESTARTING_LOOPBACK, UP_CALL),
    ],
    ids=["switched-on", "switched-off"],
)
def test_up_restarts_when_the_published_addresses_differ_from_env(
    sandbox: Sandbox, in_env: bool, running_on: tuple[str, ...], message: str, expected: str
) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, *([f'{VPN_NAME}="{MADE_UP_VPN}"'] if in_env else []))
    _vpn_on_this_mac(sandbox)
    _running(sandbox, *running_on)
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0] == message
    assert f"dotenvx run -q -f .env -- {expected}" in sandbox.calls()


def test_up_moves_running_services_to_the_loopback_while_the_vpn_is_disconnected(
    sandbox: Sandbox,
) -> None:
    # An address the Mac does not hold serves nobody. The next `up` with the VPN back
    # publishes on it again (switched-on above).
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    _running(sandbox, "15432", "13000")
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    assert result.stderr.strip() == DISCONNECTED_NOTE
    assert result.stdout.splitlines()[0] == RESTARTING_LOOPBACK
    calls = sandbox.calls()
    assert f"dotenvx run -q -f .env -- {UP_CALL}" in calls
    assert "compose-vpn unset" in calls


DOWN_CALL = "docker compose -f compose.dev.yaml down"


def test_down_needs_no_password(sandbox: Sandbox) -> None:
    # Review I2: Compose reads its whole file for every command, and ${…:?…} stopped `down`
    # whenever .env held no password.
    result = sandbox.run("down")
    assert result.returncode == 0, result.stderr
    calls = sandbox.calls()
    assert DOWN_CALL in calls
    assert "compose-passwords placeholders" in calls
    assert [call for call in calls if call.startswith("dotenvx")] == []


def test_a_confirmed_reset_needs_no_password(sandbox: Sandbox) -> None:
    # Review I2: the guide sends a person to `reset` exactly when .env has lost its passwords.
    result = sandbox.run("reset", "--yes-delete-data")
    assert result.returncode == 0, result.stderr
    calls = sandbox.calls()
    assert f"{DOWN_CALL} -v" in calls
    assert "compose-passwords placeholders" in calls
    assert [call for call in calls if call.startswith("dotenvx")] == []
    assert result.stdout.splitlines()[-1] == (
        "deleted the volumes govrag-dev_pgdata and govrag-dev_lgtm-data"
    )


def test_a_failed_reset_does_not_say_the_volumes_are_deleted(sandbox: Sandbox) -> None:
    (sandbox.state / "compose-fails").touch()
    result = sandbox.run("reset", "--yes-delete-data")
    assert result.returncode != 0
    assert "deleted the volumes" not in result.stdout


# --- the UI relay on the VPN address (plan 06-03, Task 2; D6-14) ------------------------------
# The script starts scripts/ui_relay.py with the project's interpreter, under the same three
# checks as the VPN route of the services. In the sandbox that interpreter is FAKE_RELAY_PYTHON:
# no test listens on any address, and the fixture ends every fake relay it started.

RELAY_CALL = f"relay-python -I scripts/ui_relay.py --listen {MADE_UP_VPN} --port 8501"
NOT_RUNNING = "ui relay: not running"
RELAY_FAILED_NOTE = "note: the UI relay did not start (is port 8501 in use on the VPN address?)"
RELAY_NEEDS_ENV_NOTE = "note: the UI relay needs the project's environment (uv sync --locked)"


def _relay_line(address: str, pid: int) -> str:
    return f"ui relay: {address}:8501 -> 127.0.0.1:8501 (pid {pid})"


def _relay_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("ui relay")]


def _pid_in_file(sandbox: Sandbox) -> int:
    text = sandbox.pid_file.read_text(encoding="utf-8")
    assert re.fullmatch(r"[0-9]+\n?", text), "the pid file holds a number and nothing else"
    return int(text)


def _up_with_relay(sandbox: Sandbox, address: str = MADE_UP_VPN) -> tuple[str, int]:
    """`up` with the VPN address in .env and on this Mac; its output, and the relay's pid."""
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{address}"')
    _vpn_on_this_mac(sandbox, address)
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    return result.stdout, _pid_in_file(sandbox)


def _relay_seen_by_compose(sandbox: Sandbox, call: str) -> str:
    """What the fake docker logged about the fake relay while it ran the given Compose call."""
    calls = sandbox.calls()
    after = calls[calls.index(call) :]
    return next(line for line in after if line.startswith("compose-relay"))


def test_relay_1_as_delivered_the_script_starts_no_relay_and_prints_what_it_did(
    sandbox: Sandbox,
) -> None:
    _write_lines(sandbox, *PASSWORD_LINES)
    _vpn_on_this_mac(sandbox)
    # A value inherited from the shell never starts the relay: only .env does.
    up = sandbox.run("up", **{VPN_NAME: MADE_UP_VPN})
    assert up.returncode == 0, up.stderr
    assert (up.stdout, up.stderr) == ("", "")
    _running(sandbox)
    status = sandbox.run("status")
    assert status.returncode == 0, status.stderr
    assert status.stdout == (sandbox.state / "ps").read_text(encoding="utf-8")
    assert status.stderr == ""
    assert sandbox.relay_calls() == []
    assert not (sandbox.root / "build").exists()


def test_relay_2_up_starts_the_relay_on_the_vpn_address(sandbox: Sandbox) -> None:
    stdout, pid = _up_with_relay(sandbox)
    assert sandbox.relay_calls() == [RELAY_CALL]
    assert stdout.splitlines()[-1] == _relay_line(MADE_UP_VPN, pid)
    assert _is_fake_relay(sandbox, pid)
    # The pid file is the only file the relay's start writes, and it names no address.
    assert [path.name for path in (sandbox.root / "build").iterdir()] == ["ui-relay.pid"]
    assert MADE_UP_VPN not in sandbox.pid_file.read_text(encoding="utf-8")


def test_relay_3_up_again_leaves_the_running_relay_alone(sandbox: Sandbox) -> None:
    _, pid = _up_with_relay(sandbox)
    _running(sandbox, "15432", "13000")
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "already running"
    assert lines[-1] == _relay_line(MADE_UP_VPN, pid)
    assert sandbox.relay_calls() == [RELAY_CALL]
    assert _is_fake_relay(sandbox, pid)


def test_relay_3_up_starts_a_missing_relay_while_the_services_already_run(
    sandbox: Sandbox,
) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    _vpn_on_this_mac(sandbox)
    _running(sandbox, "15432", "13000")
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "already running"
    assert sandbox.relay_calls() == [RELAY_CALL]
    assert lines[-1] == _relay_line(MADE_UP_VPN, _pid_in_file(sandbox))
    assert [call for call in sandbox.calls() if call.startswith("docker compose")] == []


def test_relay_3_a_relay_on_another_address_is_started_anew(sandbox: Sandbox) -> None:
    _, old_pid = _up_with_relay(sandbox)
    other = ".".join(["10", "20", "30", "41"])
    stdout, new_pid = _up_with_relay(sandbox, other)
    assert _gone_within(sandbox, old_pid)
    assert new_pid != old_pid
    assert sandbox.relay_calls() == [RELAY_CALL, RELAY_CALL.replace(MADE_UP_VPN, other)]
    assert stdout.splitlines()[-1] == _relay_line(other, new_pid)


def test_relay_4_no_relay_while_the_vpn_is_disconnected(sandbox: Sandbox) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    up = sandbox.run("up")
    assert up.returncode == 0, up.stderr
    assert up.stderr.strip() == DISCONNECTED_NOTE
    assert sandbox.relay_calls() == []
    assert not sandbox.pid_file.exists()
    status = sandbox.run("status")
    assert status.returncode == 0, status.stderr
    assert _relay_lines(status.stdout) == [NOT_RUNNING]


def test_relay_4_a_running_relay_stops_when_the_vpn_disconnects(sandbox: Sandbox) -> None:
    _, pid = _up_with_relay(sandbox)
    (sandbox.state / "vpn-address").unlink()
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    assert result.stderr.strip() == DISCONNECTED_NOTE
    assert _gone_within(sandbox, pid)
    assert not sandbox.pid_file.exists()
    assert _relay_lines(result.stdout) == [NOT_RUNNING]


@pytest.mark.parametrize(
    "value",
    [".".join(["0"] * 4), "192.0.2." + "10", MADE_UP_VPN.replace(".20.", ".020.", 1)],
    ids=["any-address", "outside-the-10-network", "leading-zero"],
)
def test_relay_5_an_invalid_vpn_value_fails_as_before_and_starts_no_relay(
    sandbox: Sandbox, value: str
) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{value}"')
    _vpn_on_this_mac(sandbox, value)
    result = sandbox.run("up")
    assert result.returncode == 1
    assert result.stderr.strip() == VPN_REFUSED
    assert sandbox.relay_calls() == []
    assert not sandbox.pid_file.exists()


def test_relay_6_up_stops_the_relay_once_env_has_no_vpn_value(sandbox: Sandbox) -> None:
    _, pid = _up_with_relay(sandbox)
    _write_lines(sandbox, *PASSWORD_LINES)
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    assert _gone_within(sandbox, pid)
    assert not sandbox.pid_file.exists()
    assert _relay_lines(result.stdout) == []


def test_relay_7_down_stops_the_relay_before_compose(sandbox: Sandbox) -> None:
    _, pid = _up_with_relay(sandbox)
    result = sandbox.run("down")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert _gone_within(sandbox, pid)
    assert not sandbox.pid_file.exists()
    assert _relay_seen_by_compose(sandbox, DOWN_CALL) == "compose-relay none"


def test_relay_7_down_without_a_relay_prints_no_error(sandbox: Sandbox) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    result = sandbox.run("down")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert DOWN_CALL in sandbox.calls()


def test_relay_7_a_confirmed_reset_stops_the_relay_and_an_unconfirmed_one_leaves_it(
    sandbox: Sandbox,
) -> None:
    _, pid = _up_with_relay(sandbox)
    unconfirmed = sandbox.run("reset")
    assert unconfirmed.returncode == 2
    assert _is_fake_relay(sandbox, pid)
    assert _pid_in_file(sandbox) == pid
    confirmed = sandbox.run("reset", "--yes-delete-data")
    assert confirmed.returncode == 0, confirmed.stderr
    assert _gone_within(sandbox, pid)
    assert not sandbox.pid_file.exists()
    assert _relay_seen_by_compose(sandbox, f"{DOWN_CALL} -v") == "compose-relay none"


@pytest.mark.parametrize("command", ["status", "down"])
def test_relay_8_a_stale_pid_file_is_removed_and_its_process_left_alone(
    sandbox: Sandbox, command: str
) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    other = subprocess.Popen(["/bin/sleep", "300"])
    try:
        for text in (f"{other.pid}\n", "not-a-pid\n"):
            sandbox.pid_file.parent.mkdir(exist_ok=True)
            sandbox.pid_file.write_text(text, encoding="utf-8")
            result = sandbox.run(command)
            assert result.returncode == 0, result.stderr
            assert result.stderr == ""
            assert not sandbox.pid_file.exists()
            with pytest.raises(subprocess.TimeoutExpired):
                other.wait(timeout=0.3)  # the process of the stale file was not signalled
            if command == "status":
                assert _relay_lines(result.stdout) == [NOT_RUNNING]
    finally:
        other.kill()
        other.wait(timeout=10)


# Processes whose command lines name the relay without being one (plan check W-03-2): a test run
# of the relay, a pager and a search; one even carries -I and --listen for another file.
NOT_A_RELAY = {
    "test-run": "python -m pytest tests/test_ui_relay.py -q",
    "test-file-with-the-options": (
        f"python -I tests/test_ui_relay.py --listen {MADE_UP_VPN} --port 8501"
    ),
    "pager": "less scripts/ui_relay.py",
    "search": "grep -n ui_relay.py --listen scripts/dev-services.sh",
}


@pytest.mark.parametrize("command_line", list(NOT_A_RELAY.values()), ids=list(NOT_A_RELAY))
def test_relay_8_a_process_that_only_names_the_relay_is_left_alone(
    sandbox: Sandbox, command_line: str
) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    # A sleep of the test that ps shows with the given command line.
    other = subprocess.Popen([command_line, "300"], executable="/bin/sleep")
    try:
        assert _command_of(other.pid) == f"{command_line} 300"
        for command in ("status", "down"):
            sandbox.pid_file.parent.mkdir(exist_ok=True)
            sandbox.pid_file.write_text(f"{other.pid}\n", encoding="utf-8")
            result = sandbox.run(command)
            assert result.returncode == 0, result.stderr
            assert result.stderr == ""
            assert not sandbox.pid_file.exists()
            with pytest.raises(subprocess.TimeoutExpired):
                other.wait(timeout=0.3)  # not signalled
            if command == "status":
                assert _relay_lines(result.stdout) == [NOT_RUNNING]
    finally:
        other.kill()
        other.wait(timeout=10)


def test_relay_the_fixture_ends_the_relay_named_in_the_pid_file(sandbox: Sandbox) -> None:
    # Plan check I-03-6: the clean-up reads the sandbox's own pid file, not only the fake's notes.
    _, pid = _up_with_relay(sandbox)
    (sandbox.state / "relay-pids").unlink()
    try:
        _end_fake_relays(sandbox)
        assert _gone_within(sandbox, pid, seconds=2.0)
    finally:
        if _is_fake_relay(sandbox, pid):
            os.kill(pid, signal.SIGTERM)


def test_relay_9_a_relay_that_does_not_start_is_a_note(sandbox: Sandbox) -> None:
    (sandbox.state / "relay-fails").touch()
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    _vpn_on_this_mac(sandbox)
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    assert f"dotenvx run -q -f .env -- {VPN_UP_CALL}" in sandbox.calls()
    assert result.stderr.strip() == RELAY_FAILED_NOTE
    assert sandbox.relay_calls() == [RELAY_CALL]
    assert not sandbox.pid_file.exists()
    assert _relay_lines(result.stdout) == [NOT_RUNNING]
    status = sandbox.run("status")
    assert _relay_lines(status.stdout) == [NOT_RUNNING]


def test_relay_9_without_the_project_environment_the_relay_is_a_note(sandbox: Sandbox) -> None:
    (sandbox.root / ".venv" / "bin" / "python").unlink()
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    _vpn_on_this_mac(sandbox)
    result = sandbox.run("up")
    assert result.returncode == 0, result.stderr
    assert f"dotenvx run -q -f .env -- {VPN_UP_CALL}" in sandbox.calls()
    assert result.stderr.strip() == RELAY_NEEDS_ENV_NOTE
    assert not sandbox.pid_file.exists()
    assert _relay_lines(result.stdout) == [NOT_RUNNING]


def test_relay_10_status_starts_nothing_and_stops_nothing(sandbox: Sandbox) -> None:
    _write_lines(sandbox, *PASSWORD_LINES, f'{VPN_NAME}="{MADE_UP_VPN}"')
    _vpn_on_this_mac(sandbox)
    before = sandbox.run("status")
    assert before.returncode == 0, before.stderr
    assert _relay_lines(before.stdout) == [NOT_RUNNING]
    assert sandbox.relay_calls() == []
    _, pid = _up_with_relay(sandbox)
    after = sandbox.run("status")
    assert after.returncode == 0, after.stderr
    assert _relay_lines(after.stdout) == [_relay_line(MADE_UP_VPN, pid)]
    assert sandbox.relay_calls() == [RELAY_CALL]
    assert _is_fake_relay(sandbox, pid)


SCRIPT_WORDS = ["secrets", "up", "status", "down", "reset"]


def test_relay_10_the_script_keeps_its_five_words() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    usage = text.split("cat >&2 <<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0].splitlines()
    assert usage[0] == (
        "usage: scripts/dev-services.sh secrets | up | status | down | reset --yes-delete-data"
    )
    assert re.findall(r"^  ([a-z]+)", "\n".join(usage[1:]), flags=re.MULTILINE) == SCRIPT_WORDS
    dispatcher = text.split('case "${1:-}" in\n', 1)[1].split("\nesac", 1)[0]
    patterns = re.findall(r"^  (\S[^)]*)\)$", dispatcher, flags=re.MULTILINE)
    words = [word.strip() for pattern in patterns for word in pattern.split("|")]
    assert sorted(words) == sorted([*SCRIPT_WORDS, "*"])
    # Plan check I-03-8: the criterion's grep counts five usage lines and two of the dispatcher.
    assert len(re.findall(r"^  (?:secrets|up|status|down|reset)\b", text, flags=re.MULTILINE)) == 7


def _usage_entries() -> dict[str, str]:
    """Each word of the usage text, and its description with the continuation lines joined."""
    text = SCRIPT.read_text(encoding="utf-8")
    usage = text.split("cat >&2 <<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0].splitlines()[1:]
    entries: dict[str, str] = {}
    word = ""
    for line in usage:
        match = re.match(r"^  ([a-z]+)", line)
        if match:
            word = match.group(1)
            entries[word] = line.strip()
        else:
            entries[word] += " " + line.strip()
    return entries


def test_relay_10_the_usage_and_the_header_say_what_the_vpn_setting_also_serves() -> None:
    # Plan check W-03-5: the VPN setting now also serves the page on port 8501, with no sign-in.
    entries = _usage_entries()
    assert [word for word in ("UI relay", "8501", "no sign-in") if word not in entries["up"]] == []
    assert "UI relay" in entries["status"]
    assert "UI relay" in entries["down"]
    header = SCRIPT.read_text(encoding="utf-8").split("\nset -euo pipefail", 1)[0]
    header = re.sub(r"\n#\s*", " ", header)
    assert [word for word in ("UI relay", "8501", "no sign-in") if word not in header] == []


# --- the real Compose command refuses to start without the passwords (ruling 108) -----------


@pytest.mark.docker
@pytest.mark.parametrize(
    ("flag", "extra"),
    [([], {"COMPOSE_DISABLE_ENV_FILE": "1"}), (["--env-file", "/dev/null"], {})],
    ids=["env-file-disabled", "env-file-empty"],
)
def test_compose_needs_both_passwords(
    base_env: dict[str, str], flag: list[str], extra: dict[str, str]
) -> None:
    command = ["docker", "compose", *flag, "-f", "compose.dev.yaml", "config", "--quiet"]
    refused = subprocess.run(
        command, cwd=ROOT, env=base_env | extra, capture_output=True, text=True, timeout=30
    )
    made_up = {"POSTGRES_PASSWORD": "made-up-0010", "GRAFANA_ADMIN_PASSWORD": "made-up-0011"}
    accepted = subprocess.run(
        command,
        cwd=ROOT,
        env=base_env | extra | made_up,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert refused.returncode != 0
    assert "run scripts/dev-services.sh secrets" in refused.stderr
    assert accepted.returncode == 0


# --- the real Compose command merges the VPN file as the script uses it -----------------------

MADE_UP_PASSWORDS = {"POSTGRES_PASSWORD": "made-up-0010", "GRAFANA_ADMIN_PASSWORD": "made-up-0011"}
BOTH_FILES = ["-f", "compose.dev.yaml", "-f", "compose.dev.vpn.yaml"]


@pytest.mark.docker
def test_the_vpn_file_adds_postgresql_and_grafana_on_that_address(
    base_env: dict[str, str],
) -> None:
    result = subprocess.run(
        ["docker", "compose", *BOTH_FILES, "config", "--format", "json"],
        cwd=ROOT,
        env=base_env | {"COMPOSE_DISABLE_ENV_FILE": "1", VPN_NAME: MADE_UP_VPN} | MADE_UP_PASSWORDS,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    services = json.loads(result.stdout)["services"]
    published = {
        name: sorted(
            (port.get("host_ip", ""), str(port["published"]), int(port["target"]))
            for port in service.get("ports", [])
        )
        for name, service in services.items()
    }
    assert published == {
        "postgres": sorted([("127.0.0.1", "15432", 5432), (MADE_UP_VPN, "15432", 5432)]),
        "lgtm": sorted(
            [
                ("127.0.0.1", "13000", 3000),
                (MADE_UP_VPN, "13000", 3000),
                ("127.0.0.1", "4317", 4317),
                ("127.0.0.1", "4318", 4318),
            ]
        ),
    }


@pytest.mark.docker
@pytest.mark.parametrize("extra", [{}, {VPN_NAME: ""}], ids=["unset", "empty"])
def test_the_vpn_file_refuses_to_work_without_the_address(
    base_env: dict[str, str], extra: dict[str, str]
) -> None:
    # An empty host part would publish on every address of the Mac.
    result = subprocess.run(
        ["docker", "compose", *BOTH_FILES, "config", "--quiet"],
        cwd=ROOT,
        env=base_env | {"COMPOSE_DISABLE_ENV_FILE": "1"} | MADE_UP_PASSWORDS | extra,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert f"{VPN_NAME} is not set" in result.stderr
