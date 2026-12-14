"""scripts/package.sh against stand-in programs (Phase 6.1, minimal finish).

The script runs in a temporary git folder with made-up programs named docker, dotenvx, openssl and
uv first on PATH, so the real Docker, the real .env and the real secrets are never touched. The
tests read the calls it would make: the Compose command of each command, and what `init` prints
and writes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "package.sh"
MADE_UP_HASH = "$2a$12$" + "M" * 53
PROJECT_FILES = "-p govrag -f compose.yaml -f compose.front.yaml"
RUNNER_FILE = "-f compose.runner.yaml"
ENDPOINT_FILE = "-f compose.endpoint.yaml"
# What `down` and the listing name: every file of the package, whatever the route.
BARE_FILES = f"{PROJECT_FILES} {RUNNER_FILE} {ENDPOINT_FILE}"
CHAT = "govrag/gemma-4-26b-a4b-it:q4_k_m"
EMBED = "govrag/bge-m3:q8_0"
SECRET_NAMES = (
    "POSTGRES_PASSWORD",
    "GRAFANA_ADMIN_PASSWORD",
    "PACKAGE_SESSION_TOKEN",
    "PACKAGE_REVIEWER_HASH_B64",
)

FAKES = {
    # What a test can ask of the fake docker, by an environment variable of the run:
    # FAKE_NO_DAEMON (`docker info` fails), FAKE_NO_COMPOSE (`docker compose version` fails),
    # FAKE_RUN_FAIL (`docker run -d` fails), FAKE_CONNECT_FAIL (`docker network connect` fails),
    # FAKE_MISSING (an image the fake does not hold until it is built or pulled), FAKE_NCPU (the
    # CPUs Docker reports) and FAKE_IMAGE_REVISION (the revision label of the images it holds:
    # this folder's HEAD when it is not set, no label when it is empty). A build sets the label
    # to the revision it was told, and that stays the label.
    "docker": rf"""#!/bin/bash
echo "docker $*" >> "$FAKE_CALLS"
case "$1" in
  info)
    if [ -n "${{FAKE_NO_DAEMON:-}}" ]; then
      echo "failed to connect to the docker API: is the daemon running?" >&2
      exit 1
    fi
    printf '%s\n' "${{FAKE_NCPU-16}}"
    ;;
  image)
    case "${{!#}}" in *"${{FAKE_MISSING:-@none@}}"*) [ -e "$FAKE_STATE/fixed" ] || exit 1 ;; esac
    case " $* " in
      *" --format "*)
        if [ -e "$FAKE_STATE/built-revision" ]; then
          cat "$FAKE_STATE/built-revision"
        elif [ -n "${{FAKE_IMAGE_REVISION+set}}" ]; then
          printf '%s\n' "$FAKE_IMAGE_REVISION"
        else
          git rev-parse HEAD
        fi
        ;;
    esac
    ;;
  build)
    touch "$FAKE_STATE/fixed"
    for arg in "$@"; do
      case "$arg" in GOVRAG_REVISION=*) echo "${{arg#*=}}" > "$FAKE_STATE/built-revision" ;; esac
    done
    ;;
  pull) touch "$FAKE_STATE/fixed" ;;
  compose)
    if [ "${{2:-}}" = version ]; then
      if [ -n "${{FAKE_NO_COMPOSE:-}}" ]; then
        echo "docker: 'compose' is not a docker command." >&2
        exit 1
      fi
      echo "Docker Compose version v2.99.0"
      exit 0
    fi
    echo "env disable=${{COMPOSE_DISABLE_ENV_FILE:-unset}} stack=${{PACKAGE_STACK:-unset}}" \
      "port=${{PACKAGE_PUBLISHED_PORT:-unset}} evidence=${{PACKAGE_EVIDENCE_DIR:-unset}}" \
      "seed=${{PACKAGE_MODEL_SEED_DIR:-unset}}" \
      "database=${{POSTGRES_PASSWORD:-unset}}" \
      "llm_cpus=${{PACKAGE_LLM_CPUS:-unset}} embed_cpus=${{PACKAGE_EMBED_CPUS:-unset}}" \
      >> "$FAKE_CALLS"
    ;;
  run)
    case " $* " in
      *" -d "*)
        if [ -n "${{FAKE_RUN_FAIL:-}}" ]; then
          echo "docker: port is already allocated" >&2
          exit 125
        fi
        echo "0123456789ab"
        exit 0
        ;;
    esac
    cat > "$FAKE_STATE/hash-stdin"
    printf '%s\n' '{MADE_UP_HASH}'
    ;;
  network)
    if [ "${{2:-}}" = connect ] && [ -n "${{FAKE_CONNECT_FAIL:-}}" ]; then
      echo "Error response from daemon: network $3 not found" >&2
      exit 1
    fi
    ;;
  model) shift; exec "$(dirname "$0")/docker-model" "$@" ;;
  desktop) shift; exec "$(dirname "$0")/docker-desktop" "$@" ;;
esac
""",
    # `docker desktop ...`: FAKE_ENABLE says what `enable model-runner` does. ok (the default): it
    # succeeds and Model Runner runs from then on; fail: it exits 1; noop: it succeeds and nothing
    # runs; missing: there is no such command (a Docker without Docker Desktop's plugin).
    "docker-desktop": r"""#!/bin/bash
mode="${FAKE_ENABLE:-ok}"
if [ "$mode" = missing ]; then
  echo "docker: 'desktop' is not a docker command." >&2
  exit 1
fi
if [ "${1:-} ${2:-}" = "enable model-runner" ]; then
  case "$mode" in
    ok) touch "$FAKE_STATE/runner-on" ;;
    fail) echo "error: Docker Model Runner could not be enabled" >&2; exit 1 ;;
  esac
fi
""",
    # `docker model ...`: Model Runner runs when FAKE_RUNNER is set or `docker desktop enable
    # model-runner` has run (the file $FAKE_STATE/runner-on), its models are files of
    # $FAKE_STATE/models (the context size and the SHA-256 of the file), and its store is
    # blobs/sha256 of $FAKE_STORE, else of $HOME/.docker/models. `pull` finds the SHA-256 of a
    # reference in the lines "reference sha" of $FAKE_STATE/pull-sha.
    "docker-model": r"""#!/bin/bash
store="${FAKE_STORE:-$HOME/.docker/models}/blobs/sha256"
models="$FAKE_STATE/models"
key() { echo "$1" | tr '/:' '__'; }
case "$1" in
  status)
    if [ -n "${FAKE_RUNNER:-}" ] || [ -e "$FAKE_STATE/runner-on" ]; then
      printf 'Docker Model Runner is running\n\nBACKEND    STATUS\nllama.cpp  Running\n'
    else
      echo "Docker Model Runner is not running"
    fi
    ;;
  inspect)
    file="$models/$(key "$2")"
    if [ ! -e "$file" ]; then echo "error: model not found" >&2; exit 1; fi
    ctx=$(sed -n 's/^ctx=//p' "$file")
    if [ -n "$ctx" ]; then extra=$(printf ',\n    "context_size": %s' "$ctx"); else extra=; fi
    printf '{\n  "id": "made-up",\n  "config": {\n    "format": "gguf"%s\n  }\n}\n' "$extra"
    ;;
  package)
    shift
    gguf= from= ctx=
    while [ $# -gt 1 ]; do
      case "$1" in
        --gguf) gguf=$2; shift 2 ;;
        --from) from=$2; shift 2 ;;
        --context-size) ctx=$2; shift 2 ;;
        *) shift ;;
      esac
    done
    mkdir -p "$store" "$models"
    if [ -n "$gguf" ]; then
      sha=$(shasum -a 256 "$gguf" | cut -d ' ' -f 1)
      : > "$store/$sha"
    else
      sha=$(sed -n 's/^sha=//p' "$models/$(key "$from")")
    fi
    printf 'ctx=%s\nsha=%s\n' "$ctx" "$sha" > "$models/$(key "$1")"
    ;;
  pull)
    sha=$(awk -v ref="$2" '$1 == ref { print $2 }' "$FAKE_STATE/pull-sha" 2>/dev/null)
    if [ -z "$sha" ]; then echo "error: pull failed" >&2; exit 1; fi
    mkdir -p "$store" "$models"
    : > "$store/$sha"
    printf 'ctx=262144\nsha=%s\n' "$sha" > "$models/$(key "$2")"
    ;;
esac
""",
    "dotenvx": r"""#!/bin/bash
echo "dotenvx $1" >> "$FAKE_CALLS"
case "$1" in
  run) while [ "$1" != "--" ]; do shift; done; shift; exec "$@" ;;
  set)
    # As dotenvx 1.49.0 does: a missing file is reported, nothing is written, and the status is 0.
    if [ ! -e .env ]; then echo "[MISSING_ENV_FILE] missing .env file ($PWD/.env)"; exit 0; fi
    echo "$2=$3" >> "$FAKE_STATE/set-values"
    # A key that is there is replaced, as the real one does.
    { grep -v "^$2=" .env || true; } > "$FAKE_STATE/env-without"
    cat "$FAKE_STATE/env-without" > .env
    case " $* " in
      *" --plain "*) printf '%s="%s"\n' "$2" "$3" >> .env ;;
      *) printf '%s="encrypted:MADEUP"\n' "$2" >> .env ;;
    esac
    ;;
esac
""",
    "openssl": r"""#!/bin/bash
n=$(( $(cat "$FAKE_STATE/n" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$FAKE_STATE/n"
printf '%048x\n' "$n"
""",
    # FAKE_UV: fail exits 3; term sends the script that called it a SIGTERM, as a Ctrl-C would.
    "uv": r"""#!/bin/bash
echo "uv $*" >> "$FAKE_CALLS"
case "${FAKE_UV:-}" in
  fail) exit 3 ;;
  term) kill -TERM "$PPID" ;;
esac
exit 0
""",
    "sleep": '#!/bin/bash\necho "sleep $*" >> "$FAKE_CALLS"\n',
    # What curl is asked for in these scripts. The installer of https://dotenvx.sh is a stand-in
    # that reads the two flags of the real one, refuses a directory that is not on PATH as the real
    # one does, and puts the fake dotenvx there (FAKE_INSTALL_FAIL makes the download fail). The
    # installer of uv 0.7.21 is a stand-in that takes its folder from UV_UNMANAGED_INSTALL (or
    # UV_INSTALL_DIR), puts the fake uv there, and edits the shell profile of HOME unless it was
    # told not to, as the real one does (FAKE_UV_INSTALL_FAIL makes the download fail). Any other
    # address is a probe: it answers FAKE_HTTP (default 401), or 200 for /ready (FAKE_READY), and
    # the first FAKE_CURL_FAILS probes are refused (curl's exit status 7, the code 000).
    "curl": r"""#!/bin/bash
echo "curl $*" >> "$FAKE_CALLS"
url=${!#}
if [ "$url" = https://astral.sh/uv/0.7.21/install.sh ]; then
  if [ -n "${FAKE_UV_INSTALL_FAIL:-}" ]; then
    echo "curl: (22) The requested URL returned error: 404" >&2
    exit 22
  fi
  cat <<'STUB'
folder=${UV_UNMANAGED_INSTALL:-${UV_INSTALL_DIR:-$HOME/.local/bin}}
echo "uv-installer folder=$folder" >> "$FAKE_CALLS"
if [ -z "${UV_UNMANAGED_INSTALL:-}" ] && [ "${UV_NO_MODIFY_PATH:-0}" != 1 ]; then
  echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.profile"
fi
mkdir -p "$folder"
cp "$FAKE_STASH/uv" "$folder/uv"
chmod +x "$folder/uv"
echo "everything's installed!"
STUB
  exit 0
fi
if [ "$url" = https://dotenvx.sh ]; then
  if [ -n "${FAKE_INSTALL_FAIL:-}" ]; then
    echo "curl: (6) Could not resolve host: dotenvx.sh" >&2
    exit 6
  fi
  cat <<'STUB'
for arg in "$@"; do
  case $arg in
    --version=*) version=${arg#*=} ;;
    --directory=*) directory=${arg#*=} ;;
  esac
done
echo "installer version=$version directory=$directory" >> "$FAKE_CALLS"
case ":$PATH:" in
  *":$directory:"*) ;;
  *) echo "[INSTALLATION_FAILED] [$directory] is not in your PATH"; exit 1 ;;
esac
mkdir -p "$directory"
cp "$FAKE_STASH/dotenvx" "$directory/dotenvx"
chmod +x "$directory/dotenvx"
echo "installed ($version:$directory/dotenvx)"
STUB
  exit 0
fi
n=$(( $(cat "$FAKE_STATE/curl-n" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$FAKE_STATE/curl-n"
if [ "$n" -le "${FAKE_CURL_FAILS:-0}" ]; then
  printf '000'
  exit 7
fi
case "$url" in
  */ready) printf '%s' "${FAKE_READY:-200}" ;;
  *) printf '%s' "${FAKE_HTTP:-401}" ;;
esac
""",
}


class Sandbox:
    def __init__(self, root: Path, ignore: str) -> None:
        self.root = root
        (root / "scripts").mkdir()
        shutil.copy(SCRIPT, root / "scripts" / "package.sh")
        for name in (
            "compose.yaml",
            "compose.front.yaml",
            "compose.seed.yaml",
            "compose.runner.yaml",
            "compose.endpoint.yaml",
        ):
            shutil.copy(ROOT / name, root / name)
        (root / ".gitignore").write_text(ignore)
        (root / ".env").write_text('DOTENV_PUBLIC_KEY="made-up"\n')
        bin_dir = root / "bin"
        bin_dir.mkdir()
        for name, text in FAKES.items():
            program = bin_dir / name
            program.write_text(text)
            program.chmod(program.stat().st_mode | stat.S_IXUSR)
        (root / "home").mkdir()
        (root / "state").mkdir()
        # What the stand-in installers of dotenvx and uv put into the folder they are given.
        (root / "stash").mkdir()
        shutil.copy(bin_dir / "dotenvx", root / "stash" / "dotenvx")
        shutil.copy(bin_dir / "uv", root / "stash" / "uv")
        self.path = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        commit = ["-c", "user.email=a@b.c", "-c", "user.name=t", "commit", "-q", "--allow-empty"]
        subprocess.run(["git", *commit, "-m", "x"], cwd=root, check=True)
        self.calls = root / "calls.txt"
        self.calls.touch()

    def hermetic(self) -> None:
        """From now on a run finds the fakes and the system's own tools (/usr/bin and /bin) only,
        so that no real docker, dotenvx or uv can ever run, and `env bash` is the system's bash.
        git is the one tool that must be the real one: the system's own may be a stub that wants a
        licence agreed, so a program of the bin folder passes on to the git that is found now."""
        git = shutil.which("git")
        assert git, "git is needed"
        wrapper = self.root / "bin" / "git"
        wrapper.write_text(f'#!/bin/sh\nexec "{git}" "$@"\n')
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
        self.path = f"{self.root / 'bin'}{os.pathsep}/usr/bin{os.pathsep}/bin"

    def lacks_system_tool(self, name: str) -> bool:
        """Whether a hermetic run lacks the tool, so that a test of its absence can stand."""
        return shutil.which(name, path="/usr/bin:/bin") is None

    def execute(self, argv: list[str], **extra: str) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": self.path,
            "HOME": str(self.root / "home"),
            "FAKE_CALLS": str(self.calls),
            "FAKE_STATE": str(self.root / "state"),
            "FAKE_STASH": str(self.root / "stash"),
            **extra,
        }
        return subprocess.run(
            argv, cwd=self.root, env=env, capture_output=True, text=True, timeout=60
        )

    def run(self, *args: str, **extra: str) -> subprocess.CompletedProcess[str]:
        return self.execute(["bash", "scripts/package.sh", *args], **extra)

    def calls_text(self) -> str:
        return self.calls.read_text()

    def calls_of(self, prefix: str) -> list[str]:
        return [line for line in self.calls_text().splitlines() if line.startswith(prefix)]

    def hold(self, name: str, context: int | None, sha: str, store: Path | None = None) -> None:
        """Model Runner holds a model: its name, its context size (None: packaged without one),
        and its file in the store (the folder `store`, else ~/.docker/models of the sandbox)."""
        models = self.root / "state" / "models"
        models.mkdir(exist_ok=True)
        key = name.replace("/", "_").replace(":", "_")
        (models / key).write_text(f"ctx={'' if context is None else context}\nsha={sha}\n")
        blobs = (store or self.root / "home" / ".docker" / "models") / "blobs" / "sha256"
        blobs.mkdir(parents=True, exist_ok=True)
        (blobs / sha).write_text("")

    def manifest_of_made_up_files(self) -> dict[str, dict[str, str]]:
        """A deploy/models.json of the real two entries with the SHA-256 of two small files that
        sit in the seed folder, as the real ones do: <seed>/<path>."""
        manifest = json.loads((ROOT / "deploy" / "models.json").read_text())
        found = {}
        for entry in manifest["files"]:
            content = f"made-up content of {entry['file']}".encode()
            entry["sha256"] = hashlib.sha256(content).hexdigest()
            entry["bytes"] = len(content)
            seed_file = self.root / "home" / "seed" / entry["path"]
            seed_file.parent.mkdir(parents=True, exist_ok=True)
            seed_file.write_bytes(content)
            found[entry["file"]] = {**entry, "seed_file": str(seed_file)}
        (self.root / "deploy").mkdir(exist_ok=True)
        (self.root / "deploy" / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return found

    def use_manifest_of_the_repository(self) -> dict[str, dict[str, str]]:
        (self.root / "deploy").mkdir(exist_ok=True)
        shutil.copy(ROOT / "deploy" / "models.json", self.root / "deploy" / "models.json")
        manifest = json.loads((ROOT / "deploy" / "models.json").read_text())
        return {entry["file"]: entry for entry in manifest["files"]}

    def env_has(self, line: str) -> None:
        with (self.root / ".env").open("a") as env_file:
            env_file.write(line + "\n")


@pytest.fixture
def sandbox(tmp_path: Path) -> Sandbox:
    return Sandbox(tmp_path, (ROOT / ".gitignore").read_text())


def test_script_is_valid_bash_names_six_commands_and_holds_nothing_unsafe() -> None:
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    assert SCRIPT.stat().st_mode & stat.S_IXUSR
    text = SCRIPT.read_text()
    for forbidden in (
        "down -v",
        "--volumes",
        "prune",
        "set -x",
        "printenv",
        "compose config",
        "0.0.0.0",
        "10.0." + "0.",  # a private address
        "/Us" + "ers/",  # a home path
    ):
        assert forbidden not in text, forbidden
    usage = subprocess.run([str(SCRIPT)], capture_output=True, text=True)
    assert usage.returncode == 2
    assert "init | models | up [service...] | down | ingest [args...] | status" in usage.stderr


def test_each_command_runs_the_compose_call_the_plan_names(sandbox: Sandbox) -> None:
    (sandbox.root / "home" / "seed").mkdir()
    with (sandbox.root / ".env").open("a") as env_file:
        env_file.write('PACKAGE_MODEL_SEED_DIR="~/seed"\n')
    seed = str(sandbox.root / "home" / "seed")
    for command in (["up", "postgres", "llm"], ["ingest", "--limit", "3"], ["models"], ["down"]):
        done = sandbox.run(*command)
        assert done.returncode == 0, done.stderr
    calls = sandbox.calls_text()
    # Every call that needs a secret goes through dotenvx, with Compose's own .env reading off.
    assert "dotenvx run" in calls
    assert (
        f"docker compose {PROJECT_FILES} --profile package --profile ui up -d --pull never"
        " --wait --wait-timeout 1500 postgres llm" in calls
    )
    assert "env disable=1 stack=package port=8443 evidence=docs/evidence/package" in calls
    assert (sandbox.root / "docs" / "evidence" / "package").is_dir()
    assert f"{PROJECT_FILES} --profile package run --rm -T ingest ingest --limit 3" in calls
    # models: the seed folder is mounted through its own file, expanded from the ~ form.
    assert f"{PROJECT_FILES} -f compose.seed.yaml run --rm --no-deps model-fetch" in calls
    assert "model-verify modelfiles verify --full" in calls
    assert f"seed={seed}" in calls
    # down: the volumes stay, and no secret is needed.
    down = [line for line in calls.splitlines() if line.endswith(" down")]
    assert down == [f"docker compose {BARE_FILES} --profile * down"]
    assert " -v" not in down[0] and "--volumes" not in down[0]
    assert "database=unused" in calls
    # status: Compose's table has no header for Health, and Status already says "(healthy)".
    assert ".Health" not in calls
    assert "ps -a --format table {{.Service}}\\t{{.State}}\\t{{.Status}}" in calls


def test_images_are_built_or_pulled_only_when_missing_or_asked_for(sandbox: Sandbox) -> None:
    assert sandbox.run("up", "postgres").returncode == 0
    assert "docker build" not in sandbox.calls_text()
    assert "docker pull" not in sandbox.calls_text()
    # A pinned image of someone else that is missing is pulled once; nothing is built.
    done = sandbox.run("up", "postgres", FAKE_MISSING="llama.cpp")
    assert done.returncode == 0, done.stderr
    pulls = [c for c in sandbox.calls_text().splitlines() if c.startswith("docker pull")]
    assert len(pulls) == 1 and "ggml-org/llama.cpp:server-b" in pulls[0]
    assert "docker build" not in sandbox.calls_text()
    # GovRAG's own image, missing or asked for again, is one build under both names.
    (sandbox.root / "state" / "fixed").unlink()
    assert sandbox.run("up", "postgres", FAKE_MISSING="govrag-").returncode == 0
    assert sandbox.run("up", "postgres", PACKAGE_REBUILD="1").returncode == 0
    builds = [c for c in sandbox.calls_text().splitlines() if c.startswith("docker build")]
    assert len(builds) == 2
    assert all("-t govrag-app:local -t govrag-ui:local" in b for b in builds)
    assert all("GOVRAG_TREE=clean" in b and "GOVRAG_REVISION=" in b for b in builds)


def test_init_stores_once_prints_no_secret_and_writes_only_ignored_files(sandbox: Sandbox) -> None:
    first = sandbox.run("init")
    assert first.returncode == 0, first.stderr
    again = sandbox.run("init")
    assert again.returncode == 0, again.stderr
    shown = first.stdout + first.stderr + again.stdout + again.stderr
    assert not re.search(r"[0-9a-f]{40,}", shown)
    assert MADE_UP_HASH not in shown
    assert ".env.reviewer-password" in first.stdout
    env_text = (sandbox.root / ".env").read_text()
    for name in SECRET_NAMES:
        assert f'{name}="encrypted:' in env_text
    # The second run changed nothing: four secrets, each stored once.
    stored = (sandbox.root / "state" / "set-values").read_text()
    for name in SECRET_NAMES:
        assert stored.count(f"{name}=") == 1
    assert again.stdout.count("already stored, left unchanged") == 3
    # The sign-in password: a file of mode 0600 that git ignores. It reached Caddy on standard
    # input and appears in no argument of any call.
    password_file = sandbox.root / ".env.reviewer-password"
    assert stat.S_IMODE(password_file.stat().st_mode) == 0o600
    password = password_file.read_text().strip()
    assert (sandbox.root / "state" / "hash-stdin").read_text().strip() == password
    assert password not in sandbox.calls_text()
    check = ["git", "check-ignore", "-q", ".env.reviewer-password"]
    assert subprocess.run(check, cwd=sandbox.root).returncode == 0


def test_init_refuses_a_place_git_does_not_ignore(tmp_path: Path) -> None:
    box = Sandbox(tmp_path, "")
    done = box.run("init")
    assert done.returncode == 1
    assert "is not ignored by git" in done.stderr
    assert "dotenvx set" not in box.calls_text()
    assert not (tmp_path / ".env.reviewer-password").exists()


def test_init_in_a_fresh_clone_creates_env_before_it_stores_a_value(tmp_path: Path) -> None:
    # A fresh clone has no .env, and dotenvx writes nothing into a missing file.
    box = Sandbox(tmp_path, (ROOT / ".gitignore").read_text())
    (tmp_path / ".env").unlink()
    done = box.run("init")
    assert done.returncode == 0, done.stderr
    env_text = (tmp_path / ".env").read_text()
    assert 'PACKAGE_PUBLISHED_PORT="8443"' in env_text
    for name in SECRET_NAMES:
        assert f'{name}="encrypted:' in env_text


def test_each_model_servers_cpu_limit_is_the_smaller_of_eight_and_dockers(sandbox: Sandbox) -> None:
    """Docker refuses a CPU limit above its VM's CPU count; a fake `docker info` gives the count."""

    def limits(**extra: str) -> str:
        sandbox.calls.write_text("")
        assert sandbox.run("up", "postgres", **extra).returncode == 0
        found = re.search(r"llm_cpus=\S+ embed_cpus=\S+", sandbox.calls_text())
        assert found
        return found.group(0)

    assert limits(FAKE_NCPU="4") == "llm_cpus=4 embed_cpus=4"
    assert limits(FAKE_NCPU="8") == "llm_cpus=8 embed_cpus=8"
    assert limits(FAKE_NCPU="16") == "llm_cpus=8 embed_cpus=8"
    assert limits(FAKE_NCPU="") == "llm_cpus=8 embed_cpus=8"  # an answer that is no count
    # A value of the shell wins over the count, and so does a plain value of .env.
    assert limits(FAKE_NCPU="4", PACKAGE_EMBED_CPUS="3") == "llm_cpus=4 embed_cpus=3"
    with (sandbox.root / ".env").open("a") as env_file:
        env_file.write('PACKAGE_LLM_CPUS="2"\n')
    assert limits(FAKE_NCPU="16") == "llm_cpus=2 embed_cpus=8"


def test_the_wheel_is_built_online_and_the_export_stays_offline() -> None:
    """A uv of another series than the backend in pyproject.toml has to fetch that backend."""
    text = SCRIPT.read_text()
    (build,) = re.findall(r"^\s*uv build .*$", text, re.MULTILINE)
    assert "--wheel" in build and "--offline" not in build
    assert "uv export --frozen --offline" in text


# --- the model route (Phase 8) -----------------------------------------------------------------

CHAT_FILE = "gemma-4-26B-A4B-it-Q4_K_M.gguf"
EMBED_FILE = "bge-m3-q8_0.gguf"
CHAT_SOURCE = "hf.co/lmstudio-community/gemma-4-26B-A4B-it-GGUF:Q4_K_M"
EMBED_SOURCE = "hf.co/ggml-org/bge-m3-Q8_0-GGUF:Q8_0"


def _route_of(done: subprocess.CompletedProcess[str]) -> str:
    assert done.returncode == 0, done.stderr
    found = re.search(r"^model route: (\w+)$", done.stdout, re.MULTILINE)
    assert found, done.stdout
    return found.group(1)


def test_the_route_comes_from_the_shell_then_env_then_model_runners_state(sandbox: Sandbox) -> None:
    assert _route_of(sandbox.run("status")) == "cpu"
    assert _route_of(sandbox.run("status", FAKE_RUNNER="1")) == "runner"
    assert _route_of(sandbox.run("status", FAKE_RUNNER="1", PACKAGE_MODEL_ROUTE="cpu")) == "cpu"
    # A route that is named is taken as it is; a stale one is refused only where it would start
    # something.
    assert _route_of(sandbox.run("status", PACKAGE_MODEL_ROUTE="runner")) == "runner"
    sandbox.env_has('PACKAGE_MODEL_ROUTE="cpu"')
    assert _route_of(sandbox.run("status", FAKE_RUNNER="1")) == "cpu"
    assert _route_of(sandbox.run("status", PACKAGE_MODEL_ROUTE="runner")) == "runner"
    refused = sandbox.run("status", PACKAGE_MODEL_ROUTE="gpu")
    assert refused.returncode == 1
    assert "must be runner, cpu or endpoint" in refused.stderr


def _hint_lines(done: subprocess.CompletedProcess[str]) -> list[str]:
    """The lines of the output that name the way to the fast route."""
    assert done.returncode == 0, done.stderr
    return [line for line in done.stdout.splitlines() if "PACKAGE_MODEL_ROUTE=runner" in line]


def test_up_and_status_name_the_fast_route_once_when_a_cpu_route_is_named_and_model_runner_runs(
    sandbox: Sandbox,
) -> None:
    # init stored cpu while Model Runner was off, and Model Runner was turned on afterwards.
    sandbox.env_has('PACKAGE_MODEL_ROUTE="cpu"')
    for command in (["status"], ["up", "postgres"]):
        done = sandbox.run(*command, FAKE_RUNNER="1")
        assert _route_of(done) == "cpu"  # the route is unchanged and its line is intact
        (hint,) = _hint_lines(done)
        assert hint.startswith("note: ") and "Model Runner is running" in hint
        assert "in .env" in hint
        assert done.stdout.splitlines().count(hint) == 1
    # The shell can name the route, too.
    named_by_shell = sandbox.run("status", FAKE_RUNNER="1", PACKAGE_MODEL_ROUTE="cpu")
    assert len(_hint_lines(named_by_shell)) == 1


def test_no_line_about_the_fast_route_when_it_is_not_open_or_already_taken(
    sandbox: Sandbox,
) -> None:
    sandbox.env_has('PACKAGE_MODEL_ROUTE="cpu"')
    # Named cpu, Model Runner off: nothing to say.
    for command in (["status"], ["up", "postgres"]):
        assert _hint_lines(sandbox.run(*command)) == []
    # The runner route, named: nothing to say.
    sandbox.hold(CHAT, 32768, "1" * 64)
    sandbox.hold(EMBED, 8192, "2" * 64)
    for command in (["status"], ["up", "postgres"]):
        done = sandbox.run(*command, FAKE_RUNNER="1", PACKAGE_MODEL_ROUTE="runner")
        assert _route_of(done) == "runner" and _hint_lines(done) == []


def test_a_cpu_route_that_was_found_not_named_asks_model_runner_once_and_says_nothing(
    tmp_path: Path,
) -> None:
    # Nothing names the route and Model Runner is off: the route is cpu because of that answer, so
    # the hint has no reason to ask again.
    box = Sandbox(tmp_path, (ROOT / ".gitignore").read_text())
    for command in (["status"], ["up", "postgres"]):
        box.calls.write_text("")
        done = box.run(*command)
        assert _route_of(done) == "cpu" and _hint_lines(done) == []
        assert box.calls_of("docker model") == ["docker model status"]


def test_the_runner_route_adds_its_file_to_every_call_and_pulls_no_llama_image(
    sandbox: Sandbox,
) -> None:
    sandbox.hold(CHAT, 32768, "1" * 64)
    sandbox.hold(EMBED, 8192, "2" * 64)
    for command in (["up", "postgres"], ["ingest", "--limit", "3"], ["down"]):
        done = sandbox.run(*command, FAKE_RUNNER="1", FAKE_MISSING="llama.cpp")
        assert done.returncode == 0, done.stderr
    calls = sandbox.calls_text()
    assert (
        f"docker compose {PROJECT_FILES} {RUNNER_FILE} --profile package --profile ui up -d"
        " --pull never --wait --wait-timeout 1500 postgres" in calls
    )
    assert (
        f"{PROJECT_FILES} {RUNNER_FILE} --profile package run --rm -T ingest ingest --limit 3"
        in calls
    )
    assert f"docker compose {BARE_FILES} --profile * down" in calls
    # No llama.cpp container starts in this route, so its image is not fetched, though it is
    # missing.
    assert sandbox.calls_of("docker pull") == []
    # The cpu route's download and file check do not run here.
    assert "model-fetch" not in calls and "model-verify" not in calls


def test_the_cpu_route_adds_no_runner_file_to_what_it_starts_and_runs_no_docker_model(
    sandbox: Sandbox,
) -> None:
    (sandbox.root / "home" / "seed").mkdir()
    sandbox.env_has('PACKAGE_MODEL_SEED_DIR="~/seed"')
    for command in (["up", "postgres"], ["ingest"], ["models"]):
        assert sandbox.run(*command).returncode == 0
    calls = sandbox.calls_text().splitlines()
    # What starts something or runs a job names no runner file; only the listing that `up` ends
    # with (like `down`) names every file of the package, so that it sees what either route left.
    started = [c for c in calls if re.search(r" (up|run) ", c)]
    assert len(started) == 4 and not any("compose.runner.yaml" in c for c in started)
    (listing,) = [c for c in calls if " ps " in c]
    assert listing.startswith(f"docker compose {BARE_FILES} --profile * ps -a ")
    # Nothing names the route, so each command asks Model Runner for its state, and nothing more.
    assert calls.count("docker model status") == 3
    assert [c for c in calls if c.startswith("docker model ")] == ["docker model status"] * 3


def test_init_stores_the_route_it_finds_once_and_not_among_the_fixed_defaults(
    sandbox: Sandbox,
) -> None:
    first = sandbox.run("init", FAKE_RUNNER="1")
    assert first.returncode == 0, first.stderr
    assert "PACKAGE_MODEL_ROUTE=runner" in first.stdout
    assert sandbox.run("init").returncode == 0  # Model Runner is not running now
    env_text = (sandbox.root / ".env").read_text()
    assert env_text.count("PACKAGE_MODEL_ROUTE=") == 1
    assert 'PACKAGE_MODEL_ROUTE="runner"' in env_text
    assert _route_of(sandbox.run("status")) == "runner"  # the stored value wins over the state


def test_a_stored_route_that_has_gone_stale_stops_what_would_start_not_down_or_status(
    sandbox: Sandbox,
) -> None:
    sandbox.use_manifest_of_the_repository()
    sandbox.env_has('PACKAGE_MODEL_ROUTE="runner"')  # stored while Model Runner ran
    for command in (["models"], ["up", "postgres"], ["ingest"]):
        done = sandbox.run(*command)
        assert done.returncode == 1, command
        assert "Docker Model Runner is not running" in done.stderr
        assert "PACKAGE_MODEL_ROUTE=cpu" in done.stderr
    assert sandbox.calls_of("docker compose") == []
    assert sandbox.calls_of("docker model package") == []
    assert sandbox.run("down").returncode == 0
    assert _route_of(sandbox.run("status")) == "runner"


def test_runner_up_and_ingest_need_both_models_in_model_runner(sandbox: Sandbox) -> None:
    sandbox.hold(CHAT, 32768, "1" * 64)
    for command in (["up"], ["ingest"]):
        done = sandbox.run(*command, FAKE_RUNNER="1")
        assert done.returncode == 1, command
        assert f"Model Runner holds no model {EMBED}" in done.stderr
        assert "scripts/package.sh models" in done.stderr
    assert sandbox.calls_of("docker compose") == []


def test_runner_models_leaves_a_model_alone_that_is_there_with_its_file_and_context(
    sandbox: Sandbox,
) -> None:
    files = sandbox.use_manifest_of_the_repository()
    sandbox.hold(CHAT, 32768, files[CHAT_FILE]["sha256"])
    sandbox.hold(EMBED, 8192, files[EMBED_FILE]["sha256"])
    done = sandbox.run("models", FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    # The digests are those of the real manifest, read by the script.
    assert (
        f"{CHAT}: present, file {files[CHAT_FILE]['sha256'][:12]}..., context 32768" in done.stdout
    )
    assert (
        f"{EMBED}: present, file {files[EMBED_FILE]['sha256'][:12]}..., context 8192" in done.stdout
    )
    # No container, no image, no package and no download: the check is Model Runner and its store.
    calls = sandbox.calls_text()
    assert not any(word in calls for word in ("docker compose", "docker build", "docker pull"))
    assert sandbox.calls_of("docker model package") == []
    assert sandbox.calls_of("docker model pull") == []


def test_runner_models_sets_the_context_size_again_without_the_file(sandbox: Sandbox) -> None:
    files = sandbox.use_manifest_of_the_repository()
    sandbox.hold(CHAT, 8192, files[CHAT_FILE]["sha256"])  # as the first packaging left it
    sandbox.hold(EMBED, 8192, files[EMBED_FILE]["sha256"])
    done = sandbox.run("models", FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    assert sandbox.calls_of("docker model package") == [
        f"docker model package --from {CHAT} --context-size 32768 {CHAT}"
    ]
    assert f"{CHAT}: present with context 8192, packaged again with context 32768" in done.stdout
    assert sandbox.calls_of("docker model pull") == []
    again = sandbox.run("models", FAKE_RUNNER="1")
    assert again.returncode == 0 and f"{CHAT}: present, file " in again.stdout
    assert len(sandbox.calls_of("docker model package")) == 1


def test_runner_models_sets_a_context_size_on_a_model_that_was_packaged_without_one(
    sandbox: Sandbox,
) -> None:
    files = sandbox.use_manifest_of_the_repository()
    sandbox.hold(CHAT, None, files[CHAT_FILE]["sha256"])
    sandbox.hold(EMBED, 8192, files[EMBED_FILE]["sha256"])
    done = sandbox.run("models", FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    assert f"{CHAT}: present with context default, packaged again with context 32768" in done.stdout
    assert sandbox.calls_of("docker model package") == [
        f"docker model package --from {CHAT} --context-size 32768 {CHAT}"
    ]
    assert sandbox.calls_of("docker model pull") == []  # the file is there: nothing is fetched


def test_runner_models_packages_the_seed_files_after_their_sha256_and_then_finds_them(
    sandbox: Sandbox,
) -> None:
    files = sandbox.manifest_of_made_up_files()
    sandbox.env_has('PACKAGE_MODEL_SEED_DIR="~/seed"')
    done = sandbox.run("models", FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    assert sandbox.calls_of("docker model package") == [
        f"docker model package --gguf {files[CHAT_FILE]['seed_file']} --context-size 32768 {CHAT}",
        f"docker model package --gguf {files[EMBED_FILE]['seed_file']} --context-size 8192 {EMBED}",
    ]
    assert sandbox.calls_of("docker model pull") == []
    assert f"{CHAT}: checking {CHAT_FILE} in the seed folder" in done.stdout
    assert f"{EMBED}: file {files[EMBED_FILE]['sha256'][:12]}... is in Model Runner's store" in (
        done.stdout
    )
    again = sandbox.run("models", FAKE_RUNNER="1")
    assert again.returncode == 0, again.stderr
    assert again.stdout.count(": present, file ") == 2
    assert len(sandbox.calls_of("docker model package")) == 2


def test_runner_models_gives_docker_model_package_an_absolute_path_for_a_relative_seed_folder(
    sandbox: Sandbox,
) -> None:
    files = sandbox.manifest_of_made_up_files()
    sandbox.env_has('PACKAGE_MODEL_SEED_DIR="home/seed"')  # relative to the repository
    done = sandbox.run("models", FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    first = sandbox.calls_of("docker model package")[0]
    assert first.startswith(f"docker model package --gguf {files[CHAT_FILE]['seed_file']} ")


def test_runner_models_refuses_a_seed_file_that_is_not_the_one_of_the_manifest(
    sandbox: Sandbox,
) -> None:
    files = sandbox.manifest_of_made_up_files()
    Path(files[CHAT_FILE]["seed_file"]).write_bytes(b"another file")
    sandbox.env_has('PACKAGE_MODEL_SEED_DIR="~/seed"')
    done = sandbox.run("models", FAKE_RUNNER="1")
    assert done.returncode == 1
    assert f"{CHAT_FILE} in the seed folder is not the file of deploy/models.json" in done.stderr
    assert files[CHAT_FILE]["sha256"] in done.stderr
    assert sandbox.calls_of("docker model package") == []
    assert sandbox.calls_of("docker model pull") == []


def test_runner_models_pulls_from_hugging_face_when_the_seed_folder_lacks_a_file(
    sandbox: Sandbox,
) -> None:
    files = sandbox.manifest_of_made_up_files()
    (sandbox.root / "home" / "empty").mkdir()
    sandbox.env_has('PACKAGE_MODEL_SEED_DIR="~/empty"')
    chat_sha, embed_sha = files[CHAT_FILE]["sha256"], files[EMBED_FILE]["sha256"]
    (sandbox.root / "state" / "pull-sha").write_text(
        f"{CHAT_SOURCE} {chat_sha}\n{EMBED_SOURCE} {embed_sha}\n"
    )
    done = sandbox.run("models", FAKE_RUNNER="1")
    assert done.returncode == 0, done.stderr
    assert sandbox.calls_of("docker model pull") == [
        f"docker model pull {CHAT_SOURCE}",
        f"docker model pull {EMBED_SOURCE}",
    ]
    assert sandbox.calls_of("docker model package") == [
        f"docker model package --from {CHAT_SOURCE} --context-size 32768 {CHAT}",
        f"docker model package --from {EMBED_SOURCE} --context-size 8192 {EMBED}",
    ]
    assert f"{CHAT}: pulling {CHAT_SOURCE} from Hugging Face" in done.stdout


def test_runner_models_fails_when_what_it_pulled_is_not_the_file_of_the_manifest(
    sandbox: Sandbox,
) -> None:
    files = sandbox.manifest_of_made_up_files()
    (sandbox.root / "state" / "pull-sha").write_text(f"{CHAT_SOURCE} {'f' * 64}\n")
    done = sandbox.run("models", FAKE_RUNNER="1")
    assert done.returncode == 1
    assert f"{CHAT}: the file with SHA-256 {files[CHAT_FILE]['sha256']} is not in" in done.stderr
    assert "~/.docker/models/blobs/sha256" in done.stderr
    # The message names both causes, and a way out of the first: the store is elsewhere on this
    # machine, or the file that was pulled is not the one pinned in deploy/models.json.
    assert "PACKAGE_RUNNER_STORE" in done.stderr and "PACKAGE_MODEL_ROUTE=cpu" in done.stderr
    assert "is not the one pinned in deploy/models.json" in done.stderr
    # A pull that fails stops the step, too, with Model Runner's own word kept.
    (sandbox.root / "state" / "pull-sha").write_text("")
    failed = sandbox.run("models", FAKE_RUNNER="1")
    assert failed.returncode == 1 and "docker model pull failed" in failed.stderr


def test_runner_models_looks_in_the_store_that_package_runner_store_names(
    sandbox: Sandbox,
) -> None:
    files = sandbox.use_manifest_of_the_repository()
    chat_sha, embed_sha = files[CHAT_FILE]["sha256"], files[EMBED_FILE]["sha256"]
    (sandbox.root / "state" / "pull-sha").write_text(
        f"{CHAT_SOURCE} {chat_sha}\n{EMBED_SOURCE} {embed_sha}\n"
    )
    elsewhere = sandbox.root / "elsewhere"  # Model Runner's files are not in ~/.docker/models
    # Where the script does not look, the file of the pull is missing, and the message says how to
    # name the folder.
    lost = sandbox.run("models", FAKE_RUNNER="1", FAKE_STORE=str(elsewhere))
    assert lost.returncode == 1
    assert "~/.docker/models/blobs/sha256" in lost.stderr and "PACKAGE_RUNNER_STORE" in lost.stderr
    # A folder that is named, and has no such file, is the one that the message shows.
    empty = sandbox.root / "empty"
    wrong = sandbox.run(
        "models", FAKE_RUNNER="1", FAKE_STORE=str(elsewhere), PACKAGE_RUNNER_STORE=str(empty)
    )
    assert wrong.returncode == 1
    assert f"is not in {empty}/blobs/sha256" in wrong.stderr
    assert "~/.docker/models" not in wrong.stderr
    # Named right, the script finds the files there: the first model is present from the failed
    # runs, the second one is pulled and found at once.
    found = sandbox.run(
        "models", FAKE_RUNNER="1", FAKE_STORE=str(elsewhere), PACKAGE_RUNNER_STORE=str(elsewhere)
    )
    assert found.returncode == 0, found.stderr
    assert f"{CHAT}: present, file {chat_sha[:12]}..., context 32768" in found.stdout
    assert f"{EMBED}: file {embed_sha[:12]}... is in Model Runner's store" in found.stdout
    assert not (sandbox.root / "home" / ".docker" / "models" / "blobs").exists()


def test_runner_models_finds_a_model_that_is_there_in_the_store_that_it_is_told(
    sandbox: Sandbox,
) -> None:
    files = sandbox.use_manifest_of_the_repository()
    elsewhere = sandbox.root / "elsewhere"
    sandbox.hold(CHAT, 32768, files[CHAT_FILE]["sha256"], store=elsewhere)
    sandbox.hold(EMBED, 8192, files[EMBED_FILE]["sha256"], store=elsewhere)
    done = sandbox.run("models", FAKE_RUNNER="1", PACKAGE_RUNNER_STORE=str(elsewhere))
    assert done.returncode == 0, done.stderr
    assert done.stdout.count(": present, file ") == 2
    assert sandbox.calls_of("docker model pull") == []
    assert sandbox.calls_of("docker model package") == []


def test_runner_models_names_a_seed_folder_that_is_not_a_folder(sandbox: Sandbox) -> None:
    sandbox.use_manifest_of_the_repository()
    sandbox.env_has('PACKAGE_MODEL_SEED_DIR="~/missing"')
    done = sandbox.run("models", FAKE_RUNNER="1")
    assert done.returncode == 1
    assert "PACKAGE_MODEL_SEED_DIR does not name a folder" in done.stderr


# --- evaluate: the two measurement runs against the package --------------------------------------


def _image_of(compose_file: str) -> str:
    found = re.search(r"^\s*image:\s*(\S+)", (ROOT / compose_file).read_text(), re.MULTILINE)
    assert found
    return found.group(1)


FORWARDER = "govrag-measure-forward"
API_URL = "http://127.0.0.1:8010"
FORWARD_RUN = (
    f"docker run -d --name {FORWARDER} -p 127.0.0.1:8010:8010 {_image_of('compose.runner.yaml')}"
    " caddy reverse-proxy --from :8010 --to http://api:8000 --change-host-header"
)
FORWARD_CONNECT = f"docker network connect govrag_app {FORWARDER}"
FORWARD_REMOVE = f"docker rm -f {FORWARDER}"
# --frozen: a fresh clone has no .venv, so uv installs the locked dependencies on first use,
# and uv.lock is never changed.
EVALUATE = "uv run --frozen python scripts/evaluate.py"


@pytest.fixture
def measure(sandbox: Sandbox) -> Sandbox:
    """A sandbox for `evaluate`: it finds the fakes and the system's tools only, and no dotenvx at
    all, since the runs need no secret."""
    sandbox.hermetic()
    (sandbox.root / "bin" / "dotenvx").unlink()
    return sandbox


def _forwarder_calls(box: Sandbox) -> list[str]:
    """What `evaluate` asked of docker about the forwarder, and of uv, in order."""
    wanted = ("docker rm", "docker run", "docker network", "uv ")
    return [line for line in box.calls_text().splitlines() if line.startswith(wanted)]


def test_usage_names_evaluate_on_a_second_line_and_leaves_the_first_line_alone() -> None:
    done = subprocess.run([str(SCRIPT)], capture_output=True, text=True)
    first, second = done.stderr.splitlines()
    # The first line is the one that the first test of this file pins. tests/test_delivery.py reads
    # the commands from the script's cmd_ functions and only needs that a usage line exists.
    commands = "init | models | up [service...] | down | ingest [args...] | status"
    assert first == f"usage: scripts/package.sh {commands}"
    assert second.split() == ["scripts/package.sh", "evaluate", "functional|load", "[args...]"]


def test_evaluate_runs_the_script_on_the_host_through_a_forwarder_that_it_removes(
    measure: Sandbox,
) -> None:
    done = measure.run("evaluate", "functional")
    assert done.returncode == 0, done.stderr
    assert _forwarder_calls(measure) == [
        FORWARD_REMOVE,  # a forwarder that a run which was killed left behind
        FORWARD_RUN,
        FORWARD_CONNECT,
        f"{EVALUATE} functional --api {API_URL}",
        FORWARD_REMOVE,
    ]
    # The image is the one that compose.runner.yaml names, not a second copy of its digest.
    assert _image_of("compose.runner.yaml").startswith("caddy:2-alpine@sha256:")
    # The script waits for the API behind the forwarder before it starts the run.
    (probe,) = measure.calls_of("curl")
    assert probe.endswith(f"{API_URL}/ready")
    # No secret is read: neither dotenvx nor Compose runs.
    assert measure.calls_of("dotenvx") == [] and measure.calls_of("docker compose") == []


def test_evaluate_load_adds_its_concurrency_and_every_extra_argument_goes_on(
    measure: Sandbox,
) -> None:
    for args in (["load"], ["load", "--out", "elsewhere"], ["functional", "--rejudge"]):
        assert measure.run("evaluate", *args).returncode == 0
    assert measure.calls_of("uv ") == [
        f"{EVALUATE} load --api {API_URL} --concurrency 4",
        f"{EVALUATE} load --api {API_URL} --concurrency 4 --out elsewhere",
        f"{EVALUATE} functional --api {API_URL} --rejudge",
    ]


def test_evaluate_removes_the_forwarder_when_the_script_fails_and_keeps_its_exit_status(
    measure: Sandbox,
) -> None:
    done = measure.run("evaluate", "load", FAKE_UV="fail")
    assert done.returncode == 3
    evaluation = f"{EVALUATE} load --api {API_URL} --concurrency 4"
    assert _forwarder_calls(measure)[-2:] == [evaluation, FORWARD_REMOVE]


def test_evaluate_removes_the_forwarder_when_it_is_stopped_from_outside(measure: Sandbox) -> None:
    done = measure.run("evaluate", "functional", FAKE_UV="term")  # the fake sends SIGTERM
    assert done.returncode == 143
    assert _forwarder_calls(measure)[-1] == FORWARD_REMOVE


def test_evaluate_stops_with_a_clear_line_when_the_forwarder_cannot_start(measure: Sandbox) -> None:
    done = measure.run("evaluate", "functional", FAKE_RUN_FAIL="1")
    assert done.returncode == 1
    assert "127.0.0.1:8010" in done.stderr
    assert measure.calls_of("uv ") == []
    assert _forwarder_calls(measure)[-1] == FORWARD_REMOVE


def test_evaluate_names_the_start_when_the_package_network_is_not_there(measure: Sandbox) -> None:
    done = measure.run("evaluate", "functional", FAKE_CONNECT_FAIL="1")
    assert done.returncode == 1
    assert "govrag_app" in done.stderr and "./start.sh" in done.stderr
    assert measure.calls_of("uv ") == []
    assert _forwarder_calls(measure)[-1] == FORWARD_REMOVE


def test_evaluate_gives_up_when_the_api_does_not_answer_behind_the_forwarder(
    measure: Sandbox,
) -> None:
    done = measure.run("evaluate", "functional", FAKE_CURL_FAILS="999")
    assert done.returncode == 1
    assert "does not answer" in done.stderr and f"{API_URL}/ready" in done.stderr
    assert measure.calls_of("sleep")  # it waited, a bounded number of times
    assert len(measure.calls_of("sleep")) <= 60
    assert measure.calls_of("uv ") == []
    assert _forwarder_calls(measure)[-1] == FORWARD_REMOVE


def test_evaluate_waits_for_the_api_and_then_runs(measure: Sandbox) -> None:
    done = measure.run("evaluate", "functional", FAKE_CURL_FAILS="3")
    assert done.returncode == 0, done.stderr
    assert len(measure.calls_of("curl")) == 4 and len(measure.calls_of("sleep")) == 3
    assert measure.calls_of("uv ") == [f"{EVALUATE} functional --api {API_URL}"]


def test_evaluate_says_so_when_uv_is_missing_and_starts_no_container(measure: Sandbox) -> None:
    if not measure.lacks_system_tool("uv"):
        pytest.skip("uv is among the system's own tools here")
    (measure.root / "bin" / "uv").unlink()
    done = measure.run("evaluate", "functional")
    assert done.returncode == 1
    assert "uv is not installed" in done.stderr
    assert "./start.sh" in done.stderr and "https://docs.astral.sh/uv/" in done.stderr
    assert measure.calls_of("docker") == []


@pytest.mark.parametrize("args", [(), ("other",), ("functional-ish",)])
def test_evaluate_needs_functional_or_load_and_starts_no_container(
    measure: Sandbox, args: tuple[str, ...]
) -> None:
    done = measure.run("evaluate", *args)
    assert done.returncode == 2
    assert "evaluate functional|load" in done.stderr
    assert measure.calls_of("docker") == []


def test_dotenvx_in_the_local_bin_folder_is_found_though_the_folder_is_not_on_path(
    sandbox: Sandbox,
) -> None:
    """start.sh installs dotenvx into ~/.local/bin, which a Mac does not have on PATH, and then
    tells the reader to run scripts/package.sh down: the script has to find it there."""
    sandbox.hermetic()
    (sandbox.root / "bin" / "dotenvx").unlink()
    done = sandbox.run("down")
    assert done.returncode == 1 and "dotenvx is not installed" in done.stderr
    local = sandbox.root / "home" / ".local" / "bin"
    local.mkdir(parents=True)
    shutil.copy(sandbox.root / "stash" / "dotenvx", local / "dotenvx")
    done = sandbox.run("down")
    assert done.returncode == 0, done.stderr
    assert any(call.endswith(" down") for call in sandbox.calls_of("docker compose"))


def test_uv_in_the_local_bin_folder_is_found_by_evaluate_though_the_folder_is_not_on_path(
    measure: Sandbox,
) -> None:
    """start.sh installs uv into ~/.local/bin, which a Mac does not have on PATH, and prints
    scripts/package.sh evaluate as the way to measure: the script has to find uv there."""
    if not measure.lacks_system_tool("uv"):
        pytest.skip("uv is among the system's own tools here")
    (measure.root / "bin" / "uv").unlink()
    done = measure.run("evaluate", "functional")
    assert done.returncode == 1 and "uv is not installed" in done.stderr
    local = measure.root / "home" / ".local" / "bin"
    local.mkdir(parents=True)
    shutil.copy(measure.root / "stash" / "uv", local / "uv")
    done = measure.run("evaluate", "functional")
    assert done.returncode == 0, done.stderr
    assert measure.calls_of("uv ") == [f"{EVALUATE} functional --api {API_URL}"]


def test_uv_in_the_local_bin_folder_builds_the_images_though_the_folder_is_not_on_path(
    sandbox: Sandbox,
) -> None:
    """The build of GovRAG's two images runs uv export and uv build on the host."""
    if not sandbox.lacks_system_tool("uv"):
        pytest.skip("uv is among the system's own tools here")
    sandbox.hermetic()
    (sandbox.root / "bin" / "uv").unlink()
    done = sandbox.run("up", "postgres", FAKE_MISSING="govrag-")
    assert done.returncode != 0 and "docker build" not in sandbox.calls_text()
    local = sandbox.root / "home" / ".local" / "bin"
    local.mkdir(parents=True)
    shutil.copy(sandbox.root / "stash" / "uv", local / "uv")
    done = sandbox.run("up", "postgres", FAKE_MISSING="govrag-")
    assert done.returncode == 0, done.stderr
    assert [c for c in sandbox.calls_of("uv ") if c.startswith(("uv export", "uv build"))]
    assert "docker build" in sandbox.calls_text()


# --- an image of another commit is built again --------------------------------------------------

OTHER_COMMIT = "5fcaa028d3314b0ce889de334a0ca7aa2b68a9d8"
LABEL_QUERY = (
    "docker image inspect --format "
    '{{index .Config.Labels "org.opencontainers.image.revision"}} govrag-app:local'
)


def _head(box: Sandbox) -> str:
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=box.root, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def _builds(box: Sandbox) -> list[str]:
    return [c for c in box.calls_text().splitlines() if c.startswith("docker build")]


def _building(done: subprocess.CompletedProcess[str]) -> list[str]:
    """The lines that say a build starts, and why."""
    return [line for line in done.stdout.splitlines() if line.startswith("building ")]


def test_up_reads_the_revision_label_of_the_image_and_builds_nothing_when_it_is_the_head(
    sandbox: Sandbox,
) -> None:
    done = sandbox.run("up", "postgres")
    assert done.returncode == 0, done.stderr
    assert LABEL_QUERY in sandbox.calls_text()
    assert _builds(sandbox) == [] and _building(done) == []


@pytest.mark.parametrize(
    ("extra", "why"),
    [
        (
            {"FAKE_IMAGE_REVISION": OTHER_COMMIT},
            "govrag-app:local was built from 5fcaa02, HEAD is {}",
        ),
        ({"FAKE_IMAGE_REVISION": ""}, "govrag-app:local has no revision label, HEAD is {}"),
        ({"FAKE_MISSING": "govrag-"}, "govrag-app:local is not on this machine"),
        ({"PACKAGE_REBUILD": "1"}, "PACKAGE_REBUILD is set"),
    ],
    ids=["another-commit", "no-label", "missing", "asked-for"],
)
def test_up_builds_when_the_images_are_missing_asked_for_or_of_another_commit_and_says_why(
    sandbox: Sandbox, extra: dict[str, str], why: str
) -> None:
    head = _head(sandbox)
    done = sandbox.run("up", "postgres", **extra)
    assert done.returncode == 0, done.stderr
    (line,) = _building(done)
    building = "building govrag-app:local and govrag-ui:local from this tree (clean)"
    assert line == f"{building}: {why.format(head[:7])}"
    (build,) = _builds(sandbox)
    assert "-t govrag-app:local -t govrag-ui:local" in build and f"GOVRAG_REVISION={head}" in build
    # The label that the build gave is the one that the next `up` reads: nothing is built again.
    sandbox.calls.write_text("")
    again = sandbox.run(
        "up", "postgres", **{k: v for k, v in extra.items() if k != "PACKAGE_REBUILD"}
    )
    assert again.returncode == 0, again.stderr
    assert _builds(sandbox) == [] and _building(again) == []


def test_up_builds_once_when_a_rebuild_is_asked_for_and_the_label_differs_too(
    sandbox: Sandbox,
) -> None:
    done = sandbox.run("up", "postgres", PACKAGE_REBUILD="1", FAKE_IMAGE_REVISION=OTHER_COMMIT)
    assert done.returncode == 0, done.stderr
    assert len(_builds(sandbox)) == 1
    (line,) = _building(done)
    assert line.endswith("PACKAGE_REBUILD is set")


@pytest.mark.parametrize("command", [("up", "postgres"), ("ingest",), ("models",)])
def test_every_command_that_starts_the_image_builds_it_again_when_it_is_of_another_commit(
    sandbox: Sandbox, command: tuple[str, ...]
) -> None:
    done = sandbox.run(*command, FAKE_IMAGE_REVISION=OTHER_COMMIT)
    assert done.returncode == 0, done.stderr
    assert len(_builds(sandbox)) == 1 and len(_building(done)) == 1


@pytest.mark.parametrize("command", ["status", "down"])
def test_status_and_down_never_build(sandbox: Sandbox, command: str) -> None:
    done = sandbox.run(command, FAKE_IMAGE_REVISION=OTHER_COMMIT)
    assert done.returncode == 0, done.stderr
    assert _builds(sandbox) == []
