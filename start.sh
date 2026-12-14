#!/usr/bin/env bash
# GovRAG in one command: ./start.sh. It takes no argument, asks nothing and can be run again: on a
# package that runs, it changes nothing and prints the addresses again.
#   1. First of all: this folder must be a git checkout and git must run. The package script labels
#      its images with the commit and asks git which files it ignores.
#   2. Docker Desktop must be installed and running, with Compose v2; this script cannot install
#      it. dotenvx (version 1.49.0) and uv (version 0.7.21) are installed into ~/.local/bin when
#      they are missing, each with its official installer, and that folder is put on PATH for this
#      run. uv builds the images on the host, so it is there before the models are fetched.
#   3. Docker Model Runner is turned on through Docker Desktop's CLI when it is off. Without it
#      the package takes the CPU route, and an answer takes minutes. A PACKAGE_MODEL_ROUTE (runner,
#      cpu or endpoint) in the shell is used as given instead: then nothing is turned on, and the
#      route that .env holds stays as it is. A .env that names the endpoint route (your own model
#      server, see OPERATIONS.md) is used as given too: Model Runner is left as it is.
#   4. scripts/package.sh init runs only when .env lacks a value of the package. A stored secret is
#      never made again: a new database password would not fit the volume that already exists.
#   5. A .env that names the cpu route while Model Runner runs is switched to the runner route.
#   6. scripts/package.sh models, up and ingest. On a package that runs they find their work done:
#      no model is fetched, no page is embedded again, and no container is made again, unless the
#      images are of another commit: up builds them again then, and starts the package from them.
#      (up runs the two one-shot jobs proxy-cert and migrate once more, which keeps the certificate
#      and finds no migration, and ingest records one more run.)
#   7. It waits until the sign-in proxy answers, then prints the addresses. No secret is printed.
# Bash 3.2 (macOS /bin/bash) and later.
set -euo pipefail
cd "$(dirname "$0")"

PACKAGE=scripts/package.sh
PASSWORD_FILE=.env.reviewer-password
DOTENVX_VERSION=1.49.0
UV_VERSION=0.7.21
LOCAL_BIN=$HOME/.local/bin
DOCKER_DESKTOP=https://www.docker.com/products/docker-desktop/
UV_DOCS=https://docs.astral.sh/uv/getting-started/installation/

fail() { echo "error: $*" >&2; exit 1; }

# A plain value of .env without its quotes (empty when absent).
val() {
  local line
  line=$(grep -E "^$1=" .env 2>/dev/null | tail -n 1) || true
  line=${line#*=}
  line=${line#\"}
  printf '%s' "${line%\"}"
}

# Model Runner's own word is read, as package.sh reads it, not the exit status.
runner_running() {
  local out
  out=$(docker model status 2>/dev/null) || true
  [[ $out == *"Docker Model Runner is running"* ]]
}

# git has to run (a Mac without its developer tools has a stand-in at /usr/bin/git that does not),
# and this folder has to be the top of a checkout of its own: a copy of the files inside another
# repository would be labelled with that repository's commit.
check_git() {
  local top
  git --version >/dev/null 2>&1 ||
    fail "git is not installed or does not run (on a Mac: xcode-select --install). GovRAG is built from a git checkout: install git, clone the repository, and run ./start.sh in the clone."
  top=$(git rev-parse --show-cdup 2>/dev/null) && [[ -z $top ]] ||
    fail "this folder is not a git checkout (it has no .git of its own). Clone the repository with git, not as a ZIP download, and run ./start.sh in the clone."
}

# A PACKAGE_MODEL_ROUTE of the shell is used as given, so it has to be one that package.sh knows.
check_route_of_the_shell() {
  case ${PACKAGE_MODEL_ROUTE:-} in
    "" | runner | cpu | endpoint) ;;
    *) fail "PACKAGE_MODEL_ROUTE is \"$PACKAGE_MODEL_ROUTE\"; it must be runner, cpu or endpoint, or not set" ;;
  esac
}

check_docker() {
  command -v docker >/dev/null 2>&1 ||
    fail "Docker is not installed. GovRAG runs in Docker: get Docker Desktop at $DOCKER_DESKTOP, start it, and run ./start.sh again."
  docker compose version >/dev/null 2>&1 ||
    fail "Docker Compose v2 is missing (docker compose version fails). Update Docker Desktop, which includes it: $DOCKER_DESKTOP"
  docker info >/dev/null 2>&1 ||
    fail "Docker does not answer. Start Docker Desktop, wait until it is running, and run ./start.sh again. Get Docker Desktop at $DOCKER_DESKTOP"
}

# Both installers put their program into ~/.local/bin, which a Mac does not have on PATH, and the
# dotenvx installer wants the folder on PATH. It goes at the end: a program that is on PATH
# already stays the one that runs.
use_local_bin() {
  case ":$PATH:" in *":$LOCAL_BIN:"*) ;; *) PATH=$PATH:$LOCAL_BIN ;; esac
}

# The official installer reads its two flags after `sh -s --`, so that no path goes into the address
# that is fetched.
get_dotenvx() {
  command -v dotenvx >/dev/null 2>&1 && return 0
  echo "dotenvx is missing: installing version $DOTENVX_VERSION into ~/.local/bin with its official installer (https://dotenvx.sh)"
  curl -sfS https://dotenvx.sh | sh -s -- --version="$DOTENVX_VERSION" --directory="$LOCAL_BIN" ||
    fail "dotenvx $DOTENVX_VERSION was not installed. Install it by hand (https://dotenvx.sh) and run ./start.sh again."
  command -v dotenvx >/dev/null 2>&1 || fail "dotenvx is not found in ~/.local/bin after the install. Install dotenvx $DOTENVX_VERSION by hand (https://dotenvx.sh)."
}

# uv builds the two images on the host (uv export, uv build), so it has to be there before the
# models, which can take long to download. Its official installer is given the version in the
# address and the folder in UV_UNMANAGED_INSTALL, which also keeps it from editing the shell
# profiles and from writing a receipt: nothing but the programs lands on the machine.
get_uv() {
  command -v uv >/dev/null 2>&1 && return 0
  echo "uv is missing: installing version $UV_VERSION into ~/.local/bin with its official installer (https://astral.sh/uv); your shell profiles stay as they are, so put ~/.local/bin on your PATH to run uv yourself"
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | UV_UNMANAGED_INSTALL=$LOCAL_BIN sh ||
    fail "uv $UV_VERSION was not installed. Install it by hand ($UV_DOCS) and run ./start.sh again."
  command -v uv >/dev/null 2>&1 || fail "uv is not found in ~/.local/bin after the install. Install uv $UV_VERSION by hand ($UV_DOCS)."
}

# Succeeds when Model Runner runs, after turning it on if it was off. The command's answer is not
# trusted: Model Runner's status is read again, for up to a minute.
get_model_runner() {
  local i
  runner_running && return 0
  echo "Docker Model Runner is off: turning it on with docker desktop enable model-runner"
  if docker desktop enable model-runner >/dev/null 2>&1; then
    for i in $(seq 1 20); do
      if runner_running; then echo "Docker Model Runner is running"; return 0; fi
      sleep 3
    done
  fi
  echo "note: Docker Model Runner could not be turned on from here, so the package takes the CPU route and an answer takes minutes. For the fast route turn it on by hand (Docker Desktop, Settings, AI, \"Enable Docker Model Runner\") and run ./start.sh again."
  return 1
}

# Whether .env holds everything that init stores: the four secrets (encrypted) and the four plain
# values. init leaves a stored secret alone, but it is not a no-op (it may add a value), and a
# package that runs has no use for it.
env_ready() {
  local name
  for name in POSTGRES_PASSWORD GRAFANA_ADMIN_PASSWORD PACKAGE_SESSION_TOKEN PACKAGE_REVIEWER_HASH_B64; do
    grep -q -E "^$name=\"?encrypted:" .env 2>/dev/null || return 1
  done
  for name in PACKAGE_PUBLISHED_PORT PACKAGE_NAMES PACKAGE_EVIDENCE_DIR PACKAGE_MODEL_ROUTE; do
    [[ -n $(val "$name") ]] || return 1
  done
}

# The proxy has answered when a request without a login gets the login asked for (401), or the
# Grafana health page is served (200). curl's exit status is no answer: a refused connection is 000.
proxy_answers() {
  local code
  code=$(curl -ks -o /dev/null -w '%{http_code}' --max-time 5 "https://127.0.0.1:$1/grafana/api/health" || true)
  [[ $code == 401 || $code == 200 ]]
}

wait_for_proxy() {
  local tries=0
  until proxy_answers "$1"; do
    tries=$((tries + 1))
    [[ $tries -lt 120 ]] ||
      fail "the sign-in proxy does not answer on port $1 after 2 minutes. Look at: scripts/package.sh status"
    [[ $tries -gt 1 ]] || echo "waiting for the sign-in proxy on port $1"
    sleep 1
  done
}

# Host, port and route are the arguments. Only the file that holds the password is named.
print_block() {
  local base=https://$1:$2
  echo
  echo "GovRAG is running"
  printf '  %-12s %s\n' "Chat page" "$base/"
  printf '  %-12s %s\n' "" "sign in: user reviewer, password in $PASSWORD_FILE"
  printf '  %-12s %s\n' "" "the certificate is the package's own: accept the browser's warning"
  printf '  %-12s %s\n' "Grafana" "$base/grafana/"
  printf '  %-12s %s\n' "Dashboards" "Logs                 $base/grafana/d/rag-logs"
  printf '  %-12s %s\n' "" "Telemetry            $base/grafana/d/rag-telemetry"
  printf '  %-12s %s\n' "" "Simulated incidents  $base/grafana/d/doctoral-mock"
  printf '  %-12s %s\n' "Model route" "$3"
  printf '  %-12s %s\n' "Stop" "scripts/package.sh down"
  printf '  %-12s %s\n' "Tests" "uv run pytest"
  printf '  %-12s %s\n' "Evaluation" "scripts/package.sh evaluate functional  (or load; rewrites docs/evidence)"
}

[[ $# -eq 0 ]] || { echo "usage: ./start.sh (it takes no argument)" >&2; exit 2; }

check_git
check_route_of_the_shell
check_docker
use_local_bin
get_dotenvx
get_uv

# The route: the one that the shell names, as given; else the endpoint route when .env names it (the
# stored route is the person's own choice, never found); else it follows Model Runner: runner while
# it runs, cpu while it cannot be had.
from_shell=${PACKAGE_MODEL_ROUTE:-}
if [[ -n $from_shell ]]; then
  route=$from_shell
  echo "route: PACKAGE_MODEL_ROUTE=$route is set in the shell, so it is used as given: Docker Model Runner is left as it is, and the route in .env stays"
elif [[ $(val PACKAGE_MODEL_ROUTE) == endpoint ]]; then
  route=endpoint
  echo "route: .env names the endpoint route, so your own model server is used and Docker Model Runner is left as it is"
elif get_model_runner; then
  route=runner
else
  route=cpu
fi
export PACKAGE_MODEL_ROUTE=$route

if env_ready; then
  echo "init: .env holds every value of the package, left unchanged"
else
  echo "init: .env lacks a value of the package, running scripts/package.sh init"
  "$PACKAGE" init
fi
[[ -s $PASSWORD_FILE ]] ||
  fail "$PASSWORD_FILE is missing, so nobody could sign in. Delete PACKAGE_REVIEWER_HASH_B64 from .env and run ./start.sh again: init makes both again."

# A stored cpu route gives way to the fast one, unless the shell named a route. The cpu route's two
# model servers are not part of the runner route, and `up` leaves them as they are, so the package is
# stopped first: down removes every container of it and keeps every volume.
if [[ -z $from_shell && $route == runner && $(val PACKAGE_MODEL_ROUTE) == cpu ]]; then
  echo "route: .env names the cpu route and Docker Model Runner runs, so the runner route is stored now"
  dotenvx set PACKAGE_MODEL_ROUTE runner --plain -f .env >/dev/null 2>&1 || fail "dotenvx could not store PACKAGE_MODEL_ROUTE"
  [[ $(val PACKAGE_MODEL_ROUTE) == runner ]] || fail "dotenvx could not store PACKAGE_MODEL_ROUTE"
  "$PACKAGE" down
fi

# Model Runner pulls the chat model with its vision projector (17.99 GB) and then the embedding
# model (0.63 GB). The cpu route fetches the two files of deploy/models.json, 17.4 GB. The endpoint
# route fetches nothing: its models are on the server that .env names.
case $route in
  runner) size="about 19 GB" ;;
  endpoint) size= ;;
  *) size="about 17 GB" ;;
esac
if [[ -n $size ]]; then
  echo "models: the first run downloads $size of model files; a run that finds them only checks them"
else
  echo "models: the endpoint route downloads no model file"
fi
"$PACKAGE" models
"$PACKAGE" up
"$PACKAGE" ingest

# The shell wins over .env in package.sh, so these are the values the package runs with.
port=${PACKAGE_PUBLISHED_PORT:-$(val PACKAGE_PUBLISHED_PORT)}
names=${PACKAGE_NAMES:-$(val PACKAGE_NAMES)}
wait_for_proxy "$port"
print_block "${names%%,*}" "$port" "$route"
