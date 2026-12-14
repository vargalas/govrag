#!/usr/bin/env bash
# GovRAG development services (Phases 2 to 6): PostgreSQL with pgvector, and Grafana LGTM.
# Every port is published on 127.0.0.1. On the owner's Mac, DEV_SERVICES_VPN_ADDRESS in .env
# also publishes PostgreSQL and Grafana on that address of the private VPN, through
# compose.dev.vpn.yaml. Under the same checks, `up`
# also starts the UI relay, scripts/ui_relay.py, from that address and port 8501 to the page on
# 127.0.0.1:8501; `down` and `reset` stop it, and `status` reports it (D6-14). The page itself,
# like every GovRAG server, binds 127.0.0.1 only. It has no sign-in until Phase 6.1, so anyone on
# the VPN can use it; the owner accepted that on 2026-12-13.
# The script pulls nothing and prints no secret. Written for bash 3.2 (macOS) and later.
set -euo pipefail
cd "$(dirname "$0")/.."

COMPOSE_FILE=compose.dev.yaml
VPN_FILE=compose.dev.vpn.yaml
VPN_NAME=DEV_SERVICES_VPN_ADDRESS
COMPOSE_FILES=(-f "$COMPOSE_FILE")
VPN_ACTIVE=
PROJECT_FILTER=label=com.docker.compose.project=govrag-dev
PORTS=(15432 13000 4317 4318)
# Each password, and the data volume that was created with it.
SECRETS=(POSTGRES_PASSWORD:govrag-dev_pgdata GRAFANA_ADMIN_PASSWORD:govrag-dev_lgtm-data)
# The UI relay. It runs with the project's own interpreter: `uv run` could resolve the lock
# again. The pid file holds the pid only; the relay's address is read from its command line.
RELAY_SCRIPT=scripts/ui_relay.py
RELAY_PID_FILE=build/ui-relay.pid
RELAY_PORT=8501
RELAY_PYTHON=.venv/bin/python

# Compose reads .env by itself, and .env holds encrypted text: only dotenvx supplies the values.
export COMPOSE_DISABLE_ENV_FILE=1
# dotenvx keeps a value the shell already holds; the values in .env must win.
unset POSTGRES_USER POSTGRES_DB POSTGRES_PASSWORD GRAFANA_ADMIN_PASSWORD DEV_SERVICES_VPN_ADDRESS

usage() {
  cat >&2 <<'EOF'
usage: scripts/dev-services.sh secrets | up | status | down | reset --yes-delete-data
  secrets                  generate the two passwords into .env, encrypted, if they are absent
  up                       start PostgreSQL and Grafana LGTM on 127.0.0.1, and on the VPN
                           address .env sets while this Mac holds it, and wait until healthy;
                           running services are restarted when those addresses change. On that
                           address the UI relay also serves the page of port 8501, which has no
                           sign-in: anyone on the VPN can use it
  status                   show the project's containers and the UI relay
  down                     stop the UI relay, and stop and remove the containers; the data
                           volumes stay
  reset --yes-delete-data  stop and remove the containers, and delete the two data volumes
EOF
  exit 2
}

fail() {
  echo "error: $*" >&2
  exit 1
}

DOCKER_DOWN="Docker is not running (or not installed). Start Docker Desktop and run this again."

docker_running() {
  docker info >/dev/null 2>&1
}

# A password counts as stored only when .env holds it encrypted. An empty NAME= line, as in
# .env.example, is no password.
stored() {
  grep -q -E "^$1=\"?encrypted:" .env 2>/dev/null
}

# A value typed into .env by hand, not encrypted. Its text is never shown.
plain_text() {
  ! stored "$1" && grep -q -E "^$1=\"?[^\"[:space:]]" .env 2>/dev/null
}

plain_text_error() {
  echo "$1 is in .env as plain text. Encrypt it with dotenvx encrypt -f .env -k $1."
}

compose() {
  dotenvx run -q -f .env -- docker compose "${COMPOSE_FILES[@]}" "$@"
}

# The VPN address from .env. It is an address, not a secret, so it is stored as plain text.
# Empty when .env does not set it. The last line counts, and one pair of quotes is removed.
vpn_setting() {
  local line
  line=$(grep -E "^${VPN_NAME}=" .env 2>/dev/null | tail -n 1) || true
  line=${line#*=}
  line=${line#\"}
  line=${line%\"}
  printf '%s' "$line"
}

# An address of the 10 network, written as Docker reads it: no leading zeros, each part <= 255.
vpn_address_valid() {
  local re='^10\.(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,2})$' i
  [[ $1 =~ $re ]] || return 1
  for i in 1 2 3; do
    ((BASH_REMATCH[i] <= 255)) || return 1
  done
}

# The whole list is read first: under pipefail, a grep that stops at the first match while
# ifconfig still writes would fail the check.
on_this_mac() {
  local interfaces
  interfaces=$(ifconfig 2>/dev/null) || true
  [[ $interfaces == *"inet $1 "* ]]
}

# 127.0.0.1 always; the VPN address too when .env sets it and this Mac holds it now. Any other
# value stops the script. A disconnected VPN does not: the code on the Mac needs the loopback only.
choose_addresses() {
  local value
  value=$(vpn_setting)
  [[ -n $value ]] || return 0
  vpn_address_valid "$value" \
    || fail "$VPN_NAME in .env must be a 10.x.x.x address in plain text, as .env.example shows. Nothing was started."
  if on_this_mac "$value"; then
    VPN_ACTIVE=$value
    export DEV_SERVICES_VPN_ADDRESS=$value
    COMPOSE_FILES+=(-f "$VPN_FILE")
  else
    echo "note: $value is not on this Mac now (is the VPN connected?); publishing on 127.0.0.1 only" >&2
  fi
}

# The host addresses other than 127.0.0.1 that the running containers are published on.
published_elsewhere() {
  docker ps --filter "$PROJECT_FILTER" --format '{{.Ports}}' \
    | { grep -o -E '([0-9]{1,3}\.){3}[0-9]{1,3}:[0-9]+(-[0-9]+)?->' || true; } \
    | sed 's/:.*//' | { grep -v -x -F 127.0.0.1 || true; } | sort -u | paste -s -d ' ' -
}

# Stopping and deleting need no password. Compose still reads its whole file, where ${…:?…} would
# stop it, so it gets made-up values; nothing is created with them.
compose_without_secrets() {
  POSTGRES_PASSWORD=unused GRAFANA_ADMIN_PASSWORD=unused docker compose -f "$COMPOSE_FILE" "$@"
}

# Whether the process is the UI relay: its command line is the start line of start_relay, the
# interpreter, -I, then scripts/ui_relay.py --listen. A command line that only names the script,
# such as a test run's, an editor's or a pager's, is not the relay.
relay_running() {
  local command re="^[[:space:]]*[^[:space:]]*[Pp]ython[0-9.]* -I ${RELAY_SCRIPT//./[.]} --listen "
  command=$(ps -p "$1" -o command= 2>/dev/null) || return 1
  [[ $command =~ $re ]]
}

# The pid of the running UI relay, or nothing. The pid file is trusted only while its process is
# a relay, so a pid the system gave to another process is never signalled; a stale file is removed.
relay_pid() {
  local pid=
  [[ -f $RELAY_PID_FILE ]] || return 0
  pid=$(cat "$RELAY_PID_FILE" 2>/dev/null) || true
  if [[ $pid =~ ^[1-9][0-9]*$ ]] && relay_running "$pid"; then
    printf '%s' "$pid"
  else
    rm -f "$RELAY_PID_FILE"
  fi
}

# The address the relay with this pid listens on, read from its command line.
relay_address() {
  local command
  command=$(ps -p "$1" -o command= 2>/dev/null) || true
  command=${command#* --listen }
  printf '%s' "${command%% *}"
}

# Ends the relay and removes its pid file; quiet when none runs.
stop_relay() {
  local pid tries=0
  pid=$(relay_pid)
  if [[ -n $pid ]]; then
    kill "$pid" 2>/dev/null || true
    while relay_running "$pid" && ((tries < 50)); do
      sleep 0.1
      tries=$((tries + 1))
    done
    if relay_running "$pid"; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$RELAY_PID_FILE"
}

# Starts the relay on VPN_ACTIVE, which choose_addresses set only after its three checks. One
# that runs on that address is left alone, one on another address is stopped first. A relay that
# does not start is a note: the services stay up, as with a disconnected VPN.
start_relay() {
  local pid
  pid=$(relay_pid)
  if [[ -n $pid && $(relay_address "$pid") == "$VPN_ACTIVE" ]]; then
    return 0
  fi
  stop_relay
  if [[ ! -x $RELAY_PYTHON ]]; then
    echo "note: the UI relay needs the project's environment (uv sync --locked)" >&2
    return 0
  fi
  mkdir -p "$(dirname "$RELAY_PID_FILE")"
  nohup "$RELAY_PYTHON" -I "$RELAY_SCRIPT" --listen "$VPN_ACTIVE" --port "$RELAY_PORT" \
    </dev/null >/dev/null 2>&1 &
  echo "$!" >"$RELAY_PID_FILE"
  sleep 0.5
  if [[ -z $(relay_pid) ]]; then
    echo "note: the UI relay did not start (is port $RELAY_PORT in use on the VPN address?)" >&2
  fi
}

# The relay follows the services: on the VPN address while they are published there.
sync_relay() {
  if [[ -n $VPN_ACTIVE ]]; then
    start_relay
  else
    stop_relay
  fi
}

cmd_secrets() {
  local pair name volume value docker_checked=
  # Refuse before anything is changed.
  for pair in "${SECRETS[@]}"; do
    name=${pair%%:*}
    volume=${pair#*:}
    if plain_text "$name"; then
      fail "$(plain_text_error "$name") Nothing was changed."
    fi
    if stored "$name"; then
      continue
    fi
    # Without Docker the volume cannot be checked, and a new password could miss existing data.
    if [[ -z $docker_checked ]]; then
      docker_running || fail "$DOCKER_DOWN Nothing was changed."
      docker_checked=1
    fi
    if docker volume inspect "$volume" >/dev/null 2>&1; then
      fail "the volume $volume exists but .env has no $name. A new password would not match the data. Nothing was changed."
    fi
  done
  for pair in "${SECRETS[@]}"; do
    name=${pair%%:*}
    if stored "$name"; then
      echo "$name: already stored, left unchanged"
      continue
    fi
    value=$(openssl rand -hex 24)
    [[ $value =~ ^[0-9a-f]{48}$ ]] || fail "openssl did not return a password for $name"
    if ! dotenvx set "$name" "$value" -f .env >/dev/null 2>&1; then
      fail "dotenvx could not store $name"
    fi
    value=
    stored "$name" || fail "$name was not stored encrypted"
    echo "$name: generated and stored encrypted"
  done
}

cmd_up() {
  local pair name image running healthy port
  for pair in "${SECRETS[@]}"; do
    name=${pair%%:*}
    if plain_text "$name"; then
      fail "$(plain_text_error "$name") Nothing was started."
    fi
    stored "$name" || fail "$name is not stored in .env - run scripts/dev-services.sh secrets"
  done
  choose_addresses
  docker_running || fail "$DOCKER_DOWN Nothing was started."
  for image in $(sed -n 's/^[[:space:]]*image:[[:space:]]*//p' "$COMPOSE_FILE"); do
    docker image inspect "$image" >/dev/null 2>&1 \
      || fail "the image $image is not on this machine. This script pulls nothing."
  done
  running=$(docker ps -q --filter "$PROJECT_FILTER" | wc -l | tr -d ' ')
  healthy=$(docker ps -q --filter "$PROJECT_FILTER" --filter health=healthy | wc -l | tr -d ' ')
  if [[ $running -eq 2 && $healthy -eq 2 ]]; then
    if [[ $(published_elsewhere) == "$VPN_ACTIVE" ]]; then
      echo "already running"
      sync_relay
      cmd_status
      return
    fi
    # Compose recreates the containers whose published addresses change; the data stays.
    if [[ -n $VPN_ACTIVE ]]; then
      echo "restarting: publishing on 127.0.0.1 and $VPN_ACTIVE"
    else
      echo "restarting: publishing on 127.0.0.1 only"
    fi
  fi
  if [[ $running -eq 0 ]]; then
    command -v lsof >/dev/null || fail "lsof is not on PATH; the free ports cannot be checked"
    for port in "${PORTS[@]}"; do
      if [[ -n $(lsof -nP -iTCP:"$port" -sTCP:LISTEN 2>/dev/null) ]]; then
        fail "port $port is in use by another program. Nothing was started."
      fi
    done
  fi
  compose up -d --pull never --wait --wait-timeout 240
  sync_relay
  cmd_status
}

# The relay's line follows the table: its address when it runs, "not running" when .env sets a
# VPN address and none runs, and nothing when .env sets none.
cmd_status() {
  local pid
  docker ps -a --filter "$PROJECT_FILTER" --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
  pid=$(relay_pid)
  if [[ -n $pid ]]; then
    echo "ui relay: $(relay_address "$pid"):$RELAY_PORT -> 127.0.0.1:$RELAY_PORT (pid $pid)"
  elif [[ -n $(vpn_setting) ]]; then
    echo "ui relay: not running"
  fi
}

cmd_down() {
  stop_relay
  compose_without_secrets down
}

cmd_reset() {
  stop_relay
  compose_without_secrets down -v
  echo "deleted the volumes govrag-dev_pgdata and govrag-dev_lgtm-data"
}

case "${1:-}" in
  secrets | up | status | down)
    [[ $# -eq 1 ]] || usage
    "cmd_$1"
    ;;
  reset)
    [[ $# -eq 2 && $2 == --yes-delete-data ]] || usage
    cmd_reset
    ;;
  *)
    usage
    ;;
esac
