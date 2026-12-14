#!/usr/bin/env bash
# GovRAG Docker package, minimal finish (Phase 6.1). Commands:
#   init                 once: make the four secrets and the sign-in password, store the plain values
#   models               get the two model files where the route needs them, and check them
#   up [service...]      build or pull what is missing, then start the package (or the named services);
#                        the two images are built again from the tree when PACKAGE_REBUILD=1 and when
#                        their revision label is not the tree's HEAD, so that the commits of a git pull
#                        do not start as old code; one line says why
#   down                 stop and remove the containers; every volume stays
#   ingest [args...]     index the corpus (starts the database and the model server it needs)
#   status               the containers, their health, the model route and the page's address
#   evaluate functional|load [args...]
#                        run scripts/evaluate.py on the host against the package, through a
#                        forwarder container that is removed afterwards. It needs uv, which installs
#                        the locked dependencies on first use and never changes uv.lock, and it
#                        rewrites the recorded evidence of docs/evidence.
# The model route, PACKAGE_MODEL_ROUTE, is runner, cpu or endpoint. runner serves the two models from
# Docker Desktop's Model Runner, which runs llama.cpp on the host's GPU; cpu runs them in llama.cpp
# containers, which on a Mac cannot use the GPU. When no value is given, runner is taken if
# `docker model status` reports Model Runner running, else cpu; init stores the one it finds. A cpu
# route that is named while Model Runner runs gets one line about it from up and status. The runner
# route looks for Model Runner's files in ~/.docker/models; PACKAGE_RUNNER_STORE, read from the
# shell only, names the folder where this machine keeps them.
# endpoint serves them from a model server of your own that speaks the OpenAI API. It is never taken
# on its own: the shell or .env has to name it. It needs PACKAGE_CHAT_URL, PACKAGE_CHAT_MODEL,
# PACKAGE_EMBED_URL and PACKAGE_EMBED_MODEL; PACKAGE_CHAT_KEY and PACKAGE_EMBED_KEY are for a server
# that wants a key (stored encrypted in .env, handed to Compose by dotenvx, never read or printed
# here), and PACKAGE_CHAT_REASONING_EFFORT for one whose model thinks before it answers. It starts
# no model container and no gateway and downloads no model file; compose.endpoint.yaml gives the
# API and the ingest job the one network with a route out.
# The four secrets and the plain values live in .env, stored through dotenvx. The page's sign-in
# password goes to .env.reviewer-password. Git ignores both; only that file's path is ever printed.
# Compose never reads .env itself. Bash 3.2 (macOS) and later.
set -euo pipefail
cd "$(dirname "$0")/.."
# start.sh installs dotenvx and uv into ~/.local/bin, which a Mac does not have on PATH: look last.
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) PATH=$PATH:$HOME/.local/bin ;; esac

PROJECT=govrag
APP_IMAGE=govrag-app:local
UI_IMAGE=govrag-ui:local
CADDY=caddy:2-alpine@sha256:5f5c8640aae01df9654968d946d8f1a56c497f1dd5c5cda4cf95ab7c14d58648
PASSWORD_FILE=.env.reviewer-password
FILES=(-f compose.yaml -f compose.front.yaml)
RUNNER_FILE=compose.runner.yaml
ENDPOINT_FILE=compose.endpoint.yaml
# The forwarder of `evaluate`: the package publishes only its sign-in proxy, and scripts/evaluate.py
# accepts only 127.0.0.1, so this container publishes the API there while a run lasts.
FORWARDER=govrag-measure-forward
FORWARD_PORT=8010
DEFAULTS=(PACKAGE_PUBLISHED_PORT=8443 "PACKAGE_NAMES=localhost,127.0.0.1" PACKAGE_EVIDENCE_DIR=docs/evidence/package)
# Where Docker Desktop's Model Runner keeps what it holds: a file is a blob named by its SHA-256.
# Docker documents no command that shows the folder, so this is its default place on a Mac. A
# machine that keeps it elsewhere (Windows, under WSL2) names the folder in PACKAGE_RUNNER_STORE.
RUNNER_STORE=${PACKAGE_RUNNER_STORE:-$HOME/.docker/models}
# The name that Model Runner gives each file of deploy/models.json, and the context size it is
# packaged with. Model Runner's llama.cpp has four slots that share one cache of that size, so the
# chat model gets four times 8,192 tokens: at 8,192, four requests of 3,000 tokens made at once all
# failed with "Context size has been exceeded". The size packaged with a model survives an unload;
# one set by docker model configure is dropped by it. compose.runner.yaml names the same two models.
RUNNER_MODELS=(
  "gemma-4-26B-A4B-it-Q4_K_M.gguf govrag/gemma-4-26b-a4b-it:q4_k_m 32768"
  "bge-m3-q8_0.gguf govrag/bge-m3:q8_0 8192"
)

# Compose would read .env as encrypted text: only dotenvx supplies the values. dotenvx keeps a value
# the shell already holds, so the secrets' names are unset first and .env wins.
export COMPOSE_DISABLE_ENV_FILE=1
unset POSTGRES_PASSWORD GRAFANA_ADMIN_PASSWORD PACKAGE_REVIEWER_HASH_B64 PACKAGE_SESSION_TOKEN

fail() { echo "error: $*" >&2; exit 1; }
stored() { grep -q -E "^$1=\"?encrypted:" .env 2>/dev/null; } # its text is never shown
usage() {
  echo "usage: scripts/package.sh init | models | up [service...] | down | ingest [args...] | status" >&2
  echo "       scripts/package.sh evaluate functional|load [args...]" >&2
  exit 2
}

# A plain value of .env without quotes (empty when absent); NAME from the shell, else .env, else the
# default, exported for Compose.
val() {
  local line
  line=$(grep -E "^$1=" .env 2>/dev/null | tail -n 1) || true
  line=${line#*=}
  line=${line#\"}
  printf '%s' "${line%\"}"
}
setting() {
  local v=${!1:-}
  [[ -n $v ]] || v=$(val "$1")
  export "$1=${v:-$2}"
}

checks() {
  command -v dotenvx >/dev/null || fail "dotenvx is not installed (curl -sfS https://dotenvx.sh | sh)"
  docker info >/dev/null 2>&1 || fail "Docker is not running. Start Docker Desktop and run this again."
}

# Whether Docker Model Runner reports itself running. Its text is read, not its exit status, and
# the output is taken whole first, so that grep leaving early cannot fail the pipeline.
runner_running() {
  local out
  out=$(docker model status 2>/dev/null) || true
  [[ $out == *"Docker Model Runner is running"* ]]
}

# The route: PACKAGE_MODEL_ROUTE from the shell, else .env, else what Model Runner's state says.
# The runner and the endpoint route add their Compose file to every call that starts or runs
# something. ROUTE_NAMED is set when the shell or .env gave the route, and empty when Model Runner's
# state decided it.
route() {
  setting PACKAGE_MODEL_ROUTE ""
  ROUTE_NAMED=1
  [[ -n $PACKAGE_MODEL_ROUTE ]] || { PACKAGE_MODEL_ROUTE=$(detect_route); ROUTE_NAMED=; }
  case $PACKAGE_MODEL_ROUTE in
    runner) FILES+=(-f "$RUNNER_FILE") ;;
    endpoint) FILES+=(-f "$ENDPOINT_FILE") ;;
    cpu) ;;
    *) fail "PACKAGE_MODEL_ROUTE is $PACKAGE_MODEL_ROUTE; it must be runner, cpu or endpoint" ;;
  esac
  export PACKAGE_MODEL_ROUTE
}
# Never endpoint: that route is only ever named.
detect_route() { if runner_running; then echo runner; else echo cpu; fi; }

# The four values of the endpoint route, each from the shell or .env (plain, or stored encrypted by
# dotenvx: the text is only looked for, never used). One line names every one that is missing, and
# only names are printed. down and status need none of them, and the two keys are optional.
endpoint_check() {
  local name missing=
  [[ $PACKAGE_MODEL_ROUTE == endpoint ]] || return 0
  for name in PACKAGE_CHAT_URL PACKAGE_CHAT_MODEL PACKAGE_EMBED_URL PACKAGE_EMBED_MODEL; do
    [[ -n ${!name:-} || -n $(val "$name") ]] || missing=${missing:+$missing, }$name
  done
  [[ -z $missing ]] ||
    fail "PACKAGE_MODEL_ROUTE is endpoint, which needs PACKAGE_CHAT_URL, PACKAGE_CHAT_MODEL, PACKAGE_EMBED_URL and PACKAGE_EMBED_MODEL; not set: $missing (OPERATIONS.md, Your own model server)"
}

# Docker refuses a CPU limit above the CPUs of its VM, so each model server's limit is the smaller
# of 8 and the VM's count, unless the shell or .env already names one.
model_cpus() {
  local n
  n=$(docker info --format '{{.NCPU}}' 2>/dev/null) || n=
  [[ $n =~ ^[1-9][0-9]*$ ]] || n=8
  (( n <= 8 )) || n=8
  setting PACKAGE_LLM_CPUS "$n"
  setting PACKAGE_EMBED_CPUS "$n"
}

# The values every Compose file requires; the host's user owns what `ingest` writes.
prepare() {
  local kv
  checks
  for kv in "${DEFAULTS[@]}"; do setting "${kv%%=*}" "${kv#*=}"; done
  model_cpus
  route
  PACKAGE_UID=$(id -u)
  PACKAGE_GID=$(id -g)
  export PACKAGE_STACK=package PACKAGE_UID PACKAGE_GID
}

compose() { dotenvx run -q -f .env -- docker compose -p "$PROJECT" "${FILES[@]}" "$@"; }

# Listing and stopping need no secret and no model server, but Compose still reads every ${...:?} of
# its files, so each gets a placeholder. Every file is named, whatever the route, so that down also
# removes what the other routes left.
bare() {
  POSTGRES_PASSWORD=unused GRAFANA_ADMIN_PASSWORD=unused PACKAGE_REVIEWER_HASH_B64=unused \
    PACKAGE_SESSION_TOKEN=unused PACKAGE_CHAT_URL=unused PACKAGE_CHAT_MODEL=unused \
    PACKAGE_EMBED_URL=unused PACKAGE_EMBED_MODEL=unused \
    docker compose -p "$PROJECT" -f compose.yaml -f compose.front.yaml \
    -f "$RUNNER_FILE" -f "$ENDPOINT_FILE" --profile '*' "$@"
}

# The Dockerfile's two inputs are written on the host: the lock's hashed requirements and the
# project's own wheel. Both names are one build, labelled with the commit and the tree's state. The
# argument says why they are built, in the one line that this prints.
build_images() {
  local tree=clean
  [[ -z $(git status --porcelain -- src data) ]] || tree=dirty
  echo "building $APP_IMAGE and $UI_IMAGE from this tree ($tree): $1"
  mkdir -p build/package && rm -rf build/package/dist
  # The export reads the lock and nothing else, so it stays offline. The build is not offline: a uv
  # of another series than the backend in pyproject.toml fetches that backend once.
  uv export --frozen --offline --no-dev --no-emit-project --format requirements-txt \
    -o build/package/requirements.txt >/dev/null
  uv build --wheel --out-dir build/package/dist >/dev/null
  docker build -t "$APP_IMAGE" -t "$UI_IMAGE" --build-arg "GOVRAG_REVISION=$(git rev-parse HEAD)" \
    --build-arg "GOVRAG_TREE=$tree" .
}

# The commit that an image of GovRAG was built from: its revision label, empty when it has none.
# It fails when the image is not on the machine.
image_revision() {
  docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$1" 2>/dev/null
}

# Afterwards every image of the two Compose files is on the machine, and GovRAG's own were built
# from the commit that this tree is at: they are built when they are missing, when PACKAGE_REBUILD
# is set, and when their label is another commit (an image that was built before a git pull would
# start the old code). A pinned image that is missing is pulled. Compose itself never pulls
# (--pull never).
ensure_images() {
  local ref head have why
  head=$(git rev-parse HEAD 2>/dev/null) || head=
  [[ -z ${PACKAGE_REBUILD:-} ]] || build_images "PACKAGE_REBUILD is set"
  for ref in $(sed -n 's/^[[:space:]]*image:[[:space:]]*//p' compose.yaml compose.front.yaml | sort -u); do
    # Only the cpu route starts a llama.cpp container.
    [[ $ref != ghcr.io/ggml-org/llama.cpp* || $PACKAGE_MODEL_ROUTE == cpu ]] || continue
    case $ref in
      govrag-*)
        if ! have=$(image_revision "$ref"); then
          why="$ref is not on this machine"
        elif [[ $have == "$head" ]]; then
          continue
        elif [[ -z $have ]]; then
          why="$ref has no revision label, HEAD is ${head:0:7}"
        else
          why="$ref was built from ${have:0:7}, HEAD is ${head:0:7}"
        fi
        build_images "$why"
        ;;
      *)
        docker image inspect "$ref" >/dev/null 2>&1 && continue
        echo "pulling $ref" && docker pull -q "$ref" >/dev/null
        ;;
    esac
  done
}

# A value into .env when .env has none: plain (put) or encrypted (store). A secret is never printed.
put() {
  [[ -z $(val "$1") ]] || return 0
  dotenvx set "$1" "$2" --plain -f .env >/dev/null 2>&1 || fail "dotenvx could not store $1"
  [[ -n $(val "$1") ]] || fail "dotenvx could not store $1"
  echo "$1=$2"
}
store() {
  if stored "$1"; then echo "$1: already stored, left unchanged"; return 0; fi
  dotenvx set "$1" "$2" -f .env >/dev/null 2>&1 || fail "dotenvx could not store $1"
  stored "$1" || fail "$1 was not stored encrypted"
  echo "$1: generated and stored encrypted"
}

cmd_init() {
  local f kv hash tilde='~' re='^[$]2[aby][$]12[$].{53}$'
  for f in .env .env.keys "$PASSWORD_FILE"; do
    git check-ignore -q "$f" || fail "$f is not ignored by git. Nothing was written."
  done
  checks
  # A fresh clone has no .env, and dotenvx writes nothing into a missing file, with status 0.
  [[ -e .env ]] || : >.env
  for kv in "${DEFAULTS[@]}"; do put "${kv%%=*}" "${kv#*=}"; done
  # The seed folder is stored in its ~ form, so that no file holds a home path.
  if [[ -d $HOME/.lmstudio/models ]]; then put PACKAGE_MODEL_SEED_DIR "$tilde/.lmstudio/models"; fi
  # Not a fixed default like the three above: the route is what Model Runner's state says now.
  put PACKAGE_MODEL_ROUTE "$(detect_route)"
  # The database and Grafana passwords carry the development stack's names: one stored is kept.
  for f in POSTGRES_PASSWORD GRAFANA_ADMIN_PASSWORD PACKAGE_SESSION_TOKEN; do
    store "$f" "$(openssl rand -hex 24)"
  done
  if ! stored PACKAGE_REVIEWER_HASH_B64; then
    docker image inspect "$CADDY" >/dev/null 2>&1 || docker pull -q "$CADDY" >/dev/null
    [[ -s $PASSWORD_FILE ]] || (umask 077 && openssl rand -hex 24 >"$PASSWORD_FILE")
    # The password reaches Caddy on standard input only. Its hash is stored as base64, because
    # dotenvx cuts a bcrypt hash short at its dollar signs.
    hash=$(docker run --rm -i --pull never --network none "$CADDY" \
      caddy hash-password --algorithm bcrypt --bcrypt-cost 12 <"$PASSWORD_FILE")
    [[ $hash =~ $re ]] || fail "Caddy did not return a bcrypt hash"
    store PACKAGE_REVIEWER_HASH_B64 "$(printf '%s' "$hash" | base64 | tr -d '\n')"
  fi
  [[ -s $PASSWORD_FILE ]] || echo "note: $PASSWORD_FILE is missing: delete PACKAGE_REVIEWER_HASH_B64 from .env, run init again"
  echo "sign-in: user reviewer, password in $PASSWORD_FILE"
}

# The files of deploy/models.json, one per line: file, SHA-256, path in a seed folder, repository.
# The manifest is written one value to a line, so awk reads it; no JSON tool is needed.
manifest_files() {
  awk -F'"' '
    $2 == "repository" { repo = $4 }
    $2 == "file" { file = $4 }
    $2 == "path" { path = $4 }
    $2 == "sha256" { print file, $4, path, repo }
  ' deploy/models.json
}

# The context size that Model Runner holds for a model name: nothing for an unknown name, and 0 for
# a model that was packaged without one.
runner_context() {
  local out size
  out=$(docker model inspect "$1" 2>/dev/null </dev/null) || return 0
  size=$(sed -n 's/^ *"context_size": *\([0-9][0-9]*\).*/\1/p' <<<"$out" | head -n 1) || true
  echo "${size:-0}"
}

# The line of RUNNER_MODELS for a file of the manifest: its file name, Model Runner name and context.
runner_row() {
  local row
  for row in "${RUNNER_MODELS[@]}"; do
    [[ ${row%% *} != "$1" ]] || { echo "$row"; return 0; }
  done
  return 1
}

# The folder of Model Runner's store as a person writes it: ~ for the home folder.
runner_store_shown() {
  case $RUNNER_STORE in
    "$HOME"/*) echo "~/${RUNNER_STORE#"$HOME"/}" ;;
    *) echo "$RUNNER_STORE" ;;
  esac
}

# The runner route's `models`. Each file of deploy/models.json is a model in Model Runner under the
# name of RUNNER_MODELS. A model that is there with its file needs nothing, or only its context
# size set again. Else the file comes from the seed folder (its SHA-256 is checked first) or from
# Hugging Face, which is the package's only route out, and the model is made from it. Last, the
# blob that is named by the manifest's SHA-256 has to be in Model Runner's store.
models_runner() {
  local seed=$1 list file sha path repo row name ctx now shown quant blob
  [[ -z $seed || -d $seed ]] || fail "PACKAGE_MODEL_SEED_DIR does not name a folder on this machine"
  # docker model package takes the path of a file as an absolute one.
  [[ -z $seed ]] || seed=$(cd "$seed" && pwd)
  runner_running || fail "Docker Model Runner is not running: start it in Docker Desktop, or run this with PACKAGE_MODEL_ROUTE=cpu"
  list=$(manifest_files)
  [[ -n $list ]] || fail "deploy/models.json lists no file"
  while read -r file sha path repo; do
    row=$(runner_row "$file") || fail "deploy/models.json lists $file, which has no Model Runner name in scripts/package.sh"
    read -r _ name ctx <<<"$row"
    blob=$RUNNER_STORE/blobs/sha256/$sha
    now=$(runner_context "$name") || true
    quant=$(printf '%s' "${name#*:}" | tr '[:lower:]' '[:upper:]')
    if [[ -f $blob && $now == "$ctx" ]]; then
      echo "$name: present, file ${sha:0:12}..., context $ctx"
      continue
    elif [[ -f $blob && -n $now ]]; then
      [[ $now == 0 ]] && shown=default || shown=$now
      echo "$name: present with context $shown, packaged again with context $ctx"
      docker model package --from "$name" --context-size "$ctx" "$name"</dev/null || fail "$name: docker model package failed"
    elif [[ -n $seed && -f $seed/$path ]]; then
      echo "$name: checking $file in the seed folder"
      [[ $(shasum -a 256 "$seed/$path" | cut -d ' ' -f 1) == "$sha" ]] ||
        fail "$file in the seed folder is not the file of deploy/models.json (SHA-256 $sha)"
      echo "$name: packaging it with context $ctx"
      docker model package --gguf "$seed/$path" --context-size "$ctx" "$name"</dev/null || fail "$name: docker model package failed"
    else
      echo "$name: pulling hf.co/$repo:$quant from Hugging Face"
      docker model pull "hf.co/$repo:$quant"</dev/null || fail "$name: docker model pull failed"
      docker model package --from "hf.co/$repo:$quant" --context-size "$ctx" "$name"</dev/null || fail "$name: docker model package failed"
    fi
    [[ -f $blob ]] || fail "$name: the file with SHA-256 $sha is not in $(runner_store_shown)/blobs/sha256, where this script looks for Model Runner's files. Either Model Runner keeps them in another folder on this machine (name it in PACKAGE_RUNNER_STORE, or run this with PACKAGE_MODEL_ROUTE=cpu), or the file that was pulled from Hugging Face is not the one pinned in deploy/models.json"
    [[ $(runner_context "$name") == "$ctx" ]] || fail "$name: Model Runner does not hold it with context $ctx"
    echo "$name: file ${sha:0:12}... is in Model Runner's store, context $ctx"
  done <<<"$list"
}

# The route cpu: the two model files go from the seed folder (PACKAGE_MODEL_SEED_DIR, from the shell
# or .env, ~ allowed) into the volume `models`; the check then hashes them again. Without a seed
# folder `model-fetch` downloads them from Hugging Face: the package's only route out.
cmd_models() {
  local seed
  prepare
  if [[ $PACKAGE_MODEL_ROUTE == endpoint ]]; then
    endpoint_check
    echo "models: the endpoint route fetches and loads no model; your own server serves the two models"
    return
  fi
  seed=${PACKAGE_MODEL_SEED_DIR:-$(val PACKAGE_MODEL_SEED_DIR)}
  seed=${seed/#\~/$HOME}
  if [[ $PACKAGE_MODEL_ROUTE == runner ]]; then
    models_runner "$seed"
    return
  fi
  ensure_images
  if [[ -n $seed ]]; then
    [[ -d $seed ]] || fail "PACKAGE_MODEL_SEED_DIR does not name a folder on this machine"
    export PACKAGE_MODEL_SEED_DIR=$seed
    FILES+=(-f compose.seed.yaml)
  fi
  compose run --rm --no-deps model-fetch
  compose run --rm --no-deps model-verify modelfiles verify --full
}

# A cpu route that the shell or .env named (init stores the route it finds, so Model Runner turned
# on after init leaves the stored cpu in force) while Model Runner runs: one line says how to take
# the fast route. A cpu route that was found, not named, means Model Runner is off: not asked again.
runner_hint() {
  [[ $PACKAGE_MODEL_ROUTE == cpu && -n $ROUTE_NAMED ]] || return 0
  runner_running || return 0
  echo "note: Docker Model Runner is running: set PACKAGE_MODEL_ROUTE=runner in .env for the fast route, then run models and ingest"
}

show() {
  bare ps -a --format 'table {{.Service}}\t{{.State}}\t{{.Status}}'
  echo "model route: $PACKAGE_MODEL_ROUTE"
  runner_hint
  echo "page: https://localhost:$PACKAGE_PUBLISHED_PORT/ (user reviewer, password in $PASSWORD_FILE)"
}

# Before the runner route starts anything: Model Runner runs, and holds both models. A route that
# was stored while Model Runner ran can be stale now.
runner_check() {
  local row name
  runner_running || fail "PACKAGE_MODEL_ROUTE is runner, but Docker Model Runner is not running: start it in Docker Desktop, or run this with PACKAGE_MODEL_ROUTE=cpu"
  for row in "${RUNNER_MODELS[@]}"; do
    read -r _ name _ <<<"$row"
    [[ -n $(runner_context "$name") ]] || fail "Model Runner holds no model $name: run scripts/package.sh models first"
  done
}

cmd_up() {
  prepare
  endpoint_check
  [[ $PACKAGE_MODEL_ROUTE != runner ]] || runner_check
  ensure_images
  mkdir -p "$PACKAGE_EVIDENCE_DIR"
  compose --profile package --profile ui up -d --pull never --wait --wait-timeout 1500 "$@"
  show
}

# The job starts the database, the migration and the model server it depends on (the gateway in the
# runner route, the embedding server in the cpu route, none in the endpoint route), no chat model.
cmd_ingest() {
  prepare
  endpoint_check
  [[ $PACKAGE_MODEL_ROUTE != runner ]] || runner_check
  ensure_images
  mkdir -p "$PACKAGE_EVIDENCE_DIR"
  compose --profile package run --rm -T ingest ingest "$@"
}

# The two measurement runs of scripts/evaluate.py, on the host, through uv. The forwarder is made from
# the Caddy image of compose.runner.yaml, which is on the machine whenever the package has started,
# and it is removed when the run ends, however it ends. It needs no secret, so there is no prepare.
forwarder_remove() { docker rm -f "$FORWARDER" >/dev/null 2>&1 || true; }

cmd_evaluate() {
  local kind=${1:-} image tries=0 api=http://127.0.0.1:$FORWARD_PORT
  case $kind in functional | load) shift ;; *) usage ;; esac
  command -v uv >/dev/null 2>&1 ||
    fail "uv is not installed: evaluate runs scripts/evaluate.py with uv. ./start.sh installs it, or install it by hand (https://docs.astral.sh/uv/)"
  image=$(sed -n 's/^[[:space:]]*image:[[:space:]]*//p' "$RUNNER_FILE" | head -n 1)
  [[ -n $image ]] || fail "$RUNNER_FILE names no image for the forwarder"
  forwarder_remove # one that an earlier run left behind, when it was killed
  trap forwarder_remove EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  docker run -d --name "$FORWARDER" -p "127.0.0.1:$FORWARD_PORT:$FORWARD_PORT" "$image" \
    caddy reverse-proxy --from ":$FORWARD_PORT" --to http://api:8000 --change-host-header >/dev/null ||
    fail "the forwarder could not start on 127.0.0.1:$FORWARD_PORT: is the port taken?"
  docker network connect "${PROJECT}_app" "$FORWARDER" >/dev/null ||
    fail "the forwarder could not join the network ${PROJECT}_app: the package is not up. Start it with ./start.sh"
  until [[ $(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$api/ready" || true) == 200 ]]; do
    tries=$((tries + 1))
    [[ $tries -lt 30 ]] ||
      fail "the API does not answer at $api/ready: is the package up and indexed? Start it with ./start.sh"
    sleep 1
  done
  local args=(--api "$api")
  [[ $kind != load ]] || args+=(--concurrency 4)
  # --frozen: a fresh clone has no .venv, so uv installs the locked dependencies on first use, and
  # it never changes uv.lock.
  uv run --frozen python scripts/evaluate.py "$kind" "${args[@]}" "$@"
}

cmd_down() { prepare && bare down; }
cmd_status() { prepare && show; }

cmd=${1:-}
case $cmd in
  init | models | down | status) [[ $# -eq 1 ]] || usage ;;
  up | ingest | evaluate) shift ;;
  *) usage ;;
esac
"cmd_$cmd" "$@"
