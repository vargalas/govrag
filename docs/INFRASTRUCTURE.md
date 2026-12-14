# Infrastructure

What the package runs, how its parts are connected and what each may use. It is read from `compose.yaml` (the core and the CPU route), `compose.front.yaml` (the browser's entry), `compose.runner.yaml`, `compose.endpoint.yaml` and `compose.seed.yaml` (the model routes and the model seed), the `Dockerfile`, `deploy/` and `scripts/package.sh`, which puts the files together under the Compose project `govrag`. OPERATIONS.md tells how to run it, and ARCHITECTURE.md why it is built this way.

## Images

The `Dockerfile` builds one image: Python 3.12.16 on Debian trixie, GovRAG's wheel with its locked dependencies, and the corpus, run as user 10001 with the entrypoint `govrag`. `scripts/package.sh up` builds it under two names, `govrag-app:local` and `govrag-ui:local`, and every GovRAG service and job below runs one command of it. The four other images are pinned by digest: `pgvector/pgvector:1.0.0-pg17`, `grafana/otel-lgtm:0.43.0`, `ghcr.io/ggml-org/llama.cpp:server-b13151` and `caddy:2-alpine`. Compose never pulls (`pull_policy: never`): the script builds or pulls what is missing first.

## Services

| Service | Image | Role | Memory | CPUs |
|---|---|---|---|---|
| `proxy` | caddy | TLS, the sign-in and the two routes below; the only service with a published port | 128m | 0.5 |
| `ui` | govrag-ui | the Streamlit page, port 8501 | 768m | 1 |
| `api` | govrag-app | the workflow behind the HTTP API, port 8000 | 1536m | 2 |
| `postgres` | pgvector | PostgreSQL 17 with the index | 1g | 2 |
| `lgtm` | otel-lgtm | Loki, Tempo, Prometheus and Grafana; takes OTLP on port 4318 | 2g | 2 |
| `doctoral-mock` | govrag-app | the simulated compliance runtime, port 8090 | 256m | 0.5 |
| `proxy-cert`, `migrate` | govrag-app | jobs: the certificate, the database schema | 2g | 2 |
| `ingest` | govrag-app | job (profile `jobs`): indexes the corpus | 2g | 2 |
| `llm`, `embed` | llama.cpp | CPU route: the chat and the embedding model | 20g, 1536m | 8 each |
| `model-verify`, `model-fetch` | govrag-app | CPU route jobs: check the model files, download them | 2g | 2 |
| `model-gateway` | caddy | runner route: the way to Model Runner | 128m | 0.5 |

`dummy-llm` (profile `test`) is a stand-in model server for the tests; the package never starts it. Each memory limit is also the swap limit, so no container swaps. `llm` takes `PACKAGE_LLM_MEMORY` (20g unless set), and `scripts/package.sh` gives each model server the smaller of 8 and the CPUs that Docker has. GovRAG's containers, `proxy` and `model-gateway` have a read-only root, `no-new-privileges` and no Linux capability (the two Caddy containers keep `NET_BIND_SERVICE`). Services restart on failure, three times at most, and keep three log files of 10 MB each (50 MB for the model servers).

## Networks

| Network | Internal | Joined by |
|---|---|---|
| `data` | yes | `postgres`, `migrate`, `api`, `ingest` |
| `model` | yes | `llm`, `embed`, `model-gateway`, `api`, `ingest` |
| `telemetry` | yes | `lgtm`, `doctoral-mock`, `api`, `ingest` |
| `app` | yes | `api`, `ui` |
| `front` | yes | `proxy`, `ui` |
| `dash` | yes | `proxy`, `lgtm` |
| `edge` | no | `proxy` |
| `provision` | no | `model-fetch` (CPU route) |
| `runner` | no | `model-gateway` (runner route) |
| `egress` | no | `api`, `ingest` (endpoint route) |

An internal network has no route out. `proxy-cert` and `model-verify` have no network at all. On the CPU route, `model-fetch` is the one container with a route out, and `up` never starts it.

## What is published

Only `proxy` publishes a port: `127.0.0.1:8443` on the host (`PACKAGE_PUBLISHED_PORT` can name another) to the container's 8443. It serves one site with one certificate that `deploy/proxy/make-cert.sh` makes (ECDSA P-256, 365 days, kept until the names change or fewer than 30 days are left) and one login, HTTP Basic with the user `reviewer`, which earns a session cookie. Behind the login:

| Address | Goes to |
|---|---|
| `https://localhost:8443/` | the page, `ui:8501`, WebSocket included |
| `https://localhost:8443/grafana/` | Grafana, `lgtm:3000`, with the prefix removed |
| `https://localhost:8443/grafana/d/rag-logs`, `/d/rag-telemetry`, `/d/doctoral-mock` | the three dashboards of GovRAG, provisioned from `observability/grafana` |

The API, the database, the model servers and the telemetry intake publish nothing. The proxy's Caddy configuration has no admin interface and no automatic HTTPS, and it makes no outbound call.

## Volumes

| Volume | Holds | Written by |
|---|---|---|
| `pgdata` | the database | `postgres` |
| `lgtm-data` | logs, metrics, traces and Grafana's data | `lgtm` |
| `models` | the two model files of the CPU route | `model-fetch`; `llm`, `embed` and `model-verify` read it |
| `proxy-tls` | the certificate | `proxy-cert`; `proxy` reads it |

`scripts/package.sh down` keeps all four. The Caddyfiles, `make-cert.sh`, `deploy/models.json` and the dashboards come from the checkout, read-only. `ingest` writes its evidence into `PACKAGE_EVIDENCE_DIR` (`docs/evidence/package` unless set) as the host's user.

## Health checks and start order

Every check runs every 10 s with a 5 s timeout and 6 tries, except those named here. `postgres` asks `pg_isready` every 5 s (12 tries, 20 s to start), and `lgtm` runs its image's script (18 tries, 60 s to start). The page's check is `/_stcore/health`, the API's `/health`, and the proxy's a connection to its port.

- `migrate` waits until `postgres` is healthy and runs once. `api` waits for `migrate` to finish and for nothing else; it is ready when `GET /ready` finds the database, the index and both models. `ui` waits until `api` is healthy, and `proxy` until `proxy-cert` has finished.
- `llm` and `embed` wait for `model-verify`, which checks without a network that each file is there with the size and the stamp that `model-fetch` wrote after comparing its SHA-256 with `deploy/models.json`. They have 900 s to load a model.
- `ingest` waits for `postgres` (healthy), `migrate` (finished) and, where it is part of the package, `embed` (healthy); on the runner route it waits for `model-gateway`.
- `scripts/package.sh up` runs `docker compose up -d --wait --wait-timeout 1500`: it returns when every service is healthy, and fails after 25 minutes.

## The three model routes

`PACKAGE_MODEL_ROUTE` names the route, and `scripts/package.sh` adds its Compose file to every call (OPERATIONS.md names the settings of each). On the two routes that are not `cpu`, `llm`, `embed` and `model-verify` move to a profile that nothing enables.

- **`runner`** (`compose.runner.yaml`). Docker Desktop's Model Runner serves `govrag/gemma-4-26b-a4b-it:q4_k_m` and `govrag/bge-m3:q8_0` on the host's GPU. The API and `ingest` call them through `model-gateway` (`http://model-gateway:12434/engines/v1`), which forwards `/engines/v1/models`, `/engines/v1/chat/completions` and `/engines/v1/embeddings` to `model-runner.docker.internal` and answers 404 to every other path. Its check asks for the model list, so it is healthy only when Model Runner answers. The limit of a chat call is 300 s, and `reasoning_effort` is `none`.
- **`cpu`** (`compose.yaml`). `llm` serves `gemma-4-26B-A4B-it-Q4_K_M.gguf` and `embed` serves `bge-m3-q8_0.gguf`, both from the `models` volume, with a context of 8,192 tokens and one slot each by default; `llm` has thinking off. The files are those that `deploy/models.json` pins by repository, revision, size and SHA-256. `compose.seed.yaml` mounts a folder that already holds them (`PACKAGE_MODEL_SEED_DIR`) read-only into `model-fetch`. The limit of a chat call is 2,700 s.
- **`endpoint`** (`compose.endpoint.yaml`). No model container, gateway or model file: `api` and `ingest` join `egress` and call a server of your own that speaks the OpenAI API, named by `PACKAGE_CHAT_URL`, `PACKAGE_CHAT_MODEL`, `PACKAGE_EMBED_URL` and `PACKAGE_EMBED_MODEL`, with `PACKAGE_CHAT_KEY`, `PACKAGE_EMBED_KEY` and `PACKAGE_CHAT_REASONING_EFFORT` optional. It is never taken by itself, and the limit of a chat call is 300 s.

## Vector search

The index is in PostgreSQL with the pgvector extension (`src/govrag/migrations/0001_corpus_index.sql`): a `vector(1024)` for each passage text, 153 passages in all. `search` orders the passages of the current pages by cosine distance (`<=>`) to the question's vector and returns the 8 nearest; `select` then keeps at most 5 whose similarity is 0.58 or more. The migration creates no approximate index, no HNSW and no IVFFlat, so every search compares the question with every vector and the order is exact. That needs no tuning on 153 passages, and its time grows with the corpus. An index belongs to one embedding model, so a route with another model name needs `ingest` again.
