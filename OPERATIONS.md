# Running GovRAG

How to start, use, watch and stop the package. [README.md](README.md) is the summary, [ARCHITECTURE.md](ARCHITECTURE.md) tells how it is built, and [TESTING.md](TESTING.md) holds the tests and the results.

1. [What the machine needs](#what-the-machine-needs)
2. [Starting](#starting)
3. [Using the package](#using-the-package)
4. [Stopping](#stopping)
5. [The two model routes](#the-two-model-routes)
6. [Your own model server](#your-own-model-server)
7. [Metrics, logs and traces](#metrics-logs-and-traces)
8. [The compliance runtime's incidents](#the-compliance-runtimes-incidents)
9. [Configuration](#configuration)
10. [Starting over](#starting-over)
11. [If something goes wrong](#if-something-goes-wrong)

## What the machine needs

- **An Apple silicon Mac with macOS is the only machine it was tried on.** Everything here ran on one Mac, an M1 Max with 64 GB of memory and Docker Desktop 4.102.0. No other machine was tried: not another Mac, not Linux, not an Intel or AMD processor, not Windows. On Windows, run `./start.sh` in a WSL2 shell with Docker Desktop's WSL integration; that was not tried either, and `.gitattributes` keeps the line endings of the shell scripts as LF there, so that bash can run a clone made on Windows. The script looks for Model Runner's files in `~/.docker/models`. Where they are kept in another folder, the models step stops and says so: name the folder that holds Model Runner's `blobs` folder, with `PACKAGE_RUNNER_STORE=<folder> ./start.sh`, or take the CPU route with `PACKAGE_MODEL_ROUTE=cpu ./start.sh`.
- **Docker Desktop with Docker Compose v2.** `./start.sh` cannot install it: with no Docker, or a Docker that does not answer or has no Compose v2, it prints one line, with the address of Docker Desktop, and stops.
- **For the fast route, Docker's Model Runner.** Since Docker Desktop 4.71.0 it is off by default, and `./start.sh` turns it on when it is off. Docker documents it for Apple silicon and for Windows with an NVIDIA GPU (Docker Desktop 4.41 or later). Only an Apple silicon Mac was tried here: an M1 Max with 64 GB of memory and Docker Desktop 4.102.0, where Model Runner was already on, so the command that turns it on was not run for real. Model Runner pulls the chat model with its vision projector, 17.99 GB in all. After one request its `llama-server` process for the chat model held 19.3 GB of resident memory (the model, the projector and a context of 32,768 tokens), so plan on about 20 GB for that model, besides what the rest of the package and of the machine use. A Mac with less than 64 GB was not tried. Where the script cannot turn Model Runner on (Linux, an older Docker Desktop, unsupported hardware), it says so, and the package takes the CPU route, which needs no GPU and answers in minutes.
- **For the CPU route, 8 CPUs recommended.** It was checked with Docker Desktop given 10 CPUs and 31.3 GiB of memory. The chat model's container alone is capped at 20 GiB (`compose.yaml`), and the peaks of all services added up to 19.2 GiB. A smaller memory allowance was not tried. With fewer than 8 CPUs the package should still start, and answer more slowly: `scripts/package.sh` gives each of the two model servers the smaller of 8 and the CPUs that Docker has, because Docker refuses a limit above its own count. The other services ask for up to 2 CPUs each, so 2 is the least. A Docker with fewer than 8 CPUs was not tried.
- **Disk.** On the Model Runner route Model Runner holds the chat model with its projector, 17.99 GB, and the embedding model, 0.63 GB: 18.6 GB. On the CPU route the volume `models` holds the two files of `deploy/models.json`, 16.8 GB and 0.63 GB. The images come on top. No total was measured.
- **On the host, beside Docker:** `git`, `bash` 3.2 or later, `curl` and `openssl`. The folder has to be a clone of its own, made with `git` (not a ZIP download, and not a copy inside another repository), because the images are labelled with the commit they were built from. `./start.sh` installs two more tools into `~/.local/bin` when they are missing, both pinned to a version: `dotenvx` 1.49.0, which keeps the installation's passwords encrypted in `.env`, and `uv` 0.7.21, because the image build runs `uv export` and `uv build` to make GovRAG's own wheel, and `scripts/package.sh evaluate` runs the evaluation script with it. The script puts that folder on `PATH` for its own run, and `scripts/package.sh` looks there last, so it finds both by itself. Your own shell needs `~/.local/bin` on its `PATH` for the `uv run pytest` line that `./start.sh` prints, because no shell profile is edited. Neither installer was run for real here (TESTING.md, "Known limits of the results").
  - `uv` 0.7.21 and 0.13.15 (the current release on 13 December 2026) both built the wheel from an empty cache, with a Python 3.12 on the machine. From 0.8 on, `uv` fetches the 0.7-series build backend that `pyproject.toml` names, so the first build needs the network.
  - Python 3.12: `uv` fetches it itself. It uses the one on the machine, and with none it is set to download one (`python-downloads = "automatic"` in `pyproject.toml`); that download was not run here.
- **An internet connection for the first start only.** After that the package runs offline.

## Starting

```bash
git clone <the address of this repository>
cd <the cloned folder>
./start.sh
```

`./start.sh` is the single command that starts the package. It takes no argument, asks nothing and can be run again; it needs bash 3.2 or later. In order, it:

1. checks, before anything else, that `git` runs and that the folder is the top of a clone of its own, then that a `PACKAGE_MODEL_ROUTE` in the shell, if there is one, is `runner` or `cpu`, and then that Docker is installed, answers and has Compose v2. If not, it prints one line and stops with status 1;
2. installs what is missing into `~/.local/bin`, which it puts on `PATH` for the run, each pinned to a version: `dotenvx` 1.49.0 with `curl -sfS https://dotenvx.sh | sh -s -- --version=1.49.0 --directory="$HOME/.local/bin"`, whose installer checks the SHA-256 of its download, and `uv` 0.7.21 with `curl -LsSf https://astral.sh/uv/0.7.21/install.sh | UV_UNMANAGED_INSTALL=$HOME/.local/bin sh`, where the variable also keeps the installer from editing shell profiles. `uv` comes before the models, which take long to download, and it fetches Python itself;
3. turns Docker's Model Runner on when it is off (`docker desktop enable model-runner`) and waits up to a minute for it. If that fails, it prints that the package uses the CPU route, where an answer takes minutes, and how to turn Model Runner on by hand (Docker Desktop, Settings, AI, "Enable Docker Model Runner"), and goes on. A `PACKAGE_MODEL_ROUTE` set in the shell, `cpu` or `runner`, is used as given instead: Model Runner is not turned on, `.env` is not switched and nothing is stopped;
4. runs `scripts/package.sh init` only when `.env` lacks one of the package's values, so a second run never changes a password;
5. if `.env` names the `cpu` route, Model Runner runs and the shell names no route, stops the package (`scripts/package.sh down`, which keeps every volume), stores `PACKAGE_MODEL_ROUTE=runner` and goes on;
6. warns that the first run downloads about 19 GB (about 17 GB on the CPU route), then runs `scripts/package.sh models`, `up` and `ingest`, each of which finds its work done when it has run before. `up` builds GovRAG's two images again when one is missing or was built from another commit than the tree's, and says why in one line;
7. waits until the sign-in proxy answers, then prints this block. Its values come from `.env`; these are the defaults:

```text
GovRAG is running
  Chat page    https://localhost:8443/
               sign in: user reviewer, password in .env.reviewer-password
               the certificate is the package's own: accept the browser's warning
  Grafana      https://localhost:8443/grafana/
  Dashboards   Logs                 https://localhost:8443/grafana/d/rag-logs
               Telemetry            https://localhost:8443/grafana/d/rag-telemetry
               Simulated incidents  https://localhost:8443/grafana/d/doctoral-mock
  Model route  runner
  Stop         scripts/package.sh down
  Tests        uv run pytest
  Evaluation   scripts/package.sh evaluate functional  (or load; rewrites docs/evidence)
```

The password is in `.env.reviewer-password`, which `init` writes and Git ignores; no secret is printed. The browser warns about the certificate, because the package makes its own for `localhost`. A run on a package that is already running changes nothing and prints the block again, in 7 s (the second run on a fresh clone): the same containers keep running, and only the two one-shot jobs `proxy-cert` and `migrate` run again, as with every `up`, and `ingest` records one more run. After new commits the images are of another commit, so `up` builds them again first (about 20 s with Docker's cache) and starts the package from them.

**The steps behind it.** `scripts/package.sh` has the package's commands, and each can be run alone:

```bash
scripts/package.sh init       # once: makes the passwords, stores them encrypted in .env, makes the sign-in password, notes the model route
scripts/package.sh models     # makes the two models ready for the route (from a folder you have, or from Hugging Face) and checks their SHA-256
scripts/package.sh up         # builds GovRAG's images when they are missing or of another commit, pulls the others that are missing, starts the package, waits until healthy
scripts/package.sh ingest     # indexes the corpus with the local embedding model
scripts/package.sh status     # the containers, their health, the model route and the page's address
scripts/package.sh down       # stops the package; every volume stays
```

`scripts/package.sh evaluate functional` and `scripts/package.sh evaluate load` are the two measurement runs, which TESTING.md describes.

- If the two model files are already on the machine, in a folder laid out as `<publisher>/<repository>/<file>`, give that folder to the models step: `PACKAGE_MODEL_SEED_DIR=<that folder> scripts/package.sh models`. The files are then taken from there and checked, not downloaded.
- **When the images are built.** `up` (and `ingest`, and `models` on the CPU route) builds GovRAG's two images when one is missing, when its `org.opencontainers.image.revision` label differs from `git rev-parse HEAD`, or when it has no label, so that a `git pull` does not start old code. `PACKAGE_REBUILD=1 scripts/package.sh up` builds them even when they are of this commit. Each time one line says why.
- **How long it takes.** On the Model Runner route, with both models present, `up` took 20 s and `ingest` 11 s. On the CPU route, with the model files already in the volume, `up` took 35 s, the image build included, and `ingest` 3 min 10 s. From a fresh clone on the CPU route, with the image build and the model download from Hugging Face, the steps up to an answered question took 12 minutes. On the Model Runner route, from a fresh clone with both models already in Model Runner, the same steps, the image build included, took 98 s to two answered example questions. Those two starts ran `init`, `models`, `up` and `ingest` one by one, the order in which `./start.sh` runs them. `./start.sh` itself was timed on a fresh clone, with both models already in Model Runner: 36 s the first time, the build of the two images included (they were of another commit), and 7 s the second time. Where Model Runner holds neither model, `models` pulls them from Hugging Face: on the connection used here the chat model, 17.99 GB with its projector, took 275 s (4.6 minutes) and the embedding model 13 s, each in a run of `scripts/package.sh models` of its own. The time of a download depends on the connection.
- **What is published.** Nothing but the proxy publishes a port on the host: not the API, the database, the model servers or gateway, or the telemetry intake. The package answers on 127.0.0.1 only.

## Using the package

Sign in at https://localhost:8443/. The page shows each step of a run as it finishes. A finished answer is a message, and the folded "Details" under it, closed at first, holds the sources, the licence line, the run's summary line with its route, outcome, calls and time, the steps and the folded sections. On the Model Runner route an answer takes seconds: 13.6 s on average for the 15 questions of the evaluation, one at a time (TESTING.md). On the CPU route it takes minutes: the three questions of the package check took 3.7 to 11.2 minutes each (TESTING.md, "What one question costs on the CPU fallback").

### A demonstration in three steps

Under "Example questions" in the side panel, each button asks its question at once (docs/PROBLEM.md has the expected answers, read from the pages). On the Model Runner route the five examples took these times, one user at a time, three runs each. These times were measured on the package, and they have no evidence file of their own. The first run of each came right after the package started. All five gave the expected answer on every run:

| # | Question | Kind | Seconds |
|---|---|---|---|
| 1 | What do I need to renew an adult passport? | simple, retrieval only | 9 to 19 |
| 2 | My daughter is 12 and needs her first passport. The surname she uses is not the one on her birth certificate. What proof of her name do I send, and how much does the passport cost? | several parts | 13 to 23 |
| 3 | This application has a birth certificate and two photos. Is it complete for a first adult passport? | document check, on a fictitious record | 15 to 26 |
| 4 | Which office deals with a lost birth certificate that I need for the application? | department lookup | about 9 |
| 5 | What is the fee for a Hungarian visa? | outside the corpus: "not enough evidence" | 2 |

On the CPU route one answer takes minutes: 220.5 s for a simple question (3 model calls) and 671.6 s for a document check (6 model calls then, 5 now), with the chat server on 8 CPUs. Those were questions of the evaluation set, not the ones below; allow about 4 and 11 minutes, and more with fewer CPUs. In the functional evaluation the same kinds of question took the same routes: E01 (simple, 3 model calls), and E13 and E14, document checks (planned, 5 model calls each), as docs/evidence/evaluation/functional.json records.

1. **A plain question: the simple route and its citations.** Press the first button, "What do I need to renew an adult passport?". The answer carries numbered markers such as `[1]`. Open "Details" under it: the summary line reads "Route: simple" with 3 model calls, each source is a passage with its GOV.UK link, the licence line follows the sources, and the folded section "Retrieved passages" lists what the search returned.
2. **A question on a fictitious record: the plan, the tool and its result.** Press the third button, "This application has a birth certificate and two photos. Is it complete for a first adult passport?". It also chooses record R-01, a fictitious application. Under "Details", the summary line should read "Route: planned", with 5 model calls and 1 tool call, as for E14, which uses the same record, and the folded section "Plan and tasks" lists the tasks, among them the document check (`check_required_documents`) with its input and its result, under the caption "Synthetic data". The answer opens with a statement that code writes from that result and cites as `[T1]`; the marker leads to the source "[T1] Tool: document check", also under "Details", with the same input and result. What the model writes after the statement was read for E13 and E14 only (TESTING.md), so read the tool's result in the section as well as the answer.
3. **Where the simulated incidents show.** The first finished `analyse_intent`, `rag`, `execute_task` and `synthesise` step of a run is reported to the simulated compliance runtime, which answers each with one made-up incident. On the page the incidents carry the label SIMULATED, under the step that reported them and in the folded section "Simulated compliance runtime", both under "Details"; the run's identifier is in "Run record", also under "Details". On the dashboard https://localhost:8443/grafana/d/doctoral-mock (the third link under "Dashboards" in the side panel, "Simulated incidents") they are in the panels "Simulated incident records" and "Runs with simulated incidents (traces)". The dashboard shows the last hour, so open it soon after the questions. Nothing there is a real finding (see below).

**Two limits.** One login serves all reviewers, by HTTP Basic, with no lock-out. Conversations are kept in the API's memory, so a restart of the API loses them.

## Stopping

```bash
scripts/package.sh down       # removes the containers; every volume stays
```

`down` keeps the four volumes: the index, the telemetry, the CPU route's model files and the certificate (see "Starting over"). The next start finds them, so it needs no download and no new indexing. Model Runner belongs to the host: `down` does not stop it, and the models stay in it.

## The two model routes

`PACKAGE_MODEL_ROUTE` is `runner` or `cpu` (ARCHITECTURE.md, "Models and the two model routes", tells what each does). A third value, `endpoint`, is for your own model server and is the next section.

- `init` stores the route it finds: `runner` when Docker Model Runner is running, else `cpu`. `./start.sh` turns Model Runner on before `init` (step 3 of "Starting"), so on a machine that can run it the route is `runner`. A value of `PACKAGE_MODEL_ROUTE` in the shell wins over the one in `.env`, and `up` and `status` print the route in use.
- `./start.sh` follows Model Runner. If `.env` names `cpu` while Model Runner runs and the shell names no route, it stops the package, stores `runner` in `.env` and starts again, so that the CPU route's two model servers do not keep running beside the new route. A route set in the shell is used as given, with no enabling and no switching, and any value but `runner` or `cpu` stops it at once: `PACKAGE_MODEL_ROUTE=cpu ./start.sh` keeps the CPU route on a machine whose Model Runner runs.
- If `.env` or the shell names `cpu` while Model Runner is running, `up` and `status` say so in one line.
- **To change the route,** run `scripts/package.sh down` first, so that the old route's model servers do not keep running beside the new one, then start with the new route. For `cpu`, name it in the shell, `PACKAGE_MODEL_ROUTE=cpu ./start.sh`: a `cpu` stored in `.env` is switched back to `runner` while Model Runner runs. For `runner`, run `./start.sh` with no route in the shell, which turns Model Runner on and switches a stored `cpu`. The change needs `models` and `ingest` again, which `./start.sh` runs: the embedding model has another name on each route, and an index belongs to one name. A route in the shell is used for that run only and `.env` keeps its value, so give the same value to the later `scripts/package.sh` commands.
- On the `runner` route, `models` makes both models in Model Runner and fails with a message if Model Runner is off. On `cpu` it puts the files in a volume. `up` on the `runner` route first checks that Model Runner runs and holds both models.

## Your own model server

If the 20 GB chat model does not fit your machine, or you have a model server of your own, the package can use it: the `endpoint` route. It is never taken by itself. `.env` or the shell has to name it, and `./start.sh` then leaves Docker Model Runner alone, fetches no model file and starts no model container and no model gateway.

**What the server needs.**

- The OpenAI API under one base address: `GET /models`, `POST /chat/completions` and `POST /embeddings`. The API's readiness check, `GET /ready`, calls `/models`.
- An address that a Docker container can reach. In a container `localhost` is the container itself: for a server on this machine use `host.docker.internal` (Docker Desktop).
- An embedding model that returns vectors of 1,024 numbers, as `bge-m3` does. The index is made for that size and no other is supported: `ingest` stops at the first vector of another size with one line, for instance `error: vector 0 has 768 numbers; expected 1024`.
- A key only if the server wants one.

**Set it up, then start.** `dotenvx` stores the values in `.env`; `./start.sh` installs it when it is missing, so on a machine that has not run `./start.sh` yet install it first (`curl -sfS https://dotenvx.sh | sh`). The keys are stored encrypted and never printed; the other values are plain.

```bash
touch .env                    # only when there is no .env yet: dotenvx writes into an existing file only
dotenvx set PACKAGE_MODEL_ROUTE endpoint --plain -f .env
dotenvx set PACKAGE_CHAT_URL https://llm.example.internal/v1 --plain -f .env
dotenvx set PACKAGE_CHAT_MODEL your-chat-model --plain -f .env
dotenvx set PACKAGE_EMBED_URL https://llm.example.internal/v1 --plain -f .env
dotenvx set PACKAGE_EMBED_MODEL your-embedding-model --plain -f .env
dotenvx set PACKAGE_CHAT_KEY "the chat key" -f .env
dotenvx set PACKAGE_EMBED_KEY "the embedding key" -f .env
./start.sh
```

Leave out the two key lines when the server wants no key. Without `.env` values, the same names work in the shell for one run (`PACKAGE_MODEL_ROUTE=endpoint PACKAGE_CHAT_URL=... ./start.sh`), but `.env` then holds no endpoint route, and every later `scripts/package.sh` command needs them again. If one of the four values is missing, `scripts/package.sh` stops before it starts anything, with one line that names it. `ingest` embeds the 16 pages through your server, which takes as long as it takes there.

**What changes.** Only the API and the ingest job get a route out, through one more network, `govrag_egress`, and only on this route; every other container stays on internal networks with none. The index belongs to the embedding model's name and your server's address, so it is a new index beside the one of the default route, which stays in the database.

**Limits.**

- A server whose certificate comes from a private authority is not covered: the containers do not know that authority. Use an `http` address or a public certificate.
- The recorded results (evaluation, load, TESTING.md) were measured with the package's own two models. Other models give other answers, other speeds and other passes and failures.
- The package sends no reasoning setting unless you name one. A model that thinks before it answers uses up the output cap of a call (100 to 500 tokens), and the answer is then "not enough evidence": both questions of the check did so with Model Runner's gemma used as an endpoint. If your server takes the OpenAI `reasoning_effort` setting, name it with `dotenvx set PACKAGE_CHAT_REASONING_EFFORT none --plain -f .env`, before `./start.sh` or before `scripts/package.sh up`. A server that does not know the setting may refuse it, so it is off by default.
- Nothing about the server is checked before the first call: a wrong address, name or key shows as the first error of `ingest`.

**To go back.** Run `dotenvx set PACKAGE_MODEL_ROUTE runner --plain -f .env` (or `cpu`), then `scripts/package.sh down` and `./start.sh`. The `PACKAGE_CHAT_*` and `PACKAGE_EMBED_*` values can stay in `.env`: only the endpoint route reads them.

## Metrics, logs and traces

**How they are collected.** The API and the compliance runtime send logs, metrics and traces through OpenTelemetry (OTLP over HTTP, port 4318, on the package's `telemetry` network) to the `lgtm` container, which holds Loki (logs), Prometheus (metrics), Tempo (traces) and Grafana. The ingest job sends spans too. The page's own telemetry is off in the package, and `GOVRAG_TELEMETRY=off` stops a part from sending anything. ARCHITECTURE.md, "Telemetry design", gives the rule that keeps text out of them.

| Part | Name in Grafana (`service_name`) | What it sends |
|---|---|---|
| API | `govrag-api` | Logs: `http.request` (method, route, status, duration), `agent.run` (outcome, counts, duration), `model.call` (step, model, provider, outcome, duration, cost) and `tool.call` (tool, outcome, duration). Metrics: the histogram `http.server.request.duration`, sent every 5 s. Traces: one `agent.run` span for each run, with an `agent.<node>` span for each node inside it and `rag.embed_query`, `rag.search` and `rag.select` inside `agent.rag`. |
| Compliance runtime | `govrag-doctoral-mock` | The same request log and histogram for `/v1/steps`, one log record, one counter point (`govrag.doctoral.incidents`) and one span (`doctoral.incident`) for each simulated incident. The span is in the trace of the run that reported it. |
| Ingest job | `govrag-cli` | Spans `ingest.plan`, `ingest.embed` and `ingest.write`, and the model calls it makes. |

No record holds the text of a question, an answer or a passage. A `model.call` carries a cost only when the model server's reply reports one. The package's models are local and report none, so there it carries none. Model Runner reports the path of its model file as the model's name, a path under the home folder of whoever started the package; `src/govrag/guard.py` (`reported_model`) replaces such a name by the name the call asked for, so a log record, a span and a run record show the configured name. Telemetry stored before that change, in the `lgtm-data` volume, may still hold the path. **What was checked.** After one question on the running package, Prometheus held the request counter of `govrag-api` and the incident counter, Loki held the run's `agent.run` line, its `model.call` lines (which name the configured model, not a file) and the `doctoral.incident` lines of `govrag-doctoral-mock`, and Tempo held a trace of `govrag-api` whose root span is `POST /v1/runs/stream`, and all three dashboards opened with every panel loaded (docs/evidence/e2e/RESULTS.md; TESTING.md, "The end-to-end tests").

**The three dashboards.** Grafana is behind the same login, at https://localhost:8443/grafana/. The side panel of the page links to the same three dashboards. Each shows the last hour and refreshes every 30 s, so open one soon after a question. The Environment variable of the first two starts at `development`, the name that the package's traffic carries.

| Dashboard | Address | What it shows |
|---|---|---|
| GovRAG logs | https://localhost:8443/grafana/d/rag-logs | Log records by service and level, the warnings and errors, commands by name and outcome, requests by service, route and status, and the log records themselves. |
| GovRAG telemetry | https://localhost:8443/grafana/d/rag-telemetry | Requests and responses per second, the 95th percentile of the request duration, the share of server errors, model calls by step, model and outcome, the 95th percentile of the model call duration, the model cost, and recent traces. |
| GovRAG mock doctoral runtime (simulated incidents) | https://localhost:8443/grafana/d/doctoral-mock | The simulated incidents by outcome, over time, by step, scenario and policy label, their records, and the runs that have them. |

**To read the time of one run's steps,** open a trace under "Recent GovRAG traces" on the telemetry dashboard: its spans are `agent.run` and below it one `agent.<node>` for each node. The load run's seconds for each step were read from the run records, not from Grafana (TESTING.md).

**Grafana's own sign-in page** is for the installer: user `admin`, and the password `GRAFANA_ADMIN_PASSWORD` that `init` stored encrypted in `.env`. To copy it to the clipboard without showing it, run `dotenvx get GRAFANA_ADMIN_PASSWORD -f .env | tr -d '\n' | pbcopy` in your own terminal. A reviewer who passed the login is an anonymous Viewer and needs no more.

**Retention.** Nothing is deleted automatically. Prometheus keeps its data for 100 years and Tempo for 876,000 hours (100 years); Loki's own retention is off. The data lives in the `lgtm-data` volume, which `down` keeps. A full disk was not tried.

**The containers' own logs** stay in Docker: `json-file`, at most 3 files of 10 MB for each GovRAG container and 3 of 50 MB for each model server. `docker ps` shows the names and `docker logs <name>` prints one.

## The compliance runtime's incidents

The compliance runtime is a mock (ARCHITECTURE.md, "The mock compliance middleware"). It answers every report of a step with one made-up incident, labelled SIMULATED, and it never changes a run.

- **Where to see them.** On the page, under "Details": under the step that reported them and in the folded section "Simulated compliance runtime". On the dashboard https://localhost:8443/grafana/d/doctoral-mock, in the panels "Simulated incident records" and "Runs with simulated incidents (traces)". The logs and telemetry dashboards leave them out, so they never count as GovRAG's own warnings.
- **What was recorded on the running package.** In a request on the package, with the Model Runner route, the runner reported the steps `route`, `retrieve` and `generate` to the mock compliance runtime. The runtime answered each with an incident labelled simulated, and the run record holds them: `simulated_runtime` was `reported`. The step `tool` is reported only by a run that calls a tool.
- **`simulated_runtime` in the run record** is `off` when the API has no reporter (`GOVRAG_DOCTORAL_MOCK_REPORTS`), `unreachable` when the runtime did not answer in one second or something else answered on its port, and `reported` otherwise, also when the run reported nothing: an invalid request (E15) ends at `validate`, before any step is reported, and its record says `reported` with no incident.

## Configuration

- **`.env` holds the installation's settings.** `scripts/package.sh init` writes what it lacks: plain values (the port, the host names, the evidence folder, the model route) and, encrypted with dotenvx, the database password, Grafana's admin password, the sign-in's session token and the hash of the sign-in password. A value that is already there is kept, and a secret is never printed. `.env`, `.env.keys` and `.env.reviewer-password` stay out of Git. Docker Compose never reads `.env` by itself: `scripts/package.sh` hands the values to it through `dotenvx run`.
- **`.env.example` lists the settings that `.env` holds,** with their defaults and a line on what each does, and no secret.
- **Settings of the package** (a value in the shell wins over `.env`):

| Setting | Meaning | Default |
|---|---|---|
| `PACKAGE_MODEL_ROUTE` | `runner`, `cpu` or `endpoint` (your own model server) | what `docker model status` finds, else `cpu`; `endpoint` is never found, only named |
| `PACKAGE_CHAT_URL`, `PACKAGE_CHAT_MODEL`, `PACKAGE_EMBED_URL`, `PACKAGE_EMBED_MODEL` | the route `endpoint` only: the base address of the OpenAI-compatible server and the two model names; all four are required | none |
| `PACKAGE_CHAT_KEY`, `PACKAGE_EMBED_KEY` | the route `endpoint` only: the server's keys, stored encrypted; never printed | none |
| `PACKAGE_CHAT_REASONING_EFFORT` | the route `endpoint` only: the `reasoning_effort` that every chat request carries, for example `none`, for a model that thinks before it answers | none: nothing is sent |
| `PACKAGE_MODEL_SEED_DIR` | a folder that holds the two model files; empty downloads them | empty |
| `PACKAGE_RUNNER_STORE` | the folder that holds Model Runner's `blobs` folder, for a machine that keeps it elsewhere; read from the shell only | `~/.docker/models` |
| `PACKAGE_PUBLISHED_PORT` | the port the proxy publishes on 127.0.0.1 | 8443 |
| `PACKAGE_NAMES` | the host names that the certificate and the page accept | `localhost,127.0.0.1` |
| `PACKAGE_EVIDENCE_DIR` | where the package's evidence is written | `docs/evidence/package` |
| `PACKAGE_REBUILD` | set to 1 for `up` to build GovRAG's images even when they are of this commit; read from the shell only | unset |

- **The workflow's limits and the retrieval settings** are `GOVRAG_AGENT_*` and `GOVRAG_RAG_*` in `.env.example`, shown with their defaults (ARCHITECTURE.md, "The workflow"). The package reads no `GOVRAG_*` value from `.env`: `compose.yaml` hands the containers their own settings, so the package runs on the defaults, except for the similarity floor, which `compose.yaml` takes from `PACKAGE_MIN_SIMILARITY` (0.58, the same value).

## Starting over

There is no command to reset the package. `scripts/package.sh down` removes the containers and keeps four Docker volumes, named by Docker after the project `govrag`:

| Volume | What it holds | After removing it |
|---|---|---|
| `govrag_pgdata` | the index, and the database's password | run `ingest` again |
| `govrag_lgtm-data` | logs, metrics, traces and Grafana's data | the dashboards start empty |
| `govrag_models` | the CPU route's two model files | run `models` again, which downloads them again |
| `govrag_proxy-tls` | the certificate | made again at the next start; the browser warns again |

`docker volume rm <name>` removes one, after `down`; that was not tried here. Remove `govrag_pgdata` too whenever `.env` is deleted: the database keeps the password it was first given, so a new one in `.env` would not match.

## If something goes wrong

- **`./start.sh` stops at once.** It says what is wrong: a `git` that does not run (on a Mac: `xcode-select --install`), a folder that is not a clone of its own (a ZIP download, or a copy inside another repository), a `PACKAGE_MODEL_ROUTE` that is none of `runner`, `cpu` and `endpoint`, or a Docker that is not installed, does not answer or has no Compose v2 (Docker Desktop is at https://www.docker.com/products/docker-desktop/). Fix that and run it again.
- **`./start.sh` says that dotenvx or uv was not installed.** The installer failed, for instance without a network. Install the tool by hand (https://dotenvx.sh, https://docs.astral.sh/uv/getting-started/installation/) and run `./start.sh` again.
- **`uv: command not found` after `./start.sh`.** The script installed `uv` into `~/.local/bin` and edits no shell profile. Put that folder on your `PATH`, or run `~/.local/bin/uv`; `scripts/package.sh` finds it by itself.
- **`./start.sh` says that the sign-in proxy does not answer.** It waited 2 minutes. `scripts/package.sh status` shows the containers and their health.
- **Port 8443 is in use.** Docker stops the start with a message that the port is already allocated or in use, for instance because another program holds 8443. Run `PACKAGE_PUBLISHED_PORT=<another port> ./start.sh`: a value of the shell wins over `.env`, and the addresses that the script prints, and Grafana's own address, carry it. Give the same value to every later `scripts/package.sh` command, or change the line `PACKAGE_PUBLISHED_PORT` in `.env`, which holds it as plain text. `scripts/package.sh evaluate` publishes its forwarder on 127.0.0.1:8010 while a run lasts, and stops with "the forwarder could not start on 127.0.0.1:8010: is the port taken?" when that port is in use; the port is fixed, so free it.
- **`./start.sh` says that Model Runner could not be turned on.** The package then takes the CPU route, where an answer takes minutes. Turn Model Runner on by hand (Docker Desktop, Settings, AI, "Enable Docker Model Runner") and run `./start.sh` again: it switches the route to `runner`.
- **`up` says Model Runner is not running.** This is for a `scripts/package.sh up` run alone, since `./start.sh` turns it on. Start it in Docker Desktop (Settings, AI, "Enable Docker Model Runner"), or run with `PACKAGE_MODEL_ROUTE=cpu` and accept minutes per answer.
- **`up` says Model Runner holds no model.** Run `scripts/package.sh models` first.
- **`models` says that the file with a SHA-256 is not in Model Runner's store.** Either Model Runner keeps its files in another folder on this machine: name the folder that holds its `blobs` folder with `PACKAGE_RUNNER_STORE=<folder>`, or take the CPU route with `PACKAGE_MODEL_ROUTE=cpu`. Or the file that Hugging Face sent is not the one pinned in `deploy/models.json`, for instance because the main branch of its repository changed after the SHA-256 was pinned. `./start.sh` stops there, and the CPU route, which fetches the pinned revision, is the way on. When the package was tried, the main branches held both pinned files.
- **The route changed.** Run `models` and `ingest` again (see "The two model routes").
- **The browser warns about the certificate.** Expected: the package makes its own certificate for `localhost`. Accept it once.
- **The sign-in does not accept the password.** Read it again from `.env.reviewer-password`. If that file is missing, `./start.sh` and `init` say so: delete `PACKAGE_REVIEWER_HASH_B64` from `.env` and run `./start.sh` again, which makes both again.
- **The page does not open.** `scripts/package.sh status` lists the containers and their health, and the page's address.
- **A dashboard shows no data.** It shows the last hour: ask a question, then reload.
- **The first answer is slow.** On the Model Runner route the model is loaded at the first question: 18.3 s against 3.3 s once warm.
- **A question on the CPU route seems stuck.** It is not: it takes minutes, and a second question waits for the first (TESTING.md).
