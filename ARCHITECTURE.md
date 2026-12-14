# GovRAG architecture

How GovRAG is built, and why. [README.md](README.md) is the summary. [TESTING.md](TESTING.md) holds the tests, the evaluation and the load run. [OPERATIONS.md](OPERATIONS.md) tells how to run and watch it.

**GovRAG is not an official service.** It gives no official or legal advice and decides nobody's eligibility. GOV.UK remains the authority.

1. [Components and containers](#components-and-containers)
2. [The workflow](#the-workflow)
3. [The two tools](#the-two-tools)
4. [The data pipeline](#the-data-pipeline)
5. [Models and the two model routes](#models-and-the-two-model-routes)
6. [Security](#security)
7. [The mock compliance middleware, and what else is simulated](#the-mock-compliance-middleware-and-what-else-is-simulated)
8. [Telemetry design](#telemetry-design)
9. [Design rationale and trade-offs](#design-rationale-and-trade-offs)

## Components and containers

A FastAPI service runs the LangGraph workflow. A Streamlit page shows its steps. PostgreSQL with pgvector holds the index. Two local models write and embed. Grafana's LGTM stack receives the telemetry, and a mock compliance runtime receives the names of the steps. A Caddy proxy with a login is the only way in.

```mermaid
flowchart LR
    browser(["Browser"])
    proxy["proxy: Caddy, HTTPS and login"]
    ui["ui: Streamlit page"]
    api["api: FastAPI and LangGraph"]
    pg[("postgres: pgvector index")]
    gw["model-gateway: Caddy"]
    mr["Docker Model Runner, host GPU"]
    cpu["llm and embed: llama.cpp, CPU"]
    lgtm["lgtm: Grafana, Loki, Tempo, Prometheus"]
    mock["doctoral-mock: simulated incidents"]

    browser -- "https, port 8443" --> proxy
    proxy --> ui
    proxy -- "/grafana" --> lgtm
    ui --> api
    api --> pg
    api -- "runner route" --> gw --> mr
    api -. "cpu route" .-> cpu
    api -- "OTLP" --> lgtm
    api -- "step names" --> mock
    mock -- "OTLP" --> lgtm
```

One Dockerfile builds GovRAG's own code once, and the build carries two names, the images `govrag-app` and `govrag-ui`. `compose.yaml` holds everything that answers a question, `compose.front.yaml` adds the proxy and the page, `compose.runner.yaml` adds the Model Runner route, and `compose.endpoint.yaml` the route to a model server of your own.

| Service | Image | Role |
|---|---|---|
| `proxy` | Caddy 2 | HTTPS and the login. The only service with a published port: 8443 on 127.0.0.1. |
| `ui` | GovRAG's own | The Streamlit page. |
| `api` | GovRAG's own | The workflow, the RAG subgraph and the tools. |
| `postgres` | pgvector 1.0.0 on PostgreSQL 17 | The index. |
| `llm`, `embed` | llama.cpp server b13151, CPU build | The CPU route's chat model and embedding model, one request at a time. |
| `model-gateway` | Caddy 2 | The Model Runner route: forwards the three model endpoints to Docker Desktop's Model Runner on the host, and refuses every other path. |
| `lgtm` | Grafana OpenTelemetry LGTM 0.43.0 | Logs, metrics, traces, and the dashboards. |
| `doctoral-mock` | GovRAG's own | The simulated compliance runtime (see below). |
| one-shot jobs | GovRAG's own | Model fetch and verify (CPU route), migration, ingestion, the proxy's certificate. |

docs/INFRASTRUCTURE.md has the networks, volumes, limits and health checks of these services. Development uses `compose.dev.yaml` only for PostgreSQL and Grafana LGTM: GovRAG's own code runs on the machine.

### The API and the page

- **API** (FastAPI): `POST /v1/runs` for one answer, `POST /v1/runs/stream` for the same with the steps as they happen, `GET /v1/records`, `GET /health` and `GET /ready`. The command line has `govrag ask "<question>"`, with `--record` and `--json`.
- **Page** (Streamlit, "GovRAG: UK passport questions (prototype)"). While a run streams, an open status block shows each node as it runs. A question's run is read by a thread of its own, and the script only draws what that thread has so far, so a rerun of the script, or a page that lost its connection and came back, takes the run up again and loses nothing, and the server keeps the session of a page that lost its connection for ten minutes, not Streamlit's two, so that a phone that is away for a few minutes comes back to its run. A question that ends with no record, because its stream ended early or the API refused it, has "Ask again" and "New conversation" under it. A finished answer reads as a chat message that is the answer alone: its text with the markers `[1]` for a passage and `[T1]` for a tool result, and the few lines that qualify it, which are the stand-in banner, the line that says how the question was understood, the notice of the outcome and the claims that were not supported. Everything else is under one folded block, "Details", closed for every answer: first the numbered sources with their GOV.UK links and their folded passage text, and the licence line that ends them; then the run's summary line and, when the simulated runtime did not answer, its notice; then the step lines, with the simulated incidents under the steps that reported them; then the folded sections, which show the steps, the plan and tasks, the retrieved passages, the model calls, the limits, the simulated compliance runtime and the run record. The licence line stands with the passages, in the sources and again in "Retrieved passages", so that the attribution still shows wherever passages are shown. The side panel has the five examples (docs/PROBLEM.md has the expected answers, read from the pages), the choice of a fictitious record, and buttons to the three dashboards. The page reaches the API and nothing else. It has two palettes, the same ink and green on a warm paper ground and on a dark green-black ground, and the choice (System, Light or Dark) is in the ⋮ menu at the top right; the browser remembers it. The page opens dark: one small static script in the side panel saves Dark the first time a browser visits, and a browser set to light sees the page reload once, then never again.

![The page: a completeness question on a fictitious record, answered as a chat message that cites its tool result [T1], with everything else under the folded Details](docs/images/ui-answer.jpg)

![The page: the same answer with Details open: after its tool source, the run's summary line and the workflow's steps, each simulated incident under the step that reported it, then the folded sections](docs/images/ui-steps.jpg)

Both screenshots were taken on the package itself, on the Model Runner route, with no paid API.

## The workflow

```mermaid
flowchart TD
    Q(["question"]) --> validate
    validate -- "invalid" --> X(["fixed message, no model call"])
    validate -- "valid" --> analyse_intent
    analyse_intent -- "simple" --> rag
    analyse_intent -- "several parts, or a check" --> plan
    plan -- "next task: retrieval" --> rag
    plan -- "next task: tool" --> execute_task
    rag --> verify
    execute_task --> verify
    verify -- "open task: retrieval" --> rag
    verify -- "open task: tool" --> execute_task
    verify -- "nothing open, or a limit reached" --> synthesise
    synthesise --> A(["answer with numbered sources"])

    subgraph S["RAG subgraph, called by the node rag"]
        direction LR
        embed_query --> search --> select
    end
    rag -.-> embed_query
    select -.-> rag

    execute_task -.-> T1[lookup_department]
    execute_task -.-> T2[check_required_documents]
```

The main graph has six nodes of its own (`src/govrag/agent/graph.py`). A seventh graph node, `rag`, only calls the compiled RAG subgraph, so it counts toward no node total.

| Node | What it does | Model calls |
|---|---|---|
| `validate` | Refuses an empty or too long question, and a record that does not exist, with a fixed message. | none |
| `analyse_intent` | Rewrites the question so that it stands alone, using the conversation, and chooses the route: simple or planned. | one |
| `plan` | Splits a multi-part question into at most four tasks, each a retrieval or a tool call. | one |
| `execute_task` | Runs the current tool task. A completeness check takes the requirements of the case from a hand-made table, so no model is asked for them. | none |
| `verify` | Grades the retrieved passages against the question, counts the limits, and chooses the next task or the answer. | one |
| `synthesise` | Writes the answer from at most six passages and the tool results, and checks that every source marker in it was really retrieved. For a completeness check the answer opens with a statement that code writes from the tool's result and cites as `[T1]`. With no evidence it returns a fixed "not enough evidence" answer. | one, or none |

- **Routing.** Four decisions, each a function of the state alone, are the graph's conditional edges: after `validate`, after `analyse_intent`, after `plan` and after `verify`. A run takes the route `simple`, `planned` or `invalid`.
- **Task decomposition.** `plan` turns a multi-part question into at most four tasks. Each task is a retrieval or a tool call. The tasks run one at a time, through `rag` or `execute_task` and then `verify`, and the state keeps each task's result until the answer is written. `synthesise` then writes one answer from the passages that `verify` kept and from the tool results.
- **Model calls.** A simple question makes 3, and a completeness check 5: E01, E13 and E14 in docs/evidence/evaluation/functional.json.
- **State.** One typed state of 24 keys per run: the question, the route, the plan and tasks, the retrieved passages, the tool results, the counters and limits, the verification, the outcome, the answer with its citations, the steps, and the events of the simulated compliance runtime. Conversations are kept in memory only, for at most 200 sessions.
- **Limits** bound every run, each a setting in `.env.example` (the package runs on its defaults): 1,000 characters for a question, 4 tasks, 6 rounds through `verify`, 10 model calls, 4 tool calls and 6 passages of evidence. A run that reaches one goes to `synthesise` with what it has and says what is missing.
- **Outcomes.** Every run ends with `answered`, `partly_answered`, `not_enough_evidence`, `invalid_request`, `answer_failed`, `model_unavailable` or `backend_unavailable`.

### The RAG subgraph

A LangGraph graph of its own (`src/govrag/rag/graph.py`) with its own input and output. It knows nothing of plans or tools and writes no answer.

1. `embed_query` turns the query into a vector of 1,024 numbers.
2. `search` finds the 8 closest passages in PostgreSQL with pgvector, by exact cosine similarity.
3. `select` drops every passage under the similarity floor of 0.58 and returns at most 5, the closest first, each with its text, its identifiers and the title and address of its page.

When nothing passes the floor the result is empty and says so, which is what makes "not enough evidence" possible without asking the model (see "The similarity floor" below).

## The two tools

| Tool | What it does | Data |
|---|---|---|
| `lookup_department` | Returns the office or service that handles a request, with the page that names it. | `data/lookup/departments.json`, a hand-made table of 13 rows in 8 categories, labelled synthetic |
| `check_required_documents` | Compares two lists, the documents a fictitious application holds and the requirements of its case, and returns what is satisfied, what is missing, what depends on a condition and whether the application is complete. It makes no search and calls no model: this is the tool beyond retrieval. | `data/records/R-01.json` to `R-03.json`, fictitious; `data/lookup/requirements.json`, a hand-made table of seven rows, labelled synthetic |

- **The department table** is this project's own compilation from the pages, each row citing the page that names the office. It is not an official directory.
- **The requirements table** is this project's own compilation from the page on the first adult passport: seven rows, each with the document types of which any one satisfies it, the conditions under which it applies, the passage that states it and a quote of that passage. It is not an official list. It covers the first adult passport of an applicant born in the UK only. For another record the check says that no requirement applies, and a case without rows fails with a clear message.
- **The three applicant records** in `data/records/` were written for this project. They hold no real person's data, and the completeness check runs only on them.
- A request names a record by its identifier only. No applicant data is typed into the page.

## The data pipeline

**The source.** Sixteen pages of www.gov.uk about applying for a passport from within the UK: fifteen guide and answer pages and one booklet dated 19 May 2022, together about 22,700 words, all in English. docs/DATA_SOURCES.md lists each page with its address, its publishing office and the date it was checked. Left out on purpose: the Welsh versions, applications from outside the UK, and guidance for passport office staff.

**Storage.** The text is stored in this repository, one file a page in `data/corpus/pages/`, with `data/corpus/manifest.json`: each page's address, fetch date, SHA-256, licence and publishing office, and one hash over the whole corpus. The pages were fetched once, on 2026-12-13, through GOV.UK's Content API, with one request a page. Only text is stored. `govrag corpus verify` checks the stored text against the manifest offline.

**Processing.**

1. **Cutting.** Each page is cut along its own structure: a passage never crosses the parts of a guide, and each keeps its heading path and the address of its part. The 16 pages gave 157 passages of 40 to 249 words, with a median of 140.
2. **Removal of duplicates.** A block that appears on several pages is stored once. That removed 4 passages and left 153. The booklet holds 65 of them.
3. **Embedding and loading.** The passages are embedded with `bge-m3` (1,024 numbers each) and written to PostgreSQL with pgvector.
4. **Loading in steps.** Each page has a fingerprint, so an ingest sorts pages into added, changed, unchanged and retired and embeds only what the index does not hold. A second ingest of an unchanged corpus embeds nothing and calls no model.
5. **One identity for one index.** An index is identified by its model, vector size, pipeline and cutting rule, and a search reads only the index of its own identity, so one index never mixes two models.

**Page text is data, not instruction.** The workflow gives passages to the model as quoted evidence. Nothing in a page can change what the workflow does.

**The similarity floor.** `select` keeps a passage only at a cosine similarity of 0.58 or more (`GOVRAG_RAG_MIN_SIMILARITY`). The floor was measured on 20 answerable and 6 outside questions: the lowest expected page scored 0.606 and the highest outside question 0.404. On the development index, which held hosted vectors (made through OpenRouter), the expected page was in the top 5 for 20 of the 20 questions and first for 19, and all 6 outside questions returned nothing at the floor. The floor was set on that index and was not measured again on the index built with the local embedding file.

**Licence and attribution.** Contains public sector information licensed under the Open Government Licence v3.0. Source: GOV.UK, HM Passport Office. © Crown copyright. The licence: https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/

The text under `data/corpus/` is a copy of 16 GOV.UK pages, fetched on 13 December 2026, kept as published in a plain line format. Only text is stored: no images, no logos and no pictures of passports. GovRAG is a prototype and not an official service, and its use of this text implies no endorsement by the publisher.

The models and the images are not part of this repository. The setup fetches each from its publisher:

| Item | Licence |
|---|---|
| `gemma-4-26B-A4B-it`, the 4-bit file | Apache-2.0: the licence of Google's model and of the 4-bit repository on Hugging Face (deploy/models.json) |
| `bge-m3`, the 8-bit file | MIT |
| llama.cpp server image | MIT |
| Caddy image | Apache-2.0 |
| pgvector, Grafana LGTM and Python base images | the publishers' own licences, not reviewed here |

GovRAG's own code and documents are the author's work, shared for the review of this exercise. No open-source licence is granted with this repository. [DISCLAIMER.md](DISCLAIMER.md) holds the licence of the data, the models and the use of AI tools in one place.

## Models and the two model routes

**In short.** The exercise asks for an open-source model that suits local resources and no paid API. The delivered package runs two open-weight models as local files on llama.cpp. It needs no key and no account, and the API has no route to a remote model, unless you name the optional `endpoint` route, which points the package at a model server of your own (last bullet of "The two routes"). Where Docker Desktop's Model Runner is on, it serves both models on the host's GPU and an answer takes seconds. Otherwise llama.cpp servers in CPU containers do, and an answer takes minutes. The recorded evaluation and load runs were made on the package itself, on the Model Runner route, with no paid API (docs/evidence/RUN-PACKAGE.md). Development once used the same two models through OpenRouter, a paid hosted service (`google/gemma-4-26b-a4b-it` and `baai/bge-m3`, both served by DeepInfra), for speed. The code no longer has that back end: development calls the package's own two models in Model Runner, on the host at 127.0.0.1:12434. The functional and load figures in TESTING.md are the package's on the Model Runner route, and each says so.

| | Chat model | Embedding model |
|---|---|---|
| In the package | `gemma-4-26B-A4B-it-Q4_K_M.gguf`, 4-bit, 16,796,017,248 bytes | `bge-m3-q8_0.gguf`, 8-bit, 634,553,760 bytes |
| Model Runner route (the recorded runs) | `govrag/gemma-4-26b-a4b-it:q4_k_m`, made from that file; Model Runner v1.2.10, llama.cpp on Metal; context 32,768, shared by 4 slots; thinking off | `govrag/bge-m3:q8_0`, made from that file; context 8,192 |
| CPU route (the fallback) | llama.cpp b13151, CPU build, pinned by digest; context 8,192, one request at a time | the same |
| In development | the Model Runner route's model, `govrag/gemma-4-26b-a4b-it:q4_k_m`, called on the host at `127.0.0.1:12434` | the Model Runner route's `govrag/bge-m3:q8_0`, at the same address |

**The two routes.** `PACKAGE_MODEL_ROUTE` is `runner` or `cpu`, or `endpoint`, which is only ever named. With no value, `scripts/package.sh` takes `runner` when `docker model status` says that Model Runner is running, and `cpu` otherwise; `init` stores the one it finds. `./start.sh` turns Model Runner on first when it is off, so on a machine that can run it the package starts on `runner` with no setting; a route named in the shell is used as given (OPERATIONS.md, "Starting").

- **`runner`.** Docker Desktop's Model Runner serves both models with llama.cpp on the host's GPU. The API and the ingest job reach it through `model-gateway`, a Caddy container that forwards the model list, the chat completions and the embeddings and answers 404 to every other path (`deploy/gateway/Caddyfile`). `llm` and `embed` do not start. Model Runner belongs to the host, not to the package.
- **`cpu`, the fallback.** `llm` and `embed` serve the models in containers, which on a Mac cannot use the GPU.
- **`endpoint`, your own server.** For a reviewer whose machine does not hold the 20 GB model, or who has a model server of their own. The shell or `.env` has to name it, with `PACKAGE_CHAT_URL`, `PACKAGE_CHAT_MODEL`, `PACKAGE_EMBED_URL` and `PACKAGE_EMBED_MODEL`; `PACKAGE_CHAT_KEY` and `PACKAGE_EMBED_KEY` are optional keys, stored encrypted, and `PACKAGE_CHAT_REASONING_EFFORT` an optional reasoning setting. `scripts/package.sh` starts no model container, no model gateway and no download, and stops with one line that names a missing value. `compose.endpoint.yaml` puts the API and the ingest job on one more network that has a route out, and no other container is on it. The embedding model has to return vectors of 1,024 numbers, the one size the code supports. The recorded results are those of the package's own models: another model gives other results (OPERATIONS.md, "Your own model server").
- On both routes the chat client sends temperature 0 and seed 42, with an output cap per call: 100 tokens for the intent, 300 for the plan, 100 for the grade and 500 for the answer (docs/evidence/RUN-PACKAGE.md). Thinking is off: on the Model Runner route every chat request carries reasoning effort `none`, and on the CPU route the server runs with `--reasoning off`. On the `endpoint` route no reasoning effort is sent unless `PACKAGE_CHAT_REASONING_EFFORT` names one.

**Development.** GovRAG's own code, run on the machine, uses the Model Runner route's two models. The settings' defaults are that route's values (`http://127.0.0.1:12434/engines/v1` for both servers, `govrag/gemma-4-26b-a4b-it:q4_k_m` and `govrag/bge-m3:q8_0`), and `scripts/package.sh models` loads the two models into Model Runner. Model Runner's gemma thinks unless told not to, so a development `.env` holds `GOVRAG_CHAT_REASONING_EFFORT=none`, as `compose.runner.yaml` does for the package. `GOVRAG_CHAT_API_KEY` and `GOVRAG_EMBED_API_KEY` are optional keys for a model server that wants one, and a key is never printed or logged. The commands print no cost report: a run record keeps its cost field, and a cost is shown only when a server's reply reports one, which Model Runner's does not.

On the CPU route both files are fetched from pinned revisions and checked against their SHA-256 (`deploy/models.json`) before a server starts. On the Model Runner route `models` pulls each model from Hugging Face by its repository and quantisation, or takes the file from a seed folder after a SHA-256 check, and then requires the file named by that SHA-256 in Model Runner's store. The pull is by tag from the repository's main branch, not by the pinned revision, and Model Runner pulls the chat model's vision projector (1.19 GB) with it, so the first download is about 19 GB, not the 17.4 GB of the two pinned files; the SHA-256 check is what makes the file the pinned one, and a file that fails it stops `models` with a message that names this cause. Where the main branches held both pinned files, `models` downloaded each model in turn onto a Model Runner without it: the chat model in 275 s, the embedding model in 13 s.

**What was measured with the local models.**

- **Speed of the chat model, 4 CPUs** (on a machine busy with other work): the server read prompts at about 10.6 tokens/s and wrote at 3.0 to 3.1 tokens/s. The four model calls of one query took 390 to 407 s. At 8 CPUs, in the earlier check, they took 231.2 s (19.10 and 4.17 tokens/s). Reading the prompts is what limits the speed.
- **Prompt cache.** Starting the server with `--cache-ram 1024 --swa-full` cut a repeated routing call from 70.3 s to 15.2 s (-78 %), and three calls of the second prompt from 272.1 s to 215.1 s (-21 %). It costs at least 1.9 GiB of memory, and the wording of the replies changed. The package's default flags keep the cache off.
- **Memory.** With the model file loaded into memory and not mapped (`-lm none`) the server used 17.2 GiB of program memory and no swap, with the same speed and replies as the mapped file; the container peaked at its 20 GiB cap, which includes file cache the kernel can drop.
- **Memory on the Model Runner route.** After one request, the chat model's `llama-server` process held 19.3 GB of resident memory: the model, its vision projector and a context of 32,768 tokens.
- **Threads.** Threads equal to the CPUs raised the writing speed by 27 % (2.41 to 3.06 tokens/s at 4 CPUs).
- **The embedding model.** On 108 passages and 20 questions, hosted full precision (through OpenRouter) against the local 8-bit file ranked the same passage first for 20 of 20 questions; the lowest cosine between a hosted and a local vector was 0.9979. Locally, 108 passages took 108.7 s and 20 questions 2.3 s on the CPU, with a peak of 1.1 GiB.
- **Context in Model Runner.** Its llama.cpp shares the context among 4 slots. At 8,192, four prompts of about 3,000 tokens made at once failed with "Context size has been exceeded"; at 32,768, four of about 7,800 tokens were served together in 92 s (docs/evidence/RUN-PACKAGE.md).
- **The package's own figures** are in TESTING.md.

**How the chat model was chosen.** Seven smaller models were tried first, as 4-bit files in the same container. None passed. The fastest, `gemma-4-E2B-it`, took a median 58.3 s per query but had 6 of 10 answers right (7 at most) against the bar of 8. The others took 120 to 823 s per query; `Qwen3.5-4B` took a median 216.2 s in the container and 11.5 s on the test machine's graphics processor. The project then chose answer quality over speed. Hosted, through OpenRouter, `gemma-4-26B-A4B-it` returned 30 of 30 short calls in the fixed form and had 9 of 10 answers right, marked by a verifier agent and not read by a person.

**What the split costs.**

- The functional and load figures describe the workflow with the package's own 4-bit file, served by Model Runner on the test machine's GPU with thinking off. They are the package's results. The CPU fallback can answer differently, and its quality is known only from the three questions asked on it (TESTING.md).
- The latency and throughput are those of one Mac that was shared with other work (load averages in docs/evidence/RUN-PACKAGE.md). They say nothing about the speed of the CPU fallback.
- The routes do not share an index. The recorded runs used the package's own index, built with the local embedding file. An index is named by its embedding model, whose name differs between the two package routes, so changing the route needs `models` and `ingest` again (OPERATIONS.md). No vector made by a hosted service is shipped in this repository.
- A reader needs no key to repeat the recorded runs (TESTING.md).

The evaluation and load figures in TESTING.md are the package's own. The figures of the model checks above were measured on single models, some of them hosted, and each says so.

## Security

- **One way in.** `proxy` is the only service with a published port: 8443 on 127.0.0.1. The API, the database, the model servers and the gateway, and the telemetry intake publish nothing. The package answers on 127.0.0.1 only.
- **One login.** The proxy asks for HTTP Basic credentials before anything answers, not even a redirect: user `reviewer`, with a password that `init` generates. Only its bcrypt hash is stored, in the encrypted `.env`; the password itself is in `.env.reviewer-password`, which Git ignores and which only its owner can read. After the login the proxy sets a session cookie (`Secure`, `HttpOnly`, `SameSite=Strict`). It serves the page, and Grafana under `/grafana/`, where a visitor is an anonymous Viewer; Grafana's own admin password is generated too. The certificate is made by the package for `localhost` (`deploy/proxy/make-cert.sh`), so each browser warns once.
- **Networks.** On the CPU route, only two networks of the package are ordinary bridges: the provisioning network, used by the model-fetch job while it downloads the files, and the proxy's edge network, whose configuration makes no outbound call. The Model Runner route adds a third, `runner`, which only `model-gateway` joins: it is the way out to Model Runner on the host. The gateway's configuration forwards the three model endpoints and answers 404 to every other path, so nothing that reaches it can pull, configure or delete a model. Every other network is internal, with no route out, so on these two routes the API cannot reach a remote or paid model. The `endpoint` route, which a reviewer has to name, adds one more ordinary bridge, `egress` (`compose.endpoint.yaml`), which `api` and `ingest` join so that they reach the server named in `PACKAGE_CHAT_URL` and `PACKAGE_EMBED_URL`; on that route they can reach that server and whatever else the host's network allows, and no other container gains a route out. The page is on the `front` and `app` networks only, so it reaches the proxy and the API and nothing else.
- **Pinned.** Every third-party image is pinned by digest, every Python package in `uv.lock` by hash, and both model files by SHA-256 (`deploy/models.json`). GovRAG's own containers run with a read-only root, no capabilities and no new privileges.
- **Tools installed on the host.** `./start.sh` installs `dotenvx` 1.49.0 and `uv` 0.7.21 into `~/.local/bin` when they are missing, each with its official installer and a version pinned in the call. The `dotenvx` installer checks the SHA-256 of its download, and `uv`'s is told the folder through `UV_UNMANAGED_INSTALL`, so that it edits no shell profile. Both run on the host, outside the containers. Neither installer was run for real here (TESTING.md, "Known limits of the results").
- **Secrets.** The installation's passwords are generated by `init` and kept encrypted in `.env` with dotenvx. `.env`, `.env.keys` and `.env.reviewer-password` stay out of Git, and `.env.example` lists every setting with no secret in it. The default test suite fences the secrets away from the test process, and `tests/test_delivery.py` checks every tracked file for a key, a home path, a private address and the author's name.
- **Page text and injection.** Passages reach the model as quoted evidence, and the workflow's rules are code (see "Design rationale"). TESTING.md shows what happened to an injected instruction (E05).
- **Limits.** One login for all reviewers, with no lock-out. The reviewer password sits in a plain file that only its owner can read (mode 0600), and only its hash is in `.env`. The package was built and measured on one Mac.

## The mock compliance middleware, and what else is simulated

**The compliance runtime is a mock.** GovRAG is a test application for the author's doctoral research on a compliance runtime for sensitive data. In this exercise that runtime is the `doctoral-mock` service (`src/govrag/doctoral.py`). It receives a small fixed set of metadata about the steps of a run and emits made-up incidents from fixed synthetic fixtures, each with the run identifier, a simulated policy label and `simulated: true`. The page and the dashboard label them as simulated. **Nothing in GovRAG claims legal compliance.**

- **What the runner reports.** When a step of a run finishes, the runner (`src/govrag/agent/runner.py`) reports it to the runtime with two values only: the run's identifier and the step's name. The steps are `route` (the end of `analyse_intent`), `retrieve` (`rag`), `tool` (`execute_task`) and `generate` (`synthesise`). Each is reported once per run. No question, answer or passage text is sent.
- **What the runtime answers.** One incident per report, from the step's fixed fixture: a scenario, a policy label starting `SIMULATED-POLICY-`, and an outcome (`flagged`, `redacted` or `blocked`) chosen by a hash of the run and the step, so the same report always gives the same incident. Each incident is a log record, a counter point (`govrag.doctoral.incidents`) and a span in the run's trace.
- **It never changes a run.** The incident goes to the page and the run record, nothing else. A report waits one second at most. If the runtime does not answer, or something else answers on its port, the run goes on and its record says `simulated_runtime`: `unreachable`. With no reporter it says `off`; otherwise `reported`, also when the run reported nothing: an invalid request (E15) ends at `validate`, before any step is reported, and its record says `reported` with no incident.
- **Where it shows.** On the page, the incidents carry the label SIMULATED: under the step that reported them, live while the run streams and under "Details" after it, and in the folded section "Simulated compliance runtime" of "Details". On the dashboard `doctoral-mock` they are in the panels "Simulated incident records" and "Runs with simulated incidents (traces)". The logs and telemetry dashboards leave them out, so they never count as GovRAG's own warnings.
- **Evidence.** In a request on the running package, the runner reported the steps `route`, `retrieve` and `generate`, the runtime answered each with an incident labelled simulated, and the run record held them. OPERATIONS.md tells how to watch them.

**The other simulated or hand-made data.** The applicant records are fictitious and labelled synthetic. The department table and the requirements table are hand-made and labelled synthetic (see "The two tools"). No result of the stand-in models used in the tests is reported anywhere.

## Telemetry design

The exercise does not ask for telemetry. It is there so that a reviewer can watch a run in Grafana, and because the code that makes the span of a node also writes the node's time into the run record, from which the performance analysis reads the seconds per step (TESTING.md).

- **One back end.** The API and the compliance runtime send logs, metrics and traces through OpenTelemetry (OTLP over HTTP) to the `lgtm` container, which holds Loki, Tempo, Prometheus and Grafana. The page's own telemetry is off in the package.
- **GovRAG's own providers.** They are never registered globally, so LangSmith and the libraries stay apart from them.
- **A log rule enforced in code.** Logs, traces and metrics hold identifiers, step names, timings, counts, the model, source and chunk identifiers, the tool and its outcome, and the error type. They never hold the text of a question, an answer, a passage or a prompt, a key, or an error message. A field outside the allowed list, or free text in a field, stops the call (`LogRuleError`). A failing span records its error type only.
- **Each node is a span** named `agent.<node>`, inside one `agent.run` span; the retrieval's three steps (`rag.embed_query`, `rag.search` and `rag.select`) are inside `agent.rag`. The code that times a node also appends it to the run record, which is where the load run reads its seconds per step (TESTING.md).
- **A server never waits for lgtm.** A one-shot command whose endpoint does not answer goes on without telemetry and says so; a server builds its exporters anyway and sends once the endpoint answers.
- **Nothing is deleted automatically.** Retention is long on purpose (OPERATIONS.md).

What each part emits, the three dashboards and their addresses are in OPERATIONS.md.

## Design rationale and trade-offs

### Why agentic RAG

**The problem.** The papers a passport applicant must send depend on their situation: a first passport or a renewal, an adult or a child, born in the UK before 1 January 1983 or later, a changed name. An applicant who reads the wrong list sends an incomplete application, which costs the applicant time and the office extra work. No figure is claimed for how often this happens: the project has no data on it. Many administrative procedures have the same shape (published rules, lists that depend on the case, an office that needs a complete file), so the design is not tied to this corpus.

**The users.** A citizen about to apply, who needs a short answer in plain words with the passage and the page address, to check it at the source. A caseworker who checks an application before it is processed, who needs the missing documents and the passage that requires each one. In this prototype the application is always a fictitious record.

**Why one retrieve-then-answer chain is not enough.**

1. The right list depends on the case. One search with the user's words can return the list of the wrong case, so the system has to work out the case first and then retrieve for it.
2. One question can need passages from several places: a child's documents, the rule for a changed name and the processing time are on different pages.
3. Some steps are not retrieval. Comparing an application's documents with a required list is a comparison, and naming the office for a request is a lookup in a small table.

**What the workflow does about it.** It decides whether a question is simple or multi-part. A multi-part question is split into tasks, each run on its own, with the workflow's state keeping the results between them. Two tools do what retrieval cannot. A separate RAG subgraph fetches evidence whenever a task needs it. Before the answer a check grades the evidence, and when it does not support an answer the system says "not enough evidence" and does not guess.

**Not shown.** That this workflow answers better than a single chain. No single-chain baseline was run. docs/PROBLEM.md has the problem statement and the five example questions.

### Design choices

- **Explicit nodes and edges, not one free-running agent.** Each step has one job, a bounded number of model calls and a named outcome. A reviewer can follow a run node by node on the page, and a test can pin each rule.
- **Retrieval as a subgraph with its own contract.** It is tested alone, and the main workflow can call it several times in one run.
- **Rules where rules are enough.** Validation, the similarity floor, the limits, the check of the source markers and the "not enough evidence" answer are code, not prompts. A small model then has fewer ways to go wrong, and those steps cost no model time.
- **A check before the answer.** A model given weak passages still writes fluent text. Grading the passages first, and refusing when none supports an answer, keeps an answer tied to the published text.
- **Sources a person can check.** Every claim carries a marker, and every marker leads to a passage with its GOV.UK address.

| Choice | Gain | Cost |
|---|---|---|
| Two model routes: Docker Desktop's Model Runner on the GPU, and CPU containers as the fallback | Seconds per answer where Model Runner runs, and a package that still runs wherever Docker runs, with no account and no paid service. | Model Runner is a service of the host that has to be turned on (`./start.sh` does it where Docker Desktop allows), and the fallback takes minutes per question. |
| The package's own models for development as well as for the recorded runs, and no hosted back end in the code | No paid API in the code or in any run, and the models of development are the models of the package. | Development is slower than it would be with hosted models, and the recorded figures are those of one Mac that was shared with other work. |
| One PostgreSQL with pgvector, exact search | One service. Exact search needs no tuning on 153 passages. | Search time grows with the corpus. |
| One all-in-one Grafana LGTM container | Real logs, metrics and traces from one service. | All telemetry in one container, with no automatic deletion. |
| A reverse proxy as the only published service | One login and one path to test. | A certificate warning, since the package makes its own certificate. |
| The corpus as a text snapshot in the repository | Offline and repeatable. | The snapshot ages. |

### Limits of the design

- **The requirements table covers one case.** `data/lookup/requirements.json` has rows for the first adult passport of an applicant born in the UK only. The table was written after E13 and E14 had failed, so their pass is not an unseen test.
- **The similarity floor of 0.58 was set on a hosted index** (vectors made through OpenRouter) and was not measured again on the index built with the local embedding file.
- **A question about how long an application takes can get "not enough evidence".** The search returns the "How long it takes" headings of the application pages, which only point to another page, and misses the about-our-services page that gives "usually within 3 weeks". The first wording of example 2 asked this, and was partly answered on each of three runs on the package.
- **The corpus is a snapshot of 13 December 2026.** GOV.UK changes its pages. The booklet is from 2022 and where it differs from a guide page the guide page should count, which was not checked in every detail. The stored text came from GOV.UK's Content API and was not compared line by line with what a browser shows.
- **Conversations are lost when the API restarts.**
- **No comparison with a single chain** was made.

### How it was built

This project was built with AI coding tools ([DISCLAIMER.md](DISCLAIMER.md) names them and what they did), and checked against the 14 mandatory items of PwC's exercise (docs/PWC_REQUIREMENTS.md; docs/REQUIREMENTS_MATRIX.md says where each is met and how far). Comments in the code cite numbered decisions (such as D5-03) and "the specification"; both come from planning files that are not part of this repository.
