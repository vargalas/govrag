# GovRAG

A passport applicant must send the papers that fit their case, and one who reads the wrong list sends an incomplete application. GovRAG answers from the published guidance: an agentic RAG chatbot in Python with LangGraph over 16 GOV.UK passport pages, built for PwC's Senior AI Engineer exercise. It cites the passage behind each answer, checks a fictitious application for missing documents and says "not enough evidence" when the guidance is silent. It runs on local open-weight models, with no paid API. It is a prototype and not an official service. Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Source: GOV.UK, HM Passport Office. © Crown copyright.

## Start it

- An Apple silicon Mac with Docker Desktop (Compose v2): the only machine it was tried on, an M1 Max with 64 GB. Windows in WSL2 and Linux were not tried.
- About 20 GB of memory for the chat model (19.3 GB measured).
- `git`, `bash`, `curl` and `openssl`, and a clone made with `git`, not a ZIP.
- A network connection for the first start.

```bash
./start.sh
```

It installs missing tools, turns on Docker's Model Runner, downloads the models, starts the package, indexes the corpus and prints the addresses. The first run downloads about 19 GB; the chat model took 275 s on the connection used here. For a model server of your own see [OPERATIONS.md, "Your own model server"](OPERATIONS.md#your-own-model-server). Stop with `scripts/package.sh down`.

## Use it

- Chat page: https://localhost:8443/ (user `reviewer`, password in `.env.reviewer-password`; accept the certificate warning).
- Grafana: https://localhost:8443/grafana/, with the dashboards https://localhost:8443/grafana/d/rag-logs, https://localhost:8443/grafana/d/rag-telemetry and https://localhost:8443/grafana/d/doctoral-mock.

Try the five example questions in the side panel and the three fictitious applicant records.

## Architecture and design rationale

The right list depends on the case, a question can need several pages and some steps are not retrieval, so one search and one answer fit badly. A LangGraph graph of six nodes (validate, analyse intent, plan, execute task, verify, synthesise) routes a question, splits it into tasks and grades the evidence. A RAG subgraph (embed, search, select) over pgvector fetches passages; two tools do what retrieval cannot: a department lookup and a document check. Rules that code can enforce, such as the similarity floor, are code, not prompts. The models, `gemma-4-26B-A4B-it` and `bge-m3`, run on llama.cpp in Docker Desktop's Model Runner (GPU) or in CPU containers (slow fallback). A FastAPI service, a Streamlit page, OpenTelemetry into Grafana and a mock compliance runtime complete it. See [ARCHITECTURE.md](ARCHITECTURE.md).

## Results

15 of 15 functional questions pass, three of them after prompt changes. The load run (50 queries, 4 at once) had 0 errors, a median of 42.0 s, a 95th percentile of 109.6 s and 4.5 queries per minute. The bottleneck is the chat model's calls: `synthesise` and `verify` took 59.9 % of the node time. Suggestions: skip the grading call when the best passage is far above the similarity floor, and shorten the answer call. Both runs: Model Runner route, one shared Mac ([TESTING.md](TESTING.md)). `.github/workflows/tests.yml` runs the default test suite and the lint checks on every pull request to main and on every merge into main.

## Documents

- [DISCLAIMER.md](DISCLAIMER.md): not official advice, data, models, AI tools.
- [ARCHITECTURE.md](ARCHITECTURE.md): how it is built.
- [OPERATIONS.md](OPERATIONS.md): start, stop, telemetry, configuration.
- [TESTING.md](TESTING.md): tests, evaluation, load run.
- [docs/PWC_REQUIREMENTS.md](docs/PWC_REQUIREMENTS.md): the exercise's requirements.
- [docs/REQUIREMENTS_MATRIX.md](docs/REQUIREMENTS_MATRIX.md): where each requirement is met.
- [docs/INFRASTRUCTURE.md](docs/INFRASTRUCTURE.md): the package's services, networks, volumes and model routes.

AI tools were used to build GovRAG ([DISCLAIMER.md](DISCLAIMER.md)).
