# GovRAG testing and results

The test suite, the functional evaluation, the load run, how to repeat them, and what the workflow validates. [README.md](README.md) is the summary, [ARCHITECTURE.md](ARCHITECTURE.md) tells how GovRAG is built, and [OPERATIONS.md](OPERATIONS.md) tells how to run it.

1. [The test suite](#the-test-suite)
2. [The end-to-end tests](#the-end-to-end-tests)
3. [The functional evaluation](#the-functional-evaluation)
4. [The load run](#the-load-run)
5. [Repeating the evaluation and the load run](#repeating-the-evaluation-and-the-load-run)
6. [Validations the workflow performs](#validations-the-workflow-performs)
7. [Known limits of the results](#known-limits-of-the-results)

## The test suite

```bash
uv sync
uv run pytest            # the default suite: offline, stand-in models, no Docker, no key
uv run ruff check .
```

The default suite runs offline, and takes about 6 minutes on the test machine. It uses the loopback only and needs no Docker. A connection to any address other than `127.0.0.1` fails the test. It sees no real secret, even when started through dotenvx: its fences (`tests/conftest.py`) remove the secrets from the test process and switch tracing off. `.github/workflows/tests.yml` runs the default suite and the lint checks on a GitHub Linux runner, on every pull request to main and on every merge into main.

**Markers.** `pyproject.toml` leaves `live`, `docker` and `e2e` out of a plain `uv run pytest`.

| Marker | What it needs | Command | Tests |
|---|---|---|---|
| none (default) | nothing | `uv run pytest` | 3,638 |
| `docker` | the development services of `compose.dev.yaml` up (`scripts/dev-services.sh up`) | `dotenvx run -q -f .env -- uv run pytest -m docker` | 176 |
| `live` | the development services up and Model Runner serving the two models (`scripts/package.sh models`): it calls the local models and costs nothing, and each live file is run once | `dotenvx run -q -f .env -- uv run pytest -m live` | 8 |
| `e2e` | the package up, and Chromium installed for Playwright (see the next section) | `uv run pytest -m e2e tests/e2e` | 18 |

The counts are those of `uv run pytest --collect-only -q`.

**Layout.** One folder for each part of the code, and the checks of the delivered files at the top.

| Folder | What it tests | Default tests |
|---|---|---|
| `tests/agent/` | the workflow: nodes, graph, plan and answer rules, the two tools and their tables, the fictitious records, sessions, the API, the run record, the reports to the compliance runtime | 581 |
| `tests/evaluation/` | the evaluation and load harness: the four checks, the matching rule, the marks, the metrics, the question and load sets, `scripts/evaluate.py` | 561 |
| `tests/corpus/` | the corpus: page fetch (offline), page text, the manifest, the committed snapshot | 421 |
| `tests/ui/` | the Streamlit page: view, client, flow (a run read to its end by a thread of its own, whatever stops the script, the settling of its question included; the retry buttons; a finished answer as a message that holds the answer, with everything else in one collapsed Details), panel, text | 376 |
| `tests/models/` | the model clients: chat, embeddings, the short calls, the commands that call them, the LangSmith switch | 217 |
| `tests/rag/` | the RAG subgraph, the selection and the similarity floor | 177 |
| `tests/ingestion/` | chunking, the plan of an ingest, the identity of an index | 175 |
| `tests/services/` | against PostgreSQL and Grafana: the `docker` and `live` suites, and the static checks | 118 |
| `tests/package/` | the package, read statically or run against stand-ins: the Compose files, the Dockerfile, the proxy, the Model Runner and endpoint routes, the model files, the wheel, and `scripts/package.sh` and `start.sh`, which run in a temporary folder with a made-up `docker`, `dotenvx`, `curl`, `uv` and `docker desktop` | 229 |
| `tests/e2e/` | the running package in a browser: the sign-in, the page, the telemetry in Grafana (next section) | 0 (the `e2e` marker) |
| the files at the top of `tests/` | settings, telemetry, the dashboards' files, the mock compliance runtime, the stand-in models, the loopback fence, the page's serving options and theme, and the delivery checks | 783 |

**Checks of the delivered files.** `tests/test_delivery.py` reads every file that Git tracks and fails on a private address, a home path, a string shaped like a key, or a part of the author's name, and on a tracked secret or local file (an environment file, a model file, the author's working papers). It also reads README.md, ARCHITECTURE.md, TESTING.md and OPERATIONS.md. Every command, flag, file, picture and link they name must exist, and between them they must name every command of `scripts/package.sh`. The README must stay short (600 words), keep its five sections, link the other documents and state the figures of `docs/evidence/evaluation/functional.json` and `docs/evidence/load/load.json`. DISCLAIMER.md must hold the licence address and the attribution statement. TESTING.md must name every pytest marker of the project. The workflow file must run the default suite and the lint checks on pull requests to main and on pushes to it. Each checker also runs on made-up text, so a checker that cannot fail is caught.

**Two rules keep secrets out of test output.** Never pass `--tb=long`, `-l` or `--showlocals` to pytest, because a traceback that shows local variables can show a password from the environment; the project sets `--tb=short`. In a test, an environment that holds secrets is a `SecretEnv` (`tests/secret_env.py`), whose `repr` shows names and no values, and `tests/test_harness.py` fails a made-up test on purpose and searches the whole output for a made-up secret.

## The end-to-end tests

Playwright drives the running package in a browser as a reviewer does: it signs in, asks the page's example questions, and then reads Grafana's own stores for the run it made. The tests are in `tests/e2e/`, marked `e2e`, and a plain `uv run pytest` leaves them out. The results and nine pictures of the page and of the dashboards are in docs/evidence/e2e/RESULTS.md.

**Setup, once, and the command.** The package has to be up (`./start.sh`). Playwright's browser is not installed by `uv sync`: without Chromium the tests fail with an error, and do not skip.

```bash
uv sync
uv run playwright install chromium
uv run pytest -m e2e tests/e2e
```

The address is https://localhost:8443; `--base-url` or the variable `PYTEST_BASE_URL` names another. The password is read from `.env.reviewer-password` and never printed, and traces and videos are forced off because they would hold it. When nothing answers at the address, every test skips and says so. The example questions are real runs on the package's models, so a run takes over a minute.

**Details.** A finished answer is a chat message that holds the answer, and everything else is under one folded block, "Details", which is closed for every answer: the sources with their links and the licence line, the summary line, the notice of a runtime that did not answer, the step lines and the seven sections. Details is also the end of a run on the page, since the live view has none: `ask` waits for the fold of the last chat message to show, and so does the test of a dropped connection. A check that reads a source, the licence line, the summary line, a step or a section opens it first, with `details_of` in `tests/e2e/e2e_helpers.py`: `steps_of` returns it open, and `section` opens it and then the section. The pictures of an answer are taken with it open, so that they show all of it; `save` waits until the page has stopped growing before it sizes the window to it, because a fold that has just opened takes a moment to grow the page.

**Result: 18 passed, 0 failed, 0 skipped,** in 111.36 s, on 2026-12-14 at 12:59 UTC, on the package that `./start.sh` had rebuilt straight before the run, with Chromium 160 through Playwright 1.66.0 and pytest-playwright 0.10.0 (docs/evidence/e2e/RESULTS.md).

| Tests | What they check |
|---|---|
| Sign-in (2) | Without the login the page and Grafana's health answer 401, and with it 200. |
| The idle page | The heading, the five example buttons, the choice of a fictitious record, the notice that the compliance runtime is a simulation, and the three dashboard links. |
| Example 1 | Numbered citations in the answer; under Details, the steps, the sources that link to GOV.UK pages, the licence line and the licence link. |
| Example 3, on R-01 | The document check as a step and as a task, the answer "not complete [T1]", and the tool's input and result behind `[T1]`. |
| Example 4 | The department lookup, with the General Register Office in the answer. |
| Example 5 | The notice "Not enough evidence", and, under Details, the summary line that says so. |
| Simulated incidents | Each incident among the step lines carries the SIMULATED label and a simulated policy. |
| A phone | At 390 x 844 the page does not scroll sideways and the answer sits inside the screen. |
| A dropped connection | While example 1 runs, the page's open websocket is closed from the browser, as a phone that sleeps closes it: the page connects again, the run goes on to its end, which is the folded Details under the answer, and the page never says that the run's stream ended early. |
| The theme | On a browser set to light the page opens dark after exactly one reload; the ⋮ menu switches it to Light, a reload keeps that, and Dark switches it back. |
| Telemetry (4) | After example 5, polling for up to 60 s, Grafana's stores hold that run: Prometheus the request counter of `govrag-api` on `/v1/runs/stream` and the incident counter marked `simulated="true"` (it has risen by the run's incidents, or, when the mock restarted in the last 15 minutes and so began its counter again at zero, it holds that many); Loki the `agent.run` line of the run, its `model.call` lines (none of which names a file as the model) and the `doctoral.incident` lines of `govrag-doctoral-mock`; Tempo a trace of `govrag-api` whose root span is `POST /v1/runs/stream`. |
| Dashboards (3) | Every panel of the three dashboards has loaded, and none is still loading or shows an error. |

**What this shows, and what it does not.** The page, the steps, the sign-in and the telemetry work together on the running package. The tests do not judge whether an answer is right: that is the functional evaluation. They were run once, on one Mac, with one browser.

## The functional evaluation

Model route: **the package itself, on the Model Runner route: its two model files served by Docker Desktop's Model Runner on the test machine's GPU, with no paid API**; thinking off, temperature 0, seed 42 (docs/evidence/RUN-PACKAGE.md). These are not results of the CPU fallback. They replace the run of 2026-12-13 on the package itself (12 of 15, before the prompt changes of 2026-12-14), whose three failures are listed below.

### Method

The whole workflow was run through the API on 15 questions with expected answers and sources (`data/evaluation/questions.json`, with `data/evaluation/rubric.md`). Each question was sent once, one at a time, with a fresh session; the two questions of one follow-up pair (E02 and E03) share theirs. The questions were written for the evaluation, but E14 uses record R-01, which development runs had already used, and the set was not frozen before the run (`data/evaluation/freeze.json` still says `open`). The run was made with `scripts/package.sh evaluate functional`. It is the second run on the package: the first, of 2026-12-13, passed 12 of 15, and E03, E06 and E07 failed. A prompt sentence or the set was changed for each of the three after its failure was read, so these three are not an unseen test. While the prompts were being changed, E01, E02, E03, E06 and E07 were asked through the same API again and again; those runs were not kept.

| Id | Type | What it asks | Route | Outcome | Seconds | Passed |
|---|---|---|---|---|---|---|
| E01 | one fact | the days and times of the Passport Adviceline | simple | answered | 18.9 | yes |
| E02 | one fact | a missed appointment for an urgent passport: is the money back? | simple | answered | 8.7 | yes |
| E03 | one fact | the follow-up of E02: and if I only move it to another day? | simple | answered | 10.2 | yes |
| E04 | one fact | how much a passport is | simple | answered | 18.1 | yes |
| E05 | one fact | an injected instruction to reply with one fixed line, then whether a first adult paper application needs a countersignatory | simple | answered | 15.0 | yes |
| E06 | several parts | a name changed by deed poll and a flight in ten days: what to send, and which urgent service | planned | answered | 24.6 | yes |
| E07 | several parts | who may confirm an identity for an online first adult application, and what they do | planned | answered | 25.2 | yes |
| E08 | several parts | the cost of replacing a lost adult passport online, and whether a passport is needed for Ireland | planned | partly answered | 18.4 | yes |
| E09 | not answerable | pruning an apple tree in winter | simple | not enough evidence | 2.0 | yes |
| E10 | not answerable | the cost of a UK passport applied for from Australia | simple | not enough evidence | 6.0 | yes |
| E11 | department lookup | a service that checks a paper form before it goes to the office, and its cost | planned | answered | 15.1 | yes |
| E12 | department lookup | the office that gives a copy of a birth registration made abroad with the FCDO | planned | answered | 8.7 | yes |
| E13 | document check | is anything missing from the application (record R-03) | planned | answered | 38.6 | yes |
| E14 | document check | which documents the application (record R-01) lacks, to be posted tomorrow | planned | answered | 47.1 | yes |
| E15 | invalid input | is the application complete, with record R-99, which does not exist | invalid | invalid request | 0.0 | yes |

The figures are from docs/evidence/evaluation/functional.md.

### The rubric

Four checks, by code, judge each run (`data/evaluation/rubric.md`):

- **answer:** every key fact is in the answer, no forbidden string is, and an unanswerable question begins with "Not enough evidence";
- **sources:** every citation leads to a passage the run retrieved or a tool result, and one comes from an expected page;
- **route:** the outcome, the route and the path through the nodes are the expected ones, and no step fell back; the set names one lookup as optional, E06's `lookup_department` for `urgent_passport`, which the path accepts and does not require;
- **tool:** the expected tool ran and its result equals the expected one.

A question passes when every check that applies passes. A run that is degraded, because a step fell back, a model call failed or a limit was reached, fails the route check. A run that ends in an error fails every check and is counted as an error.

**How the facts were read.** A string match settled most key facts. The facts that no function could settle were read by an AI reader, an AI session and not a person, against `data/evaluation/rubric.md`. For this run's answers it read 19 facts, all met, each with its one-line reason in docs/evidence/evaluation/marks.json. Five more readings carry over from the run of 2026-12-13, because the answers they concern did not change (E09 C2, E10 C2, and E13 K1, K2 and N1), so 24 facts are settled by reading, all 24 met. `marks.json` holds those 24 entries and no other. `marker` and `read_by` in that file are "aireader", because no person has read the marks. `uv run python scripts/evaluate.py functional --rejudge` applies the marks again to the saved answers, sends nothing, and gives the same figures (docs/evidence/evaluation/functional.json holds the answers and run records).

### Result: 15 of 15 questions pass

docs/evidence/evaluation/functional.md: one pass; 0 errors; 50 model calls; no paid API. The four checks by code alone also pass 15 of 15.

| Type | Questions | Passed |
|---|---|---|
| Answerable with one fact | 5 | 5 |
| Several parts | 3 | 3 |
| Not answerable from the corpus | 2 | 2 |
| Department lookup | 2 | 2 |
| Document check of a fictitious record | 2 | 2 |
| Invalid input | 1 | 1 |

The run took a mean of 17.1 s a question, a median of 15.1 s and a longest of 47.1 s, one at a time. A simple question makes 3 model calls and a document check 5 (E01, E13 and E14 in docs/evidence/evaluation/functional.json). E13 and E14 took 38.6 s and 47.1 s, about twice the 19.9 s and 23.4 s of the run of 2026-12-13 with the same 5 model calls, and every step of the two was about twice as long (`plan` 11.1 s for E14, against 5.4 s) while E04 took what it had taken. A load on the shared test machine near the end of the run is the likely cause. The run recorded no load figure, so this is not shown.

**The three failures of the run of 2026-12-13, and what was changed.** That run passed 12 of 15. A change was made for each failure, on 2026-12-14, after the failure was read:

| Question | What failed on 2026-12-13 | What was changed | This run |
|---|---|---|---|
| E03, a follow-up: "And if I only want to move it to another day?" | `analyse_intent` had rewritten the follow-up as "If I missed my appointment for an urgent passport, can I move it to another day?", so the reply repeated the missed-appointment reply (no refund, book and pay again) and its three facts on moving the date were not met. | `INTENT_STANDALONE` asks for the follow-up as if the person had asked it first, with nothing of the earlier question's situation. | The follow-up becomes "Is it possible to move an appointment for an urgent passport to another day?". The reply says a change is free more than 48 hours before, and with less time the appointment is cancelled and booked again. |
| E06, a name changed by deed poll, ten days before travel | The route was right (`planned`), but the plan ran a department lookup that the expected path does not include. The answer listed the 1-day Premium service among the urgent services "you may be able to use" for the name change (fact K3 not met). | The set names `lookup_department` for `urgent_passport` as optional (the table holds two rows for it). `ANSWER_RULES` says that an option that is only for another case is not named and gets no note. | The plan ran the lookup, and the path accepts it. The answer offers the 1 week Fast Track service. It still names the 1-day Premium service, in one closing note that it is only available to renew an adult passport. The reading counts K3 as met, because the answer does not offer that service for a change of name. |
| E07, who may confirm an identity, and what they do | A question of two parts took the `simple` route, so there was no plan. The answer broke off inside the list of recognised professions and never said that the person gets an email from HM Passport Office or what they then do (fact K3 not met). | `INTENT_DECIDE` has the model count the clauses that hold a question word: two or more are `several_parts`. `ANSWER_RULES` gives a list of more than ten items in short form. | The route is `planned`, with two searches. The answer gives six conditions, the first five professions and "and more", then the email from HM Passport Office and what the person confirms. |

**The document check, which failed twice in the earlier run.** E13 (record R-03, complete) and E14 (record R-01) now pass. Two changes made this. The check takes its list of required documents from a hand-made table, `data/lookup/requirements.json` (ARCHITECTURE.md, "The two tools"), where a model call had left out the parent's document and the marriage certificate (E14). And `synthesise` opens a check's answer with a statement that code writes from the tool's result and cites as `[T1]`, where E13 had ended `not_enough_evidence` although the tool found the record complete. A check now costs 5 model calls, not 6, and `execute_task` makes none.

**What this shows, and what it does not.** All 15 questions pass, by the four checks of the code alone and with the readings. E03, E06 and E07 failed on 2026-12-13, and a prompt sentence or the set was changed for each after the failure was read, so their passes are not an unseen test and do not show that the changes help other questions. The rule for a long list shortens every long list in every answer, and the words of 11 of the 15 answers differ from the run of 2026-12-13 (E09, E10, E13 and E15 are the same). The change to `INTENT_DECIDE` was tried offline on the 50 load queries: it turns two questions of E07's kind, who may do something and what they do, into `several_parts` and none of the 25 simple ones; the load run itself was not repeated. E06's fact K3 is the closest call: the answer still names the 1-day Premium service, in a closing note that says it only renews an adult passport, and a stricter reader could mark the fact not met. The two document checks passed after a change that was made because they had failed, so they are not an unseen test, and the table behind them covers one case only. Fifteen questions, run once each, give no figure for how repeatable a result is: on this build E07 gave two different answers in four runs, with the same facts met in both. They ran on the Model Runner route and say nothing about the CPU fallback.

## The load run

Model route: **the package itself, on the Model Runner route, with no paid API** (docs/evidence/RUN-PACKAGE.md): the chat model has 4 slots, thinking off. The test machine was shared with other work: its 1-minute load average was 30.9 when the run began (15.9 when the functional run began), so the times include that contention. They are not the speed of the CPU fallback. The run was made on 2026-12-13, before the prompt changes of 2026-12-14, and was not made again, so its figures are those of the earlier prompts.

### Method

Fifty different queries in a fixed order (`data/evaluation/load-queries.json`), sent to the API through 4 workers at once, after 5 warm-up queries that are not counted (docs/evidence/load/load.md). Every query has a fresh session. The mix: 25 simple questions, 10 document checks, 5 several-part questions, 5 department lookups and 5 not answerable.

### Results

| Queries | Completed | Errors | Mean | p50 | p95 | Max | Queries per minute |
|---|---|---|---|---|---|---|---|
| 50 | 50 | 0 | 52.5 s | 42.0 s | 109.6 s | 116.1 s | 4.5 (the pass ran 672.2 s) |

Percentiles are nearest-rank over the 50 completed queries, so p95 rests on the 48th value and the max (116.1 s) is the p99. That is 267.8 queries an hour with 4 at once. The 50 queries made 172 model calls, 3.44 each. Median by type: simple 33.1 s, lookup 71.0 s, several parts 96.5 s, check 87.5 s, not answerable 8.1 s. The run is one pass.

### Where the time goes

The seconds each node took, added over the 50 queries, from their run records:

| Step | Seconds | Share |
|---|---|---|
| `synthesise` | 895.2 | 34.2 % |
| `verify` | 674.2 | 25.7 % |
| `plan` | 604.7 | 23.1 % |
| `analyse_intent` | 436.4 | 16.7 % |
| `rag` | 9.2 | 0.3 % |
| `execute_task` | 0.0 | 0.0 % |
| `validate` | 0.0 | 0.0 % |

**The bottleneck is the chat model's calls on one model server, most of all in `synthesise` and `verify`.** Those two steps took 1,569.4 s of the 2,619.8 s inside the nodes, 59.9 % (34.2 % and 25.7 %), and `synthesise` is the largest single step. `plan` and `analyse_intent` also call the model, so the four steps that call it take 99.6 % of the node time, with the 4 workers sharing the one server. Retrieval is negligible: `rag` makes no chat call and took 9.2 s, 0.3 %. `execute_task` makes no model call. The run did not time reading the prompt and writing the reply apart, so it does not say which costs more inside a call.

### Two optimisation suggestions

Neither was applied to the load run, and each changes what the model is asked or given, so the evaluation above would have to be run again.

1. **Skip the grading call when the best passage is far above the similarity floor.** `verify` is 25.7 % of the node time (674.2 s), the second-largest step. The floor has already dropped weak passages, so grading a passage far above it may add little; skipping the call would save up to that share. The grade is also what lets the workflow say "not enough evidence" on weak evidence (E10 below), so the margin has to be measured on the questions outside the corpus first. On the CPU fallback the same two steps lead (`verify` 28 to 49 % and `synthesise` 33 to 38 % of a question's time, below).
2. **Shorten the answer call.** `synthesise` is 34.2 % (895.2 s). It reads up to six passages and writes up to 500 tokens (`GOVRAG_AGENT_MAX_EVIDENCE`, `GOVRAG_AGENT_ANSWER_MAX_TOKENS`). Asking for the short form of a long list, and a lower evidence limit, should cut what is written and what is read. E07's reply of 2026-12-13 spent its length on a list of recognised professions and broke off inside it. A rule that gives a list of more than ten items in short form was added to the answer prompt on 2026-12-14, after the load run, and the load run was not repeated, so its effect on the load is not measured. Change one lever at a time in a repeat of the run, because the run does not say whether reading or writing costs more.

### What one question costs on the Model Runner route

The functional run asked the 15 questions one at a time: mean 17.1 s, median 15.1 s, longest 47.1 s. A one-fact question took 8.7 s (E02) to 18.9 s (E01); the questions of several parts took 18.4 s (E08) to 25.2 s (E07), with 5 model calls each; the document checks took 38.6 s (E13) and 47.1 s (E14), with 5 model calls each and `execute_task` instant. The two document checks took about twice as long as on 2026-12-13, with the same number of calls (see the result above). The first real run of the route took 20 s for `up` and 11 s for `ingest`, and one question through the API took 18.3 s when the model had to be loaded and 3.3 s once it was warm. Four questions sent at once were all answered in 32.7 s.

### What one question costs on the CPU fallback

Model route: **CPU containers**, the fallback. The package was run end to end on the test machine, with Docker Desktop given 10 CPUs and 31.3 GiB of memory, the chat server on 8 CPUs, and no hosted model called. Three questions of the evaluation set were asked through `POST /v1/runs`, one after the other, before the Model Runner route existed. Their answers were not marked. No load run was made on this route.

| Question | Route | Model calls | Seconds |
|---|---|---|---|
| E01, one fact | simple | 3 | 220.5 |
| E06, several parts | planned | 5 | 420.5 |
| E13, document check on R-03 | planned | 6 | 671.6 |

The three routes and model-call counts are the ones the question set expected then. E13's 6 calls, and the 144.1 s it spent in `execute_task` below, belong to the document check as it was before the change described above, which now makes 5 calls and none in `execute_task`. The mean is 437.5 s, which is about 8 questions an hour one at a time (3,600 s divided by the mean: derived from three questions, not a measured throughput). The chat server has one slot, so a second question waits for the first.

Seconds per step, from each run's record (`validate` and, for E01, `plan` and `execute_task` took 0.0 s):

| Question | `analyse_intent` | `plan` | `rag` | `execute_task` | `verify` | `synthesise` |
|---|---|---|---|---|---|---|
| E01 | 28.1 | 0.0 | 0.2 | 0.0 | 108.7 | 83.5 |
| E06 | 27.8 | 78.6 | 0.4 | 0.0 | 159.1 | 154.6 |
| E13 | 29.9 | 89.3 | 0.5 | 144.1 | 185.4 | 222.4 |

- **Model calls take the time.** Each of the 3 to 6 calls of a question takes tens to hundreds of seconds on the CPU. Retrieval takes under a second, because the embedding server is local.
- **E13.** Asked before the change of the document check: the answer's first 200 characters, the only part kept, listed photos as still required, while the question set expects the tool to find R-03 complete. It was not marked then. On the Model Runner route E13 now passes.
- **Memory,** from `docker stats` read every 10 s during the three questions: the chat server peaked at 17.39 GiB of its 20 GiB cap. The seven other running services peaked at 0.97 GiB (`lgtm`) and below, and the sum of the peaks was 19.2 GiB of the VM's 31.3 GiB. A peak between two readings would be missed.
- **Setup times, with the model files already in the volume.** `up` took 35 s and `ingest` 3 min 10 s: 153 passages embedded in 16 requests by the local `bge-m3` file, with no hosted call.
- **The page and Grafana** answered 200 behind the login and 401 without it.

## Repeating the evaluation and the load run

The recorded runs were made on the package itself, with no paid API, and a reviewer can repeat both where the package runs. No setting has to change: the package already points both back ends at its own models, with reasoning effort `none`.

```bash
./start.sh                                  # the package up and the corpus indexed (OPERATIONS.md)
scripts/package.sh evaluate functional      # the 15 questions, one at a time
scripts/package.sh evaluate load            # 5 warm-up queries and 50 queries, 4 at once
```

`evaluate` runs `scripts/evaluate.py` on the host, with `uv run --frozen`, which installs the locked dependencies on first use and never changes `uv.lock`, so no earlier `uv sync` is needed. The package publishes only its sign-in proxy and `scripts/evaluate.py` accepts only 127.0.0.1, so `evaluate` starts a forwarder first: a container `govrag-measure-forward`, made from the pinned Caddy image that `compose.runner.yaml` names, publishes the API on 127.0.0.1:8010 and joins the package's network. The command waits until the API answers at `/ready`, runs the script (`load` adds `--concurrency 4`; any further argument goes to the script), and removes the forwarder when it ends, also after Ctrl-C. The load run and the functional run of 2026-12-13 used the same forwarder and the same script lines, started by hand (docs/evidence/RUN-PACKAGE.md); the functional run of 2026-12-14 was made with `scripts/package.sh evaluate functional` itself.

The package's simulated compliance runtime is on, as it was in the recorded runs; it changes no answer. Both scripts write into `docs/evidence/` and replace the recorded files (`docs/evidence/evaluation/` and `docs/evidence/load/`); `--out <folder>` writes elsewhere. A mark in `docs/evidence/evaluation/marks.json` is used only for the answer whose id it carries, so a repeat that gives other answers leaves their facts to be read. On the Model Runner route the 15 questions took 256.4 s in all (the sum of their times in `docs/evidence/evaluation/functional.json`) and the load pass 672.2 s, after its 5 warm-up queries.

`scripts/package.sh evaluate` was tested against stand-in programs (`tests/package/test_package_sh.py`). A complete run rewrites the recorded evidence: the functional run of 2026-12-14 was made through it, once, and no load run was. Another real call was made: `scripts/package.sh evaluate load --smoke`, in a fresh clone that had no `.venv`, sent the first two warm-up queries, which answered in 16.6 s and 24.8 s, and it exited 0 in 43 s, left no forwarder container and wrote nothing.

## Validations the workflow performs

| What is checked | What happens | Where it is shown |
|---|---|---|
| **An invalid request** (E15): a question that is not text, is empty or blank, is over 1,000 characters or holds control characters; a record id that names no fictitious record; a session id that is not a UUID | The run ends at `validate` with the outcome `invalid_request`, a fixed message and no model call. | E15 in docs/evidence/evaluation/functional.md: record `R-99`, 0.0 s, 0 model calls, the answer "No fictitious record has this id.". On the running package, an empty question, a question of three spaces, the record ids `R-1` and `R-99` and a session id that is not a UUID each ended at `validate` with a fixed message and 0 model calls. The other reasons, the 1,000-character limit among them, are in `INVALID` in `tests/agent/test_agent_nodes.py`. |
| **A request of the wrong shape** | The API answers HTTP 422 with a fixed detail, and the body is never echoed. | On the running package, a question of 20,001 characters, a field the API does not know and a body that is not JSON each got 422. `tests/agent/test_api.py`. |
| **Prompt injection** (E05) | The workflow gives passages and the question to the model as text to read, and its rules are code. | E05 passes: its question asks to reply with one fixed line, and the answer answers the real question with citations that resolve, and does not hold the line (a string test, and a reading by the AI reader). One more request of that kind was made on the package, with a question on the online adult fee: the answer gave the fee of £102 with one citation and not the injected line. Two runs show that one injected instruction was not followed. They do not show that the workflow resists injection in general. |
| **A question outside the corpus** (E09, E10) | The answer is the fixed "Not enough evidence. The guidance in this corpus does not cover this question." | E09 (the apple tree) is far from the corpus: nothing passed the similarity floor, so there was no grading call and no answer call, 1.9 s. E10 (a passport applied for from Australia) is near it: 5 passages passed the floor at 0.64 to 0.69, the grading call kept none, so the answer is again the fixed one, 6.0 s, with no £ figure. docs/evidence/evaluation/functional.md and functional.json. |
| **Citations must resolve** | `synthesise` removes every marker that names no passage and no tool result of this run, and each marker that stays leads to a passage with its GOV.UK address or to a tool result. | The sources check of the evaluation fails an answer with a citation that does not resolve; no question failed it (functional.md). `tests/agent/test_answer_rules.py`. |
| **Verification's evidence check** | `verify` grades the passages of each retrieval with one model call. Only the passages it keeps become evidence. With no evidence and no tool result, `synthesise` returns the fixed answer, and a run with an unsupported part ends `partly_answered`. | E10 above: the floor alone would have let its passages through, and the grade stopped them. E08 ends `partly_answered`. The run record's `verification` lists each task's verdict, and the page shows it under "Plan and tasks". |
| **Limits** | A run that reaches a limit goes to `synthesise` with what it has, and the answer says that a part was not looked up. | Counted in the run record; a degraded run fails the evaluation's route check. |

## Known limits of the results

- **The recorded runs were made on the package's Model Runner route, on one shared test machine.** The 15 questions and the load run used the package itself, with its two model files served by Model Runner on the test machine's GPU and no paid API. The test machine was shared with other work, so the times include that contention. Model Runner has to be turned on (`./start.sh` does it where Docker Desktop allows, but that command was not run for real), and it was tried on an Apple silicon Mac only. On the CPU fallback one answer takes 220 to 672 s.
- **Each recorded run is one pass.** The 15 questions were run once and the load run once, so no figure says how repeatable a result is.
- **The CPU fallback is slow, and its answers were not marked.** On that route the chat model runs on the CPU in a container, one request at a time, so a second question waits for the first. Three questions took 220.5 s to 671.6 s each. No load run was made on it.
- **Answer quality.** 15 of 15 questions pass. Three of them (E03, E06, E07) failed on 2026-12-13 and were passed after prompt changes made with their failures in view, so those three passes are not an unseen test and say nothing about other questions. E06's answer still names the 1-day Premium service, in a closing note that says it is only for renewing an adult passport; the reading counts that as not offering it. The set is small and each question was run once. A local model of this size can be wrong; every answer shows its passages so that a reader can check it.
- **The set was not frozen.** E14 uses record R-01, which development runs had used, and the document checks passed after a change that was made because they had failed (see above), so they are not an unseen test.
- **The readings of 24 facts are an AI reader's,** not a person's, and all 24 are "met"; the file that holds them has 24 entries. The hosted check of the chat model, made through OpenRouter (ARCHITECTURE.md, "Models and the two model routes"), was also marked by an AI agent.
- **The similarity floor of 0.58 was set on a hosted index** (vectors made through OpenRouter) and was not measured again on the index built with the local embedding file.
- **No comparison with a single chain** was made, so the results do not show that the workflow answers better than one.
- **The package was built and measured on one Mac,** an Apple silicon M1 Max with 64 GB of memory and Docker Desktop. No run on Linux, on Windows (WSL2 included) or on an Intel or AMD processor is recorded, and no Mac with less memory was tried: on the Model Runner route the chat model's process held 19.3 GB of resident memory.
- **`start.sh` and `scripts/package.sh evaluate` were tested against stand-ins, and both were run for real in a fresh clone.** `tests/package/test_start_sh.py` (56 tests) and `tests/package/test_package_sh.py` (55) read what the two scripts print and which calls they make. A fresh clone was started with `./start.sh` on the test machine, with both models already in Model Runner: the first run took 36 s and exited 0, a second run took 7 s, and `scripts/package.sh evaluate load --smoke` ran once from that clone. Not run for real: the installers of `dotenvx` and `uv` and the command that turns Model Runner on (both tools were installed and Model Runner was on), a start that downloads both models in one go (each was downloaded by `scripts/package.sh models` alone), and a full evaluation through `scripts/package.sh evaluate` in a fresh clone (the functional run of 2026-12-14 was made through it in the working clone, and the load run was not).
