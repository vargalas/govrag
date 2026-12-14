# End-to-end run of the package in a browser

Playwright drives the running package as a reviewer does, and reads Grafana's stores for the run
it made. The tests are in `tests/e2e`; the pictures in this folder are written by them.

| | |
| --- | --- |
| Date | 2026-12-14, 12:59 UTC |
| Commit | `e2fcd0d` built the image of the package under test; the tests are those of the commit that holds this file |
| Command | `uv run --no-sync pytest -p no:cacheprovider -m e2e tests/e2e -q`, run from the folder of the package under test |
| Result | 18 passed, 0 failed, 0 skipped |
| Total time | 111.36 s (pytest's own count; the example questions are real runs on the package's models) |
| Browser | Chromium 160 (headless shell, build 1259) through Playwright 1.66.0 and pytest-playwright 0.10.0, set to a dark colour scheme unless a test says otherwise |
| Package under test | the package of the main folder, rebuilt from `e2fcd0d` by `./start.sh` straight before the run (the API, the page and the mock runtime were recreated; the stores kept their volumes, so the last hour of the dashboards also holds earlier runs on the previous build); https://localhost:8443, behind the sign-in proxy (self-signed certificate, user `reviewer`) |

The password is read from the git-ignored `.env.reviewer-password` and held by an object whose
repr hides it. It is not in the output, the pictures or any file: traces and videos are forced off,
Playwright's own output goes to the system's temporary folder and is removed, and every call that
is not the browser's goes through httpx, because a failed call of Playwright's request API prints
the Authorization header. The address is `--base-url` or `PYTEST_BASE_URL`, default
`https://localhost:8443`: a `GOVRAG_` variable would not do, since `tests/conftest.py` removes
them all before `tests/e2e/conftest.py` is read. When nothing answers at the address every test
skips and says so.

## What each test checks

A finished answer is a chat message that holds the answer. Everything else is under one folded
block, "Details", closed for every answer: the sources and the licence line, the summary line, the
notice of a simulated runtime that did not answer (when there is one), the step lines and the
seven folded sections. Details is also where a run ends on the page, since the live view has
none, so `ask` waits for it. Each test that reads a source, the licence line, the summary line,
the steps or a section opens Details first (`details_of` in `tests/e2e/e2e_helpers.py`), and the
pictures of an answer are taken with it open.

`tests/e2e/test_e2e_page.py`

| Test | Checks |
| --- | --- |
| `test_without_the_login_the_package_answers_401_and_with_it_200` (2 paths: the page, Grafana's health) | a request without the login gets 401 and `WWW-Authenticate: Basic`; with it, 200 |
| `test_the_idle_page_shows_the_examples_the_record_choice_and_the_dashboards` | the heading, the five example buttons with the texts of `govrag.ui.view.EXAMPLES` (in the page and in the side panel), the applicant-record choice (empty), the notice that the compliance runtime is a simulation, the three dashboard links |
| `test_example_1_answers_with_citations_sources_and_the_licence` | numbered citations in the answer; and, read in Details, the steps (request check, intent analysis, retrieval, verification, synthesis), the cited sources with links to GOV.UK pages, the licence line and the Open Government Licence link |
| `test_example_3_checks_the_documents_of_record_r_01` | the record R-01 is chosen; the step "Tool: document check", in Details; the answer begins "The fictitious application record is not complete [T1]"; the section "Plan and tasks", in Details, has a `tool` task `document check`; the cited source [T1], in Details, holds the tool's input and result (`status: ok`, `synthetic: true`) |
| `test_example_4_looks_up_the_department` | the step "Tool: department lookup"; "General Register Office" in the answer |
| `test_example_5_has_not_enough_evidence` | the notice "Not enough evidence" beside the answer, and the outcome "not enough evidence" in the summary line, in Details |
| `test_a_run_shows_simulated_incidents_with_the_simulated_label` | each incident line among the step lines in Details (the ones in view: the folded section "Simulated compliance runtime" holds the incidents again) has the SIMULATED label, a `SIMULATED-POLICY-` policy and the note that it does not change the answer |
| `test_the_page_reads_on_a_phone` | at 390 x 844 (touch, mobile) the page, with Details open, does not scroll sideways, and the answer sits inside the screen |
| `test_a_run_survives_a_dropped_page_connection` | example 1 is asked, and once its first step shows, the page's open websockets are closed from the browser, as a phone that sleeps or changes network loses them; the page connects again, takes the run up, and ends with the folded Details under the answer, which is where a run ends, and the sentence "The run's stream ended early" is not on the page. Against the package that was built before the fix, this test failed at the check that the sentence is not there: it was |
| `test_the_page_opens_dark_on_a_light_browser_and_the_menu_switches_it` | on a browser set to light, the page ends dark after exactly one reload; the Light item of the ⋮ menu makes it light and the browser keeps `"Light"`; a reload keeps it light; the Dark item switches it back (the picture `theme-light.png`) |

`tests/e2e/test_e2e_telemetry.py` asks example 5 once, notes the run's id (from the page's run
record) and what the stores held before it, then reads Grafana's datasource proxy with the same
login, polling up to 60 s, until that run is found:

| Test | Checks | Found |
| --- | --- | --- |
| `test_prometheus_counts_the_run_in_the_api_request_metrics` | the request counter rose | `http_server_request_duration_seconds_count{service_namespace="govrag", service_name="govrag-api", http_route="/v1/runs/stream"}` |
| `test_loki_holds_the_api_log_line_of_the_run` | the API's log line of the run, with the outcome the page showed; and the run's `model.call` lines (as many as `model_calls` says), none of which names a file (a path starting with `/` or `~`) as the model | stream `{service_namespace="govrag", service_name="govrag-api"}`, line `agent.run`, with the fields `run_id`, `outcome`, `duration_ms`, `model_calls`, `tool_calls`, `rounds`, `trace_id`; lines `model.call` with the same `trace_id` and the fields `step`, `model`, `outcome`, `duration_ms` |
| `test_tempo_holds_the_api_trace_of_the_run` | a trace of the run whose root service is `govrag-api` (its root span is `POST /v1/runs/stream`) | TraceQL `{resource.service.name="govrag-api" && span.run_id="<run id>"}` |
| `test_the_incidents_of_the_run_are_in_loki_and_prometheus_marked_simulated` | at least as many incidents as the page showed, in Loki and in the counter, all simulated; the counter has risen by that many since before the run, or, when the mock restarted in the last 15 minutes (it begins its counter again at zero in the same series), it holds that many | stream `{service_namespace="govrag", service_name="govrag-doctoral-mock"}`, line `doctoral.incident`, with the fields `simulated="true"`, `step`, `scenario`, `policy_label`, `outcome`, `run_id`; counter `govrag_doctoral_incidents_total{service_namespace="govrag", simulated="true"}`; the restart shows as `resets()` over 15 minutes of the mock's `http_server_request_duration_seconds_count` |
| `test_a_dashboard_opens_with_all_its_panels_loaded` (3 dashboards) | every panel of `rag-telemetry`, `rag-logs` and `doctoral-mock` has its header, none still loads, none shows an error; then the picture | |

## Pictures

Each run of the command writes these files again, under the same names. The page is dark in them,
because it opens dark, except in `theme-light.png`; the dashboards are Grafana's own and were dark
before.

| File | Shows |
| --- | --- |
| `page.png` (1280 x 900) | the idle page: heading, examples, record choice, simulation notice, and in the side panel the dashboard links Logs and Telemetry (the third, Simulated incidents, is below the fold) |
| `example-1-answer.png` | example 1: the answer with numbered citations, then Details open: the GOV.UK sources, the licence line, the summary line, the steps with their simulated incidents and the seven folded sections |
| `example-3-document-check.png` | example 3: the answer from record R-01, then Details open: the source [T1] with the tool's input and result, the GOV.UK sources, the licence line, the summary line, the steps, and the plan with its `tool` task `document check` |
| `example-5-not-enough-evidence.png` | example 5: the notice "Not enough evidence" and the answer, then Details open with the summary line and the steps |
| `phone.png` (390 x 844) | example 1's answer on a phone, with the top of the open Details under it |
| `theme-light.png` (1280 x 900) | the idle page after the Light item of the ⋮ menu was chosen on a browser set to light: the light palette, with the menu open and Light marked |
| `dashboard-rag-telemetry.png`, `dashboard-rag-logs.png`, `dashboard-doctoral-mock.png` (1440 wide) | the three dashboards, opened after all their panels loaded |

The package's `model.call` log records used to carry the path of a local model's file, which lies
under the home folder of whoever started the package. They now carry the configured model name
(the telemetry dashboard shows `govrag/gemma-4-26b-a4b-it:q4_k_m`), and the log rule's `label`
shows any path as `unlisted`. The tests hide nothing: `save` fails when the home folder is on the
page, and the Loki test fails when a `model.call` line of the run names a file as the model. The
four pictures of an answer, `example-1-answer.png`, `example-3-document-check.png`,
`example-5-not-enough-evidence.png` and `phone.png`, are those of this run: an answer is now a chat
message that holds the answer alone, with the sources, the licence line, the summary line, the
steps and the sections under "Details", so they differ from the earlier ones. The other five are
those of the run of `9b89277`: the runs after it wrote them again, on a page that looks as it did,
and they were put back. None shows a home folder or the password.
