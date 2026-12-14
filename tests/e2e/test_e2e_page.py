"""The package's page in a browser, as a reviewer meets it (marker e2e; see conftest.py).

Each question below is a real run on the package's models, 2 to 30 seconds long. The tests read
what the page shows and keep what they judge as pictures in docs/evidence/e2e.
"""

from __future__ import annotations

import re

import httpx
import pytest
from e2e_helpers import (
    RECORD_LABEL,
    RUN_TIMEOUT_MS,
    TITLE,
    answer_text,
    ask,
    details_fold,
    details_of,
    incident_labels,
    open_json,
    save,
    scroll_to_top_of,
    section,
    steps_of,
)
from playwright.sync_api import Page, expect

from govrag.corpus.sources import ATTRIBUTION, LICENCE_URL, is_corpus_address
from govrag.ui import view
from govrag.ui.theme import THEME

pytestmark = pytest.mark.e2e

RECORD_BOX = ".st-key-record_choice input"
APP = '[data-testid="stApp"]'
# Where Streamlit 1.68 keeps the theme that was chosen in its menu, and where the page's script
# saves Dark: the key holds the path of the page, and the value is a JSON string such as "Dark".
CHOICE = "localStorage.getItem('stActiveTheme-' + location.pathname + '-v2')"
# Keeps every websocket that the page opens in window.__sockets, so that a test can close them.
KEEP_SOCKETS = (
    "(() => { const W = window.WebSocket; window.__sockets = []; "
    "window.WebSocket = function (...a) { const s = new W(...a); window.__sockets.push(s); "
    "return s; }; window.WebSocket.prototype = W.prototype; Object.assign(window.WebSocket, W); "
    "})();"
)
CLOSE_SOCKETS = "window.__sockets.filter(s => s.readyState === 1).map(s => s.close()).length"
INCIDENT = re.compile(
    r"^(route|retrieve|tool|generate): sim-[a-z-]+ · policy SIMULATED-POLICY-[A-Z-]+"
    r" · outcome (flagged|redacted|blocked)$"
)


def _rgb(colour: str) -> str:
    """``#161A18`` as the browser reports a computed colour: ``rgb(22, 26, 24)``."""
    red, green, blue = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgb({red}, {green}, {blue})"


# The page's ground in each variant of the theme: rgb(22, 26, 24) and rgb(246, 243, 236).
DARK_GROUND = _rgb(THEME["theme.dark.backgroundColor"])
LIGHT_GROUND = _rgb(THEME["theme.light.backgroundColor"])


@pytest.mark.parametrize("path", ["/", "/grafana/api/health"])
def test_without_the_login_the_package_answers_401_and_with_it_200(
    base_url: str, http: httpx.Client, path: str
) -> None:
    anonymous = httpx.get(base_url + path, verify=False, timeout=30)
    assert anonymous.status_code == 401
    assert anonymous.headers["www-authenticate"].startswith("Basic")
    assert http.get(path).status_code == 200


def test_the_idle_page_shows_the_examples_the_record_choice_and_the_dashboards(chat: Page) -> None:
    expect(chat.get_by_text(view.EMPTY_STATE[1])).to_be_visible()  # the simulation's notice
    expect(chat.get_by_text(RECORD_LABEL)).to_be_visible()
    expect(chat.locator(RECORD_BOX)).to_have_value("")  # no record chosen yet
    for example in view.EXAMPLES:
        for place in ("empty", "panel"):  # the five buttons in the page, and in the side panel
            button = chat.locator(f".st-key-{place}_example_{example.number} button")
            expect(button).to_have_text(example.question)
    for name, uid in view.DASHBOARDS:
        link = chat.get_by_role("link", name=name, exact=True)
        expect(link).to_have_attribute("href", re.compile(f"/grafana/d/{uid}$"))
    save(chat, "page.png")


def test_example_1_answers_with_citations_sources_and_the_licence(chat: Page) -> None:
    message = ask(chat, 1)
    for node in ("validate", "analyse_intent", "rag", "verify", "synthesise"):
        step = re.compile(f"^{view.NODE_WORDS[node]}: ")
        expect(steps_of(message).get_by_text(step).first).to_be_visible()
    assert re.search(r"\[\d+\]", answer_text(message)), "the answer has no numbered citation"
    details = details_of(message)  # the sources and the licence line are under Details
    expect(details.get_by_text(re.compile(r"^\[\d+\] \S")).first).to_be_visible()
    links = details.get_by_role("link", name=view.GOV_LINK_LABEL)
    assert links.count() >= 1
    assert all(is_corpus_address(link.get_attribute("href")) for link in links.all())
    expect(details.get_by_text(ATTRIBUTION).first).to_be_visible()
    licence = details.get_by_role("link", name=view.LICENCE_LABEL)
    expect(licence).to_have_attribute("href", LICENCE_URL)
    save(chat, "example-1-answer.png", chat.get_by_test_id("stMainBlockContainer"))


def test_example_3_checks_the_documents_of_record_r_01(chat: Page) -> None:
    message = ask(chat, 3)
    expect(chat.locator(RECORD_BOX)).to_have_value("R-01")
    step = re.compile(r"^Tool: document check \(t\d+\)")
    expect(steps_of(message).get_by_text(step)).to_be_visible()
    assert answer_text(message).startswith("The fictitious application record is not complete [T1]")
    # The plan's tool task: Streamlit draws its table on a canvas and keeps the text of the first
    # three columns (task, kind, query or tool) in a table for readers that cannot see it.
    plan = section(message, "Plan and tasks").locator("table[role=grid]")
    tool = plan.locator("td").filter(has_text=re.compile(r"^document check$"))
    expect(tool).to_have_count(1)
    expect(tool.locator("xpath=../td[2]")).to_have_text("tool")
    # Its result: the cited source [T1] holds the tool's input and result, as JSON.
    expect(details_of(message).get_by_text("[T1] Tool: document check", exact=True)).to_be_visible()
    result = section(message, "Input and result")
    open_json(result)
    expect(result).to_contain_text(re.compile(r'"status":\s*"ok"'))
    expect(result).to_contain_text(re.compile(r'"synthetic":\s*true'))
    # Details is open, with the plan's section: the picture shows the steps and the check.
    save(chat, "example-3-document-check.png", chat.get_by_test_id("stMainBlockContainer"))


def test_example_4_looks_up_the_department(chat: Page) -> None:
    message = ask(chat, 4)
    step = re.compile(r"^Tool: department lookup \(t\d+\)")
    expect(steps_of(message).get_by_text(step)).to_be_visible()
    assert "General Register Office" in answer_text(message)


def test_example_5_has_not_enough_evidence(chat: Page) -> None:
    message = ask(chat, 5)
    expect(
        message.get_by_test_id("stAlertContainer").filter(has_text="Not enough evidence")
    ).to_be_visible()
    details_of(message)  # the summary line and the steps are under Details, and the picture too
    expect(
        chat.get_by_text(re.compile(r"^Route: .+ · Outcome: not enough evidence"))
    ).to_be_visible()
    save(chat, "example-5-not-enough-evidence.png", chat.get_by_test_id("stMainBlockContainer"))


def test_a_run_shows_simulated_incidents_with_the_simulated_label(chat: Page) -> None:
    message = ask(chat, 5)
    badges = incident_labels(message)
    expect(badges.first).to_be_visible()
    steps = steps_of(message)
    incidents = steps.get_by_text(INCIDENT).filter(visible=True)
    assert incidents.count() == badges.count()
    expect(steps.get_by_text(view.SIMULATED_NOTE).first).to_be_visible()


@pytest.mark.browser_context_args(
    viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True
)
def test_the_page_reads_on_a_phone(chat: Page) -> None:
    message = ask(chat, 1)
    details_of(message)  # Details is open, with the sources and the step lines: no sideways scroll
    assert not chat.evaluate("document.documentElement.scrollWidth > window.innerWidth")
    answer = message.locator('[data-testid="stMarkdownContainer"]:not(details *) p').first
    scroll_to_top_of(answer)
    expect(answer).to_be_in_viewport()
    box = answer.bounding_box()
    assert 0 <= box["x"] and box["x"] + box["width"] <= 390
    save(chat, "phone.png")


def test_a_run_survives_a_dropped_page_connection(page: Page) -> None:
    """A phone that switches apps or locks its screen loses the page's connection in the middle of
    a run, and the page asks for a script run when it is back. The run goes on all the same."""
    page.add_init_script(KEEP_SOCKETS)
    page.goto("/")
    expect(page.get_by_role("heading", name=TITLE)).to_be_visible(timeout=60_000)
    page.locator(".st-key-empty_example_1 button").click()
    first_step = re.compile(f"^{view.NODE_WORDS['validate']}: ")
    expect(page.get_by_text(first_step).first).to_be_visible(timeout=60_000)
    closed = page.evaluate(CLOSE_SOCKETS)
    assert closed >= 1, "the page held no open websocket"
    ended = page.get_by_text(view.ENDED_EARLY)
    # Either end shows at once, so a page that lost the run fails here and not after the timeout.
    expect(details_fold(page).or_(ended)).to_be_visible(timeout=RUN_TIMEOUT_MS)
    expect(ended).to_have_count(0)
    expect(details_fold(page)).to_be_visible()


def choose_theme(page: Page, name: str) -> None:
    """Open the page's menu (the three dots) and choose System, Light or Dark."""
    page.get_by_test_id("stMainMenuButton").click()
    choice = page.get_by_test_id(f"stMainMenuItem-theme-{name}")
    choice.click()
    expect(choice).to_have_attribute("aria-checked", "true")


def let_the_script_run(page: Page) -> None:
    """Wait for the frame of the page's one script to load, which runs it, and a moment more."""
    page.locator("iframe").element_handle().content_frame().wait_for_load_state()
    page.wait_for_timeout(1_000)


@pytest.mark.browser_context_args(color_scheme="light")
def test_the_page_opens_dark_on_a_light_browser_and_the_menu_switches_it(page: Page) -> None:
    loads: list[str] = []
    page.on("load", lambda _: loads.append(page.url))
    ground = page.locator(APP)
    # A browser that prefers light: the page's one-time script saves Dark and reloads the page.
    page.goto("/")
    expect(ground).to_have_css("background-color", DARK_GROUND, timeout=60_000)
    # The reloaded page ran the script again, and it left the page alone: two loads in all.
    let_the_script_run(page)
    assert len(loads) == 2, "the page was loaded again after its one reload"
    choose_theme(page, "Light")
    expect(ground).to_have_css("background-color", LIGHT_GROUND)
    # Streamlit keeps the choice under the key that the script writes to.
    assert page.evaluate(CHOICE) == '"Light"'
    # The menu's highlight follows the choice within a tenth of a second: the picture waits for it.
    page.wait_for_timeout(500)
    save(page, "theme-light.png")
    page.reload()
    expect(page.get_by_role("heading", name=TITLE)).to_be_visible(timeout=60_000)
    let_the_script_run(page)
    expect(ground).to_have_css("background-color", LIGHT_GROUND)  # the script left the choice be
    choose_theme(page, "Dark")
    expect(ground).to_have_css("background-color", DARK_GROUND)
    assert page.evaluate(CHOICE) == '"Dark"'
