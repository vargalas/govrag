"""What the end-to-end tests share: asking the page a question, reading a run, asking Grafana.

A failed check here names what it looked for and never what it found in a log or a record: a log
that leaked a path of this machine would show it again in the failure.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from playwright.sync_api import Locator, Page, expect

from govrag.ui.view import DETAILS

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs" / "evidence" / "e2e"
DASHBOARD_FILES = ROOT / "observability" / "grafana" / "dashboards"
HOME = str(Path.home())

# The title and the labels of govrag/ui/app.py; the other words of the page are in govrag.ui.view.
TITLE = "GovRAG: UK passport questions (prototype)"
RECORD_LABEL = "Applicant record (synthetic)"
RUN_TIMEOUT_MS = 180_000


# --- the page ---------------------------------------------------------------------------------


def details_fold(page: Page) -> Locator:
    """The heading of the fold "Details" in the last chat message: the end of a run. A run that
    streams has none, and neither has a run that ended early."""
    message = page.get_by_test_id("stChatMessage").last
    return message.locator("summary").filter(has_text=DETAILS)


def ask(page: Page, number: int) -> Locator:
    """Press example ``number`` on the idle page, wait for the finished run, and return the
    assistant's message: the answer, then the folded Details with everything else."""
    page.locator(f".st-key-empty_example_{number} button").click()
    expect(details_fold(page)).to_be_visible(timeout=RUN_TIMEOUT_MS)
    return page.get_by_test_id("stChatMessage").last


def fold(message: Locator, title: str) -> Locator:
    """A fold of the message by its title, opened."""
    heading = message.locator("summary").filter(has_text=title)
    block = heading.locator("xpath=..")
    if block.get_attribute("open") is None:
        heading.click()
    return block


def details_of(message: Locator) -> Locator:
    """The fold "Details" of the message, opened. It is closed when the run is done, and holds the
    sources with the licence line, the summary line, the step lines and the seven folded
    sections."""
    return fold(message, DETAILS)


def steps_of(message: Locator) -> Locator:
    """The run's step lines and their simulated incidents. They have no fold of their own: they
    are the first blocks of Details, which this opens."""
    return details_of(message)


def incident_labels(message: Locator) -> Locator:
    """The SIMULATED labels of the step lines. The folded section "Simulated compliance runtime"
    under them holds the same incidents again, so only the labels in view count."""
    return steps_of(message).get_by_text("SIMULATED", exact=True).filter(visible=True)


def section(message: Locator, title: str) -> Locator:
    """A folded section of the message by its title, opened. The seven sections, and the sources'
    own folds, are in Details, which is opened first."""
    details_of(message)
    return fold(message, title)


def open_json(block: Locator) -> None:
    """Open the top level of each JSON view in ``block``: Streamlit shows it as ``{...}``."""
    expect(block.get_by_test_id("stJson").first).to_be_visible()
    for shown in block.get_by_test_id("stJson").all():
        shown.locator(".node-ellipsis").first.click()


def answer_text(message: Locator) -> str:
    """The Markdown of the message that is neither in a folded block nor a notice: the answer."""
    outside = (
        '[data-testid="stMarkdownContainer"]:not(details *):not([data-testid="stAlertContainer"] *)'
    )
    return "\n".join(message.locator(outside).all_inner_texts()).strip()


def run_record(message: Locator) -> str:
    """The text of the run record that the page holds, from which a run is identified."""
    block = section(message, "Run record")
    open_json(block)
    expect(block).to_contain_text("run_id")  # the view draws its keys a moment after the click
    return block.inner_text()


def scroll_to_top_of(target: Locator) -> None:
    """Scroll the page's own scrolling area until ``target`` is at its top, below the header.

    When a run ends the page scrolls itself, smoothly, to the bottom: a scroll made meanwhile is
    undone. So go on until ``target`` has stayed at the top for half a second."""
    for _ in range(20):
        target.evaluate(
            "el => { el.style.scrollMarginTop = '72px'; el.scrollIntoView({block: 'start'}); }"
        )
        target.page.wait_for_timeout(500)
        if 0 <= target.bounding_box()["y"] <= 100:
            return
    raise AssertionError("the answer did not stay at the top of the page")


def settled_height(target: Locator) -> int:
    """The height of ``target`` once it has stayed the same for half a second: a fold that was
    just opened takes a moment to grow the page."""
    last = -1.0
    for _ in range(20):
        height = target.bounding_box()["height"]
        if height == last:
            return int(height)
        last = height
        target.page.wait_for_timeout(500)
    raise AssertionError("the page did not stop growing")


def save(page: Page, name: str, element: Locator | None = None) -> Path:
    """Write one PNG into docs/evidence/e2e: the viewport, or ``element`` when it is given, for
    which the viewport is first made tall enough. A file of that name is replaced."""
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE / name
    # Nothing hides a path: a log that leaks the home folder must fail here, not show as a picture.
    assert HOME not in page.inner_text("body"), "a home folder is on the page"
    if element is None:
        page.screenshot(path=path)
    else:
        height = settled_height(element)
        page.set_viewport_size({"width": page.viewport_size["width"], "height": height + 300})
        page.wait_for_timeout(500)  # the page lays itself out again at the new height
        element.screenshot(path=path)
    return path


# --- Grafana ----------------------------------------------------------------------------------


def eventually[T](
    read: Callable[[], T], done: Callable[[T], bool], what: str, seconds: float = 60
) -> T:
    """Read until ``done`` accepts the value: the stores take a batch, a few seconds, to hold what
    a run sent. A failure names ``what`` and nothing else."""
    deadline = time.monotonic() + seconds
    while True:
        value = read()
        if done(value):
            return value
        if time.monotonic() > deadline:
            pytest.fail(f"{what}: not in Grafana after {seconds:.0f} s", pytrace=False)
        time.sleep(3)


class Grafana:
    """The three stores behind Grafana, asked through its datasource proxy with the reviewer's
    login: the proxy passes the request on as the anonymous viewer that Grafana sees."""

    def __init__(self, client: httpx.Client) -> None:
        self._client = client
        found = client.get("/grafana/api/datasources")
        assert found.status_code == 200, "Grafana does not list its datasources"
        self._uid = {source["type"]: source["uid"] for source in found.json()}

    def _ask(self, kind: str, path: str, **params: str) -> dict:
        response = self._client.get(
            f"/grafana/api/datasources/proxy/uid/{self._uid[kind]}{path}", params=params
        )
        assert response.status_code == 200, f"{kind} {path} answered {response.status_code}"
        return response.json()

    def prometheus(self, query: str) -> float:
        """The value of a query that sums to one number; none at all counts as 0."""
        result = self._ask("prometheus", "/api/v1/query", query=query)["data"]["result"]
        return float(result[0]["value"][1]) if result else 0.0

    def loki(self, query: str, since: float) -> list[dict[str, str]]:
        """The labels of each log line since ``since`` (seconds): the stream's own and the line's
        fields, which Loki keeps as labels too."""
        answer = self._ask(
            "loki",
            "/loki/api/v1/query_range",
            query=query,
            start=str(int(since * 1e9)),
            end=str(int((time.time() + 60) * 1e9)),
            limit="1000",
            direction="forward",
        )
        return [stream["stream"] for stream in answer["data"]["result"] for _ in stream["values"]]

    def tempo(self, query: str, since: float) -> list[dict]:
        """The traces that a TraceQL query finds since ``since`` (seconds), as Tempo lists them."""
        answer = self._ask(
            "tempo",
            "/api/search",
            q=query,
            start=str(int(since)),
            end=str(int(time.time()) + 60),
            limit="20",
        )
        return answer.get("traces", [])
