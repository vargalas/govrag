"""Fixtures of the end-to-end tests: the running package, its login and its Grafana.

Run them with the package up (``scripts/package.sh up``):

    uv run --no-sync pytest -p no:cacheprovider -m e2e tests/e2e -q

The address is https://localhost:8443, behind the package's sign-in proxy, whose certificate is
self-signed: the tests do not verify it, and talk to this machine only. ``--base-url`` or the
variable ``PYTEST_BASE_URL`` names another address. A ``GOVRAG_`` variable cannot do it:
tests/conftest.py removes every one of them from the process before this file is read. The
login is ``reviewer``; its password is read from ``.env.reviewer-password`` at the root of
the repository.

The password is never shown. It is held in ``Password``, whose repr hides it. The page is driven
by the browser, whose context holds the login. Everything else goes through httpx, because a
failed call of Playwright's request API prints the Authorization header it sent, and that header
is the password in base64. Traces and videos hold that header too, so they are always off. What
Playwright writes on a failure goes to a folder of the system's temporary files, never to the
repository.

When nothing answers at the address the tests skip, with the reason.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from e2e_helpers import TITLE, Grafana
from playwright.sync_api import Page, expect

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URL = "https://localhost:8443"
USER = "reviewer"
PASSWORD_FILE = ROOT / ".env.reviewer-password"
PLAYWRIGHT_DEFAULT_OUTPUT = "test-results"


class Password(str):
    """The reviewer's password: a ``str`` whose repr hides it, so that a failed assertion, a dict
    of browser options or a list of fixtures cannot print it."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "Password(<hidden>)"


def pytest_configure(config: pytest.Config) -> None:
    # Traces and videos record the Authorization header: no run may switch them on.
    config.option.tracing = "off"
    config.option.video = "off"
    # Playwright's own output defaults to ./test-results, which .gitignore does not cover.
    if config.getoption("--output") == PLAYWRIGHT_DEFAULT_OUTPUT:
        output = Path(tempfile.gettempdir()) / f"govrag-e2e-{os.getpid()}"
        config.option.output = str(output)
        config.add_cleanup(lambda: shutil.rmtree(output, ignore_errors=True))


@pytest.fixture(scope="session")
def base_url(pytestconfig: pytest.Config) -> str:
    """The address under test: ``--base-url`` or ``PYTEST_BASE_URL``, else the package's own."""
    chosen = pytestconfig.getoption("--base-url") or pytestconfig.getini("base_url")
    return (chosen or DEFAULT_URL).rstrip("/")


@pytest.fixture(scope="session", autouse=True)
def package_answers(base_url: str) -> None:
    """Skip every test of this folder when nothing answers at the address. A 401 is an answer."""
    try:
        httpx.get(base_url + "/", verify=False, timeout=10)
    except (httpx.HTTPError, OSError, RuntimeError) as error:
        pytest.skip(
            f"nothing answers at {base_url} ({type(error).__name__}); "
            "start the package with scripts/package.sh up"
        )


@pytest.fixture(scope="session")
def password() -> Password:
    try:
        return Password(PASSWORD_FILE.read_text(encoding="utf-8").strip())
    except OSError:
        pytest.skip(
            f"the reviewer's password is not in {PASSWORD_FILE.name} at the repository root"
        )


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args: dict, password: Password) -> dict:
    return {
        **browser_context_args,
        "ignore_https_errors": True,
        "http_credentials": {"username": USER, "password": password},
        "viewport": {"width": 1280, "height": 900},
        # The page opens dark. A browser that prefers light meets the page's one-time reload, which
        # one test of test_e2e_page.py checks on purpose; the others run on a dark browser.
        "color_scheme": "dark",
    }


@pytest.fixture(scope="session")
def http(base_url: str, password: Password) -> Iterator[httpx.Client]:
    """A client that has signed in: the proxy's certificate is self-signed."""
    with httpx.Client(base_url=base_url, verify=False, auth=(USER, password), timeout=30) as client:
        yield client


@pytest.fixture(scope="session")
def grafana(http: httpx.Client) -> Grafana:
    return Grafana(http)


@pytest.fixture
def chat(page: Page) -> Page:
    """The package's page, loaded and idle."""
    page.goto("/")
    expect(page.get_by_role("heading", name=TITLE)).to_be_visible(timeout=60_000)
    expect(page.locator(".st-key-empty_example_1 button")).to_be_visible()
    return page
