"""Helpers of the burst in tests/services/test_observability.py (D5-22; 03-RECHECK.md, N5).

The burst sends real telemetry to the running lgtm and reads every panel back. Besides the burst,
two things could feed its checks:

- a GovRAG API that answers while it runs: its records would reach the default-view check, which
  cannot tell them from the burst's. The burst refuses to start while one answers;
- on the four panels that look back with ``[$__rate_interval]``, the samples of an earlier run.
  The burst reads those panels for its own servers only, by the port each sends as its instance.

The refusal probes the default port only (ruling S5-07, W8). Inside a test ``api_port(os.environ)``
is always 8000: tests/conftest.py removes every ``GOVRAG_`` variable from the test process before a
test runs, so a ``GOVRAG_API_PORT`` of the shell never arrives, and an API started on another port
is not seen here. The phase gate covers that case before the burst runs: its
``pgrep -f "[g]ovrag api serve"`` finds the API on any port.

This module imports httpx and the standard library only, and no fixture.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import httpx

INSTANCE_LABEL = "service_instance_id"
API_SERVICE = "govrag-api"
DEFAULT_API_PORT = 8000
PROBE_TIMEOUT_S = 2.0
DEFAULT_VIEW_HINT = (
    "a record labelled development arrived during the burst. Either a process of the burst ran "
    "outside the test profile, or another GovRAG process of the development profile sent "
    "telemetry while this test ran: stop it and run this file again at the next gate."
)

_NAMESPACE = 'service_namespace="govrag"'
_DIGITS = re.compile(r"[0-9]+")
_PORT = re.compile(r"[0-9]{1,5}")


def api_port(environ: Mapping[str, str]) -> int:
    """The API's port: ``GOVRAG_API_PORT``, or 8000 when it is unset or empty, as the settings."""
    text = environ.get("GOVRAG_API_PORT", "")
    if not text:
        return DEFAULT_API_PORT
    if not _PORT.fullmatch(text) or not 1 <= int(text) <= 65535:
        raise ValueError("GOVRAG_API_PORT must be a port from 1 to 65535")
    return int(text)


def api_answering(port: int) -> bool:
    """Whether a GovRAG API answers on ``127.0.0.1:<port>``.

    True only when ``GET /health`` answers 200, within ``PROBE_TIMEOUT_S``, with a JSON object whose
    ``service`` is ``govrag-api`` (the reply plan 05-06 gives the API). Nothing on the port, a
    server that does not answer in time, or another program there is False: another project's
    server on the port must not stop the burst.
    """
    try:
        with httpx.Client(timeout=PROBE_TIMEOUT_S, trust_env=False) as client:
            response = client.get(f"http://127.0.0.1:{port}/health")
        body = response.json()
    except (httpx.HTTPError, ValueError):
        return False
    return (
        response.status_code == 200
        and isinstance(body, dict)
        and body.get("service") == API_SERVICE
    )


def refusal(port: int) -> str:
    """The message the burst fails with while a GovRAG API answers on ``port``."""
    return (
        f"a GovRAG API answers on 127.0.0.1:{port}, and its records would reach this test's check "
        "of the default view: stop the API and run this file again."
    )


def own_instances(expr: str, instance_ids: Sequence[str]) -> str:
    """``expr`` read for the given servers only.

    Every ``service_namespace="govrag"`` of the expression gains
    ``, service_instance_id=~"<id>|<id>"``. A server sends its port as its instance, so the ids are
    digits. ``ValueError`` for an expression without that matcher, for no ids and for an id that
    is not digits, so a new panel cannot leave the narrowing without notice.
    """
    if isinstance(instance_ids, str):
        raise TypeError("instance_ids is a list of ids, not one string")
    if _NAMESPACE not in expr:
        raise ValueError(f"the query has no {_NAMESPACE} to narrow")
    if not instance_ids:
        raise ValueError("no instance to narrow the query to")
    if not all(isinstance(each, str) and _DIGITS.fullmatch(each) for each in instance_ids):
        raise ValueError("an instance id is a server's port: digits only")
    ids = "|".join(instance_ids)
    return expr.replace(_NAMESPACE, f'{_NAMESPACE}, {INSTANCE_LABEL}=~"{ids}"')
