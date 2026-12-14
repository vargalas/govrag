"""Static checks of the browser's entry (plan 06.1-02, task 2; D6.1-21 to D6.1-26).

They read the Caddyfile and the front file as text and YAML, and run the certificate script in a
scratch folder with openssl. Caddy itself is not run here.
"""

from __future__ import annotations

import re
import stat
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CADDYFILE = ROOT / "deploy" / "proxy" / "Caddyfile"
MAKE_CERT = ROOT / "deploy" / "proxy" / "make-cert.sh"
FRONT = ROOT / "compose.front.yaml"
START_LINE = (
    'export PACKAGE_REVIEWER_HASH="$(printf %s "$PACKAGE_REVIEWER_HASH_B64" | base64 -d)"; '
    "exec caddy run --config /etc/caddy/Caddyfile --adapter caddyfile"
)
PORT = r"\$\{PACKAGE_PUBLISHED_PORT:\?[^}]*\}"
SESSION = "govrag_session={$PACKAGE_SESSION_TOKEN}"


def _lines() -> list[str]:
    """The Caddyfile's lines, trimmed, without blanks and comments."""
    text = CADDYFILE.read_text(encoding="utf-8")
    kept = [line.strip() for line in text.splitlines()]
    return [line for line in kept if line and not line.startswith("#")]


def _block(lines: list[str], start: int) -> list[str]:
    """The lines inside the block that opens at lines[start], up to its matching brace."""
    assert lines[start].endswith("{"), lines[start]
    depth = 0
    for index in range(start, len(lines)):
        depth += lines[index].count("{") - lines[index].count("}")
        # A placeholder such as {$NAME} opens and closes on its own line.
        if depth == 0:
            return lines[start + 1 : index]
    raise AssertionError("a block that is never closed")


def _start_of(lines: list[str], prefix: str) -> int:
    found = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    assert len(found) == 1, f"{prefix!r} should stand once, found {len(found)}"
    return found[0]


def _yaml(path: Path) -> dict[str, Any]:
    assert path.exists(), f"{path.name} is missing"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_the_caddyfile_has_one_site_and_asks_for_no_certificate_from_anyone() -> None:
    assert CADDYFILE.exists(), "deploy/proxy/Caddyfile is missing"
    raw = CADDYFILE.read_text(encoding="utf-8").splitlines()
    tops = [line for line in raw if line and not line[0].isspace() and line.endswith("{")]
    assert tops == ["{", ":8443 {"]
    lines = _lines()
    global_block = _block(lines, lines.index("{"))
    assert global_block == ["admin off", "auto_https off", "default_sni localhost"]
    site = _block(lines, lines.index(":8443 {"))
    assert "tls /certs/cert.pem /certs/key.pem" in site
    assert site.count("tls /certs/cert.pem /certs/key.pem") == 1


def test_one_route_asks_for_the_login_or_the_cookie_before_anything_answers() -> None:
    lines = _lines()
    matcher = _block(lines, _start_of(lines, "@no_session {"))
    assert matcher == [f"not header Cookie *{SESSION}*"]
    site = _block(lines, lines.index(":8443 {"))
    assert site.count("route {") == 1
    start = site.index("route {")
    route = _block(site, start)
    assert route[0] == "basic_auth @no_session {"
    auth = _block(route, 0)
    assert auth == ["reviewer {$PACKAGE_REVIEWER_HASH}"]
    after = route[len(auth) + 2 :]
    cookie = after[0]
    assert cookie.startswith("header @no_session Set-Cookie ")
    for part in (SESSION, "Path=/", "Secure", "HttpOnly", "SameSite=Strict"):
        assert part in cookie, part
    # The proxies come after the login and the cookie line; nothing answers outside the route.
    assert after[1] == "handle @grafana {"
    outside = site[:start] + site[start + len(route) + 2 :]
    assert [line for line in outside if line.startswith(("basic_auth", "reverse_proxy"))] == []
    assert [line for line in outside if line.startswith(("header ", "redir", "handle "))] == []


def test_both_proxies_remove_the_login_and_the_token_and_split_the_paths() -> None:
    lines = _lines()
    proxies = [i for i, line in enumerate(lines) if line.startswith("reverse_proxy")]
    assert [lines[i].split()[1] for i in proxies] == ["lgtm:3000", "ui:8501"]
    for index in proxies:
        body = _block(lines, index)
        assert "header_up -Authorization" in body
        cookie = [line for line in body if line.startswith("header_up Cookie ")]
        assert len(cookie) == 1 and "govrag_session" in cookie[0]
    assert "@grafana path /grafana /grafana/*" in lines
    grafana = _block(lines, _start_of(lines, "handle @grafana {"))
    assert grafana[0] == "uri strip_prefix /grafana"
    assert grafana[1].startswith("reverse_proxy lgtm:3000")
    page = _block(lines, _start_of(lines, "handle {"))
    assert page[0].startswith("reverse_proxy ui:8501")
    assert not any("strip_prefix" in line for line in page)
    errors = _block(lines, _start_of(lines, "handle_errors {"))
    assert any(line.startswith("respond @page_down") and line.endswith(" 502") for line in errors)


def test_no_route_leads_to_an_inner_service_and_no_secret_is_written_in_the_file() -> None:
    text = "\n".join(_lines())
    for upstream in re.findall(r"reverse_proxy\s+(\S+)", text):
        assert not re.search(r"api|doctoral-mock|postgres|llm|embed|4318", upstream), upstream
    assert not re.search(r"\b(api|doctoral-mock|postgres|llm|embed)\b", text)
    assert "4318" not in text
    assert not re.search(r"\$2[aby]\$", text), "a bcrypt hash is written in the Caddyfile"
    assert not re.search(r"[0-9a-f]{32,}", text), "a token or hash is written in the Caddyfile"
    assert set(re.findall(r"\{\$([A-Z0-9_]+)\}", text)) == {
        "PACKAGE_REVIEWER_HASH",
        "PACKAGE_SESSION_TOKEN",
    }


def test_the_proxy_runs_unprivileged_with_its_login_decoded_inside_and_one_port() -> None:
    proxy = _yaml(FRONT)["services"]["proxy"]
    assert proxy["user"] == "10001:10001"
    assert proxy["read_only"] is True
    assert proxy["cap_drop"] == ["ALL"]
    # Caddy's binary has a file capability, and its exec fails with none left (first start).
    assert proxy["cap_add"] == ["NET_BIND_SERVICE"]
    assert proxy["security_opt"] == ["no-new-privileges:true"]
    assert proxy["tmpfs"] == ["/config:uid=10001,gid=10001", "/data:uid=10001,gid=10001"]
    assert proxy["command"] == ["sh", "-c", START_LINE.replace("$", "$$")]
    assert len(proxy["ports"]) == 1
    assert re.fullmatch(rf"127\.0\.0\.1:{PORT}:8443", proxy["ports"][0])
    assert proxy["healthcheck"]["test"] == ["CMD", "nc", "-z", "127.0.0.1", "8443"]
    assert set(proxy["environment"]) == {"PACKAGE_REVIEWER_HASH_B64", "PACKAGE_SESSION_TOKEN"}
    assert all(str(v).startswith("${") and ":?" in str(v) for v in proxy["environment"].values())


def test_the_certificate_job_the_page_and_the_front_networks() -> None:
    config = _yaml(FRONT)
    services = config["services"]
    cert = services["proxy-cert"]
    assert cert["image"] == "govrag-app:local" and cert["network_mode"] == "none"
    assert "/app/deploy/proxy/make-cert.sh" in cert["entrypoint"]
    assert "proxy-tls:/certs" in cert["volumes"]
    proxy = services["proxy"]
    assert proxy["depends_on"]["proxy-cert"]["condition"] == "service_completed_successfully"
    assert "proxy-tls:/certs:ro" in proxy["volumes"]
    assert "./deploy/proxy/Caddyfile:/etc/caddy/Caddyfile:ro" in proxy["volumes"]
    assert set(proxy["networks"]) == {"edge", "front", "dash"}
    ui = services["ui"]
    assert ui["image"] == "govrag-ui:local" and ui["profiles"] == ["ui"]
    assert set(ui["networks"]) == {"front", "app"}
    env = ui["environment"]
    assert env["GOVRAG_UI_ALLOWED_HOSTS"].startswith("${PACKAGE_NAMES:?")
    assert env["GOVRAG_UI_API_URL"] == "http://api:8000"
    assert env["GOVRAG_UI_GRAFANA_URL"] == "/grafana"
    assert "GOVRAG_UI_TRACE_VIEW" not in env
    assert env["GOVRAG_TELEMETRY"] == "off"
    # The page is given no secret: no database password and no model key.
    assert not any(key.startswith("POSTGRES_") or key.endswith("_API_KEY") for key in env)
    assert config["networks"]["edge"] == {"driver": "bridge"}
    assert config["networks"]["front"] == {"internal": True}
    assert "proxy-tls" in config["volumes"]


def _run_cert(folder: Path, names: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["sh", str(MAKE_CERT), str(folder)],
        env={**env, "PACKAGE_NAMES": names},
        capture_output=True,
        text=True,
        timeout=60,
    )


def _openssl(*args: str, stdin: str | None = None) -> str:
    result = subprocess.run(
        ["openssl", *args], input=stdin, capture_output=True, text=True, timeout=60, check=True
    )
    return result.stdout


def _text_of(cert: Path) -> str:
    return _openssl("x509", "-in", str(cert), "-noout", "-text")


def test_make_cert_makes_one_certificate_for_the_names_and_keeps_it_until_they_change(
    tmp_path: Path, base_env: dict[str, str]
) -> None:
    assert MAKE_CERT.exists(), "deploy/proxy/make-cert.sh is missing"
    address = ".".join(["10", "20", "30", "40"])
    names = f"localhost,127.0.0.1,{address}"
    folder = tmp_path / "certs"
    folder.mkdir()
    result = _run_cert(folder, names, base_env)
    assert result.returncode == 0, result.stderr[-300:]
    cert, key = folder / "cert.pem", folder / "key.pem"
    text = _text_of(cert)
    assert "ecdsa-with-SHA256" in text
    assert re.search(r"prime256v1|P-256", text)
    assert "TLS Web Server Authentication" in text
    sans = re.search(r"Subject Alternative Name:\s*\n\s*(.*)", text)
    assert sans, "the certificate has no subject alternative names"
    assert {item.strip() for item in sans.group(1).split(",")} == {
        "DNS:localhost",
        "IP Address:127.0.0.1",
        f"IP Address:{address}",
    }
    dates = _openssl("x509", "-in", str(cert), "-noout", "-startdate", "-enddate")
    start, end = (
        datetime.strptime(line.split("=", 1)[1], "%b %d %H:%M:%S %Y %Z").replace(tzinfo=UTC)
        for line in dates.splitlines()
    )
    assert 364 <= (end - start).days <= 366
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    assert (folder / "names.txt").read_text(encoding="utf-8").strip() == names
    first = cert.read_bytes()
    # The same names: the certificate stays, so a device that accepted it meets no new one.
    assert _run_cert(folder, names, base_env).returncode == 0
    assert cert.read_bytes() == first
    # Other names: a new certificate, and the key is still private.
    other = _run_cert(folder, "localhost,127.0.0.1", base_env)
    assert other.returncode == 0, other.stderr[-300:]
    assert cert.read_bytes() != first
    assert "IP Address:" + address not in _text_of(cert)
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    # Fewer than 30 days left: a new certificate, though the names are the same.
    short = ["req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1"]
    short += ["-nodes", "-days", "10", "-subj", "/CN=localhost", "-keyout", str(key)]
    _openssl(*short, "-out", str(cert))
    old = cert.read_bytes()
    assert _run_cert(folder, "localhost,127.0.0.1", base_env).returncode == 0
    assert cert.read_bytes() != old
    # A name that could carry configuration text is refused.
    refused = _run_cert(folder, "localhost,evil\nDNS:other", base_env)
    assert refused.returncode != 0
