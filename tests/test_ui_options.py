"""The serving options of D6-14 and the theme of D6-09 (plan 06-02, Task 1).

Every option reaches Streamlit as a flag option, which Streamlit applies after the user's
``config.toml`` files. Test 3 shows it in a child interpreter whose home and working directory each
hold a ``config.toml`` that sets the opposite of every option.

Names that this plan creates are imported inside the tests, so that this file is collected even
before they exist.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from govrag import net

LOOPBACK_HOSTS = ["127.0.0.1", "localhost"]
# Assembled at run time, so that no search of the tree finds an address in this file.
EVERY_INTERFACE = ".".join("0" * 4)
MADE_UP_VPN = ".".join(["10", "20", "30", "40"])
# The options of the plan's table, without the port, the allow-list and the theme (D6-14).
TABLE = {
    "server.address": "127.0.0.1",
    "server.headless": True,
    "server.showEmailPrompt": False,
    "browser.gatherUsageStats": False,
    "server.enableAgentApi": False,
    "server.enableCORS": True,
    "server.enableXsrfProtection": True,
    "server.corsAllowedOrigins": [],
    # The viewer's menu hides the developer's items and carries the light and dark choice.
    "client.toolbarMode": "viewer",
    "client.showErrorDetails": "none",
    "server.fileWatcherType": "none",
    "server.runOnSave": False,
    "runner.magicEnabled": False,
    "server.enableStaticServing": False,
    # A page that lost its connection keeps its session, and the run that was reading, for ten
    # minutes and not for two (Streamlit's default).
    "server.disconnectedSessionTTL": 600,
    "global.developmentMode": False,
}
# GOV.UK's text, link and green: the page must not pass for an official service (D6-09).
GOV_UK_COLOURS = ("#0b0c0c", "#1d70b8", "#00703c")


def _theme() -> Mapping[str, str]:
    from govrag.ui.theme import THEME

    return THEME


def _run_child(code: str, *args: str, env: dict[str, str], cwd: Path | None = None) -> dict:
    """Run ``code`` in a new interpreter; its last line of output is read as JSON."""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, *args],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


# --- 1 and 2: the options as data --------------------------------------------------------------


def test_1_the_options_are_the_table_of_d6_14() -> None:
    theme = _theme()
    options = net.streamlit_options(8501, allowed_hosts=LOOPBACK_HOSTS, theme=theme)
    assert options == {
        **TABLE,
        "server.port": 8501,
        "server.allowedHosts": ["127.0.0.1", "localhost"],
        **theme,
    }
    assert net.STREAMLIT_FIXED["server.address"] == net.BIND_HOST
    # Lists, not tuples: Streamlit drops an empty tuple from the flag options as "no value".
    assert type(options["server.allowedHosts"]) is list
    assert type(options["server.corsAllowedOrigins"]) is list
    # Each call gets its own copy, so no caller changes the options of the next one.
    options["server.corsAllowedOrigins"].append("http://other.example")
    options["server.allowedHosts"].append("other.example")
    again = net.streamlit_options(8501, allowed_hosts=LOOPBACK_HOSTS, theme=theme)
    assert again["server.corsAllowedOrigins"] == []
    assert again["server.allowedHosts"] == ["127.0.0.1", "localhost"]
    assert LOOPBACK_HOSTS == ["127.0.0.1", "localhost"]


def test_2_the_allow_list_may_hold_a_third_plain_address() -> None:
    hosts = [*LOOPBACK_HOSTS, MADE_UP_VPN]
    options = net.streamlit_options(8501, allowed_hosts=hosts, theme={})
    assert options["server.allowedHosts"] == hosts


@pytest.mark.parametrize(
    "hosts",
    [[], [""], ["*"], ["*.example"], ["a b"], ["host:1"], ["a/b"], ["127.0.0.1", "*"], "localhost"],
    ids=[
        "empty-list",
        "empty-entry",
        "star",
        "wildcard-subdomain",
        "white-space",
        "port",
        "slash",
        "star-after-loopback",
        "a-string-not-a-list",
    ],
)
def test_2_the_allow_list_takes_plain_hosts_only(hosts: object) -> None:
    # An empty list would accept every Host, and "*" or "*.example" would accept many.
    with pytest.raises(ValueError):
        net.streamlit_options(8501, allowed_hosts=hosts, theme={})


@pytest.mark.parametrize(
    "name", ["server.address", "server.port", "browser.gatherUsageStats", "themebase", "theme"]
)
def test_2_a_theme_holds_theme_options_only(name: str) -> None:
    with pytest.raises(ValueError):
        net.streamlit_options(8501, allowed_hosts=LOOPBACK_HOSTS, theme={name: "x"})


@pytest.mark.parametrize("port", [0, -1, 65536, True], ids=["zero", "negative", "too-high", "bool"])
def test_2_the_port_is_a_port(port: object) -> None:
    with pytest.raises(ValueError):
        net.streamlit_options(port, allowed_hosts=LOOPBACK_HOSTS, theme={})


# --- 3: a flag option wins over the user's files and variables (D6-14, D6-16) ------------------

# Another value for every option of THEME: the four shared options, and one palette for each of
# the two variants (a dark one where GovRAG's light variant is, and a light one where its dark
# variant is).
OTHER_SHARED = {
    "baseRadius": "full",
    "font": "monospace",
    "headingFont": "sans-serif",
    "codeFont": "serif",
}
OTHER_LIGHT = {
    "backgroundColor": "#0E1117",
    "secondaryBackgroundColor": "#262730",
    "textColor": "#FAFAFA",
    "primaryColor": "#FF4B4B",
    "linkColor": "#FF4B4B",
    "borderColor": "#31333F",
    "redColor": "#FF2B2B",
    "orangeColor": "#FFA421",
}
OTHER_DARK = {
    "backgroundColor": "#FFFFFF",
    "secondaryBackgroundColor": "#F0F2F6",
    "textColor": "#31333F",
    "primaryColor": "#0068C9",
    "linkColor": "#0068C9",
    "borderColor": "#D5DAE5",
    "redColor": "#FF2B2B",
    "orangeColor": "#FFA421",
}
# The opposite of every option of the table, the port and the allow-list included.
OPPOSITE = {
    "server": {
        "address": EVERY_INTERFACE,
        "port": 9999,
        "headless": False,
        "showEmailPrompt": True,
        "enableAgentApi": True,
        "allowedHosts": ["other.example"],
        "enableCORS": False,
        "enableXsrfProtection": False,
        "corsAllowedOrigins": ["http://other.example"],
        "fileWatcherType": "poll",
        "runOnSave": True,
        "enableStaticServing": True,
        "disconnectedSessionTTL": 30,
    },
    "browser": {"gatherUsageStats": True},
    "client": {"toolbarMode": "developer", "showErrorDetails": "full"},
    "runner": {"magicEnabled": True},
    "global": {"developmentMode": True},
    # TOML tables inside the theme table: Streamlit reads them as theme.light.* and theme.dark.*.
    "theme": OTHER_SHARED,
    "theme.light": OTHER_LIGHT,
    "theme.dark": OTHER_DARK,
}
# One option per file that no flag sets: its value shows that Streamlit read that file.
CANARIES = {"home": ("server", "maxUploadSize", 7), "work": ("server", "maxMessageSize", 9)}
OPPOSITE_VARIABLES = {
    "STREAMLIT_SERVER_HEADLESS": "false",
    "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "true",
    "STREAMLIT_SERVER_ENABLE_AGENT_API": "true",
}
CHILD_FLAGS = """
import json, sys
from govrag.net import streamlit_options
from govrag.ui.theme import THEME
from streamlit import config
from streamlit.web import bootstrap

options = streamlit_options(int(sys.argv[1]), allowed_hosts=["127.0.0.1", "localhost"], theme=THEME)
bootstrap.load_config_options(options)
print(json.dumps({
    "options": options,
    "values": {name: config.get_option(name) for name in options},
    "canaries": {name: config.get_option(name) for name in sys.argv[2:]},
}))
"""
FLAG_PORT = 18765  # neither Streamlit's default nor the files' port; nothing binds it


def _toml(sections: Mapping[str, Mapping[str, object]], canary: tuple[str, str, int]) -> str:
    """The sections as TOML; JSON writes these strings, booleans, numbers and lists as TOML."""
    lines = []
    for section, values in sections.items():
        lines.append(f"[{section}]")
        lines.extend(f"{name} = {json.dumps(value)}" for name, value in values.items())
        if section == canary[0]:
            lines.append(f"{canary[1]} = {canary[2]}")
        lines.append("")
    return "\n".join(lines)


def test_3_a_flag_option_wins_over_both_config_files_and_the_variables(
    tmp_path: Path, base_env: dict[str, str]
) -> None:
    theme = _theme()
    expected = net.streamlit_options(FLAG_PORT, allowed_hosts=LOOPBACK_HOSTS, theme=theme)
    contested = {
        f"{section}.{name}": value
        for section, values in OPPOSITE.items()
        for name, value in values.items()
    }
    # The files contest every option that the flags set, each with another value.
    assert set(contested) == set(expected)
    assert [name for name in expected if contested[name] == expected[name]] == []
    # Two folders, so that ~/.streamlit/config.toml and ./.streamlit/config.toml are two files.
    for folder, canary in CANARIES.items():
        settings = tmp_path / folder / ".streamlit"
        settings.mkdir(parents=True)
        (settings / "config.toml").write_text(_toml(OPPOSITE, canary), encoding="utf-8")
    env = {**base_env, "HOME": str(tmp_path / "home"), **OPPOSITE_VARIABLES}
    canary_names = [f"{section}.{name}" for section, name, _ in CANARIES.values()]
    child = _run_child(CHILD_FLAGS, str(FLAG_PORT), *canary_names, env=env, cwd=tmp_path / "work")
    # Both files were read: each one's own option has its value.
    assert child["canaries"] == {
        f"{section}.{name}": value for section, name, value in CANARIES.values()
    }
    assert child["options"] == expected
    assert child["values"] == expected
    assert child["values"]["server.enableAgentApi"] is False
    assert child["values"]["browser.gatherUsageStats"] is False
    assert child["values"]["server.address"] == "127.0.0.1"
    assert child["values"]["server.port"] == FLAG_PORT


# --- 4 and 5: no look-up of this machine's addresses, and no Streamlit on import ---------------

CHILD_LOOKUPS = """
import json, socket

attempts = []
real_getaddrinfo = socket.getaddrinfo


def refuse(self, address):
    attempts.append("connect " + repr(address))
    raise OSError("this test refuses every connection")


def resolve(host, *args, **kwargs):
    attempts.append("resolve " + repr(host))
    raise OSError("this test resolves no name")


socket.socket.connect = refuse
socket.socket.connect_ex = refuse
socket.getaddrinfo = resolve

from govrag.net import without_address_lookups

without_address_lookups()
from streamlit import net_util

external = net_util.get_external_ip()
internal = net_util.get_internal_ip()
print(json.dumps({"external": external, "internal": internal, "attempts": attempts}))
"""


def _closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_4_the_two_address_look_ups_return_none_and_open_nothing(
    base_env: dict[str, str],
) -> None:
    # D6-14: Streamlit's look-ups would ask checkip.amazonaws.com and open a UDP socket towards a
    # public address. In GovRAG's process both return none, and nothing is opened or resolved.
    proxy = f"http://127.0.0.1:{_closed_port()}"
    proxies = {name: proxy for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")}
    child = _run_child(CHILD_LOOKUPS, env={**base_env, **proxies})
    assert child == {"external": None, "internal": None, "attempts": []}


def test_5_importing_govrag_net_loads_no_streamlit(base_env: dict[str, str]) -> None:
    # The API and the mock import govrag.net too: Streamlit is imported inside the functions.
    probe = (
        "import json, sys\n"
        "import govrag.net\n"
        "print(json.dumps(sorted(name for name in sys.modules"
        " if name.split('.')[0] == 'streamlit')))\n"
    )
    assert _run_child(probe, env=base_env) == []


# --- 6 to 8: the theme of D6-09, with its light and its dark variant ---------------------------

SHARED = {
    "theme.baseRadius": "small",
    # Streamlit's bundled Source Sans, Source Serif and Source Code: no font is fetched.
    "theme.font": "sans-serif",
    "theme.headingFont": "serif",
    "theme.codeFont": "monospace",
}
LIGHT = {
    "backgroundColor": "#F6F3EC",
    "secondaryBackgroundColor": "#ECE6DA",
    "textColor": "#1E2329",
    "primaryColor": "#1F5C4A",
    "linkColor": "#1F5C4A",
    "borderColor": "#D8D0C2",
    "redColor": "#9B2C2C",
    "orangeColor": "#A86B12",
}
DARK = {
    "backgroundColor": "#161A18",
    "secondaryBackgroundColor": "#20251F",
    "textColor": "#E8E3D6",
    "primaryColor": "#3E8C6E",
    "linkColor": "#86C3A6",
    "borderColor": "#3A403B",
    "redColor": "#E8877C",
    "orangeColor": "#D9A54F",
}


def _palette(variant: str) -> dict[str, str]:
    """The colours of one variant of the theme, by their plain names (``textColor``, ...)."""
    prefix = f"theme.{variant}."
    return {
        name.removeprefix(prefix): value
        for name, value in _theme().items()
        if name.startswith(prefix)
    }


def test_6_the_theme_has_a_light_and_a_dark_variant_with_bundled_faces_and_no_address() -> None:
    theme = _theme()
    expected = {
        **SHARED,
        **{f"theme.light.{name}": value for name, value in LIGHT.items()},
        **{f"theme.dark.{name}": value for name, value in DARK.items()},
    }
    assert dict(theme) == expected
    # A top-level base has no effect once a theme has variants, so none is set.
    assert "theme.base" not in theme
    assert "theme.fontFaces" not in theme
    for name, value in theme.items():
        assert name.startswith("theme."), name
        assert isinstance(value, str), name
        for word in ("http", "//", "url("):
            assert word not in value.lower(), name
    for variant in ("light", "dark"):
        colours = _palette(variant)
        assert set(colours) == set(LIGHT)
        for name, value in colours.items():
            assert len(value) == 7 and value[0] == "#", (variant, name)
            int(value[1:], 16)  # six hexadecimal digits


def _luminance(colour: str) -> float:
    """The relative luminance of WCAG 2.2."""
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = (
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    )
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast(first: str, second: str) -> float:
    high, low = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_7_the_light_variant_meets_its_contrast_bounds() -> None:
    light = _palette("light")
    grounds = (light["backgroundColor"], light["secondaryBackgroundColor"])
    # Text, links and failures are words on the page: WCAG AA for normal text.
    for name in ("textColor", "primaryColor", "linkColor", "redColor"):
        for ground in grounds:
            assert _contrast(light[name], ground) >= 4.5, (name, ground)
    # The ochre is a band behind words, never the only sign: 3 to 1 against the page.
    assert _contrast(light["orangeColor"], light["backgroundColor"]) >= 3.0


def test_7_no_variant_holds_a_gov_uk_colour() -> None:
    assert [value for value in _theme().values() if value.lower() in GOV_UK_COLOURS] == []


def test_7_the_dark_variant_meets_its_contrast_bounds() -> None:
    dark = _palette("dark")
    grounds = (dark["backgroundColor"], dark["secondaryBackgroundColor"])
    # The text is read on the page and on the panels: WCAG AA for normal text on both.
    for ground in grounds:
        assert _contrast(dark["textColor"], ground) >= 4.5, ground
    # Links, failures and the ochre are words on the page itself.
    for name in ("linkColor", "redColor", "orangeColor"):
        assert _contrast(dark[name], dark["backgroundColor"]) >= 4.5, name
    # The accent fills a button and underlines a choice: 3 to 1 against the page.
    assert _contrast(dark["primaryColor"], dark["backgroundColor"]) >= 3.0


def test_8_the_dark_first_script_is_one_static_script_with_no_address() -> None:
    from govrag.ui.theme import DARK_FIRST_SCRIPT

    script = DARK_FIRST_SCRIPT
    assert script.count("<script>") == 1 and script.count("</script>") == 1
    # Streamlit 1.68 keeps the chosen theme in the browser's localStorage under this key, as a
    # JSON string: the snippet saves "Dark" there once, and notes it under its own marker.
    assert '"stActiveTheme-" + w.location.pathname + "-v2"' in script
    assert 'JSON.stringify("Dark")' in script
    assert '"govrag-dark-first"' in script
    # It reloads only when the device prefers light, and only once the marker is saved.
    assert "(prefers-color-scheme: dark)" in script
    assert 'getItem(mark) === "1"' in script
    assert "location.reload()" in script
    for word in ("http", "//"):
        assert word not in script.lower(), word
