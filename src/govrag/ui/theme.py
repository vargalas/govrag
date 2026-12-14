"""The page's theme (D6-09): a calm, editorial case file, and never GOV.UK's look.

``govrag ui serve`` passes these as flag options through ``govrag.net.serve_streamlit``, so a
user's ``config.toml`` cannot change them (D6-14). No Streamlit import.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

# D6-09: warm paper, ink-coloured text and one deep green accent; brick red for failures only, and
# an ochre for simulated content only. The warm paper and ink palette has a dark twin: the same ink
# and green on a dark green-black ground, so a reader can choose. Neutrals are tinted, with no pure
# black or white. The two palettes are the theme's two variants (``theme.light.*`` and
# ``theme.dark.*``): Streamlit then offers System, Light and Dark in the page's menu, and gives each
# variant its own base. A top-level ``theme.base`` would have no effect on them, so none is set.
# The options at the top level (the radius and the three font words) are inherited by both
# variants. The font words name the faces that Streamlit bundles (Source Sans, Source Serif and
# Source Code), so the browser fetches no font. No value is an address, and there is no
# theme.fontFaces.
THEME: Mapping[str, str] = MappingProxyType(
    {
        "theme.baseRadius": "small",
        "theme.font": "sans-serif",
        "theme.headingFont": "serif",
        "theme.codeFont": "monospace",
        "theme.light.backgroundColor": "#F6F3EC",
        "theme.light.secondaryBackgroundColor": "#ECE6DA",
        "theme.light.textColor": "#1E2329",
        "theme.light.primaryColor": "#1F5C4A",
        "theme.light.linkColor": "#1F5C4A",
        "theme.light.borderColor": "#D8D0C2",
        "theme.light.redColor": "#9B2C2C",
        "theme.light.orangeColor": "#A86B12",
        "theme.dark.backgroundColor": "#161A18",
        "theme.dark.secondaryBackgroundColor": "#20251F",
        "theme.dark.textColor": "#E8E3D6",
        "theme.dark.primaryColor": "#3E8C6E",
        "theme.dark.linkColor": "#86C3A6",
        "theme.dark.borderColor": "#3A403B",
        "theme.dark.redColor": "#E8877C",
        "theme.dark.orangeColor": "#D9A54F",
    }
)

# Dark first. With no saved choice Streamlit uses "System", which follows the device, so a device
# set to light would open the page light. This static snippet runs once per browser: it saves
# "Dark" under the key that Streamlit 1.68 reads for the chosen theme, and reloads only when the
# device prefers light. The marker is saved first and read back, so a browser that keeps nothing
# is never sent into a reload loop, and the snippet never reloads twice. After that it does
# nothing: a choice made later in the page's menu is never touched. When the browser's storage is
# blocked it does nothing at all, and the page follows the device. The key is
# ``stActiveTheme-<path>-v2``; uv.lock pins the Streamlit release it belongs to, and the
# end-to-end test of the page checks it. The text holds no value from a user, a model or the API.
# One of its lines is longer than the linter's limit, and the text stays as it is.
DARK_FIRST_SCRIPT = """<script>
(() => {
  try {
    const w = window.parent, s = w.localStorage, mark = "govrag-dark-first";
    if (s.getItem(mark) !== null) return;
    s.setItem("stActiveTheme-" + w.location.pathname + "-v2", JSON.stringify("Dark"));
    s.setItem(mark, "1");
    if (s.getItem(mark) === "1" && !w.matchMedia("(prefers-color-scheme: dark)").matches) w.location.reload();
  } catch (e) {}
})();
</script>"""  # noqa: E501
