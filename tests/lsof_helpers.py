"""Where lsof lives: /usr/sbin on macOS, /usr/bin on Linux (Debian, Ubuntu and their images)."""

from __future__ import annotations

from pathlib import Path

import pytest

LSOF_PATHS = ("/usr/sbin/lsof", "/usr/bin/lsof")


def lsof() -> str:
    """The absolute path of lsof, or a skip of the calling test when the machine has none."""
    for path in LSOF_PATHS:
        if Path(path).is_file():
            return path
    pytest.skip("lsof is installed at neither /usr/sbin/lsof nor /usr/bin/lsof")
