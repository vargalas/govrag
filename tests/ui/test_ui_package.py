"""The package of the interface, ``govrag.ui`` (plan 06-01, Task 2; D6-13, D6-15).

The package stays empty, so that the plans of Phase 6 add their modules to it without sharing a
file.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INIT = ROOT / "src" / "govrag" / "ui" / "__init__.py"
# D6-13: the interface talks to the API over HTTP only, so it loads none of GovRAG's core.
CORE = ("govrag.agent", "govrag.rag", "govrag.db", "govrag.llm")
PROBE = (
    "import json, sys\n"
    "import govrag\n"
    "before = set(sys.modules)\n"
    "import govrag.ui\n"
    "print(json.dumps({'file': govrag.ui.__file__, 'loaded': sorted(sys.modules),"
    " 'new': sorted(set(sys.modules) - before)}))\n"
)


def _import_in_a_child(base_env: dict[str, str]) -> dict:
    """What a new interpreter holds after ``import govrag.ui``."""
    result = subprocess.run(
        [sys.executable, "-I", "-c", PROBE],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr[-1500:]
    return json.loads(result.stdout)


def test_importing_the_package_loads_no_streamlit_and_no_core_module(
    base_env: dict[str, str],
) -> None:
    child = _import_in_a_child(base_env)
    assert Path(child["file"]).resolve() == INIT.resolve()
    loaded = child["loaded"]
    assert [name for name in loaded if name.split(".")[0] == "streamlit"] == []
    assert [name for name in loaded if name.startswith(CORE)] == []
    # The package imports nothing at all: importing it adds itself only.
    assert child["new"] == ["govrag.ui"]


def test_the_package_is_a_docstring_without_imports() -> None:
    tree = ast.parse(INIT.read_text(encoding="utf-8"))
    assert ast.get_docstring(tree)
    assert [node for node in ast.walk(tree) if isinstance(node, ast.Import | ast.ImportFrom)] == []
