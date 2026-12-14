"""The rule on imports (plan 06-07, Task 3; tests 34 to 36; D6-13, D6-15, T-06-61).

The interface's modules import nothing of the agent, the retrieval, the database or the model
clients, and the page holds layout and session state only. The package ``govrag.llm`` itself is
allowed through ``telemetry.start`` (S6-01, point 13): its own file imports the standard library and
``govrag.config`` only, and no model client.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "govrag"
APP = SRC / "ui" / "app.py"
FORBIDDEN = ("govrag.agent", "govrag.rag", "govrag.db", "govrag.llm")
FILES = [*sorted((SRC / "ui").glob("*.py")), SRC / "commands" / "ui.py"]


def imports_of(source: str, package: str) -> set[str]:
    """Every module that ``source`` imports, at any depth, relative imports resolved."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                base = ".".join([*parts, *([node.module] if node.module else [])])
            found.add(base)
            found |= {f"{base}.{alias.name}" for alias in node.names}
    return found


def forbidden_in(source: str, package: str) -> list[str]:
    return sorted(
        name
        for name in imports_of(source, package)
        if any(name == banned or name.startswith(f"{banned}.") for banned in FORBIDDEN)
    )


def package_of(path: Path) -> str:
    return ".".join(path.relative_to(SRC.parent).with_suffix("").parts[:-1])


# --- 34: the static rule ------------------------------------------------------------------------


def test_34_no_module_of_the_interface_imports_the_core() -> None:
    assert len(FILES) >= 7
    for path in FILES:
        assert forbidden_in(path.read_text(), package_of(path)) == [], path.name


def test_34_the_check_catches_an_import_wherever_it_stands() -> None:
    planted = [
        "import govrag.agent.nodes\n",
        "def f():\n    import govrag.agent.nodes\n",
        "def f():\n    from govrag.rag import retrieve\n",
        "class A:\n    def f(self):\n        from govrag import db\n",
        "from govrag.llm.client import chat\n",
        "from ..llm import client\n",
        "def f():\n    from .. import agent\n",
    ]
    for source in planted:
        assert forbidden_in(source, "govrag.ui"), source
    clean = "import govrag.ui.view\nfrom govrag.telemetry import label\nfrom govrag import ui\n"
    assert forbidden_in(clean, "govrag.ui") == []


# --- 35: what is loaded -------------------------------------------------------------------------

CHILD = """
import sys

import govrag.ui.client, govrag.ui.view, govrag.ui.theme, govrag.ui.runtime, govrag.ui.app
import govrag.commands.ui


def below(roots):
    return sorted(
        name for name in sys.modules if any(name == r or name.startswith(r + ".") for r in roots)
    )


print(below(("govrag.agent", "govrag.rag", "govrag.db", "govrag.llm")))
from govrag import telemetry
from govrag.config import load_settings

telemetry.start("ui", load_settings(), metrics=True)
print(below(("govrag.llm",)))
print(below(("openai", "langchain_openai", "langchain_core", "langgraph")))
"""


def test_35_the_loaded_modules_hold_the_model_package_only_through_telemetry_start(
    tmp_path,
) -> None:
    env = {**os.environ, "GOVRAG_TELEMETRY": "off"}
    done = subprocess.run(
        [sys.executable, "-I", "-c", CHILD],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-800:]
    assert done.stdout.splitlines() == ["[]", "['govrag.llm']", "[]"]


# --- 36: layout and session state only ----------------------------------------------------------


def test_36_the_page_imports_streamlit_the_standard_library_the_interface_and_telemetry() -> None:
    tree = ast.parse(APP.read_text())
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module
            modules.add(node.module)

    def allowed(name: str) -> bool:
        root = name.split(".")[0]
        return (
            root in sys.stdlib_module_names
            or root == "streamlit"
            or name == "govrag.telemetry"
            or name == "govrag.ui"
            or name.startswith("govrag.ui.")
        )

    assert modules
    assert not [name for name in sorted(modules) if not allowed(name)]
    roots = {name.split(".")[0] for name in modules}
    assert not roots & {"httpx", "re", "json"}
    loads = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr == "loads"
        and isinstance(node.value, ast.Name)
        and node.value.id == "json"
    ]
    assert not loads
