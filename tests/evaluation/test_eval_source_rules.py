"""Two rules on the parsed source of ``src/govrag/evaluation`` (plan 07-01, Task 2, test 18; D7-27).

The harness is an HTTP client of the API plus pure functions over files. So no module under the
folder imports LangGraph, LangChain and its sister packages, a model client, LangSmith, or the
project's own ``llm``, ``agent``, ``rag`` and ``api`` packages, and none finds a file through its
own location (``__file__``): the code runs from an installed wheel with ``/app`` as the working
directory (06.1). Read with ``ast``, so comments and docstrings do not count. The folder is walked,
so the modules of plans 07-02 to 07-07 are covered when they arrive.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALUATION = ROOT / "src" / "govrag" / "evaluation"
BANNED_TOP = {"langgraph", "openai", "langsmith"}
BANNED_PREFIX = "langchain"
BANNED_OWN = ("govrag.llm", "govrag.agent", "govrag.rag", "govrag.api")


def _banned(module: str) -> bool:
    top = module.split(".")[0]
    if top in BANNED_TOP or top.startswith(BANNED_PREFIX):
        return True
    return any(module == own or module.startswith(f"{own}.") for own in BANNED_OWN)


def breaches(source: str) -> list[str]:
    """Every rule the source breaks."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        candidates: list[str] = []
        if isinstance(node, ast.Import):
            candidates = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > 1:
                found.append("imports above its own package")
            if node.module:
                candidates = [node.module]
                candidates += [f"{node.module}.{alias.name}" for alias in node.names]
        if banned := next((module for module in candidates if _banned(module)), None):
            found.append(f"imports {banned}")
        if isinstance(node, ast.Name) and node.id == "__file__":
            found.append("uses __file__")
    return found


def test_the_harness_modules_import_no_agent_or_model_client_and_do_not_use_file() -> None:
    files = sorted(EVALUATION.rglob("*.py"))
    assert EVALUATION / "sets.py" in files
    found = {
        str(path.relative_to(ROOT)): problems
        for path in files
        if (problems := breaches(path.read_text(encoding="utf-8")))
    }
    assert found == {}


def test_the_rule_check_can_fail() -> None:
    assert breaches("from govrag.agent.nodes import INVALID_ANSWERS\n") == [
        "imports govrag.agent.nodes"
    ]
    assert breaches("from pathlib import Path\nHERE = Path(__file__).parent\n") == ["uses __file__"]
    assert breaches("import langgraph.graph\n") == ["imports langgraph.graph"]
    assert breaches("from langchain_core.messages import AIMessage\n") == [
        "imports langchain_core.messages"
    ]
    assert breaches("import openai\n") == ["imports openai"]
    assert breaches("import langsmith\n") == ["imports langsmith"]
    assert breaches("from govrag import llm\n") == ["imports govrag.llm"]
    assert breaches("from govrag.rag.search import search\n") == ["imports govrag.rag.search"]
    assert breaches("import govrag.api.app\n") == ["imports govrag.api.app"]
    assert breaches("from .. import agent\n") == ["imports above its own package"]
    # what the harness may import
    assert breaches("import json, hashlib\nfrom govrag.evaluation.sets import SetError\n") == []
    assert breaches("from govrag.config import Settings\nimport httpx\n") == []
    assert breaches("# import openai and __file__\n'''import langgraph'''\n") == []
