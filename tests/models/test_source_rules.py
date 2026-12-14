"""Rules on the parsed source of ``src/govrag`` (plan 02-04, test 39).

Read with ``ast``, so comments and docstrings do not count. The folder is walked, so the modules
of later plans are covered without an edit.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "govrag"
LLM = SRC / "llm"
BANNED_MODULES = {"tiktoken", "numpy"}
BANNED_KEYWORDS = {"http_client", "reasoning_effort"}


def _call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def breaches(source: str, *, llm_module: bool) -> list[str]:
    """Every rule the source breaks; ``llm_module`` adds the rules of ``src/govrag/llm``."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules = [node.module]
        for module in modules:
            top = module.split(".")[0]
            if top in BANNED_MODULES:
                found.append(f"imports {module}")
            if llm_module and top == "logging":
                found.append("imports logging")
        if isinstance(node, ast.ImportFrom) and any(
            alias.name == "OpenAIEmbeddings" for alias in node.names
        ):
            found.append("uses OpenAIEmbeddings")
        if (isinstance(node, ast.Name) and node.id == "OpenAIEmbeddings") or (
            isinstance(node, ast.Attribute) and node.attr == "OpenAIEmbeddings"
        ):
            found.append("uses OpenAIEmbeddings")
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if llm_module and name == "print":
                found.append("calls print")
            for keyword in node.keywords:
                if keyword.arg in BANNED_KEYWORDS:
                    found.append(f"passes {keyword.arg}")
                if keyword.arg == "reasoning" and name.endswith("ChatOpenAI"):
                    found.append("passes reasoning to ChatOpenAI")
    return found


def test_the_source_rules_hold() -> None:
    files = sorted(SRC.rglob("*.py"))
    assert len(files) >= 10
    assert any(LLM in path.parents for path in files)
    found = {
        str(path.relative_to(ROOT)): problems
        for path in files
        if (problems := breaches(path.read_text(encoding="utf-8"), llm_module=LLM in path.parents))
    }
    assert found == {}


def test_the_rule_check_can_fail() -> None:
    assert breaches("print('x')\n", llm_module=True) == ["calls print"]
    assert breaches("import logging\n", llm_module=True) == ["imports logging"]
    assert breaches("print('x')\nimport logging\n", llm_module=False) == []
    assert breaches("import numpy as np\n", llm_module=False) == ["imports numpy"]
    assert breaches("from langchain_openai import OpenAIEmbeddings\n", llm_module=False) == [
        "uses OpenAIEmbeddings"
    ]
    assert breaches("ChatOpenAI(http_client=c)\n", llm_module=False) == ["passes http_client"]
    assert breaches("x.GovragChatOpenAI(reasoning={'effort': 'low'})\n", llm_module=False) == [
        "passes reasoning to ChatOpenAI"
    ]
    assert breaches("Other(reasoning={'enabled': False})\n", llm_module=False) == []
    assert breaches("# print('x') and import logging\n", llm_module=True) == []
