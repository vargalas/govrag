"""The committed list of the corpus pages, ``data/corpus/sources.json`` (plan 04-02, Task 1).

Tests 1 to 7, default suite. Tests 2 and 6 parse docs/DATA_SOURCES.md, so this file holds no
copy of the addresses or of the attribution. Test 5 uses invented entries in
``tmp_path``. Test 7 reads the parsed source of the corpus modules: only ``fetch.py`` may reach
the network (D4-03).
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from govrag.corpus.sources import (
    ATTRIBUTION,
    LICENCE,
    LICENCE_URL,
    SourcesError,
    is_corpus_address,
    load_sources,
)

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus"
DATA_SOURCES = ROOT / "docs" / "DATA_SOURCES.md"
SRC = ROOT / "src" / "govrag"
TOPICS = (
    "first-adult",
    "renewal",
    "child",
    "name-change",
    "countersigning",
    "identity-online",
    "photos",
    "paper-guidance",
    "fees",
    "processing-time",
    "urgent",
    "certificates",
    "advice",
    "check-and-send",
    "tracking",
    "lost-stolen",
)
NETWORK_MODULES = (
    "httpx",
    "requests",
    "urllib.request",
    "http.client",
    "socket",
    "govrag.corpus.fetch",
)


# --- the tables of the two documents ----------------------------------------------------------


def _section(text: str, heading: str) -> str:
    """The lines from the first line that starts with ``heading`` to the next ``## `` heading."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return "\n".join(lines[start:end])


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _table(section: str, first_column: str) -> list[dict[str, str]]:
    """The rows of the Markdown table whose header row starts with ``first_column``."""
    lines = section.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("|") and _cells(line)[0] == first_column:
            header = _cells(line)
            assert re.fullmatch(r"\|(?:-+\|)+", lines[index + 1]), "no separator under the header"
            rows = []
            for row in lines[index + 2 :]:
                if not row.startswith("|"):
                    break
                rows.append(dict(zip(header, _cells(row), strict=True)))
            return rows
    raise AssertionError(f"no table whose first column is {first_column!r}")


def _data_sources_rows() -> dict[int, dict[str, str]]:
    section = _section(DATA_SOURCES.read_text(encoding="utf-8"), "## Sources")
    rows: dict[int, dict[str, str]] = {}
    for row in _table(section, "Page"):
        match = re.match(r"(\d+)\. ", row["Page"])
        assert match, "a page cell does not start with its number"
        rows[int(match.group(1))] = row
    return rows


# --- tests 1 to 4: the committed list ----------------------------------------------------------


def test_1_sixteen_sources_numbered_in_order() -> None:
    sources = load_sources(CORPUS)
    assert [source.number for source in sources] == list(range(1, 17))
    assert [source.source_id for source in sources] == [f"p{n:02d}" for n in range(1, 17)]
    # The file is written with indent 2 and a final newline, the form write_sources copies.
    text = (CORPUS / "sources.json").read_text(encoding="utf-8")
    assert text == json.dumps(json.loads(text), ensure_ascii=False, indent=2) + "\n"


def test_2_addresses_and_offices_agree_with_data_sources() -> None:
    sources = load_sources(CORPUS)
    data = _data_sources_rows()
    assert sorted(data) == [source.number for source in sources]
    for source in sources:
        assert source.address == data[source.number]["Address"], source.source_id
        assert source.publishing_office == data[source.number]["Publishing office"], (
            source.source_id
        )


def test_3_every_licence_is_the_ogl_and_each_page_has_its_topic() -> None:
    sources = load_sources(CORPUS)
    assert LICENCE == "Open Government Licence v3.0"
    assert [source.licence for source in sources] == ["Open Government Licence v3.0"] * 16
    assert [source.topics for source in sources] == [(topic,) for topic in TOPICS]


def test_4_path_slug_and_file_name_of_page_8() -> None:
    source = load_sources(CORPUS)[7]
    assert source.number == 8
    assert source.path.startswith("/government/publications/")
    assert source.address == "https://www.gov.uk" + source.path
    assert source.slug == "guidance-for-paper-passport-applications-accessible"
    assert source.file_name == "08-guidance-for-paper-passport-applications-accessible.md"


# --- test 5: what load_sources refuses ---------------------------------------------------------


def _entry(n: int, /, **changes: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "number": n,
        "source_id": f"p{n:02d}",
        "address": f"https://www.gov.uk/made-up-page-{n}",
        "publishing_office": "Made-up Office",
        "licence": "Open Government Licence v3.0",
        "topics": [f"made-up-topic-{n}"],
    }
    entry.update(changes)
    return entry


def _write(corpus_dir: Path, data: object) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    (corpus_dir / "sources.json").write_text(text, encoding="utf-8")


def _entries(third: dict[str, object]) -> list[dict[str, object]]:
    return [_entry(1), _entry(2), third, _entry(4)]


def test_5_invented_entries_load_and_a_gap_in_the_numbers_is_in_order(tmp_path: Path) -> None:
    _write(tmp_path, {"format": 1, "sources": _entries(_entry(3))})
    sources = load_sources(tmp_path)
    assert [source.source_id for source in sources] == ["p01", "p02", "p03", "p04"]
    assert sources[2].topics == ("made-up-topic-3",)
    assert sources[2].file_name == "03-made-up-page-3.md"
    # A page taken out of the list leaves its number unused; the others keep theirs.
    _write(tmp_path, {"format": 1, "sources": [_entry(1), _entry(2), _entry(4)]})
    assert [source.number for source in load_sources(tmp_path)] == [1, 2, 4]


def test_5_a_missing_file_is_named(tmp_path: Path) -> None:
    with pytest.raises(SourcesError, match=r"^no corpus sources in "):
        load_sources(tmp_path)


@pytest.mark.parametrize(
    "data",
    [
        {"format": 2, "sources": [_entry(1)]},
        {"format": 0, "sources": [_entry(1)]},
        {"format": "1", "sources": [_entry(1)]},
        {"format": True, "sources": [_entry(1)]},
        {"sources": [_entry(1)]},
        {"format": 1, "sources": []},
        {"format": 1, "sources": {"made-up": 1}},
        {"format": 1, "sources": [_entry(1)], "made_up_key": 1},
        [_entry(1)],
    ],
    ids=[
        "format-2",
        "format-0",
        "format-as-text",
        "format-true",
        "no-format",
        "no-entry",
        "sources-not-a-list",
        "unknown-top-key",
        "not-an-object",
    ],
)
def test_5_a_format_other_than_1_or_another_shape_is_refused(tmp_path: Path, data: object) -> None:
    _write(tmp_path, data)
    with pytest.raises(SourcesError):
        load_sources(tmp_path)


def test_5_text_that_is_not_json_is_refused_without_its_text(tmp_path: Path) -> None:
    (tmp_path / "sources.json").write_text("{made-up-not-json\n", encoding="utf-8")
    with pytest.raises(SourcesError) as caught:
        load_sources(tmp_path)
    assert "made-up-not-json" not in str(caught.value)


def _without(key: str) -> dict[str, object]:
    entry = _entry(3)
    del entry[key]
    return entry


# Each case breaks entry 3 of four: (the entry, a word of it that the message must not hold or None
# where the bad value is empty or a number, the words of the rule that the message names).
BAD_ENTRIES = {
    "number-out-of-order": (_entry(3, number=1, source_id="p01"), None, "out of order"),
    "number-repeats": (_entry(3, number=2, source_id="p02"), None, "out of order"),
    "number-as-text": (_entry(3, number="3"), None, "whole number"),
    "number-true": (_entry(3, number=True), None, "whole number"),
    "number-over-99": (_entry(3, number=100, source_id="p100"), "p100", "whole number"),
    "source-id-one-digit": (_entry(3, source_id="p3"), None, "source id"),
    "source-id-other-letter": (_entry(3, source_id="q03"), "q03", "source id"),
    "source-id-other-number": (_entry(3, source_id="p05"), "p05", "source id"),
    "address-other-site": (
        _entry(3, address="https://www.example.org/made-up"),
        "example.org",
        "address must",
    ),
    "address-not-https": (
        _entry(3, address="http://www.gov.uk/made-up-page-3"),
        "http://",
        "address must",
    ),
    "address-with-query": (
        _entry(3, address="https://www.gov.uk/made-up?made-up-q=1"),
        "made-up-q",
        "address must",
    ),
    "address-with-fragment": (
        _entry(3, address="https://www.gov.uk/made-up#made-up-f"),
        "made-up-f",
        "address must",
    ),
    "address-ends-with-slash": (
        _entry(3, address="https://www.gov.uk/made-up-page-3/"),
        None,
        "address must",
    ),
    "address-capitals": (
        _entry(3, address="https://www.gov.uk/Made-Up-Page"),
        "Made-Up-Page",
        "address must",
    ),
    "address-repeats": (
        _entry(3, address="https://www.gov.uk/made-up-page-1"),
        "made-up-page-1",
        "repeats",
    ),
    "another-licence": (_entry(3, licence="Made-up Licence"), "Made-up Licence", "licence must"),
    "empty-office": (_entry(3, publishing_office=""), None, "publishing office"),
    "blank-office": (_entry(3, publishing_office="   "), None, "publishing office"),
    "no-topic": (_entry(3, topics=[]), None, "topics must"),
    "topic-with-capital": (_entry(3, topics=["Made-up"]), "Made-up", "topics must"),
    "topic-with-space": (_entry(3, topics=["made up"]), "made up", "topics must"),
    "topics-not-a-list": (_entry(3, topics="made-up-topic"), "made-up-topic", "topics must"),
    "missing-key": (_without("licence"), None, "keys"),
    "unknown-key": (_entry(3, made_up_key="made-up-value"), "made_up_key", "keys"),
    "not-an-object": ("made-up-entry", "made-up-entry", "object"),
}


@pytest.mark.parametrize("case", list(BAD_ENTRIES))
def test_5_a_bad_entry_is_refused_naming_its_number_and_no_value(tmp_path: Path, case: str) -> None:
    third, word, rule = BAD_ENTRIES[case]
    _write(tmp_path, {"format": 1, "sources": _entries(third)})
    with pytest.raises(SourcesError) as caught:
        load_sources(tmp_path)
    message = str(caught.value)
    assert re.findall(r"\bentry (\d+)", message) == ["3"], message
    assert rule in message, message
    if word is not None:
        assert word not in message
    # Never more than the number: no other value of the entry either.
    assert "made-up-page-3" not in message
    assert "Made-up Office" not in message
    assert "made-up-topic-3" not in message


# --- test 6: the attribution and the licence link ----------------------------------------------


def test_6_the_attribution_is_the_line_of_data_sources() -> None:
    quoted = [
        line
        for line in DATA_SOURCES.read_text(encoding="utf-8").splitlines()
        if line.startswith("> Contains public sector information")
    ]
    assert len(quoted) == 1
    assert ATTRIBUTION == quoted[0].removeprefix("> ")
    assert LICENCE in ATTRIBUTION
    assert LICENCE_URL in DATA_SOURCES.read_text(encoding="utf-8")


# --- test 7: only fetch.py reaches the network -------------------------------------------------


def _call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def network_imports(source: str, module: str, *, package: bool = False) -> list[str]:
    """The network modules that ``source`` imports, by their dotted names.

    ``module`` is the dotted name of the file, so that a relative import is resolved; ``package``
    is true for an ``__init__.py``.
    """
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = module.split(".") if package else module.split(".")[:-1]
                parts = parts[: len(parts) - (node.level - 1)]
                base = ".".join([*parts, *([node.module] if node.module else [])])
            names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Call) and _call_name(node.func) in {
            "import_module",
            "__import__",
        }:
            names = [
                arg.value
                for arg in node.args[:1]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            ]
        for name in names:
            if any(name == bad or name.startswith(bad + ".") for bad in NETWORK_MODULES):
                found.add(name)
    return sorted(found)


def _module_name(path: Path) -> str:
    parts = path.relative_to(SRC.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def test_7_no_corpus_module_but_fetch_imports_a_network_client() -> None:
    corpus = SRC / "corpus"
    files = [path for path in sorted(corpus.rglob("*.py")) if path != corpus / "fetch.py"]
    for folder in (SRC / "ingestion", SRC / "rag"):
        if folder.is_dir():
            files += sorted(folder.rglob("*.py"))
    assert {corpus / "__init__.py", corpus / "sources.py"} <= set(files)
    found = {
        str(path.relative_to(ROOT)): imports
        for path in files
        if (
            imports := network_imports(
                path.read_text(encoding="utf-8"),
                _module_name(path),
                package=path.name == "__init__.py",
            )
        )
    }
    assert found == {}


@pytest.mark.parametrize(
    "line",
    [
        "import httpx",
        "from httpx import Client",
        "import requests",
        "import requests.adapters",
        "import urllib.request",
        "from urllib import request",
        "from urllib.request import urlopen",
        "import http.client",
        "from http import client",
        "import socket",
        "from socket import create_connection",
        "import govrag.corpus.fetch",
        "from govrag.corpus import fetch",
        "from govrag.corpus.fetch import fetch_all",
        "from .fetch import fetch_all",
        "from . import fetch",
        "importlib.import_module('httpx')",
        "__import__('socket')",
    ],
)
def test_7_the_rule_finds_each_way_to_import_a_network_client(line: str) -> None:
    assert network_imports(line + "\n", "govrag.corpus.made_up") != []


def test_7_the_rule_resolves_relative_imports_in_a_package_and_a_subfolder() -> None:
    assert network_imports("from . import fetch\n", "govrag.corpus", package=True) == [
        "govrag.corpus.fetch"
    ]
    assert network_imports("from ..corpus import fetch\n", "govrag.rag.made_up") == [
        "govrag.corpus.fetch"
    ]


@pytest.mark.parametrize(
    "line",
    [
        "import urllib.parse",
        "from urllib.parse import urlsplit",
        "import http",
        "from html.parser import HTMLParser",
        "from govrag.corpus import sources",
        "from govrag.corpus import fetched_pages",
        "from .sources import load_sources",
        "import json",
        "# import httpx",
        "'import socket'",
    ],
)
def test_7_the_rule_lets_other_imports_through(line: str) -> None:
    assert network_imports(line + "\n", "govrag.corpus.made_up") == []


# --- plan 06-06, Task 1, test 12: the corpus's address rule as a public function ----------------

# Values that the rule refuses: other schemes, the bare site, look-alike hosts, a query, a
# fragment, capitals, a script address, a line break after a good address, and values that are
# not text at all. The interface makes a GOV.UK link only of an address that passes (D6-07).
NOT_CORPUS_ADDRESSES = [
    "http://www.gov.uk/a",
    "https://www.gov.uk",
    "https://www.gov.uk/",
    "https://www.gov.uk.evil.example/a",
    "https://evil.example/www.gov.uk/a",
    "https://www.gov.uk/a?b",
    "https://www.gov.uk/a#b",
    "https://www.gov.uk/A",
    "javascript:alert(1)",
    "https://www.gov.uk/renew-adult-passport\n",
    "https://www.gov.uk/renew-adult-passport\r",
    " https://www.gov.uk/renew-adult-passport",
    "https://gov.uk/renew-adult-passport",
    "https://www.gov.uk//renew-adult-passport",
    "",
    None,
    7,
    b"https://www.gov.uk/renew-adult-passport",
]


def test_is_corpus_address_holds_for_every_source_of_the_corpus() -> None:
    sources = load_sources(CORPUS)
    assert len(sources) == 16
    assert all(is_corpus_address(source.address) is True for source in sources)
    # A part of a guide has an address of its own under the page's; it passes too.
    assert is_corpus_address("https://www.gov.uk/renew-adult-passport/renew") is True


@pytest.mark.parametrize("value", NOT_CORPUS_ADDRESSES)
def test_is_corpus_address_refuses_other_values(value: object) -> None:
    assert is_corpus_address(value) is False


@pytest.mark.parametrize(
    "address",
    [
        "https://www.gov.uk/made-up-page-3",
        "https://www.gov.uk/made-up/part-2",
        *[value for value in NOT_CORPUS_ADDRESSES if isinstance(value, str)],
    ],
)
def test_load_sources_accepts_an_address_exactly_when_the_rule_does(
    tmp_path: Path, address: str
) -> None:
    _write(tmp_path, {"format": 1, "sources": _entries(_entry(3, address=address))})
    if is_corpus_address(address):
        assert load_sources(tmp_path)[2].address == address
    else:
        with pytest.raises(SourcesError, match="address must"):
            load_sources(tmp_path)
