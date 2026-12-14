"""The record of the snapshot, and what the corpus and index files hold.

Tests 14, 16 and 18, default suite. They read files only. docs/DATA_SOURCES.md records the
snapshot and is tied to the file it describes (data/corpus/manifest.json). No file of the corpus
or the code holds a vector, and the records hold no private address and no home path.

Each checker also runs on a counter-example built from parts at run time, so a checker that
cannot fail is caught, and no project-wide search finds the made-up values in this file.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA_SOURCES = ROOT / "docs" / "DATA_SOURCES.md"
MANIFEST = ROOT / "data" / "corpus" / "manifest.json"

ROUTE = "https://www.gov.uk/api/content/"
# The files of the corpus and of the code: none holds a vector.
VECTOR_FREE = [ROOT / "data", ROOT / "src"]
DECIMAL = r"-?[0-9]+\.[0-9]+(?:[eE][-+]?[0-9]+)?"
VECTOR_RUN = re.compile(rf"{DECIMAL}(?:\s*,\s*{DECIMAL}){{49,}}")
RECORDS = [
    DATA_SOURCES,
    ROOT / "data" / "corpus" / "README.md",
]
IPV4 = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?!\.?\d)")
HTTP = re.compile(r"http://[^\s`)\"'<>]+")
LOOPBACK_HTTP = re.compile(r"http://(?:127\.0\.0\.1|localhost)(?::\d+)?(?:/|$)")
HOME_PREFIXES = ("/Users/", "/home/")


@cache
def manifest() -> dict[str, Any]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def sections(path: Path) -> dict[str, str]:
    parts = re.split(r"^## (.+)$", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return {parts[i].strip(): parts[i + 1] for i in range(1, len(parts), 2)}


def vector_problems(text: str) -> bool:
    return VECTOR_RUN.search(text) is not None


def address_problems(text: str) -> list[str]:
    """IPv4 addresses other than 127.0.0.1, home paths, and http addresses off the loopback,
    where 127.0.0.1 and localhost both count as the loopback."""
    problems = [f"IPv4 address {ip}" for ip in sorted(set(IPV4.findall(text))) if ip != "127.0.0.1"]
    problems += [f"home path {prefix}" for prefix in HOME_PREFIXES if prefix in text]
    for url in HTTP.findall(text):
        url = url.rstrip(".,;:!?")
        if not LOOPBACK_HTTP.match(url):
            problems.append(f"http address {url}")
    return problems


# --- test 14: the snapshot in docs/DATA_SOURCES.md ------------------------------------------------


def test_14_data_sources_records_the_snapshot() -> None:
    text = DATA_SOURCES.read_text(encoding="utf-8")
    assert "No page text is stored yet" not in text
    assert "Proposed additions:" not in text
    provenance = sections(DATA_SOURCES)["Provenance and manifest"]
    days = sorted({page["date_fetched"] for page in manifest()["pages"]})
    assert len(days) == 1
    for phrase in (
        "data/corpus/manifest.json",
        days[0],
        ROUTE,
        "govrag corpus fetch",
        "govrag corpus verify",
        manifest()["corpus_hash"][:12],
        "Adopted additions",
    ):
        assert phrase in provenance, phrase
    for field in ("`title`", "`public_updated_at`", "`updated_at`", "`fetched_from`"):
        assert field in provenance, field
    for field in ("`source_id`", "`file`", "parts"):
        assert field in provenance, field
    not_verified = sections(DATA_SOURCES)["Not verified"]
    assert "visible page" in not_verified and "was not compared" in not_verified


# --- test 16: no vector in the files of the corpus and the code -----------------------------------


def test_16_no_file_of_the_corpus_or_the_code_holds_a_vector() -> None:
    vector = ", ".join(f"{(-1) ** i * (i + 1) / 1000:.4f}" for i in range(50))
    assert vector_problems(f"[{vector}]")
    assert not vector_problems(", ".join(["0.5"] * 49))
    assert not vector_problems(", ".join(str(i) for i in range(60)))
    checked = 0
    for folder in VECTOR_FREE:
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert not vector_problems(text), path.relative_to(ROOT).as_posix()
            checked += 1
    assert checked > 16


# --- test 18: no private address and no home path in the records ----------------------------------


def test_18_the_records_name_the_loopback_only_as_an_address() -> None:
    doc_ip = "192.0.2." + "10"
    home = "/" + "Users/someone"
    other_home = "/" + "home/someone"
    assert address_problems(
        f"{doc_ip} http://{doc_ip}:8080/x {home} {other_home} http://127.0.0.1.example.com"
    ) == [
        f"IPv4 address {doc_ip}",
        "home path /Users/",
        "home path /home/",
        f"http address http://{doc_ip}:8080/x",
        "http address http://127.0.0.1.example.com",
    ]
    assert address_problems("http://localhost:8501, http://127.0.0.1:13000/d/rag-logs.") == []
    assert address_problems("https://www.gov.uk/passport-fees at 127.0.0.1:15432") == []
    for path in RECORDS:
        assert address_problems(path.read_text(encoding="utf-8")) == [], path.name
