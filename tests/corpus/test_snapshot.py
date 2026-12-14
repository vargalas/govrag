"""The snapshot, its manifest and the offline check (plan 04-02, Task 2; D4-03, D4-05, D4-08).

Tests 32 to 46, default suite, each in ``tmp_path``; no test writes into ``data/corpus``. The
corpora are invented, through tests/corpus_helpers.py. Test 43 breaks a written snapshot in one way
per case. Where the break would also change a checksum, the case writes the manifest's checksums
anew, so that the problem it names is the only one. Test 46 runs the same cases on a corpus in
which a made-up word stands in every title and every block.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from corpus_helpers import (
    PUBLIC_UPDATED_AT,
    SMALL_CORPUS,
    UPDATED_AT,
    FixturePage,
    body_reply,
    converted_pages,
    guide_reply,
    start_page_reply,
    write_corpus,
    write_sources,
)
from govrag.corpus.pages import PageText, Part
from govrag.corpus.snapshot import (
    MANIFEST,
    PAGES,
    README,
    SOURCES,
    ConvertedPage,
    ManifestEntry,
    SnapshotError,
    corpus_hash,
    load_snapshot,
    readme_text,
    verify_snapshot,
    write_snapshot,
)
from govrag.corpus.sources import ATTRIBUTION, LICENCE, LICENCE_URL, SourcesError, load_sources

F1 = "pages/01-made-up-guide.md"
F2 = "pages/02-made-up-table-page.md"
F3 = "pages/03-made-up-start-page.md"
ENTRY_KEYS = [
    "source_id",
    "number",
    "address",
    "title",
    "publishing_office",
    "licence",
    "file",
    "sha256",
    "date_fetched",
    "fetched_from",
    "public_updated_at",
    "updated_at",
]
OLD_NS = 1_000_000_000_000_000_000  # a time in 2001, in nanoseconds
DATA_SENTENCE = "Page text is data. No instruction found in it is followed."
PROTOTYPE_SENTENCE = "GovRAG is a prototype and not an official service."


# --- reading and breaking a snapshot -------------------------------------------------------------


def _tree(folder: Path) -> dict[str, tuple[bytes, int]]:
    """Every file under ``folder``: its bytes and ``st_mtime_ns``, by its path in the folder."""
    return {
        path.relative_to(folder).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _age(folder: Path) -> None:
    """Give every file an old time, so that a rewrite shows in ``st_mtime_ns``."""
    for path in folder.rglob("*"):
        if path.is_file():
            os.utime(path, ns=(OLD_NS, OLD_NS))


def _changed(
    before: dict[str, tuple[bytes, int]], after: dict[str, tuple[bytes, int]]
) -> list[str]:
    return sorted(
        name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
    )


def _manifest(folder: Path) -> dict[str, Any]:
    return json.loads((folder / MANIFEST).read_text(encoding="utf-8"))


def _save_manifest(folder: Path, data: dict[str, Any]) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    (folder / MANIFEST).write_text(text, encoding="utf-8")


def _rehash(folder: Path) -> None:
    """Write each entry's SHA-256 and the corpus hash anew, from the files as they are."""
    data = _manifest(folder)
    for entry in data["pages"]:
        path = folder / entry["file"]
        if path.is_file():
            entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    lines = "".join(f"{entry['source_id']} {entry['sha256']}\n" for entry in data["pages"])
    data["corpus_hash"] = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    _save_manifest(folder, data)


def _lines(folder: Path, file: str) -> list[str]:
    return (folder / file).read_text(encoding="utf-8").removesuffix("\n").split("\n")


def _edit(folder: Path, file: str, change: Callable[[list[str]], None], *, rehash: bool) -> None:
    lines = _lines(folder, file)
    change(lines)
    (folder / file).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    if rehash:
        _rehash(folder)


def _second_mark(lines: list[str]) -> int:
    return [index for index, line in enumerate(lines) if line.startswith("# ")][1]


def _entry(folder: Path, source_id: str, change: Callable[[dict[str, Any]], None]) -> None:
    data = _manifest(folder)
    change(next(entry for entry in data["pages"] if entry["source_id"] == source_id))
    _save_manifest(folder, data)


def _drop_source(folder: Path, source_id: str) -> None:
    data = json.loads((folder / SOURCES).read_text(encoding="utf-8"))
    data["sources"] = [entry for entry in data["sources"] if entry["source_id"] != source_id]
    (folder / SOURCES).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf-8")


def _readme(folder: Path, old: str, new: str) -> None:
    text = (folder / README).read_text(encoding="utf-8")
    assert old in text
    (folder / README).write_text(text.replace(old, new), encoding="utf-8")


def _symlink(folder: Path) -> None:
    target = folder.parent / f"{folder.name}-elsewhere.md"
    target.write_bytes((folder / F2).read_bytes())
    (folder / F2).unlink()
    (folder / F2).symlink_to(target)


def _swap_first_two(folder: Path) -> None:
    data = _manifest(folder)
    data["pages"][0], data["pages"][1] = data["pages"][1], data["pages"][0]
    _save_manifest(folder, data)
    _rehash(folder)


def _without_entry(folder: Path, source_id: str) -> None:
    data = _manifest(folder)
    entry = next(entry for entry in data["pages"] if entry["source_id"] == source_id)
    data["pages"].remove(entry)
    _save_manifest(folder, data)
    (folder / entry["file"]).unlink()
    _rehash(folder)


def _set_corpus_hash(folder: Path) -> None:
    data = _manifest(folder)
    data["corpus_hash"] = "0" * 64
    _save_manifest(folder, data)


def _set_format(folder: Path) -> None:
    data = _manifest(folder)
    data["format"] = 2
    _save_manifest(folder, data)


def _raw_edit(folder: Path, change: Callable[[bytes], bytes]) -> None:
    (folder / F2).write_bytes(change((folder / F2).read_bytes()))
    _rehash(folder)


# Each case breaks a snapshot of SMALL_CORPUS in one way: (the break, the problems it gives).
Break = Callable[[Path], None]
FIXED_FIELDS = ("address", "date_fetched", "sha256", "licence", "publishing_office")
VERIFY_CASES: dict[str, tuple[Break, list[str]]] = {
    "page-file-edited-after-the-write": (
        lambda f: _edit(f, F2, lambda ls: ls.__setitem__(0, ls[0] + " made-up"), rehash=False),
        [f"{F2}: the SHA-256 of the file does not match its manifest entry"],
    ),
    "edited-file-whose-edit-also-breaks-the-line-format": (
        lambda f: _edit(f, F2, lambda ls: ls.insert(1, ""), rehash=False),
        [f"{F2}: the SHA-256 of the file does not match its manifest entry"],
    ),
    "page-file-missing": (
        lambda f: (f / F3).unlink(),
        [f"{F3}: the file is missing"],
    ),
    "further-file-in-pages": (
        lambda f: (f / PAGES / "04-made-up-extra.md").write_text("Made-up.\n", "utf-8"),
        ["pages/04-made-up-extra.md: a file that the manifest does not list"],
    ),
    # Finder's .DS_Store is no problem (test 43, ruling 187); every other hidden file still is.
    "another-hidden-file-in-pages": (
        lambda f: (f / PAGES / ".made-up-hidden").write_bytes(b"\x00"),
        ["pages/.made-up-hidden: a file that the manifest does not list"],
    ),
    "folder-in-pages": (
        lambda f: (f / PAGES / "made-up-folder").mkdir(),
        ["pages/made-up-folder: a folder; pages/ holds the page files only"],
    ),
    "guide-part-line-changed": (
        lambda f: _edit(
            f, F1, lambda ls: ls.__setitem__(_second_mark(ls), "# Made-up changed"), rehash=True
        ),
        [f"{F1}: the # lines do not match the parts in the manifest"],
    ),
    "guide-part-line-removed": (
        lambda f: _edit(f, F1, lambda ls: ls.pop(_second_mark(ls)), rehash=True),
        [f"{F1}: the # lines do not match the parts in the manifest"],
    ),
    "guide-parts-in-another-order": (
        lambda f: _entry(f, "p01", lambda e: e["parts"].reverse()),
        [f"{F1}: the # lines do not match the parts in the manifest"],
    ),
    "page-without-parts-with-a-part-line": (
        lambda f: _edit(f, F2, lambda ls: ls.insert(1, "# Made-up mark"), rehash=True),
        [f"{F2}: line 2 is a # line, and a page without parts has none"],
    ),
    "entries-out-of-page-order": (
        _swap_first_two,
        ["manifest.json, p01: the entry is not in page order"],
    ),
    "another-licence": (
        lambda f: _entry(f, "p02", lambda e: e.__setitem__("licence", "Made-up Licence")),
        ["manifest.json, p02: the licence is not the Open Government Licence v3.0"],
    ),
    **{
        f"entry-without-{field}": (
            lambda f, field=field: _entry(f, "p02", lambda e: e.pop(field)),
            [f"manifest.json, p02: the field {field} is missing"],
        )
        for field in FIXED_FIELDS
    },
    "corpus-hash-that-does-not-match": (
        _set_corpus_hash,
        ["manifest.json: the corpus_hash does not match the entries"],
    ),
    "entry-whose-source-sources-json-does-not-hold": (
        lambda f: _drop_source(f, "p03"),
        ["manifest.json, p03: sources.json holds no source p03"],
    ),
    "source-without-an-entry": (
        lambda f: _without_entry(f, "p03"),
        ["sources.json, p03: the source has no entry in manifest.json"],
    ),
    "readme-without-the-attribution": (
        lambda f: _readme(f, ATTRIBUTION + "\n", ""),
        ["README.md: the attribution line is missing"],
    ),
    "page-file-with-an-empty-line": (
        lambda f: _edit(f, F2, lambda ls: ls.insert(1, ""), rehash=True),
        [f"{F2}: line 2 is empty"],
    ),
    "page-file-with-a-line-that-ends-with-a-space": (
        lambda f: _edit(f, F2, lambda ls: ls.__setitem__(0, ls[0] + " "), rehash=True),
        [f"{F2}: line 1 ends with white space"],
    ),
    "page-file-with-a-line-that-ends-with-a-no-break-space": (
        lambda f: _edit(f, F2, lambda ls: ls.__setitem__(2, ls[2] + " "), rehash=True),
        [f"{F2}: line 3 ends with white space"],
    ),
    "page-file-with-text-not-in-nfc": (
        lambda f: _edit(f, F2, lambda ls: ls.__setitem__(0, ls[0] + " café"), rehash=True),
        [f"{F2}: line 1 is not in NFC"],
    ),
    # Beyond the plan's list: what the writer guarantees and the byte definition of a page file.
    "page-file-with-a-tab": (
        lambda f: _edit(f, F2, lambda ls: ls.__setitem__(0, ls[0] + "\tmade-up"), rehash=True),
        [f"{F2}: line 1 holds a tab"],
    ),
    "page-file-without-a-final-newline": (
        lambda f: _raw_edit(f, lambda data: data.removesuffix(b"\n")),
        [f"{F2}: the file does not end with a newline"],
    ),
    "page-file-with-a-byte-order-mark": (
        lambda f: _raw_edit(f, lambda data: b"\xef\xbb\xbf" + data),
        [f"{F2}: the file starts with a byte order mark"],
    ),
    "page-file-that-is-not-utf-8": (
        lambda f: _raw_edit(f, lambda data: b"\xff" + data),
        [f"{F2}: the file is not UTF-8 text"],
    ),
    "page-file-that-is-a-symbolic-link": (
        _symlink,
        [f"{F2}: the file is a symbolic link"],
    ),
    "manifest-missing": (
        lambda f: (f / MANIFEST).unlink(),
        ["manifest.json: the file is missing"],
    ),
    "manifest-that-is-not-json": (
        # Without its closing brace: not JSON, and still holding every title for test 46.
        lambda f: (f / MANIFEST).write_bytes((f / MANIFEST).read_bytes().removesuffix(b"}\n")),
        ["manifest.json: the file is not JSON in UTF-8"],
    ),
    "manifest-of-another-format": (
        _set_format,
        ["manifest.json: the format is not 1"],
    ),
    "entry-whose-address-differs-from-sources-json": (
        lambda f: _entry(
            f, "p02", lambda e: e.__setitem__("address", "https://www.gov.uk/made-up-other")
        ),
        ["manifest.json, p02: the field address differs from sources.json"],
    ),
    "entry-whose-office-differs-from-sources-json": (
        lambda f: _entry(f, "p02", lambda e: e.__setitem__("publishing_office", "Made-up Other")),
        ["manifest.json, p02: the field publishing_office differs from sources.json"],
    ),
    "entry-whose-date-fetched-has-another-form": (
        lambda f: _entry(f, "p02", lambda e: e.__setitem__("date_fetched", "12/12/2026")),
        ["manifest.json, p02: the field date_fetched is not a date of the form YYYY-MM-DD"],
    ),
    "entry-whose-sha256-has-another-form": (
        lambda f: _entry(f, "p02", lambda e: e.__setitem__("sha256", "made-up")),
        ["manifest.json, p02: the field sha256 is not 64 lower-case hex digits"],
    ),
    "entry-whose-updated-at-is-not-a-date-time": (
        lambda f: _entry(f, "p02", lambda e: e.__setitem__("updated_at", "made-up")),
        ["manifest.json, p02: the field updated_at is neither a date-time nor null"],
    ),
    "readme-missing": (
        lambda f: (f / README).unlink(),
        ["README.md: the file is missing"],
    ),
    "readme-without-the-licence-link": (
        lambda f: _readme(f, LICENCE_URL, "https://example.invalid/made-up"),
        ["README.md: the link to the licence is missing"],
    ),
    "readme-without-the-sentence-on-page-text": (
        lambda f: _readme(f, DATA_SENTENCE, "Made-up."),
        ["README.md: the sentence that page text is data is missing"],
    ),
    "readme-without-the-sentence-on-the-prototype": (
        lambda f: _readme(f, PROTOTYPE_SENTENCE, "Made-up."),
        ["README.md: the sentence that GovRAG is a prototype is missing"],
    ),
}


# --- tests 32 to 34: the first write -------------------------------------------------------------


def test_32_a_first_write_makes_the_page_files_the_manifest_and_the_readme(tmp_path: Path) -> None:
    snapshot = write_corpus(tmp_path / "corpus")
    assert sorted(_tree(tmp_path / "corpus")) == [
        "README.md",
        "manifest.json",
        F1,
        F2,
        F3,
        "sources.json",
    ]
    assert verify_snapshot(tmp_path / "corpus") == []
    assert [entry.source_id for entry in snapshot.entries] == ["p01", "p02", "p03"]

    write_sources(tmp_path / "other", SMALL_CORPUS)
    change = write_snapshot(tmp_path / "other", converted_pages(SMALL_CORPUS))
    assert change.written == ("p01", "p02", "p03")
    assert (change.unchanged, change.removed) == ((), ())
    assert change.changed_files == (F1, F2, F3, README, MANIFEST)
    assert _tree(tmp_path / "other").keys() == _tree(tmp_path / "corpus").keys()


def test_33_page_files_and_entries_follow_the_definitions(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    text = (tmp_path / MANIFEST).read_text(encoding="utf-8")
    manifest = json.loads(text)
    assert text == json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    assert "–" in text  # ensure_ascii=False: the dash of the table page's title stays a dash
    assert list(manifest) == ["format", "corpus_hash", "pages"]
    assert manifest["format"] == 1
    converted = converted_pages(SMALL_CORPUS)
    for entry, page in zip(manifest["pages"], converted, strict=True):
        data = (tmp_path / entry["file"]).read_bytes()
        assert not data.startswith(b"\xef\xbb\xbf")
        decoded = data.decode("utf-8")
        assert decoded.endswith("\n") and not decoded.endswith("\n\n")
        assert "" not in decoded[:-1].split("\n")
        assert decoded[:-1].split("\n") == list(page.page.lines)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert list(entry) == ENTRY_KEYS + (["parts"] if page.page.parts else [])
        assert entry["source_id"] == page.source.source_id
        assert entry["number"] == page.source.number
        assert entry["address"] == page.source.address
        assert entry["title"] == page.page.title
        assert entry["publishing_office"] == "Made-up Office"
        assert entry["licence"] == LICENCE
        assert entry["file"] == f"pages/{page.source.file_name}"
        assert entry["date_fetched"] == "2026-12-12"
        assert entry["fetched_from"] == "https://www.gov.uk/api/content" + page.source.path
        assert entry["public_updated_at"] == PUBLIC_UPDATED_AT
        assert entry["updated_at"] == UPDATED_AT
    assert manifest["pages"][0]["parts"] == [
        {"slug": "made-up-overview", "title": "Made-up overview"},
        {"slug": "made-up-details", "title": "Made-up details"},
    ]
    assert [entry["file"] for entry in manifest["pages"]] == [F1, F2, F3]


def test_34_the_corpus_hash_is_the_sha256_of_the_source_id_and_checksum_lines(
    tmp_path: Path,
) -> None:
    snapshot = write_corpus(tmp_path)
    manifest = _manifest(tmp_path)
    lines = "".join(f"{entry['source_id']} {entry['sha256']}\n" for entry in manifest["pages"])
    expected = hashlib.sha256(lines.encode("utf-8")).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{64}", expected)
    assert manifest["corpus_hash"] == expected
    assert corpus_hash(snapshot.entries) == expected
    assert snapshot.corpus_hash == expected
    assert corpus_hash(snapshot.entries[::-1]) != expected


# --- tests 35 to 38: the idempotent write --------------------------------------------------------


def test_35_a_second_write_of_the_same_pages_rewrites_nothing_and_names_them_unchanged(
    tmp_path: Path,
) -> None:
    write_corpus(tmp_path)
    _age(tmp_path)
    before = _tree(tmp_path)
    change = write_snapshot(tmp_path, converted_pages(SMALL_CORPUS))
    assert _tree(tmp_path) == before
    assert change.unchanged == ("p01", "p02", "p03")
    assert (change.written, change.removed, change.changed_files) == ((), (), ())
    assert change.corpus_hash == _manifest(tmp_path)["corpus_hash"]


def test_35_a_page_file_damaged_on_disk_is_not_unchanged_and_the_write_rewrites_it(
    tmp_path: Path,
) -> None:
    write_corpus(tmp_path)
    _edit(tmp_path, F2, lambda ls: ls.__setitem__(0, ls[0] + " made-up"), rehash=False)
    assert verify_snapshot(tmp_path) != []
    change = write_snapshot(tmp_path, converted_pages(SMALL_CORPUS, today="2026-12-13"))
    assert change.written == ("p02",)
    assert change.unchanged == ("p01", "p03")
    assert change.changed_files == (F2, MANIFEST)
    assert verify_snapshot(tmp_path) == []
    assert [entry["date_fetched"] for entry in _manifest(tmp_path)["pages"]] == [
        "2026-12-12",
        "2026-12-13",
        "2026-12-12",
    ]


def test_35_a_damaged_corpus_hash_with_unchanged_pages_rewrites_the_manifest_alone(
    tmp_path: Path,
) -> None:
    write_corpus(tmp_path)
    _set_corpus_hash(tmp_path)
    _age(tmp_path)
    before = _tree(tmp_path)
    change = write_snapshot(tmp_path, converted_pages(SMALL_CORPUS))
    assert change.unchanged == ("p01", "p02", "p03")
    assert change.changed_files == (MANIFEST,)
    assert _changed(before, _tree(tmp_path)) == [MANIFEST]
    assert verify_snapshot(tmp_path) == []


def test_35_an_entry_whose_file_differs_from_sources_json_is_not_unchanged_and_rewrites_it(
    tmp_path: Path,
) -> None:
    # The file is in the definition of an unchanged page: the same text, title and address under
    # another file name in the manifest is an entry that the write puts right.
    write_corpus(tmp_path)
    _entry(tmp_path, "p02", lambda entry: entry.__setitem__("file", "pages/02-made-up-old.md"))
    assert "manifest.json, p02: the field file differs from sources.json" in verify_snapshot(
        tmp_path
    )
    _age(tmp_path)
    before = _tree(tmp_path)
    change = write_snapshot(tmp_path, converted_pages(SMALL_CORPUS))
    assert change.written == ("p02",)
    assert change.unchanged == ("p01", "p03")
    assert change.changed_files == (MANIFEST,)
    assert _changed(before, _tree(tmp_path)) == [MANIFEST]
    assert _manifest(tmp_path)["pages"][1]["file"] == F2
    assert verify_snapshot(tmp_path) == []


def test_36_a_later_updated_at_and_date_fetched_rewrite_nothing_and_the_manifest_keeps_the_dates(
    tmp_path: Path,
) -> None:
    write_corpus(tmp_path)
    _age(tmp_path)
    before = _tree(tmp_path)
    later = tuple(
        page.with_reply(
            {
                **page.reply,
                "public_updated_at": "2026-12-01T00:00:00.000+00:00",
                "updated_at": "2026-12-02T00:00:00.000+00:00",
            }
        )
        for page in SMALL_CORPUS
    )
    change = write_snapshot(tmp_path, converted_pages(later, today="2026-12-13"))
    assert _tree(tmp_path) == before
    assert change.unchanged == ("p01", "p02", "p03")
    assert change.changed_files == ()
    for entry in _manifest(tmp_path)["pages"]:
        assert entry["date_fetched"] == "2026-12-12"
        assert entry["public_updated_at"] == PUBLIC_UPDATED_AT
        assert entry["updated_at"] == UPDATED_AT


def _table_with_a_changed_line() -> FixturePage:
    table = SMALL_CORPUS[1]
    reply = table.reply
    reply["details"]["body"] = reply["details"]["body"].replace("</p>", " made-up change</p>", 1)
    return table.with_reply(reply)


def test_37_one_changed_line_rewrites_that_page_file_and_the_manifest_only(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    _age(tmp_path)
    before = _tree(tmp_path)
    old = _manifest(tmp_path)["pages"]
    pages = (SMALL_CORPUS[0], _table_with_a_changed_line(), SMALL_CORPUS[2])
    change = write_snapshot(tmp_path, converted_pages(pages, today="2026-12-13"))
    assert _changed(before, _tree(tmp_path)) == [MANIFEST, F2]
    assert change.written == ("p02",)
    assert change.unchanged == ("p01", "p03")
    assert change.changed_files == (F2, MANIFEST)
    new = _manifest(tmp_path)["pages"]
    assert new[1]["sha256"] == hashlib.sha256((tmp_path / F2).read_bytes()).hexdigest()
    assert new[1]["sha256"] != old[1]["sha256"]
    assert new[1]["date_fetched"] == "2026-12-13"
    for index in (0, 2):
        assert json.dumps(new[index], ensure_ascii=False, indent=2) == json.dumps(
            old[index], ensure_ascii=False, indent=2
        )
    assert verify_snapshot(tmp_path) == []


def test_38_a_changed_title_rewrites_the_manifest_and_keeps_the_page_file(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    _age(tmp_path)
    before = _tree(tmp_path)
    table = SMALL_CORPUS[1]
    pages = (
        SMALL_CORPUS[0],
        table.with_reply({**table.reply, "title": "Made-up renamed page"}),
        SMALL_CORPUS[2],
    )
    change = write_snapshot(tmp_path, converted_pages(pages, today="2026-12-13"))
    assert _changed(before, _tree(tmp_path)) == [MANIFEST]
    assert change.written == ("p02",)
    assert change.changed_files == (MANIFEST,)
    entry = _manifest(tmp_path)["pages"][1]
    assert entry["title"] == "Made-up renamed page"
    assert entry["date_fetched"] == "2026-12-13"
    assert verify_snapshot(tmp_path) == []


# --- tests 39 to 41: what stops a write before it starts, and what it removes --------------------


def _copy_of_the_table_page() -> FixturePage:
    body = SMALL_CORPUS[1].reply["details"]["body"]
    return FixturePage.of(3, body_reply("/made-up-copy-page", "Made-up copy page", body))


def test_39_two_pages_with_the_same_text_stop_the_write_and_name_both_addresses(
    tmp_path: Path,
) -> None:
    pages = (SMALL_CORPUS[0], SMALL_CORPUS[1], _copy_of_the_table_page())
    message = (
        "two pages have the same text: https://www.gov.uk/made-up-table-page "
        "and https://www.gov.uk/made-up-copy-page"
    )
    write_sources(tmp_path / "new", pages)
    before = _tree(tmp_path / "new")
    with pytest.raises(SnapshotError) as caught:
        write_snapshot(tmp_path / "new", converted_pages(pages))
    assert str(caught.value) == message
    assert _tree(tmp_path / "new") == before

    write_corpus(tmp_path / "written")
    write_sources(tmp_path / "written", pages)
    _age(tmp_path / "written")
    before = _tree(tmp_path / "written")
    with pytest.raises(SnapshotError) as caught:
        write_snapshot(tmp_path / "written", converted_pages(pages))
    assert str(caught.value) == message
    assert _tree(tmp_path / "written") == before


def test_40_a_source_taken_out_of_sources_json_loses_its_file_and_its_entry(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    pages = (SMALL_CORPUS[0], SMALL_CORPUS[2])
    write_sources(tmp_path, pages)
    change = write_snapshot(tmp_path, converted_pages(pages))
    assert change.removed == ("p02",)
    assert change.unchanged == ("p01", "p03")
    assert change.written == ()
    assert change.changed_files == (F2, MANIFEST)
    assert not (tmp_path / F2).exists()
    assert [entry["source_id"] for entry in _manifest(tmp_path)["pages"]] == ["p01", "p03"]
    assert verify_snapshot(tmp_path) == []


def test_40_a_page_whose_address_changed_moves_to_its_new_file(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    table = SMALL_CORPUS[1]
    moved = FixturePage.of(
        2,
        {**table.reply, "base_path": "/made-up-moved-page"},
        topics=table.topics,
    )
    pages = (SMALL_CORPUS[0], moved, SMALL_CORPUS[2])
    write_sources(tmp_path, pages)
    change = write_snapshot(tmp_path, converted_pages(pages))
    new_file = "pages/02-made-up-moved-page.md"
    assert change.written == ("p02",)
    assert change.removed == ()
    assert change.changed_files == (new_file, F2, MANIFEST)
    assert not (tmp_path / F2).exists()
    assert (tmp_path / new_file).is_file()
    assert verify_snapshot(tmp_path) == []


def test_41_a_page_for_a_source_that_sources_json_does_not_hold_stops_the_write(
    tmp_path: Path,
) -> None:
    write_sources(tmp_path, SMALL_CORPUS[:2])
    before = _tree(tmp_path)
    with pytest.raises(SnapshotError) as caught:
        write_snapshot(tmp_path, converted_pages(SMALL_CORPUS))
    assert str(caught.value) == "a page for p03, which sources.json does not hold"
    assert _tree(tmp_path) == before


def test_41_a_source_without_a_page_stops_the_write(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    _age(tmp_path)
    before = _tree(tmp_path)
    with pytest.raises(SnapshotError) as caught:
        write_snapshot(tmp_path, converted_pages(SMALL_CORPUS[:2]))
    assert str(caught.value) == "no page for p03, which sources.json holds"
    assert _tree(tmp_path) == before


def _replace_page(page: ConvertedPage, **changes: Any) -> ConvertedPage:
    fields = {
        "title": page.page.title,
        "lines": page.page.lines,
        "parts": page.page.parts,
        "public_updated_at": page.page.public_updated_at,
        "updated_at": page.page.updated_at,
    }
    outer = {key: changes.pop(key) for key in ("fetched_from", "date_fetched") if key in changes}
    fields.update(changes)
    return ConvertedPage(
        source=page.source,
        page=PageText(**fields),
        fetched_from=outer.get("fetched_from", page.fetched_from),
        date_fetched=outer.get("date_fetched", page.date_fetched),
    )


# Each case changes the second page of SMALL_CORPUS: (the change, the message of the error).
BAD_PAGES: dict[str, tuple[Callable[[ConvertedPage], ConvertedPage], str]] = {
    "no-lines": (lambda p: _replace_page(p, lines=()), "the page for p02 has no lines"),
    "an-empty-line": (
        lambda p: _replace_page(p, lines=("Made-up.", "")),
        "the text of p02 breaks the line format: line 2 is empty",
    ),
    "a-line-with-a-line-break": (
        lambda p: _replace_page(p, lines=("Made-up\nbroken",)),
        "the text of p02 breaks the line format: line 1 holds a line break",
    ),
    "a-line-with-a-tab": (
        lambda p: _replace_page(p, lines=("Made-up\ttab",)),
        "the text of p02 breaks the line format: line 1 holds a tab",
    ),
    "a-line-that-ends-with-a-space": (
        lambda p: _replace_page(p, lines=("Made-up ",)),
        "the text of p02 breaks the line format: line 1 ends with white space",
    ),
    "a-line-not-in-nfc": (
        lambda p: _replace_page(p, lines=("café",)),
        "the text of p02 breaks the line format: line 1 is not in NFC",
    ),
    "a-line-that-is-not-text": (
        lambda p: _replace_page(p, lines=(7,)),
        "the text of p02 breaks the line format: line 1 is not a text",
    ),
    "a-part-line-on-a-page-without-parts": (
        lambda p: _replace_page(p, lines=("Made-up.", "# Made-up")),
        "the text of p02 breaks the line format: line 2 is a # line, and a page without parts has "
        "none",
    ),
    "part-lines-that-differ-from-the-parts": (
        lambda p: _replace_page(
            p, lines=("# Made-up one", "Made-up."), parts=(Part("made-up-one", "Made-up two"),)
        ),
        "the text of p02 breaks the line format: the # lines do not match the parts of the page",
    ),
    "a-blank-title": (
        lambda p: _replace_page(p, title=" "),
        "the page for p02 has a blank title",
    ),
    "a-date-fetched-of-another-form": (
        lambda p: _replace_page(p, date_fetched="12/12/2026"),
        "the page for p02 has a date_fetched that is not a date of the form YYYY-MM-DD",
    ),
    "a-blank-fetched-from": (
        lambda p: _replace_page(p, fetched_from=""),
        "the page for p02 has a blank fetched_from",
    ),
    "an-updated-at-that-is-not-a-date-time": (
        lambda p: _replace_page(p, updated_at="made-up"),
        "the page for p02 has a value of updated_at that is neither a date-time nor None",
    ),
}


@pytest.mark.parametrize("name", list(BAD_PAGES))
def test_41_a_page_that_breaks_a_rule_stops_the_write_before_any_write(
    tmp_path: Path, name: str
) -> None:
    change, message = BAD_PAGES[name]
    write_corpus(tmp_path)
    _age(tmp_path)
    before = _tree(tmp_path)
    pages = converted_pages(SMALL_CORPUS)
    pages[1] = change(pages[1])
    with pytest.raises(SnapshotError) as caught:
        write_snapshot(tmp_path, pages)
    assert str(caught.value) == message
    assert _tree(tmp_path) == before


def test_41_two_pages_for_one_source_or_another_source_stop_the_write(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    _age(tmp_path)
    before = _tree(tmp_path)
    pages = converted_pages(SMALL_CORPUS)
    with pytest.raises(SnapshotError) as caught:
        write_snapshot(tmp_path, [*pages, pages[1]])
    assert str(caught.value) == "two pages for p02"
    other = ConvertedPage(
        source=FixturePage.of(2, SMALL_CORPUS[1].reply, publishing_office="Made-up Other").source,
        page=pages[1].page,
        fetched_from=pages[1].fetched_from,
        date_fetched=pages[1].date_fetched,
    )
    with pytest.raises(SnapshotError) as caught:
        write_snapshot(tmp_path, [pages[0], other, pages[2]])
    assert str(caught.value) == "the page for p02 carries a source other than sources.json gives"
    assert _tree(tmp_path) == before


def test_41_a_manifest_that_cannot_be_read_stops_the_write(tmp_path: Path) -> None:
    write_corpus(tmp_path)
    (tmp_path / MANIFEST).write_text("[]\n", encoding="utf-8")
    _age(tmp_path)
    before = _tree(tmp_path)
    with pytest.raises(SnapshotError) as caught:
        write_snapshot(tmp_path, converted_pages(SMALL_CORPUS))
    assert str(caught.value) == (
        f"manifest.json in {tmp_path} cannot be read as a manifest of format 1; "
        "move it away to write the snapshot anew"
    )
    assert _tree(tmp_path) == before


# --- test 42: the README -------------------------------------------------------------------------


def test_42_the_readme_holds_the_attribution_the_licence_link_and_the_two_sentences(
    tmp_path: Path,
) -> None:
    write_corpus(tmp_path)
    text = (tmp_path / README).read_text(encoding="utf-8")
    assert text == readme_text()
    assert ATTRIBUTION in text.split("\n")
    assert LICENCE_URL in text
    assert DATA_SENTENCE in text
    assert PROTOTYPE_SENTENCE in text
    assert "no images, no logos and no pictures of passports" in text
    assert "`govrag corpus verify`" in text
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert not re.search(r"[0-9]{4}-[0-9]{2}-[0-9]{2}|\b(?:19|20)[0-9]{2}\b", readme_text())


def test_42_a_readme_that_differs_is_written_anew_and_the_pages_stay_unchanged(
    tmp_path: Path,
) -> None:
    write_corpus(tmp_path)
    _readme(tmp_path, PROTOTYPE_SENTENCE, "Made-up.")
    _age(tmp_path)
    before = _tree(tmp_path)
    change = write_snapshot(tmp_path, converted_pages(SMALL_CORPUS))
    assert change.unchanged == ("p01", "p02", "p03")
    assert change.changed_files == (README,)
    assert _changed(before, _tree(tmp_path)) == [README]
    assert (tmp_path / README).read_text(encoding="utf-8") == readme_text()


# --- test 43: the offline check names each problem -----------------------------------------------


@pytest.mark.parametrize("case", list(VERIFY_CASES))
def test_43_verify_names_the_problem(tmp_path: Path, case: str) -> None:
    corpus = tmp_path / "corpus"
    write_corpus(corpus)
    assert verify_snapshot(corpus) == []
    breaking, problems = VERIFY_CASES[case]
    breaking(corpus)
    assert verify_snapshot(corpus) == problems


def test_43_a_finder_file_is_no_problem(tmp_path: Path) -> None:
    # Finder leaves .DS_Store in a folder it opened, and .gitignore hides it from git status. The
    # check skips exactly that name (ruling 187, which reverses 04-02's ruling 17 for it); the
    # case "another-hidden-file-in-pages" keeps every other unlisted file a problem.
    corpus = tmp_path / "corpus"
    snapshot = write_corpus(corpus)
    (corpus / PAGES / ".DS_Store").write_bytes(b"\x00")
    (corpus / ".DS_Store").write_bytes(b"\x00")
    assert verify_snapshot(corpus) == []
    assert load_snapshot(corpus).corpus_hash == snapshot.corpus_hash


def test_43_a_folder_without_sources_json_is_a_sources_error_not_a_problem(tmp_path: Path) -> None:
    with pytest.raises(SourcesError, match=r"^no corpus sources in "):
        verify_snapshot(tmp_path)
    with pytest.raises(SourcesError, match=r"^no corpus sources in "):
        load_snapshot(tmp_path)


# --- tests 44 and 45: offline, and the loaded snapshot -------------------------------------------


def test_44_verify_and_load_work_with_the_socket_replaced_by_a_function_that_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_corpus(tmp_path)

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the offline check reached for the network")

    for name in ("socket", "create_connection", "getaddrinfo"):
        monkeypatch.setattr(socket, name, refuse)
    assert verify_snapshot(tmp_path) == []
    snapshot = load_snapshot(tmp_path)
    assert all(snapshot.lines_of(entry) for entry in snapshot.entries)
    (tmp_path / F3).unlink()
    assert verify_snapshot(tmp_path) == [f"{F3}: the file is missing"]


def test_45_load_snapshot_gives_the_entries_and_lines_of_gives_the_lines(tmp_path: Path) -> None:
    snapshot = write_corpus(tmp_path)
    assert snapshot.corpus_dir == tmp_path
    assert snapshot.sources == load_sources(tmp_path)
    converted = converted_pages(SMALL_CORPUS)
    assert [snapshot.lines_of(entry) for entry in snapshot.entries] == [
        list(page.page.lines) for page in converted
    ]
    data = _manifest(tmp_path)["pages"][1]
    assert snapshot.entries[1] == ManifestEntry(
        source_id="p02",
        number=2,
        address="https://www.gov.uk/made-up-table-page",
        title="Made-up table page – costs",
        publishing_office="Made-up Office",
        licence=LICENCE,
        file=F2,
        sha256=data["sha256"],
        date_fetched="2026-12-12",
        fetched_from="https://www.gov.uk/api/content/made-up-table-page",
        public_updated_at=PUBLIC_UPDATED_AT,
        updated_at=UPDATED_AT,
        parts=(),
    )
    assert snapshot.entries[0].parts == (
        Part("made-up-overview", "Made-up overview"),
        Part("made-up-details", "Made-up details"),
    )


def test_45_load_snapshot_refuses_a_snapshot_with_problems_and_gives_their_number(
    tmp_path: Path,
) -> None:
    write_corpus(tmp_path)
    (tmp_path / F3).unlink()
    # The number of problems, never their text (04-02's ruling 19), and the command that names
    # them (ruling 187).
    with pytest.raises(SnapshotError) as caught:
        load_snapshot(tmp_path)
    assert str(caught.value) == (
        f"the snapshot in {tmp_path} failed verification with 1 problem - run govrag corpus verify"
    )
    (tmp_path / PAGES / "04-made-up-extra.md").write_text("Made-up.\n", encoding="utf-8")
    with pytest.raises(SnapshotError) as caught:
        load_snapshot(tmp_path)
    assert str(caught.value) == (
        f"the snapshot in {tmp_path} failed verification with 2 problems - run govrag corpus verify"
    )


def test_45_lines_of_refuses_a_file_changed_after_the_load(tmp_path: Path) -> None:
    snapshot = write_corpus(tmp_path)
    _edit(tmp_path, F2, lambda ls: ls.__setitem__(0, ls[0] + " made-up"), rehash=False)
    with pytest.raises(SnapshotError) as caught:
        snapshot.lines_of(snapshot.entries[1])
    assert str(caught.value) == f"{F2}: the SHA-256 of the file does not match its manifest entry"
    (tmp_path / F2).unlink()
    with pytest.raises(SnapshotError) as caught:
        snapshot.lines_of(snapshot.entries[1])
    assert str(caught.value) == f"{F2}: the file is missing"


# --- test 46: no page text in a problem or an error ----------------------------------------------

WORD = "quokkaword"


def _corpus_with_the_word() -> tuple[FixturePage, ...]:
    """The paths of SMALL_CORPUS; the made-up word in every title, heading, cell and block."""
    return (
        FixturePage.of(
            1,
            guide_reply(
                "/made-up-guide",
                f"Made-up {WORD} guide",
                [
                    (
                        "made-up-overview",
                        f"Made-up {WORD} overview",
                        f"<p>Made-up {WORD} one.</p><h2>{WORD} heading</h2><p>{WORD} two.</p>",
                    ),
                    ("made-up-details", f"Made-up {WORD} details", f"<p>{WORD} three.</p>"),
                ],
            ),
        ),
        FixturePage.of(
            2,
            body_reply(
                "/made-up-table-page",
                f"Made-up {WORD} table page",
                f"<p>{WORD} four.</p><p>{WORD} five.</p><p>{WORD} six.</p>"
                f"<table><tr><td>{WORD}</td><td>{WORD} seven</td></tr></table>",
            ),
        ),
        FixturePage.of(
            3,
            start_page_reply(
                "/made-up-start-page",
                f"Made-up {WORD} start page",
                f"<p>{WORD} eight.</p>",
                f"<p>{WORD} nine.</p>",
                f"<p>{WORD} ten.</p>",
            ),
        ),
    )


def test_46_no_problem_and_no_error_message_holds_page_text(tmp_path: Path) -> None:
    pages = _corpus_with_the_word()
    messages: list[str] = []
    for index, case in enumerate(VERIFY_CASES):
        corpus = tmp_path / f"case-{index}"
        write_corpus(corpus, pages)
        assert WORD in (corpus / F2).read_text(encoding="utf-8")
        breaking, _ = VERIFY_CASES[case]
        breaking(corpus)
        problems = verify_snapshot(corpus)
        assert problems, case
        messages += problems
        with pytest.raises(SnapshotError) as caught:
            load_snapshot(corpus)
        messages.append(str(caught.value))

    corpus = tmp_path / "errors"
    snapshot = write_corpus(corpus, pages)
    converted = converted_pages(pages)
    body = pages[1].reply["details"]["body"]
    with_copy = (*pages[:2], FixturePage.of(3, body_reply("/made-up-copy-page", "Copy", body)))
    write_sources(tmp_path / "copy", with_copy)
    calls: list[Callable[[], object]] = [
        lambda: write_snapshot(corpus, converted[:2]),
        lambda: write_snapshot(corpus, [*converted, converted[0]]),
        lambda: write_snapshot(tmp_path / "copy", converted_pages(with_copy)),
        *(
            lambda change=change: write_snapshot(
                corpus, [converted[0], change(converted[1]), converted[2]]
            )
            for change, _ in BAD_PAGES.values()
        ),
    ]
    for call in calls:
        with pytest.raises(SnapshotError) as caught:
            call()
        messages.append(str(caught.value))
    _edit(corpus, F2, lambda ls: ls.__setitem__(0, ls[0] + " made-up"), rehash=False)
    with pytest.raises(SnapshotError) as caught:
        snapshot.lines_of(snapshot.entries[1])
    messages.append(str(caught.value))

    assert len(messages) > len(VERIFY_CASES)
    assert [message for message in messages if WORD in message] == []
