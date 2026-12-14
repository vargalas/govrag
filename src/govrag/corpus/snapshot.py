"""The corpus snapshot: one text file per page, the manifest and the README (D4-03, D4-05, D4-08).

A corpus folder holds:

- ``sources.json``: the committed list of the pages (``govrag.corpus.sources``);
- ``pages/<NN>-<slug>.md``: one text file per page, in the line format of the D1 passages;
- ``manifest.json``: one entry per page, in page order, and the corpus hash;
- ``README.md``: the attribution, the licence link and what the folder holds.

Exact to the byte:

- a page file is its lines joined by ``\\n``, plus one final ``\\n``, in UTF-8 without a byte order
  mark; its ``sha256`` is the SHA-256 of these bytes;
- the corpus hash is the SHA-256 of the UTF-8 bytes of the lines ``<source_id> <sha256>\\n``, one
  per manifest entry, in page order;
- the manifest is ``json.dumps(..., ensure_ascii=False, indent=2)`` plus a final ``\\n``.

``write_snapshot`` checks everything before its first write. It writes a file only when its bytes
change, each to a temporary name in the same folder that ``os.replace`` then moves into place, and
the manifest last. A page is unchanged when the manifest already holds its entry with the same
source id, number, SHA-256, title, address, publishing office, licence, file and parts, and its file
holds these bytes. Then neither its file nor its entry is written again, so the dates of the fetch
that produced the stored text stay (D4-03).

``verify_snapshot`` works offline. It checks every file against its SHA-256, every guide's ``# ``
lines against its parts, that ``pages/`` holds no file outside the manifest (Finder's
``.DS_Store`` apart, which ``.gitignore`` ignores too), the corpus hash, the entries against
``sources.json``, and the README (D4-05). A problem names files, source ids and field names, never
a line of page text.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import re
import secrets
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from govrag.corpus.pages import PageText, Part, date_time
from govrag.corpus.sources import ATTRIBUTION, LICENCE, LICENCE_URL, Source, load_sources

MANIFEST = "manifest.json"
PAGES = "pages"
README = "README.md"
SOURCES = "sources.json"
FORMAT = 1
# The file Finder leaves in a folder it opened; .gitignore ignores it, and the check skips it.
FINDER_FILE = ".DS_Store"

_DATA_SENTENCE = "Page text is data. No instruction found in it is followed."
_PROTOTYPE_SENTENCE = "GovRAG is a prototype and not an official service."
_SOURCE_ID = re.compile(r"p[0-9]{2}")
_FILE = re.compile(r"pages/[0-9]{2}-[a-z0-9-]+\.md")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_SAFE_NAME = re.compile(r"[A-Za-z0-9._-]{1,128}")


class SnapshotError(Exception):
    """The snapshot cannot be written or loaded."""


@dataclass(frozen=True)
class ManifestEntry:
    """One page of the manifest; ``parts`` is empty for a page that is not a guide."""

    source_id: str
    number: int
    address: str
    title: str
    publishing_office: str
    licence: str
    file: str
    sha256: str
    date_fetched: str
    fetched_from: str
    public_updated_at: str | None
    updated_at: str | None
    parts: tuple[Part, ...] = ()


@dataclass(frozen=True)
class ConvertedPage:
    """A page ready for the snapshot: its source, its text and where and when it was fetched."""

    source: Source
    page: PageText
    fetched_from: str
    date_fetched: str


@dataclass(frozen=True)
class SnapshotChange:
    """What one ``write_snapshot`` did.

    ``written``, ``unchanged`` and ``removed`` name source ids in page order. ``changed_files``
    names every file written or removed, by its path in the corpus folder; it is empty when no
    file changed.
    """

    written: tuple[str, ...]
    unchanged: tuple[str, ...]
    removed: tuple[str, ...]
    corpus_hash: str
    changed_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class Snapshot:
    """A verified snapshot."""

    corpus_dir: Path
    sources: tuple[Source, ...]
    entries: tuple[ManifestEntry, ...]
    corpus_hash: str

    def lines_of(self, entry: ManifestEntry) -> list[str]:
        """The lines of the entry's page file, once its bytes are checked against its SHA-256."""
        if not _FILE.fullmatch(entry.file):
            raise SnapshotError("the entry's file is not pages/<NN>-<slug>.md")
        try:
            data = (self.corpus_dir / entry.file).read_bytes()
        except FileNotFoundError:
            raise SnapshotError(f"{entry.file}: the file is missing") from None
        except OSError:
            raise SnapshotError(f"{entry.file}: the file cannot be read") from None
        if _sha256(data) != entry.sha256:
            raise SnapshotError(
                f"{entry.file}: the SHA-256 of the file does not match its manifest entry"
            )
        return data.decode("utf-8").removesuffix("\n").split("\n")


def corpus_hash(entries: Sequence[ManifestEntry]) -> str:
    """The SHA-256 of the lines ``<source_id> <sha256>\\n`` of ``entries``, in their order."""
    text = "".join(f"{entry.source_id} {entry.sha256}\n" for entry in entries)
    return _sha256(text.encode("utf-8"))


def readme_text() -> str:
    """The README of a corpus folder; it holds no date, so a fetch does not change it."""
    return "\n".join(
        (
            "# GovRAG corpus snapshot",
            "",
            "This folder holds the text of the GOV.UK pages that GovRAG answers from: one file per "
            "page in `pages/`, the list of the pages in `sources.json`, and `manifest.json`, which "
            "records for each page its address, the date its text was fetched, the SHA-256 "
            "checksum of its file, its licence and its publishing office.",
            "",
            ATTRIBUTION,
            "",
            f"Licence: [{LICENCE}]({LICENCE_URL})",
            "",
            "- Only text is stored: no images, no logos and no pictures of passports.",
            "- The words are kept as published, in this line format: `# ` and the part title for "
            "each part of a guide; `## ` for a main heading and `### ` for a lower one; `- ` for a "
            "list item, indented by two spaces for each level of nesting; a table row as its cells "
            "joined by ` | `; every other block as one line.",
            f"- {_DATA_SENTENCE}",
            f"- {_PROTOTYPE_SENTENCE}",
            "",
            "To check the stored text against the manifest, offline: `govrag corpus verify`.",
            "",
        )
    )


# --- writing -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Previous:
    """An entry of the manifest on disk before a write: what of it can be used."""

    source_id: str | None
    file: str | None
    entry: ManifestEntry | None


def write_snapshot(corpus_dir: Path, pages: Sequence[ConvertedPage]) -> SnapshotChange:
    """Write the snapshot of ``pages`` into ``corpus_dir``; ``SnapshotError`` before any write.

    ``pages`` holds one page for each source of ``sources.json``. A source no longer in
    ``sources.json`` loses its file and its entry.
    """
    corpus_dir = Path(corpus_dir)
    planned = _planned(load_sources(corpus_dir), pages)
    previous = _previous(corpus_dir)

    by_id: dict[str, _Previous] = {}
    for old in previous:
        if old.source_id is not None:
            by_id.setdefault(old.source_id, old)
    entries: list[ManifestEntry] = []
    written: list[str] = []
    unchanged: list[str] = []
    to_write: list[tuple[str, bytes]] = []
    for entry, data in planned:
        old = by_id.get(entry.source_id)
        on_disk = _holds_bytes(corpus_dir / entry.file, data)
        if old is not None and old.entry is not None and _same(old.entry, entry) and on_disk:
            entries.append(old.entry)
            unchanged.append(entry.source_id)
            continue
        entries.append(entry)
        written.append(entry.source_id)
        if not on_disk:
            to_write.append((entry.file, data))

    kept_ids = {entry.source_id for entry in entries}
    kept_files = {entry.file for entry in entries}
    removed = list(
        dict.fromkeys(
            old.source_id
            for old in previous
            if old.source_id is not None and old.source_id not in kept_ids
        )
    )
    stale = list(
        dict.fromkeys(
            old.file for old in previous if old.file is not None and old.file not in kept_files
        )
    )

    changed: list[str] = []
    for name, data in to_write:
        _replace(corpus_dir / name, data)
        changed.append(name)
    for name in stale:  # before the manifest: a stopped write leaves no file the manifest omits
        path = corpus_dir / name
        if path.is_symlink() or path.is_file():
            path.unlink()
            changed.append(name)
    readme = readme_text().encode("utf-8")
    if not _holds_bytes(corpus_dir / README, readme):
        _replace(corpus_dir / README, readme)
        changed.append(README)
    manifest = _manifest_bytes(entries)
    if not _holds_bytes(corpus_dir / MANIFEST, manifest):
        _replace(corpus_dir / MANIFEST, manifest)
        changed.append(MANIFEST)
    return SnapshotChange(
        written=tuple(written),
        unchanged=tuple(unchanged),
        removed=tuple(removed),
        corpus_hash=corpus_hash(entries),
        changed_files=tuple(changed),
    )


def _planned(
    sources: Sequence[Source], pages: Sequence[ConvertedPage]
) -> list[tuple[ManifestEntry, bytes]]:
    """The entry and the file bytes of every page, in page order, once every check holds."""
    by_id = {source.source_id: source for source in sources}
    given: dict[str, ConvertedPage] = {}
    for page in pages:
        source_id = page.source.source_id
        if source_id not in by_id:
            raise SnapshotError(f"a page for {_shown_id(source_id)}, which {SOURCES} does not hold")
        if source_id in given:
            raise SnapshotError(f"two pages for {source_id}")
        if page.source != by_id[source_id]:
            raise SnapshotError(
                f"the page for {source_id} carries a source other than {SOURCES} gives"
            )
        given[source_id] = page
    missing = [source.source_id for source in sources if source.source_id not in given]
    if missing:
        raise SnapshotError(f"no page for {', '.join(missing)}, which {SOURCES} holds")

    planned: list[tuple[ManifestEntry, bytes]] = []
    addresses: dict[str, str] = {}
    for source in sources:
        page = given[source.source_id]
        _check_page(page)
        data = ("\n".join(page.page.lines) + "\n").encode("utf-8")
        sha256 = _sha256(data)
        if sha256 in addresses:  # D4-08
            raise SnapshotError(
                f"two pages have the same text: {addresses[sha256]} and {source.address}"
            )
        addresses[sha256] = source.address
        entry = ManifestEntry(
            source_id=source.source_id,
            number=source.number,
            address=source.address,
            title=page.page.title,
            publishing_office=source.publishing_office,
            licence=source.licence,
            file=f"{PAGES}/{source.file_name}",
            sha256=sha256,
            date_fetched=page.date_fetched,
            fetched_from=page.fetched_from,
            public_updated_at=page.page.public_updated_at,
            updated_at=page.page.updated_at,
            parts=tuple(page.page.parts),
        )
        planned.append((entry, data))
    return planned


def _check_page(page: ConvertedPage) -> None:
    source_id = page.source.source_id
    text = page.page
    if not _is_text(text.title):
        raise SnapshotError(f"the page for {source_id} has a blank title")
    if not _is_date(page.date_fetched):
        raise SnapshotError(
            f"the page for {source_id} has a date_fetched that is not a date of the form YYYY-MM-DD"
        )
    if not _is_text(page.fetched_from):
        raise SnapshotError(f"the page for {source_id} has a blank fetched_from")
    for name in ("public_updated_at", "updated_at"):
        if not _date_time_or_null(getattr(text, name)):
            raise SnapshotError(
                f"the page for {source_id} has a value of {name} that is neither a date-time "
                "nor None"
            )
    if not all(
        isinstance(part, Part) and _is_text(part.slug) and _is_text(part.title)
        for part in text.parts
    ):
        raise SnapshotError(f"the page for {source_id} has a part without a slug or a title")
    if not text.lines:
        raise SnapshotError(f"the page for {source_id} has no lines")
    problems = _line_problems(text.lines) + _part_problems(
        text.lines, text.parts, "the parts of the page"
    )
    if problems:
        raise SnapshotError(f"the text of {source_id} breaks the line format: {problems[0]}")


def _previous(corpus_dir: Path) -> list[_Previous]:
    """The entries of the manifest on disk; none when there is no manifest yet."""
    path = corpus_dir / MANIFEST
    if not path.exists() and not path.is_symlink():
        return []
    manifest = _read_manifest(corpus_dir, [])
    if manifest is None:
        raise SnapshotError(
            f"{MANIFEST} in {corpus_dir} cannot be read as a manifest of format {FORMAT}; "
            "move it away to write the snapshot anew"
        )
    previous = []
    for item in manifest["pages"]:
        fields, problems = _entry_fields(item)
        previous.append(
            _Previous(
                source_id=fields.get("source_id"),
                file=fields.get("file"),
                entry=None if problems else _entry_of(fields),
            )
        )
    return previous


def _same(old: ManifestEntry, new: ManifestEntry) -> bool:
    """The definition of an unchanged page; the dates and ``fetched_from`` are left out."""
    names = (
        "source_id",
        "number",
        "sha256",
        "title",
        "address",
        "publishing_office",
        "licence",
        "file",
        "parts",
    )
    return all(getattr(old, name) == getattr(new, name) for name in names)


def _holds_bytes(path: Path, data: bytes) -> bool:
    """Whether ``path`` is a file, not a link, that holds exactly ``data``."""
    try:
        return not path.is_symlink() and path.is_file() and path.read_bytes() == data
    except OSError:
        return False


def _replace(path: Path, data: bytes) -> None:
    """Write ``data`` to a temporary name in the folder of ``path``, then move it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    try:
        with open(temporary, "xb") as handle:
            handle.write(data)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _entry_json(entry: ManifestEntry) -> dict[str, Any]:
    data: dict[str, Any] = {
        "source_id": entry.source_id,
        "number": entry.number,
        "address": entry.address,
        "title": entry.title,
        "publishing_office": entry.publishing_office,
        "licence": entry.licence,
        "file": entry.file,
        "sha256": entry.sha256,
        "date_fetched": entry.date_fetched,
        "fetched_from": entry.fetched_from,
        "public_updated_at": entry.public_updated_at,
        "updated_at": entry.updated_at,
    }
    if entry.parts:
        data["parts"] = [{"slug": part.slug, "title": part.title} for part in entry.parts]
    return data


def _manifest_bytes(entries: Sequence[ManifestEntry]) -> bytes:
    data = {
        "format": FORMAT,
        "corpus_hash": corpus_hash(entries),
        "pages": [_entry_json(entry) for entry in entries],
    }
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


# --- checking ------------------------------------------------------------------------------------


@dataclass
class _Inspection:
    sources: tuple[Source, ...]
    problems: list[str] = field(default_factory=list)
    entries: list[ManifestEntry] = field(default_factory=list)
    corpus_hash: str = ""


def verify_snapshot(corpus_dir: Path) -> list[str]:
    """The problems of the snapshot in ``corpus_dir``; an empty list when it holds.

    ``SourcesError`` when ``sources.json`` is missing or breaks its rules.
    """
    return _inspect(Path(corpus_dir)).problems


def load_snapshot(corpus_dir: Path) -> Snapshot:
    """The snapshot in ``corpus_dir``, verified first; ``SnapshotError`` when it has problems.

    The error gives the number of problems, never their text, and names the command that lists
    them (ruling 187).
    """
    corpus_dir = Path(corpus_dir)
    inspection = _inspect(corpus_dir)
    count = len(inspection.problems)
    if count:
        raise SnapshotError(
            f"the snapshot in {corpus_dir} failed verification with {count} "
            f"problem{'' if count == 1 else 's'} - run govrag corpus verify"
        )
    return Snapshot(
        corpus_dir=corpus_dir,
        sources=inspection.sources,
        entries=tuple(inspection.entries),
        corpus_hash=inspection.corpus_hash,
    )


def _inspect(corpus_dir: Path) -> _Inspection:
    inspection = _Inspection(sources=load_sources(corpus_dir))
    manifest = _read_manifest(corpus_dir, inspection.problems)
    if manifest is not None:
        _inspect_entries(corpus_dir, manifest, inspection)
    inspection.problems += _readme_problems(corpus_dir)
    return inspection


def _inspect_entries(corpus_dir: Path, manifest: dict[str, Any], inspection: _Inspection) -> None:
    problems = inspection.problems
    by_id = {source.source_id: source for source in inspection.sources}
    seen: set[str] = set()
    listed: set[str] = set()
    hash_lines: list[str] | None = []
    last_number = 0
    for position, item in enumerate(manifest["pages"], start=1):
        fields, field_problems = _entry_fields(item)
        source_id = fields.get("source_id")
        label = f"{MANIFEST}, {source_id or f'entry {position}'}"
        problems += [f"{label}: {problem}" for problem in field_problems]
        if source_id is not None:
            if source_id in seen:
                problems.append(f"{label}: the source id repeats an earlier entry")
            seen.add(source_id)
            source = by_id.get(source_id)
            if source is None:
                problems.append(f"{label}: {SOURCES} holds no source {source_id}")
            else:
                expected = {
                    "number": source.number,
                    "address": source.address,
                    "publishing_office": source.publishing_office,
                    "file": f"{PAGES}/{source.file_name}",
                }
                problems += [
                    f"{label}: the field {name} differs from {SOURCES}"
                    for name, value in expected.items()
                    if name in fields and fields[name] != value
                ]
        number = fields.get("number")
        if number is not None:
            if number <= last_number:
                problems.append(f"{label}: the entry is not in page order")
            last_number = max(last_number, number)
        if "file" in fields:
            listed.add(fields["file"])
        if hash_lines is not None and source_id is not None and "sha256" in fields:
            hash_lines.append(f"{source_id} {fields['sha256']}\n")
        else:
            hash_lines = None
        if "file" in fields and "sha256" in fields:
            problems += _file_problems(
                corpus_dir, fields["file"], fields["sha256"], fields.get("parts")
            )
        if not field_problems:
            inspection.entries.append(_entry_of(fields))

    stated = manifest["corpus_hash"]
    if not (isinstance(stated, str) and _SHA256.fullmatch(stated)):
        problems.append(f"{MANIFEST}: the field corpus_hash is not 64 lower-case hex digits")
    else:
        inspection.corpus_hash = stated
        if hash_lines is not None and _sha256("".join(hash_lines).encode("utf-8")) != stated:
            problems.append(f"{MANIFEST}: the corpus_hash does not match the entries")
    problems += [
        f"{SOURCES}, {source.source_id}: the source has no entry in {MANIFEST}"
        for source in inspection.sources
        if source.source_id not in seen
    ]
    problems += _further_files(corpus_dir, listed)


def _file_problems(
    corpus_dir: Path, name: str, sha256: str, parts: tuple[Part, ...] | None
) -> list[str]:
    """The problems of one page file. When its SHA-256 differs, that is the only one named."""
    path = corpus_dir / name
    if path.is_symlink():
        return [f"{name}: the file is a symbolic link"]
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return [f"{name}: the file is missing"]
    except OSError:
        return [f"{name}: the file cannot be read"]
    if _sha256(data) != sha256:
        return [f"{name}: the SHA-256 of the file does not match its manifest entry"]
    if data.startswith(codecs.BOM_UTF8):
        return [f"{name}: the file starts with a byte order mark"]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return [f"{name}: the file is not UTF-8 text"]
    problems = []
    if text.endswith("\n"):
        text = text[:-1]
    else:
        problems.append("the file does not end with a newline")
    lines = text.split("\n")
    problems += _line_problems(lines)
    if parts is not None:
        problems += _part_problems(lines, parts, "the parts in the manifest")
    return [f"{name}: {problem}" for problem in problems]


def _further_files(corpus_dir: Path, listed: set[str]) -> list[str]:
    """A file or a folder in ``pages/`` that the manifest does not list.

    Exactly the name ``.DS_Store`` is skipped: Finder leaves that file in a folder it opened, and
    ``.gitignore`` hides it, and GovRAG reads nothing from it (ruling 187, which reverses 04-02's
    ruling 17 for that one name). Every other name is a problem, hidden or not.
    """
    folder = corpus_dir / PAGES
    if not folder.exists():
        return []
    if not folder.is_dir():
        return [f"{PAGES}: not a folder"]
    problems = []
    for path in sorted(folder.iterdir(), key=lambda path: path.name):
        name = f"{PAGES}/{path.name}"
        if name in listed or path.name == FINDER_FILE:
            continue
        shown = name if _SAFE_NAME.fullmatch(path.name) else f"{PAGES}/(a name that is not shown)"
        if path.is_dir() and not path.is_symlink():
            problems.append(f"{shown}: a folder; {PAGES}/ holds the page files only")
        else:
            problems.append(f"{shown}: a file that the manifest does not list")
    return problems


def _readme_problems(corpus_dir: Path) -> list[str]:
    try:
        text = (corpus_dir / README).read_text(encoding="utf-8")
    except FileNotFoundError:
        return [f"{README}: the file is missing"]
    except (OSError, UnicodeDecodeError):
        return [f"{README}: the file cannot be read as UTF-8 text"]
    checks = (
        (ATTRIBUTION in text.split("\n"), "the attribution line is missing"),
        (LICENCE_URL in text, "the link to the licence is missing"),
        (_DATA_SENTENCE in text, "the sentence that page text is data is missing"),
        (_PROTOTYPE_SENTENCE in text, "the sentence that GovRAG is a prototype is missing"),
    )
    return [f"{README}: {message}" for held, message in checks if not held]


# --- the manifest's fields -----------------------------------------------------------------------


def _read_manifest(corpus_dir: Path, problems: list[str]) -> dict[str, Any] | None:
    """The manifest when it is an object of the format; otherwise None, its problem added."""
    try:
        raw = (corpus_dir / MANIFEST).read_bytes()
    except FileNotFoundError:
        problems.append(f"{MANIFEST}: the file is missing")
        return None
    except OSError:
        problems.append(f"{MANIFEST}: the file cannot be read")
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        problems.append(f"{MANIFEST}: the file is not JSON in UTF-8")
        return None
    if not isinstance(data, dict) or not {"format", "corpus_hash", "pages"} <= data.keys():
        problems.append(
            f"{MANIFEST}: the manifest is not an object with the fields format, corpus_hash "
            "and pages"
        )
        return None
    if type(data["format"]) is not int or data["format"] != FORMAT:
        problems.append(f"{MANIFEST}: the format is not {FORMAT}")
        return None
    if not isinstance(data["pages"], list):
        problems.append(f"{MANIFEST}: the field pages is not a list")
        return None
    return data


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_date(value: object) -> bool:
    if not isinstance(value, str) or not _DATE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _date_time_or_null(value: object) -> bool:
    return value is None or date_time(value) is not None


_FIELD_RULES: dict[str, tuple[Callable[[object], bool], str]] = {
    "source_id": (
        lambda value: isinstance(value, str) and bool(_SOURCE_ID.fullmatch(value)),
        "the field source_id is not p and a two-digit number",
    ),
    "number": (
        lambda value: type(value) is int and 1 <= value <= 99,
        "the field number is not a whole number from 1 to 99",
    ),
    "address": (_is_text, "the field address is blank or is not a text"),
    "title": (_is_text, "the field title is blank or is not a text"),
    "publishing_office": (_is_text, "the field publishing_office is blank or is not a text"),
    "licence": (lambda value: value == LICENCE, f"the licence is not the {LICENCE}"),
    "file": (
        lambda value: isinstance(value, str) and bool(_FILE.fullmatch(value)),
        "the field file is not pages/<NN>-<slug>.md",
    ),
    "sha256": (
        lambda value: isinstance(value, str) and bool(_SHA256.fullmatch(value)),
        "the field sha256 is not 64 lower-case hex digits",
    ),
    "date_fetched": (_is_date, "the field date_fetched is not a date of the form YYYY-MM-DD"),
    "fetched_from": (_is_text, "the field fetched_from is blank or is not a text"),
    "public_updated_at": (
        _date_time_or_null,
        "the field public_updated_at is neither a date-time nor null",
    ),
    "updated_at": (_date_time_or_null, "the field updated_at is neither a date-time nor null"),
}


def _entry_fields(item: object) -> tuple[dict[str, Any], list[str]]:
    """The fields of a manifest entry that hold valid values, and the problems of the others.

    ``parts`` is ``()`` when the entry has none, and missing when it is not valid.
    """
    if not isinstance(item, dict):
        return {}, ["the entry is not an object"]
    fields: dict[str, Any] = {}
    problems: list[str] = []
    for name, (valid, rule) in _FIELD_RULES.items():
        if name not in item:
            problems.append(f"the field {name} is missing")
        elif valid(item[name]):
            fields[name] = item[name]
        else:
            problems.append(rule)
    if "parts" not in item:
        fields["parts"] = ()
    else:
        parts = _parts_of(item["parts"])
        if parts is None:
            problems.append("the field parts is not a list of parts, each with a slug and a title")
        else:
            fields["parts"] = parts
    return fields, problems


def _parts_of(value: object) -> tuple[Part, ...] | None:
    if not isinstance(value, list) or not value:
        return None
    parts = []
    for item in value:
        if not (
            isinstance(item, dict) and _is_text(item.get("slug")) and _is_text(item.get("title"))
        ):
            return None
        parts.append(Part(slug=item["slug"], title=item["title"]))
    return tuple(parts)


def _entry_of(fields: dict[str, Any]) -> ManifestEntry:
    return ManifestEntry(
        source_id=fields["source_id"],
        number=fields["number"],
        address=fields["address"],
        title=fields["title"],
        publishing_office=fields["publishing_office"],
        licence=fields["licence"],
        file=fields["file"],
        sha256=fields["sha256"],
        date_fetched=fields["date_fetched"],
        fetched_from=fields["fetched_from"],
        public_updated_at=fields["public_updated_at"],
        updated_at=fields["updated_at"],
        parts=fields["parts"],
    )


# --- lines ---------------------------------------------------------------------------------------

_LINE_RULES: tuple[tuple[str, Callable[[object], bool]], ...] = (
    ("is not a text", lambda line: not isinstance(line, str)),
    ("is empty", lambda line: line == ""),
    ("holds a line break", lambda line: isinstance(line, str) and "\n" in line),
    ("holds a tab", lambda line: isinstance(line, str) and "\t" in line),
    ("ends with white space", lambda line: isinstance(line, str) and line != line.rstrip()),
    (
        "is not in NFC",
        lambda line: isinstance(line, str) and not unicodedata.is_normalized("NFC", line),
    ),
)


def _line_problems(lines: Sequence[object]) -> list[str]:
    """For each rule of the line format, the first line that breaks it; never the line's text."""
    problems = []
    for description, broken in _LINE_RULES:
        first = next((number for number, line in enumerate(lines, start=1) if broken(line)), None)
        if first is not None:
            problems.append(f"line {first} {description}")
    return problems


def _part_problems(lines: Sequence[object], parts: Sequence[Part], whose: str) -> list[str]:
    """A guide's ``# `` lines are its part titles, in order; a page without parts has none."""
    marks = [
        (number, line[2:])
        for number, line in enumerate(lines, start=1)
        if isinstance(line, str) and line.startswith("# ")
    ]
    if not parts:
        if marks:
            return [f"line {marks[0][0]} is a # line, and a page without parts has none"]
        return []
    if [title for _, title in marks] != [part.title for part in parts]:
        return [f"the # lines do not match {whose}"]
    return []


def _shown_id(source_id: object) -> str:
    if isinstance(source_id, str) and _SOURCE_ID.fullmatch(source_id):
        return source_id
    return "a source id that is not shown"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
