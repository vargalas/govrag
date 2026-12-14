"""The committed list of the corpus pages, ``<corpus_dir>/sources.json`` (D4-03, D4-07).

The file is ``{"format": 1, "sources": [...]}``. Each entry has the page's number, its source id
(``p`` and the two-digit number), its address on www.gov.uk, its publishing office, its licence
and its topics. Page numbers rise from entry to entry; a page taken out of the list leaves its
number unused, so the other pages keep their source ids and file names.

An error names the file and the entry's position in the list, and the rule it breaks; it never
quotes a value of the file.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

LICENCE = "Open Government Licence v3.0"
ATTRIBUTION = (
    "Contains public sector information licensed under the Open Government Licence v3.0. "
    "Source: GOV.UK, HM Passport Office. © Crown copyright."
)
LICENCE_URL = "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"

FORMAT = 1
_FILE = "sources.json"
_KEYS = ("number", "source_id", "address", "publishing_office", "licence", "topics")
# https://www.gov.uk and one or more path segments of lower-case letters, digits and hyphens:
# no query, no fragment, no trailing slash, nothing that could leave the folder in a file name.
_ADDRESS = re.compile(r"https://www\.gov\.uk(?:/[a-z0-9-]+)+")
_TOPIC = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class SourcesError(Exception):
    """``sources.json`` is missing or breaks a rule."""


def is_corpus_address(address: object) -> bool:
    """Whether ``address`` is text that the corpus's address rule matches as a whole.

    The rule is https on www.gov.uk with a path of lower-case letters, digits and hyphens: no
    query, no fragment, no closing slash. The interface makes a GOV.UK link of such an address
    only (D6-07).
    """
    return isinstance(address, str) and _ADDRESS.fullmatch(address) is not None


@dataclass(frozen=True)
class Source:
    """One page of the corpus."""

    number: int
    source_id: str
    address: str
    publishing_office: str
    licence: str
    topics: tuple[str, ...]

    @property
    def path(self) -> str:
        """The address's path, for example ``/renew-adult-passport``."""
        return urlsplit(self.address).path

    @property
    def slug(self) -> str:
        """The last segment of the path."""
        return self.path.rsplit("/", 1)[-1]

    @property
    def file_name(self) -> str:
        """The name of the page's text file in ``pages/``: ``<NN>-<slug>.md``."""
        return f"{self.number:02d}-{self.slug}.md"


def load_sources(corpus_dir: Path) -> tuple[Source, ...]:
    """The sources of ``corpus_dir / "sources.json"``, in page order; ``SourcesError`` otherwise."""
    corpus_dir = Path(corpus_dir)
    try:
        text = (corpus_dir / _FILE).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise SourcesError(f"no corpus sources in {corpus_dir}: there is no {_FILE}") from None
    except (OSError, UnicodeDecodeError):
        raise SourcesError(f"{_FILE} in {corpus_dir} cannot be read as UTF-8 text") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise SourcesError(f"{_FILE} in {corpus_dir} is not valid JSON") from None
    if not isinstance(data, dict) or set(data) != {"format", "sources"}:
        raise SourcesError(
            f"{_FILE} in {corpus_dir} must be an object with the keys format and sources only"
        )
    if type(data["format"]) is not int or data["format"] != FORMAT:
        raise SourcesError(f"{_FILE} in {corpus_dir} has a format other than {FORMAT}")
    entries = data["sources"]
    if not isinstance(entries, list) or not entries:
        raise SourcesError(f"{_FILE} in {corpus_dir} must list at least one source")

    sources: list[Source] = []
    for position, entry in enumerate(entries, start=1):
        source = _source(entry, position)
        if sources and source.number <= sources[-1].number:
            raise _entry_error(
                position, "the number is out of order: it must rise from entry to entry"
            )
        if any(source.address == earlier.address for earlier in sources):
            raise _entry_error(position, "the address repeats the address of an earlier entry")
        sources.append(source)
    return tuple(sources)


def _entry_error(position: int, rule: str) -> SourcesError:
    return SourcesError(f"{_FILE}, entry {position}: {rule}")


def _source(entry: object, position: int) -> Source:
    if not isinstance(entry, dict):
        raise _entry_error(position, "must be an object")
    if set(entry) != set(_KEYS):
        raise _entry_error(position, f"must have exactly the keys {', '.join(_KEYS)}")
    number = entry["number"]
    if type(number) is not int or not 1 <= number <= 99:
        raise _entry_error(position, "the number must be a whole number from 1 to 99")
    if entry["source_id"] != f"p{number:02d}":
        raise _entry_error(position, "the source id must be p and the two-digit number")
    address = entry["address"]
    if not is_corpus_address(address):
        raise _entry_error(
            position,
            "the address must be https://www.gov.uk/ and a path of lower-case letters, digits "
            "and hyphens, with no query and no fragment",
        )
    office = entry["publishing_office"]
    if not isinstance(office, str) or not office.strip():
        raise _entry_error(position, "the publishing office must not be empty")
    if entry["licence"] != LICENCE:
        raise _entry_error(position, f"the licence must be the {LICENCE}")
    topics = entry["topics"]
    if (
        not isinstance(topics, list)
        or not topics
        or not all(isinstance(topic, str) and _TOPIC.fullmatch(topic) for topic in topics)
    ):
        raise _entry_error(
            position,
            "the topics must be a non-empty list of lower-case words joined by hyphens",
        )
    return Source(
        number=number,
        source_id=entry["source_id"],
        address=address,
        publishing_office=office,
        licence=entry["licence"],
        topics=tuple(topics),
    )
