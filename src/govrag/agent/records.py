"""The fictitious records of ``data/records`` (D5-14; specification, section 2, open point 2).

A record is a committed file ``R-NN.json`` with exactly eight keys: ``record_id``, ``synthetic``,
``label``, ``case``, ``route``, ``born_in``, ``date_of_birth`` and ``documents``. It is labelled
synthetic, its label starts with ``Fictitious application``, and it holds no name of anyone.

The workflow reaches a record by its id in the mapping that ``load_records`` returns, never by a
path, and never takes a record's fields from a request: no text of a request becomes a record or
a file name. The folders of the data are found beside the corpus folder.

An error names the file and the rule it breaks; it never quotes a value of the file.
"""

from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from govrag.agent.vocabulary import BORN_IN, CASES, ROUTES, TYPE_IDS

KEYS = ("record_id", "synthetic", "label", "case", "route", "born_in", "date_of_birth", "documents")
LABEL_PREFIX = "Fictitious application"
_RECORD_ID = re.compile(r"R-[0-9]{2}")
# The extended form only: date.fromisoformat also reads 19900514 and week dates, and as_dict
# writes the extended form back, so the file and as_dict() stay equal.
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class RecordError(ValueError):
    """A record file, or the folder of the records, breaks a rule."""


@dataclass(frozen=True)
class Record:
    """One fictitious application, as its file holds it."""

    record_id: str
    synthetic: bool
    label: str
    case: str
    route: str
    born_in: str
    date_of_birth: datetime.date
    documents: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """The file's keys in its order; the date as ISO text and the documents as a list."""
        return {
            "record_id": self.record_id,
            "synthetic": self.synthetic,
            "label": self.label,
            "case": self.case,
            "route": self.route,
            "born_in": self.born_in,
            "date_of_birth": self.date_of_birth.isoformat(),
            "documents": list(self.documents),
        }


def load_records(folder: Path) -> dict[str, Record]:
    """Every ``*.json`` file directly in ``folder``, in the order of the file names, keyed by
    ``record_id``. A file of another kind (the README) and a folder inside are not read.
    ``RecordError`` when the folder is missing, holds no record, or a file breaks a rule."""
    folder = Path(folder)
    if not folder.is_dir():
        raise RecordError(f"the records folder {folder} does not exist or is not a folder")
    records: dict[str, Record] = {}
    for path in sorted(folder.glob("*.json")):
        if path.is_file():
            record = _record(path)
            records[record.record_id] = record
    if not records:
        raise RecordError(f"the records folder {folder} holds no record: no *.json file")
    return records


def data_root(corpus_dir: str | Path) -> Path:
    """The folder that holds ``corpus/``, ``records/`` and ``lookup/``."""
    return Path(corpus_dir).parent


def records_folder(corpus_dir: str | Path) -> Path:
    """``data_root / "records"``."""
    return data_root(corpus_dir) / "records"


def departments_file(corpus_dir: str | Path) -> Path:
    """``data_root / "lookup" / "departments.json"``."""
    return data_root(corpus_dir) / "lookup" / "departments.json"


def requirements_file(corpus_dir: str | Path) -> Path:
    """``data_root / "lookup" / "requirements.json"``."""
    return data_root(corpus_dir) / "lookup" / "requirements.json"


def _error(path: Path, rule: str) -> RecordError:
    return RecordError(f"{path.name}: {rule}")


def _one_of(value: object, choices: tuple[str, ...]) -> bool:
    return isinstance(value, str) and value in choices


def _date(value: object) -> datetime.date | None:
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        return None
    try:
        return datetime.date.fromisoformat(value)
    except ValueError:
        return None


def _record(path: Path) -> Record:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        data = None
    if not isinstance(data, dict):
        raise _error(path, "the file is not a JSON object")
    if set(data) != set(KEYS):
        raise _error(path, "the key set is not the record's eight keys")
    if data["synthetic"] is not True:
        raise _error(path, "synthetic must be true")
    record_id = data["record_id"]
    if not isinstance(record_id, str) or not _RECORD_ID.fullmatch(record_id):
        raise _error(path, "the record_id must be R- and two digits")
    if record_id != path.stem:
        raise _error(path, "the record_id must equal the file's name without .json")
    label = data["label"]
    if not isinstance(label, str) or not label.startswith(LABEL_PREFIX):
        raise _error(path, f"the label must start with {LABEL_PREFIX}")
    if not _one_of(data["case"], CASES):
        raise _error(path, f"the case must be one of {', '.join(CASES)}")
    if not _one_of(data["route"], ROUTES):
        raise _error(path, f"the route must be one of {', '.join(ROUTES)}")
    if not _one_of(data["born_in"], BORN_IN):
        raise _error(path, f"born_in must be one of {', '.join(BORN_IN)}")
    date_of_birth = _date(data["date_of_birth"])
    if date_of_birth is None:
        raise _error(path, "date_of_birth must be an ISO date of the form YYYY-MM-DD")
    documents = data["documents"]
    if not isinstance(documents, list):
        raise _error(path, "documents must be a list of document types")
    if not all(_one_of(type_id, TYPE_IDS) for type_id in documents):
        raise _error(path, "documents holds a type that is not in the vocabulary")
    if len(set(documents)) != len(documents):
        raise _error(path, "documents lists a type twice")
    return Record(
        record_id=record_id,
        synthetic=True,
        label=label,
        case=data["case"],
        route=data["route"],
        born_in=data["born_in"],
        date_of_birth=date_of_birth,
        documents=tuple(documents),
    )
