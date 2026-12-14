"""The package's model files: fetch them into the volume, and check them (D6.1-18, INF-04).

Standard library only. The jobs that run this module have no setting of the application and no
extra package (D6.1-09). ``fetch`` is the one place that talks to the network, and the only one
that writes to the volume; ``verify`` only reads, so it also works on a read-only mount.

The volume has the layout ``<models dir>/<repository>/<file>``, and beside each file its stamp,
``<file>.stamp.json``: ``bytes``, ``sha256``, ``checked_at`` and ``full_check_at``. A stamp is
written only after the file's SHA-256 has been compared with the manifest, so a file with a stamp
that names the manifest's checksum is a file that once matched it.

Every failure is one line, ``error: <file>: <reason>``, on the standard error, and the return code
is 1. No traceback reaches the person who runs the job.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_BASE_URL = "https://huggingface.co"
DEFAULT_MODELS_DIR = "/models"
DEFAULT_SEED_DIR = "/seed"
DEFAULT_MANIFEST = "deploy/models.json"
MANIFEST_FORMAT = 1

GIB = 1 << 30
CHUNK = 1 << 20
TIMEOUT_S = 60

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # one path component; never "." or ".."
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ManifestError(ValueError):
    """The manifest cannot be read or does not say what it must."""


class _FetchError(Exception):
    """One file could not be fetched; the message is the reason, in one line."""


@dataclass(frozen=True)
class ModelFile:
    """One row of the manifest."""

    repository: str
    revision: str
    file: str
    size: int
    sha256: str
    quantisation: str = ""
    licence: str = ""

    @property
    def path(self) -> str:
        return f"{self.repository}/{self.file}"


# --- the manifest ------------------------------------------------------------------------------


def load_manifest(path: str | Path) -> list[ModelFile]:
    """The rows of the manifest, checked so that no row can name a place outside the volume."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        raise ManifestError(f"cannot read the manifest {path}: {error.strerror or error}") from None
    except ValueError:
        raise ManifestError(f"the manifest {path} is not valid JSON") from None
    if not isinstance(data, dict) or data.get("format") != MANIFEST_FORMAT:
        raise ManifestError(f"the manifest {path} is not of format {MANIFEST_FORMAT}")
    rows = data.get("files")
    if not isinstance(rows, list) or not rows:
        raise ManifestError(f"the manifest {path} lists no files")
    entries = [_entry(row, index, path) for index, row in enumerate(rows)]
    if len({entry.path for entry in entries}) != len(entries):
        raise ManifestError(f"the manifest {path} lists a file twice")
    return entries


def _entry(row: object, index: int, path: str | Path) -> ModelFile:
    where = f"the manifest {path}, row {index + 1}"
    if not isinstance(row, dict):
        raise ManifestError(f"{where} is not an object")
    texts = {}
    for key in ("repository", "revision", "file", "sha256"):
        value = row.get(key)
        if not isinstance(value, str):
            raise ManifestError(f"{where} has no text for {key!r}")
        texts[key] = value
    size = row.get("bytes")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ManifestError(f"{where} has no positive whole number for 'bytes'")
    parts = texts["repository"].split("/")
    if len(parts) != 2 or not all(_NAME.fullmatch(part) for part in parts):
        raise ManifestError(f"{where} has a repository that is not <owner>/<name>")
    if not _NAME.fullmatch(texts["revision"]):
        raise ManifestError(f"{where} has a revision that is not a plain name")
    if not _NAME.fullmatch(texts["file"]):
        raise ManifestError(f"{where} has a file name that is not a plain name")
    if not _SHA256.fullmatch(texts["sha256"]):
        raise ManifestError(f"{where} has a sha256 that is not 64 lower-case hex digits")
    entry = ModelFile(
        repository=texts["repository"],
        revision=texts["revision"],
        file=texts["file"],
        size=size,
        sha256=texts["sha256"],
        quantisation=str(row.get("quantisation", "")),
        licence=str(row.get("licence", "")),
    )
    if "path" in row and row["path"] != entry.path:
        raise ManifestError(f"{where} has a path that is not <repository>/<file>")
    return entry


# --- small helpers -----------------------------------------------------------------------------


def _say(line: str) -> None:
    print(line, flush=True)


def _error(line: str) -> None:
    print(f"error: {line}", file=sys.stderr, flush=True)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _human(count: int) -> str:
    if count >= GIB:
        return f"{count / GIB:.1f} GiB"
    if count >= 1 << 20:
        return f"{count / (1 << 20):.1f} MiB"
    return f"{count} bytes"


def _reason(error: BaseException) -> str:
    inner = getattr(error, "reason", None)
    text = str(inner if inner is not None else error)
    return text or type(error).__name__


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _stamp_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".stamp.json")


def _read_stamp(dest: Path) -> dict | None:
    try:
        data = json.loads(_stamp_path(dest).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_stamp(dest: Path, stamp: dict) -> None:
    target = _stamp_path(dest)
    temp = target.with_name(target.name + ".tmp")
    try:
        temp.write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")
        os.chmod(temp, 0o644)
        os.replace(temp, target)
    except OSError:
        temp.unlink(missing_ok=True)
        raise


def _stamp_names(stamp: dict | None, entry: ModelFile) -> bool:
    return (
        stamp is not None
        and stamp.get("bytes") == entry.size
        and stamp.get("sha256") == entry.sha256
    )


def _free_bytes(path: Path) -> int:
    """The free space where ``path`` will be, even before its folders exist."""
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free


def _make_folders(target: Path) -> None:
    missing = []
    while not target.exists():
        missing.append(target)
        target = target.parent
    for folder in reversed(missing):
        try:
            folder.mkdir(mode=0o755)
        except FileExistsError:
            continue
        folder.chmod(0o755)  # the umask must not narrow it


# --- fetch -------------------------------------------------------------------------------------


def fetch(
    models_dir: str | Path,
    files: list[ModelFile],
    *,
    seed_dir: str | Path | None = None,
    no_seed: tuple[str, ...] | list[str] = (),
    base_url: str = DEFAULT_BASE_URL,
) -> int:
    """Put every file of the manifest into the volume, checked. Stops at the first failure."""
    models = Path(models_dir)
    known = {entry.file for entry in files}
    for name in no_seed:
        if name not in known:
            _error(f"--no-seed names {name}, which is not a file of the manifest")
            return 1
    for entry in files:
        skip_seed = entry.file in no_seed
        try:
            how = _fetch_one(
                models,
                entry,
                seed_dir=None if skip_seed or seed_dir is None else Path(seed_dir),
                base_url=base_url,
            )
        except _FetchError as error:
            _error(f"{entry.file}: {error}")
            return 1
        _say(f"{entry.file}: {how}, sha256 ok")
    return 0


def _fetch_one(models: Path, entry: ModelFile, *, seed_dir: Path | None, base_url: str) -> str:
    dest = models / entry.path
    part = dest.with_name(dest.name + ".part")

    # 1. The file is there with its size and a stamp that names the manifest's checksum.
    if _present(dest, entry):
        return "present"

    already = part.stat().st_size if part.is_file() else 0
    if already > entry.size:
        already = 0  # a part longer than the file is not a part of it; it is written over

    # 2. The seed folder has the file at the right size. 3. Otherwise it is downloaded.
    seed_file = None if seed_dir is None else seed_dir / entry.path
    use_seed = False
    if seed_file is not None:
        try:
            use_seed = seed_file.is_file() and seed_file.stat().st_size == entry.size
        except OSError:
            use_seed = False

    remaining = entry.size - already  # a part that is copied over is freed first
    needed = remaining + GIB
    free = _free_bytes(dest.parent)
    if free < needed:
        raise _FetchError(
            f"not enough free space under {models}: {_human(free)} free, "
            f"{_human(needed)} needed ({_human(remaining)} for the file and 1 GiB spare)"
        )

    try:
        _make_folders(dest.parent)
    except OSError as error:
        raise _FetchError(f"cannot write under {models}: {_reason(error)}") from None

    if already == entry.size:
        how, origin = "downloaded", "download"  # a part of the full size only awaits its check
    elif use_seed:
        _copy(seed_file, part, entry)
        how, origin = "copied", "copy"
    else:
        _download(entry, part, already, base_url)
        how, origin = "downloaded", "download"

    size = part.stat().st_size
    if size > entry.size:
        part.unlink(missing_ok=True)
        raise _FetchError(
            f"the {origin} is longer than the manifest's {entry.size} bytes; the part was removed"
        )
    if size < entry.size:
        raise _FetchError(
            f"the {origin} stopped at {size} of {entry.size} bytes; run the job again to resume"
        )

    # 4. The part's SHA-256 is compared with the manifest.
    try:
        digest = _sha256_of(part)
    except OSError as error:
        raise _FetchError(f"cannot read the {origin} back: {_reason(error)}") from None
    if digest != entry.sha256:
        part.unlink(missing_ok=True)
        raise _FetchError(f"the sha256 of the {origin} does not match the manifest; part removed")
    try:
        os.chmod(part, 0o644)
        os.replace(part, dest)
        stamped = _now()
        _write_stamp(
            dest,
            {
                "bytes": entry.size,
                "sha256": entry.sha256,
                "checked_at": stamped,
                "full_check_at": stamped,  # the file was just hashed in full
            },
        )
    except OSError as error:
        raise _FetchError(f"cannot finish under {models}: {_reason(error)}") from None
    return how


def _present(dest: Path, entry: ModelFile) -> bool:
    try:
        if not dest.is_file() or dest.stat().st_size != entry.size:
            return False
    except OSError:
        return False
    return _stamp_names(_read_stamp(dest), entry)


def _copy(source: Path, part: Path, entry: ModelFile) -> None:
    try:
        shutil.copyfile(source, part)
        os.chmod(part, 0o644)
    except OSError as error:
        part.unlink(missing_ok=True)
        raise _FetchError(f"cannot copy it from the seed folder: {_reason(error)}") from None


def _download(entry: ModelFile, part: Path, already: int, base_url: str) -> None:
    quote = urllib.parse.quote
    url = (
        f"{base_url.rstrip('/')}/{quote(entry.repository)}/resolve/"
        f"{quote(entry.revision)}/{quote(entry.file)}"
    )
    headers = {"User-Agent": "govrag-modelfiles"}
    if already:
        headers["Range"] = f"bytes={already}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.build_opener().open(request, timeout=TIMEOUT_S) as response:
            if already and response.status == 206:
                if _range_start(response.headers.get("Content-Range")) != already:
                    part.unlink(missing_ok=True)
                    raise _FetchError(
                        f"the server's answer does not continue at byte {already}; part removed"
                    )
                mode, offset = "ab", already
            elif response.status == 200:
                mode, offset = "wb", 0  # no range was asked for, or the server ignored it
            else:
                raise _FetchError(f"the server answered {response.status} for {url}")
            _write_body(response, part, mode, entry.size - offset)
    except urllib.error.HTTPError as error:
        if error.code == 416:
            part.unlink(missing_ok=True)  # the part does not fit the file at the server
        raise _FetchError(f"the server answered {error.code} {error.reason} for {url}") from None
    except (OSError, http.client.HTTPException) as error:
        raise _FetchError(f"the download failed ({_reason(error)}); run the job again") from None


def _range_start(header: str | None) -> int | None:
    found = re.fullmatch(r"bytes (\d+)-\d+/(?:\d+|\*)", header or "")
    return int(found.group(1)) if found else None


def _write_body(response: http.client.HTTPResponse, part: Path, mode: str, limit: int) -> None:
    """Write the body to the part, but never more than one byte over what the manifest allows."""
    written = 0
    with open(part, mode) as out:
        os.chmod(part, 0o644)
        while written <= limit:
            chunk = response.read(min(CHUNK, limit - written + 1))
            if not chunk:
                break
            out.write(chunk)
            written += len(chunk)


# --- verify ------------------------------------------------------------------------------------


def verify(models_dir: str | Path, files: list[ModelFile], *, full: bool = False) -> int:
    """Check every file's size and stamp; with ``full``, its SHA-256 too. Reads, with no network."""
    models = Path(models_dir)
    problems = 0
    for entry in files:
        dest = models / entry.path
        problem = _problem_of(dest, entry)
        if problem is None and full:
            problem, note = _check_in_full(dest, entry)
        else:
            note = ""
        if problem is not None:
            _error(f"{entry.file}: {problem}")
            problems += 1
        else:
            _say(f"{entry.file}: ok{', sha256 checked' if full else ''}{note}")
    return 1 if problems else 0


def _problem_of(dest: Path, entry: ModelFile) -> str | None:
    try:
        if not dest.is_file():
            return "missing"
        size = dest.stat().st_size
    except OSError as error:
        return f"cannot be read ({_reason(error)})"
    if size != entry.size:
        return f"size is {size} bytes, the manifest says {entry.size}"
    stamp = _read_stamp(dest)
    if stamp is None:
        return "has no stamp that can be read"
    if not _stamp_names(stamp, entry):
        return "its stamp names another size or checksum than the manifest"
    return None


def _check_in_full(dest: Path, entry: ModelFile) -> tuple[str | None, str]:
    try:
        digest = _sha256_of(dest)
    except OSError as error:
        return f"cannot be read ({_reason(error)})", ""
    if digest != entry.sha256:
        return "the sha256 of the file does not match the manifest", ""
    stamp = _read_stamp(dest) or {}
    stamp["full_check_at"] = _now()
    try:
        _write_stamp(dest, stamp)
    except OSError:
        return None, " (the stamp could not be written: read-only volume)"
    return None, ""


# --- the command line --------------------------------------------------------------------------


def default_seed_dir() -> str | None:
    return DEFAULT_SEED_DIR if Path(DEFAULT_SEED_DIR).is_dir() else None


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--models-dir",
        default=DEFAULT_MODELS_DIR,
        help=f"the volume of the model files (default: {DEFAULT_MODELS_DIR})",
    )
    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        help=f"the manifest, relative to the working directory (default: {DEFAULT_MANIFEST})",
    )


def add_fetch_arguments(parser: argparse.ArgumentParser) -> None:
    _add_common_arguments(parser)
    parser.add_argument(
        "--seed-dir",
        default=default_seed_dir(),
        help=f"a folder that already holds the files (default: {DEFAULT_SEED_DIR}, if it exists)",
    )
    parser.add_argument(
        "--no-seed",
        action="append",
        default=[],
        metavar="FILE",
        help="download this file even if the seed folder has it; may be given more than once",
    )


def add_verify_arguments(parser: argparse.ArgumentParser) -> None:
    _add_common_arguments(parser)
    parser.add_argument(
        "--full",
        action="store_true",
        help="also hash every file again and compare with the manifest",
    )


def main(argv: list[str] | None = None) -> int:
    """``python -m govrag.modelfiles fetch|verify``; the registered command does the same."""
    parser = argparse.ArgumentParser(
        prog="python -m govrag.modelfiles",
        description="The package's model files: fetch them into the volume, and check them.",
    )
    actions = parser.add_subparsers(dest="action", metavar="<action>", required=True)
    add_fetch_arguments(
        actions.add_parser("fetch", help="copy or download the files, and check them")
    )
    add_verify_arguments(
        actions.add_parser("verify", help="check the files that are in the volume")
    )
    args = parser.parse_args(argv)
    try:
        files = load_manifest(args.manifest)
    except ManifestError as error:
        _error(str(error))
        return 1
    if args.action == "fetch":
        return fetch(args.models_dir, files, seed_dir=args.seed_dir, no_seed=args.no_seed)
    return verify(args.models_dir, files, full=args.full)


if __name__ == "__main__":
    raise SystemExit(main())
