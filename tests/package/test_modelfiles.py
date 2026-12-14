"""``govrag modelfiles``: the manifest, ``fetch`` and ``verify`` (D6.1-18, INF-04).

Downloads go to a small HTTP server on the loopback, in a thread; nothing leaves the machine. The
module is imported by a fixture, so a missing module fails each test on its own line.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
import re
import shutil
import socket
import stat
import threading
import urllib.request
from collections import namedtuple
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30
ISO_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")

REPOSITORY = "testorg/tiny-GGUF"
REVISION = "0123456789abcdef0123456789abcdef01234567"
NAME = "tiny-q8.gguf"
CONTENT = random.Random(11).randbytes(300_000)
DIGEST = hashlib.sha256(CONTENT).hexdigest()
ROUTE = f"/{REPOSITORY}/resolve/{REVISION}/{NAME}"

CHAT = {
    "repository": "lmstudio-community/gemma-4-26B-A4B-it-GGUF",
    "revision": "f6e6747823b2912661935db7e0009287c4838073",
    "file": "gemma-4-26B-A4B-it-Q4_K_M.gguf",
    "path": "lmstudio-community/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q4_K_M.gguf",
    "bytes": 16_796_017_248,
    "sha256": "e19514d9541344001cb7c8eaf88704b8bf2e5d8f4e9aac12402eed360cffdfc4",
    "quantisation": "4-bit, Q4_K_M",
    "licence": "Apache-2.0, the licence of google/gemma-4-26B-A4B-it and of this repository "
    "on Hugging Face (checked 2026-12-13)",
}
EMBED = {
    "repository": "ggml-org/bge-m3-Q8_0-GGUF",
    "revision": "9eba04c5d75ba5a1595e45de734d36bef4e5cb98",
    "file": "bge-m3-q8_0.gguf",
    "path": "ggml-org/bge-m3-Q8_0-GGUF/bge-m3-q8_0.gguf",
    "bytes": 634_553_760,
    "sha256": "aa473d51f451a22f0fcf39ba3330c14bed38a385712b1113440f69df4047a173",
    "quantisation": "8-bit, Q8_0",
    "licence": "MIT",
}


class Server:
    """The one file behind a Hugging Face ``resolve`` route. Every request is recorded."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.honour_range = True
        self.stop_after: int | None = None
        self.status = 200
        self.redirect = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                headers = {key.lower(): value for key, value in self.headers.items()}
                owner.requests.append((self.path, headers))
                if owner.status != 200:
                    self.send_error(owner.status)
                    return
                if owner.redirect and self.path == ROUTE:
                    self.send_response(302)
                    self.send_header("Location", "/cdn/object")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path not in (ROUTE, "/cdn/object"):
                    self.send_error(404)
                    return
                start = 0
                wanted = re.fullmatch(r"bytes=(\d+)-", headers.get("range", ""))
                if wanted and owner.honour_range:
                    start = int(wanted.group(1))
                    self.send_response(206)
                    span = f"bytes {start}-{len(CONTENT) - 1}/{len(CONTENT)}"
                    self.send_header("Content-Range", span)
                else:
                    self.send_response(200)
                payload = CONTENT[start:]
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                # A short body: the length is announced in full and the connection ends early.
                self.wfile.write(
                    payload if owner.stop_after is None else payload[: owner.stop_after]
                )

            def log_message(self, *args: object) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(5)


@pytest.fixture
def modelfiles() -> ModuleType:
    return importlib.import_module("govrag.modelfiles")


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    monkeypatch.setattr(urllib.request, "getproxies", dict)  # no proxy of this machine in the way
    monkeypatch.setenv("HF_TOKEN", "a-token-that-must-not-leave")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "a-token-that-must-not-leave")
    stand = Server()
    yield stand
    stand.close()


def row(**changes: object) -> dict[str, object]:
    base = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "file": NAME,
        "bytes": len(CONTENT),
        "sha256": DIGEST,
        "quantisation": "test",
        "licence": "test",
    }
    return {**base, **changes}


def write_manifest(
    tmp_path: Path, rows: list[dict[str, object]], name: str = "models.json"
) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({"format": 1, "files": rows}), encoding="utf-8")
    return path


@pytest.fixture
def files(modelfiles: ModuleType, tmp_path: Path) -> list:
    return modelfiles.load_manifest(write_manifest(tmp_path, [row()]))


def stock(
    models: Path,
    *,
    name: str = NAME,
    content: bytes = CONTENT,
    sha: str = DIGEST,
    stamp: bool = True,
) -> Path:
    """A file in the volume, with the stamp that a fetch would have written."""
    folder = models / REPOSITORY
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(content)
    if stamp:
        record = {
            "bytes": len(content),
            "sha256": sha,
            "checked_at": "2026-12-01T10:00:00Z",
            "full_check_at": None,
        }
        (folder / f"{name}.stamp.json").write_text(json.dumps(record), encoding="utf-8")
    return folder / name


def seed_with(tmp_path: Path, content: bytes = CONTENT) -> Path:
    folder = tmp_path / "seed" / REPOSITORY
    folder.mkdir(parents=True)
    (folder / NAME).write_bytes(content)
    return tmp_path / "seed"


def free_space(free: int) -> Callable[[object], object]:
    usage = namedtuple("usage", "total used free")

    def disk_usage(path: object) -> object:
        return usage(free + GIB, GIB, free)

    return disk_usage


# --- 1. the manifest ---------------------------------------------------------------------------


def test_the_manifest_holds_the_two_rows_of_d6_1_18(modelfiles: ModuleType) -> None:
    path = ROOT / "deploy" / "models.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"format": 1, "files": [CHAT, EMBED]}
    for entry in data["files"]:
        assert entry["path"] == f"{entry['repository']}/{entry['file']}"
    loaded = modelfiles.load_manifest(path)
    assert [(f.path, f.size, f.sha256) for f in loaded] == [
        (CHAT["path"], CHAT["bytes"], CHAT["sha256"]),
        (EMBED["path"], EMBED["bytes"], EMBED["sha256"]),
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"file": "../escape.gguf"},
        {"file": "sub/dir.gguf"},
        {"repository": "only-one-part"},
        {"repository": "../x/y"},
        {"revision": "a/b"},
        {"sha256": "ABC"},
        {"bytes": 0},
        {"bytes": "12"},
        {"path": "other/tiny-q8.gguf"},
    ],
    ids=lambda change: next(iter(change)) + "=" + str(next(iter(change.values()))),
)
def test_a_bad_row_is_refused(modelfiles: ModuleType, tmp_path: Path, change: dict) -> None:
    with pytest.raises(modelfiles.ManifestError):
        modelfiles.load_manifest(write_manifest(tmp_path, [row(**change)]))


@pytest.mark.parametrize("text", ["not json", '{"format": 2, "files": []}', '{"format": 1}', "[]"])
def test_a_bad_manifest_is_refused(modelfiles: ModuleType, tmp_path: Path, text: str) -> None:
    path = tmp_path / "models.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(modelfiles.ManifestError):
        modelfiles.load_manifest(path)
    with pytest.raises(modelfiles.ManifestError):
        modelfiles.load_manifest(tmp_path / "missing.json")


# --- 2 to 5. fetch -----------------------------------------------------------------------------


def test_fetch_downloads_checks_stamps_and_then_does_nothing(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    models = tmp_path / "models"
    assert modelfiles.fetch(models, files, base_url=server.base_url) == 0
    folder = models / REPOSITORY
    assert (folder / NAME).read_bytes() == CONTENT
    assert not (folder / f"{NAME}.part").exists()
    stamp = json.loads((folder / f"{NAME}.stamp.json").read_text(encoding="utf-8"))
    assert set(stamp) == {"bytes", "sha256", "checked_at", "full_check_at"}
    assert stamp["bytes"] == len(CONTENT)
    assert stamp["sha256"] == DIGEST
    assert ISO_TIME.fullmatch(stamp["checked_at"])
    assert capsys.readouterr().out.splitlines() == [f"{NAME}: downloaded, sha256 ok"]
    assert len(server.requests) == 1

    assert modelfiles.fetch(models, files, base_url=server.base_url) == 0
    assert len(server.requests) == 1  # a file with its stamp is not asked for again
    assert capsys.readouterr().out.splitlines() == [f"{NAME}: present, sha256 ok"]


def test_a_wrong_checksum_removes_the_part_and_ends_with_one_error_line(
    modelfiles: ModuleType, server: Server, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    wrong = modelfiles.load_manifest(write_manifest(tmp_path, [row(sha256="0" * 64)]))
    assert modelfiles.fetch(tmp_path / "models", wrong, base_url=server.base_url) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(captured.err.splitlines()) == 1
    assert captured.err.startswith("error: ")
    assert NAME in captured.err
    assert list((tmp_path / "models" / REPOSITORY).iterdir()) == []  # no part, no file, no stamp


def test_a_part_is_resumed_with_a_range_request(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    folder = tmp_path / "models" / REPOSITORY
    folder.mkdir(parents=True)
    (folder / f"{NAME}.part").write_bytes(CONTENT[:120_000])
    assert modelfiles.fetch(tmp_path / "models", files, base_url=server.base_url) == 0
    assert [headers.get("range") for _, headers in server.requests] == ["bytes=120000-"]
    assert (folder / NAME).read_bytes() == CONTENT
    assert capsys.readouterr().out.splitlines() == [f"{NAME}: downloaded, sha256 ok"]


def test_a_complete_part_is_checked_without_a_request(
    modelfiles: ModuleType, files: list, server: Server, tmp_path: Path
) -> None:
    folder = tmp_path / "models" / REPOSITORY
    folder.mkdir(parents=True)
    (folder / f"{NAME}.part").write_bytes(CONTENT)  # a run that ended just before the rename
    assert modelfiles.fetch(tmp_path / "models", files, base_url=server.base_url) == 0
    assert server.requests == []
    assert (folder / NAME).read_bytes() == CONTENT
    assert not (folder / f"{NAME}.part").exists()


def test_a_server_that_ignores_the_range_restarts_the_part(
    modelfiles: ModuleType, files: list, server: Server, tmp_path: Path
) -> None:
    server.honour_range = False
    folder = tmp_path / "models" / REPOSITORY
    folder.mkdir(parents=True)
    (folder / f"{NAME}.part").write_bytes(b"x" * 120_000)
    assert modelfiles.fetch(tmp_path / "models", files, base_url=server.base_url) == 0
    assert (folder / NAME).read_bytes() == CONTENT


def test_a_short_download_keeps_the_part_and_the_next_run_resumes_it(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    server.stop_after = 50_000
    models = tmp_path / "models"
    assert modelfiles.fetch(models, files, base_url=server.base_url) == 1
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 1
    assert errors[0].startswith("error: ")
    assert (models / REPOSITORY / f"{NAME}.part").stat().st_size == 50_000
    assert not (models / REPOSITORY / NAME).exists()

    server.stop_after = None
    assert modelfiles.fetch(models, files, base_url=server.base_url) == 0
    assert server.requests[-1][1]["range"] == "bytes=50000-"
    assert (models / REPOSITORY / NAME).read_bytes() == CONTENT


def test_a_redirect_keeps_the_range_header(
    modelfiles: ModuleType, files: list, server: Server, tmp_path: Path
) -> None:
    server.redirect = True
    folder = tmp_path / "models" / REPOSITORY
    folder.mkdir(parents=True)
    (folder / f"{NAME}.part").write_bytes(CONTENT[:100_000])
    assert modelfiles.fetch(tmp_path / "models", files, base_url=server.base_url) == 0
    assert [path for path, _ in server.requests] == [ROUTE, "/cdn/object"]
    assert [headers.get("range") for _, headers in server.requests] == ["bytes=100000-"] * 2
    assert (folder / NAME).read_bytes() == CONTENT


def test_the_seed_folder_is_copied_without_a_request(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    seed = seed_with(tmp_path)
    models = tmp_path / "models"
    assert modelfiles.fetch(models, files, seed_dir=seed, base_url=server.base_url) == 0
    assert server.requests == []
    assert (models / REPOSITORY / NAME).read_bytes() == CONTENT
    stamp = json.loads((models / REPOSITORY / f"{NAME}.stamp.json").read_text(encoding="utf-8"))
    assert (stamp["bytes"], stamp["sha256"]) == (len(CONTENT), DIGEST)
    assert capsys.readouterr().out.splitlines() == [f"{NAME}: copied, sha256 ok"]
    assert (seed / REPOSITORY / NAME).read_bytes() == CONTENT  # the seed stays as it was


def test_no_seed_downloads_the_named_file_instead(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    seed = seed_with(tmp_path)
    code = modelfiles.fetch(
        tmp_path / "models", files, seed_dir=seed, no_seed=(NAME,), base_url=server.base_url
    )
    assert code == 0
    assert len(server.requests) == 1
    assert capsys.readouterr().out.splitlines() == [f"{NAME}: downloaded, sha256 ok"]


def test_no_seed_must_name_a_file_of_the_manifest(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    code = modelfiles.fetch(
        tmp_path / "models", files, no_seed=("typo.gguf",), base_url=server.base_url
    )
    assert code == 1
    assert len(capsys.readouterr().err.splitlines()) == 1
    assert server.requests == []


def test_a_seed_file_of_the_wrong_size_is_not_used(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    seed = seed_with(tmp_path, CONTENT[:-1])
    assert (
        modelfiles.fetch(tmp_path / "models", files, seed_dir=seed, base_url=server.base_url) == 0
    )
    assert len(server.requests) == 1
    assert capsys.readouterr().out.splitlines() == [f"{NAME}: downloaded, sha256 ok"]


def test_a_seed_copy_with_a_wrong_checksum_fails_and_the_seed_stays(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    damaged = bytes([CONTENT[0] ^ 1]) + CONTENT[1:]
    seed = seed_with(tmp_path, damaged)
    models = tmp_path / "models"
    assert modelfiles.fetch(models, files, seed_dir=seed, base_url=server.base_url) == 1
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 1
    assert errors[0].startswith("error: ")
    assert server.requests == []  # a bad copy does not fall through to a download
    assert (seed / REPOSITORY / NAME).read_bytes() == damaged
    assert list((models / REPOSITORY).iterdir()) == []


# --- 6. space ----------------------------------------------------------------------------------


def test_too_little_space_stops_before_anything_is_written(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = tmp_path / "models"
    need = len(CONTENT) + GIB
    monkeypatch.setattr(shutil, "disk_usage", free_space(need - 1))
    assert modelfiles.fetch(models, files, base_url=server.base_url) == 1
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 1
    assert errors[0].startswith("error: ")
    assert not models.exists()  # not even a folder
    assert server.requests == []

    monkeypatch.setattr(shutil, "disk_usage", free_space(need))
    assert modelfiles.fetch(models, files, base_url=server.base_url) == 0


def test_the_space_check_counts_only_what_is_still_to_come(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = tmp_path / "models" / REPOSITORY
    folder.mkdir(parents=True)
    part = folder / f"{NAME}.part"
    part.write_bytes(CONTENT[:100_000])
    need = len(CONTENT) - 100_000 + GIB
    monkeypatch.setattr(shutil, "disk_usage", free_space(need - 1))
    assert modelfiles.fetch(tmp_path / "models", files, base_url=server.base_url) == 1
    assert part.stat().st_size == 100_000
    assert server.requests == []

    monkeypatch.setattr(shutil, "disk_usage", free_space(need))
    assert modelfiles.fetch(tmp_path / "models", files, base_url=server.base_url) == 0


# --- 7. no token, the URL, failures as one line ------------------------------------------------


def test_no_token_is_sent_and_the_url_has_the_resolve_shape(
    modelfiles: ModuleType, files: list, server: Server, tmp_path: Path
) -> None:
    # The fixture put tokens into the environment; none may reach the server.
    assert modelfiles.fetch(tmp_path / "models", files, base_url=server.base_url) == 0
    assert [path for path, _ in server.requests] == [ROUTE]
    for _, headers in server.requests:
        assert "authorization" not in headers
    source = Path(modelfiles.__file__).read_text(encoding="utf-8")
    assert "Authorization" not in source
    assert "HF_TOKEN" not in source


def test_a_missing_file_at_the_server_is_one_error_line(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    server.status = 404
    models = tmp_path / "models"
    assert modelfiles.fetch(models, files, base_url=server.base_url) == 1
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 1
    assert errors[0].startswith("error: ")
    assert "404" in errors[0]
    assert list((models / REPOSITORY).iterdir()) == []


def test_an_unreachable_server_is_one_error_line_not_a_traceback(
    modelfiles: ModuleType,
    files: list,
    server: Server,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]  # closed again: nothing listens here
    code = modelfiles.fetch(tmp_path / "models", files, base_url=f"http://127.0.0.1:{port}")
    assert code == 1
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 1
    assert errors[0].startswith("error: ")


@pytest.mark.parametrize("how", ["download", "seed"])
def test_files_are_0644_and_folders_0755(
    modelfiles: ModuleType, files: list, server: Server, tmp_path: Path, how: str
) -> None:
    models = tmp_path / "models"
    seed = seed_with(tmp_path) if how == "seed" else None
    old = os.umask(0o077)
    try:
        assert modelfiles.fetch(models, files, seed_dir=seed, base_url=server.base_url) == 0
    finally:
        os.umask(old)
    folder = models / REPOSITORY
    for path in (folder / NAME, folder / f"{NAME}.stamp.json"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
    for path in (models, models / REPOSITORY.split("/")[0], folder):
        assert stat.S_IMODE(path.stat().st_mode) == 0o755


# --- 8. verify ---------------------------------------------------------------------------------


def test_verify_passes_a_good_volume(
    modelfiles: ModuleType, files: list, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    stock(tmp_path / "models")
    assert modelfiles.verify(tmp_path / "models", files) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert [line.split(":")[0] for line in captured.out.splitlines()] == [NAME]


def test_verify_reports_each_problem_on_its_own_line(
    modelfiles: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    names = ["a-missing.gguf", "b-short.gguf", "c-other-stamp.gguf", "d-no-stamp.gguf", "e-ok.gguf"]
    entries = modelfiles.load_manifest(write_manifest(tmp_path, [row(file=n) for n in names]))
    models = tmp_path / "models"
    stock(models, name="b-short.gguf", content=CONTENT[:-5])
    stock(models, name="c-other-stamp.gguf", sha="1" * 64)
    stock(models, name="d-no-stamp.gguf", stamp=False)
    stock(models, name="e-ok.gguf")
    assert modelfiles.verify(models, entries) == 1
    captured = capsys.readouterr()
    errors = captured.err.splitlines()
    assert len(errors) == 4
    assert all(line.startswith("error: ") for line in errors)
    assert [name in line for name, line in zip(names[:4], errors, strict=True)] == [True] * 4
    assert "missing" in errors[0]
    assert "size" in errors[1]
    assert "stamp" in errors[2]
    assert "stamp" in errors[3]
    assert [line.split(":")[0] for line in captured.out.splitlines()] == ["e-ok.gguf"]


def test_full_verify_finds_a_changed_byte_that_the_quick_check_cannot(
    modelfiles: ModuleType, files: list, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    models = tmp_path / "models"
    changed = bytearray(CONTENT)
    changed[1000] ^= 0xFF  # the same size
    stock(models, content=bytes(changed), sha=DIGEST)  # the stamp still names the right checksum
    assert modelfiles.verify(models, files) == 0
    capsys.readouterr()
    assert modelfiles.verify(models, files, full=True) == 1
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 1
    assert errors[0].startswith("error: ")
    assert "sha256" in errors[0]
    stamp = json.loads((models / REPOSITORY / f"{NAME}.stamp.json").read_text(encoding="utf-8"))
    assert stamp["full_check_at"] is None


def test_full_verify_of_a_good_volume_records_full_check_at(
    modelfiles: ModuleType, files: list, tmp_path: Path
) -> None:
    models = tmp_path / "models"
    stock(models)
    assert modelfiles.verify(models, files, full=True) == 0
    stamp = json.loads((models / REPOSITORY / f"{NAME}.stamp.json").read_text(encoding="utf-8"))
    assert ISO_TIME.fullmatch(stamp["full_check_at"])
    assert stamp["checked_at"] == "2026-12-01T10:00:00Z"
    assert (stamp["bytes"], stamp["sha256"]) == (len(CONTENT), DIGEST)


def test_the_quick_verify_changes_nothing_on_the_volume(
    modelfiles: ModuleType, files: list, tmp_path: Path
) -> None:
    models = tmp_path / "models"
    stock(models)

    def snapshot() -> list[tuple[str, int, int]]:
        return sorted(
            (str(p), p.stat().st_mtime_ns, p.stat().st_size)
            for p in models.rglob("*")
            if p.is_file()
        )

    before = snapshot()
    assert modelfiles.verify(models, files) == 0
    assert snapshot() == before


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read-only folder")
def test_full_verify_passes_when_the_stamp_cannot_be_written(
    modelfiles: ModuleType, files: list, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    models = tmp_path / "models"
    folder = stock(models).parent
    before = (folder / f"{NAME}.stamp.json").read_bytes()
    folder.chmod(0o555)  # a volume mounted read-only
    try:
        code = modelfiles.verify(models, files, full=True)
    finally:
        folder.chmod(0o755)
    assert code == 0
    assert capsys.readouterr().err == ""
    assert (folder / f"{NAME}.stamp.json").read_bytes() == before


# --- 9. the registered command -----------------------------------------------------------------


def test_the_command_verifies_a_volume_through_the_console_script(
    run_govrag: Callable[..., object], tmp_path: Path
) -> None:
    manifest = write_manifest(tmp_path, [row()])
    models = tmp_path / "models"
    dest = stock(models)
    args = ["modelfiles", "verify", "--models-dir", str(models), "--manifest", str(manifest)]
    done = run_govrag(args)
    assert done.returncode == 0, done.stderr
    dest.unlink()
    failed = run_govrag(args)
    assert failed.returncode == 1
    assert failed.stderr.startswith("error: ")
    assert "Traceback" not in failed.stderr


def test_the_command_fetches_from_the_seed_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    # In the test process, behind the network fence: tests/corpus/test_corpus_command.py (test 69)
    # allows no subprocess that holds the word fetch, and this copy needs no network.
    from govrag.cli import main

    manifest = write_manifest(tmp_path, [row()])
    seed = seed_with(tmp_path)
    models = tmp_path / "models"
    code = main(
        ["modelfiles", "fetch", "--models-dir", str(models)]
        + ["--seed-dir", str(seed), "--manifest", str(manifest)]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert captured.out.splitlines() == [f"{NAME}: copied, sha256 ok"]
    assert (models / REPOSITORY / NAME).read_bytes() == CONTENT


def test_the_command_names_a_missing_manifest_in_one_line(
    run_govrag: Callable[..., object], tmp_path: Path
) -> None:
    done = run_govrag(
        ["modelfiles", "verify", "--models-dir", str(tmp_path), "--manifest", str(tmp_path / "no")]
    )
    assert done.returncode == 1
    assert len(done.stderr.splitlines()) == 1
    assert done.stderr.startswith("error: ")


def test_the_module_runs_by_itself(modelfiles: ModuleType, tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path, [row()])
    models = tmp_path / "models"
    dest = stock(models)
    args = ["verify", "--models-dir", str(models), "--manifest", str(manifest)]
    assert modelfiles.main(args) == 0
    dest.unlink()
    assert modelfiles.main(args) == 1
