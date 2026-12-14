"""The lock's export and the project's wheel (D6.1-04, D6.1-05).

Both belong to the build on the host that ``scripts/package.sh up`` runs when an image is missing.
They are tested here against today's ``uv.lock`` and the build backend of ``pyproject.toml``: a
change of either that breaks the build fails here, not in the middle of an image build. The export
reads the lock only and is offline. The wheel is not: a uv of another series than the backend
(0.8 or later, against ``uv_build`` 0.7) fetches the backend once, as the script does.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# name==version, an optional environment marker, then at least one hash.
PINNED = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[^\]]*\])?"  # the name, with extras if any
    r"==[^\s;]+"  # the pin
    r"(?: ;[^\n]*?)?"  # an environment marker, if any
    r"(?: --hash=sha256:[0-9a-f]{64})+"  # one hash or more
)


def uv(*args: str, timeout: float = 180) -> subprocess.CompletedProcess[str]:
    binary = shutil.which("uv")
    if binary is None:
        pytest.fail("uv is not on PATH: the lock's export and the wheel need it")
    return subprocess.run(
        [binary, *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout, check=False
    )


def logical_lines(text: str) -> list[str]:
    """The requirements with their hash continuation lines joined; comments dropped."""
    lines: list[str] = []
    pending = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not pending and (not line or line.startswith("#")):
            continue
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        lines.append((pending + line).strip())
        pending = ""
    return lines


def test_the_lock_exports_hashed_pins_and_nothing_else() -> None:
    done = uv(
        "export",
        "--frozen",
        "--offline",
        "--no-dev",
        "--no-emit-project",
        "--format",
        "requirements-txt",
    )
    assert done.returncode == 0, done.stderr[-300:]
    lines = logical_lines(done.stdout)
    assert len(lines) > 20
    for line in lines:
        assert PINNED.fullmatch(line), line[:80]
        assert not line.startswith("-"), line[:80]  # no -e, no index, no other option
        assert " @ " not in line
        assert "file:" not in line
    names = {line.split("==")[0].split("[")[0].lower() for line in lines}
    assert {"fastapi", "uvicorn", "psycopg"} <= names  # the project's own dependencies are in
    development = {"pytest", "pytest-playwright", "playwright", "ruff"}
    assert not development & names  # --no-dev left the development group out


def test_the_wheel_builds_with_the_migrations_and_the_entry_point(tmp_path: Path) -> None:
    done = uv("build", "--wheel", "--out-dir", str(tmp_path))
    assert done.returncode == 0, done.stderr[-300:]
    wheels = list(tmp_path.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as wheel:
        names = set(wheel.namelist())
        entry_points = [name for name in names if name.endswith(".dist-info/entry_points.txt")]
        assert len(entry_points) == 1
        scripts = wheel.read(entry_points[0]).decode("utf-8")
    on_disk = {path.name for path in (ROOT / "src" / "govrag" / "migrations").glob("*.sql")}
    in_wheel = {Path(name).name for name in names if name.startswith("govrag/migrations/")}
    assert on_disk
    assert {name for name in in_wheel if name.endswith(".sql")} == on_disk
    assert "govrag = govrag.cli:main" in scripts.splitlines()
    # The model jobs of D6.1-18 run from this wheel.
    assert "govrag/modelfiles.py" in names
    assert "govrag/commands/modelfiles.py" in names
