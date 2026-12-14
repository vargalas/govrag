"""The test harness prints no secret, even when a test fails (rulings 105 and 106).

Each check runs a small test file in a new pytest process under this project's configuration
and searches the whole output for a made-up value.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import tomllib
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SENTINEL = "made-up-password-SENTINEL-0005"


def _run_pytest(
    tmp_path: Path, base_env: dict[str, str], source: str, *options: str
) -> tuple[int, str]:
    test_file = tmp_path / "test_case.py"
    test_file.write_text(textwrap.dedent(source), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(test_file),
            "-c",
            str(ROOT / "pyproject.toml"),
            "--rootdir",
            str(tmp_path),
            "-p",
            "no:cacheprovider",
            *options,
        ],
        cwd=tmp_path,
        env=base_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result.returncode, result.stdout + result.stderr


def test_tracebacks_are_short() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "--tb=short" in config["tool"]["pytest"]["ini_options"]["addopts"].split()


def test_a_failed_connect_does_not_print_its_password(
    tmp_path: Path, base_env: dict[str, str], free_port: Callable[[], int]
) -> None:
    code, output = _run_pytest(
        tmp_path,
        base_env,
        f"""
        import psycopg

        def test_connect():
            psycopg.connect(
                host="127.0.0.1",
                port={free_port()},
                user="govrag",
                dbname="govrag",
                password="{SENTINEL}",
                connect_timeout=3,
            )
        """,
    )
    assert code == 1
    assert "OperationalError" in output
    assert SENTINEL not in output


def test_a_failing_assert_shows_no_value_of_a_secret_env(
    tmp_path: Path, base_env: dict[str, str]
) -> None:
    code, output = _run_pytest(
        tmp_path,
        base_env,
        f"""
        import subprocess
        import sys

        sys.path.insert(0, {str(ROOT / "tests")!r})
        from secret_env import SecretEnv

        ENV = SecretEnv({{"PATH": "/usr/bin", "POSTGRES_PASSWORD": "{SENTINEL}"}})


        def run(args, env):
            return subprocess.run([sys.executable, "-c", "raise SystemExit(3)"], env=env)


        def test_call():
            assert run(["check"], env=ENV | {{"EXTRA": "1"}}).returncode == 0


        def test_compare():
            assert ENV == {{"PATH": "/usr/bin"}}
        """,
        "-vv",
        "--tb=long",
    )
    assert code == 1
    assert output.count("SecretEnv(names=") >= 2
    assert "2 failed" in output
    assert SENTINEL not in output


def test_a_secret_env_keeps_its_type_when_merged() -> None:
    sys.path.insert(0, str(ROOT / "tests"))
    from secret_env import SecretEnv

    env = SecretEnv({"PATH": "/usr/bin", "POSTGRES_PASSWORD": SENTINEL})
    for merged in (env | {"EXTRA": "1"}, {"EXTRA": "1"} | env):
        assert isinstance(merged, SecretEnv)
        assert dict(merged) == {"PATH": "/usr/bin", "POSTGRES_PASSWORD": SENTINEL, "EXTRA": "1"}
    assert (env | {"PATH": "/bin"})["PATH"] == "/bin"
    assert ({"PATH": "/bin"} | env)["PATH"] == "/usr/bin"
    assert repr(env) == "SecretEnv(names=['PATH', 'POSTGRES_PASSWORD'])"
    assert str(env) == repr(env)
