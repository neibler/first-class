"""news-db-init shell script from docker-compose.yml, run against temp folders.

The real container copies the host news DB into a volume; here /source and
/news/chroma are swapped for temp paths and chown is stubbed (not root).
"""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def find_bash():
    """Linux bash, or Git Bash on Windows (System32's bash is WSL, other paths)."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    if git:
        # git.exe sits in Git\cmd or, on some installs, Git\mingw64\bin.
        for root in Path(git).parents[1:3]:
            for candidate in (
                root / "bin" / "bash.exe",
                root / "usr" / "bin" / "bash.exe",
            ):
                if candidate.is_file():
                    return str(candidate)
    return None


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")


def script(source, target):
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    text = compose["services"]["news-db-init"]["command"][0]
    # Placeholders first so one substituted path can never be rewritten by the
    # next replace; quoted so temp paths with spaces stay one shell word.
    # Suffixes such as /. and /* stay outside the quotes and keep working.
    return (
        text.replace("$$", "$")
        .replace("/news/chroma", "@TARGET@")
        .replace("/research-cache", "@CACHE@")
        .replace("/source", "@SOURCE@")
        .replace("@CACHE@", shlex.quote((target.parent / "answer cache").as_posix()))
        .replace("@TARGET@", shlex.quote(target.as_posix()))
        .replace("@SOURCE@", shlex.quote(source.as_posix()))
        .replace("chown -R 10001:10001", "true")
    )


def run(source, target, path_prefix=None):
    text = script(source, target)
    if path_prefix:
        # Set inside bash: Windows PATH uses ";" and Git Bash converts it.
        text = f'PATH={shlex.quote(path_prefix)}:"$PATH"; {text}'
    return subprocess.run(
        [BASH, "-c", text], capture_output=True, text=True, timeout=60
    )


def posix(path):
    """Paths bash understands on Windows (Git Bash) and Linux alike."""
    text = path.as_posix()
    if len(text) > 1 and text[1] == ":":
        return Path(f"/{text[0].lower()}{text[2:]}")
    return path


@pytest.fixture
def dirs(tmp_path):
    # A space in every path: the substituted paths must stay one shell word.
    source, target = tmp_path / "news db" / "source", tmp_path / "docker vol"
    source.mkdir(parents=True)
    target.mkdir()
    (source / "chroma.sqlite3").write_text("db", encoding="utf-8")
    (source / "index.bin").write_text("index", encoding="utf-8")
    return source, target


def test_copies_once_then_reports_up_to_date(dirs):
    source, target = dirs
    first = run(posix(source), posix(target))
    assert first.returncode == 0, first.stdout + first.stderr
    assert "copying news DB" in first.stdout
    assert (target / "index.bin").read_text(encoding="utf-8") == "index"
    assert (target / ".source").exists()
    second = run(posix(source), posix(target))
    assert second.returncode == 0 and "up to date" in second.stdout


def test_same_size_change_within_one_second_is_copied(dirs):
    # The stamp keeps subsecond time: a same-size DB replaced within the same
    # second must still be copied, not reported as up to date.
    source, target = dirs
    db = source / "chroma.sqlite3"
    os.utime(db, ns=(1_700_000_000_100_000_000,) * 2)
    first = run(posix(source), posix(target))
    assert first.returncode == 0, first.stdout + first.stderr
    db.write_text("DB", encoding="utf-8")  # same size, new content
    os.utime(db, ns=(1_700_000_000_600_000_000,) * 2)  # same whole second
    second = run(posix(source), posix(target))
    assert second.returncode == 0, second.stdout + second.stderr
    assert "copying news DB" in second.stdout
    assert (target / "chroma.sqlite3").read_text(encoding="utf-8") == "DB"


def test_failed_copy_fails_the_initializer(dirs, tmp_path):
    source, target = dirs
    shim = tmp_path / "fake bin"
    shim.mkdir()
    (shim / "cp").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    (shim / "cp").chmod(0o755)
    result = run(posix(source), posix(target), path_prefix=posix(shim).as_posix())
    # api depends on service_completed_successfully, so it must not start.
    assert result.returncode == 1
    assert "copy failed" in result.stdout
    assert not (target / ".source").exists()


def test_research_cache_folder_is_created_and_kept(dirs):
    source, target = dirs
    cache = target.parent / "answer cache"
    cache.mkdir()
    (cache / "cache.db").write_text("stored", encoding="utf-8")
    assert run(posix(source), posix(target)).returncode == 0
    # Existing stored answers survive; only ownership is set (stubbed here).
    assert (cache / "cache.db").read_text(encoding="utf-8") == "stored"


def test_missing_source_clears_the_old_copy_and_still_succeeds(dirs):
    source, target = dirs
    assert run(posix(source), posix(target)).returncode == 0
    (source / "chroma.sqlite3").unlink()
    result = run(posix(source), posix(target))
    # Exit 0 so api starts and reports the DB as missing instead of using it.
    assert result.returncode == 0
    assert not (target / "chroma.sqlite3").exists()
    assert not (target / ".source").exists()
