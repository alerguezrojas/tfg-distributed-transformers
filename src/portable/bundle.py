"""What the web of this clone shows and GitHub does not have, and where each file may go in another clone."""
from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from src.portable import PHOTOS, frontend

LOGS, MAPS, DIST = "logs", "jobs/maps/saved", "frontend/dist"
_FOLDERS = (LOGS, MAPS, DIST, PHOTOS)
_UNFINISHED = (".bak", ".tmp", ".part")


class CannotShare(RuntimeError):
    """There is nothing to share from here; the message says why."""


def _untracked(root: Path, *options: str) -> list[str]:
    """The files of ``logs/`` that are not in git: a clone already has the others."""
    try:
        done = subprocess.run(["git", "ls-files", "-z", "--others", *options, "--", LOGS], cwd=root, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as err:
        raise CannotShare("this is not a git clone") from err
    return [n for n in done.stdout.decode("utf-8").split("\0") if n]


def _files(folder: Path) -> Iterable[Path]:
    return (p for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else ()


def collect(root: Path, photos: bool = True) -> dict[str, Path]:
    """Every file to share, by its place in a clone."""
    found = [*(root / n for n in _untracked(root)), *_files(root / MAPS)]
    if frontend.is_current(root):
        found += _files(root / DIST)
    out = {p.relative_to(root).as_posix(): p for p in found
           if not p.is_symlink() and not p.name.startswith(".") and p.suffix not in _UNFINISHED}
    if photos:
        out |= {f"{PHOTOS}/{name}": path for name, path in _photos(root).items()}
    return dict(sorted(out.items()))


def _photos(root: Path) -> dict[str, Path]:
    from src.api.datasets import DatasetCatalog
    from src.api.predictor import Predictor
    from src.api.service import RunStore
    from src.portable import samples
    store = RunStore(root)
    return samples.collect(store, DatasetCatalog(store, Predictor.for_store(store).profiles))


def place(root: Path, name: str) -> Path | None:
    """Where ``name``, which comes from another machine, goes in ``root``; None if it may not go anywhere."""
    pure = PurePosixPath(name)
    if "\\" in name or ":" in name or "\0" in name or pure.is_absolute() or ".." in pure.parts or str(pure) != name:
        return None
    if not any(pure.is_relative_to(f) and name != f for f in _FOLDERS):
        return None
    target = root / pure
    return target if target.resolve().is_relative_to(root.resolve()) else None


def ignore(root: Path, names: Iterable[str]) -> int:
    """Tell git, only in this clone, to ignore those files, copied as they are on the other machine. They are of runs
    it has not committed yet: when it does, ``git pull`` would refuse to run over a file it does not know. What git
    ignores it replaces without a word, so the notes and comparisons (``logs/*.json``) of this machine never go here."""
    try:
        pending = {n for n in _untracked(root, "--exclude-standard") if n.count("/") > 1} & set(names)
        if pending:
            where = subprocess.run(["git", "rev-parse", "--git-path", "info/exclude"], cwd=root, capture_output=True, check=True)
            path = root / where.stdout.decode("utf-8").strip()
            path.parent.mkdir(exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.writelines(f"/{n}\n" for n in sorted(pending))
    except (CannotShare, OSError, subprocess.CalledProcessError):        # not a clone: there is no pull to trip
        return 0
    return len(pending)


def is_result(name: str) -> bool:
    """A file of a run: the one that is already there is never replaced."""
    return name.startswith(f"{LOGS}/")
