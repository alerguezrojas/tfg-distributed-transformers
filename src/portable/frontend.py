"""The built frontend of this version, so that a clone needs neither Node nor pnpm.

Each release has it as a zip (``.github/workflows/release.yml``). ``version.txt``, which the build writes, says of
which version the one in ``frontend/dist`` is.
"""
from __future__ import annotations

import io
import shutil
import tempfile
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPOSITORY = "alerguezrojas/tfg-distributed-transformers"
_TIMEOUT_S = 30
MAX_BYTES = 60 * 2**20


class NotAvailable(RuntimeError):
    """The built frontend of this version could not be brought; the message says why."""


def version(root: Path) -> str:
    return tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def built_version(root: Path) -> str | None:
    """The version of ``frontend/dist`` (None: not built, or built before it was written)."""
    dist = root / "frontend" / "dist"
    try:
        return (dist / "version.txt").read_text(encoding="utf-8").strip() if (dist / "index.html").is_file() else None
    except OSError:
        return None


def is_current(root: Path) -> bool:
    return built_version(root) == version(root)


def url_of(tag: str) -> str:
    return f"https://github.com/{REPOSITORY}/releases/download/v{tag}/paravit-frontend-{tag}.zip"


def bring(root: Path, opener=urllib.request.urlopen) -> None:
    """Download the frontend of this version and put it in ``frontend/dist``, whole or not at all."""
    wanted = version(root)
    try:
        with opener(url_of(wanted), timeout=_TIMEOUT_S) as answer:
            data = answer.read(MAX_BYTES + 1)
    except (OSError, urllib.error.URLError) as err:
        raise NotAvailable(f"it could not be downloaded ({err})") from err
    if len(data) > MAX_BYTES:
        raise NotAvailable("the file is too large")
    dist = root / "frontend" / "dist"
    with tempfile.TemporaryDirectory(dir=dist.parent) as tmp:
        new = Path(tmp) / "dist"
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                z.extractall(new)                     # it drops absolute paths and ".." by itself
        except (zipfile.BadZipFile, OSError) as err:
            raise NotAvailable(f"the file is damaged ({err})") from err
        if not (new / "index.html").is_file():
            raise NotAvailable("the file has no web inside")
        if dist.exists():
            shutil.move(dist, Path(tmp) / "old")
        shutil.move(new, dist)
