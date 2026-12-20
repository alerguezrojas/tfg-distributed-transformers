"""Estado de la sincronización con un clúster remoto: ``jobs/remote/<nombre>.json``.

Lo escribe ``paravit sync`` (src/remote/sync.py) y lo lee la web (``GET /api/live``) sin tocar la red.
No guarda el host ni el usuario: solo el nombre del perfil de máquina y el resultado del último intento.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from src.jobs import runner

REMOTE_DIR = "remote"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def state_dir(jobs_dir: Path | None = None) -> Path:
    return Path(jobs_dir or runner.JOBS_DIR) / REMOTE_DIR


def state_path(name: str, jobs_dir: Path | None = None) -> Path:
    if not _NAME_RE.match(name):                     # un nombre, no una ruta
        raise ValueError(f"nombre de remoto no válido: {name!r}")
    return state_dir(jobs_dir) / f"{name}.json"


def write_state(name: str, state: dict[str, Any], jobs_dir: Path | None = None) -> Path:
    """Escritura atómica (fichero temporal + ``os.replace``): la web nunca lee un JSON a medias."""
    path = state_path(name, jobs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_state(name: str, jobs_dir: Path | None = None) -> dict[str, Any] | None:
    try:
        data = json.loads(state_path(name, jobs_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_states(jobs_dir: Path | None = None) -> list[dict[str, Any]]:
    """Every remote's state, by name; unreadable files are skipped."""
    base = state_dir(jobs_dir)
    if not base.is_dir():
        return []
    out = []
    for path in sorted(base.glob("*.json")):
        data = read_state(path.stem, jobs_dir) if _NAME_RE.match(path.stem) else None
        if data is not None:
            out.append({**data, "name": path.stem})
    return out
