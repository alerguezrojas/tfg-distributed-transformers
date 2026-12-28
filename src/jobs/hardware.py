"""GPUs of the machine read through ``nvidia-smi`` (never torch: no CUDA context is created).

``parse_query_gpu`` / ``parse_query_apps`` are pure; the subprocess runner is injectable. Without
``nvidia-smi`` or on any error the answer is an empty list, never an exception.
"""
from __future__ import annotations

import importlib.util
import subprocess
from dataclasses import dataclass, field
from typing import Callable

from src.i18n import tr

Runner = Callable[[list[str]], str]


def has_torch() -> bool:
    """Is PyTorch installed? The small environment of ``./paravit web`` shows everything without it."""
    return importlib.util.find_spec("torch") is not None


def no_torch() -> str:
    return tr("PyTorch is not installed on this machine, and this needs it. To install it: uv sync, and open the web again.",
              "PyTorch no está instalado en esta máquina, y hace falta para esto. Para instalarlo: uv sync, y volver a abrir la web.")

_GPU_QUERY = ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu",
              "--format=csv,noheader,nounits"]
_APPS_QUERY = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
               "--format=csv,noheader,nounits"]
_TIMEOUT_S = 10


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    memory_total_mb: int
    memory_used_mb: int
    utilization_pct: int
    processes: tuple[int, ...] = field(default=())      # PIDs with a compute context
    uuid: str = ""


def _int(text: str) -> int:
    try:
        return int(float(text))
    except ValueError:
        return 0                                         # "[N/A]" and the like


def _rows(text: str) -> list[list[str]]:
    return [[c.strip() for c in line.split(",")] for line in (text or "").splitlines()
            if line.strip()]


def parse_query_gpu(text: str) -> list[GpuInfo]:
    """Parse ``--query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu`` (csv)."""
    out = []
    for row in _rows(text):
        if len(row) < 6 or not row[0].isdigit():
            continue
        out.append(GpuInfo(index=int(row[0]), name=row[1], uuid=row[2],
                           memory_total_mb=_int(row[3]), memory_used_mb=_int(row[4]),
                           utilization_pct=_int(row[5])))
    return out


def parse_query_apps(text: str) -> dict[str, list[int]]:
    """Parse ``--query-compute-apps=gpu_uuid,pid,used_memory``: PIDs per GPU uuid."""
    apps: dict[str, list[int]] = {}
    for row in _rows(text):
        if len(row) >= 2 and row[1].isdigit():
            apps.setdefault(row[0], []).append(int(row[1]))
    return apps


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=_TIMEOUT_S,
                          check=True).stdout


def gpus(runner: Runner | None = None) -> list[GpuInfo]:
    """The GPUs with their memory, utilisation and compute processes ([] if unavailable)."""
    run = runner or _run
    try:
        found = parse_query_gpu(run(_GPU_QUERY))
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    try:
        apps = parse_query_apps(run(_APPS_QUERY))
    except (OSError, subprocess.SubprocessError, ValueError):
        apps = {}
    return [GpuInfo(g.index, g.name, g.memory_total_mb, g.memory_used_mb, g.utilization_pct,
                    tuple(apps.get(g.uuid, ())), g.uuid) for g in found]
