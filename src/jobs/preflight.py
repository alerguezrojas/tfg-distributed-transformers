"""Checks before launching: config, dataset, chosen GPUs and clashes with running jobs."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

from src.jobs import runner
from src.jobs.hardware import GpuInfo, has_torch
from src.jobs.spec import JobSpec

STARTING_GRACE_S = 60       # a job 'starting' for longer than this crashed while launching
MAX_BUSY_MB = 500            # with compute processes, a GPU with more memory in use is taken
MAX_DESKTOP_MB = 2000        # without them, up to here it is only the desktop (screen, browser)
# Checks that only warn: the launch is possible, but the person should know (they confirm it).
WARN_ONLY = frozenset({"gpus free"})
CLASH = "no clash with other jobs"
TORCH = "pytorch"
NO_TORCH = "PyTorch is not installed here (uv sync)"
BENCHMARKS = "benchmarks"     # folder of the benchmarks (jobs.benchmarks) inside the jobs folder
INSPECTIONS = "inspections"   # and of the inspections of finished runs (jobs.inspections)
MAPS = "maps"                 # and of the maps of the datasets (jobs.maps)


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def is_taken(gpu: GpuInfo) -> bool:
    """Is someone else computing on this GPU? The memory alone does not tell: on a PC with a screen
    the desktop uses several hundred MB, and the queue would wait forever for a free GPU. Many MB
    without a visible process still count (``nvidia-smi`` hides the ones of other containers)."""
    return gpu.memory_used_mb >= (MAX_BUSY_MB if gpu.processes else MAX_DESKTOP_MB)


def _check_dataset(spec: JobSpec) -> Check:
    name = "dataset"
    path = spec.config_path()
    if path is None:
        return Check(name, False, "config not available")
    from src.config_io import load_config
    from src.machine import apply_profile, select_machine
    try:
        cfg = load_config(path)
        selection = select_machine(spec.machine, environ=os.environ)
        if selection is not None:
            apply_profile(cfg, selection.profile)
    except SystemExit as err:                       # the loaders exit with a message
        return Check(name, False, str(err))
    root = (cfg.get("data") or {}).get("root")
    if not root:
        return Check(name, True, "the config has no data.root (nothing to check)")
    exists = Path(str(root)).expanduser().exists()
    return Check(name, exists, "data.root found" if exists else f"data.root not found: {root}")


def _check_gpus(spec: JobSpec, gpus_info: list[GpuInfo]) -> list[Check]:
    if not spec.gpus:
        return [Check("gpus", True, "no GPU chosen (the process sees all of them)")]
    by_index = {g.index: g for g in gpus_info}
    missing = [i for i in spec.gpus if i not in by_index]
    checks = [Check("gpus exist", not missing,
                    "all found" if not missing else f"not found: {missing}")]
    busy = [f"{i} ({by_index[i].memory_used_mb} MB)" for i in spec.gpus
            if i in by_index and is_taken(by_index[i])]
    checks.append(Check("gpus free", not busy,
                        "free" if not busy else f"in use: {', '.join(busy)}"))
    return checks


def occupies(job: dict) -> bool:
    """Running, or just launched and not yet visible as a process (``starting``)."""
    starting = (job.get("state") == "starting" and job["status"] == runner.UNKNOWN
                and time.time() - job["started"] < STARTING_GRACE_S)
    return job["status"] == runner.RUNNING or starting


def gpu_jobs(jobs_dir: Path | None = None) -> list[dict]:
    """Every job that computes on a GPU: trainings, benchmarks, inspections and maps."""
    base = Path(jobs_dir or runner.JOBS_DIR)
    return [j for folder in (base, base / BENCHMARKS, base / INSPECTIONS, base / MAPS) for j in runner.list_jobs(folder)]


def occupying(jobs_dir: Path | None = None) -> list[dict]:
    """The ones that hold their GPUs now."""
    return [j for j in gpu_jobs(jobs_dir) if occupies(j)]


def _check_jobs(spec: JobSpec, jobs_dir: Path | None) -> Check:
    mine = set(spec.gpus)
    clash = [j["id"] for j in occupying(jobs_dir) if mine & set(j["gpus"])]
    return Check(CLASH, not clash,
                 "none running on these GPUs" if not clash
                 else f"already running on them: {', '.join(clash)}")


def preflight(spec: JobSpec, gpus_info: list[GpuInfo],
              jobs_dir: Path | None = None) -> list[Check]:
    """Every check (ok or not); the launch makes sense when all are ``ok``."""
    problems = spec.validate()
    checks = [Check("spec", not problems, "valid" if not problems else "; ".join(problems)),
              Check(TORCH, has_torch(), "installed" if has_torch() else NO_TORCH),
              Check("config", spec.config_path() is not None, spec.config),
              _check_dataset(spec)]
    checks += _check_gpus(spec, gpus_info)
    if spec.gpus:
        checks.append(_check_jobs(spec, jobs_dir))
    return checks
