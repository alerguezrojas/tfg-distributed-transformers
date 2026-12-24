"""Small rules of the web about runs: order of the classes, classes of a run, GPUs it used.

* ``run_id`` / ``metric_from_aggregate``: the id in the links and the main metric of a test CSV.
* ``gpu_count``: how many GPUs a run used (to turn wall time into GPU time).
* ``run_classes``: class names of a run, from its manifest (written from its
  ``DatasetSpec``), so the web never imports the dataset registry (it needs torch).

Pure: no torch.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from src.data.bigearthnet_classes import CLASSES as BIGEARTHNET_CLASSES
from src.run_manifest import read_config_line, read_manifest

# Key of the aggregate line of an eval CSV (scripts/eval.py) holding each main metric.
_AGG_KEY = {"f1": "f1_t05", "f1_optimal": "f1_opt", "auc": "auc", "qwk": "qwk"}

_GPUS_RE = re.compile(r"(\d+)\s*GPUs")


# ── Run filters ────────────────────────────────────────────────────────────────

def run_id(run) -> str:
    """Stable id of a run (its timestamp, unique across ``logs/``): what the URL carries."""
    return run.run_id


# ── Direct links ──────────────────────────────────────────────────────────────

# ── Held-out test results per dataset ─────────────────────────────────────────

def metric_from_aggregate(metric_key: str, aggregate: Mapping) -> float | None:
    """Value of the run's main metric in an eval CSV aggregate (``None`` if it lacks it)."""
    value = aggregate.get(_AGG_KEY.get(metric_key, "f1_t05"))
    return float(value) if isinstance(value, (int, float)) else None


# ── GPUs of a run ─────────────────────────────────────────────────────────────

def gpu_count(run) -> int | None:
    """GPUs the run used, or ``None`` when its logs do not say.

    Order: the manifest's ``world_size``; the ``Configuración:`` line (``N GPUs`` of DDP, the
    ``devices=a+b`` of model parallel); ``single`` runs use one. A heterogeneous run uses
    ONE GPU (its other rank is a CPU worker), whatever its ``world_size``; the strategies that
    split the model run ONE process (``world_size`` 1) over the cuda devices they list."""
    if run.mode in ("heterogeneous", "ddp_hetero"):
        return 1
    split = run.mode in ("model_parallel", "pipeline")
    manifest = read_manifest(getattr(run, "manifest_path", None)) or {}
    world = manifest.get("world_size")
    if not split and isinstance(world, int) and not isinstance(world, bool) and world > 0:
        return world
    cfg = read_config_line(run.log_path)
    m = _GPUS_RE.search(cfg.get("batch", ""))
    if m:
        return int(m.group(1))
    if cfg.get("devices"):
        gpus = {d for d in cfg["devices"].split("+") if d.startswith("cuda")}
        return len(gpus) or None
    return 1 if run.mode == "single" else None


# ── Classes of a run ──────────────────────────────────────────────────────────

def run_classes(run) -> tuple[str, ...]:
    """Class names of the run's dataset: the manifest's (from its ``DatasetSpec``), else
    BigEarthNet's fixed list, else ``()`` (the caller reads them from the run's CSVs)."""
    meta = getattr(run, "meta", None)
    if meta is not None and meta.classes:
        return tuple(meta.classes)
    return tuple(BIGEARTHNET_CLASSES) if run.dataset == "bigearthnet" else ()


def order_classes(run, present: Sequence[str]) -> list[str]:
    """``present`` in the dataset's own class order when that covers all of them; otherwise
    as given (names that do not match the dataset's list)."""
    known = set(present)
    ordered = [c for c in run_classes(run) if c in known]
    return ordered if len(ordered) == len(known) else list(present)
