"""Which weights of a run are kept on this machine, and of which epoch. Without torch: it only looks for
the file."""
from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from src.runs.run_registry import RunInfo

_WEIGHTS = ("best.pt", "last.pt")                   # src/training/checkpoints.py, which imports torch
_EPOCH_WEIGHTS = "checkpoint_epoch_*.pt"            # the same, with checkpoint.keep: all
_TOLD = ("loss", "f1", "auc", "qwk")                # in the checkpoint; ``val_<name>`` in the epoch table
_ROUNDING = 6e-5                                    # the log prints four decimals


def in_folder(folder: Path) -> Path | None:
    """The file ``resolve_checkpoint`` would take of a run's folder: ``best.pt``, ``last.pt`` or, with
    ``checkpoint.keep: all``, the newest ``checkpoint_epoch_NNN.pt``."""
    for name in _WEIGHTS:
        if (folder / name).is_file():
            return folder / name
    epochs = [f for f in folder.glob(_EPOCH_WEIGHTS) if f.is_file()]
    return max(epochs, key=lambda f: (f.stat().st_mtime, f.name)) if epochs else None


def from_pretrained(manifest: Mapping) -> bool:
    """Whether the run started from timm's pretrained weights, and not from nothing or from a checkpoint."""
    model = (manifest.get("config") or {}).get("model") or {}
    return model.get("pretrained", True) is True and "--resume" not in (manifest.get("command") or "")


def find(run: RunInfo, root: Path, cfg: dict) -> Path | None:
    """In ``<checkpoint.dir>/<dataset>/<mode>/<model>/<stamp>``, the part after ``checkpoint.dir``
    being the one of the logs under ``logs/<env>/`` (TrainingSessionBuilder). The manifest cannot
    lead outside ``checkpoints/``: the path is checked as written, without following links (a
    folder of ``checkpoints/`` may well be a link to another disk)."""
    where = (run.manifest_path or run.log_path).parent
    try:
        env, *inside = where.relative_to(root / "logs").parts
    except ValueError:
        return None
    allowed = os.path.normpath(root / "checkpoints") + os.sep
    declared = (cfg.get("checkpoint") or {}).get("dir")
    bases = [os.path.expanduser(str(declared))] if declared else []
    bases.append(os.path.join("checkpoints", env))
    for base in bases:
        folder = os.path.normpath(os.path.join(root, base, *inside, run.timestamp))
        if folder.startswith(allowed) and (found := in_folder(Path(folder))):
            return found
    return None


def epoch_of(table: pd.DataFrame, epoch: int, metrics: Mapping[str, object]) -> int | None:
    """The epoch of the run whose validation gave ``metrics``, those of the checkpoint. ``epoch`` is what
    it says, which in a run resumed with ``--resume`` goes on counting from the run before, unlike its table.
    None if the table does not tell, or if several other epochs would do."""
    told = {f"val_{k}": float(metrics[k]) for k in _TOLD  # type: ignore[arg-type]
            if metrics.get(k) is not None and f"val_{k}" in table.columns}
    told = {k: v for k, v in told.items() if math.isfinite(v)}
    if not told or "epoch" not in table.columns:
        return None
    same = [int(row["epoch"]) for _, row in table.iterrows() if all(abs(float(row[k]) - v) <= _ROUNDING for k, v in told.items())]
    if epoch in same:
        return epoch
    return same[0] if len(same) == 1 else None
