"""Which weights of a run are kept on this machine. Without torch: it only looks for the file."""
from __future__ import annotations

import os
from pathlib import Path

from src.runs.run_registry import RunInfo

_WEIGHTS = ("best.pt", "last.pt")                   # src/training/checkpoints.py, which imports torch
_EPOCH_WEIGHTS = "checkpoint_epoch_*.pt"            # the same, with checkpoint.keep: all


def in_folder(folder: Path) -> Path | None:
    """The file ``resolve_checkpoint`` would take of a run's folder: ``best.pt``, ``last.pt`` or, with
    ``checkpoint.keep: all``, the newest ``checkpoint_epoch_NNN.pt``."""
    for name in _WEIGHTS:
        if (folder / name).is_file():
            return folder / name
    epochs = [f for f in folder.glob(_EPOCH_WEIGHTS) if f.is_file()]
    return max(epochs, key=lambda f: (f.stat().st_mtime, f.name)) if epochs else None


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
