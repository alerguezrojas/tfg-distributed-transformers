"""En qué bloque se decide la respuesta ("Dentro del modelo", docs/diseno_bloques.md): lee lo que el
monitor guardó tras cada bloque y da forma JSON a ``src/analysis/depth.py``. Sin torch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.analysis.cloud import K, chance, likeness, mean_share
from src.analysis.depth import read_blocks
from src.analysis.dynamics import sample_correct
from src.api import cases, depth_schemas
from src.api.monitor_views import _groups, _open, _version
from src.explore.dataset_view import inspect_dir_of
from src.i18n import tr
from src.runs.inspector_data import thin_epochs
from src.runs.run_registry import RunInfo

MAX_EPOCHS = 60             # epochs sent, spread evenly
HALF = 0.5

_MEMO = cases._ImageCache(8)


def has_depth(run: RunInfo) -> bool:
    directory = inspect_dir_of(run)
    if directory is None or not (directory / "monitor_set.npz").is_file():
        return False
    # The first epoch always keeps it if any does (``monitor.embeddings_every``).
    files = sorted(cases._epoch_files(directory).items())
    return any(cases._epochs_with({e: f}, "depth_blocks") for e, f in (files[:1] + files[-1:]))


def _none(reason: str) -> depth_schemas.DepthView:
    return depth_schemas.DepthView(available=False, reason=reason)


def view(run: RunInfo) -> depth_schemas.DepthView:
    directory, monitor, files, reason = _open(run)
    if reason or monitor is None or directory is None:
        return _none(reason or "")
    epochs = cases._epochs_with(files, "depth_blocks")
    if not epochs:
        return _none(tr("This run did not save what the network knows after each block. New ones do with `--monitor`, "
                        "except for the few networks whose blocks cannot be read.",
                        "Este run no guardó lo que la red sabe tras cada bloque. Los nuevos lo guardan con `--monitor`, "
                        "salvo en las pocas redes cuyos bloques no se pueden leer."))
    epochs = thin_epochs(epochs, MAX_EPOCHS)
    key = ("depth", str(directory), _version(*(files[e] for e in epochs), directory / "monitor_set.npz"))
    made = _MEMO.get(key, lambda: _build(directory, monitor, files, epochs))
    if not made["epochs"]:
        return _none(tr("What this run saved about its blocks cannot be read.",
                        "Lo que este run guardó de sus bloques no se puede leer."))
    skipped = made["skipped"]
    notes = [tr("Without valid data: epoch {e}.", "Sin datos válidos: época {e}.", e=", ".join(map(str, skipped)))] if skipped else []
    return depth_schemas.DepthView(available=True, task=monitor.task, k=min(K, len(monitor.targets) - 1), notes=notes,
                                   **{k: v for k, v in made.items() if k != "skipped"})


def _usable(directory: Path, files: dict[int, Path], epoch: int, n: int):
    """The epoch, or ``None`` when it was thinned out meanwhile, is damaged or the network diverged."""
    try:
        d = cases._epoch(directory, files, epoch)
    except cases.BadEpoch:
        return None
    if not d.depth_blocks or len(d.probs) != n:
        return None
    blocks = len(d.depth_blocks)
    if d.depth_probs is not None and (d.depth_probs.shape != (blocks, *d.probs.shape) or not np.isfinite(d.depth_probs).all()):
        d.depth_probs = None
    if d.depth_near is not None and (d.depth_near.shape != (blocks, n) or not np.isfinite(d.depth_near).all()):
        d.depth_near = None
    return d if d.depth_probs is not None or d.depth_near is not None else None


def _rounded(values) -> list[float]:
    return [round(float(v), 4) for v in values]


def _build(directory: Path, monitor, files: dict[int, Path], epochs: list[int]) -> dict:
    """The expensive part, without words in any language."""
    targets, classes, task = np.asarray(monitor.targets), list(monitor.classes), monitor.task
    read = {e: d for e in epochs if (d := _usable(directory, files, e, len(targets))) is not None}
    if read:
        blocks = read[max(read)].depth_blocks
        read = {e: d for e, d in read.items() if d.depth_blocks == blocks}
    if not read:
        return {"epochs": []}
    groups = [*classes, "multiple", "none"]
    number = {name: i for i, name in enumerate(groups)}
    last = read[max(read)]
    group = np.array([number[str(g)] for g in _groups(last.probs, targets, task, classes, 0.5)[0]])
    one = None if task == "multilabel" else group       # as in the cloud: by class, or by labels shared
    out = []
    for e, d in sorted(read.items()):
        thr = d.threshold if d.threshold is not None else 0.5
        r = read_blocks(d.depth_probs, targets, task, thr) if d.depth_probs is not None else None
        out.append(depth_schemas.DepthEpoch(
            epoch=e, correct=[bool(v) for v in sample_correct(d.probs, targets, task, thr)],
            near=None if d.depth_near is None else _rounded(mean_share(s.astype(np.float64), one) for s in d.depth_near),
            **({} if r is None else {
                "settled": _rounded(r.settled), "right": _rounded(r.right), "block": r.block.tolist(),
                "half": int(np.argmax(r.settled >= HALF)) + 1})))
    like = likeness(targets if one is None else np.eye(len(groups))[one])
    return {"epochs": out, "skipped": [e for e in epochs if e not in read], "groups": groups, "blocks": blocks,
            "group": group.tolist(), "chance": round(chance(like, one), 4)}
