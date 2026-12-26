"""La red lámina a lámina ("Dentro del modelo", docs/diseno_laminas.md): lee los planos que el monitor guardó
tras cada bloque, los orienta con ``src/analysis/sheets.py`` y les da forma JSON. Sin torch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.analysis.cloud import K, mean_share
from src.analysis.io import EpochData
from src.analysis.sheets import arrange
from src.api import cases, sheets_schemas
from src.api.flow import _blob
from src.api.followed import Followed, read, skipped_note, with_start
from src.api.monitor_views import _open, _version
from src.explore.dataset_view import inspect_dir_of
from src.i18n import tr
from src.runs.inspector_data import thin_epochs
from src.runs.run_registry import RunInfo

MAX_EPOCHS = 40             # epochs sent, spread evenly
MAX_BLOCKS = 24             # sheets sent, spread evenly with the first and the last
KEY = "depth_plane"
READ = ("depth_blocks", "depth_near", "depth_kept", "depth_same", KEY)

_MEMO = cases._ImageCache(8)


def has_sheets(run: RunInfo) -> bool:
    directory = inspect_dir_of(run)
    return directory is not None and (directory / "monitor_set.npz").is_file() and cases.with_key(directory, KEY)


def view(run: RunInfo) -> sheets_schemas.SheetsView:
    def none(reason: str) -> sheets_schemas.SheetsView:
        return sheets_schemas.SheetsView(available=False, reason=reason)

    directory, monitor, files, reason = _open(run)
    if reason or monitor is None or directory is None:
        return none(reason or "")
    files = with_start(directory, files)
    epochs = cases._epochs_with(files, KEY)
    if not any(epochs):
        return none(tr("This run did not save how each block arranges the images. New ones do with `--monitor`.",
                       "Este run no guardó cómo ordena las imágenes cada bloque. Los nuevos lo guardan con `--monitor`."))
    epochs = thin_epochs(epochs, MAX_EPOCHS)
    key = ("sheets", str(directory), _version(*(files[e] for e in epochs), directory / "monitor_set.npz"))
    made = _MEMO.get(key, lambda: _build(directory, monitor, files, epochs))
    if not made["epochs"]:
        return none(tr("What this run saved about its blocks cannot be read.",
                       "Lo que este run guardó de sus bloques no se puede leer."))
    return sheets_schemas.SheetsView(
        available=True, task=monitor.task, k=min(K, len(monitor.targets) - 1), notes=skipped_note(made["skipped"]),
        ordered=cases._single_label(run, monitor)[1], **{k: v for k, v in made.items() if k != "skipped"})


def _usable(d: EpochData, n: int) -> bool:
    shape = (len(d.depth_blocks or ()), n)
    return bool(shape[0]) and len(d.probs) == n and all(
        a is not None and a.shape == want and np.isfinite(a).all()
        for a, want in ((d.depth_plane, (*shape, 2)), (d.depth_near, shape), (d.depth_kept, shape[:1])))


def _rounded(values) -> list[float]:
    return [round(float(v), 4) for v in values]


def _build(directory: Path, monitor, files: dict[int, Path], epochs: list[int]) -> dict:
    """The expensive part, without words in any language."""
    data = read(directory, files, epochs, READ, lambda d: _usable(d, len(monitor.targets)))
    if not any(data):                       # nothing, or only before training
        return {"epochs": []}
    last = data[max(data)]
    data = {e: d for e, d in data.items() if d.depth_blocks == last.depth_blocks}
    images = Followed.of(monitor, last)
    at = np.unique(np.linspace(0, len(last.depth_blocks) - 1, min(MAX_BLOCKS, len(last.depth_blocks))).round().astype(int))
    placed = arrange([d.depth_plane[at] for d in data.values()])
    out = [sheets_schemas.SheetsEpoch(
        epoch=e, xy=_blob(xy.astype(np.float16)), kept=_rounded(d.depth_kept[at]),
        score=_rounded(mean_share(s.astype(np.float64), images.one) for s in d.depth_near[at]),
        same=_same(e, d, at), **images.answers(d)) for (e, d), xy in zip(data.items(), placed)]
    return {"epochs": out, "skipped": [e for e in epochs if e not in data], "groups": images.groups,
            "blocks": [last.depth_blocks[i] for i in at], "shown": (at + 1).tolist(), "chance": images.chance(),
            "pos": images.pick.tolist(), "labels": images.labels()}


def _same(epoch: int, d: EpochData, at: np.ndarray) -> list[float | None] | None:
    if epoch == 0:
        return [1.0] * len(at)
    if d.depth_same is None or len(d.depth_same) != len(d.depth_blocks):
        return None
    return [round(float(v), 4) if np.isfinite(v) else None for v in d.depth_same[at]]
