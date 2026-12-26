"""El relieve de errores de "Dentro del modelo" (docs/diseno_relieve.md): lee las respuestas del monitor en
cada época y los *embeddings* de la última, y da forma JSON a ``src/analysis/relief.py``. Sin torch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.analysis.cloud import K
from src.analysis.io import EpochData
from src.analysis.relief import ALONE, HIGH, TOGETHER, company, floor, neighbourhood, shortfall
from src.api import cases, relief_schemas
from src.api.cloud import MAX_POINTS, MIN_POINTS
from src.api.flow import _blob
from src.api.followed import Followed, read, skipped_note, with_start
from src.api.monitor_views import _open, _version
from src.i18n import tr
from src.runs.inspector_data import thin_epochs
from src.runs.run_registry import RunInfo

MAX_EPOCHS = 60             # epochs sent, spread evenly

_MEMO = cases._ImageCache(8)


def view(run: RunInfo) -> relief_schemas.ReliefView:
    def none(reason: str) -> relief_schemas.ReliefView:
        return relief_schemas.ReliefView(available=False, reason=reason)

    directory, monitor, files, reason = _open(run)
    if reason or monitor is None or directory is None:
        return none(reason or "")
    if len(monitor.targets) < MIN_POINTS:
        return none(tr("The monitor followed too few images for a map.", "El monitor siguió muy pocas imágenes para un mapa."))
    drawn = cases._epochs_with(files, "embeddings")
    if not drawn:
        return none(tr("This run did not save the embeddings the map is drawn with (`monitor.embeddings: true`).",
                       "Este run no guardó los embeddings con los que se dibuja el mapa (`monitor.embeddings: true`)."))
    files = with_start(directory, files)
    epochs = thin_epochs(sorted(files), MAX_EPOCHS)
    epochs = sorted({*epochs, drawn[-1]})
    key = ("relief", str(directory), _version(*(files[e] for e in epochs), directory / "monitor_set.npz"))
    made = _MEMO.get(key, lambda: _build(directory, monitor, files, epochs, drawn[-1]))
    if not made["epochs"]:
        return none(tr("The embeddings of this run cannot be read.", "Los embeddings de este run no se pueden leer."))
    return relief_schemas.ReliefView(
        available=True, task=monitor.task, notes=skipped_note(made["skipped"]),
        ordered=cases._single_label(run, monitor)[1], **{k: v for k, v in made.items() if k != "skipped"})


def _build(directory: Path, monitor, files: dict[int, Path], epochs: list[int], drawn: int) -> dict:
    """The expensive part, without words in any language."""
    shape = np.asarray(monitor.targets).shape

    def usable(d: EpochData) -> bool:
        return d.probs.shape == shape and bool(np.isfinite(d.probs).all())

    data = read(directory, files, epochs, usable)
    x = data[drawn].embeddings if drawn in data else None
    if x is None or x.ndim != 2 or len(x) != shape[0] or not np.isfinite(x).all():
        return {"epochs": []}
    images = Followed.of(monitor, data[drawn], np.unique(np.linspace(0, shape[0] - 1, min(shape[0], MAX_POINTS)).round().astype(int)))
    x = x[images.pick]
    ground, kept = floor(x)
    near = neighbourhood(x)
    out = []
    for e, d in data.items():
        height = shortfall(d.probs[images.pick], images.targets, images.task)
        around, lists = company(height, near)
        out.append(relief_schemas.ReliefEpoch(
            epoch=e, height=_blob(height.astype(np.float16)), around=_blob(around.astype(np.float16)),
            alone=lists[ALONE], together=lists[TOGETHER], high=int((height >= HIGH).sum()), **images.answers(d)))
    return {"epochs": out, "skipped": [e for e in epochs if e not in data], "groups": images.groups, "k": min(K, len(x) - 1),
            "pos": images.pick.tolist(), "labels": images.labels(), "floor": _blob(ground.astype(np.float32)),
            "kept": round(kept, 4), "drawn": drawn}
