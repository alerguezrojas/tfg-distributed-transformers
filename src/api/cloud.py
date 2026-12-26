"""La nube de imágenes de "Dentro del modelo" (docs/diseno_nube.md): las muestras del monitor como puntos
que se mueven durante el entrenamiento. Lee los *embeddings* de los ``epoch_NNN.npz`` y da forma JSON a
lo que calcula ``src/analysis/cloud.py``. Mismas reglas que ``monitor_views``. Sin torch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.analysis.cloud import K, common_axes, neighbours, place
from src.analysis.io import EpochData
from src.api import cases, cloud_schemas
from src.api.flow import _blob
from src.api.followed import Followed, read, skipped_note, with_start
from src.api.monitor_views import _open, _version
from src.explore.dataset_view import inspect_dir_of
from src.i18n import tr
from src.runs.inspector_data import thin_epochs
from src.runs.run_registry import RunInfo

MAX_EPOCHS = 60             # epochs sent, spread evenly
MAX_POINTS = 2000           # images drawn, spread evenly over the monitor set
MIN_POINTS = 12

_MEMO = cases._ImageCache(8)


def has_cloud(run: RunInfo) -> bool:
    directory = inspect_dir_of(run)
    if directory is None or not (directory / "monitor_set.npz").is_file():
        return False
    return cases.with_key(directory, "embeddings")


def _none(reason: str) -> cloud_schemas.CloudView:
    return cloud_schemas.CloudView(available=False, reason=reason)


def view(run: RunInfo) -> cloud_schemas.CloudView:
    directory, monitor, files, reason = _open(run)
    if reason or monitor is None or directory is None:
        return _none(reason or "")
    files = with_start(directory, files)
    epochs = cases._epochs_with(files, "embeddings")
    if not any(epochs):
        return _none(tr("This run did not save embeddings. Enable them with `monitor.embeddings: true` (the "
                        "default) together with `--monitor`.",
                        "Este run no guardó embeddings. Se activan con `monitor.embeddings: true` (el valor "
                        "por omisión) junto con `--monitor`."))
    if len(monitor.targets) < MIN_POINTS:
        return _none(tr("The monitor followed too few images for a cloud.",
                        "El monitor siguió muy pocas imágenes para una nube."))
    epochs = thin_epochs(epochs, MAX_EPOCHS)
    key = ("cloud", str(directory), _version(*(files[e] for e in epochs), directory / "monitor_set.npz"))
    made = _MEMO.get(key, lambda: _build(directory, monitor, files, epochs))
    if not made["epochs"]:
        return _none(tr("The embeddings of this run cannot be read.", "Los embeddings de este run no se pueden leer."))
    return cloud_schemas.CloudView(
        available=True, task=monitor.task, groups=made["groups"], k=made["k"], chance=made["chance"],
        pos=made["pos"], labels=made["labels"], epochs=made["epochs"], notes=skipped_note(made["skipped"]),
        ordered=cases._single_label(run, monitor)[1])


def _build(directory: Path, monitor, files: dict[int, Path], epochs: list[int]) -> dict:
    """The expensive part, without words in any language."""
    n = len(monitor.targets)

    def usable(d: EpochData) -> bool:       # not if the network diverged
        x = d.embeddings
        return x is not None and x.ndim == 2 and len(x) == n and bool(np.isfinite(x).all())

    data = read(directory, files, epochs, ("embeddings",), usable)
    if not any(data):                       # nothing, or only before training
        return {"epochs": [], "skipped": epochs}
    last = data[max(data)]
    data = {e: d for e, d in data.items() if d.embeddings.shape[1] == last.embeddings.shape[1]}
    images = Followed.of(monitor, last, np.unique(np.linspace(0, n - 1, min(n, MAX_POINTS)).round().astype(int)))
    axes, like = common_axes(last.embeddings[images.pick]), images.like()
    out = []
    for e, d in data.items():
        xyz, kept = place(d.embeddings[images.pick], axes)
        near = neighbours(d.embeddings[images.pick], like, images.one)
        out.append(cloud_schemas.CloudEpoch(
            epoch=e, xyz=_blob(xyz.astype(np.float32)), kept=round(kept, 4),
            share=_blob(near.share.astype(np.float32)), score=round(near.score, 4), **images.answers(d),
            mixed=[cloud_schemas.CloudMix(group=a, other=b, share=round(v, 4), chance=round(r, 4))
                   for a, b, v, r in near.mixed]))
    return {"epochs": out, "skipped": [e for e in epochs if e not in data], "groups": images.groups,
            "k": min(K, len(images.pick) - 1), "chance": images.chance(), "pos": images.pick.tolist(), "labels": images.labels()}
