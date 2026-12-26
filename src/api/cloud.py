"""La nube de imágenes de "Dentro del modelo" (docs/diseno_nube.md): las muestras del monitor como puntos
que se mueven durante el entrenamiento. Lee los *embeddings* de los ``epoch_NNN.npz`` y da forma JSON a
lo que calcula ``src/analysis/cloud.py``. Mismas reglas que ``monitor_views``. Sin torch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.cloud import K, STRANGE, common_axes, neighbours, newcomer, place
from src.analysis.io import EpochData, MonitorSet
from src.api import cases, cloud_schemas
from src.api.classify import Vector
from src.api.classify_schemas import Place
from src.api.flow import _blob
from src.api.followed import Followed, read, skipped_note, with_start
from src.api.monitor_views import _open, _version
from src.explore.dataset_view import inspect_dir_of
from src.i18n import tr
from src.runs import weights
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


def view(run: RunInfo) -> cloud_schemas.CloudView:
    found = _read(run)
    if isinstance(found, str):
        return cloud_schemas.CloudView(available=False, reason=found)
    made = found.made
    return cloud_schemas.CloudView(
        available=True, task=found.monitor.task, groups=made["groups"], k=made["k"], chance=made["chance"],
        pos=made["pos"], labels=made["labels"], epochs=made["epochs"], notes=skipped_note(made["skipped"]),
        ordered=cases._single_label(run, found.monitor)[1])


def place_image(run: RunInfo, table: pd.DataFrame, vector: Vector) -> Place:
    """Where an image that the monitor does not follow falls in the cloud, by the vector that the weights of the run
    give of it. Only at the epoch of those weights: at another one the network was a different one."""
    found = _read(run)
    if isinstance(found, str):
        return Place(reason=found)
    epoch = weights.epoch_of(table, vector.epoch, vector.metrics)
    if epoch is None:
        return Place(reason=tr("It is not known which epoch of the run its weights are of.",
                               "No se sabe de qué época del run son sus pesos."))
    if epoch not in [e.epoch for e in found.made["epochs"]]:
        return Place(reason=tr("The cloud does not have epoch {e}, which is that of the weights.",
                               "La nube no tiene la época {e}, que es la de los pesos.", e=epoch))
    x = cases._epoch(found.directory, found.files, epoch).embeddings
    if x is None or x.shape[1:] != vector.values.shape or not np.isfinite(vector.values).all():
        return Place(reason=tr("What the network says of this image cannot be compared with the cloud.",
                               "Lo que la red dice de esta imagen no se puede comparar con la nube."))
    x = np.asarray(x, dtype=np.float64)[found.made["pos"]]
    new = newcomer(vector.values, x)
    xyz = (vector.values - x.mean(axis=0)) @ found.made["axes"].components.T
    return Place(reason="", epoch=epoch, xyz=[round(float(v), 5) for v in xyz], axes=found.made["epochs"][-1].epoch, rarity=round(new.rarity, 4),
                 near=[found.made["pos"][i] for i in new.near], strange=new.rarity > STRANGE)


@dataclass(frozen=True)
class _Cloud:
    monitor: MonitorSet
    directory: Path
    files: dict[int, Path]
    made: dict


def _read(run: RunInfo) -> _Cloud | str:
    """What there is to show, or why there is nothing."""
    directory, monitor, files, reason = _open(run)
    if reason or monitor is None or directory is None:
        return reason or ""
    files = with_start(directory, files)
    epochs = cases._epochs_with(files, "embeddings")
    if not any(epochs):
        return tr("This run did not save embeddings. Enable them with `monitor.embeddings: true` (the "
                  "default) together with `--monitor`.",
                  "Este run no guardó embeddings. Se activan con `monitor.embeddings: true` (el valor "
                  "por omisión) junto con `--monitor`.")
    if len(monitor.targets) < MIN_POINTS:
        return tr("The monitor followed too few images for a cloud.",
                  "El monitor siguió muy pocas imágenes para una nube.")
    epochs = thin_epochs(epochs, MAX_EPOCHS)
    key = ("cloud", str(directory), _version(*(files[e] for e in epochs), directory / "monitor_set.npz"))
    made = _MEMO.get(key, lambda: _build(directory, monitor, files, epochs))
    if not made["epochs"]:
        return tr("The embeddings of this run cannot be read.", "Los embeddings de este run no se pueden leer.")
    return _Cloud(monitor, directory, files, made)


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
    return {"epochs": out, "axes": axes, "skipped": [e for e in epochs if e not in data], "groups": images.groups,
            "k": min(K, len(images.pick) - 1), "chance": images.chance(), "pos": images.pick.tolist(), "labels": images.labels()}
