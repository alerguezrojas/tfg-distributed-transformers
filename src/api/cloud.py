"""La nube de imágenes de "Dentro del modelo" (docs/diseno_nube.md): las muestras del monitor como puntos
que se mueven durante el entrenamiento. Lee los *embeddings* de los ``epoch_NNN.npz`` y da forma JSON a
lo que calcula ``src/analysis/cloud.py``. Mismas reglas que ``monitor_views``. Sin torch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.analysis.cloud import K, chance, common_axes, likeness, neighbours, place
from src.analysis.dynamics import sample_correct
from src.api import cases, cloud_schemas
from src.api.flow import _blob
from src.api.monitor_views import _groups, _open, _version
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
    # The first epoch always keeps its embeddings if any does (``monitor.embeddings_every``).
    files = sorted(cases._epoch_files(directory).items())
    return any(cases._epochs_with({e: f}, "embeddings") for e, f in (files[:1] + files[-1:]))


def _none(reason: str) -> cloud_schemas.CloudView:
    return cloud_schemas.CloudView(available=False, reason=reason)


def view(run: RunInfo) -> cloud_schemas.CloudView:
    directory, monitor, files, reason = _open(run)
    if reason or monitor is None or directory is None:
        return _none(reason or "")
    epochs = cases._epochs_with(files, "embeddings")
    if not epochs:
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
    skipped = made["skipped"]
    notes = [tr("Without a valid cloud: epoch {e}.", "Sin una nube válida: época {e}.", e=", ".join(map(str, skipped)))] if skipped else []
    return cloud_schemas.CloudView(
        available=True, task=monitor.task, groups=made["groups"], k=made["k"], chance=made["chance"],
        pos=made["pos"], labels=made["labels"], epochs=made["epochs"], notes=notes,
        ordered=cases._single_label(run, monitor)[1])


def _usable(directory: Path, files: dict[int, Path], epoch: int, n: int):
    """The epoch, or ``None`` when it was thinned out meanwhile, is damaged or the network diverged."""
    try:
        data = cases._epoch(directory, files, epoch)
    except cases.BadEpoch:
        return None
    x = data.embeddings
    return data if x is not None and x.ndim == 2 and len(x) == n and np.isfinite(x).all() else None


def _build(directory: Path, monitor, files: dict[int, Path], epochs: list[int]) -> dict:
    """The expensive part, without words in any language."""
    n, classes, task = len(monitor.targets), list(monitor.classes), monitor.task
    read = {e: d for e in epochs if (d := _usable(directory, files, e, n)) is not None}
    if read:
        width = read[max(read)].embeddings.shape[1]
        read = {e: d for e, d in read.items() if d.embeddings.shape[1] == width}
    if not read:
        return {"epochs": [], "skipped": epochs}
    pick = np.unique(np.linspace(0, n - 1, min(n, MAX_POINTS)).round().astype(int))
    targets = np.asarray(monitor.targets)[pick]
    groups = [*classes, "multiple", "none"]
    number = {name: i for i, name in enumerate(groups)}

    def index(names) -> np.ndarray:
        return np.array([number[str(g)] for g in names])

    axes = common_axes(read[max(read)].embeddings[pick])
    group = index(_groups(read[max(read)].probs[pick], targets, task, classes, 0.5)[0])
    # Multi-label images are compared by the labels they share; the rest, by their class.
    one = None if task == "multilabel" else group
    like = likeness(targets if one is None else np.eye(len(groups))[one])
    out = []
    for e, d in sorted(read.items()):
        thr = d.threshold if d.threshold is not None else 0.5
        xyz, kept = place(d.embeddings[pick], axes)
        near = neighbours(d.embeddings[pick], like, one)
        probs = d.probs[pick]
        out.append(cloud_schemas.CloudEpoch(
            epoch=e, xyz=_blob(xyz.astype(np.float32)), kept=round(kept, 4),
            share=_blob(near.share.astype(np.float32)), score=round(near.score, 4),
            pred=index(_groups(probs, targets, task, classes, thr)[1]).tolist(),
            correct=[bool(v) for v in sample_correct(probs, targets, task, thr)],
            mixed=[cloud_schemas.CloudMix(group=a, other=b, share=round(v, 4), chance=round(r, 4))
                   for a, b, v, r in near.mixed]))
    return {"epochs": out, "skipped": [e for e in epochs if e not in read], "groups": groups,
            "k": min(K, len(pick) - 1), "chance": round(chance(like, one), 4),
            "pos": pick.tolist(), "labels": [np.flatnonzero(row > 0).tolist() for row in targets]}
