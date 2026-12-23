"""Reproducción de un entrenamiento (``/api/runs/{id}/replay``): qué predijo el modelo, época a
época, para cada muestra que sigue el monitor, y cuánto tiempo llevaba entrenando.

Las curvas, el estudio por capas y los mapas de Grad-CAM ya tienen su ruta; aquí solo va lo que
faltaba: la clase predicha y la probabilidad de la clase verdadera de cada muestra en cada época,
en una sola respuesta, para que la página no pida un fichero por época mientras reproduce. Lee de
cada ``epoch_NNN.npz`` solo el array ``probs`` (los demás no se descomprimen). Sin torch.
"""
from __future__ import annotations

from itertools import accumulate
from pathlib import Path

import numpy as np

from src.api import case_schemas, cases
from src.api.training import _epoch_times
from src.i18n import tr
from src.explore.dataset_view import inspect_dir_of
from src.runs.events_reader import RunState
from src.runs.run_registry import RunInfo
from src.runs.size_limit import too_large_note

MAX_CLASSES = 12            # more classes than this do not fit as a matrix of visible samples


def _probs(path: Path, shape: tuple[int, int]) -> np.ndarray | None:
    """The ``probs`` array of one epoch, or ``None`` if it is missing, unreadable, over the size
    limit or of another shape than the monitor set."""
    if too_large_note(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            probs = z["probs"] if "probs" in z.files else None
    except cases.NPZ_ERRORS:
        return None
    if probs is None or probs.shape != shape or not np.isfinite(probs).all():
        return None
    return probs.astype(np.float32)


def _samples(run: RunInfo) -> case_schemas.ReplaySamples:
    def no(reason: str) -> case_schemas.ReplaySamples:
        return case_schemas.ReplaySamples(available=False, reason=reason)

    directory = inspect_dir_of(run)
    monitor = cases._monitor(directory) if directory is not None else None
    if directory is None or monitor is None:
        return no(cases._no_inspection())
    classes, ordinal, reason = cases._single_label(run, monitor)
    if reason:
        return no(reason)
    if len(classes) > MAX_CLASSES:
        return no(tr("The sample-by-sample view is drawn for {n} classes at most; this run has {m}.",
                     "La vista muestra a muestra se dibuja con {n} clases como máximo; este run "
                     "tiene {m}.", n=MAX_CLASSES, m=len(classes)))
    labels = monitor.targets.argmax(axis=1)
    rows = np.arange(len(labels))
    epochs, preds, true_prob = [], [], []
    for epoch, path in sorted(cases._epoch_files(directory).items()):
        probs = _probs(path, (len(labels), len(classes)))
        if probs is None:
            continue
        epochs.append(epoch)
        preds.append(probs.argmax(axis=1).tolist())
        true_prob.append(np.rint(100 * np.clip(probs[rows, labels], 0, 1)).astype(int).tolist())
    if not epochs:
        return no(tr("No epoch has stored predictions.", "Ninguna época ha guardado predicciones."))
    panel = [] if monitor.panel is None else [int(p) for p in monitor.panel]
    return case_schemas.ReplaySamples(available=True, classes=classes, ordinal=ordinal, epochs=epochs,
                                 labels=labels.tolist(), preds=preds, true_prob=true_prob,
                                 panel=panel)


def replay_view(run: RunInfo, state: RunState | None, frame, epochs: list[int]) -> case_schemas.ReplayView:
    """``epochs`` are the finished ones; ``elapsed_s`` is null from the first epoch without a time."""
    times = _epoch_times(state, frame)
    elapsed = accumulate((times.get(e) for e in epochs),
                         lambda a, b: None if a is None or b is None else a + b)
    return case_schemas.ReplayView(epochs=epochs, samples=_samples(run),
                              elapsed_s=[None if v is None else round(v, 1) for v in elapsed])
