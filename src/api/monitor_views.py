"""Embeddings, dinámica de los datos y evolución del Grad-CAM de "Inside the model".

Da forma JSON a lo que ya calculan ``src/analysis/projection.py``, ``src/analysis/dynamics.py`` y
``src/runs/inspector_data.py``; aquí solo se cargan los
``epoch_NNN.npz`` del monitor, se elige la época y se escribe la razón cuando falta algo. Los
ficheros se localizan con los ayudantes de ``cases`` (el id del run, la época y ``k`` nunca forman
parte de una ruta). Sin torch.
"""
from __future__ import annotations

import importlib.util

import numpy as np

from src.analysis._common import predict
from src.analysis.dynamics import cartography, flips, prob_of_true, sample_correct
from src.analysis.projection import project_2d
from src.api import case_schemas, cases
from src.api.service import _num
from src.i18n import get_lang, tr
from src.explore.dataset_view import inspect_dir_of
from src.runs.inspector_data import predicted_label, prediction_table, primary_label, thin_epochs
from src.runs.run_registry import RunInfo
from src.runs.size_limit import too_large_note

REGIONS = ("easy", "ambiguous", "hard")      # the order of the counts and the legend
DEFAULT_STRIP = 8                            # epochs of the Grad-CAM evolution strip

_MEMO = cases._ImageCache(24)                # computed results, keyed by the version of the files


def has_umap() -> bool:
    return importlib.util.find_spec("umap") is not None


def _version(*paths) -> tuple:
    out = []
    for p in paths:
        try:
            out.append(p.stat().st_mtime_ns)
        except OSError:
            out.append(None)
    return tuple(out)


def _open(run: RunInfo):
    """``(directory, monitor, files, reason)``: the reason is set when there is nothing to read."""
    directory = inspect_dir_of(run)
    if directory is None:
        return None, None, {}, cases._no_inspection()
    monitor = cases._monitor(directory)
    if monitor is None:
        return directory, None, {}, tr("monitor_set.npz is missing or too large.",
                                       "Falta monitor_set.npz o es demasiado grande.")
    return directory, monitor, cases._epoch_files(directory), None


# ── Embeddings ─────────────────────────────────────────────────────────────────────────────

def _words(text: str) -> str:
    """The words ``prediction_table`` writes in English (binary labels, no class), translated here
    so that the function stays in one language."""
    return {"positive": tr("positive", "positivo"), "negative": tr("negative", "negativo"),
            "none": tr("none", "ninguna")}.get(text, text)


def _groups(probs, targets, task: str, classes: list[str], thr: float):
    """Colour keys by true class and by predicted class. In binary the prediction is the threshold
    (an argmax over one column would always say class 0)."""
    true_g = primary_label(targets, classes)
    if task == "binary":
        return true_g, primary_label(predict(np.asarray(probs, dtype=np.float64), task, thr), classes)
    return true_g, predicted_label(probs, classes)


def embedding_view(run: RunInfo, best_epoch: int | None, epoch: int | None,
                   method: str) -> case_schemas.EmbeddingView:
    directory, monitor, files, reason = _open(run)
    if reason or monitor is None:
        return case_schemas.EmbeddingView(available=False, reason=reason)
    epochs = cases._epochs_with(files, "embeddings")
    if not epochs:
        return case_schemas.EmbeddingView(
            available=False, classes=list(monitor.classes),
            reason=tr("This run did not save embeddings. Enable them with `monitor.embeddings: "
                      "true` (the default) together with `--monitor`.",
                      "Este run no guardó embeddings. Se activan con `monitor.embeddings: true` "
                      "(el valor por omisión) junto con `--monitor`."))
    chosen = cases._choose(epochs, epoch, best_epoch)
    try:
        return _embedding_view(directory, monitor, files, epochs, chosen, method)
    except _Thinned:
        # The training took them out between the listing and the reading: choose again, once.
        epochs = [e for e in cases._epochs_with(files, "embeddings") if e != chosen]
        if not epochs:
            raise cases.BadEpoch(cases._no_data(chosen)) from None
        chosen = cases._choose(epochs, epoch, best_epoch)
        try:
            return _embedding_view(directory, monitor, files, epochs, chosen, method)
        except _Thinned:
            raise cases.BadEpoch(cases._no_data(chosen)) from None


class _Thinned(Exception):
    """The epoch no longer has its embeddings (``monitor.embeddings_every``)."""


def _embedding_view(directory, monitor, files, epochs: list[int], chosen: int, method: str) -> case_schemas.EmbeddingView:
    umap_ok = has_umap()
    used = method if umap_ok else "pca"
    key = ("emb", str(directory), chosen, used, _version(files[chosen], directory / "monitor_set.npz"))

    def make() -> list[tuple]:
        # Only the expensive part is cached (language- and request-neutral); the rest is built below.
        data = cases._epoch(directory, files, chosen)
        if data.embeddings is None:
            raise _Thinned
        xy = project_2d(data.embeddings, used)
        thr = data.threshold if data.threshold is not None else 0.5
        table = prediction_table(data.probs, monitor.targets, data.loss, monitor.task,
                                 list(monitor.classes), thr)
        true_g, pred_g = _groups(data.probs, monitor.targets, monitor.task, list(monitor.classes), thr)
        return [(int(r.pos), _num(xy[i, 0]) or 0.0, _num(xy[i, 1]) or 0.0, r.true, r.pred,
                 str(true_g[i]), str(pred_g[i]), bool(r.correct))
                for i, r in enumerate(table.itertuples())]

    points = [case_schemas.EmbeddingPoint(pos=p, x=x, y=y, true=_words(t), pred=_words(q),
                                     true_group=tg, pred_group=pg, correct=ok)
              for p, x, y, t, q, tg, pg, ok in _MEMO.get(key, make)]
    return case_schemas.EmbeddingView(
        available=True, epoch=chosen, epochs=epochs, classes=list(monitor.classes), task=monitor.task,
        method=used, umap_available=umap_ok, points=points,
        note=None if used == method else tr(
            "UMAP is not installed (`pip install umap-learn`); showing PCA.",
            "UMAP no está instalado (`pip install umap-learn`); se muestra PCA."))


# ── Data cartography ───────────────────────────────────────────────────────────────────────

def dynamics_view(run: RunInfo) -> case_schemas.DynamicsView:
    directory, monitor, files, reason = _open(run)
    if reason or monitor is None:
        return case_schemas.DynamicsView(available=False, reason=reason)
    epochs = cases._epochs_with(files, "probs")
    if len(epochs) < 2:
        return case_schemas.DynamicsView(
            available=False, classes=list(monitor.classes), epochs=epochs,
            reason=tr("Cartography needs at least two inspected epochs. Keep `monitor.every` low "
                      "and train a few epochs.",
                      "La cartografía necesita al menos dos épocas inspeccionadas. Conviene un "
                      "`monitor.every` bajo y entrenar unas cuantas épocas."))
    key = ("dyn", get_lang(), str(directory), tuple(epochs),
           _version(*(files[e] for e in epochs), directory / "monitor_set.npz"))

    def make() -> case_schemas.DynamicsView:
        probs, last = [], None
        for e in epochs:
            last = cases._epoch(directory, files, e)
            probs.append(np.asarray(last.probs, dtype=np.float32))
        thr = last.threshold if last.threshold is not None else 0.5
        targets, task, classes = monitor.targets, monitor.task, list(monitor.classes)
        pt = np.stack([prob_of_true(p, targets, task) for p in probs])
        ok = np.stack([sample_correct(p, targets, task, thr) for p in probs])
        carto = cartography(pt, ok)
        table = prediction_table(last.probs, targets, last.loss, task, classes, thr)
        samples = [case_schemas.DynamicsSample(
            pos=int(r.pos), true=_words(r.true), pred=_words(r.pred), correct=bool(r.correct),
            confidence=_num(carto["confidence"][i]) or 0.0,
            variability=_num(carto["variability"][i]) or 0.0,
            correctness=_num(carto["correctness"][i]) or 0.0, region=str(carto["region"][i]))
            for i, r in enumerate(table.itertuples())]
        counts = {r: int((carto["region"] == r).sum()) for r in REGIONS}
        changes = []
        for b, pa, pb in zip(epochs[1:], probs[:-1], probs[1:]):
            f = flips(pa, pb, targets, task, thr)
            changes.append(case_schemas.FlipCount(epoch=b, to_wrong=len(f["to_wrong"]),
                                             to_right=len(f["to_right"])))
        return case_schemas.DynamicsView(
            available=True, epochs=epochs, classes=classes, task=task, threshold=float(thr),
            variability_cut=_num(carto["thresholds"]["variability"]),
            confidence_cut=float(carto["thresholds"]["confidence"]), counts=counts,
            samples=samples, flips=changes, has_thumbs=monitor.thumbs is not None)

    return _MEMO.get(key, make)


# ── Grad-CAM evolution of one panel case ───────────────────────────────────────────────────

def cam_evolution(run: RunInfo, k: int, max_epochs: int) -> case_schemas.CamEvolution:
    directory, monitor, files, reason = _open(run)
    if reason or monitor is None:
        raise cases.NotFound(reason or "")
    if monitor.panel is None or len(monitor.panel) == 0:
        raise cases.NotFound(tr("This run has no Grad-CAM panel", "Este run no tiene panel de Grad-CAM"))
    if not 0 <= k < len(monitor.panel):
        raise cases.NotFound(tr("Case {k} is not in the panel (0-{n})",
                                "El caso {k} no está en el panel (0-{n})", k=k, n=len(monitor.panel) - 1))
    _, _, single = cases._single_label(run, monitor)
    if single:
        raise cases.NotFound(single)                # same scope as /cases
    classes, pos = list(monitor.classes), int(monitor.panel[k])
    with_cam = cases._epochs_with(files, "cam")
    rows = []
    for e in thin_epochs(with_cam, max_epochs):
        if too_large_note(files[e]):
            continue
        try:
            with np.load(files[e], allow_pickle=False) as z:
                if k >= z["cam"].shape[0]:
                    continue
                ci = int(z["cam_class"][k]) if "cam_class" in z.files else None
        except (*cases.NPZ_ERRORS, KeyError):
            continue
        rows.append(case_schemas.CamEpoch(
            epoch=e, cam_class=ci if ci is not None and 0 <= ci < len(classes) else None))
    return case_schemas.CamEvolution(
        index=k, pos=pos, label=int(monitor.targets[pos].argmax()), classes=classes,
        total=len(with_cam), epochs=rows)
