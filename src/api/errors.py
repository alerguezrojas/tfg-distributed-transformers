"""Pestaña Errors de la página Run: qué vistas hay para un run, matriz de confusión y métricas por clase.
Los datos los carga ``error_data.py``; las demás vistas están en ``error_csv.py``, ``error_samples.py`` y
``error_scores.py``, y las rutas en ``error_routes.py``. Todo sale de funciones puras de ``src/analysis`` y
``src/views``; aquí solo se eligen los datos y se da forma JSON."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.confusion import confusion
from src.analysis.thresholds import threshold_sweep
from src.api import cases
from src.api import error_schemas as S
from src.api.error_csv import CsvData, csv_only_epochs, csv_overview, csv_paths, csv_trend
from src.api.error_data import (
    CSV,
    TEST,
    TOP_CONFUSIONS,
    VAL,
    Loaded,
    class_names,
    default_threshold,
    epoch_arrays,
    header_of,
    load,
    monitor_dir,
    needs_groups,
    needs_monitor,
    needs_val,
    pick_arrays,
    resolve_threshold,
    threshold_text,
    view_labels,
    warning_of,
)
from src.api.service import RunStore, _num
from src.i18n import tr
from src.runs.confusion_matrix_parser import top_confusions_by_lift
from src.runs.run_registry import RunInfo
from src.views.compare_headline import test_preds_path
from src.views.confusion_reading import read_matrix


def _views(ld: Loaded | None, has_groups: bool, source: str) -> list[S.ErrorView]:
    ok = ld is not None
    val = ok and source == VAL
    labels = view_labels()
    spec = [
        ("confusion", ok, needs_monitor()), ("per-class", ok, needs_monitor()),
        ("curves", ok, needs_monitor()), ("calibration", ok, needs_monitor()),
        ("operating", ok, needs_monitor()), ("subgroups", ok and has_groups, needs_groups()),
        ("samples", val, needs_val()), ("difficulty", val, needs_val()),
    ]
    return [S.ErrorView(key=k, label=labels[k], available=bool(a), needs=n) for k, a, n in spec]


def _val_detail(has_monitor: bool, read_later: bool, has_csv: bool) -> str | None:
    if read_later:
        return tr("The predictions read from its weights once it had ended.",
                  "Las predicciones leídas de sus pesos cuando ya había terminado.")
    if has_monitor:
        return tr("The prediction monitor, one epoch at a time.", "El monitor de predicciones, época a época.")
    if has_csv:
        return tr("The confusion and per-class CSVs written during training.",
                  "Los CSV de confusión y por clase escritos durante el entrenamiento.")
    return None


def overview(store: RunStore, run: RunInfo, source: str | None, epoch: int | None) -> S.ErrorsOverview:
    root = store.root
    state = store.state(run)
    directory = monitor_dir(run, state, root)
    has_monitor = directory is not None and bool(cases._epoch_files(directory))
    read_later = has_monitor and (cases.added_after(directory) or (0, False))[1]
    has_csv = csv_paths(run) != (None, None)
    has_val = has_monitor or has_csv
    test_path = test_preds_path(run)
    has_test = test_path is not None
    sources = [
        S.ErrorSource(key=VAL, label=tr("Validation", "Validación"), available=has_val,
                      detail=_val_detail(has_monitor, read_later, has_csv)),
        S.ErrorSource(key=TEST, label="Test", available=has_test,
                      detail=tr("The evaluation saved by `eval --save-predictions`.",
                                "La evaluación guardada por `eval --save-predictions`.")
                      if has_test else None),
    ]
    if not has_val and not has_test:
        return S.ErrorsOverview(
            available=False, sources=sources,
            reason=tr("This run has no inspection data and no test predictions. Train with "
                      "`--monitor`, or evaluate with `eval --save-predictions`.",
                      "Este run no tiene datos de inspección ni predicciones de test. Entrenar "
                      "con `--monitor`, o evaluar con `eval --save-predictions`."))
    chosen = source if (source == VAL and has_val) or (source == TEST and has_test) else (VAL if has_val else TEST)
    if chosen == VAL and not has_monitor:
        return csv_overview(store, run, sources, epoch)
    told = csv_only_epochs(run, directory) if chosen == VAL else []
    if epoch in told:
        return csv_overview(store, run, sources, epoch, read=list(cases._epoch_files(directory)))
    ld = load(store, run, chosen, epoch if chosen == VAL else None)
    thr = None if ld.task == "multiclass" or ld.threshold is None else float(ld.threshold)
    return S.ErrorsOverview(
        available=True, task=ld.task, ordinal=ld.ordinal, classes=class_names(ld), sources=sources,
        source=chosen, epochs=sorted({*ld.epochs, *told}), epoch=ld.epoch, best_epoch=ld.best_epoch,
        n_monitored=None if ld.is_test else int(ld.probs.shape[0]),
        n_full=None if ld.full is None else int(ld.full[0].shape[0]),
        n_test=int(ld.probs.shape[0]) if ld.is_test else None,
        threshold=thr, threshold_note=None if thr is None else threshold_text(ld, thr),
        threshold_warning=warning_of(ld),
        has_thumbs=bool(ld.monitor is not None and ld.monitor.thumbs is not None),
        groups=list(ld.groups or {}), views=_views(ld, bool(ld.groups), chosen))


# ── Confusion ──────────────────────────────────────────────────────────────────────────────

def confusion_view(ld: Loaded, data: str | None, threshold: float | None) -> S.ConfusionResult:
    p, y, used = pick_arrays(ld, data, "subset")
    thr = resolve_threshold(ld, threshold)
    conf = confusion(p, y, ld.task, 0.5 if thr is None else thr)
    names = class_names(ld)
    counts = conf["per_class"]
    if ld.task == "binary":
        c = counts[0]
        labels = [tr("Not {n}", "No {n}", n=names[0]), names[0]]
        matrix = [[c["tn"], c["fp"]], [c["fn"], c["tp"]]]
        kind = "binary"
    else:
        labels, matrix = names, conf["matrix"].tolist()
        kind = "single" if ld.task == "multiclass" else "multilabel"
    m = np.asarray(matrix, dtype=np.float64)
    rows = m.sum(axis=1) if kind != "multilabel" else (y > 0).sum(axis=0).astype(np.float64)
    share = m / np.maximum(rows, 1)[:, None]
    reading = detail = None
    top: list[S.TopConfusion] = []
    if kind in ("single", "binary") and len(labels) >= 2:
        r = read_matrix(labels, share, rows, ld.ordinal and kind == "single")
        reading, detail = r.sentence, r.detail
    elif kind == "multilabel" and len(labels) >= 2:
        frame = pd.DataFrame([(0, labels[i], labels[j], float(share[i, j]))
                              for i in range(len(labels)) for j in range(len(labels))],
                             columns=["epoch", "true_class", "pred_class", "value"])
        top = [S.TopConfusion(true=r.true_class, pred=r.pred_class, value=float(r.value),
                              lift=float(r.lift))
               for r in top_confusions_by_lift(frame, 0, k=TOP_CONFUSIONS).itertuples()]
    return S.ConfusionResult(
        **header_of(ld, used, len(p)), kind=kind, classes=labels, matrix=matrix, threshold=thr,
        per_class=[S.ClassCounts(name=names[i], tp=c["tp"], fp=c["fp"], fn=c["fn"], tn=c["tn"])
                   for i, c in enumerate(counts)],
        reading=reading, reading_detail=detail, top_confusions=top,
        clickable=ld.source == VAL and used == "subset")


# ── Per class ──────────────────────────────────────────────────────────────────────────────

def _class_scores(p: np.ndarray, y: np.ndarray, task: str, thr: float | None):
    grid = None if task == "multiclass" else [0.5 if thr is None else thr]
    per = threshold_sweep(p, y, task, grid=grid)["per_class"]
    return per["precision"][0], per["recall"][0], per["f1"][0]


def _per_class_threshold_note(ld: Loaded, thr: float | None, requested: float | None) -> str:
    """Which decision rule the per-class scores use. The CSV of `--layers confusion` scored multi-label classes at a fixed 0.5."""
    if thr is None:
        return tr("Multiclass: each sample goes to its most probable class (the argmax); there is "
                  "no threshold.", "Multiclase: cada muestra va a su clase más probable (el "
                  "argmax); no hay umbral.")
    if requested is not None:
        head = tr("Threshold {t:.2f}: the one you chose.", "Umbral {t:.2f}: el elegido.", t=thr)
    elif ld.is_test:
        head = tr("Threshold {t:.2f}: the one recorded by `eval`.",
                  "Umbral {t:.2f}: el que registró `eval`.", t=thr)
    else:
        head = tr("Threshold {t:.2f}: the validation-optimal one recorded by the run at epoch {e}.",
                  "Umbral {t:.2f}: el óptimo en validación que registró el run en la época {e}.",
                  t=thr, e=ld.epoch)
    if abs(thr - 0.5) < 1e-9:
        return head + tr(" This is also the fixed threshold of the older per-class CSV, so the "
                         "scores match it.", " Es también el umbral fijo del CSV por clase "
                         "antiguo, así que las puntuaciones coinciden.")
    return head + tr(" The older per-class CSV scored at a fixed 0.50: set 0.50 to match it.",
                     " El CSV por clase antiguo puntuaba con un 0.50 fijo: poner 0.50 para que "
                     "coincidan.")


def per_class_view(ld: Loaded, data: str | None, threshold: float | None, written: CsvData | None = None) -> S.PerClassResult:
    """``written``: the CSV of a run whose predictions are of one epoch only, for how each class moved."""
    p, y, used = pick_arrays(ld, data, "full")
    thr = resolve_threshold(ld, threshold)
    prec, rec, f1 = _class_scores(p, y, ld.task, thr)
    support = (np.asarray(y) > 0).sum(axis=0)
    names = class_names(ld)
    rows = [S.ClassRow(name=names[i], support=int(support[i]), precision=_num(prec[i]),
                       recall=_num(rec[i]), f1=_num(f1[i])) for i in range(len(names))]
    out = S.PerClassResult(**header_of(ld, used, len(p)), classes=rows, threshold=thr,
                           threshold_note=_per_class_threshold_note(ld, thr, threshold))
    if written is not None:
        out.trend_epochs, out.trend = csv_trend(written, names)
        out.trend_origin = CSV
    if written is not None or ld.is_test or len(ld.epochs) < 2:
        return out
    # The same three scores at every inspected epoch, each with the threshold that epoch recorded.
    eps, cols = [], []
    for e in ld.epochs:
        arrays = epoch_arrays(ld, e, used)
        if arrays is None:
            continue
        d = cases._epoch(ld.directory, ld.files, e)
        t = thr if threshold is not None or ld.task == "multiclass" else default_threshold(d.threshold)
        eps.append(e)
        cols.append(_class_scores(arrays[0], arrays[1], ld.task, t))
    if len(eps) >= 2:
        out.trend_epochs = eps
        out.trend = [S.ClassTrend(name=names[i], precision=[_num(c[0][i]) for c in cols],
                                  recall=[_num(c[1][i]) for c in cols],
                                  f1=[_num(c[2][i]) for c in cols]) for i in range(len(names))]
    return out
