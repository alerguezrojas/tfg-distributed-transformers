"""Pestaña Errors de los runs que solo tienen los CSV de ``--layers confusion`` (sin monitor)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.api import cases
from src.api import error_schemas as S
from src.api.error_data import (
    CSV,
    TOP_CONFUSIONS,
    VAL,
    BadRequest,
    Unavailable,
    needs_monitor,
    view_labels,
)
from src.api.service import RunStore, _num
from src.i18n import tr
from src.runs.confusion_matrix_parser import (
    parse_confusion_matrix_csv,
    top_confusions_by_lift,
)
from src.runs.perclass_parser import parse_perclass_csv
from src.runs.run_registry import RunInfo
from src.runs.run_select import order_classes
from src.runs.size_limit import too_large_note
from src.views.confusion_reading import is_single_label, matrix_in_order, read_matrix


def _csv_threshold() -> str:
    return tr("Written during training with the trainer's own decision rule: a fixed 0.50 "
              "threshold in multi-label tasks, the argmax otherwise. The CSV does not record it.",
              "Escrito durante el entrenamiento con la regla de decisión del propio trainer: un "
              "umbral fijo de 0.50 en las tareas multietiqueta y el argmax en el resto. El CSV no "
              "lo registra.")


def _needs_csv() -> str:
    return tr("Needs --monitor (the CSVs of --layers confusion only hold the confusion matrix and "
              "the per-class scores).",
              "Se necesita `--monitor` (los CSV de `--layers confusion` solo contienen la matriz "
              "de confusión y las puntuaciones por clase).")


@dataclass
class CsvData:
    """The confusion and per-class CSVs of a run that trained without the prediction monitor."""
    task: str | None
    ordinal: bool
    classes: list[str]
    epochs: list[int]
    epoch: int
    best_epoch: int | None
    cm: pd.DataFrame | None
    pc: pd.DataFrame | None


def csv_paths(run: RunInfo) -> tuple[Path | None, Path | None]:
    """(confusion, per-class) CSV of the run: found next to its log, never named by the request."""
    def ok(p: Path | None) -> Path | None:
        return p if p is not None and Path(p).is_file() and too_large_note(p) is None else None
    return ok(run.confusion_matrix_csv_path), ok(run.perclass_csv_path)


def csv_load(store: RunStore, run: RunInfo, epoch: int | None) -> CsvData:
    cm_path, pc_path = csv_paths(run)
    if cm_path is None and pc_path is None:
        raise Unavailable(tr("This run has no inspection data. ", "Este run no tiene datos de inspección. ")
                          + needs_monitor())
    try:
        cm = parse_confusion_matrix_csv(cm_path) if cm_path else None
        pc = parse_perclass_csv(pc_path) if pc_path else None
    except (OSError, ValueError, KeyError) as exc:
        raise Unavailable(tr("The confusion or per-class CSV cannot be read: {e}",
                             "No se puede leer el CSV de confusión o por clase: {e}", e=exc)) from exc
    epochs = sorted({int(e) for f in (cm, pc) if f is not None for e in f["epoch"].unique()})
    if not epochs:
        raise Unavailable(tr("The CSVs of this run have no epoch yet.",
                             "Los CSV de este run todavía no tienen ninguna época."))
    best = store.summary(run).verdict.best_epoch
    try:
        chosen = cases._choose(epochs, epoch, best)
    except cases.BadEpoch as exc:
        raise BadRequest(str(exc)) from exc
    if cm is not None:
        classes = order_classes(run, sorted(cm["true_class"].unique()))
    else:
        classes = pc[pc["epoch"] == chosen].sort_values("class_idx")["class_name"].astype(str).tolist()
    meta = run.meta
    return CsvData(task=meta.task if meta else None, ordinal=bool(meta.ordinal) if meta else False,
                   classes=classes, epochs=epochs, epoch=chosen,
                   best_epoch=best if best in epochs else None, cm=cm, pc=pc)


def csv_only_epochs(run: RunInfo, directory: Path) -> list[int]:
    """The epochs that only the CSVs tell, for a run whose predictions were read from its weights once
    it had ended: they are of one epoch, and the CSVs written during the training go on counting."""
    after = cases.added_after(directory)
    if after is None or not after[1]:
        return []
    found: set[int] = set()
    for path, parse in zip(csv_paths(run), (parse_confusion_matrix_csv, parse_perclass_csv)):
        try:
            found |= {int(e) for e in parse(path)["epoch"].unique()} if path else set()
        except (OSError, ValueError, KeyError):
            continue
    return sorted(found - set(cases._epoch_files(directory)))


def _csv_note(c: CsvData) -> str:
    return tr("Read from the CSV written during training, epoch {e}: the prediction monitor was "
              "off for this run, so there are no probabilities behind these figures.",
              "Leído del CSV escrito durante el entrenamiento, época {e}: el monitor de "
              "predicciones estaba desactivado en este run, así que estas cifras no tienen "
              "probabilidades detrás.", e=c.epoch)


def _csv_views(c: CsvData, read: list[int]) -> list[S.ErrorView]:
    have = {"confusion": c.cm is not None, "per-class": c.pc is not None}
    return [S.ErrorView(key=k, label=lab, available=have.get(k, False),
                        needs=_needs_csv() if k in have else _only_at(read) if read else needs_monitor())
            for k, lab in view_labels().items()]


def _only_at(read: list[int]) -> str:
    return tr("Only epoch {e} has the predictions of each image.",
              "Solo la época {e} tiene las predicciones de cada imagen.", e=", ".join(map(str, read)))


def csv_overview(store: RunStore, run: RunInfo, sources: list[S.ErrorSource],
                 epoch: int | None, read: Sequence[int] = ()) -> S.ErrorsOverview:
    """``read``: epochs whose predictions were read later from the weights (``csv_only_epochs``)."""
    c = csv_load(store, run, epoch)
    best = store.summary(run).verdict.best_epoch
    epochs = sorted({*c.epochs, *read})
    task = c.task
    if task is None and c.cm is not None:
        single = is_single_label(None, matrix_in_order(c.cm, c.epoch, c.classes))
        task = "multiclass" if single else "multilabel"
    return S.ErrorsOverview(
        available=True, task=task, ordinal=c.ordinal, classes=c.classes, sources=sources,
        source=VAL, epochs=epochs, epoch=c.epoch, best_epoch=best if best in epochs else None,
        views=_csv_views(c, list(read)), origin=CSV)


def csv_confusion(c: CsvData) -> S.ConfusionResult:
    if c.cm is None or c.cm[c.cm["epoch"] == c.epoch].empty:
        raise Unavailable(tr("This run has no confusion CSV at this epoch. ",
                             "Este run no tiene CSV de confusión en esta época. ") + needs_monitor())
    names = c.classes
    matrix = matrix_in_order(c.cm, c.epoch, names)
    single = is_single_label(c.task, matrix)
    reading = detail = None
    top: list[S.TopConfusion] = []
    if single and len(names) >= 2:
        r = read_matrix(names, matrix, None, c.ordinal)
        reading, detail = r.sentence, r.detail
    elif not single and len(names) >= 2:
        top = [S.TopConfusion(true=r.true_class, pred=r.pred_class, value=float(r.value), lift=float(r.lift))
               for r in top_confusions_by_lift(c.cm, c.epoch, k=TOP_CONFUSIONS).itertuples()]
    note = _csv_note(c)
    return S.ConfusionResult(
        source=VAL, epoch=c.epoch, data="csv", n=0, note=note, origin=CSV,
        origin_note=note + tr(" Each row is the share of that class (no counts). ",
                              " Cada fila es la proporción de esa clase (sin recuentos). ")
        + _csv_threshold(),
        kind="single" if single else "multilabel", classes=names, matrix=matrix.tolist(),
        reading=reading, reading_detail=detail, top_confusions=top, clickable=False)


def csv_per_class(c: CsvData) -> S.PerClassResult:
    if c.pc is None or c.pc[c.pc["epoch"] == c.epoch].empty:
        raise Unavailable(tr("This run has no per-class CSV at this epoch. ",
                             "Este run no tiene CSV por clase en esta época. ") + needs_monitor())
    ep = c.pc[c.pc["epoch"] == c.epoch].sort_values("class_idx")
    rows = [S.ClassRow(name=str(r.class_name), precision=_num(r.precision), recall=_num(r.recall),
                       f1=_num(r.f1)) for r in ep.itertuples()]
    note = _csv_note(c)
    out = S.PerClassResult(source=VAL, epoch=c.epoch, data="csv", n=0, note=note, origin=CSV,
                           origin_note=note + " " + _csv_threshold(), classes=rows,
                           threshold=None, threshold_note=_csv_threshold())
    out.trend_epochs, out.trend = csv_trend(c, [r.name for r in rows])
    out.trend_origin = CSV
    return out


def csv_trend(c: CsvData, names: list[str]) -> tuple[list[int], list[S.ClassTrend]]:
    """Epochs and scores of each class along them; nothing with fewer than two epochs or other classes."""
    eps = sorted(int(e) for e in c.pc["epoch"].unique()) if c.pc is not None else []
    if len(eps) < 2 or not set(names) <= set(c.pc["class_name"]):
        return [], []
    out = []
    for name in names:
        sub = c.pc[c.pc["class_name"] == name].set_index("epoch")
        out.append(S.ClassTrend(name=name, **{k: [_num(sub.at[e, k]) if e in sub.index else None for e in eps]
                                              for k in ("precision", "recall", "f1")}))
    return eps, out
