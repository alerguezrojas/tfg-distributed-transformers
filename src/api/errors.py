"""Pestaña Errors de la página Run (``/api/runs/{id}/errors...``): dónde y cómo se equivoca un run.

Todo sale de las funciones puras de ``src/analysis`` y ``src/web/inspector_*`` (las mismas que
usa Streamlit); aquí solo se cargan los datos, se eligen las muestras y se da forma JSON. Las dos
fuentes son la validación (``inspect_<sello>/``, una época cada vez) y la evaluación de test
(``test_preds_<sello>.npz``, de ``eval --save-predictions``).

Seguridad: el id del run, la época y la posición de una muestra nunca forman parte de una ruta.
La carpeta sale del ``RunInfo`` ya descubierto, la época se busca en un diccionario de los
``epoch_NNN.npz`` que existen, y ``pos`` es un índice comprobado contra el tamaño del monitor.
Los ``.npz`` respetan el tope de ``size_limit``. Sin torch ni Streamlit.
"""
from __future__ import annotations

import io
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from PIL import Image
from starlette.responses import Response

from src.analysis.calibration import (
    adaptive_ece, calibration, calibration_curve_stats, per_class_calibration,
)
from src.analysis.clinical import clinical_cutoffs
from src.analysis.confusion import confusion
from src.analysis.curves import per_class_curves
from src.analysis.io import (
    EpochData, MonitorSet, Predictions, load_groups, load_predictions,
)
from src.analysis.subgroups import SUBGROUP_METRICS, subgroup_metrics
from src.analysis.thresholds import threshold_sweep
from src.analysis._common import check_pair, predict
from src.api import cases, error_schemas as S
from src.api.service import RunStore, _num, _version
from src.web.compare_headline import test_preds_path
from src.web.confusion_matrix_parser import parse_confusion_matrix_csv, top_confusions_by_lift
from src.web.confusion_reading import is_single_label, matrix_in_order, read_matrix
from src.web.dataset_view import inspect_dir_of
from src.web.i18n import fmt_int, get_lang, tr
from src.web.inspector_data import prediction_table, resolve_inspect_dir
from src.web.inspector_stats import (
    DEFAULT_SEED, bin_groups, ci_note, class_ci, clinical_report, interpret_citl,
    interpret_slope, macro_ci, subgroup_label,
)
from src.web.perclass_parser import parse_perclass_csv
from src.web.run_registry import RunInfo
from src.web.run_select import order_classes
from src.web.size_limit import too_large_note

router = APIRouter(prefix="/api", tags=["errors"])

VAL, TEST = "val", "test"
MONITOR, CSV = "monitor", "csv"
Source = Literal["val", "test"]
Data = Literal["full", "subset"]

_THUMB_SIDE = 192
_MAX_PAGE = 96
_MAX_TOP = 4
_TOP_CONFUSIONS = 12
_CURVE_POINTS = 400
_ALL_CURVE_CLASSES = 40          # above this many classes the curves go only for the micro average

_THRESHOLD_ORIGIN = {
    "checkpoint": ("chosen on validation during training (stored in the checkpoint)",
                   "elegido en validación durante el entrenamiento (guardado en el checkpoint)"),
    "val": ("tuned on the validation split by `eval`",
            "ajustado por `eval` sobre el split de validación"),
}


def _test_threshold_warning() -> str:
    return tr("The threshold was tuned on the test set itself, so the figures at it are "
              "optimistic (`--threshold-from test`). Use a threshold fixed on validation.",
              "El umbral se ajustó sobre el propio conjunto de test, así que las cifras con él "
              "son optimistas (`--threshold-from test`). Conviene usar un umbral fijado en "
              "validación.")


def needs_monitor() -> str:
    return tr("Needs --monitor.", "Se necesita `--monitor`.")


def needs_val() -> str:
    return tr("Needs --monitor and the validation source.",
              "Se necesita `--monitor` y la fuente de validación.")


def needs_groups() -> str:
    return tr("Needs per-sample groups (groups.npz) next to the monitor data.",
              "Se necesitan grupos por muestra (`groups.npz`) junto a los datos del monitor.")


def _no_inspection() -> str:
    return tr("This run has no inspection data (the prediction monitor was off or its files are "
              "not here). ", "Este run no tiene datos de inspección (el monitor de predicciones "
              "estaba desactivado o sus ficheros no están aquí). ")


class BadRequest(ValueError):
    """The source, epoch or a parameter asked for is not valid (400)."""


class Unavailable(LookupError):
    """The run has no data for what was asked; the answer says why (200 with ``available``)."""


# ── Loading ────────────────────────────────────────────────────────────────────────────────

@dataclass
class Loaded:
    """The data of one source at one epoch: the arrays every view works on."""
    source: str
    task: str
    classes: list[str]
    ordinal: bool
    epochs: list[int]                      # inspected epochs (validation); empty for test
    epoch: int | None
    best_epoch: int | None
    probs: np.ndarray                      # (M, C): the monitored subset, or the test set
    targets: np.ndarray
    loss: np.ndarray | None
    full: tuple[np.ndarray, np.ndarray] | None     # full validation probs and targets
    threshold: float | None
    threshold_source: str | None
    groups: dict[str, np.ndarray] | None
    monitor: MonitorSet | None
    directory: Path | None
    files: dict[int, Path]
    key: tuple

    @property
    def is_test(self) -> bool:
        return self.source == TEST

    @property
    def n_classes(self) -> int:
        return len(self.classes)


class _Memo:
    """Small LRU of computed results (the key carries the version of the files they came from)."""

    def __init__(self, size: int) -> None:
        self._size, self._items = size, OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, make: Callable[[], Any]):
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        value = make()
        with self._lock:
            self._items[key] = value
            while len(self._items) > self._size:
                self._items.popitem(last=False)
        return value


_RESULTS = _Memo(96)
_TEST_FILES = _Memo(2)
_IMAGES = cases._ImageCache(256)


def _as_f32(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float32)


def _monitor_dir(run: RunInfo, state: Any, root: Path) -> Path | None:
    directory = inspect_dir_of(run)
    if directory is None and state is not None:
        directory = resolve_inspect_dir(run.events_path, getattr(state, "monitor_start", None), root)
    return directory if directory is not None and (directory / "monitor_set.npz").is_file() else None


def _read_test(path: Path, root: Path) -> Predictions:
    """The test predictions, read only from inside ``<root>/logs`` and cached by file version."""
    note = too_large_note(path)
    if note:
        raise BadRequest(note)
    resolved, logs = path.resolve(), (root / "logs").resolve()
    if not resolved.is_relative_to(logs):
        raise BadRequest(tr("The test predictions are outside logs/",
                            "Las predicciones de test están fuera de `logs/`"))
    try:
        return _TEST_FILES.get((str(resolved), *_version(resolved)), lambda: load_predictions(resolved))
    except (OSError, ValueError, KeyError) as exc:
        raise BadRequest(tr("The test predictions cannot be read",
                            "No se pueden leer las predicciones de test")) from exc


def _test_loaded(run: RunInfo, root: Path) -> Loaded:
    path = test_preds_path(run)
    if path is None:
        raise Unavailable(tr("This run has no test predictions (run `eval --save-predictions`).",
                             "Este run no tiene predicciones de test (ejecutar `eval --save-predictions`)."))
    pred = _read_test(path, root)
    return Loaded(
        source=TEST, task=pred.task, classes=list(pred.classes), ordinal=bool(pred.ordinal),
        epochs=[], epoch=None, best_epoch=None, probs=_as_f32(pred.probs), targets=pred.targets,
        loss=None, full=None, threshold=float(pred.threshold),
        threshold_source=pred.threshold_source, groups=pred.groups or None, monitor=None,
        directory=None, files={}, key=(str(path.resolve()), *_version(path)))


def _val_loaded(run: RunInfo, state: Any, root: Path, best: int | None, epoch: int | None) -> Loaded:
    directory = _monitor_dir(run, state, root)
    if directory is None:
        raise Unavailable(_no_inspection() + needs_monitor())
    monitor = cases._monitor(directory)
    if monitor is None:
        raise Unavailable(tr("monitor_set.npz is missing, unreadable or too large.",
                             "Falta monitor_set.npz, no se puede leer o es demasiado grande."))
    files = cases._epoch_files(directory)
    if not files:
        raise Unavailable(tr("No epoch has stored predictions yet.",
                             "Todavía ninguna época ha guardado predicciones."))
    epochs = sorted(files)
    chosen = cases._choose(epochs, epoch, best)
    data = cases._epoch(directory, files, chosen)
    full = None
    if data.val_probs is not None and data.val_targets is not None:
        full = (_as_f32(data.val_probs), data.val_targets)
    try:
        note = too_large_note(directory / "groups.npz")
        groups = None if note else load_groups(directory, len(monitor.indices))
    except (OSError, ValueError):
        groups = None
    meta = run.meta
    return Loaded(
        source=VAL, task=monitor.task, classes=list(monitor.classes),
        ordinal=bool(meta.ordinal) if meta else False, epochs=epochs, epoch=chosen,
        best_epoch=best if best in files else None, probs=_as_f32(data.probs),
        targets=monitor.targets, loss=np.asarray(data.loss, dtype=np.float64), full=full,
        threshold=data.threshold, threshold_source=None, groups=groups, monitor=monitor,
        directory=directory, files=files,
        key=(str(directory), chosen, _version(files[chosen]), _version(directory / "monitor_set.npz")))


def load(store: RunStore, run: RunInfo, source: str, epoch: int | None) -> Loaded:
    """The data of ``source`` (and ``epoch``, for validation); ``Unavailable`` or ``BadRequest``."""
    best = store.summary(run).verdict.best_epoch
    try:
        if source == TEST:
            return _test_loaded(run, store.root)
        return _val_loaded(run, store.state(run), store.root, best, epoch)
    except cases.BadEpoch as exc:
        raise BadRequest(str(exc)) from exc


def _epoch_arrays(ld: Loaded, epoch: int, data: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(probs, targets) of another inspected epoch on the same ``data``, or None."""
    assert ld.directory is not None and ld.monitor is not None
    try:
        d: EpochData = cases._epoch(ld.directory, ld.files, epoch)
    except cases.BadEpoch:
        return None
    if data == "full":
        if d.val_probs is None or d.val_targets is None:
            return None
        return _as_f32(d.val_probs), d.val_targets
    return _as_f32(d.probs), ld.monitor.targets


def _threshold_of(epoch_threshold: float | None) -> float:
    return 0.5 if epoch_threshold is None else float(epoch_threshold)


def _default_threshold(recorded: float | None) -> float:
    """What the threshold sliders start at: the recorded one rounded to 0.01 and kept in 0.05-0.95."""
    return float(min(max(round(_threshold_of(recorded), 2), 0.05), 0.95))


def _threshold(ld: Loaded, requested: float | None) -> float | None:
    """The threshold the views use: ``None`` for multiclass (the prediction is the argmax)."""
    if ld.task == "multiclass":
        return None
    if requested is not None:
        return float(requested)
    return _default_threshold(ld.threshold)


def _pick(ld: Loaded, data: str | None, default: str) -> tuple[np.ndarray, np.ndarray, str]:
    """(probs, targets, data used): the full validation set when asked for (or by default) and the
    epoch stored it, else the monitored subset. Test predictions are the only data of that source."""
    if ld.is_test:
        return ld.probs, ld.targets, "test"
    wanted = data or default
    if wanted == "full" and ld.full is not None:
        return ld.full[0], ld.full[1], "full"
    return ld.probs, ld.targets, "subset"


def _names(ld: Loaded) -> list[str]:
    return ld.classes or [tr("class {i}", "clase {i}", i=i) for i in range(ld.targets.shape[1])]


def _what(ld: Loaded, used: str, n: int) -> str:
    """The sentence that says which samples a figure was computed on."""
    count = fmt_int(n)
    if used == "test":
        return tr("Computed on the test set ({n} samples) saved by `eval`.",
                  "Calculado sobre el conjunto de test ({n} muestras) guardado por `eval`.", n=count)
    if used == "full":
        return tr("Computed on the full validation set at epoch {e} ({n} samples).",
                  "Calculado sobre el conjunto de validación completo en la época {e} ({n} muestras).",
                  e=ld.epoch, n=count)
    extra = ""
    if ld.full is None:
        extra = tr(" This epoch did not save the full validation predictions (`monitor.full_val_max`).",
                   " Esta época no guardó las predicciones de la validación completa "
                   "(`monitor.full_val_max`).")
    return tr("Computed on the monitored subset at epoch {e} ({n} samples).{x}",
              "Calculado sobre el subconjunto monitorizado en la época {e} ({n} muestras).{x}",
              e=ld.epoch, n=count, x=extra)


def _header(ld: Loaded, used: str, n: int) -> dict[str, Any]:
    return {"source": ld.source, "epoch": ld.epoch, "data": used, "n": int(n),
            "note": _what(ld, used, n), "origin": TEST if ld.is_test else MONITOR}


def _threshold_text(ld: Loaded, thr: float) -> str:
    if ld.is_test:
        origin = _THRESHOLD_ORIGIN.get(ld.threshold_source or "")
        if origin:
            return tr("Threshold {t:.3f}: the one recorded by `eval`, {o}.",
                      "Umbral {t:.3f}: el que registró `eval`, {o}.", t=thr, o=tr(*origin))
        if ld.threshold_source == "test":
            return tr("Threshold {t:.3f}: the one recorded by `eval`, tuned on the test set itself.",
                      "Umbral {t:.3f}: el que registró `eval`, ajustado sobre el propio conjunto "
                      "de test.", t=thr)
        return tr("Threshold {t:.3f}: the one recorded by `eval` (its origin is not recorded: the "
                  "file predates that key).",
                  "Umbral {t:.3f}: el que registró `eval` (no se guardó su origen: el fichero es "
                  "anterior a esa clave).", t=thr)
    return tr("Threshold {t:.3f}: the validation-optimal one recorded by the run at epoch {e} "
              "(chosen on the full validation set).",
              "Umbral {t:.3f}: el óptimo en validación que registró el run en la época {e} "
              "(elegido sobre el conjunto de validación completo).", t=thr, e=ld.epoch)


def _warning(ld: Loaded) -> str | None:
    return _test_threshold_warning() if ld.is_test and ld.threshold_source == "test" else None


def _interval(v: dict) -> S.Interval:
    return S.Interval(estimate=_num(v.get("estimate")), lo=_num(v.get("lo")), hi=_num(v.get("hi")))


def _floats(a) -> list[float | None]:
    return [_num(v) for v in np.asarray(a, dtype=np.float64).ravel()]


def _cached(ld: Loaded, name: str, *params: Any, make: Callable[[], Any]):
    return _RESULTS.get((name, get_lang(), ld.key, *params), make)


# ── Overview ───────────────────────────────────────────────────────────────────────────────

def _view_labels() -> dict[str, str]:
    return {"confusion": tr("Confusion", "Confusión"), "per-class": tr("Per class", "Por clase"),
            "curves": tr("ROC and PR", "ROC y PR"), "calibration": tr("Calibration", "Calibración"),
            "operating": tr("Operating point", "Punto de operación"),
            "subgroups": tr("Subgroups", "Subgrupos"),
            "misclassified": tr("Misclassified", "Mal clasificadas"),
            "samples": tr("Samples", "Muestras")}


def _views(ld: Loaded | None, has_groups: bool, source: str) -> list[S.ErrorView]:
    ok = ld is not None
    val = ok and source == VAL
    labels = _view_labels()
    spec = [
        ("confusion", ok, needs_monitor()), ("per-class", ok, needs_monitor()),
        ("curves", ok, needs_monitor()), ("calibration", ok, needs_monitor()),
        ("operating", ok, needs_monitor()), ("subgroups", ok and has_groups, needs_groups()),
        ("misclassified", val, needs_val()), ("samples", val, needs_val()),
    ]
    return [S.ErrorView(key=k, label=labels[k], available=bool(a), needs=n) for k, a, n in spec]


def overview(store: RunStore, run: RunInfo, source: str | None, epoch: int | None) -> S.ErrorsOverview:
    root = store.root
    state = store.state(run)
    directory = _monitor_dir(run, state, root)
    has_monitor = directory is not None and bool(cases._epoch_files(directory))
    has_csv = _csv_paths(run) != (None, None)
    has_val = has_monitor or has_csv
    test_path = test_preds_path(run)
    has_test = test_path is not None
    sources = [
        S.ErrorSource(key=VAL, label=tr("Validation", "Validación"), available=has_val,
                      detail=(tr("The prediction monitor, one epoch at a time.",
                                 "El monitor de predicciones, época a época.") if has_monitor else
                              tr("The confusion and per-class CSVs written during training.",
                                 "Los CSV de confusión y por clase escritos durante el entrenamiento.")
                              if has_csv else None)),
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
        return _csv_overview(store, run, sources, epoch)
    ld = load(store, run, chosen, epoch if chosen == VAL else None)
    thr = None if ld.task == "multiclass" or ld.threshold is None else float(ld.threshold)
    return S.ErrorsOverview(
        available=True, task=ld.task, ordinal=ld.ordinal, classes=_names(ld), sources=sources,
        source=chosen, epochs=ld.epochs, epoch=ld.epoch, best_epoch=ld.best_epoch,
        n_monitored=None if ld.is_test else int(ld.probs.shape[0]),
        n_full=None if ld.full is None else int(ld.full[0].shape[0]),
        n_test=int(ld.probs.shape[0]) if ld.is_test else None,
        threshold=thr, threshold_note=None if thr is None else _threshold_text(ld, thr),
        threshold_warning=_warning(ld),
        has_thumbs=bool(ld.monitor is not None and ld.monitor.thumbs is not None),
        groups=list(ld.groups or {}), views=_views(ld, bool(ld.groups), chosen))


# ── Runs with only the CSVs (--layers confusion, no monitor) ───────────────────────────────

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


def _csv_paths(run: RunInfo) -> tuple[Path | None, Path | None]:
    """(confusion, per-class) CSV of the run: found next to its log, never named by the request."""
    def ok(p: Path | None) -> Path | None:
        return p if p is not None and Path(p).is_file() and too_large_note(p) is None else None
    return ok(run.confusion_matrix_csv_path), ok(run.perclass_csv_path)


def csv_load(store: RunStore, run: RunInfo, epoch: int | None) -> CsvData:
    cm_path, pc_path = _csv_paths(run)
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


def _csv_note(c: CsvData) -> str:
    return tr("Read from the CSV written during training, epoch {e}: the prediction monitor was "
              "off for this run, so there are no probabilities behind these figures.",
              "Leído del CSV escrito durante el entrenamiento, época {e}: el monitor de "
              "predicciones estaba desactivado en este run, así que estas cifras no tienen "
              "probabilidades detrás.", e=c.epoch)


def _csv_views(c: CsvData) -> list[S.ErrorView]:
    have = {"confusion": c.cm is not None, "per-class": c.pc is not None}
    return [S.ErrorView(key=k, label=lab, available=have.get(k, False),
                        needs=_needs_csv() if k in have else needs_monitor())
            for k, lab in _view_labels().items()]


def _csv_overview(store: RunStore, run: RunInfo, sources: list[S.ErrorSource],
                  epoch: int | None) -> S.ErrorsOverview:
    c = csv_load(store, run, epoch)
    task = c.task
    if task is None and c.cm is not None:
        single = is_single_label(None, matrix_in_order(c.cm, c.epoch, c.classes))
        task = "multiclass" if single else "multilabel"
    return S.ErrorsOverview(
        available=True, task=task, ordinal=c.ordinal, classes=c.classes, sources=sources,
        source=VAL, epochs=c.epochs, epoch=c.epoch, best_epoch=c.best_epoch,
        views=_csv_views(c), origin=CSV)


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
               for r in top_confusions_by_lift(c.cm, c.epoch, k=_TOP_CONFUSIONS).itertuples()]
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
    eps = sorted(int(e) for e in c.pc["epoch"].unique())
    if len(eps) >= 2:
        out.trend_epochs = eps
        for r in rows:
            sub = c.pc[c.pc["class_name"] == r.name].set_index("epoch")
            col = {k: [_num(sub.at[e, k]) if e in sub.index else None for e in eps]
                   for k in ("precision", "recall", "f1")}
            out.trend.append(S.ClassTrend(name=r.name, **col))
    return out

# ── Confusion ──────────────────────────────────────────────────────────────────────────────

def confusion_view(ld: Loaded, data: str | None, threshold: float | None) -> S.ConfusionResult:
    p, y, used = _pick(ld, data, "subset")
    thr = _threshold(ld, threshold)
    conf = confusion(p, y, ld.task, 0.5 if thr is None else thr)
    names = _names(ld)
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
               for r in top_confusions_by_lift(frame, 0, k=_TOP_CONFUSIONS).itertuples()]
    return S.ConfusionResult(
        **_header(ld, used, len(p)), kind=kind, classes=labels, matrix=matrix, threshold=thr,
        per_class=[S.ClassCounts(name=names[i], tp=c["tp"], fp=c["fp"], fn=c["fn"], tn=c["tn"])
                   for i, c in enumerate(counts)],
        reading=reading, reading_detail=detail, top_confusions=top,
        clickable=ld.source == VAL and used == "subset")


# ── Samples ────────────────────────────────────────────────────────────────────────────────

SORTS = {"position": ("pos", True), "loss_desc": ("loss", False), "loss_asc": ("loss", True),
         "confidence_desc": ("confidence", False), "confidence_asc": ("confidence", True)}
Sort = Literal["position", "loss_desc", "loss_asc", "confidence_desc", "confidence_asc"]
Outcome = Literal["all", "correct", "wrong"]
Flip = Literal["all", "changed", "to_wrong", "to_right"]
Kind = Literal["tp", "fp", "fn"]


def _need_val(ld: Loaded) -> None:
    if ld.is_test or ld.monitor is None:
        raise BadRequest(tr("The samples need the validation source (the monitor); the test "
                            "predictions keep no images.",
                            "Las muestras necesitan la fuente de validación (el monitor); las "
                            "predicciones de test no guardan imágenes."))


def _epoch_table(ld: Loaded, thr: float | None) -> tuple[pd.DataFrame, int | None, float]:
    """Prediction table of the epoch with the flips against the previous inspected one."""
    use = _threshold_of(thr if thr is not None else ld.threshold)
    earlier = [e for e in ld.epochs if ld.epoch is not None and e < ld.epoch]
    prev_probs = None
    prev_epoch = earlier[-1] if earlier else None
    if prev_epoch is not None:
        arrays = _epoch_arrays(ld, prev_epoch, "subset")
        prev_probs = None if arrays is None else arrays[0]
        if arrays is None:
            prev_epoch = None
    table = prediction_table(ld.probs, ld.targets, ld.loss, ld.task, _names(ld), use, prev_probs)
    return table, prev_epoch, use


def _cell_mask(ld: Loaded, thr: float, true_class: int | None, pred_class: int | None) -> np.ndarray:
    p, y = check_pair(ld.probs, ld.targets)
    pred = predict(p, ld.task, thr)
    mask = np.ones(len(p), dtype=bool)
    if ld.task == "binary":
        if true_class is not None:
            mask &= y[:, 0] == bool(true_class)
        if pred_class is not None:
            mask &= pred[:, 0] == bool(pred_class)
        return mask
    if true_class is not None:
        mask &= y[:, true_class]
    if pred_class is not None:
        mask &= pred[:, pred_class]
    return mask


def _kind_mask(ld: Loaded, thr: float, cls: int, kind: str) -> np.ndarray:
    p, y = check_pair(ld.probs, ld.targets)
    pred = predict(p, ld.task, thr)
    t, q = y[:, cls], pred[:, cls]
    return {"tp": t & q, "fp": ~t & q, "fn": t & ~q}[kind]


def _row(ld: Loaded, table: pd.DataFrame, pos: int, names: list[str]) -> S.SampleRow:
    r = table.loc[pos]
    p = ld.probs[pos].astype(np.float64)
    order = np.argsort(-p, kind="stable")[:_MAX_TOP]
    loss = _num(r["loss"])
    return S.SampleRow(
        pos=int(pos), true=str(r["true"]), pred=str(r["pred"]), confidence=float(r["confidence"]),
        correct=bool(r["correct"]), loss=loss, flip=str(r["flip"]),
        top=[S.ClassProb(index=int(i), name=names[i] if i < len(names) else str(i), prob=float(p[i]))
             for i in order])


def _class_index(ld: Loaded, value: int | None, what: str) -> int | None:
    if value is None:
        return None
    limit = 2 if ld.task == "binary" and what != "cls" else ld.n_classes or ld.targets.shape[1]
    if not 0 <= value < limit:
        raise BadRequest(tr("{w} must be between 0 and {n}", "{w} debe estar entre 0 y {n}",
                            w=what, n=limit - 1))
    return value


def samples_page(ld: Loaded, *, threshold: float | None, true_class: int | None,
                 pred_class: int | None, cls: int | None, kind: str | None, outcome: str,
                 flip: str, sort: str, offset: int, limit: int) -> S.SamplePage:
    _need_val(ld)
    table, prev_epoch, thr = _epoch_table(ld, threshold)
    mask = np.ones(len(table), dtype=bool)
    true_class, pred_class = _class_index(ld, true_class, "true"), _class_index(ld, pred_class, "pred")
    if true_class is not None or pred_class is not None:
        mask &= _cell_mask(ld, thr, true_class, pred_class)
    if cls is not None and kind is not None:
        mask &= _kind_mask(ld, thr, _class_index(ld, cls, "cls") or 0, kind)
    if outcome == "correct":
        mask &= table["correct"].to_numpy()
    elif outcome == "wrong":
        mask &= ~table["correct"].to_numpy()
    if prev_epoch is not None and flip != "all":
        f = table["flip"]
        mask &= (f != "").to_numpy() if flip == "changed" else (f == flip).to_numpy()
    column, ascending = SORTS[sort]
    shown = table[mask].sort_values(column, ascending=ascending, kind="stable")
    names = _names(ld)
    page = shown.iloc[offset:offset + limit]
    return S.SamplePage(
        **_header(ld, "subset", len(table)), total=int(len(shown)), offset=offset,
        rows=[_row(ld, table, int(pos), names) for pos in page["pos"]],
        threshold=None if ld.task == "multiclass" else thr,
        has_thumbs=ld.monitor is not None and ld.monitor.thumbs is not None,
        previous_epoch=prev_epoch, n_right=int(table["correct"].sum()), n_samples=int(len(table)))


def sample_detail(ld: Loaded, pos: int, threshold: float | None) -> S.SampleDetail:
    _need_val(ld)
    assert ld.monitor is not None and ld.directory is not None
    if not 0 <= pos < len(ld.probs):
        raise cases.NotFound(tr("Sample {p} is not in the monitor set (0-{n})",
                                "La muestra {p} no está en el conjunto del monitor (0-{n})",
                                p=pos, n=len(ld.probs) - 1))
    table, _, _ = _epoch_table(ld, threshold)
    names = _names(ld)
    # Probability of every class at every inspected epoch up to this one.
    epochs, series = [], []
    for e in ld.epochs:
        if ld.epoch is not None and e > ld.epoch:
            break
        arrays = _epoch_arrays(ld, e, "subset")
        if arrays is not None:
            epochs.append(e)
            series.append(arrays[0][pos].astype(np.float64))
    row = _row(ld, table, pos, names)
    truth = set(table.loc[pos, "true_idx"])
    last = set(np.argsort(-series[-1], kind="stable")[:5].tolist()) if series else set()
    lines = [S.TrajectoryLine(index=int(c), name=names[c] if c < len(names) else str(c),
                              is_true=c in truth, probs=[_num(s[c]) for s in series])
             for c in sorted(truth | last)]
    panel = ld.monitor.panel
    k = None if panel is None else next((i for i, v in enumerate(np.asarray(panel)) if int(v) == pos), None)
    data = cases._epoch(ld.directory, ld.files, ld.epoch) if ld.epoch is not None else None
    cam_class = None
    has_cam = bool(k is not None and data is not None and data.cam is not None and k < len(data.cam))
    if has_cam and data is not None and data.cam_class is not None:
        ci = int(data.cam_class[k])
        cam_class = names[ci] if 0 <= ci < len(names) else None
    return S.SampleDetail(**_header(ld, "subset", len(ld.probs)), row=row, has_cam=has_cam,
                          cam_class=cam_class, epochs=epochs, lines=lines)


def sample_image(ld: Loaded, pos: int, layer: str, size: int) -> bytes:
    """JPEG of a monitored sample: its thumbnail enlarged, or with the Grad-CAM map of the epoch."""
    _need_val(ld)
    assert ld.monitor is not None and ld.directory is not None
    thumbs = ld.monitor.thumbs
    if thumbs is None:
        raise cases.NotFound(tr("This run stored no thumbnails", "Este run no guardó miniaturas"))
    if not 0 <= pos < len(thumbs):
        raise cases.NotFound(tr("Sample {p} is not in the monitor set (0-{n})",
                                "La muestra {p} no está en el conjunto del monitor (0-{n})",
                                p=pos, n=len(thumbs) - 1))
    if layer not in ("tissue", "cam"):
        raise BadRequest(tr("layer must be 'tissue' or 'cam'", "`layer` debe ser 'tissue' o 'cam'"))

    def make() -> bytes:
        tissue = np.asarray(Image.fromarray(np.asarray(thumbs[pos]).astype(np.uint8)).resize(
            (size, size), Image.Resampling.BILINEAR))
        if layer == "cam":
            panel = ld.monitor.panel
            k = None if panel is None else next((i for i, v in enumerate(np.asarray(panel)) if int(v) == pos), None)
            data = cases._epoch(ld.directory, ld.files, ld.epoch)
            if k is None or data.cam is None or k >= len(data.cam):
                raise cases.NotFound(tr("Sample {p} has no Grad-CAM map at epoch {e}",
                                        "La muestra {p} no tiene mapa de Grad-CAM en la época {e}",
                                        p=pos, e=ld.epoch))
            tissue = cases.overlay(tissue, data.cam[k])
        buf = io.BytesIO()
        Image.fromarray(tissue).save(buf, format="JPEG", quality=cases.JPEG_QUALITY)
        return buf.getvalue()

    return _IMAGES.get(("sample", *ld.key, pos, layer, size), make)


# ── Per class ──────────────────────────────────────────────────────────────────────────────

def _class_scores(p: np.ndarray, y: np.ndarray, task: str, thr: float | None):
    grid = None if task == "multiclass" else [0.5 if thr is None else thr]
    per = threshold_sweep(p, y, task, grid=grid)["per_class"]
    return per["precision"][0], per["recall"][0], per["f1"][0]


def _per_class_threshold_note(ld: Loaded, thr: float | None, requested: float | None) -> str:
    """Which decision rule the per-class scores use. The CSV of `--layers confusion` (and the
    Streamlit tab that reads it) scored multi-label classes at a fixed 0.5."""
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


def per_class_view(ld: Loaded, data: str | None, threshold: float | None) -> S.PerClassResult:
    p, y, used = _pick(ld, data, "full")
    thr = _threshold(ld, threshold)
    prec, rec, f1 = _class_scores(p, y, ld.task, thr)
    support = (np.asarray(y) > 0).sum(axis=0)
    names = _names(ld)
    rows = [S.ClassRow(name=names[i], support=int(support[i]), precision=_num(prec[i]),
                       recall=_num(rec[i]), f1=_num(f1[i])) for i in range(len(names))]
    out = S.PerClassResult(**_header(ld, used, len(p)), classes=rows, threshold=thr,
                           threshold_note=_per_class_threshold_note(ld, thr, threshold))
    if ld.is_test or len(ld.epochs) < 2:
        return out
    # The same three scores at every inspected epoch, each with the threshold that epoch recorded.
    eps, cols = [], []
    for e in ld.epochs:
        arrays = _epoch_arrays(ld, e, used)
        if arrays is None:
            continue
        d = cases._epoch(ld.directory, ld.files, e)
        t = thr if threshold is not None or ld.task == "multiclass" else _default_threshold(d.threshold)
        eps.append(e)
        cols.append(_class_scores(arrays[0], arrays[1], ld.task, t))
    if len(eps) >= 2:
        out.trend_epochs = eps
        out.trend = [S.ClassTrend(name=names[i], precision=[_num(c[0][i]) for c in cols],
                                  recall=[_num(c[1][i]) for c in cols],
                                  f1=[_num(c[2][i]) for c in cols]) for i in range(len(names))]
    return out


# ── ROC and PR ─────────────────────────────────────────────────────────────────────────────

N_BOOT_CHOICES = (0, 200, 1000, 2000)


def _check_boot(n_boot: int) -> int:
    if n_boot not in N_BOOT_CHOICES:
        raise BadRequest(tr("n_boot must be one of {c}", "`n_boot` debe ser uno de {c}", c=list(N_BOOT_CHOICES)))
    return n_boot


def _curve(x, y, score) -> S.Curve:
    return S.Curve(x=_floats(x), y=_floats(y), score=_num(score))


def _curves_of(entry: dict, name: str) -> S.ClassCurves:
    roc, pr = entry["roc"], entry["pr"]
    return S.ClassCurves(name=name, roc=_curve(roc["fpr"], roc["tpr"], roc["auc"]),
                         pr=_curve(pr["recall"], pr["precision"], pr["ap"]))


def _macro(p, y, task: str) -> dict:
    return per_class_curves(p, y, max_points=2)["macro"]


def curves_view(ld: Loaded, data: str | None, threshold: float | None, n_boot: int,
                per_class_ci: bool) -> S.CurvesResult:
    n_boot = _check_boot(n_boot)
    p, y, used = _pick(ld, data, "full")
    curves = _cached(ld, "curves", used, make=lambda: per_class_curves(p, y, max_points=_CURVE_POINTS))
    names = _names(ld)
    sweep = _cached(ld, "sweep", used, make=lambda: threshold_sweep(p, y, ld.task))
    thr = _threshold(ld, threshold)
    if thr is not None and threshold is None and ld.threshold is None:
        thr = float(sweep["best"]["threshold"])           # nothing recorded: the best F1
    res = S.CurvesResult(
        **_header(ld, used, len(p)), task=ld.task,
        macro_auc=_num(curves["macro"]["auc"]), micro_auc=_num(curves["micro"]["roc"]["auc"]),
        macro_ap=_num(curves["macro"]["ap"]), micro_ap=_num(curves["micro"]["pr"]["ap"]),
        micro=_curves_of(curves["micro"], "micro"), threshold=thr)
    if len(names) <= _ALL_CURVE_CLASSES:
        res.classes = [_curves_of(c, names[i]) for i, c in enumerate(curves["classes"])]
    if ld.task != "multiclass":
        sw = sweep
        res.sweep = S.Sweep(
            thresholds=_floats(sw["thresholds"]), f1=_floats(sw["f1"]),
            precision=_floats(sw["precision"]), sensitivity=_floats(sw["sensitivity"]),
            specificity=_floats(sw["specificity"]), best_threshold=float(sw["best"]["threshold"]),
            best_f1=float(sw["best"]["f1"]))
        if ld.threshold is not None:
            res.threshold_note = _threshold_text(ld, float(ld.threshold))
            res.threshold_warning = _warning(ld)
    use = 0.5 if thr is None else thr
    cis = None
    if n_boot:
        macro = _cached(ld, "macro_ci", used, use, n_boot,
                        make=lambda: macro_ci(p, y, ld.task, use, n_boot, DEFAULT_SEED))
        res.intervals = S.Intervals(n_boot=n_boot, seed=DEFAULT_SEED, note=ci_note(n_boot),
                                    metrics={k: _interval(v) for k, v in macro.items()})
        if per_class_ci:
            cis = _cached(ld, "class_ci", used, use, n_boot,
                          make=lambda: class_ci(p, y, ld.task, use, n_boot, DEFAULT_SEED))
    grid = None if thr is None else [thr]
    at = threshold_sweep(p, y, ld.task, grid=grid)["per_class"]
    support = (np.asarray(y) > 0).sum(axis=0)
    res.table = [
        S.ClassMetrics(
            name=names[i], support=int(support[i]), auc=_num(curves["auc"][i]), ap=_num(curves["ap"][i]),
            f1=_num(at["f1"][0][i]), sensitivity=_num(at["sensitivity"][0][i]),
            specificity=_num(at["specificity"][0][i]), precision=_num(at["precision"][0][i]),
            ci=None if cis is None else {k: _interval(v) for k, v in cis[i].items()})
        for i in range(len(names))]
    res.evolution = _evolution(ld, used, lambda a, b: _macro(a, b, ld.task), {
        "Macro AUC": lambda m: m["auc"], "Macro AP": lambda m: m["ap"]})
    return res


def _evolution(ld: Loaded, used: str, compute: Callable, series: dict[str, Callable]
               ) -> S.Evolution | None:
    """A summary at each inspected epoch up to the chosen one (validation only; one evaluation
    has nothing to follow). ``None`` with fewer than two epochs."""
    if ld.is_test or ld.epoch is None:
        return None
    eps: list[int] = []
    results = []
    for e in ld.epochs:
        if e > ld.epoch:
            break
        arrays = _epoch_arrays(ld, e, used)
        if arrays is None:
            continue
        eps.append(e)
        key = ("evolution", ld.directory, e, used, _version(ld.files[e]))
        results.append(_RESULTS.get(key + (compute.__qualname__,), lambda a=arrays: compute(*a)))
    if len(eps) < 2:
        return None
    return S.Evolution(epochs=eps, series={k: [_num(f(r)) for r in results] for k, f in series.items()})


# ── Calibration ────────────────────────────────────────────────────────────────────────────

def calibration_view(ld: Loaded, data: str | None, bins: int) -> S.CalibrationResult:
    p, y, used = _pick(ld, data, "full")
    names = _names(ld)
    cal = calibration(p, y, ld.task, bins)
    stats = _cached(ld, "slope", used, make=lambda: calibration_curve_stats(p, y, ld.task))
    extra = _cached(ld, "calextra", used, bins, make=lambda: {
        "adaptive": adaptive_ece(p, y, ld.task, bins),
        "ace": adaptive_ece(p, y, ld.task, bins, classwise=True),
        "per_class": per_class_calibration(p, y, ld.task, bins)})
    level, text = interpret_slope(stats["slope"], stats["slope_se"])
    pc = extra["per_class"]
    fits = stats["per_class"]
    ace = extra["ace"]["per_class"]
    basis = (tr("Top label: each sample is one prediction, with the highest probability as its "
                "confidence.", "Etiqueta principal: cada muestra es una predicción, con la "
                "probabilidad más alta como confianza.") if ld.task == "multiclass" else
             tr("Every (sample, class) is a yes/no prediction (positive when p is at least 0.5) "
                "with confidence max(p, 1-p), so the bins below 0.5 stay empty.",
                "Cada par (muestra, clase) es una predicción de sí o no (positiva cuando p es al "
                "menos 0.5) con confianza max(p, 1-p), así que los intervalos por debajo de 0.5 "
                "quedan vacíos."))
    res = S.CalibrationResult(
        **_header(ld, used, len(p)), task=ld.task, n_bins=bins,
        bins=[S.CalBin(lower=b["lower"], upper=b["upper"], count=b["count"],
                       confidence=_num(b["confidence"]), accuracy=_num(b["accuracy"]))
              for b in cal["bins"]],
        ece=_num(cal["ece"]), mce=_num(cal["mce"]), brier=_num(cal["brier"]),
        slope=_num(stats["slope"]), slope_se=_num(stats["slope_se"]),
        intercept=_num(stats["intercept_citl"]), adaptive_ece=_num(extra["adaptive"]["ece"]),
        classwise_ece=_num(pc["sce"]), level=level, reading=f"{text} {interpret_citl(stats['intercept_citl'])}",
        basis=basis,
        classes=[S.CalClass(name=names[i], positives=int(pc["n_pos"][i]), ece=_num(pc["ece"][i]),
                            mce=_num(pc["mce"][i]), brier=_num(pc["brier"][i]),
                            ace=_num(ace[i]) if i < len(ace) else None,
                            slope=_num(fits[i]["slope"]), intercept=_num(fits[i]["intercept_citl"]))
                 for i in range(len(names))])

    def at_epoch(a, b):
        c = calibration(a, b, ld.task, bins)
        return {"ECE": c["ece"], "MCE": c["mce"], "Brier": c["brier"],
                "Slope": calibration_curve_stats(a, b, ld.task)["slope"]}

    ev = _evolution_dict(ld, used, bins, at_epoch)
    res.evolution = ev
    return res


def _evolution_dict(ld: Loaded, used: str, bins: int, compute: Callable) -> S.Evolution | None:
    if ld.is_test or ld.epoch is None:
        return None
    eps, rows = [], []
    for e in ld.epochs:
        if e > ld.epoch:
            break
        arrays = _epoch_arrays(ld, e, used)
        if arrays is None:
            continue
        eps.append(e)
        rows.append(_RESULTS.get(("calepoch", str(ld.directory), e, used, bins, _version(ld.files[e])),
                                 lambda a=arrays: compute(*a)))
    if len(eps) < 2:
        return None
    return S.Evolution(epochs=eps, series={k: [_num(r[k]) for r in rows] for k in rows[0]})


# ── Operating point ────────────────────────────────────────────────────────────────────────

CRITERIA = ("fixed", "validation", "sensitivity", "youden")
Criterion = Literal["fixed", "validation", "sensitivity", "youden"]
SENS_TARGETS = (0.80, 0.90, 0.95, 0.99)
_METRICS = ("sensitivity", "specificity", "ppv", "npv", "f1", "accuracy")


def operating_view(ld: Loaded, data: str | None, cls: int, criterion: str, threshold: float | None,
                   target: float, prevalence: float | None, n_boot: int) -> S.OperatingResult:
    n_boot = _check_boot(n_boot)
    p, y, used = _pick(ld, data, "full")
    names = _names(ld)
    if not 0 <= cls < len(names):
        raise BadRequest(tr("cls must be between 0 and {n}", "`cls` debe estar entre 0 y {n}", n=len(names) - 1))
    recorded = ld.threshold is not None and ld.task != "multiclass"
    criteria = [c for c in CRITERIA if c != "validation" or recorded]
    if criterion not in criteria:
        raise BadRequest(tr("criterion must be one of {c}", "`criterion` debe ser uno de {c}", c=criteria))
    thr = 0.5 if threshold is None else threshold
    if criterion == "validation":
        thr = float(ld.threshold)
    base = S.OperatingResult(**_header(ld, used, len(p)), classes=names, cls=cls, criteria=criteria,
                             criterion=criterion, sens_target=target)
    if ld.ordinal and len(names) > 1:
        base.cutoffs = [S.Cutoff(label=c["label"], n_pos=c["n_pos"], n_neg=c["n_neg"],
                                 sensitivity=_num(c["sensitivity"]), specificity=_num(c["specificity"]),
                                 ppv=_num(c["ppv"]), npv=_num(c["npv"]), auc=_num(c["auc"]))
                        for c in clinical_cutoffs(p, y, names)]
    r = _cached(ld, "clinical", used, cls, criterion, round(thr, 6), target, prevalence, n_boot,
                make=lambda: clinical_report(p, y, cls, criterion, thr, target, prevalence, n_boot,
                                             DEFAULT_SEED))
    if not r["ok"]:
        base.available = False
        base.reason = r["reason"]
        return base
    if criterion == "validation":
        base.threshold_note = _threshold_text(ld, thr)
        base.threshold_warning = _warning(ld)
    base.threshold = float(r["threshold"])
    base.counts = r["counts"]
    base.metrics = {m: _interval(r["metrics"][m]) for m in _METRICS}
    base.prevalence_observed, base.prevalence_used = r["prevalence"]["observed"], r["prevalence"]["used"]
    base.n_boot = r["n_boot"]
    base.interval_note = ci_note(r["n_boot"], seed=r["seed"]) if r["n_boot"] else None
    base.roc_x, base.roc_y, base.auc = _floats(r["roc"]["fpr"]), _floats(r["roc"]["tpr"]), _num(r["roc"]["auc"])
    base.point = [float(r["point"][0]), float(r["point"][1])]
    return base


# ── Subgroups ──────────────────────────────────────────────────────────────────────────────

def _group_row(e: dict) -> S.GroupRow:
    return S.GroupRow(group=tr("All samples", "Todas las muestras") if e["group"] is None else str(e["group"]), n=e["n"],
                      small=bool(e["small"]), metrics={m: _num(e["metrics"][m]) for m in SUBGROUP_METRICS},
                      ci=None if not e["ci"] else {m: [_num(e["ci"][m][0]), _num(e["ci"][m][1])]
                                                   for m in SUBGROUP_METRICS})


def subgroups_view(ld: Loaded, variable: str | None, bins: int, threshold: float | None,
                   min_size: int, n_boot: int) -> S.SubgroupResult:
    if n_boot not in (0, 200, 1000):
        raise BadRequest(tr("n_boot must be 0, 200 or 1000", "`n_boot` debe ser 0, 200 o 1000"))
    if not ld.groups:
        raise Unavailable(tr("This run has no group metadata. ", "Este run no tiene metadatos de grupo. ")
                          + needs_groups())
    variables = list(ld.groups)
    chosen = variables[0] if variable is None else variable
    if chosen not in ld.groups:
        raise BadRequest(tr("variable must be one of {v}", "`variable` debe ser una de {v}", v=variables))
    labels = bin_groups(ld.groups[chosen], bins)
    thr = _threshold(ld, threshold)
    use = 0.5 if thr is None else thr
    res = _cached(ld, "subgroups", chosen, bins, round(use, 6), min_size, n_boot,
                  make=lambda: subgroup_metrics(ld.probs, ld.targets, ld.task, labels, use,
                                                min_size, n_boot, seed=DEFAULT_SEED))
    gaps = [S.GroupGap(metric=subgroup_label(m), gap=_num(g["gap"]),
                       high_group=None if g["max_group"] is None else str(g["max_group"]),
                       high=_num(g["max"]),
                       low_group=None if g["min_group"] is None else str(g["min_group"]),
                       low=_num(g["min"])) for m, g in res["gap"].items()]
    where = (tr("the test set", "el conjunto de test") if ld.is_test
             else tr("the monitored subset", "el subconjunto monitorizado"))
    n = res["overall"]["n"]
    return S.SubgroupResult(
        **{**_header(ld, "test" if ld.is_test else "subset", n),
           "note": tr("Computed on {w} ({n} samples, the ones the groups are aligned with), so "
                      "small groups are noisy.",
                      "Calculado sobre {w} ({n} muestras, las que tienen grupos alineados), así "
                      "que los grupos pequeños son ruidosos.", w=where, n=fmt_int(n))},
        variables=variables, variable=chosen, threshold=thr, min_size=min_size, n_boot=n_boot,
        interval_note=ci_note(n_boot) if n_boot else None, overall=_group_row(res["overall"]),
        groups=[_group_row(e) for e in res["groups"]], gaps=gaps)


# ── Routes ─────────────────────────────────────────────────────────────────────────────────

def get_store(request: Request) -> RunStore:
    return request.app.state.store


def _run_or_404(store: RunStore, run_id: str) -> RunInfo:
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return run


def _guard(store: RunStore, run_id: str, source: str, epoch: int | None,
           empty: Callable[[str], Any], build: Callable[[Loaded], Any],
           csv: Callable[[CsvData], Any] | None = None):
    """Load the data and build a view; ``empty(reason)`` answers when the run has none. ``csv``
    is the fallback of a validation view for a run with the CSVs of `--layers confusion` but
    without the prediction monitor."""
    run = _run_or_404(store, run_id)
    try:
        try:
            return build(load(store, run, source, epoch))
        except Unavailable:
            if csv is None or source != VAL:
                raise
            return csv(csv_load(store, run, epoch))
    except Unavailable as exc:
        return empty(str(exc))
    except BadRequest as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cases.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _none(model):
    return lambda reason: model(available=False, reason=reason)


EPOCH = Query(default=None, ge=0, description="Inspected epoch (validation); default the best")
THRESHOLD = Query(default=None, gt=0.0, lt=1.0)


@router.get("/runs/{run_id}/errors", response_model=S.ErrorsOverview,
            summary="Errors tab: sources, epochs and the views with data")
def get_errors(run_id: str, source: Source | None = None, epoch: int | None = EPOCH,
               store: RunStore = Depends(get_store)) -> S.ErrorsOverview:
    """What the tab can show: the sources (validation monitor, test predictions), the inspected
    epochs (default: the best), the task and classes and which of the eight views have data."""
    run = _run_or_404(store, run_id)
    try:
        return overview(store, run, source, epoch)
    except BadRequest as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Unavailable as exc:
        return S.ErrorsOverview(available=False, reason=str(exc))


@router.get("/runs/{run_id}/errors/confusion", response_model=S.ConfusionResult,
            summary="Confusion matrix of a source and epoch")
def get_confusion(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
                  data: Data | None = None, threshold: float | None = THRESHOLD,
                  store: RunStore = Depends(get_store)) -> S.ConfusionResult:
    """Counts of true class (rows) against predicted class (columns). Multi-label tasks give the
    co-activation matrix (cell i, j: samples labelled i and predicted j) and the pairs ranked by
    lift. ``data=subset`` (default) is the monitored set whose samples a cell can list."""
    return _guard(store, run_id, source, epoch, _none(S.ConfusionResult),
                  lambda ld: confusion_view(ld, data, threshold), csv=csv_confusion)


@router.get("/runs/{run_id}/errors/samples", response_model=S.SamplePage,
            summary="Monitored samples with their prediction (filters, cells, worst errors)")
def get_samples(run_id: str, epoch: int | None = EPOCH, threshold: float | None = THRESHOLD,
                true: int | None = Query(default=None, ge=0), pred: int | None = Query(default=None, ge=0),
                cls: int | None = Query(default=None, ge=0), kind: Kind | None = None,
                outcome: Outcome = "all", flip: Flip = "all", sort: Sort = "position",
                offset: int = Query(default=0, ge=0), limit: int = Query(default=24, ge=1, le=_MAX_PAGE),
                store: RunStore = Depends(get_store)) -> S.SamplePage:
    """A page of the validation samples the monitor follows, with filters: the confusion cell
    (``true`` and ``pred``), one class's TP, FP or FN (``cls`` and ``kind``), right or wrong, flips
    against the previous epoch, and a sort (highest loss first gives the worst errors)."""
    return _guard(store, run_id, VAL, epoch, _none(S.SamplePage),
                  lambda ld: samples_page(ld, threshold=threshold, true_class=true, pred_class=pred,
                                          cls=cls, kind=kind, outcome=outcome, flip=flip, sort=sort,
                                          offset=offset, limit=limit))


@router.get("/runs/{run_id}/errors/samples/{pos}", response_model=S.SampleDetail,
            summary="One monitored sample: its prediction and probability by epoch")
def get_sample(run_id: str, pos: int, epoch: int | None = EPOCH, threshold: float | None = THRESHOLD,
               store: RunStore = Depends(get_store)) -> S.SampleDetail:
    return _guard(store, run_id, VAL, epoch, _none(S.SampleDetail),
                  lambda ld: sample_detail(ld, pos, threshold))


@router.get("/runs/{run_id}/errors/samples/{pos}/image", summary="Image of a monitored sample",
            response_class=Response, responses={200: {"content": {"image/jpeg": {}}}})
def get_sample_image(run_id: str, pos: int, layer: Literal["tissue", "cam"] = "tissue",
                     epoch: int | None = EPOCH, size: int = Query(default=_THUMB_SIDE, ge=32, le=512),
                     store: RunStore = Depends(get_store)) -> Response:
    """JPEG of the sample's monitor thumbnail enlarged to ``size`` px, or with its Grad-CAM map
    (only the samples of the Grad-CAM panel have one)."""
    run = _run_or_404(store, run_id)
    try:
        data = sample_image(load(store, run, VAL, epoch), pos, layer, size)
    except Unavailable as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except BadRequest as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cases.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=data, media_type="image/jpeg")


@router.get("/runs/{run_id}/errors/per-class", response_model=S.PerClassResult,
            summary="Precision, recall and F1 of each class")
def get_per_class(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
                  data: Data | None = None, threshold: float | None = THRESHOLD,
                  store: RunStore = Depends(get_store)) -> S.PerClassResult:
    """Precision, recall and F1 of each class at ``threshold`` (default: the one the epoch
    recorded; the argmax in multiclass), with the samples of the class (support) and, for
    validation, the trend over the inspected epochs (each at its own recorded threshold unless
    ``threshold`` is given)."""
    return _guard(store, run_id, source, epoch, _none(S.PerClassResult),
                  lambda ld: per_class_view(ld, data, threshold), csv=csv_per_class)


@router.get("/runs/{run_id}/errors/curves", response_model=S.CurvesResult,
            summary="ROC and precision-recall curves, threshold sweep and intervals")
def get_curves(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
               data: Data | None = None, threshold: float | None = THRESHOLD,
               n_boot: int = 0, per_class_ci: bool = False,
               store: RunStore = Depends(get_store)) -> S.CurvesResult:
    """ROC and PR per class and micro, macro AUC and AP, the metrics against the threshold, the
    per-class table at ``threshold`` and, with ``n_boot`` (200, 1000 or 2000), percentile
    bootstrap intervals of the macro metrics (and of each class with ``per_class_ci``)."""
    return _guard(store, run_id, source, epoch, _none(S.CurvesResult),
                  lambda ld: curves_view(ld, data, threshold, n_boot, per_class_ci))


@router.get("/runs/{run_id}/errors/calibration", response_model=S.CalibrationResult,
            summary="Reliability diagram, ECE and calibration slope")
def get_calibration(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
                    data: Data | None = None, bins: int = Query(default=15, ge=5, le=30),
                    store: RunStore = Depends(get_store)) -> S.CalibrationResult:
    return _guard(store, run_id, source, epoch, _none(S.CalibrationResult),
                  lambda ld: calibration_view(ld, data, bins))


@router.get("/runs/{run_id}/errors/operating-point", response_model=S.OperatingResult,
            summary="Sensitivity, specificity and predictive values at a chosen threshold")
def get_operating_point(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
                        data: Data | None = None, cls: int = Query(default=0, ge=0),
                        criterion: Criterion = "fixed", threshold: float | None = THRESHOLD,
                        target: float = Query(default=0.90, gt=0.0, lt=1.0),
                        prevalence: float | None = Query(default=None, gt=0.0, lt=1.0),
                        n_boot: int = 200, store: RunStore = Depends(get_store)) -> S.OperatingResult:
    """One class against the rest (the probability of that class is thresholded, not the argmax in
    multiclass): a fixed or recorded threshold, the one that reaches a target sensitivity, or
    Youden's J, with bootstrap intervals, an optional prevalence for the predictive values and,
    for ordered classes, the cut-offs "grade >= k"."""
    return _guard(store, run_id, source, epoch, _none(S.OperatingResult),
                  lambda ld: operating_view(ld, data, cls, criterion, threshold, target, prevalence,
                                            n_boot))


@router.get("/runs/{run_id}/errors/subgroups", response_model=S.SubgroupResult,
            summary="Metrics by group (centre, sex, age band...)")
def get_subgroups(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
                  variable: str | None = None, bins: int = Query(default=4, ge=2, le=8),
                  threshold: float | None = THRESHOLD, min_size: int = Query(default=20, ge=1, le=1000),
                  n_boot: int = 200, store: RunStore = Depends(get_store)) -> S.SubgroupResult:
    return _guard(store, run_id, source, epoch, _none(S.SubgroupResult),
                  lambda ld: subgroups_view(ld, variable, bins, threshold, min_size, n_boot))
