"""Carga de los datos de la pestaña Errors: validación (``inspect_<sello>/``, una época cada vez) y test
(``test_preds_<sello>.npz``), más lo que comparten sus vistas: umbral, nombres, avisos y caché.

Seguridad: el id del run y la época nunca forman parte de una ruta. La carpeta sale del ``RunInfo`` ya
descubierto y la época se busca en un diccionario de los ``epoch_NNN.npz`` que existen. Los ``.npz``
respetan el tope de ``size_limit``. Sin torch."""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

from src.analysis.io import (
    EpochData,
    MonitorSet,
    Predictions,
    load_groups,
    load_predictions,
)
from src.api import cases
from src.api import error_schemas as S
from src.api.service import RunStore, _num, _version
from src.explore.dataset_view import inspect_dir_of
from src.i18n import fmt_int, get_lang, tr
from src.runs.inspector_data import resolve_inspect_dir
from src.runs.run_registry import RunInfo
from src.runs.size_limit import too_large_note
from src.views.compare_headline import test_preds_path

VAL, TEST = "val", "test"
MONITOR, CSV = "monitor", "csv"
Source = Literal["val", "test"]
Data = Literal["full", "subset"]

THUMB_SIDE = 192
MAX_PAGE = 96
MAX_TOP = 4
TOP_CONFUSIONS = 12
CURVE_POINTS = 400
ALL_CURVE_CLASSES = 40          # above this many classes the curves go only for the micro average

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
              "Se necesitan `--monitor` y la fuente de validación.")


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


RESULTS = _Memo(96)
_TEST_FILES = _Memo(2)
IMAGES = cases._ImageCache(256)


def _as_f32(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float32)


def monitor_dir(run: RunInfo, state: Any, root: Path) -> Path | None:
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
    directory = monitor_dir(run, state, root)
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


def epoch_arrays(ld: Loaded, epoch: int, data: str) -> tuple[np.ndarray, np.ndarray] | None:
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


def threshold_of(epoch_threshold: float | None) -> float:
    return 0.5 if epoch_threshold is None else float(epoch_threshold)


def default_threshold(recorded: float | None) -> float:
    """What the threshold sliders start at: the recorded one rounded to 0.01 and kept in 0.05-0.95."""
    return float(min(max(round(threshold_of(recorded), 2), 0.05), 0.95))


def resolve_threshold(ld: Loaded, requested: float | None) -> float | None:
    """The threshold the views use: ``None`` for multiclass (the prediction is the argmax)."""
    if ld.task == "multiclass":
        return None
    if requested is not None:
        return float(requested)
    return default_threshold(ld.threshold)


def pick_arrays(ld: Loaded, data: str | None, default: str) -> tuple[np.ndarray, np.ndarray, str]:
    """(probs, targets, data used): the full validation set when asked for (or by default) and the
    epoch stored it, else the monitored subset. Test predictions are the only data of that source."""
    if ld.is_test:
        return ld.probs, ld.targets, "test"
    wanted = data or default
    if wanted == "full" and ld.full is not None:
        return ld.full[0], ld.full[1], "full"
    return ld.probs, ld.targets, "subset"


def class_names(ld: Loaded) -> list[str]:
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


def header_of(ld: Loaded, used: str, n: int) -> dict[str, Any]:
    return {"source": ld.source, "epoch": ld.epoch, "data": used, "n": int(n),
            "note": _what(ld, used, n), "origin": TEST if ld.is_test else MONITOR}


def threshold_text(ld: Loaded, thr: float) -> str:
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


def warning_of(ld: Loaded) -> str | None:
    return _test_threshold_warning() if ld.is_test and ld.threshold_source == "test" else None


def interval_of(v: dict) -> S.Interval:
    return S.Interval(estimate=_num(v.get("estimate")), lo=_num(v.get("lo")), hi=_num(v.get("hi")))


def float_list(a) -> list[float | None]:
    return [_num(v) for v in np.asarray(a, dtype=np.float64).ravel()]


def cached(ld: Loaded, name: str, *params: Any, make: Callable[[], Any]):
    return RESULTS.get((name, get_lang(), ld.key, *params), make)


def view_labels() -> dict[str, str]:
    return {"confusion": tr("Confusion", "Confusión"), "per-class": tr("Per class", "Por clase"),
            "curves": tr("ROC and PR", "ROC y PR"), "calibration": tr("Calibration", "Calibración"),
            "operating": tr("Operating point", "Punto de operación"),
            "subgroups": tr("Subgroups", "Subgrupos"),
            "samples": tr("Samples", "Muestras"), "difficulty": tr("Difficulty", "Dificultad")}
