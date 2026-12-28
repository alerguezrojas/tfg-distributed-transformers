"""Informe de clases y casos del panel de Grad-CAM de un run, a partir de ``inspect_<sello>/``.

Solo lee los ``.npz`` que escribe el monitor (``src/training/monitor.py``) con ``src/analysis/io``;
el id del run nunca forma parte de una ruta (la carpeta sale del ``RunInfo`` ya descubierto) y
cada fichero se comprueba contra el tope de ``size_limit`` antes de abrirlo. Tareas de una sola
etiqueta (``multiclass``, ordinal o no): con otras el informe dice por qué no está disponible.
Sin torch ni matplotlib: el mapa de color es una LUT de NumPy y las imágenes se hacen con PIL.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
import threading
import zlib
from collections import OrderedDict
from collections.abc import Collection
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.analysis.io import AFTER_FILE, MonitorSet, load_epoch, load_groups, load_monitor_set
from src.api import case_schemas
from src.api.service import _num
from src.run_manifest import read_manifest
from src.explore import case_images
from src.explore.dataset_view import inspect_dir_of
from src.i18n import cat, tr
from src.runs.run_registry import RunInfo
from src.runs.size_limit import too_large_note

THUMB_SIDE = 256            # a monitor thumbnail (64 px) is shown at this size
MAX_SIDE = 512              # largest side of any image served
JPEG_QUALITY = 88
_CAM_ALPHA, _CAM_GAMMA = 0.75, 1.2
_MAX_IMAGES = 64

# magma sampled every 1/16 (matplotlib's colormap, rounded to 8 bits): enough for a smooth ramp
_MAGMA = np.array([
    (0, 0, 4), (10, 8, 34), (29, 17, 71), (54, 16, 107), (81, 18, 124), (106, 28, 129),
    (131, 38, 129), (156, 46, 127), (183, 55, 121), (208, 65, 111), (231, 82, 99),
    (245, 107, 92), (252, 137, 97), (254, 167, 114), (254, 196, 136), (253, 226, 163),
    (252, 253, 191)], dtype=np.float32)


class BadEpoch(ValueError):
    """The epoch or layer asked for is not valid, or a size limit forbids reading it (400)."""


class NotFound(LookupError):
    """The case or file asked for does not exist (404)."""


_TASK_ES = {"binary": "binaria", "multilabel": "multietiqueta"}

#: What NumPy raises for an ``.npz`` that is damaged or still being written: the monitor of a live
#: run writes on the final path, so the file can be empty (``EOFError``) or cut short.
NPZ_ERRORS = (OSError, EOFError, ValueError, zipfile.BadZipFile, zlib.error)


def _gleason(score: str) -> str:
    """'Gleason 4+3'; 'negative' is how Radboud writes a biopsy without cancer."""
    return tr("Gleason negative", "Gleason negativo") if score == "negative" else f"Gleason {score}"


def magma(x: np.ndarray) -> np.ndarray:
    """RGB (0-255, float32) of magma at ``x`` in [0, 1], by linear interpolation of the LUT."""
    pos = np.clip(x, 0.0, 1.0) * (len(_MAGMA) - 1)
    lo = np.minimum(pos.astype(np.int64), len(_MAGMA) - 2)
    frac = (pos - lo)[..., None]
    return _MAGMA[lo] * (1 - frac) + _MAGMA[lo + 1] * frac


# ── Reading the inspection folder ──────────────────────────────────────────────────────────

_EPOCH_FILE = re.compile(r"^epoch_(\d+)\.npz$")


def _epoch_files(directory: Path) -> dict[int, Path]:
    """The ``epoch_NNN.npz`` that exist in ``directory``: epoch -> path. A value of the request
    is only ever looked up here, never formatted into a file name."""
    if not directory.is_dir():
        return {}
    return {int(m.group(1)): f for f in sorted(directory.iterdir())
            if (m := _EPOCH_FILE.match(f.name))}


def added_after(directory: Path | None) -> tuple[int, bool] | None:
    """``(epoch, everything)`` of what was read from the weights once the run had ended
    (``src/training/afterwards.py``): the whole inspection, or only the blocks of that epoch. ``None``
    as well when the run had its blocks and only the comparison with its start was added."""
    try:
        data = json.loads((directory / AFTER_FILE).read_text(encoding="utf-8")) if directory else None
        return (int(data["epoch"]), "all" in data["added"]) if data and set(data["added"]) - {"depth_same"} else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def with_key(directory: Path, key: str) -> bool:
    """Whether some epoch holds ``key``. The first and the last tell for all of them
    (``monitor.embeddings_every``), and so does the one that was completed later."""
    files = sorted(_epoch_files(directory).items())
    after = added_after(directory)
    looked = {**dict(files[:1] + files[-1:]), **{e: f for e, f in files if after and e == after[0]}}
    return any(_epochs_with({e: f}, key) for e, f in looked.items())


def _epochs_with(files: dict[int, Path], key: str) -> list[int]:
    """Epochs whose ``.npz`` holds ``key`` (only the zip directory is read, not the arrays)."""
    out = []
    for e, path in files.items():
        try:
            if too_large_note(path):
                continue
            with np.load(path, allow_pickle=False) as z:
                if key in z.files:
                    out.append(e)
        except NPZ_ERRORS:
            continue
    return out


def _monitor(directory: Path) -> MonitorSet | None:
    path = directory / "monitor_set.npz"
    if not path.is_file() or too_large_note(path):
        return None
    try:
        return load_monitor_set(directory)
    except NPZ_ERRORS:
        return None


def _epoch(directory: Path, files: dict[int, Path], epoch: int, only: Collection[str] | None = None):
    path = files.get(epoch)
    if path is None:
        raise BadEpoch(_no_data(epoch))
    note = too_large_note(path)
    if note:
        raise BadEpoch(note)
    try:
        return load_epoch(directory, next(e for e in files if e == epoch), only)
    except NPZ_ERRORS as exc:
        raise BadEpoch(tr("Epoch {e} has no readable inspection data",
                          "La época {e} no tiene datos de inspección legibles", e=epoch)) from exc


def _no_data(epoch: int) -> str:
    return tr("Epoch {e} has no stored data", "La época {e} no tiene datos guardados", e=epoch)


def _no_inspection() -> str:
    return tr("This run has no inspection data (the prediction monitor was off or its files are "
              "not here).",
              "Este run no tiene datos de inspección (el monitor de predicciones estaba "
              "desactivado o sus ficheros no están aquí).")


def _ranges(epochs: list[int]) -> str:
    """``1-3, 6, 11-12``: not every epoch keeps everything (``monitor.embeddings_every``)."""
    out: list[list[int]] = []
    for e in sorted(epochs):
        if out and e == out[-1][1] + 1:
            out[-1][1] = e
        else:
            out.append([e, e])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def _choose(epochs: list[int], epoch: int | None, best: int | None) -> int:
    """``epoch`` if given (it must be in ``epochs``), else the best epoch if it has data, else the
    last. The result is an element of ``epochs``, not the value that came in."""
    if epoch is not None:
        found = [e for e in epochs if e == epoch]
        if not found:
            raise BadEpoch(tr("Epoch {e} has no stored data (epochs with data: {a})",
                              "La época {e} no tiene datos guardados (épocas con datos: {a})",
                              e=epoch, a=_ranges(epochs)) if epochs else _no_data(epoch))
        return found[0]
    return best if best in epochs else epochs[-1]


def _single_label(run: RunInfo, monitor: MonitorSet | None) -> tuple[list[str], bool, str | None]:
    """``(classes, ordinal, reason)``: the reason is set when the task is not single-label."""
    meta = run.meta
    task = (monitor.task if monitor else None) or (meta.task if meta else None)
    classes = list(monitor.classes) if monitor else list(meta.classes if meta else ())
    ordinal = bool(meta.ordinal) if meta else False
    if task != "multiclass":
        what = tr("a {t} task", "una tarea {t}", t=cat(task, _TASK_ES)) if task else tr("an unknown task", "una tarea desconocida")
        return classes, ordinal, tr(
            "This view needs a single-label (multiclass) task; this run has {what}.",
            "Esta vista necesita una tarea de una sola etiqueta (multiclase); este run tiene {what}.",
            what=what)
    return classes, ordinal, None


# ── Class report ───────────────────────────────────────────────────────────────────────────

def _scores(probs: np.ndarray, targets: np.ndarray, ordinal: bool, n: int):
    pred = probs.astype(np.float32).argmax(axis=1)
    true = targets.argmax(axis=1)
    confusion = np.zeros((n, n), dtype=np.int64)
    np.add.at(confusion, (true, pred), 1)
    exact = float((pred == true).mean())
    within = float((np.abs(pred - true) <= 1).mean()) if ordinal else None
    return confusion, exact, within


def class_report(run: RunInfo, best_epoch: int | None, epoch: int | None) -> case_schemas.ClassReport:
    directory = inspect_dir_of(run)
    if directory is None:
        return case_schemas.ClassReport(available=False, reason=_no_inspection())
    monitor = _monitor(directory)
    classes, ordinal, reason = _single_label(run, monitor)
    if reason:
        return case_schemas.ClassReport(available=False, reason=reason, ordinal=ordinal)
    files = _epoch_files(directory)
    epochs = _epochs_with(files, "val_probs")
    if not epochs:
        return case_schemas.ClassReport(
            available=False, ordinal=ordinal, classes=classes,
            reason=tr("No epoch stored the full validation predictions (the monitor skips them when "
                      "the validation set is too large).",
                      "Ninguna época guardó las predicciones de la validación completa (el monitor "
                      "las omite cuando el conjunto de validación es demasiado grande)."))
    chosen = _choose(epochs, epoch, best_epoch)
    data = _epoch(directory, files, chosen)
    if data.val_probs is None or data.val_targets is None:
        raise BadEpoch(tr("Epoch {e} has no full-validation predictions",
                          "La época {e} no tiene predicciones de la validación completa", e=chosen))
    n = data.val_probs.shape[1]
    confusion, exact, within = _scores(data.val_probs, data.val_targets, ordinal, n)
    first = (chosen, exact, within)
    if epochs[0] != chosen:
        f = _epoch(directory, files, epochs[0])
        first = None
        if f.val_probs is not None and f.val_targets is not None:
            _, fe, fw = _scores(f.val_probs, f.val_targets, ordinal, n)
            first = (epochs[0], fe, fw)
    support = confusion.sum(axis=1)
    return case_schemas.ClassReport(
        available=True, epoch=chosen, epochs=epochs,
        classes=classes if len(classes) == n else [str(i) for i in range(n)], ordinal=ordinal,
        confusion=confusion.tolist(), support=[int(v) for v in support],
        recall=[_num(c / s) if s else None for c, s in zip(np.diag(confusion), support)],
        exact=_num(exact), within_one=_num(within),
        first=case_schemas.FirstEpochScores(epoch=first[0], exact=first[1], within_one=_num(first[2]))
        if first else None)


# ── Cases ──────────────────────────────────────────────────────────────────────────────────

class _Partitions:
    """Validation partitions of PANDA runs, cached by the version of the CSVs they come from."""

    def __init__(self, size: int = 4) -> None:
        self._size, self._items = size, OrderedDict()
        self._lock = threading.Lock()

    def get(self, root: Path, data_cfg: dict) -> list[case_images.Biopsy] | None:
        splits = case_images.splits_file(root, data_cfg)
        try:
            stamp = ((root / "train.csv").stat().st_mtime_ns, splits.stat().st_mtime_ns)
        except OSError:
            return None
        key = (str(root), str(splits), repr(data_cfg.get("providers")), stamp)
        with self._lock:
            if key not in self._items:
                self._items[key] = case_images.val_partition(root, data_cfg)
                while len(self._items) > self._size:
                    self._items.popitem(last=False)
            return self._items[key]


_PARTITIONS = _Partitions()


def _data_config(run: RunInfo, state: Any) -> dict:
    """The run's ``data`` section: manifest first, then the ``run_start`` event."""
    manifest = read_manifest(run.manifest_path) or {}
    cfg = manifest.get("config") or (getattr(state, "run_start", None) or {}).get("config")
    data = cfg.get("data") if isinstance(cfg, dict) else None
    return data if isinstance(data, dict) else {}


def _biopsies(run: RunInfo, state: Any, directory: Path, monitor: MonitorSet):
    """``(root, data_cfg, biopsy of each panel case or None)`` for a PANDA run whose data is here."""
    if run.dataset != case_images.DATASET:
        return None, {}, None
    root = case_images.panda_root()
    if root is None:
        return None, {}, None
    cfg = _data_config(run, state)
    part = _PARTITIONS.get(root, cfg)
    if part is None or monitor.panel is None:
        return root, cfg, None
    out = []
    for p in monitor.panel:
        pos = int(monitor.indices[int(p)])
        out.append(part[pos] if pos < len(part) else None)
    if not _consistent(directory, monitor, out):
        return root, cfg, None
    return root, cfg, out


def originals(run: RunInfo, state: Any) -> list[Path]:
    """The images of the dataset that the cases of ``run`` open on this machine (none outside PANDA)."""
    directory = inspect_dir_of(run)
    monitor = _monitor(directory) if directory is not None else None
    if monitor is None:
        return []
    root, cfg, bios = _biopsies(run, state, directory, monitor)
    paths = [case_images.mosaic_path(root, cfg, b.image_id) for b in bios or [] if b is not None]
    return [p for p in paths if p is not None]


def _consistent(directory: Path, monitor: MonitorSet, bios: list) -> bool:
    """The rebuilt partition is the run's: each case's label (and centre, when ``groups.npz`` has
    it) matches the CSV. If not, no sample id is shown rather than another biopsy's."""
    panel = monitor.panel.astype(np.int64)
    labels = monitor.targets[panel].argmax(axis=1)
    try:
        groups = load_groups(directory, len(monitor.indices)) or {}
    except NPZ_ERRORS:
        groups = {}
    centres = groups.get("data_provider")
    for k, bio in enumerate(bios):
        if bio is None or (bio.grade is not None and bio.grade != int(labels[k])):
            return False
        if centres is not None and bio.provider is not None and \
                str(centres[int(panel[k])]).lower() != bio.provider.lower():
            return False
    return True


def case_set(run: RunInfo, state: Any, best_epoch: int | None, epoch: int | None) -> case_schemas.CaseSet:
    directory = inspect_dir_of(run)
    if directory is None:
        return case_schemas.CaseSet(available=False, reason=_no_inspection())
    monitor = _monitor(directory)
    if monitor is None:
        return case_schemas.CaseSet(available=False, reason=tr("monitor_set.npz is missing or too large.",
                                                                "Falta monitor_set.npz o es demasiado grande."))
    classes, ordinal, reason = _single_label(run, monitor)
    if reason:
        return case_schemas.CaseSet(available=False, reason=reason, classes=classes, ordinal=ordinal)
    if monitor.panel is None or len(monitor.panel) == 0:
        return case_schemas.CaseSet(available=False, classes=classes, ordinal=ordinal,
                               reason=tr("The monitor stored no Grad-CAM panel for this run.",
                                         "El monitor no guardó ningún panel de Grad-CAM para este run."))
    files = _epoch_files(directory)
    epochs = _epochs_with(files, "probs")
    if not epochs:
        return case_schemas.CaseSet(available=False, classes=classes, ordinal=ordinal,
                               reason=tr("No epoch has stored predictions.",
                                         "Ninguna época ha guardado predicciones."))
    chosen = _choose(epochs, epoch, best_epoch)
    data = _epoch(directory, files, chosen)
    root, cfg, bios = _biopsies(run, state, directory, monitor)
    panel = monitor.panel.astype(np.int64)
    labels = monitor.targets[panel].argmax(axis=1)
    probs = data.probs[panel].astype(np.float32)
    n_cam = 0 if data.cam is None else len(data.cam)
    cases = []
    for k in range(len(panel)):
        bio = bios[k] if bios else None
        cases.append(case_schemas.Case(
            index=k, sample_id=bio.image_id if bio else None, label=int(labels[k]),
            pred=int(probs[k].argmax()), probs=[float(v) for v in probs[k]],
            detail=_gleason(bio.gleason) if bio and bio.gleason else None,
            provider=bio.provider.capitalize() if bio and bio.provider else None,
            has_cam=k < n_cam))
    original = bool(bios and bios[0] and case_images.mosaic_path(root, cfg, bios[0].image_id))
    return case_schemas.CaseSet(available=True, epoch=chosen, epochs=epochs, classes=classes,
                           ordinal=ordinal, image_source="dataset" if original else "thumbnail",
                           cases=cases)


# ── Images ─────────────────────────────────────────────────────────────────────────────────

def _fit(img: Image.Image, side: int = MAX_SIDE) -> Image.Image:
    scale = side / max(img.size)
    if scale >= 1:
        return img
    return img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))),
                      Image.Resampling.BILINEAR)


def overlay(tissue: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """``tissue`` (H, W, 3 uint8) with the Grad-CAM map ``cam`` (h, w uint8) over it: bicubic
    upsampling, alpha = 0.75 * c**1.2 and magma(0.25 + 0.75 c), with c in [0, 1]."""
    h, w = tissue.shape[:2]
    up = Image.fromarray(cam.astype(np.float32) / 255.0, mode="F").resize(
        (w, h), Image.Resampling.BICUBIC)
    c = np.clip(np.asarray(up, dtype=np.float32), 0.0, 1.0)
    alpha = (_CAM_ALPHA * c ** _CAM_GAMMA)[..., None]
    out = tissue.astype(np.float32) * (1 - alpha) + magma(0.25 + 0.75 * c) * alpha
    return np.clip(out.round(), 0, 255).astype(np.uint8)


def _tissue(run: RunInfo, state: Any, directory: Path, monitor: MonitorSet, k: int) -> np.ndarray:
    """The case's original image if its dataset is here, else its enlarged monitor thumbnail."""
    root, cfg, bios = _biopsies(run, state, directory, monitor)
    bio = bios[k] if bios else None
    path = case_images.mosaic_path(root, cfg, bio.image_id) if root and bio else None
    if path is not None and not too_large_note(path):
        try:
            with Image.open(path) as im:
                return np.asarray(_fit(im.convert("RGB")))
        except (OSError, ValueError, Image.DecompressionBombError):
            pass                                    # unreadable mosaic: the thumbnail will do
    if monitor.thumbs is None:
        raise NotFound(tr("This run stored no thumbnails", "Este run no guardó miniaturas"))
    thumb = Image.fromarray(np.asarray(monitor.thumbs[int(monitor.panel[k])]).astype(np.uint8))
    return np.asarray(thumb.resize((THUMB_SIDE, THUMB_SIDE), Image.Resampling.BILINEAR))


class _ImageCache:
    """Small LRU of encoded JPEGs."""

    def __init__(self, size: int = _MAX_IMAGES) -> None:
        self._size, self._items = size, OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, make) -> bytes:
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


_IMAGES = _ImageCache()


def case_image(run: RunInfo, state: Any, best_epoch: int | None, k: int, layer: str,
               epoch: int | None) -> bytes:
    """JPEG of case ``k``: its tissue, or the tissue with the Grad-CAM map of ``epoch`` over it."""
    if layer not in ("tissue", "cam"):
        raise BadEpoch(tr("layer must be 'tissue' or 'cam'", "`layer` debe ser 'tissue' o 'cam'"))
    directory = inspect_dir_of(run)
    if directory is None:
        raise NotFound(tr("This run has no inspection data", "Este run no tiene datos de inspección"))
    monitor = _monitor(directory)
    if monitor is None or monitor.panel is None:
        raise NotFound(tr("This run has no Grad-CAM panel", "Este run no tiene panel de Grad-CAM"))
    if not 0 <= k < len(monitor.panel):
        raise NotFound(tr("Case {k} is not in the panel (0-{n})", "El caso {k} no está en el panel (0-{n})",
                          k=k, n=len(monitor.panel) - 1))
    _, _, reason = _single_label(run, monitor)
    if reason:
        raise NotFound(reason)
    chosen, paths = None, [directory / "monitor_set.npz"]
    files = _epoch_files(directory)
    if layer == "cam":
        epochs = _epochs_with(files, "probs")          # the same epochs as /cases
        if not epochs:
            raise NotFound(tr("No epoch stored predictions", "Ninguna época guardó predicciones"))
        chosen = _choose(epochs, epoch, best_epoch)
        paths.append(files[chosen])
    key = (str(directory), k, layer, chosen, tuple(f.stat().st_mtime_ns for f in paths),
           case_images.panda_root())

    def make() -> bytes:
        tissue = _tissue(run, state, directory, monitor, k)
        if chosen is not None:
            data = _epoch(directory, files, chosen)
            if data.cam is None or k >= len(data.cam):
                raise NotFound(tr("Epoch {e} stored no Grad-CAM map for case {k}",
                                  "La época {e} no guardó mapa de Grad-CAM para el caso {k}", e=chosen, k=k))
            tissue = overlay(tissue, data.cam[k])
        buf = io.BytesIO()
        Image.fromarray(tissue).save(buf, format="JPEG", quality=JPEG_QUALITY)
        return buf.getvalue()

    return _IMAGES.get(key, make)
