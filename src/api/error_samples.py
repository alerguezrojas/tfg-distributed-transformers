"""Muestras de la pestaña Errors: lista con filtros, detalle e imagen. ``pos`` es un índice comprobado
contra el tamaño del monitor, nunca parte de una ruta."""
from __future__ import annotations

import io
from typing import Literal

import numpy as np
import pandas as pd
from PIL import Image

from src.analysis._common import check_pair, predict
from src.api import cases
from src.api import error_schemas as S
from src.api.error_data import (
    IMAGES,
    MAX_TOP,
    BadRequest,
    Loaded,
    class_names,
    epoch_arrays,
    header_of,
    threshold_of,
)
from src.api.service import _num
from src.i18n import tr
from src.runs.inspector_data import prediction_table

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
    use = threshold_of(thr if thr is not None else ld.threshold)
    earlier = [e for e in ld.epochs if ld.epoch is not None and e < ld.epoch]
    prev_probs = None
    prev_epoch = earlier[-1] if earlier else None
    if prev_epoch is not None:
        arrays = epoch_arrays(ld, prev_epoch, "subset")
        prev_probs = None if arrays is None else arrays[0]
        if arrays is None:
            prev_epoch = None
    table = prediction_table(ld.probs, ld.targets, ld.loss, ld.task, class_names(ld), use, prev_probs)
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
    order = np.argsort(-p, kind="stable")[:MAX_TOP]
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
    names = class_names(ld)
    page = shown.iloc[offset:offset + limit]
    return S.SamplePage(
        **header_of(ld, "subset", len(table)), total=int(len(shown)), offset=offset,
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
    names = class_names(ld)
    # Probability of every class at every inspected epoch up to this one.
    epochs, series = [], []
    for e in ld.epochs:
        if ld.epoch is not None and e > ld.epoch:
            break
        arrays = epoch_arrays(ld, e, "subset")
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
    return S.SampleDetail(**header_of(ld, "subset", len(ld.probs)), row=row, has_cam=has_cam,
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

    return IMAGES.get(("sample", *ld.key, pos, layer, size), make)
