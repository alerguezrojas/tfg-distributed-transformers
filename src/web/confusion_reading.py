"""Reading of the confusion matrix of a single-label run (pure: no Streamlit, no torch).

``confusion_matrix_<ts>.csv`` stores, per epoch, ``P(predicted j | true i)`` (see
``confusion_matrix_parser``). For a multiclass, ordinal or binary run that is a classic
row-normalised confusion matrix; for a multi-label run (BigEarthNet) it is a co-activation matrix
and is read with the lift view instead. This module decides which of the two a run is, builds
the matrix in the dataset's class order and says in a sentence what the matrix shows: the most
frequent mistake and, for ordered classes, how many errors fall one grade away.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.web.i18n import tr

#: Tasks where each sample has one true class, so the stored matrix is a confusion matrix.
SINGLE_LABEL_TASKS = ("multiclass", "binary")
_ROW_SUM_TOLERANCE = 0.02       # rows of a row-normalised confusion matrix add up to 1
_PERCENT = 100.0
#: Above this many classes a cell shows only its percentage (the counts would not fit).
MAX_CLASSES_WITH_COUNTS = 8


def is_single_label(task: str | None, matrix: np.ndarray) -> bool:
    """Is ``matrix`` a confusion matrix of a single-label task?

    The task decides when the run says it; an old run that does not is told apart by its rows:
    a confusion matrix has rows that add up to 1, a co-activation matrix does not."""
    if matrix.shape[0] < 2:
        return False
    if task:
        return task in SINGLE_LABEL_TASKS
    sums = matrix.sum(axis=1)
    return bool(np.all(np.abs(sums[sums > 0] - 1.0) < _ROW_SUM_TOLERANCE))


def matrix_in_order(cm_df: pd.DataFrame, epoch: int, order: list[str]) -> np.ndarray:
    """(C, C) matrix of ``epoch`` with rows (true) and columns (predicted) in ``order``."""
    ep = cm_df[cm_df["epoch"] == epoch]
    pivot = ep.pivot(index="true_class", columns="pred_class", values="value")
    return pivot.reindex(index=order, columns=order).fillna(0.0).to_numpy(dtype=float)


def cell_counts(matrix: np.ndarray, support: np.ndarray | None) -> np.ndarray | None:
    """Samples in every cell (row share times the validation samples of the true class)."""
    if support is None:
        return None
    return np.rint(matrix * np.asarray(support, dtype=float)[:, None]).astype(int)


@dataclass(frozen=True)
class Mistake:
    true: str
    pred: str
    share: float                # fraction of the true class assigned to ``pred``
    n: int | None               # samples, when the class sizes are known


@dataclass(frozen=True)
class Reading:
    """What to say about a confusion matrix."""
    sentence: str
    detail: str | None = None   # ordinal only: errors within one grade
    top: Mistake | None = None


def _percent(share: float) -> str:
    return f"{share * _PERCENT:.0f} %"


def _off_diagonal(matrix: np.ndarray) -> list[tuple[int, int]]:
    c = matrix.shape[0]
    return [(i, j) for i in range(c) for j in range(c) if i != j and matrix[i, j] > 0.0]


def top_mistake(labels: list[str], matrix: np.ndarray,
                counts: np.ndarray | None) -> Mistake | None:
    """The most frequent mistake: by samples when the class sizes are known, else by share."""
    cells = _off_diagonal(matrix)
    if not cells:
        return None
    key = (lambda ij: counts[ij]) if counts is not None else (lambda ij: matrix[ij])
    i, j = max(cells, key=key)
    return Mistake(labels[i], labels[j], float(matrix[i, j]),
                   int(counts[i, j]) if counts is not None else None)


def within_one_grade(matrix: np.ndarray, counts: np.ndarray | None) -> float | None:
    """Share of the errors that fall one grade from the truth (None without errors).

    Weighted by samples when known; otherwise every true class weighs the same."""
    weight = counts if counts is not None else matrix
    cells = _off_diagonal(matrix)
    total = sum(weight[ij] for ij in cells)
    if not total:
        return None
    return float(sum(weight[i, j] for i, j in cells if abs(i - j) == 1) / total)


def _describe(m: Mistake) -> str:
    return tr("{t} predicted as {p} ({s} of {t})", "{t} predicha como {p} ({s} de {t})",
              t=m.true, p=m.pred, s=_percent(m.share))


def read_matrix(labels: list[str], matrix: np.ndarray, support: np.ndarray | None,
                ordinal: bool = False) -> Reading:
    """One sentence with the main reading of the matrix, plus the +-1 grade line if ordinal."""
    counts = cell_counts(matrix, support)
    top = top_mistake(labels, matrix, counts)
    if top is None:
        return Reading(tr("No class is mistaken for another at this epoch.",
                          "Ninguna clase se confunde con otra en esta época."))
    if not ordinal:
        return Reading(tr("The most frequent mistake is {d}.", "El error más frecuente es {d}.",
                          d=_describe(top)), top=top)
    near = within_one_grade(matrix, counts)
    detail = None if near is None else tr("{p} of the errors are within one grade.",
                                          "El {p} de los errores está a un grado de diferencia.",
                                          p=_percent(near))
    adjacent = abs(labels.index(top.true) - labels.index(top.pred)) == 1
    if near is not None and near >= 0.5 and adjacent:
        return Reading(tr("Most errors are between adjacent grades: {d}.",
                          "La mayoría de los errores son entre grados contiguos: {d}.",
                          d=_describe(top)), detail, top)
    return Reading(tr("The most frequent mistake is {d}.", "El error más frecuente es {d}.",
                      d=_describe(top)), detail, top)


def cell_text(share: float, n: int | None, diagonal: bool) -> str:
    """Text of a cell: its row percentage and, when known, the samples; bold on the diagonal."""
    text = _percent(share) + ("" if n is None else f"<br>n={n}")
    return f"<b>{text}</b>" if diagonal else text
