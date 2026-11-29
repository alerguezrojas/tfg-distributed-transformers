"""Tables of the Compare page that need no Streamlit: hide identical columns, the metric
matrix with its reference differences and the best value of each row.

Pure (pandas): unit-tested like ``seed_agg``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd

from src.web.run_meta import MetricInfo
from src.web.seed_agg import Series, mean_std

# Validation metrics offered in the matrix, with the name shown to the user.
METRIC_LABELS = {"val_f1": "F1", "val_auc": "AUC", "val_qwk": "QWK", "val_acc": "Accuracy",
                 "val_prec": "Precision", "val_rec": "Recall"}


def hide_identical_columns(df: pd.DataFrame, protect: Sequence[str] = ("Run",)) -> pd.DataFrame:
    """``df`` without the columns whose value is the same in every row (ClearML's "hide
    identical fields"). The ``protect`` columns stay, and with one row nothing is hidden."""
    if len(df) < 2:
        return df
    keep = [c for c in df.columns if c in protect or df[c].astype(str).nunique(dropna=False) > 1]
    return df[keep]


def _value_at_best(df: pd.DataFrame, column: str, best_col: str) -> float:
    """Value of ``column`` at the epoch where ``best_col`` is maximal (NaN if missing)."""
    if best_col not in df.columns or column not in df.columns or "epoch" not in df.columns:
        return float("nan")
    valid = df[list(dict.fromkeys([best_col, column]))].dropna(subset=[best_col])
    if valid.empty:
        return float("nan")
    v = valid.loc[valid[best_col].idxmax(), column]
    return float("nan") if pd.isna(v) else float(v)


def metric_matrix(series: Sequence[Series], metric: MetricInfo) -> pd.DataFrame:
    """One row per validation metric, one column per series, at each run's best epoch of the
    main ``metric``. A seed group shows the mean over its runs. Metrics no run logged are
    left out; the main metric comes first."""
    cols = [metric.column] + [c for c in METRIC_LABELS if c != metric.column]
    data: dict[str, dict[str, float]] = {}
    for col in cols:
        row = {}
        for s in series:
            mean, _std, n = mean_std(_value_at_best(d, col, metric.column) for d in s.dfs)
            row[s.label] = mean if n else float("nan")
        if any(not math.isnan(v) for v in row.values()):
            data[METRIC_LABELS.get(col, metric.name if col == metric.column else col)] = row
    return pd.DataFrame(data).T if data else pd.DataFrame()


def best_per_row(matrix: pd.DataFrame, lower_is_better: Sequence[str] = ()) -> dict[str, str]:
    """Column label holding the best value of each row (highest, or lowest for the rows in
    ``lower_is_better``). Rows without any value are left out."""
    out = {}
    for name, row in matrix.iterrows():
        vals = row.dropna()
        if vals.empty:
            continue
        out[name] = vals.idxmin() if name in lower_is_better else vals.idxmax()
    return out


def difference_matrix(matrix: pd.DataFrame, reference: str) -> pd.DataFrame:
    """``matrix`` minus the ``reference`` column (the reference column becomes 0)."""
    return matrix.sub(matrix[reference], axis=0)


def leading_number(cell: str) -> float:
    """Number at the start of a summary cell: ``'0.721 ± 0.011'`` -> 0.721, NaN if none."""
    try:
        return float(str(cell).split()[0])
    except (ValueError, IndexError):
        return float("nan")
