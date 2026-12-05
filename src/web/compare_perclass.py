"""F1 per class of several runs side by side, without Streamlit: one row per class, one column per
run, at the last epoch of each. Pure (pandas): shared by the Streamlit tab and the web v2 API."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd

from src.web.perclass_parser import parse_perclass_csv

#: A class this low in every run was never detected.
NEVER_DETECTED = 0.01


def last_epoch_f1(csv_path: str | Path, load: Callable = parse_perclass_csv) -> pd.Series:
    """F1 of each class (index: class name) at the last epoch of a per-class CSV."""
    df = load(Path(csv_path))
    df = df[df["epoch"] == df["epoch"].max()]
    return df.set_index("class_name")["f1"]


def perclass_matrix(f1_by_run: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Classes (rows) x runs (columns) with the best-detected classes first, so the ones that stay
    near zero cluster at the bottom."""
    mat = pd.DataFrame(dict(f1_by_run))
    if mat.empty:
        return mat
    return mat.loc[mat.mean(axis=1).sort_values(ascending=False).index]


def never_detected(mat: pd.DataFrame) -> list[str]:
    """Classes whose F1 is about zero in every run."""
    return [str(c) for c in mat.index[(mat <= NEVER_DETECTED).all(axis=1)]]
