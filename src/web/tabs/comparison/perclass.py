"""Compare: per-class heatmap."""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from src.web.compare_perclass import last_epoch_f1, never_detected, perclass_matrix
from src.web.run_registry import RunInfo
from src.web.ui import theme
from src.web.ui.charts import (_show)
from src.web.ui.helpers import (_load_perclass)


def _load_perclass_path(path: Path):
    return _load_perclass(str(path))


def _perclass_heatmap_section(sel: list[tuple[str, RunInfo]]) -> None:
    """Heatmap of per-class F1 across ALL selected runs — one row per class, one
    column per run, colour = F1. Scales to N runs (the dumbbell is for 2) and
    makes the rare classes that stay near zero jump out across every model."""
    with_pc = [(lbl, r) for lbl, r in sel
               if r.perclass_csv_path and Path(r.perclass_csv_path).exists()]
    if len(with_pc) < 2:
        return
    st.caption("F1 per class at the last epoch of each run. Red is a class the model barely detects.")

    def _short(lbl: str) -> str:
        # Drop the date, then wrap onto several lines so the (horizontal) column
        # labels stay readable in full even with many long run names.
        s = re.sub(r"^\d{1,2} [A-Z][a-z]{2} \d{2}:\d{2}(:\d{2})?\s+", "", lbl)
        return "<br>".join(textwrap.wrap(s, 16)) or s

    mat = perclass_matrix({_short(lbl): last_epoch_f1(r.perclass_csv_path, _load_perclass_path)
                           for lbl, r in with_pc})
    if mat.empty:
        return

    fig = go.Figure(go.Heatmap(
        z=mat.values, x=list(mat.columns), y=list(mat.index),
        colorscale=[[0.0, theme.BAD], [0.5, theme.WARN], [1.0, theme.GOOD]],
        zmin=0.0, zmax=1.0, xgap=2, ygap=2,   # cell gaps → rows easy to tell apart
        text=[[f"{v:.2f}" for v in row] for row in mat.values],
        texttemplate="%{text}", textfont={"size": 10},
        colorbar={"title": "F1", "thickness": 12},
        hovertemplate="%{y}<br>%{x}<br>F1=%{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title={"text": "Per-class F1"},
        height=max(420, 24 * len(mat) + 170),
        margin={"l": 240, "b": 40, "t": 95},
        xaxis={"tickangle": 0, "side": "top", "tickfont": {"size": 10}},
    )
    _show(fig, "compare_perclass_heatmap")
    zeros = never_detected(mat)
    if zeros:
        st.caption(f"Never detected by any selected run ({len(zeros)}): {', '.join(zeros)}.")

