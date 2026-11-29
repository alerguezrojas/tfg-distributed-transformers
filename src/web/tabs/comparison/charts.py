"""Compare: charts."""
from __future__ import annotations


import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.web.compare_tables import best_per_row, difference_matrix, metric_matrix
from src.web.run_meta import MetricInfo
from src.web.seed_agg import Series
from src.web.ui.charts import (COLORS, _base_layout, _overlay_series_fig, _show, series_color)
from src.web.tabs.comparison._common import (_has)

def _metrics_section(series: list[Series], metric: MetricInfo) -> None:
    """Validation metrics of every series at its best epoch of the main metric: a dot chart
    (one marker per run on each metric row) and a table with the best value of each row in
    bold, optionally as differences against a reference run."""
    matrix = metric_matrix(series, metric)
    if matrix.empty:
        return
    st.markdown("#### Metrics at the best epoch")
    labels = list(matrix.columns)
    ref_on = st.toggle("Difference against a reference run", key="compare_ref_on",
                       help="Shows each value minus the value of the reference run.")
    reference = None
    if ref_on:
        reference = st.selectbox("Reference run", labels, key="compare_ref_run")
    color_of = {s.label: series_color(s) for s in series}

    best = best_per_row(matrix)
    shown = (difference_matrix(matrix, reference) if reference else matrix).T   # one row per run
    shown.index.name = "Run"

    def _bold_best(col):
        return ["font-weight: 700" if (not reference and best.get(col.name) == run) else ""
                for run in col.index]

    fmt = "{:+.3f}" if reference else "{:.3f}"
    st.dataframe(shown.style.apply(_bold_best).format(fmt, na_rep="-"), width="stretch",
                 column_config={"Run": st.column_config.TextColumn("Run", width=460)})
    if not reference:
        st.caption("Bold marks the best run on each metric.")

    fig = go.Figure()
    names = list(matrix.index)
    for lbl in labels:
        fig.add_trace(go.Scatter(x=matrix[lbl], y=names, name=lbl, mode="markers",
                                 marker={"color": color_of[lbl], "size": 10}))
    fig.update_layout(
        **_base_layout(110 + 40 * len(names), "", margin={"l": 80, "r": 20, "t": 20, "b": 40}),
        xaxis_title="Value", legend={"orientation": "h", "yanchor": "top", "y": -0.25,
                                     "xanchor": "left", "x": 0})
    fig.update_yaxes(autorange="reversed", type="category")
    _show(fig, "compare_metric_dots")


# ── Energy ──────────────────────────────────────────────────────────────────────

def _energy_section(compare_dfs: list[tuple[str, pd.DataFrame]]) -> None:
    energy_rows = []
    for lbl, cdf in compare_dfs:
        t_wh = cdf["energy_train_wh"].dropna().sum() if _has(cdf, "energy_train_wh") else 0.0
        e_wh = cdf["energy_eval_wh"].dropna().sum() if _has(cdf, "energy_eval_wh") else 0.0
        if t_wh or e_wh:
            energy_rows.append((lbl, t_wh, e_wh))
    if not energy_rows:
        return

    st.markdown("#### Energy")
    st.caption("Measured with pynvml. Runs without `--fn energy` are not shown.")
    fig_energy = go.Figure()
    _lbls = [l for l, _, _ in energy_rows]
    fig_energy.add_trace(go.Bar(
        y=_lbls, x=[t for _, t, _ in energy_rows], name="Train",
        orientation="h",
    ))
    fig_energy.add_trace(go.Bar(
        y=_lbls, x=[e for _, _, e in energy_rows], name="Eval",
        orientation="h", marker_color=COLORS[2],
    ))
    fig_energy.update_layout(
        **_base_layout(160 + 44 * len(energy_rows), "Energy per run (Wh)",
                       margin={"l": 10, "r": 16, "t": 48, "b": 40}),
        barmode="stack", xaxis_title="Wh",
    )
    fig_energy.update_yaxes(autorange="reversed", automargin=True)
    # Outside the plot: the inside-top-left default would cover the first bar.
    fig_energy.update_layout(legend={
        "orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "right", "x": 1.0,
        "bgcolor": "rgba(0,0,0,0)",
    })
    _show(fig_energy, "compare_energy_total")

    _n_eff = [(l, (t + e)) for l, t, e in energy_rows]
    _best = min(_n_eff, key=lambda x: x[1])
    _worst = max(_n_eff, key=lambda x: x[1])
    if _worst[1] > 0 and _best != _worst:
        st.caption(
            f"Lowest energy: **{_best[0]}** ({_best[1]:.1f} Wh), "
            f"{_worst[1]/_best[1]:.1f}x less than **{_worst[0]}** ({_worst[1]:.1f} Wh)."
        )


# ── Per-epoch overlays ──────────────────────────────────────────────────────────

def _overlay_charts(series: list[Series], metric: MetricInfo) -> None:
    all_dfs = [d for s in series for d in s.dfs]
    has_energy = any(_has(d, "energy_train_wh") or _has(d, "energy_eval_wh") for d in all_dfs)
    _energy_opts = (["energy_train_wh", "energy_eval_wh", "power_train_w"]
                    if has_energy else [])
    # The main metric leads; val_auc / val_qwk only exist in epoch CSVs written since they
    # are logged, so they are offered only when some run has them.
    options = ([metric.column]
               + [c for c in ("val_loss", "val_f1", "train_f1", "train_loss", "val_prec",
                              "val_rec", "val_auc", "val_qwk")
                  if c != metric.column and any(_has(d, c) for d in all_dfs)]
               + ["epoch_time"] + _energy_opts)
    st.markdown("#### Curves by epoch")
    metrics_to_compare = st.multiselect(
        "Metrics", options,
        default=[metric.column, "val_loss"] if "val_loss" in options else [metric.column])
    if any(s.n > 1 for s in series):
        st.caption("Seed groups show the per-epoch mean with a band of one standard deviation.")
    cols = st.columns(2)
    for idx, col_name in enumerate(metrics_to_compare):
        fig = _overlay_series_fig(series, col=col_name,
                                  title=col_name.replace("_", " "), y_label=col_name)
        with cols[idx % 2]:
            _show(fig, f"compare_{col_name}")
