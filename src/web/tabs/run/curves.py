"""Run page, curves helpers: the metric curve with its best epoch and the held-out test box."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.web.eval_parser import parse_eval_csv
from src.web.ui.charts import COLORS, _dl_csv, _metric_fig
from src.web.ui.context import DashboardContext
from src.web.run_meta import MetricInfo


def _test_callout(ctx: DashboardContext) -> None:
    """Held-out TEST-set results (from scripts/eval.py), shown above the tabs.

    Every metric elsewhere in the dashboard is *validation*; this is the honest
    final number on the test split that training never touches. Appears only
    when a test_<stamp>.csv of this very run sits in its folder; test CSVs of the folder that
    no run claims by stamp are not attributed (only mentioned)."""
    run = ctx.run
    if run is None:
        return
    unassigned = getattr(run, "unassigned_test_csv_paths", [])
    if not getattr(run, "test_csv_paths", None):
        if unassigned:
            st.caption(f"{len(unassigned)} test CSVs in this folder match no run stamp and are "
                       "not attributed to this run: " + ", ".join(p.name for p in unassigned[:4]))
        return
    with st.container(border=True):
        st.markdown("#### Held-out test set")
        st.caption("Test split, evaluated with `scripts/eval.py`. All other figures are validation.")
        for p in run.test_csv_paths:
            pcdf, agg = parse_eval_csv(p)
            if not agg and pcdf.empty:
                continue
            st.markdown(f"**{p.name}**")
            cols = st.columns(5)
            if "f1_t05" in agg:
                cols[0].metric("Macro F1 (t=0.50)", f"{float(agg['f1_t05']):.3f}")
            if "f1_opt" in agg:
                _t = agg.get("threshold")
                # Older eval CSVs carry no source: their threshold was tuned on test.
                _tuned_on_val = agg.get("threshold_source") in ("checkpoint", "val")
                cols[1].metric("Macro F1 (val-tuned t)" if _tuned_on_val
                               else "Macro F1 (test-tuned t)",
                               f"{float(agg['f1_opt']):.3f}",
                               delta=f"t={float(_t):.2f}" if _t is not None else None,
                               delta_color="off",
                               help=None if _tuned_on_val else
                               "Threshold tuned on the test set itself, so the value is optimistic.")
            if "accuracy" in agg:
                cols[2].metric("Accuracy", f"{float(agg['accuracy']):.3f}")
            if "auc" in agg:
                cols[3].metric("AUC (macro)", f"{float(agg['auc']):.3f}")
            if "loss" in agg:
                cols[4].metric("Loss", f"{float(agg['loss']):.3f}")
            if not pcdf.empty and "class_name" in pcdf.columns:
                zeros = pcdf[pcdf["f1"] == 0]["class_name"].tolist()
                if zeros:
                    st.caption(f"Classes with F1 of 0 on test ({len(zeros)}): "
                               + ", ".join(zeros[:6]) + ("…" if len(zeros) > 6 else ""))
                with st.expander("Per-class test metrics"):
                    st.dataframe(pcdf, width="stretch", hide_index=True)
                    _dl_csv(pcdf, f"{p.stem}.csv", "Download")


def _metric_curve(df: pd.DataFrame, metric: MetricInfo, best: tuple[float, int] | None) -> go.Figure:
    """Validation curve of ``metric`` (plus its train side for F1 and the F1 at the optimal
    threshold), with the best epoch starred."""
    extra: list = []
    if metric.key == "f1" and "f1_at_threshold" in df.columns and df["f1_at_threshold"].notna().any():
        extra.append(go.Scatter(
            x=df["epoch"], y=df["f1_at_threshold"], name="F1 at optimal threshold",
            mode="lines", line={"color": COLORS[2], "width": 2, "dash": "dot"}))
    if best:
        extra.append(go.Scatter(
            x=[best[1]], y=[best[0]], name=f"Best (epoch {best[1]})", mode="markers",
            marker={"color": COLORS[3], "size": 11, "symbol": "star"}))
    return _metric_fig(df, "train_f1" if metric.key == "f1" else "", metric.column,
                       metric.long_name, metric.name, extra_traces=extra,
                       name_val="Val" if metric.key == "f1" else f"Val {metric.name}")
