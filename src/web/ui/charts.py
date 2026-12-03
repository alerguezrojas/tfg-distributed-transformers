"""Plotly chart helpers for the dashboard.

Styling (font, palette, grid, margins, legend, hover) lives in the global
``tfg`` template registered in ``theme.py`` — every figure inherits it, so these
helpers only set what is chart-specific (titles, axis labels, height). No more
per-chart background / gridcolor / legend tweaks.
"""
from __future__ import annotations

import math
import numbers
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.web.ui import theme

# Ensure the design-system template is the Plotly default whenever charts are used.
theme.register_plotly_template()

# Categorical palette of the design system (colour of non-run series).
COLORS = theme.CATEGORICAL

_LINES_MARKERS = "lines+markers"

# ── Chart helpers ───────────────────────────────────────────────────────────────

# No displayModeBar key → Plotly shows the toolbar only on hover (cleaner than a
# permanently-visible bar colliding with the title/legend). PNG download stays
# available on hover, at 2× scale.
_PLOTLY_CFG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}

# Y axes whose metric lives in [0, 1] (matched on the axis title, case-insensitive).
_BOUNDED_TITLE = re.compile(r"\b(f1|auc|qwk|kappa|accuracy|precision|recall|score|dice|iou)\b", re.I)
_MAX_MARKED_POINTS = 30


def epoch_axis(epochs) -> dict:
    """Layout of an integer epoch axis: one tick per epoch (a step when there are many) and half
    a unit of padding, so a curve of one or two points is not stuck to the frame."""
    vals = sorted({int(round(e)) for e in epochs if not pd.isna(e)})
    if not vals:
        return {}
    step = max(1, math.ceil(len(vals) / 12))
    return {"tickmode": "linear", "tick0": vals[0], "dtick": step, "tickformat": "d",
            "range": [vals[0] - 0.5, vals[-1] + 0.5]}


def bounded_range(values, lo_bound: float = 0.0, hi_bound: float = 1.0) -> list[float] | None:
    """Y range for a metric bounded in [lo_bound, hi_bound]: the data span plus a margin,
    never beyond the bounds and without forcing zero when that would flatten the curve."""
    vals = [float(v) for v in values if not pd.isna(v)]
    if not vals:
        return None
    lo, hi = min(vals), max(vals)
    pad = max(0.02, 0.08 * (hi - lo))
    return [max(lo_bound, lo - pad), min(hi_bound, hi + pad)]


def _trace_values(fig: go.Figure, axis: str) -> list[float]:
    out: list[float] = []
    for tr in fig.data:
        if tr.type not in ("scatter", "bar") or tr.showlegend is False and tr.hoverinfo == "skip":
            continue
        data = getattr(tr, axis)
        if data is None:
            continue
        out += [float(v) for v in data if isinstance(v, numbers.Real) and not isinstance(v, bool)]
    return out


def _axis_title(axis) -> str:
    return (axis.title.text or "") if axis.title else ""


def _style_scatter(tr) -> None:
    """Split colour by name and markers on short line series (not on bands or helpers)."""
    color = theme.split_color(tr.name or "")
    if color:
        tr.update(line={"color": color})
    mode = tr.mode or "lines"
    n = len(tr.x) if tr.x is not None else 0
    helper = tr.hoverinfo == "skip" or tr.showlegend is False
    if "lines" in mode and "markers" not in mode and 0 < n <= _MAX_MARKED_POINTS and not helper:
        tr.update(mode=mode + "+markers")


def _style_traces(fig: go.Figure) -> None:
    for tr in fig.data:
        color = theme.split_color(tr.name or "") if tr.type == "bar" else None
        if tr.type == "scatter":
            _style_scatter(tr)
        elif color:
            tr.update(marker={"color": color})


def _style_epoch_axis(fig: go.Figure) -> None:
    """Integer ticks when the x axis is the epoch."""
    if _axis_title(fig.layout.xaxis).strip().lower() not in ("epoch", "epochs"):
        return
    if fig.layout.xaxis.type == "log":
        return
    xs = _trace_values(fig, "x")
    if xs and all(x.is_integer() for x in xs):
        fig.update_xaxes(**epoch_axis(xs))


def _style_bounded_axis(fig: go.Figure) -> None:
    """Range of a [0, 1] metric (or [-1, 1] when it goes negative), capped at the bounds."""
    title = _axis_title(fig.layout.yaxis)
    if not (title and _BOUNDED_TITLE.search(title)) or fig.layout.yaxis.range is not None:
        return
    if any(tr.type != "scatter" for tr in fig.data):        # bars must start at zero
        return
    ys = _trace_values(fig, "y")
    if not ys or min(ys) < -1.0 or max(ys) > 1.0:
        return
    rng = bounded_range(ys, lo_bound=-1.0 if min(ys) < 0 else 0.0)
    if rng:
        fig.update_yaxes(range=rng)


def style_figure(fig: go.Figure) -> go.Figure:
    """Rules shared by every chart: split colours by trace name, integer epoch axis, bounded
    metrics capped at 1 and markers on short line series."""
    _style_traces(fig)
    _style_epoch_axis(fig)
    _style_bounded_axis(fig)
    return fig


def _show(fig: go.Figure, key: str | None = None) -> None:
    """Shows a Plotly chart with a visible toolbar and PNG download."""
    cfg = dict(_PLOTLY_CFG)
    if key:
        cfg["toImageButtonOptions"] = {"format": "png", "scale": 2, "filename": key}
    # Bake the "tfg" template (registered for the current mode) into the figure and pass
    # theme=None, so charts use it and not Streamlit's chart theme.
    fig.update_layout(template="tfg")
    style_figure(fig)
    st.plotly_chart(fig, width="stretch", config=cfg, theme=None)


def _dl_csv(df: pd.DataFrame, filename: str = "data.csv", label: str = "Download CSV") -> None:
    """Download button for a DataFrame as CSV."""
    st.download_button(label, df.to_csv(index=False).encode(), file_name=filename, mime="text/csv")


def _base_layout(height: int = 320, title: str = "", margin: dict | None = None) -> dict:
    """Chart-specific layout only; the rest is inherited from the tfg template."""
    d = {"title": {"text": title}, "height": height}
    if margin is not None:
        d["margin"] = margin
    return d


def _metric_fig(
    df: pd.DataFrame,
    col_train: str, col_val: str,
    title: str, y_label: str,
    color_train: str = theme.SPLIT_COLORS["train"], color_val: str = theme.SPLIT_COLORS["val"],
    extra_traces: list | None = None,
    height: int = 320,
    name_train: str = "Train", name_val: str = "Val",
) -> go.Figure:
    fig = go.Figure()
    if col_train in df.columns and df[col_train].notna().any():
        fig.add_trace(go.Scatter(
            x=df["epoch"], y=df[col_train], name=name_train,
            mode=_LINES_MARKERS, line={"color": color_train},
        ))
    if col_val in df.columns and df[col_val].notna().any():
        fig.add_trace(go.Scatter(
            x=df["epoch"], y=df[col_val], name=name_val,
            mode=_LINES_MARKERS, line={"color": color_val},
        ))
    for tr in (extra_traces or []):
        fig.add_trace(tr)
    fig.update_layout(
        title={"text": title}, xaxis_title="Epoch", yaxis_title=y_label,
        height=height, hovermode="x unified",
    )
    return fig


def _hex_rgba(color: str, alpha: float) -> str:
    """'#rrggbb' → 'rgba(r,g,b,alpha)' (fill of the seed bands)."""
    c = color.lstrip("#")
    return f"rgba({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)},{alpha})"


def series_color(s) -> str:
    """Colour of a comparison series: its run's colour (a seed group has its own)."""
    key = s.runs[0].timestamp if s.n == 1 else s.label
    return theme.run_color(key)


def _overlay_series_fig(
    series: list, col: str, title: str, y_label: str, height: int = 340,
) -> go.Figure:
    """One line per series; a series of several seeds is its per-epoch mean with a ±1 std
    band (``seed_agg.curve_band``), a single run its own curve."""
    from src.web.seed_agg import curve_band
    fig = go.Figure()
    n_series = 0
    for i, s in enumerate(series):
        color = series_color(s)
        if s.n == 1:
            df = s.dfs[0]
            if col in df.columns and df[col].notna().any():
                n_series += 1
                fig.add_trace(go.Scatter(x=df["epoch"], y=df[col], name=s.label,
                                         mode=_LINES_MARKERS, line={"color": color}))
            continue
        band = curve_band(s.dfs, col)
        if band.empty or not band["mean"].notna().any():
            continue
        n_series += 1
        fig.add_trace(go.Scatter(                     # invisible upper edge, then the fill
            x=band["epoch"], y=band["hi"], mode="lines", line={"width": 0},
            showlegend=False, hoverinfo="skip", legendgroup=s.label))
        fig.add_trace(go.Scatter(
            x=band["epoch"], y=band["lo"], mode="lines", line={"width": 0},
            fill="tonexty", fillcolor=_hex_rgba(color, 0.18), showlegend=False,
            hoverinfo="skip", legendgroup=s.label))
        fig.add_trace(go.Scatter(
            x=band["epoch"], y=band["mean"], name=s.label, mode=_LINES_MARKERS,
            line={"color": color}, legendgroup=s.label, customdata=band[["std", "n"]],
            hovertemplate="Epoch %{x}<br>Mean %{y:.4f}, std %{customdata[0]:.4f} "
                          "(n=%{customdata[1]})<extra>%{fullData.name}</extra>"))
    # Many runs with long labels: legend below the plot (one row per run), and the
    # figure grows so the plot area keeps its size. Overrides the template's
    # top-right legend, which only fits a couple of short series.
    legend_px = 20 * max(n_series, 1)
    fig.update_layout(
        title={"text": title}, xaxis_title="Epoch", yaxis_title=y_label,
        height=height + legend_px, margin={"b": 60 + legend_px},
        legend={"orientation": "h", "yanchor": "top", "y": -0.18, "xanchor": "left", "x": 0,
                "font": {"size": 11}},
    )
    return fig


# ── Class groups (for the confusion matrix) ──────────────────────────────────

# Muted, paper-grade group colours (cartographic but desaturated).
_CLASS_GROUPS = {
    "Urban":        ([0, 1],             "#5F6470"),
    "Agricultural": ([2, 3, 4, 5, 6, 7], "#9C6B3E"),
    "Forest":       ([8, 9, 10, 13],     "#4E7A6A"),
    "Scrub/grass":  ([11, 12],           "#6B7A55"),
    "Bare/coastal": ([14],               "#8A6A4A"),
    "Wetlands":     ([15, 16],           "#4E6E7A"),
    "Water":        ([17, 18],           "#3A536B"),
}
_CLASS_GROUP_COLOR: dict[int, str] = {
    idx: color for name, (idxs, color) in _CLASS_GROUPS.items() for idx in idxs
}
