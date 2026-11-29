"""Architecture sub-view: the model drawn as a diagram, coloured by what each part does.

Each box is a layer group (the same groups as the Layers view): the embedding, the blocks or
stages, the final norm and the head; below each box, its parts (a ViT block's attention and
MLP, a Swin stage's blocks, a ResNet block's convolutions). The colour is the chosen metric
at the chosen sample (by default the latest, refreshed while the run trains). Below: the
same metric over time for every node, the attention entropy of every head and a plain
reading of the sample. Data: ``architecture`` / ``activations`` / ``layers`` events.
"""
from __future__ import annotations

import numpy as np
import plotly.colors as pc
import plotly.graph_objects as go
import streamlit as st

from src.web.architecture_view import (
    KIND_LABEL, NODE_METRICS, as_layer_events, color_range, diagnose, drawable_nodes,
    entropy_matrix, layout, nearest_layers, samples, scaled, short, values,
)
from src.web.inspector_data import layer_matrix
from src.web.tabs.inspector._common import InspectorCtx
from src.web.ui import theme
from src.web.ui.charts import _show

HINT = ("The architecture view needs the monitor (`--monitor` or `monitor.enabled: true`) with "
        "`monitor.architecture: true` (the default). It samples one training batch every "
        "`training.log_batch_every` batches.")
_SCALE = "Viridis"
_BOX_W, _BOX_H, _PART_H, _GAP = 0.80, 0.34, 0.15, 0.03
_PER_ROW = 10
_MAX_DRAWN_PARTS = 12           # parts drawn per node (a deep stage lists more: "+k more")
_TAG = {"ok": ":green[**OK**]", "info": ":blue[**Note**]", "warn": ":orange[**Warning**]"}
_NO_DATA = "#C9CDD2"


def _fmt_params(n) -> str:
    n = int(n or 0)
    return f"{n / 1e6:.2f} M" if n >= 1e6 else f"{n / 1e3:.1f} k" if n >= 1e3 else str(n)


def _fmt(v) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.3g}"


def _ink_on(fill: str) -> str:
    """Dark or white text, whichever reads on ``fill`` (``rgb(r, g, b)`` or ``#rrggbb``)."""
    if fill.startswith("#"):
        r, g, b = (int(fill[i:i + 2], 16) for i in (1, 3, 5))
    else:
        r, g, b = (float(c) for c in fill[fill.index("(") + 1:fill.index(")")].split(",")[:3])
    return theme.INK if 0.299 * r + 0.587 * g + 0.114 * b > 150 else "#FFFFFF"


def _with_input(nodes, arch: dict) -> list[dict]:
    """A pseudo-node for the input image in front of the model (drawn, never coloured)."""
    side, chans = arch.get("img_size"), arch.get("in_chans")
    if not side:
        return nodes
    return [{"id": "input", "kind": "input", "cls": "image", "params": 0,
             "shape": [chans or 3, side, side], "parts": []}, *nodes]


def _diagram(nodes, vals, metric: str, log: bool, title: str) -> go.Figure:
    pos = layout(len(nodes), _PER_ROW)
    all_vals = list(vals.values())
    lo, hi = (0.0, 1.0) if metric in ("entropy", "eff_rank_frac") else color_range(all_vals, log)
    fig = go.Figure()
    hx, hy, htext, hcolor = [], [], [], []

    def box(x0, y0, x1, y1, value, line_w=1.0) -> str:
        """Draw a box; return the text colour that reads on it."""
        t = scaled(value, log, lo, hi) if value is not None else None
        fill = pc.sample_colorscale(_SCALE, [t])[0] if t is not None else _NO_DATA
        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, fillcolor=fill,
                      line={"color": theme.MUTED, "width": line_w}, layer="below")
        return _ink_on(fill)

    n_rows = max(int(-p[1]) for p in pos) + 1 if pos else 1
    max_parts = max((min(len(n.get("parts") or []), _MAX_DRAWN_PARTS + 1) for n in nodes),
                    default=0)
    row_h = _BOX_H + max_parts * (_PART_H + _GAP) + 0.45
    for i, (node, (cx, cy)) in enumerate(zip(nodes, pos)):
        y_top = cy * row_h
        v = vals.get(node["id"])
        ink = box(cx - _BOX_W / 2, y_top - _BOX_H, cx + _BOX_W / 2, y_top, v, 1.6)
        is_input = node.get("kind") == "input"
        label = f"image {node['shape'][1]}²" if is_input else short(node["id"])
        fig.add_annotation(x=cx, y=y_top - _BOX_H / 2, text=f"<b>{label}</b>", showarrow=False,
                           font={"size": 10, "color": ink})
        if is_input:
            info = [f"<b>Input</b>: {' × '.join(map(str, node['shape']))} image"]
        else:
            info = [f"<b>{label}</b> · {KIND_LABEL.get(node.get('kind'), node.get('kind'))}",
                    f"{node.get('cls')} · {_fmt_params(node.get('params'))} params"]
            if node.get("shape"):
                info.append(f"output {' × '.join(map(str, node['shape']))} per image")
            if node.get("heads"):
                info.append(f"{node['heads']} attention heads")
            if node.get("tokens"):
                info.append("with " + ", ".join(node["tokens"]))
            info.append(f"{title}: {_fmt(v)}")
        hx.append(cx), hy.append(y_top - _BOX_H / 2), htext.append("<br>".join(info))
        hcolor.append(v)
        parts = node.get("parts") or []
        if len(parts) > _MAX_DRAWN_PARTS:
            p_top = y_top - _BOX_H - _GAP - _MAX_DRAWN_PARTS * (_PART_H + _GAP)
            fig.add_annotation(x=cx, y=p_top - _PART_H / 2, showarrow=False,
                               text=f"+{len(parts) - _MAX_DRAWN_PARTS} more",
                               font={"size": 8, "color": theme.MUTED})
        for j, part in enumerate(parts[:_MAX_DRAWN_PARTS]):
            p_top = y_top - _BOX_H - _GAP - j * (_PART_H + _GAP)
            pv = vals.get(part["id"])
            ink = box(cx - _BOX_W / 2 + 0.06, p_top - _PART_H, cx + _BOX_W / 2 - 0.06, p_top, pv)
            fig.add_annotation(x=cx, y=p_top - _PART_H / 2, text=part.get("label", ""),
                               showarrow=False, font={"size": 8, "color": ink})
            hx.append(cx), hy.append(p_top - _PART_H / 2)
            htext.append(f"<b>{label}.{part.get('label')}</b><br>{part.get('cls')} · "
                         f"{_fmt_params(part.get('params'))} params<br>{title}: {_fmt(pv)}")
            hcolor.append(pv)
        if i + 1 < len(nodes):                       # arrow to the next node
            nx, ny = pos[i + 1]
            same_row = ny == cy
            ax, ay = (cx + _BOX_W / 2, y_top - _BOX_H / 2) if same_row and nx > cx else \
                (cx - _BOX_W / 2, y_top - _BOX_H / 2) if same_row else (cx, y_top - _BOX_H)
            tx, ty = (nx - _BOX_W / 2, ny * row_h - _BOX_H / 2) if same_row and nx > cx else \
                (nx + _BOX_W / 2, ny * row_h - _BOX_H / 2) if same_row else (nx, ny * row_h)
            if not same_row:
                ay = y_top - _BOX_H - max_parts * (_PART_H + _GAP) - 0.05
            fig.add_annotation(x=tx, y=ty, ax=ax, ay=ay, xref="x", yref="y", axref="x",
                               ayref="y", showarrow=True, arrowhead=2, arrowsize=1,
                               arrowwidth=1.2, arrowcolor=theme.MUTED, text="")
    # Invisible markers carry the hover; a dummy trace draws the colour bar.
    fig.add_trace(go.Scatter(x=hx, y=hy, mode="markers", text=htext, hoverinfo="text",
                             marker={"size": 18, "opacity": 0}, showlegend=False))
    ticks = list(range(int(np.floor(lo)), int(np.ceil(hi)) + 1)) if log else None
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
        marker={"colorscale": _SCALE, "cmin": lo, "cmax": hi, "color": [lo], "showscale": True,
                "colorbar": {"title": "log10" if log else "", "thickness": 12,
                             **({"tickvals": ticks, "ticktext": [f"1e{t}" for t in ticks]}
                                if ticks else {})}}))
    n_cols = min(len(nodes), _PER_ROW)
    fig.update_xaxes(visible=False, range=[-0.6, n_cols - 0.4])
    fig.update_yaxes(visible=False, range=[-(n_rows - 1) * row_h - row_h + 0.3, 0.25],
                     scaleanchor=None)
    fig.update_layout(height=int(140 + 170 * n_rows * (row_h / 1.2)),
                      margin={"l": 10, "r": 10, "t": 30, "b": 10}, hovermode="closest")
    return fig


def render(c: InspectorCtx) -> None:
    state = c.state
    arch = getattr(state, "architecture", None) if state is not None else None
    acts = list(getattr(state, "activations", []) or []) if state is not None else []
    if not arch:
        st.info("No architecture description in this run. " + HINT)
        return
    nodes = _with_input(drawable_nodes(arch), arch)
    fam = {"vit": "Vision Transformer", "swin": "Swin (hierarchical transformer)",
           "cnn": "convolutional network"}.get(arch.get("family"), "model")
    total = sum(int(n.get("params") or 0) for n in arch.get("nodes") or [])
    st.caption(f"**{arch.get('model') or 'Model'}** — {fam}, {len(nodes) - 1} nodes, "
               f"{_fmt_params(total)} trainable parameters"
               + (f", input {arch['img_size']} px" if arch.get("img_size") else "")
               + ". Hover a box for details; the colour is the metric at the chosen sample.")

    metrics = [m for m in NODE_METRICS if m != "entropy" or arch.get("family") in ("vit", "swin")]
    col_m, col_s = st.columns([2, 3])
    metric = col_m.selectbox("Colour by", metrics, key="insp_arch_metric",
                             format_func=lambda m: NODE_METRICS[m][0])
    label, source, log = NODE_METRICS[metric]
    pts = samples(acts)
    if not pts:
        st.info("The architecture is known but no batch has been sampled yet.")
        _show(_diagram(nodes, {}, metric, log, label), "insp_arch_empty")
        return
    if len(pts) > 1:
        idx = col_s.select_slider(
            "Sample (epoch · batch)", options=list(range(len(pts))), value=len(pts) - 1,
            format_func=lambda i: f"epoch {pts[i][0]} · batch {pts[i][1]}",
            key="insp_arch_sample",
            help="The latest sample is shown while the run trains; move it to go back in time.")
    else:
        idx = 0
    act = acts[idx]
    ep, b = pts[idx]
    lay = nearest_layers(getattr(state, "layers", []) or [], ep, b)
    vals = values(metric, act, lay)
    if source == "layers" and not vals:
        st.caption("No `layers` event for this sample (needs `monitor.layers: true`).")
    _show(_diagram(nodes, vals, metric, log, label), "insp_arch_diagram")

    findings = diagnose(arch, act, lay)
    if findings:
        st.markdown("##### Reading of this sample")
        for level, msg in findings:
            st.markdown(f"{_TAG.get(level, '')} · {msg}")

    st.markdown("---")
    left, right = st.columns([3, 2])
    with left:
        ids = [n["id"] for n in nodes]
        events = as_layer_events(acts, metric, ids) if source == "activations" else [
            {"epoch": e.get("epoch"), "batch": e.get("batch"),
             "groups": [g for g in e.get("groups") or [] if g.get("name") in ids]}
            for e in getattr(state, "layers", []) or []]
        x, groups, z = layer_matrix(events, metric)
        if groups:
            zz = np.log10(np.where(z > 0, z, np.nan)) if log else z
            fig = go.Figure(go.Heatmap(
                x=x, y=[short(g) for g in groups], z=zz, colorscale=_SCALE, customdata=z,
                hovertemplate="%{y}<br>epoch %{x:.2f}<br>%{customdata:.3e}<extra></extra>",
                colorbar={"title": "log10" if log else "", "thickness": 10}))
            fig.update_layout(height=max(240, 22 * len(groups) + 110),
                              title={"text": f"{label} over training"}, xaxis_title="epoch",
                              yaxis_autorange="reversed", margin={"l": 90})
            _show(fig, "insp_arch_time")
    with right:
        blocks, ent = entropy_matrix(act)
        if blocks:
            fig = go.Figure(go.Heatmap(
                z=ent, y=blocks, x=[f"h{h}" for h in range(ent.shape[1])], zmin=0, zmax=1,
                colorscale="RdBu", hovertemplate="%{y} %{x}<br>entropy %{z:.3f}<extra></extra>",
                colorbar={"title": "0-1", "thickness": 10}))
            fig.update_layout(height=max(240, 22 * len(blocks) + 110),
                              title={"text": "Attention entropy per head"},
                              yaxis_autorange="reversed", margin={"l": 80})
            _show(fig, "insp_arch_entropy")
            st.caption("1 = the head spreads its attention over all tokens (of its window, in "
                       "Swin); near 0 = it looks at a single token (collapse). One image: 64 "
                       "queries (ViT) or 16 windows (Swin).")
        else:
            st.caption("Attention entropy is measured for ViT and Swin attention (timm); this "
                       "model has none, or the sample has no data.")
