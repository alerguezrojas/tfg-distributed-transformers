"""Architecture sub-view: the formal figure of the network, coloured by what each part does.

The figure is the one of the paper of each family (ViT, Swin, ConvNeXt, ResNet, EfficientNet),
drawn from the ``spec`` the monitor reads off the real model (``src/web/arch_figure.py``); below
it, the table by stage with the measured output shapes. The colour is the chosen metric at the
chosen sample (by default the latest, refreshed while the run trains); a stack "x L" gets a strip
with one cell per block. Then the same metric over time for every node, the attention entropy of
every head and a plain reading of the sample. A run without ``spec`` gets the table of nodes.
Data: ``architecture`` / ``activations`` / ``layers`` events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.web.arch_figure import FAMILY_LABEL, render_svg
from src.web.architecture_view import (
    NODE_METRICS, UNIT_METRICS, as_layer_events, block_count, diagnose, drawable_nodes, entropy_matrix,
    fmt_params, generic_rows, nearest_layers, samples, short, spec_of, stage_rows, values,
)
from src.web.inspector_data import layer_matrix
from src.web.tabs.inspector._common import InspectorCtx
from src.web.ui import theme
from src.web.ui.charts import _show, epoch_axis

HINT = ("The architecture view needs the monitor (`--monitor` or `monitor.enabled: true`) with "
        "`monitor.architecture: true` (the default). It samples one training batch every "
        "`training.log_batch_every` batches.")
NO_SPEC = ("This run has no formal specification of the network (it was recorded before the "
           "figure existed, or building it failed): only the generic table of modules is shown. "
           "`paravit arch --model <name>` draws the figure of any timm model.")
_SCALE = "Viridis"
_TAG = {"ok": ":green[**OK**]", "info": ":blue[**Note**]", "warn": ":orange[**Warning**]"}


def _figure(spec: dict, vals: dict | None, metric: str, log: bool, label: str,
            block: int | None = None) -> None:
    mode = theme.current_mode()
    unit = metric in UNIT_METRICS
    svg = render_svg(spec, vals or None, log=log, label=label, theme=mode, block=block,
                     vmin=0.0 if unit else None, vmax=1.0 if unit else None)
    st.image(svg, width="stretch")


def _show_architecture(spec: dict | None, arch: dict, vals: dict | None = None,
                       metric: str = "", log: bool = False, label: str = "",
                       block: int | None = None) -> None:
    """The figure (static or coloured) and the table below it; a run without ``spec`` only gets
    the generic table of its nodes."""
    if spec is not None:
        _figure(spec, vals, metric, log, label, block)
        rows = stage_rows(spec)
    else:
        rows = generic_rows(arch)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _caption(arch: dict, spec: dict | None) -> None:
    total = sum(int(n.get("params") or 0) for n in arch.get("nodes") or [])
    fam = FAMILY_LABEL.get(spec["family"], "model") if spec else "model"
    text = (f"**{arch.get('model') or 'Model'}**, {fam}, {fmt_params(total)} trainable parameters"
            + (f", input {arch['img_size']} px" if arch.get("img_size") else ""))
    if spec:
        text += (". The figure follows the paper of the family and is read off the real model. "
                 "The colour is the metric at the chosen sample.")
    st.caption(text + ("" if spec else "."))
    if spec is None:
        st.info(NO_SPEC)


def _pick_sample(col, pts: list) -> int:
    if len(pts) < 2:
        return 0
    return col.select_slider(
        "Sample (epoch, batch)", options=list(range(len(pts))), value=len(pts) - 1,
        format_func=lambda i: f"epoch {pts[i][0]}, batch {pts[i][1]}", key="insp_arch_sample",
        help="The latest sample is shown while the run trains; move it to go back in time.")


def _pick_block(col, spec: dict | None) -> int | None:
    n_blocks = block_count(spec) if spec else 0
    if n_blocks < 2:
        return None
    return col.select_slider(
        "Block", options=list(range(1, n_blocks + 1)), value=n_blocks, key="insp_arch_block",
        help="Block whose values colour the detail of the block (norm, attention, MLP). "
             "The stack shows every block.") - 1


def _findings(arch: dict, act: dict, lay: dict | None) -> None:
    findings = diagnose(arch, act, lay)
    if not findings:
        return
    st.markdown("##### Reading of this sample")
    for level, msg in findings:
        st.markdown(f"{_TAG.get(level, '')} {msg}")


def _time_heatmap(state, acts: list, nodes: list, metric: str, label: str, source: str,
                  log: bool) -> None:
    ids = [n["id"] for n in nodes]
    if source == "activations":
        events = as_layer_events(acts, metric, ids)
    else:
        events = [{"epoch": e.get("epoch"), "batch": e.get("batch"),
                   "groups": [g for g in e.get("groups") or [] if g.get("name") in ids]}
                  for e in getattr(state, "layers", []) or []]
    x, groups, z = layer_matrix(events, metric)
    if not groups:
        return
    zz = np.log10(np.where(z > 0, z, np.nan)) if log else z
    fig = go.Figure(go.Heatmap(
        x=x, y=[short(g) for g in groups], z=zz, colorscale=_SCALE, customdata=z,
        hovertemplate="%{y}<br>epoch %{x:.2f}<br>%{customdata:.3e}<extra></extra>",
        colorbar={"title": "log10" if log else "", "thickness": 10}))
    fig.update_layout(height=max(240, 22 * len(groups) + 110),
                      title={"text": f"{label} over training"}, xaxis_title="epoch",
                      yaxis_autorange="reversed", margin={"l": 90})
    fig.update_xaxes(**epoch_axis(x))
    _show(fig, "insp_arch_time")


def _entropy_heatmap(act: dict) -> None:
    blocks, ent = entropy_matrix(act)
    if not blocks:
        st.caption("Attention entropy is measured for ViT and Swin attention (timm); this "
                   "model has none, or the sample has no data.")
        return
    fig = go.Figure(go.Heatmap(
        z=ent, y=blocks, x=[f"h{h}" for h in range(ent.shape[1])], zmin=0, zmax=1,
        colorscale="RdBu", hovertemplate="%{y} %{x}<br>entropy %{z:.3f}<extra></extra>",
        colorbar={"title": "0-1", "thickness": 10}))
    fig.update_layout(height=max(240, 22 * len(blocks) + 110),
                      title={"text": "Attention entropy per head"}, yaxis_autorange="reversed",
                      margin={"l": 80})
    _show(fig, "insp_arch_entropy")
    st.caption("1 = the head spreads its attention over all tokens (of its window, in "
               "Swin); near 0 = it looks at a single token (collapse). One image: 64 "
               "queries (ViT) or 16 windows (Swin).")


def render(c: InspectorCtx) -> None:
    state = c.state
    arch = getattr(state, "architecture", None) if state is not None else None
    acts = list(getattr(state, "activations", []) or []) if state is not None else []
    if not arch:
        st.info("No architecture description in this run. " + HINT)
        return
    spec = spec_of(arch)
    _caption(arch, spec)
    metrics = [m for m in NODE_METRICS if m != "entropy" or arch.get("family") in ("vit", "swin")]
    col_m, col_s, col_b = st.columns([2, 3, 2])
    metric = col_m.selectbox("Colour by", metrics, key="insp_arch_metric",
                             format_func=lambda m: NODE_METRICS[m][0])
    label, source, log = NODE_METRICS[metric]
    pts = samples(acts)
    if not pts:
        st.info("The architecture is known but no batch has been sampled yet.")
        _show_architecture(spec, arch)
        return
    idx = _pick_sample(col_s, pts)
    act = acts[idx]
    lay = nearest_layers(getattr(state, "layers", []) or [], *pts[idx])
    vals = values(metric, act, lay)
    if source == "layers" and not vals:
        st.caption("No `layers` event for this sample (needs `monitor.layers: true`).")
    _show_architecture(spec, arch, vals, metric, log, label, _pick_block(col_b, spec))
    _findings(arch, act, lay)
    st.markdown("---")
    left, right = st.columns([3, 2])
    with left:
        _time_heatmap(state, acts, drawable_nodes(arch), metric, label, source, log)
    with right:
        _entropy_heatmap(act)
