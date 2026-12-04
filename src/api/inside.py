"""Datos de "Inside the model" (fase 2 de la web v2): estudio por capas, figura de la arquitectura,
atención, histogramas y alertas. Solo da forma JSON a lo que ya calculan ``src/analysis/layer_study``
y ``src/web`` (``architecture_view``, ``arch_figure``, ``inspector_data``); no calcula nada nuevo.
Cada función recibe el estado plegado de los eventos del run (``None`` si no los tiene) y degrada
con una razón legible cuando falta lo que necesita.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any

import numpy as np

from src.analysis import layer_study as ls
from src.api import schemas
from src.api.service import LAYER_METRICS, LayerMetric, _num
from src.web.arch_figure import FAMILY_LABEL, caption, render_svg
from src.web.architecture_view import (
    NODE_METRICS, UNIT_METRICS, block_count, diagnose, entropy_matrix, generic_rows,
    nearest_layers, samples, short, spec_of, stage_rows, values,
)
from src.web.events_reader import MAX_ALERTS, RunState
from src.web.inspector_data import alert_frame, histograms_for_epoch, thin_epochs

_RIDGE_EPOCHS = 14

# Text of each statistic of layer_study (the ones of the heatmaps keep the text of LAYER_METRICS).
_STEP = LayerMetric("step_norm", "Optimizer step size", "layers", True, False,
                    "Size of one optimizer step, ||dw|| = update ratio x weight norm. Under "
                    "layer-wise LR decay it should grow with depth, block by block.")
_BY_STUDY_KEY = {("attn_entropy" if m.key == "entropy" else m.key): m for m in LAYER_METRICS}
_BY_STUDY_KEY[ls.STEP] = _STEP

ENTROPY_HOW = ("Each row is an attention block and each column a head, from 0 (the head looks at "
               "a single token: collapse) to 1 (it spreads its attention over every token, or "
               "every token of its window in Swin). One image: 64 queries (ViT) or 16 windows "
               "(Swin).")
HISTOGRAM_HOW = ("Left, the distribution of one layer group at the chosen epoch. Right, the same "
                 "group epoch after epoch (first epoch at the bottom): a distribution that "
                 "widens or shifts shows the layer being rewritten; gradients that shrink to a "
                 "spike at zero show it stops learning.")


# What a hand-edited or truncated ``architecture`` event can raise while the figure is built.
_MALFORMED = (KeyError, TypeError, ValueError, AttributeError)


class BadParameter(ValueError):
    """A query parameter outside what the run offers (the route answers 422)."""


_OMITTED_NOTE = {
    "rel_update": "Blocks that change the shape of their input (downsampling, a wider stage) have "
                  "no residual update to compare, so they are not drawn.",
}


def _default_group(groups: list[str]) -> str:
    """The middle block (``blocks.N``, ``layers.N``, ``stages.N``, ``layerX.Y``) when there is
    one: the first group is usually a token or the stem, the least telling."""
    blocks = [g for g in groups if re.search(r"(^|\.)(blocks|layers|stages|layer\d+)\.\d+$", g)]
    return blocks[len(blocks) // 2] if blocks else groups[0]


def _events(state: RunState | None) -> list[dict[str, Any]]:
    return [] if state is None else [*state.layers, *state.activations]


def _grid(m: np.ndarray) -> list[list[float | None]]:
    return [[_num(v) for v in row] for row in m]


# ── Layer study ────────────────────────────────────────────────────────────────────────────

def epoch_maps(events: list[dict[str, Any]]) -> list[schemas.EpochMap]:
    out: list[schemas.EpochMap] = []
    for key in ls.ALL_METRICS:
        s = ls.series(events, key)
        if s.empty:
            continue
        epochs, mat = ls.epoch_matrix(s)
        if not np.isfinite(mat).any():
            continue
        first = 1 if 1 in epochs else int(epochs[0])
        moved = np.array([ls.change(s, first, int(e)) for e in epochs])
        meta = _BY_STUDY_KEY[key]
        log = key in ls.LOG_METRICS
        # A layer with no value at any epoch would be an empty row: leave it out and say so.
        has = np.isfinite(mat).any(axis=0)
        names = [short(n) for n in s.names]
        omitted = [n for n, h in zip(names, has) if not h]
        mat, moved = mat[:, has], moved[:, has]
        out.append(schemas.EpochMap(
            key=key, label=meta.label, log=log, unit_range=meta.unit_range,
            how_to_read=meta.how_to_read,
            change_label=f"log10 ratio vs epoch {first}" if log else f"difference vs epoch {first}",
            epochs=[int(e) for e in epochs], layers=[n for n, h in zip(names, has) if h],
            values=_grid(mat.T), change=_grid(moved.T), omitted_layers=omitted,
            omitted_note=_OMITTED_NOTE.get(key, "These layers have no value for this statistic.")
            if omitted else ""))
    return out


def _llrd_decay(state: RunState) -> float | None:
    cfg = (state.run_start or {}).get("config")
    train = cfg.get("training") if isinstance(cfg, dict) else None
    return _num(train.get("llrd_decay")) if isinstance(train, dict) else None


def _spec_family(state: RunState) -> str | None:
    arch = state.architecture
    spec = spec_of(arch) if arch else None
    return spec["family"] if spec else None


def llrd_study(state: RunState | None, events: list[dict[str, Any]]) -> schemas.LlrdStudy:
    def no(reason: str, decay: float | None = None) -> schemas.LlrdStudy:
        return schemas.LlrdStudy(applicable=False, reason=reason, decay=decay)

    if state is None or not state.layers:
        return no("This run has no layer events, so the step size per block is unknown.")
    decay = _llrd_decay(state)
    if decay is None or not ls.is_valid_decay(decay):
        return no("This run did not use layer-wise learning-rate decay (training.llrd_decay is "
                  "not set).", decay)
    family = _spec_family(state)
    if family != "vit":
        what = FAMILY_LABEL.get(family or "", "this network")
        return no(f"The check needs one parameter group per block, all of the same size, which "
                  f"only a ViT has. In {what} the groups are stages or blocks of very different "
                  "size, so the step size mixes the learning rate with the size of the group.",
                  decay)
    names, steps = ls.llrd_profile(events)
    chk = ls.llrd_check(events, decay)
    if chk is None:
        return no("Fewer than three blocks with a positive step size: nothing to fit.", decay)
    x = np.arange(len(steps), dtype=float)
    measured = np.log10(steps)
    schedule = measured.mean() + chk.expected * (x - x.mean())
    return schemas.LlrdStudy(
        applicable=True, decay=decay, blocks=[short(n) for n in names],
        measured=[float(v) for v in measured], schedule=[float(v) for v in schedule],
        slope=_num(chk.slope), expected=_num(chk.expected), fraction=_num(chk.fraction),
        r2=_num(chk.r2),
        sentence=f"Step size follows {chk.fraction:.0%} of the LLRD schedule (R² {ls.fmt_fixed(chk.r2)}).")


def layer_study(run_id: str, state: RunState | None) -> schemas.LayerStudy:
    events = _events(state)
    readings = [schemas.Reading(code=r.code, level=r.level, message=r.message, value=_num(r.value))
                for r in ls.readings(events)]
    return schemas.LayerStudy(run_id=run_id, maps=epoch_maps(events),
                              llrd=llrd_study(state, events), readings=readings)


# ── Architecture figure ────────────────────────────────────────────────────────────────────

def _sample_points(pts: list[tuple[int, int]]) -> list[schemas.SamplePoint]:
    return [schemas.SamplePoint(epoch=e, batch=b) for e, b in pts]


def arch_metrics(arch: dict[str, Any]) -> list[schemas.ArchMetric]:
    keys = [k for k in NODE_METRICS if k != "entropy" or arch.get("family") in ("vit", "swin")]
    return [schemas.ArchMetric(key=k, label=NODE_METRICS[k][0], source=NODE_METRICS[k][1],
                               log=NODE_METRICS[k][2], unit_range=k in UNIT_METRICS)
            for k in keys]


def architecture_view(state: RunState | None, metric: str | None, sample: int | None,
                      block: int | None, dark: bool = False) -> schemas.ArchitectureView:
    arch = state.architecture if state is not None else None
    if not arch:
        return schemas.ArchitectureView(
            available=False,
            reason="This run has no architecture description. It needs the monitor (monitor.enabled) "
                   "with monitor.architecture on, which samples one training batch every "
                   "training.log_batch_every batches.")
    malformed = False
    try:
        spec = spec_of(arch)
        n_blocks = block_count(spec) if spec else 0
    except _MALFORMED:                  # a corrupt spec in the events file must not give a 500
        spec, n_blocks, malformed = None, 0, True
    metrics = arch_metrics(arch)
    chosen = metric or metrics[0].key
    if chosen not in {m.key for m in metrics}:
        raise BadParameter(f"unknown metric {chosen!r}")
    label, source, log = NODE_METRICS[chosen]
    acts = list(state.activations)
    pts = samples(acts)
    idx = len(pts) - 1 if sample is None else sample
    if pts and not 0 <= idx < len(pts):
        raise BadParameter(f"sample {sample} out of range (0-{len(pts) - 1})")
    act = acts[idx] if pts else None
    lay = nearest_layers(state.layers, *pts[idx]) if pts else None
    vals = values(chosen, act, lay) if pts else {}
    if block is not None and not 0 <= block < max(n_blocks, 1):
        raise BadParameter(f"block {block} out of range")
    used = (n_blocks - 1 if block is None else block) if n_blocks >= 2 else None
    note = None
    if not pts:
        note = "The architecture is known but no batch has been sampled yet."
    elif source == "layers" and not vals:
        note = "No layers event for this sample (it needs monitor.layers)."
    svg, rows = None, None
    if spec is not None:
        unit = chosen in UNIT_METRICS
        try:
            svg = render_svg(spec, vals or None, log=log, label=label, theme="inherit", block=used,
                             vmin=0.0 if unit else None, vmax=1.0 if unit else None,
                             palette="blue-dark" if dark else "blue")
            rows = stage_rows(spec)
        except _MALFORMED:
            svg, spec, malformed = None, None, True
    if rows is None:
        try:
            rows = generic_rows(arch)
        except _MALFORMED:
            rows = []
    table = [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows]
    if malformed:
        note = ("The formal specification of the network recorded in this run is malformed, so "
                "the figure cannot be drawn: only the generic table of modules is shown. "
                + (note or "")).strip()
    elif spec is None:
        note = ("This run has no formal specification of the network (it was recorded before the "
                "figure existed, or building it failed): only the generic table of modules is "
                "shown. " + (note or "")).strip()
    try:
        cap = caption(arch, spec)
        findings = [schemas.Finding(level=lv, message=m) for lv, m in diagnose(arch, act, lay)]
    except _MALFORMED:
        cap, findings = "", []
        note = ((note or "") + " The architecture description of this run is malformed: its "
                "caption and findings are left out.").strip()
    return schemas.ArchitectureView(
        available=True, model=arch.get("model"), caption=cap,
        has_spec=spec is not None, samples=_sample_points(pts), sample=idx if pts else None,
        metrics=metrics, metric=chosen, n_blocks=n_blocks, block=used, note=note, svg=svg,
        table=table,
        findings=findings)


def attention_view(state: RunState | None, sample: int | None) -> schemas.AttentionEntropy:
    acts = list(state.activations) if state is not None else []
    pts = samples(acts)
    if not pts:
        return schemas.AttentionEntropy(
            available=False, reason="This run has no activation samples (they need the monitor).")
    idx = len(acts) - 1 if sample is None else sample      # samples() is one per event
    if not 0 <= idx < len(acts):
        raise BadParameter(f"sample {sample} out of range (0-{len(acts) - 1})")
    blocks, z = entropy_matrix(acts[idx])
    if not blocks:
        return schemas.AttentionEntropy(
            available=False, samples=_sample_points(pts), sample=idx,
            reason="Attention entropy is measured for the attention of ViT and Swin (timm); this "
                   "model has none, or the sample has no data.")
    return schemas.AttentionEntropy(
        available=True, samples=_sample_points(pts), sample=idx, blocks=blocks,
        heads=int(z.shape[1]), z=_grid(z), how_to_read=ENTROPY_HOW)


# ── Histograms ─────────────────────────────────────────────────────────────────────────────

def histograms_view(run_id: str, state: RunState | None, kind: str | None, group: str | None
                    ) -> schemas.RunHistograms:
    by_kind = {} if state is None else {k: h for k, h in (("weights", state.histograms),
                                                          ("gradients", state.grad_histograms)) if h}
    if not by_kind:
        return schemas.RunHistograms(run_id=run_id, kinds=[])
    chosen = kind or next(iter(by_kind))
    if chosen not in by_kind:
        raise BadParameter(f"this run has no {chosen!r} histograms")
    hist = by_kind[chosen]
    per_epoch = {e: histograms_for_epoch(hist, e) for e in sorted(hist)}
    per_epoch = {e: g for e, g in per_epoch.items() if g}
    if not per_epoch:
        return schemas.RunHistograms(run_id=run_id, kinds=list(by_kind))
    epochs = list(per_epoch)
    groups = list(per_epoch[epochs[-1]])
    # The groups are shown without the ``backbone.`` prefix; the query takes either spelling.
    by_shown = {short(n): n for n in groups}
    if group is not None and group not in by_shown and group not in groups:
        raise BadParameter(f"unknown group {group!r}")
    g = by_shown.get(group, group) if group is not None else _default_group(groups)
    series = [schemas.HistogramEpoch(epoch=e, edges=[float(v) for v in per_epoch[e][g][0]],
                                     counts=[float(v) for v in per_epoch[e][g][1]])
              for e in epochs if g in per_epoch[e]]
    return schemas.RunHistograms(
        run_id=run_id, kinds=list(by_kind), how_to_read=HISTOGRAM_HOW,
        data=schemas.HistogramSet(kind=chosen, groups=[short(n) for n in groups], group=short(g),
                                  epochs=[s.epoch for s in series],
                                  ridge_epochs=thin_epochs([s.epoch for s in series], _RIDGE_EPOCHS),
                                  series=series))


# ── Alerts ─────────────────────────────────────────────────────────────────────────────────

def _int(v: float) -> int | None:
    return None if isinstance(v, float) and math.isnan(v) else int(v)


def _is_nat(t: Any) -> bool:
    """pandas' missing timestamp (NaT) has no ``timestamp()`` worth calling."""
    return type(t).__name__ == "NaTType"


def _iso(t: Any) -> str | None:
    return None if t is None or (isinstance(t, float) and math.isnan(t)) or _is_nat(t) else (
        datetime.fromtimestamp(t.timestamp(), timezone.utc).isoformat(timespec="seconds"))


def alerts_view(run_id: str, state: RunState | None, summary: list[str]) -> schemas.RunAlerts:
    df = alert_frame(state.alerts if state is not None else [])
    rows = [schemas.AlertRow(
        time=_iso(r.time), level=r.level, code=r.code,
        group=short(r.group) if isinstance(r.group, str) else r.group, epoch=_int(r.epoch),
        batch=_int(r.batch), value=_num(r.value), threshold=_num(r.threshold), message=r.message)
        for r in df.itertuples()]
    n_crit = sum(r.level == "critical" for r in rows)
    return schemas.RunAlerts(run_id=run_id, summary=summary, n_critical=n_crit,
                             n_warning=len(rows) - n_crit, kept=MAX_ALERTS, alerts=rows)
