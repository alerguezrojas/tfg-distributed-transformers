"""Datos de "Inside the model" (fase 2 de la web v2): estudio por capas, figura de la arquitectura,
atención, histogramas y alertas. Solo da forma JSON a lo que ya calculan ``src/analysis/layer_study``
y de ``src/views`` y ``src/runs`` (``architecture_view``, ``arch_figure``, ``inspector_data``); no calcula nada nuevo.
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
from src.api import inside_schemas
from src.api.service import LAYER_METRICS, LayerMetric, _num
from src.views.arch_figure import FAMILY_LABEL, caption, render_svg
from src.views.architecture_view import (
    NODE_METRICS, UNIT_METRICS, block_count, diagnose, entropy_matrix, generic_rows,
    nearest_layers, node_label, samples, short, spec_of, stage_rows, values,
)
from src.runs.events_reader import MAX_ALERTS, RunState
from src.i18n import pct as pct_text, tr
from src.runs.inspector_data import alert_frame, histograms_for_epoch, thin_epochs

_RIDGE_EPOCHS = 14

# Text of each statistic of layer_study (the ones of the heatmaps keep the text of LAYER_METRICS).
_STEP = LayerMetric("step_norm", "Optimizer step size", "layers", True, False,
                    "Size of one optimizer step, ||dw|| = update ratio x weight norm. Under "
                    "layer-wise LR decay it should grow with depth, block by block.",
                    "Tamaño del paso del optimizador",
                    "Tamaño de un paso del optimizador, ||dw|| = ratio de actualización x norma de "
                    "los pesos. Con decaimiento del learning rate por capas (LLRD) debería crecer "
                    "con la profundidad, bloque a bloque.")
_BY_STUDY_KEY = {("attn_entropy" if m.key == "entropy" else m.key): m for m in LAYER_METRICS}
_BY_STUDY_KEY[ls.STEP] = _STEP

_ENTROPY_HOW_EN = ("Each row is an attention block and each column a head, from 0 (the head looks at "
               "a single token: collapse) to 1 (it spreads its attention over every token, or "
               "every token of its window in Swin). One image: 64 queries (ViT) or 16 windows "
               "(Swin).")
_HISTOGRAM_HOW_EN = ("Left, the distribution of one layer group at the chosen epoch. Right, the same "
                 "group epoch after epoch (first epoch at the bottom): a distribution that "
                 "widens or shifts shows the layer being rewritten; gradients that shrink to a "
                 "spike at zero show it stops learning.")

_ENTROPY_HOW_ES = ("Cada fila es un bloque de atención y cada columna una cabeza, de 0 (la cabeza "
                   "mira a un solo token: colapso) a 1 (reparte la atención entre todos los "
                   "tokens, o entre todos los de su ventana en Swin). Una sola imagen: 64 queries "
                   "(ViT) o 16 ventanas (Swin).")
_HISTOGRAM_HOW_ES = ("A la izquierda, la distribución de un grupo de capas en la época elegida. A "
                     "la derecha, el mismo grupo época tras época (la primera abajo): una "
                     "distribución que se ensancha o se desplaza indica que la capa se está "
                     "reescribiendo; unos gradientes que se reducen a un pico en cero indican que "
                     "deja de aprender.")


# What a hand-edited or truncated ``architecture`` event can raise while the figure is built.
_MALFORMED = (KeyError, TypeError, ValueError, AttributeError)


class BadParameter(ValueError):
    """A query parameter outside what the run offers (the route answers 422)."""


_OMITTED_NOTE = {
    "rel_update": ("Blocks that change the shape of their input (downsampling, a wider stage) "
                   "have no residual update to compare, so they are not drawn.",
                   "Los bloques que cambian la forma de su entrada (reducción de resolución, una "
                   "etapa más ancha) no tienen actualización residual con la que comparar, así "
                   "que no se dibujan."),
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

def epoch_maps(events: list[dict[str, Any]]) -> list[inside_schemas.EpochMap]:
    out: list[inside_schemas.EpochMap] = []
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
        out.append(inside_schemas.EpochMap(
            key=key, label=meta.label, log=log, unit_range=meta.unit_range,
            how_to_read=meta.how_to_read,
            change_label=(tr("log10 ratio vs epoch {e}", "log10 del cociente respecto a la época {e}", e=first)
                          if log else tr("difference vs epoch {e}", "diferencia respecto a la época {e}", e=first)),
            epochs=[int(e) for e in epochs], layers=[n for n, h in zip(names, has) if h],
            values=_grid(mat.T), change=_grid(moved.T), omitted_layers=omitted,
            omitted_note=tr(*_OMITTED_NOTE.get(key, (
                "These layers have no value for this statistic.",
                "Estas capas no tienen valor para esta estadística."))) if omitted else ""))
    return out


def _llrd_decay(state: RunState) -> float | None:
    cfg = (state.run_start or {}).get("config")
    train = cfg.get("training") if isinstance(cfg, dict) else None
    return _num(train.get("llrd_decay")) if isinstance(train, dict) else None


def _spec_family(state: RunState) -> str | None:
    arch = state.architecture
    spec = spec_of(arch) if arch else None
    return spec["family"] if spec else None


def llrd_study(state: RunState | None, events: list[dict[str, Any]]) -> inside_schemas.LlrdStudy:
    def no(reason: str, decay: float | None = None) -> inside_schemas.LlrdStudy:
        return inside_schemas.LlrdStudy(applicable=False, reason=reason, decay=decay)

    if state is None or not state.layers:
        return no(tr("This run has no layer events, so the step size per block is unknown.",
                     "Este run no tiene eventos por capa, así que se desconoce el tamaño del paso "
                     "de cada bloque."))
    decay = _llrd_decay(state)
    if decay is None or not ls.is_valid_decay(decay):
        return no(tr("This run did not use layer-wise learning-rate decay (training.llrd_decay is "
                     "not set).", "Este run no usó decaimiento del learning rate por capas "
                     "(`training.llrd_decay` no está definido)."), decay)
    family = _spec_family(state)
    if family != "vit":
        what = FAMILY_LABEL.get(family or "", tr("this network", "esta red"))
        return no(tr("The check needs one parameter group per block, all of the same size, which "
                     "only a ViT has. In {what} the groups are stages or blocks of very different "
                     "size, so the step size mixes the learning rate with the size of the group.",
                     "La comprobación necesita un grupo de parámetros por bloque, todos del mismo "
                     "tamaño, algo que solo tiene un ViT. En {what} los grupos son etapas o "
                     "bloques de tamaños muy distintos, así que el tamaño del paso mezcla el "
                     "learning rate con el tamaño del grupo.", what=what), decay)
    names, steps = ls.llrd_profile(events)
    chk = ls.llrd_check(events, decay)
    if chk is None:
        return no(tr("Fewer than three blocks with a positive step size: nothing to fit.",
                     "Hay menos de tres bloques con un tamaño de paso positivo: no hay nada que "
                     "ajustar."), decay)
    x = np.arange(len(steps), dtype=float)
    measured = np.log10(steps)
    schedule = measured.mean() + chk.expected * (x - x.mean())
    return inside_schemas.LlrdStudy(
        applicable=True, decay=decay, blocks=[short(n) for n in names],
        measured=[float(v) for v in measured], schedule=[float(v) for v in schedule],
        slope=_num(chk.slope), expected=_num(chk.expected), fraction=_num(chk.fraction),
        r2=_num(chk.r2),
        sentence=tr("Step size follows {f} of the LLRD schedule (R² {r2}).",
                    "El tamaño del paso sigue el {f} de lo que prevé el LLRD (R² {r2}).",
                    f=pct_text(f"{100 * chk.fraction:.0f}"), r2=ls.fmt_fixed(chk.r2)))


def layer_study(run_id: str, state: RunState | None) -> inside_schemas.LayerStudy:
    events = _events(state)
    readings = [inside_schemas.Reading(code=r.code, level=r.level, message=r.message, value=_num(r.value))
                for r in ls.readings(events)]
    return inside_schemas.LayerStudy(run_id=run_id, maps=epoch_maps(events),
                              llrd=llrd_study(state, events), readings=readings)


# ── Architecture figure ────────────────────────────────────────────────────────────────────

def _sample_points(pts: list[tuple[int, int]]) -> list[inside_schemas.SamplePoint]:
    return [inside_schemas.SamplePoint(epoch=e, batch=b) for e, b in pts]


def arch_metrics(arch: dict[str, Any]) -> list[inside_schemas.ArchMetric]:
    keys = [k for k in NODE_METRICS if k != "entropy" or arch.get("family") in ("vit", "swin")]
    return [inside_schemas.ArchMetric(key=k, label=node_label(k), source=NODE_METRICS[k][1],
                               log=NODE_METRICS[k][2], unit_range=k in UNIT_METRICS)
            for k in keys]


def architecture_view(state: RunState | None, metric: str | None, sample: int | None,
                      block: int | None, dark: bool = False) -> inside_schemas.ArchitectureView:
    arch = state.architecture if state is not None else None
    if not arch:
        return inside_schemas.ArchitectureView(
            available=False,
            reason=tr("This run has no architecture description. It needs the monitor "
                      "(monitor.enabled) with monitor.architecture on, which samples one training "
                      "batch every training.log_batch_every batches.",
                      "Este run no tiene descripción de la arquitectura. Se necesita el monitor "
                      "(`monitor.enabled`) con `monitor.architecture` activado, que muestrea un "
                      "batch de entrenamiento cada `training.log_batch_every` batches."))
    malformed = False
    try:
        spec = spec_of(arch)
        n_blocks = block_count(spec) if spec else 0
    except _MALFORMED:                  # a corrupt spec in the events file must not give a 500
        spec, n_blocks, malformed = None, 0, True
    metrics = arch_metrics(arch)
    chosen = metric or metrics[0].key
    if chosen not in {m.key for m in metrics}:
        raise BadParameter(tr("unknown metric {m!r}", "métrica desconocida {m!r}", m=chosen))
    svg_label, source, log = NODE_METRICS[chosen]  # the formal figure stays in English
    acts = list(state.activations)
    pts = samples(acts)
    idx = len(pts) - 1 if sample is None else sample
    if pts and not 0 <= idx < len(pts):
        raise BadParameter(tr("sample {s} out of range (0-{n})", "muestra {s} fuera de rango (0-{n})",
                              s=sample, n=len(pts) - 1))
    act = acts[idx] if pts else None
    lay = nearest_layers(state.layers, *pts[idx]) if pts else None
    vals = values(chosen, act, lay) if pts else {}
    if block is not None and not 0 <= block < max(n_blocks, 1):
        raise BadParameter(tr("block {b} out of range", "bloque {b} fuera de rango", b=block))
    used = (n_blocks - 1 if block is None else block) if n_blocks >= 2 else None
    note = None
    if not pts:
        note = tr("The architecture is known but no batch has been sampled yet.",
                  "Se conoce la arquitectura, pero todavía no se ha muestreado ningún batch.")
    elif source == "layers" and not vals:
        note = tr("No layers event for this sample (it needs monitor.layers).",
                  "No hay evento `layers` para esta muestra (se necesita `monitor.layers`).")
    svg, rows = None, None
    if spec is not None:
        unit = chosen in UNIT_METRICS
        try:
            svg = render_svg(spec, vals or None, log=log, label=svg_label, theme="inherit", block=used,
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
        note = (tr("The formal specification of the network recorded in this run is malformed, so "
                   "the figure cannot be drawn: only the generic table of modules is shown. ",
                   "La especificación formal de la red guardada en este run está mal formada, así "
                   "que no se puede dibujar la figura: solo se muestra la tabla genérica de "
                   "módulos. ") + (note or "")).strip()
    elif spec is None:
        note = (tr("This run has no formal specification of the network (it was recorded before "
                   "the figure existed, or building it failed): only the generic table of modules "
                   "is shown. ",
                   "Este run no tiene especificación formal de la red (se registró antes de que "
                   "existiera la figura, o falló su construcción): solo se muestra la tabla "
                   "genérica de módulos. ") + (note or "")).strip()
    try:
        cap = caption(arch, spec)
        findings = [inside_schemas.Finding(level=lv, message=m) for lv, m in diagnose(arch, act, lay)]
    except _MALFORMED:
        cap, findings = "", []
        note = ((note or "") + " " + tr(
            "The architecture description of this run is malformed: its caption and findings are "
            "left out.", "La descripción de la arquitectura de este run está mal formada: se "
            "omiten su pie de figura y sus hallazgos.")).strip()
    return inside_schemas.ArchitectureView(
        available=True, model=arch.get("model"), caption=cap,
        has_spec=spec is not None, samples=_sample_points(pts), sample=idx if pts else None,
        metrics=metrics, metric=chosen, n_blocks=n_blocks, block=used, note=note, svg=svg,
        table=table,
        findings=findings)


def attention_view(state: RunState | None, sample: int | None) -> inside_schemas.AttentionEntropy:
    acts = list(state.activations) if state is not None else []
    pts = samples(acts)
    if not pts:
        return inside_schemas.AttentionEntropy(
            available=False, reason=tr("This run has no activation samples (they need the monitor).",
                                       "Este run no tiene muestras de activaciones (se necesita el monitor)."))
    idx = len(acts) - 1 if sample is None else sample      # samples() is one per event
    if not 0 <= idx < len(acts):
        raise BadParameter(tr("sample {s} out of range (0-{n})", "muestra {s} fuera de rango (0-{n})",
                              s=sample, n=len(acts) - 1))
    blocks, z = entropy_matrix(acts[idx])
    if not blocks:
        return inside_schemas.AttentionEntropy(
            available=False, samples=_sample_points(pts), sample=idx,
            reason=tr("Attention entropy is measured for the attention of ViT and Swin (timm); this "
                      "model has none, or the sample has no data.",
                      "La entropía de la atención se mide en la atención de ViT y Swin (timm); este "
                      "modelo no la tiene, o la muestra no tiene datos."))
    return inside_schemas.AttentionEntropy(
        available=True, samples=_sample_points(pts), sample=idx, blocks=blocks,
        heads=int(z.shape[1]), z=_grid(z), how_to_read=tr(_ENTROPY_HOW_EN, _ENTROPY_HOW_ES))


# ── Histograms ─────────────────────────────────────────────────────────────────────────────

def histograms_view(run_id: str, state: RunState | None, kind: str | None, group: str | None
                    ) -> inside_schemas.RunHistograms:
    by_kind = {} if state is None else {k: h for k, h in (("weights", state.histograms),
                                                          ("gradients", state.grad_histograms)) if h}
    if not by_kind:
        return inside_schemas.RunHistograms(run_id=run_id, kinds=[])
    chosen = kind or next(iter(by_kind))
    if chosen not in by_kind:
        raise BadParameter(tr("this run has no {k!r} histograms", "este run no tiene histogramas {k!r}", k=chosen))
    hist = by_kind[chosen]
    per_epoch = {e: histograms_for_epoch(hist, e) for e in sorted(hist)}
    per_epoch = {e: g for e, g in per_epoch.items() if g}
    if not per_epoch:
        return inside_schemas.RunHistograms(run_id=run_id, kinds=list(by_kind))
    epochs = list(per_epoch)
    groups = list(per_epoch[epochs[-1]])
    # The groups are shown without the ``backbone.`` prefix; the query takes either spelling.
    by_shown = {short(n): n for n in groups}
    if group is not None and group not in by_shown and group not in groups:
        raise BadParameter(tr("unknown group {g!r}", "grupo desconocido {g!r}", g=group))
    g = by_shown.get(group, group) if group is not None else _default_group(groups)
    series = [inside_schemas.HistogramEpoch(epoch=e, edges=[float(v) for v in per_epoch[e][g][0]],
                                     counts=[float(v) for v in per_epoch[e][g][1]])
              for e in epochs if g in per_epoch[e]]
    return inside_schemas.RunHistograms(
        run_id=run_id, kinds=list(by_kind), how_to_read=tr(_HISTOGRAM_HOW_EN, _HISTOGRAM_HOW_ES),
        data=inside_schemas.HistogramSet(kind=chosen, groups=[short(n) for n in groups], group=short(g),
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


def alerts_view(run_id: str, state: RunState | None, summary: list[str]) -> inside_schemas.RunAlerts:
    df = alert_frame(state.alerts if state is not None else [])
    rows = [inside_schemas.AlertRow(
        time=_iso(r.time), level=r.level, code=r.code,
        group=short(r.group) if isinstance(r.group, str) else r.group, epoch=_int(r.epoch),
        batch=_int(r.batch), value=_num(r.value), threshold=_num(r.threshold), message=r.message)
        for r in df.itertuples()]
    n_crit = sum(r.level == "critical" for r in rows)
    return inside_schemas.RunAlerts(run_id=run_id, summary=summary, n_critical=n_crit,
                             n_warning=len(rows) - n_crit, kept=MAX_ALERTS, alerts=rows)
