"""Per-layer study of a run from its event stream (``activations`` and ``layers`` events).

Pure (NumPy, no torch, no I/O): it takes the already parsed events of one run. The
architecture monitor (``src/training/architecture_monitor.py``) writes an ``activations`` event
per captured batch, with ``act_rms``, ``grad_rms``, ``rel_update`` and ``eff_rank_frac`` per
block or stage and the entropy of every attention head; the layer hooks write a ``layers``
event with ``grad_norm``, ``weight_norm`` and ``update_ratio`` per parameter group. Here those
become layer x time matrices, depth profiles and a few per-run readings (the study is in
``docs/estudio_capas.md``).

Depth order is the order in which the monitor lists the modules (the forward order), so row 0
is the layer nearest the input.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from src.web.i18n import tr

#: Statistics of the ``activations`` events (per block or stage).
ACTIVATION_METRICS = ("act_rms", "grad_rms", "rel_update", "eff_rank_frac")
#: Statistics of the ``layers`` events (per parameter group).
GROUP_METRICS = ("grad_norm", "weight_norm", "update_ratio")
#: Derived per group: ``update_ratio * weight_norm``, the size of the optimizer step ‖Δw‖.
STEP = "step_norm"
#: Mean attention entropy of a block (1 = uniform attention, 0 = one token).
ENTROPY = "attn_entropy"
ALL_METRICS = ACTIVATION_METRICS + GROUP_METRICS + (STEP, ENTROPY)
#: Metrics that span orders of magnitude (shown and compared in log10).
LOG_METRICS = frozenset({"act_rms", "grad_rms", "rel_update", "grad_norm", "weight_norm",
                         "update_ratio", STEP})


@dataclass(frozen=True)
class LayerSeries:
    """One statistic of every layer over training.

    ``values[i, j]`` is the value of layer ``names[j]`` at capture ``i`` (NaN where that capture
    lacks it); ``t`` is the position of the capture in epochs (``1.5`` = half-way through the
    second epoch) and ``epoch`` the 1-based epoch it belongs to."""
    metric: str
    names: tuple[str, ...]
    t: np.ndarray
    epoch: np.ndarray
    values: np.ndarray

    @property
    def empty(self) -> bool:
        return self.values.size == 0


def _of_type(events: Iterable[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [e for e in events if e.get("type") == kind and e.get("epoch") is not None]


def _positions(evs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """(t, epoch): the capture's epoch plus its batch as a fraction of the longest epoch seen."""
    epoch = np.array([int(e["epoch"]) for e in evs], dtype=np.int64)
    batch = np.array([float(e.get("batch") or 0) for e in evs])
    per_epoch = max(float(batch.max()) if batch.size else 0.0, 1.0)
    return epoch - 1 + batch / (per_epoch + 1), epoch


def _series(metric: str, evs: list[dict[str, Any]], rows: list[dict[str, float]],
            names: list[str]) -> LayerSeries:
    t, epoch = _positions(evs)
    col = {n: j for j, n in enumerate(names)}
    vals = np.full((len(rows), len(names)), np.nan)
    for i, row in enumerate(rows):
        for name, v in row.items():
            if name in col and v is not None and math.isfinite(float(v)):
                vals[i, col[name]] = float(v)
    return LayerSeries(metric, tuple(names), t, epoch, vals)


def _ordered(rows: Iterable[Iterable[str]]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for n in row:
            if n not in seen:
                seen.add(n)
                names.append(n)
    return names


def is_block(module: dict[str, Any]) -> bool:
    """A block or stage (not one of its parts): the monitor computes the effective rank only
    there."""
    return "eff_rank_frac" in module or "eff_rank" in module


def activation_series(events: Iterable[dict[str, Any]], metric: str) -> LayerSeries:
    """``metric`` (one of :data:`ACTIVATION_METRICS`) of every block or stage over time."""
    if metric not in ACTIVATION_METRICS:
        raise ValueError(f"unknown activation metric {metric!r}; available: {ACTIVATION_METRICS}")
    evs = _of_type(events, "activations")
    blocks = [[m for m in e.get("modules", []) if is_block(m)] for e in evs]
    names = _ordered([m["id"] for m in row] for row in blocks)
    rows = [{m["id"]: m.get(metric) for m in row} for row in blocks]
    return _series(metric, evs, rows, names)


def group_series(events: Iterable[dict[str, Any]], metric: str) -> LayerSeries:
    """``metric`` (one of :data:`GROUP_METRICS` or :data:`STEP`) of every parameter group."""
    if metric not in GROUP_METRICS + (STEP,):
        raise ValueError(f"unknown group metric {metric!r}; available: {GROUP_METRICS + (STEP,)}")
    evs = _of_type(events, "layers")
    names = _ordered([g["name"] for g in e.get("groups", [])] for e in evs)
    if metric == STEP:
        rows = [{g["name"]: _step(g) for g in e.get("groups", [])} for e in evs]
    else:
        rows = [{g["name"]: g.get(metric) for g in e.get("groups", [])} for e in evs]
    return _series(metric, evs, rows, names)


def _step(group: dict[str, Any]) -> float | None:
    r, w = group.get("update_ratio"), group.get("weight_norm")
    return None if r is None or w is None else float(r) * float(w)


def entropy_series(events: Iterable[dict[str, Any]]) -> LayerSeries:
    """Mean attention entropy over the heads of every attention block, over time."""
    evs = [e for e in _of_type(events, "activations") if e.get("attention")]
    names = _ordered([a["id"] for a in e["attention"]] for e in evs)
    rows = [{a["id"]: _mean(a.get("entropy")) for a in e["attention"]} for e in evs]
    return _series(ENTROPY, evs, rows, names)


def _mean(xs) -> float | None:
    vals = [float(x) for x in (xs or []) if x is not None and math.isfinite(float(x))]
    return sum(vals) / len(vals) if vals else None


def series(events: Iterable[dict[str, Any]], metric: str) -> LayerSeries:
    """Any metric of :data:`ALL_METRICS`, from the event type that carries it."""
    events = list(events)
    if metric in ACTIVATION_METRICS:
        return activation_series(events, metric)
    if metric == ENTROPY:
        return entropy_series(events)
    return group_series(events, metric)


def _reduce(x: np.ndarray, log: bool) -> float:
    """Median of the finite values (geometric when ``log``: zeros and negatives dropped)."""
    x = x[np.isfinite(x)]
    if log:
        x = x[x > 0]
        return float(10 ** np.median(np.log10(x))) if x.size else math.nan
    return float(np.median(x)) if x.size else math.nan


def epoch_matrix(s: LayerSeries) -> tuple[np.ndarray, np.ndarray]:
    """(epochs, M): ``M[k, j]`` is the median of layer ``j`` over the captures of epoch
    ``epochs[k]`` (geometric median for the log metrics). The layer x epoch map."""
    epochs = np.unique(s.epoch)
    log = s.metric in LOG_METRICS
    m = np.full((len(epochs), len(s.names)), np.nan)
    for k, ep in enumerate(epochs):
        rows = s.values[s.epoch == ep]
        for j in range(len(s.names)):
            m[k, j] = _reduce(rows[:, j], log)
    return epochs, m


def depth_profile(s: LayerSeries, epochs: Iterable[int] | None = None) -> np.ndarray:
    """(L,) median of every layer over the captures of ``epochs`` (all when ``None``)."""
    mask = np.ones(len(s.epoch), dtype=bool) if epochs is None else np.isin(s.epoch, list(epochs))
    rows = s.values[mask]
    log = s.metric in LOG_METRICS
    return np.array([_reduce(rows[:, j], log) for j in range(len(s.names))])


def change(s: LayerSeries, first: int = 1, last: int | None = None) -> np.ndarray:
    """(L,) how each layer moved from epoch ``first`` to ``last`` (default: the last one):
    log10 ratio for the log metrics, difference otherwise."""
    last = int(s.epoch.max()) if last is None else last
    a, b = depth_profile(s, [first]), depth_profile(s, [last])
    if s.metric in LOG_METRICS:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log10(b / a)
    return b - a


# ── Layer-wise learning-rate decay ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class LLRDCheck:
    """Whether the step size grows with depth as the layer-wise LR decay intends.

    ``slope`` is the measured change of log10 ‖Δw‖ per block (fitted over the blocks) and
    ``expected`` the one the schedule sets, ``-log10(decay)``; ``fraction = slope / expected``
    (1 = the step follows the LR exactly, 0 = flat). ``r2`` is the fit quality."""
    blocks: int
    slope: float
    expected: float
    fraction: float
    r2: float


_UNIT_RE = re.compile(r"(^|\.)(blocks\.\d+|layer\d+\.\d+)$")


def block_index(name: str) -> int | None:
    """Index of a ViT block group (``backbone.blocks.7`` -> 7); ``None`` otherwise."""
    parts = name.split(".")
    if len(parts) >= 2 and parts[-2] == "blocks" and parts[-1].isdigit():
        return int(parts[-1])
    return None


def is_llrd_unit(name: str) -> bool:
    """A group that is one block of the LLRD schedule: ``blocks.N`` (ViT) or ``layerX.Y``
    (ResNet). EfficientNet also names its groups ``blocks.N``, but there each one is a stage of
    several LLRD blocks, so callers must not apply :func:`llrd_check` to it."""
    return bool(_UNIT_RE.search(name))


def _unit_key(name: str) -> tuple[int, ...]:
    """Depth order of an LLRD block from its name (``blocks.7`` -> (7,), ``layer2.1`` -> (2, 1)),
    so the check does not rely on the order in which the groups were logged."""
    return tuple(int(x) for x in re.findall(r"\d+", _UNIT_RE.search(name).group(2)))


def llrd_profile(events: Iterable[dict[str, Any]], skip_epochs: int = 1
                 ) -> tuple[list[str], np.ndarray]:
    """(names, step): the LLRD blocks sorted by block number and their median step size ‖Δw‖
    after ``skip_epochs`` warm-up epochs (all epochs when none is left). Only groups that are
    one LLRD block count (:func:`is_llrd_unit`)."""
    s = group_series(events, STEP)
    if s.empty:
        return [], np.empty(0)
    after = [e for e in np.unique(s.epoch) if e > skip_epochs] or list(np.unique(s.epoch))
    prof = depth_profile(s, after)
    units = sorted((_unit_key(n), n, v) for n, v in zip(s.names, prof) if is_llrd_unit(n))
    return [n for _, n, _ in units], np.array([v for _, _, v in units], dtype=float)


def is_valid_decay(decay) -> bool:
    """A layer-wise LR decay that shapes the schedule: a finite number in (0, 1)."""
    try:
        d = float(decay)
    except (TypeError, ValueError):
        return False
    return math.isfinite(d) and 0.0 < d < 1.0


def llrd_check(events: Iterable[dict[str, Any]], decay: float, scale: float = 1.0,
               skip_epochs: int = 1) -> LLRDCheck | None:
    """Compare the step size per block (median after ``skip_epochs`` warm-up epochs) with the
    LLRD schedule. Only groups that are one LLRD block count (:func:`is_llrd_unit`), sorted by
    their block number; the schedule sets a ratio of ``decay ** scale`` between consecutive blocks
    (``scale`` is 1 in a ViT and ``12 / blocks`` in other timm models, see
    ``build_llrd_optimizer``). ``None`` with fewer than three blocks or a decay outside (0, 1).
    """
    if not is_valid_decay(decay):
        return None
    _, steps = llrd_profile(events, skip_epochs)
    if len(steps) < 3 or not (np.isfinite(steps).all() and (steps > 0).all()):
        return None
    x = np.arange(len(steps), dtype=float)
    y = np.log10(steps)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / ss if ss > 0 else math.nan
    expected = -math.log10(decay) * scale
    return LLRDCheck(len(y), float(slope), expected, float(slope) / expected, r2)


# ── Per-run readings ───────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Reading:
    """One sentence about the run, with the value behind it."""
    code: str
    level: str          # "info", "warning"
    message: str
    value: float


#: Effective rank (fraction of min(tokens, channels)) below which a block is near rank
#: collapse. Rule of thumb carried over from the monitor (RANK_COLLAPSE), not a theorem.
RANK_COLLAPSE_FRAC = 0.05
#: Mean attention entropy below which a block attends to very few tokens.
ENTROPY_LOW = 0.2


def fmt_fixed(x: float, *, signed: bool = False) -> str:
    """Two decimals, but never a false round number: ``0.997`` stays ``0.997`` (not ``1.00``)
    and a tiny negative is ``0.00`` (not ``-0.00``)."""
    text = f"{x:.2f}"
    if text in ("0.00", "-0.00"):
        return "0.00"
    if text in ("1.00", "-1.00") and not math.isclose(abs(x), 1.0):
        text = f"{x:.3f}"
    return f"+{text}" if signed and x > 0 else text


def _clean(name: str) -> str:
    """Layer name as the web shows it (without the ``backbone.`` prefix)."""
    return name.removeprefix("backbone.")


def readings(events: Iterable[dict[str, Any]]) -> list[Reading]:
    """Plain readings of the per-layer statistics at the end of the run: lowest effective rank,
    lowest attention entropy and how both moved since the first epoch."""
    events = list(events)
    out: list[Reading] = []
    rank = activation_series(events, "eff_rank_frac")
    if not rank.empty:
        end = depth_profile(rank, [int(rank.epoch.max())])
        if np.isfinite(end).any():
            j = int(np.nanargmin(end))
            level = "warning" if end[j] < RANK_COLLAPSE_FRAC else "info"
            out.append(Reading("min_rank", level,
                               tr("Lowest effective rank in the last epoch (median of its "
                                  "captures): {v} of the maximum in {name}.",
                                  "Rango efectivo más bajo en la última época (mediana de sus "
                                  "capturas): {v} del máximo en {name}.",
                                  v=fmt_fixed(end[j]), name=_clean(rank.names[j])),
                               float(end[j])))
            moved = change(rank)
            if np.isfinite(moved).any():
                out.append(Reading("rank_change", "info",
                                   tr("Effective rank moved {v} on average per block since the "
                                      "first epoch.",
                                      "El rango efectivo ha variado {v} de media por bloque desde "
                                      "la primera época.",
                                      v=fmt_fixed(np.nanmean(moved), signed=True)),
                                   float(np.nanmean(moved))))
    ent = entropy_series(events)
    if not ent.empty:
        end = depth_profile(ent, [int(ent.epoch.max())])
        if np.isfinite(end).any():
            j = int(np.nanargmin(end))
            level = "warning" if end[j] < ENTROPY_LOW else "info"
            out.append(Reading("min_entropy", level,
                               tr("Lowest mean attention entropy in the last epoch (median of "
                                  "its captures): {v} in {name}.",
                                  "Entropía media de la atención más baja en la última época "
                                  "(mediana de sus capturas): {v} en {name}.",
                                  v=fmt_fixed(end[j]), name=_clean(ent.names[j])),
                               float(end[j])))
    return out


def summary_by_epoch(events: Iterable[dict[str, Any]]) -> dict[str, np.ndarray]:
    """One number per epoch and statistic (mean over layers of the per-epoch medians; log10 for
    the log metrics), plus the epoch numbers under ``"epoch"``. The input of the early-warning
    comparison with the validation curves."""
    events = list(events)
    out: dict[str, np.ndarray] = {}
    epochs_all: set[int] = set()
    cols: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for metric in ALL_METRICS:
        s = series(events, metric)
        if s.empty:
            continue
        ep, m = epoch_matrix(s)
        if metric in LOG_METRICS:
            with np.errstate(divide="ignore", invalid="ignore"):
                m = np.log10(m)
            m[~np.isfinite(m)] = np.nan
        with np.errstate(invalid="ignore"):
            per = np.array([np.nanmean(r) if np.isfinite(r).any() else np.nan for r in m])
        cols[metric] = (ep, per)
        epochs_all |= {int(e) for e in ep}
    epochs = np.array(sorted(epochs_all), dtype=np.int64)
    out["epoch"] = epochs
    for metric, (ep, per) in cols.items():
        col = np.full(len(epochs), np.nan)
        col[np.searchsorted(epochs, ep)] = per
        out[metric] = col
    return out
