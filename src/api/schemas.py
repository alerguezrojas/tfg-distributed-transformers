"""Modelos de respuesta de la API: lo que describe el OpenAPI y de lo que salen los tipos del
frontend (``pnpm gen:api``)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class RunRow(BaseModel):
    """One row of the Runs table."""

    id: str = Field(description="Stable run id: the run's timestamp, plus '-' and a folder tag when another run shares it; safe to use in a URL.")
    title: str = Field(description="What was trained, e.g. 'vit_base, AMP (29 Nov 22:35)'.")
    started_at: str = Field(description="Start time, ISO 8601 (local time, no zone).")
    dataset: str
    env: str
    mode: str = Field(description="Training strategy folder: single, ddp, ...")
    model: str
    precision: str
    state: str = Field(description="running | completed | early_stopped | failed | interrupted | "
                                   "stalled | waiting | unknown")
    state_label: str
    tone: str = Field(description="Verdict tone: ok | info | warn | error.")
    verdict: str = Field(description="One-sentence verdict.")
    note: str = Field(default="", description="What the row adds to its other columns: the first "
                      "problem of the verdict (or the reason a run failed); empty if none.")
    note_level: str = Field(default="", description="serious | info | '' (no note).")
    metric_name: str
    best_val: float | None = None
    test: float | None = None
    duration_s: float | None = None
    energy_kwh: float | None = None
    epochs_done: int = 0
    planned_epochs: int | None = None


class Setting(BaseModel):
    name: str
    value: str


class VerdictOut(BaseModel):
    headline: str
    tone: str
    problems: list[str] = []
    # "serious" or "info" for each problem, in the same order (analysis/verdict.problem_levels).
    problem_levels: list[str] = []
    best_epoch: int | None = None
    best_metric: float | None = None


class EpochCurvePoint(BaseModel):
    epoch: int
    train_loss: float | None = None
    val_loss: float | None = None
    val_metric: float | None = Field(default=None, description="Main validation metric (see metric_name).")
    epoch_time_s: float | None = None


class RunDetail(BaseModel):
    run: RunRow
    verdict: VerdictOut
    metric_name: str
    metric_long_name: str
    command: str | None = None
    settings: list[Setting]
    curves: list[EpochCurvePoint]
    has_layers: bool = Field(description="The run has layer or activation events (see /layers).")


class LayerHeatmap(BaseModel):
    """One metric as a layer x time matrix: ``z[i][j]`` is layer ``y[i]`` at time ``x[j]``."""

    key: str
    label: str
    source: str = Field(description="Event the values come from: layers | activations.")
    log: bool = Field(description="A log colour scale reads better (values span decades).")
    unit_range: bool = Field(description="Values live in [0, 1]: use a fixed colour range.")
    how_to_read: str
    x: list[float] = Field(description="Time as a fractional epoch (epoch - 1 + batch / batches).")
    y: list[str] = Field(description="Layers in depth order.")
    z: list[list[float | None]] = Field(description="Row per layer; null where there is no value.")


class RunLayers(BaseModel):
    run_id: str
    metrics: list[LayerHeatmap]


# ── Inside the model (phase 2) ─────────────────────────────────────────────────────────────

class EpochMap(BaseModel):
    """One statistic as a layer x epoch matrix (median of the captures of each epoch)."""

    key: str
    label: str
    log: bool = Field(description="Log metric: the change is a log10 ratio, the colours are log10.")
    unit_range: bool = Field(description="Values live in [0, 1]: use a fixed colour range.")
    how_to_read: str
    change_label: str = Field(description="What `change` holds, e.g. 'log10 ratio vs epoch 1'.")
    epochs: list[int]
    layers: list[str] = Field(description="Layers in depth order (first layer first).")
    values: list[list[float | None]] = Field(description="Row per layer, column per epoch.")
    omitted_layers: list[str] = Field(
        default=[], description="Layers with no value at any epoch: not in `layers`.")
    omitted_note: str = Field(default="", description="Why `omitted_layers` have no value.")
    change: list[list[float | None]] = Field(
        description="Same shape as `values`: log10(value / value at the first epoch) for log "
                    "metrics, difference otherwise.")


class Reading(BaseModel):
    code: str
    level: str = Field(description="info | warning")
    message: str
    value: float | None = None


class LlrdStudy(BaseModel):
    """Step size per block against the layer-wise LR decay schedule."""

    applicable: bool
    reason: str | None = Field(default=None, description="Why it does not apply (when it does not).")
    decay: float | None = None
    blocks: list[str] = []
    measured: list[float] = Field(default=[], description="log10 of the step size ||dw|| per block.")
    schedule: list[float] = Field(default=[], description="The LLRD line, same length as `measured`.")
    slope: float | None = None
    expected: float | None = None
    fraction: float | None = Field(default=None, description="slope / expected (1 = follows the LR).")
    r2: float | None = None
    sentence: str | None = None


class LayerStudy(BaseModel):
    run_id: str
    maps: list[EpochMap]
    llrd: LlrdStudy
    readings: list[Reading]


class SamplePoint(BaseModel):
    epoch: int
    batch: int


class ArchMetric(BaseModel):
    key: str
    label: str
    source: str = Field(description="Event the values come from: activations | layers.")
    log: bool
    unit_range: bool


class Finding(BaseModel):
    level: str = Field(description="ok | info | warn")
    message: str


class ArchitectureView(BaseModel):
    """The formal figure of the network (SVG read off the real model), coloured by one metric of
    one sample, with the table by stage and a plain reading of the sample."""

    available: bool
    reason: str | None = None
    model: str | None = None
    caption: str | None = None
    has_spec: bool = False
    samples: list[SamplePoint] = []
    sample: int | None = Field(default=None, description="Index in `samples` that was drawn.")
    metrics: list[ArchMetric] = []
    metric: str | None = None
    n_blocks: int = Field(default=0, description="Blocks the detail of the figure can show (0: none).")
    block: int | None = Field(default=None, description="0-based block of the detail that was drawn.")
    note: str | None = None
    svg: str | None = Field(default=None, description="Inline SVG; text takes the page colour.")
    table: list[dict[str, str]] = []
    findings: list[Finding] = []


class AttentionEntropy(BaseModel):
    """Attention entropy (0-1) per block and head at one sample."""

    available: bool
    reason: str | None = None
    samples: list[SamplePoint] = []
    sample: int | None = None
    blocks: list[str] = []
    heads: int = 0
    z: list[list[float | None]] = Field(default=[], description="Row per block, column per head.")
    how_to_read: str = ""


class HistogramEpoch(BaseModel):
    epoch: int
    edges: list[float]
    counts: list[float]


class HistogramSet(BaseModel):
    kind: str = Field(description="weights | gradients")
    groups: list[str]
    group: str
    epochs: list[int]
    ridge_epochs: list[int] = Field(description="Epochs to stack in the by-epoch view (thinned).")
    series: list[HistogramEpoch]


class RunHistograms(BaseModel):
    run_id: str
    kinds: list[str] = Field(description="Kinds of histogram the run has (weights, gradients).")
    data: HistogramSet | None = None
    how_to_read: str = ""


class AlertRow(BaseModel):
    time: str | None = Field(default=None, description="ISO 8601, UTC.")
    level: str = Field(description="critical | warning")
    code: str
    group: str
    epoch: int | None = None
    batch: int | None = None
    value: float | None = None
    threshold: float | None = None
    message: str


class RunAlerts(BaseModel):
    run_id: str
    summary: list[str] = Field(description="The verdict's grouped phrases, one per alert code.")
    n_critical: int
    n_warning: int
    kept: int = Field(description="Most recent alerts the reader keeps.")
    alerts: list[AlertRow]
