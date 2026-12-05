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


class MetricSeries(BaseModel):
    """One validation metric per epoch, aligned with ``RunDetail.curves``."""

    key: str = Field(description="Column of the epoch table, e.g. 'val_qwk'.")
    label: str = Field(description="Short name, e.g. 'QWK'.")
    higher_is_better: bool
    values: list[float | None] = Field(description="One value per entry of `curves`; null where missing.")


class LiveProgress(BaseModel):
    """Where a run that is still training is (only for state `running`)."""

    epoch: int | None = Field(default=None, description="Epoch in progress (latest `epoch_start`).")
    epochs: int | None = Field(default=None, description="Planned epochs.")
    batch: int | None = Field(default=None, description="Latest batch event of that epoch, if the "
                                                        "batch monitor is on.")
    n_batches: int | None = None


class RunDetail(BaseModel):
    run: RunRow
    verdict: VerdictOut
    metric_name: str
    metric_long_name: str
    command: str | None = None
    settings: list[Setting]
    curves: list[EpochCurvePoint]
    val_metrics: list[MetricSeries] = Field(
        default=[], description="Every val_* column of the epoch table except val_loss (which is in "
                                "`curves`), the main metric first; empty without an epoch table.")
    devices: list[str] = Field(
        default=[], description="GPU names recorded in the run's manifest (`env.devices`); empty if none.")
    has_layers: bool = Field(description="The run has layer or activation events (see /layers).")
    live: LiveProgress | None = Field(
        default=None, description="Current epoch and batch while the run is `running`; else null.")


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


# ── Classes and cases (the Run page's class report and Grad-CAM panel) ─────────────────────

class FirstEpochScores(BaseModel):
    epoch: int
    exact: float
    within_one: float | None = None


class ClassReport(BaseModel):
    """Confusion matrix and per-class recall of the full validation set at one epoch."""

    available: bool
    reason: str | None = Field(default=None, description="Why it is not available (when it is not).")
    epoch: int | None = Field(default=None, description="Epoch the numbers are from.")
    epochs: list[int] = Field(default=[], description="Epochs with full-validation data.")
    classes: list[str] = []
    ordinal: bool = Field(default=False, description="The classes are ordered (e.g. ISUP grades).")
    confusion: list[list[int]] = Field(default=[], description="Row = true class, column = predicted.")
    support: list[int] = Field(default=[], description="Samples of each true class.")
    recall: list[float | None] = Field(default=[], description="Recall of each class; null without samples.")
    exact: float | None = Field(default=None, description="Share of exact matches.")
    within_one: float | None = Field(
        default=None, description="Share within one class of the truth; only for ordinal tasks.")
    first: FirstEpochScores | None = Field(
        default=None, description="Scores of the first epoch with data, for the deltas.")


class Case(BaseModel):
    index: int = Field(description="Position k in the Grad-CAM panel.")
    sample_id: str | None = Field(default=None, description="Id of the sample in its dataset, if known.")
    label: int = Field(description="True class (index in `classes`).")
    pred: int = Field(description="Predicted class at the chosen epoch.")
    probs: list[float] = Field(description="Class probabilities at the chosen epoch.")
    detail: str | None = Field(default=None, description="Extra description of the sample, e.g. 'Gleason 4+3'.")
    provider: str | None = Field(default=None, description="Centre that provided the sample.")
    has_cam: bool = Field(description="The epoch stored a Grad-CAM map for this case.")


class CaseSet(BaseModel):
    """The samples of the Grad-CAM panel with their prediction at one epoch."""

    available: bool
    reason: str | None = None
    epoch: int | None = None
    epochs: list[int] = Field(default=[], description="Epochs with stored predictions.")
    classes: list[str] = []
    ordinal: bool = False
    image_source: str = Field(default="thumbnail", description="dataset (original images on this "
                              "machine) | thumbnail (64 px thumbnails from the monitor).")
    cases: list[Case] = []


# ── Training and Log tabs ──────────────────────────────────────────────────────────────────

class TrainingCurves(BaseModel):
    """What the Curves view needs beyond ``RunDetail`` (losses, metrics and the test value are there)."""

    available: bool = Field(description="At least one epoch has finished.")
    needs: str = Field(description="Sentence shown when `available` is false.")
    epochs: list[int] = []
    lr: list[float | None] | None = Field(
        default=None, description="Learning rate per epoch, one value per entry of `epochs`; "
                                  "null when the epoch table has no such column.")


class PaceDiagnosis(BaseModel):
    level: str = Field(description="bad | warn | ok | none (inspector_data.diagnose_data_wait).")
    text: str


class PaceEpochs(BaseModel):
    """Per finished epoch; every list has one entry per epoch of `epochs`."""

    epochs: list[int]
    time_s: list[float | None]
    samples_per_s: list[float | None]
    data_wait_frac: list[float | None]


class PaceBatches(BaseModel):
    """Per-batch events (``--layers batch-monitor``), thinned to `max_points` at most."""

    n_events: int = Field(description="Batch events kept by the server (the most recent ones).")
    progress: list[float] = Field(description="Fractional epoch: (epoch - 1) + batch / n_batches.")
    samples_per_s: list[float | None]
    step_time_s: list[float | None]
    data_time_s: list[float | None]


class PaceKpis(BaseModel):
    mean_samples_per_s: float | None = None
    data_wait_frac: float | None = None
    median_step_ms: float | None = None
    p95_step_ms: float | None = None


class TrainingPace(BaseModel):
    available: bool
    needs: str
    epochs: PaceEpochs | None = None
    batches: PaceBatches | None = None
    kpis: PaceKpis = PaceKpis()
    diagnosis: PaceDiagnosis | None = None
    batch_hint: str = Field(default="", description="What produces the per-batch chart when it is missing.")


class SystemGpu(BaseModel):
    """Samples of one GPU. Lists are parallel to `t_s` (seconds since the first sample)."""

    index: int
    name: str
    t_s: list[float]
    util_pct: list[float | None]
    mem_used_mb: list[float | None]
    power_w: list[float | None]
    temp_c: list[float | None]
    mem_total_mb: float | None = None


class SystemGpuSummary(BaseModel):
    index: int
    name: str
    util_mean_pct: float | None = None
    util_peak_pct: float | None = None
    mem_mean_mb: float | None = None
    mem_peak_mb: float | None = None
    power_mean_w: float | None = None
    power_peak_w: float | None = None
    temp_peak_c: float | None = None
    energy_wh: float | None = Field(default=None, description="Trapezoidal integral of the sampled "
                                    "power: an estimate, not a metered value.")


class SystemHost(BaseModel):
    t_s: list[float]
    cpu_pct: list[float | None]
    ram_used_pct: list[float | None]
    proc_cpu_pct: list[float | None]
    proc_rss_mb: list[float | None]


class TrainingSystem(BaseModel):
    available: bool
    needs: str
    n_samples: int = Field(default=0, description="``system`` events kept by the server.")
    thinned: bool = Field(default=False, description="The series were thinned to at most "
                          "`max_points` samples each (the summary uses all of them).")
    gpus: list[SystemGpu] = []
    summary: list[SystemGpuSummary] = []
    total_energy_wh: float | None = None
    mean_total_power_w: float | None = Field(default=None, description="Mean of the power summed over GPUs.")
    host: SystemHost | None = None


class TrainingView(BaseModel):
    run_id: str
    live: bool = Field(description="The run is still training: the data grow.")
    curves: TrainingCurves
    pace: TrainingPace
    system: TrainingSystem


class RunLog(BaseModel):
    """The tail of a run's training log."""

    available: bool
    name: str = ""
    note: str = Field(default="", description="Why the log is not served (missing, too large).")
    lines: list[str] = Field(default=[], description="The last `lines` lines at most, in order.")
    first_line: int = Field(default=1, description="1-based number of the first returned line.")
    total_lines: int = 0
    truncated: bool = Field(default=False, description="`total_lines` is more than were returned.")
    size_bytes: int = 0
    anomalies: list[str] = Field(default=[], description="Up to 5 lines that report an anomaly "
                                 "(exploding or vanishing gradients, dead units, OOM) over the whole log.")
    n_anomalies: int = 0
