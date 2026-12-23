"""Modelos de respuesta de la API: lo que describe el OpenAPI y de lo que salen los tipos del
frontend (``pnpm gen:api``)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.api.launch_schemas import JobRow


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
    curve: list[float] = Field(default_factory=list, description="Validation value of ``metric_name`` "
                               "after each epoch, to draw how the run learned; a long run is thinned "
                               "to a few dozen points, always with its best and its last.")
    tags: list[str] = Field(default_factory=list, description="The user's tags.")
    user_note: str = Field(default="", description="What the user wrote about the run (``note`` is the web's own).")


class BestRun(BaseModel):
    """The best run of one dataset by its main validation metric (top of the Runs page)."""

    dataset: str
    metric_name: str = Field(description="The dataset's main metric (QWK, AUC, F1...): the fixed one of its card, else the one most of its runs report.")
    primary: bool = Field(default=False, description="The metric is the one fixed for the dataset (its card), not the most used one.")
    run_id: str
    title: str
    model: str
    started_at: str = Field(description="Start time of that run, ISO 8601 (local time, no zone).")
    best_val: float = Field(description="Best validation value of the metric; the same number as the table's 'Best val'.")
    test: float | None = Field(default=None, description="Held-out test value of that run, if it has one.")
    n_runs: int = Field(description="Runs of the dataset scored with that metric (the ones that competed).")
    missing_metric: str | None = Field(default=None, description="The card's main metric when no run recorded it: the ranking then uses the most used one (primary is false).")
    n_without_metric: int = Field(default=0, description="Finished runs of the dataset left out because they did not record that metric.")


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
    # Epoch from which the validation loss starts rising (the problem that names it), for the
    # shaded band of the curves; the frontend no longer reads it out of the problem sentences.
    loss_rise_from: int | None = None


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


class RunStanding(BaseModel):
    """Where a run stands among the ones of its dataset, by the validation of the main metric."""

    dataset: str
    metric_name: str
    value: float
    place: int = Field(description="1 is the best; runs with the same value share it.")
    n_runs: int = Field(description="Finished runs of the dataset with that metric, this one included.")
    rival_id: str = Field(description="The best of the others.")
    rival_model: str
    rival_started_at: str
    rival_value: float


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
        default=[], description="GPU names VISIBLE to the run's rank 0 (`env.devices` of the manifest), "
                                "not necessarily the ones it used; empty if none.")
    gpus_used: int | None = Field(
        default=None, description="GPUs the run really used (world size, `single` = 1...); null when "
                                  "its logs do not say. Compare with `devices` to tell visible from used.")
    git_commit: str | None = Field(
        default=None, description="Short commit of the code (`env.git_commit`); null if not recorded.")
    git_dirty: bool | None = Field(
        default=None, description="Tracked files had uncommitted changes when the run started "
                                  "(`env.git_dirty`); null for runs that did not record it.")
    has_layers: bool = Field(description="The run has layer or activation events (see /layers).")
    has_xray: bool = Field(default=False, description="The run has radiograph files (`xray_*` or "
                           "`step_*`, see /xray): the X-ray mode of Inside the model.")
    has_flow: bool = Field(default=False, description="The run recorded the network in motion (see /flow).")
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


class CamEpoch(BaseModel):
    epoch: int
    cam_class: int | None = Field(default=None, description="Class the map explains (index in `classes`), if stored.")


class CamEvolution(BaseModel):
    """The Grad-CAM maps of one panel case across epochs (at most `max_epochs`, evenly spaced)."""

    index: int = Field(description="Position k in the Grad-CAM panel.")
    pos: int = Field(description="Position of the sample in the monitor set.")
    label: int = Field(description="True class (index in `classes`).")
    classes: list[str] = []
    total: int = Field(description="Epochs that stored Grad-CAM maps (the rows are a selection).")
    epochs: list[CamEpoch] = Field(default=[], description="Epochs with a map, ascending; image at "
                                   "`/cases/{index}/image?layer=cam&epoch=`.")


class ReplaySamples(BaseModel):
    """What the model answered for every monitored sample at every epoch with stored predictions."""

    available: bool
    reason: str | None = Field(default=None, description="Why it is not available (when it is not).")
    classes: list[str] = []
    ordinal: bool = Field(default=False, description="The classes are ordered (e.g. ISUP grades).")
    epochs: list[int] = Field(default=[], description="Epochs with stored predictions, ascending.")
    labels: list[int] = Field(default=[], description="True class of each monitored sample.")
    preds: list[list[int]] = Field(default=[], description="Per epoch, the predicted class of each sample.")
    true_prob: list[list[int]] = Field(
        default=[], description="Per epoch, the probability of the true class of each sample, in percent.")
    panel: list[int] = Field(
        default=[], description="Position of each case of `/cases` among the monitored samples.")


class ReplayView(BaseModel):
    """What the replay of a training needs beyond the curves, the layer study and the cases."""

    epochs: list[int] = Field(default=[], description="Finished epochs.")
    elapsed_s: list[float | None] = Field(
        default=[], description="Seconds of training and validation when each epoch finished, added "
                                "up from the first; null from the first epoch without a recorded time. Runs "
                                "with only a text log count the clock between epochs, checkpoint included.")
    samples: ReplaySamples


class EmbeddingPoint(BaseModel):
    pos: int = Field(description="Position of the sample in the monitor set.")
    x: float
    y: float
    true: str = Field(description="True class(es) as text.")
    pred: str = Field(description="Predicted class(es) as text.")
    true_group: str = Field(description="Colour key by true class: the class, 'multiple' or 'none'.")
    pred_group: str = Field(description="Colour key by predicted class: the top-1 class.")
    correct: bool


class EmbeddingView(BaseModel):
    """2-D projection of the penultimate-layer vectors of the monitored samples at one epoch."""

    available: bool
    reason: str | None = None
    epoch: int | None = None
    epochs: list[int] = Field(default=[], description="Epochs with stored embeddings.")
    classes: list[str] = []
    task: str | None = None
    method: str | None = Field(default=None, description="Projection used: pca | umap (pca when "
                               "umap was asked for but is not installed).")
    umap_available: bool = False
    note: str | None = Field(default=None, description="Why the method differs from the one asked for.")
    points: list[EmbeddingPoint] = []


class DynamicsSample(BaseModel):
    pos: int = Field(description="Position of the sample in the monitor set.")
    true: str
    pred: str = Field(description="Prediction at the last epoch.")
    correct: bool = Field(description="Right at the last epoch.")
    confidence: float = Field(description="Mean probability of the true label across epochs.")
    variability: float = Field(description="Standard deviation of that probability.")
    correctness: float = Field(description="Fraction of epochs in which the sample was right.")
    region: str = Field(description="easy | ambiguous | hard")


class FlipCount(BaseModel):
    epoch: int = Field(description="The epoch the change is measured at (against the previous inspected one).")
    to_wrong: int
    to_right: int


class DynamicsView(BaseModel):
    """Data cartography (Swayamdipta et al., 2020) and right/wrong flips between epochs."""

    available: bool
    reason: str | None = None
    epochs: list[int] = Field(default=[], description="Inspected epochs the numbers use.")
    classes: list[str] = []
    task: str | None = None
    threshold: float | None = Field(default=None, description="Decision threshold of the last epoch.")
    variability_cut: float | None = Field(default=None, description="Variability above which a sample is ambiguous.")
    confidence_cut: float | None = Field(default=None, description="Confidence separating easy from hard.")
    counts: dict[str, int] = {}
    samples: list[DynamicsSample] = []
    flips: list[FlipCount] = []
    has_thumbs: bool = Field(default=False, description="The monitor stored thumbnails (sample image route).")


# ── Compare (phase 4) ──────────────────────────────────────────────────────────────────────

class CompareRun(BaseModel):
    """A run of the selection, with what the page needs to name it."""

    id: str
    started: str = Field(description="Short start date, e.g. '29 Nov 07:47'.")
    model: str = Field(description="Backbone id, '' for the oldest runs.")
    parts: list[str] = Field(description="What follows the model in the run's short name: strategy "
                             "(if not single), precision (if not fp32), 'deep', then tags such as "
                             "'seed 43' or '512 px'.")
    dataset: str
    env: str
    mode: str
    precision: str
    state: str
    state_label: str


class CompareSeries(BaseModel):
    """What the page draws as one entry: a run, or the runs of one configuration that differ only
    in the seed (mean and standard deviation over them)."""

    run_ids: list[str] = Field(description="Runs of the series, in the order of the selection.")
    n: int
    seeds: list[int]
    parts: list[str] = Field(description="Like `CompareRun.parts`; a seed group has no seed tag.")
    model: str
    started: str = Field(description="Start date of a single run; empty for a seed group.")
    label: str = Field(description="The label the Streamlit page draws (date and short name).")


class ComparePaired(BaseModel):
    """Paired bootstrap of the best series minus the second on the held-out test set."""

    diff: float
    lo: float
    hi: float
    metric: str = Field(description="e.g. 'test QWK'.")


class CompareHeadline(BaseModel):
    text: str = Field(description="The sentence, with each series named by what tells it apart.")
    template: str = Field(description="The same sentence with '{s0}', '{s1}'... where series 0, 1... "
                          "are named, so the page can name them its own way.")
    basis: str = Field(description="test | validation: what the ranking is on.")
    paired: ComparePaired | None = None


class CompareColumn(BaseModel):
    key: str = Field(description="Stable name of the column (English).")
    label: str = Field(default="", description="Header in the language of the request.")
    result: bool = Field(description="A result column (it stays visible when its values are equal).")
    identical: bool = Field(description="Every series has the same value: hidden by 'Hide identical columns'.")
    empty: bool = Field(description="A result column nobody has a value for: never shown.")
    best: list[int] = Field(description="Rows holding the best value of the column.")


class CompareTable(BaseModel):
    columns: list[CompareColumn]
    rows: list[list[str]] = Field(description="One row per series, one text cell per column.")


class CompareMetricRow(BaseModel):
    name: str = Field(description="Validation metric, e.g. 'QWK'.")
    values: list[float | None] = Field(description="One per series, at each run's best epoch of the main metric.")
    best: int | None = Field(description="Series with the highest value.")


class CompareCurve(BaseModel):
    series: int = Field(description="Index into `series`.")
    epochs: list[int]
    mean: list[float | None] = Field(description="The value, or the mean over the seeds of the group.")
    std: list[float | None] | None = Field(default=None, description="Standard deviation over the seeds; null for a single run.")
    n: list[int] | None = Field(default=None, description="Runs that reached each epoch; null for a single run.")


class CompareCurveSet(BaseModel):
    key: str = Field(description="Column of the epoch table, e.g. 'val_loss'.")
    label: str
    higher_is_better: bool | None = None
    curves: list[CompareCurve]


class CompareEnergy(BaseModel):
    run_id: str
    train_wh: float
    eval_wh: float


class ComparePerClass(BaseModel):
    classes: list[str] = Field(description="Best detected first.")
    run_ids: list[str]
    f1: list[list[float | None]] = Field(description="Row per class, column per run (last epoch).")
    never_detected: list[str]


class CompareSetting(BaseModel):
    key: str = Field(description="`a.b.c` key of the configuration, or the environment key (gpu, n_gpus, "
                     "python, torch, timm, git_commit, git_dirty; booleans as 'true'/'false').")
    values: list[str | None] = Field(description="One per run of `runs`; null: no value (see `unset`).")
    unset: list[bool] = Field(description="Where `values` is null: true if the run's configuration is "
                              "complete and does not have the key (default: it used the code's default); false if "
                              "the run did not record the datum (not recorded).")


class CompareDiff(BaseModel):
    """What changed between the runs, from their manifests (or the log's `Configuración:` line)."""

    config: list[CompareSetting] = Field(description="Settings with two or more different values.")
    environment: list[CompareSetting]
    config_same: list[CompareSetting] = Field(description="Settings that two or more runs recorded, all equal.")
    environment_same: list[CompareSetting]
    config_single: list[CompareSetting] = Field(description="Settings only one run recorded.")
    environment_single: list[CompareSetting]
    paths: list[CompareSetting] = Field(description="Path settings (`*.dir`, `data.root`, values starting with "
                                        "`/` or `~`): machine-dependent, apart from the rest, all of them.")


class CompareView(BaseModel):
    """Everything the Compare page shows for one selection of runs of one dataset."""

    dataset: str
    metric_name: str = Field(description="The dataset's main metric, e.g. 'QWK'.")
    test_metric_name: str
    can_aggregate: bool = Field(description="Some runs differ only in the seed.")
    aggregated: bool
    runs: list[CompareRun]
    series: list[CompareSeries]
    headline: CompareHeadline | None = None
    table: CompareTable
    metrics: list[CompareMetricRow]
    curve_sets: list[CompareCurveSet]
    energy: list[CompareEnergy]
    perclass: ComparePerClass | None = None
    diff: CompareDiff


class SpeedupRow(BaseModel):
    run_id: str
    mean_epoch_s: float
    speedup: float | None = Field(description="Baseline epoch time over this run's.")
    baseline: bool
    notes: list[str]


class SpeedupNote(BaseModel):
    level: str = Field(description="info | warn")
    text: str


class SpeedupPrediction(BaseModel):
    run_id: str
    predicted: float
    measured: float
    error_pct: float
    within: bool = Field(description="Within 15 % of the prediction.")


class ScalingPoint(BaseModel):
    run_id: str
    workers: int
    epoch_min: float


class ScalingView(BaseModel):
    workers: list[int]
    theoretical_min: list[float] = Field(description="Perfect scaling from the baseline, minutes per epoch.")
    points: list[ScalingPoint]


class SpeedupView(BaseModel):
    available: bool
    reason: str | None = None
    excluded: int = Field(default=0, description="Selected runs without epoch timing.")
    baseline_id: str | None = None
    candidates: list[str] = Field(default=[], description="Runs that can be the baseline (they have epoch timing).")
    rows: list[SpeedupRow] = []
    notes: list[SpeedupNote] = []
    prediction: SpeedupPrediction | None = None
    scaling: ScalingView | None = None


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
    # Split of ``step_time_s`` (docs/eventos.md); all None in a run that predates it.
    prep_time_s: list[float | None]
    fwd_time_s: list[float | None]
    bwd_time_s: list[float | None]
    opt_time_s: list[float | None]
    other_time_s: list[float | None]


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
                                    "power, without the holes in the sampling: an estimate, not a "
                                    "metered value.")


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
    unsampled_s: float = Field(default=0.0, description="Seconds in holes of the sampling (the process was "
                               "busy, e.g. writing a checkpoint). They add nothing to the energy.")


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


# ── Predictor ──────────────────────────────────────────────────────────────────────────────


class PredictorGpu(BaseModel):
    name: str
    vram_gb: float
    fp32_tflops: float
    power_calibrated: bool = Field(description="The power per GPU was measured here; otherwise a TDP fallback.")
    throughput_fit: str = Field(description="measured | transferred | none: whether the AMP throughput "
                                "fit was measured on this GPU or moved from another by the datasheets.")


class PredictorModelOption(BaseModel):
    name: str
    params_m: float
    gflops_fwd: float


class DatasetPreset(BaseModel):
    id: str
    label: str
    train: int = Field(description="Train images per epoch.")
    val: int | None = Field(default=None, description="Validation images; None = about 0.51 x train.")
    in_chans: int
    num_classes: int


class PredictorParams(BaseModel):
    """The configuration the predictor answers for (every field is a query parameter)."""

    model: str
    gpu: str
    strategy: str
    n_gpus: int
    micro_batches: int
    precision: str
    disk: str
    dataset: str = Field(description="Preset id, or 'custom'.")
    train: int
    val: int | None = None
    batch: int = Field(description="Global batch size (split across the GPUs of a data-parallel run).")
    epochs: int
    img_size: int
    in_chans: int
    num_classes: int
    rc: float | None = Field(default=None, description="Measured single-GPU fp32 img/s to calibrate with.")


class PredictorLimits(BaseModel):
    n_gpus: tuple[int, int]
    batch: tuple[int, int]
    epochs: tuple[int, int]
    train: tuple[int, int]
    micro_batches: tuple[int, int]
    rc: tuple[float, float]


class PredictorOptions(BaseModel):
    models: list[PredictorModelOption] = Field(description="The curated, calibrated models. Any other "
                                               "timm name is profiled in a child process.")
    seen_models: list[str] = Field(description="Models of the runs in logs/ outside the curated table.")
    gpus: list[PredictorGpu]
    strategies: list[str]
    precisions: list[str]
    disks: list[str]
    img_sizes: list[int]
    datasets: list[DatasetPreset]
    defaults: PredictorParams
    limits: PredictorLimits


class FormulaRow(BaseModel):
    term: str
    value: str
    formula: str


class PredictorProfile(BaseModel):
    name: str
    params_m: float
    gflops_fwd: float
    calibrated: bool = Field(description="A curated table entry (False = profiled automatically).")
    saved_gb_per_img: float | None = None


class PredictorAnswer(BaseModel):
    """The numbers of one configuration. An epoch is training plus validation; the inspection
    of a run (monitor, Grad-CAM) is not part of it."""

    sentence: str = Field(description="The one-line answer, the same sentence the Streamlit page opens with.")
    epoch_s: float = Field(description="Time of one epoch, training plus validation.")
    train_epoch_s: float
    eval_epoch_s: float
    total_s: float = Field(description="`epochs` epochs, training plus validation.")
    train_total_s: float
    epochs: int
    batch_per_gpu: int
    vram_gb: float
    gpu_vram_gb: float | None = None
    fits: bool
    recommended_batch: int
    energy_epoch_wh: float
    energy_total_wh: float
    bottleneck: str
    speedup: float
    efficiency: float
    train_ips_per_gpu: float
    throughput_source: str


class PredictorTrust(BaseModel):
    """How far the predictor can be trusted on the chosen GPU, from the real runs of logs/."""

    gpu: str
    n_runs: int = Field(description="Runs on this GPU with both a prediction and a measured epoch time.")
    median_abs_pct: float | None = None
    sentence: str
    done: int = Field(description="Runs already checked.")
    total: int
    running: bool = Field(description="The first pass over the logs is still going.")


class PredictionView(BaseModel):
    params: PredictorParams
    profile: PredictorProfile
    answer: PredictorAnswer
    time_rows: list[FormulaRow]
    memory_rows: list[FormulaRow]
    energy_rows: list[FormulaRow]
    assumptions: str
    energy_note: str
    energy_caption: str
    notes: list[str]
    calibrated_with_rc: bool
    trust: PredictorTrust


class QualityPoint(BaseModel):
    epoch: int
    val_f1: float
    train_f1: float


class ErrorGroupRow(BaseModel):
    gpu: str
    kind: str = Field(description="calibration (in-sample) | validation (out-of-sample)")
    n: int
    median_abs_pct: float
    mean_signed_pct: float
    within_pct: float = Field(description="Share (0 to 1) of the runs within 20 % of the measured epoch time.")


class QualityView(BaseModel):
    """The F1 prior of the configuration and the predictor's record against measured epoch times."""

    prior_applies: bool = Field(description="The prior is anchored to BigEarthNet runs.")
    prior_note: str
    expected_best_f1: float
    band: float
    confidence: str
    best_epoch: int
    early_stop_epoch: int
    curve: list[QualityPoint]
    notes: list[str]
    groups: list[ErrorGroupRow]
    done: int
    total: int
    running: bool


class PredictorScalingPoint(BaseModel):
    n_gpus: int
    epoch_s: float
    train_epoch_s: float
    speedup: float
    efficiency: float
    bottleneck: str
    vram_gb: float
    fits: bool
    energy_total_wh: float


class CostRow(BaseModel):
    provider: str
    gpu: str
    usd_per_hour: float
    cost_usd: float
    scaled: bool


class PredictorScalingView(BaseModel):
    strategy_used: str = Field(description="The strategy the points are for (data-parallel when the chosen one is not).")
    note: str
    points: list[PredictorScalingPoint]
    gpu_hours: float = Field(description="GPU-hours the chosen configuration bills: total time x GPUs of a data-parallel run.")
    cost: list[CostRow]


class RecommendedBatch(BaseModel):
    batch_per_gpu: int
    batch: int = Field(description="Global batch: the one per GPU by the GPUs that share the data.")
    epoch_s: float
    vram_gb: float
    energy_epoch_wh: float
    epochs_fit: int | None = Field(None, description="Whole epochs that fit in the hours asked for.")
    chosen: bool


class RecommendView(BaseModel):
    params: PredictorParams | None = Field(description="The recommended configuration, ready for the "
                                           "other endpoints; null when the network fits in no way.")
    n_gpus_available: int
    batch_per_gpu: int | None = None
    epoch_s: float | None = None
    vram_gb: float | None = None
    gpu_vram_gb: float
    bottleneck: str | None = None
    reason: str | None = Field(None, description="Why this batch: 'saturated' (a larger one is at most 5 % "
                               "faster), 'fastest' (the largest one compared; the others are slower), 'largest' (a larger one does "
                               "not fit), 'few_steps' (a larger one leaves under 20 steps per epoch), 'blind' (no throughput by "
                               "batch for this GPU: the largest compared) or 'given' (the measured speed that was given is "
                               "the same for every batch: the smallest from 16 up).")
    hours: float | None = None
    epochs_fit: int | None = Field(None, description="Whole epochs in the hours asked for.")
    epochs_safe: int | None = Field(None, description="The same if the prediction fell short by "
                                    "the predictor's median error on this GPU.")
    options: list[RecommendedBatch] = Field(default_factory=list, description="Every batch that fits, up to the largest one measured.")
    notes: list[str] = Field(default_factory=list)
    trust: PredictorTrust


class BenchmarkItem(BaseModel):
    id: str
    label: str
    env: str
    model: str
    gpu: str


class BenchmarkRow(BaseModel):
    batch: int
    trace: str
    img_s_train: float | None = None
    img_s_eval: float | None = None
    peak_vram_gb: float | None = None
    oom: bool
    epoch_min: float | None = None


class BenchmarkDdpRow(BaseModel):
    n_gpus: int
    global_batch: int | None = None
    speedup: float | None = None
    efficiency_pct: float | None = None
    bottleneck: str = ""
    train_epoch_min: float | None = None
    total_h: float | None = None


class BenchmarkPrecision(BaseModel):
    fp32_img_s: float
    tc_img_s: float
    tc_precision: str
    speedup: float


class StudyPoint(BaseModel):
    x: float = Field(description="Learning rate, or training step.")
    loss: float


class BenchmarkStudy(BaseModel):
    """The short training of ``paravit benchmark --convergence-study``: only what it measured. The report also
    has a final F1 and a batch size worked out from these few steps; they are not given (docs/web_v2.md)."""

    suggested_lr: float | None = Field(description="Where the loss fell fastest; null if that was the start of the "
                                                   "sweep, which only says that it did not fall.")
    min_loss_lr: float | None
    diverged_lr: float | None
    lr_curve: list[StudyPoint]
    steps: list[StudyPoint]


class BenchmarkView(BaseModel):
    id: str
    model: str
    gpu: str
    vram_gb: float | None = None
    free_vram_gb: float | None = None
    params_m: float | None = None
    sentence: str
    best_img_s: float | None = None
    fastest_epoch_min: float | None = None
    max_batch: int | None = None
    bound: str = Field(default="", description="io | compute | '' (not measured).")
    rows: list[BenchmarkRow]
    precision: BenchmarkPrecision | None = None
    ddp: list[BenchmarkDdpRow]
    study: BenchmarkStudy | None = None
    details: list[str] = Field(description="System, memory and disk lines of the report.")
    epochs: int
    gpu_hours: float | None = None
    cost: list[CostRow]


class RunPredictionRow(BaseModel):
    """What the predictor said for one run's own setup, and what the run measured."""

    run_id: str
    gpu: str | None = None
    gpu_known: bool
    n_gpus: int | None = None
    batch_per_gpu: int | None = None
    img_size: int
    n_train: int | None = None
    predicted_s: float | None = None
    measured_s: float | None = None
    error_pct: float | None = None
    predicted_wh: float | None = None
    measured_wh: float | None = None
    kind: str = Field(description="calibration (in-sample) | validation (out-of-sample)")
    throughput: str
    skipped: str = ""
    notes: list[str] = []
    benchmark_s: float | None = Field(
        default=None, description="The same epoch by a benchmark of the same network, GPU, image "
                                  "size, batch and precision (null without one).")
    benchmark_error_pct: float | None = None


class RunCheckRow(BaseModel):
    """One quantity: what was predicted, what a benchmark says and what the run measured."""

    key: str = Field(description="epoch | train | eval (s) | img_s (one process) | vram (GB per GPU) "
                                 "| energy (Wh per epoch) | f1 (BigEarthNet only)")
    predicted: float | None = None
    benchmark: float | None = None
    measured: float
    predicted_error_pct: float | None = Field(default=None, description="(predicted - measured) / measured.")
    benchmark_error_pct: float | None = None


class RunCheckView(BaseModel):
    """A run against its prediction and a benchmark of the same setup."""

    available: bool = Field(description="False when there is nothing to compare; ``reason`` says why.")
    reason: str = ""
    rows: list[RunCheckRow] = []
    setup: str = Field(default="", description="The setup both were asked about, in one line.")
    no_prediction: str = Field(default="", description="Why there is no prediction.")
    prediction_notes: list[str] = []
    kind: str = Field(default="", description="calibration (in-sample) | validation (out-of-sample)")
    benchmark_id: str | None = None
    no_benchmark: str = Field(default="", description="Why no benchmark report can be compared.")
    benchmark_notes: list[str] = []
    run_notes: list[str] = Field(default=[], description="What the run measured and cannot be compared.")
    gpu: str | None = Field(default=None, description="GPU a benchmark has to run on to be comparable.")
    can_measure: bool = Field(default=False, description="Whether a benchmark of this setup could be "
                                                         "compared (one GPU or DDP).")


class RunPredictions(BaseModel):
    rows: list[RunPredictionRow]
    done: int
    total: int
    running: bool


class PredictionSetup(BaseModel):
    """The Predictor form filled in from a run (the link "Predict this configuration")."""

    available: bool
    reason: str = ""
    params: PredictorParams | None = None
    notes: list[str] = []


class RunLiveEstimate(BaseModel):
    """What the predictor says for a run's own setup, without its measurements: the live console
    sets it next to what the run measures while it trains."""

    available: bool
    reason: str = Field(default="", description="Why there is no estimate (what the run did not record).")
    gpu: str | None = None
    n_gpus: int | None = None
    batch_per_gpu: int | None = None
    img_size: int | None = None
    precision: str | None = None
    epoch_s: float | None = Field(default=None, description="Training and validation of one epoch, seconds.")
    train_epoch_s: float | None = None
    eval_epoch_s: float | None = None
    train_samples_per_s: float | None = Field(
        default=None, description="Training images per second of one process with the disk out of "
                                  "the way (its share of the epoch over compute + sync, bubble and "
                                  "transfers included): what `epoch_end.train.samples_per_s` "
                                  "measures on rank 0. Per GPU in data parallel; the one process "
                                  "of a split model.")
    compute_samples_per_s: float | None = Field(
        default=None, description="One GPU's compute capacity with the whole model (r_c at the "
                                  "precision), without sync or bubble.")
    bottleneck: str = Field(default="", description="What sets the predicted epoch time: compute | io | sync.")
    vram_gb: float | None = Field(
        default=None, description="Peak memory per GPU in decimal GB, as `torch.cuda.max_memory_allocated` "
                                  "(compare with `epoch_end.train.gpu_peak_alloc_mb`, MiB).")
    energy_epoch_wh: float | None = None
    throughput: str = Field(default="", description="Where the predicted throughput comes from, in words.")
    kind: str = Field(default="", description="calibration (in-sample) | validation (out-of-sample)")
    notes: list[str] = []


# ── Radiograph of a run (docs/diseno_radiografia.md) ───────────────────────────────────────

class XraySampleInfo(BaseModel):
    """One image the radiograph follows."""

    index: int = Field(description="Position s in the radiograph (the `sample` of the other routes).")
    pos: int = Field(description="Position in `monitor_set.npz`.")
    label: list[int] = Field(description="True classes (indices in `classes`).")
    thumbnail: str | None = Field(default=None, description="The monitor's thumbnail as a PNG data URI.")


class FlowShape(BaseModel):
    """Sizes of the network, as the capture found them."""

    grid: list[int] = Field(description="(h, w) of the patches.")
    n_prefix: int = Field(description="Tokens before the patches (class token, registers).")
    has_cls: bool
    dim: int = Field(description="Numbers per token.")
    heads: int
    units: int = Field(description="Neurons in the MLP of each block.")
    blocks: int
    params: int


class FlowSnapshot(BaseModel):
    step: int = Field(description="Training batches done when it was taken (0: before training). With gradient "
                      "accumulation the weights change every few of them.")
    epoch: int
    batch: int = Field(description="Batch of the epoch; 0 before the training.")
    probs: list[list[float | None]] = Field(description="`[sample][class]`: the answer at that step.")


class FlowIndex(BaseModel):
    """What was recorded of the network in motion (docs/diseno_red3d.md)."""

    available: bool
    reason: str | None = None
    model: str | None = None
    classes: list[str] = []
    task: str | None = None
    shape: FlowShape | None = None
    samples: list[XraySampleInfo] = []
    snapshots: list[FlowSnapshot] = []
    tensor_steps: list[int] = Field(default=[], description="Steps with every matrix of the first sample.")
    attn_scale: list[float] = Field(default=[], description="Per block, the value drawn at full "
                                    "brightness (99.7th percentile over the whole run).")
    units_scale: list[float] = []
    contrib_scale: list[float] = Field(default=[], description="Same for |activation| x write.")
    notes: list[str] = []


class FlowArray(BaseModel):
    """An array as it was stored: little-endian floats in base64, C order."""

    shape: list[int]
    dtype: Literal["f2", "f4"] = Field(description="float16 | float32.")
    data: str


class FlowFrame(BaseModel):
    """One sample at one step."""

    step: int
    sample: int
    attn: FlowArray = Field(description="`[block][head][token]`: where the class token looks.")
    units: FlowArray = Field(description="`[block][neuron]`: activation at the class token.")
    write: FlowArray = Field(description="`[block][neuron]`: size of what the neuron adds to the "
                             "token per unit of activation.")


class FlowNeuron(BaseModel):
    """One neuron through the training, for one image."""

    sample: int
    block: int
    neuron: int
    steps: list[int]
    values: list[float | None] = Field(description="Its activation at each step.")


class FlowTensors(BaseModel):
    """Every matrix of the first sample inside one block, and the block's weights if stored."""

    step: int
    epoch: int
    block: int
    arrays: dict[str, FlowArray] = Field(description="x, ln1, q, k, v, attn, attn_out, mid, ln2, hidden, "
                                         "mlp_out, out and, if stored, w_qkv, w_proj, w_fc1, w_fc2.")


class XrayIndex(BaseModel):
    """What the radiograph of a run holds and how it was measured."""

    available: bool
    reason: str | None = None
    classes: list[str] = []
    task: str | None = None
    sample_epochs: list[int] = Field(default=[], description="Epochs with a sample radiograph.")
    step_epochs: list[int] = Field(default=[], description="Epochs with a step radiograph.")
    samples: list[XraySampleInfo] = []
    blocks: list[str] = Field(default=[], description="Block names in depth order.")
    grid: list[int] = Field(default=[], description="Common (h, w) grid of the maps.")
    heads: int | None = Field(default=None, description="Heads per block; null without attention.")
    has_attention: bool = False
    attn_query: str | None = Field(default=None, description="cls (the class token's row) | mean "
                                   "(mean of the patch rows).")
    attention_rows: int = Field(default=0, description="Samples that also store where each query looks.")
    query_index: list[int] = Field(default=[], description="Query patches (flat index in the grid).")
    key_grid: list[int] = Field(default=[], description="The (kh, kw) grid the keys of `attn_rows` are "
                                "added up on: each cell groups h/kh by w/kw patches.")
    notes: list[str] = Field(default=[], description="Epochs left out because their file could not be read.")
    timer: str | None = Field(default=None, description="cuda_event (GPU time) | cpu_wall, of the "
                              "latest step radiograph.")


class XraySample(BaseModel):
    """The maps of one sample at one epoch: ``[block][row][col]`` (``attn_cls``: ``[block][head]...``).
    Floats are rounded to three significant digits."""

    epoch: int
    sample: int
    pos: int
    classes: list[str] = []
    label: list[int] = []
    pred: list[int] = Field(default=[], description="Predicted classes at this epoch (empty if the "
                            "epoch has no predictions).")
    probs: list[float] = Field(default=[], description="Class probabilities at this epoch.")
    blocks: list[str]
    grid: list[int]
    token_norm: list[list[list[float]]]
    token_change: list[list[list[float | None]]] = Field(description="null where the block changes the shape of its input (not comparable).")
    attn_cls: list[list[list[list[float]]]] | None = None
    attn_prefix: list[list[float]] | None = None
    rollout: list[list[float]] | None = None
    attn_query: str | None = None


class XrayAttention(BaseModel):
    """Where each stored query patch of one block and head looks: ``maps[q][row][col]`` on the
    ``keys`` grid (sums of attention mass)."""

    epoch: int
    sample: int
    block: int
    head: int
    grid: list[int]
    keys: list[int] = Field(description="The (kh, kw) grid of the keys.")
    query_index: list[int]
    maps: list[list[list[float]]]


class XrayStat(BaseModel):
    """Activation statistics of one module on the first images of the step."""

    mean: float | None
    std: float | None
    rms: float | None
    min: float | None
    max: float | None
    zero_frac: float | None = Field(description="Share of outputs with |x| < 1e-6.")


class XrayModule(BaseModel):
    name: str
    kind: str
    block: int = Field(description="Index in `blocks`, or -1 outside the blocks.")
    act: XrayStat
    hist: list[int] = Field(description="Histogram of the output between `act.min` and `act.max`.")
    units_off: float | None = Field(default=None, description="Share of channels that never fire "
                                    "(activation modules only).")
    grad_rms: float | None = None
    w_rms: float | None = None
    wgrad_rms: float | None = None
    fwd_ms: float | None = None


class XrayBlockTime(BaseModel):
    name: str
    fwd_ms: float | None = Field(description="Forward of the whole block.")
    bwd_ms: float | None
    leaf_fwd_ms: float | None = Field(default=None, description="Sum of the forward of the leaf modules "
                                      "inside the block; the rest of `fwd_ms` is what runs between them.")


class XrayStep(BaseModel):
    """The modules and times of one training step."""

    epoch: int
    batch: int
    timer: str = Field(description="cuda_event (GPU time) | cpu_wall.")
    step_ms: float | None
    measured_ms: float | None = Field(description="Forward of every block plus forward of the leaf modules "
                                      "outside the blocks plus backward of every block.")
    overhead_ms: float | None = Field(description="Cost of the measurement itself (the statistics, "
                                      "histograms and gradient hooks computed inside the step); "
                                      "null in files of an older capture, which do not carry it.")
    outside_ms: float | None = Field(description="`step_ms - measured_ms - overhead_ms`: optimizer, loss, "
                                     "the backward outside the blocks and the scaler. Without "
                                     "`overhead_ms` (older files) it still includes the hooks' own cost.")
    bins: int
    blocks: list[XrayBlockTime]
    modules: list[XrayModule]


# ── What is running now (page Active) ───────────────────────────────────────────────────────

class LiveAlert(BaseModel):
    """The latest health alert of a run (event `alert`, docs/eventos.md)."""

    level: str = Field(description="warning | critical")
    code: str
    message: str
    epoch: int | None = None


class LiveGpu(BaseModel):
    """One GPU in the latest `system` event of a run."""

    name: str
    util_pct: float | None = None
    mem_used_mb: float | None = None
    mem_total_mb: float | None = None
    power_w: float | None = None
    temp_c: float | None = None


class LiveRun(BaseModel):
    """A run that is training, went silent or ended a short while ago."""

    run: RunRow
    progress: LiveProgress | None = Field(default=None, description="Only while it is `running`.")
    best_epoch: int | None = None
    eta: str | None = Field(default=None, description="Expected end, ISO 8601 (local time), while running.")
    started_at: float | None = Field(default=None, description="Unix time of `run_start`.")
    last_event_at: float | None = Field(default=None, description="Unix time of its latest event "
                                        "(or of its latest write when it has no events).")
    ended_at: float | None = Field(default=None, description="Unix time of `run_end`, once it ended.")
    samples_per_s: float | None = Field(default=None, description="Training images per second of one "
                                        "process: latest batch event, else the latest epoch.")
    gpus: list[LiveGpu] = Field(default=[], description="Latest `system` sample (inspection on).")
    gpus_at: float | None = Field(default=None, description="Unix time of that sample.")
    warnings: int = Field(default=0, description="Health alerts of level warning so far.")
    criticals: int = Field(default=0, description="Health alerts of level critical so far.")
    last_alert: LiveAlert | None = None
    last_critical: LiveAlert | None = Field(default=None, description="Latest alert of level critical.")
    job_id: str | None = Field(default=None, description="The web job that launched it, if any.")


class QueueJob(BaseModel):
    """One line of a remote cluster's queue (Slurm `squeue`)."""

    id: str
    name: str
    state: str = Field(description="Slurm state: PENDING, RUNNING, COMPLETING...")
    elapsed: str = Field(description="Time used, as the scheduler prints it (0:12:03).")
    where: str = Field(description="Node while running, reason while pending.")


class RemoteSync(BaseModel):
    """A remote cluster whose logs `paravit sync` copies here (read from `jobs/remote/<name>.json`)."""

    name: str
    env: str = Field(description="Folder of `logs/` its runs land in; the `env` of those runs.")
    last_try: float | None = Field(default=None, description="Unix time of the latest attempt.")
    last_ok: float | None = Field(default=None, description="Unix time of the latest good sync.")
    ok: bool = Field(description="The latest attempt worked.")
    error: str | None = Field(default=None, description="Short reason of the failure (no host or user).")
    error_code: str | None = None
    files_copied: int = 0
    bytes: int = 0
    runs: list[str] = Field(default=[], description="Run ids touched by the latest sync.")
    clock_offset_s: float | None = Field(default=None, description="Remote clock minus this one (s); "
                                         "applied to the age of the events of its runs.")
    queue: list[QueueJob] | None = Field(default=None, description="Null: not configured or unreadable.")
    queue_at: float | None = None


class LiveBoard(BaseModel):
    """Everything running on this machine's logs now, for the page Active (polled)."""

    now: float = Field(description="Server time (Unix), to measure ages against.")
    active: list[LiveRun] = Field(description="Runs `running` or `stalled` whose latest event is "
                                  "less than a day old, newest first.")
    ended: list[LiveRun] = Field(description="Runs that ended (`run_end`) in the last hours, newest first.")
    jobs: list[JobRow] = Field(description="Web jobs with no run yet: still starting, or ended "
                               "recently without producing one (they failed before training).")
    recent_hours: float = Field(description="How far back `ended` and `jobs` look.")
    remotes: list[RemoteSync] = Field(default=[], description="Remote clusters synced into `logs/` "
                                      "(`paravit sync`); empty when none was ever configured.")
