"""Modelos de respuesta de la pestaña Errors (``src/api/errors.py``).

Aparte de ``schemas.py`` para que las dos pestañas que se desarrollan a la vez no se pisen.
Todo número que pueda ser indefinido (NaN) viaja como ``null``: JSON no tiene NaN.
"""
from __future__ import annotations

from pydantic import BaseModel as _PydanticBase, ConfigDict, Field


class Model(_PydanticBase):
    """Base of every model here: fields with a default are still always present in the answer,
    so the generated TypeScript types do not mark them optional."""
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


class Interval(Model):
    """A point estimate with its bootstrap interval (``lo`` and ``hi`` are null without one)."""
    estimate: float | None = None
    lo: float | None = None
    hi: float | None = None


class ErrorView(Model):
    """One view of the tab: ``needs`` is the sentence shown when it has no data."""
    key: str
    label: str
    available: bool
    needs: str


class ErrorSource(Model):
    key: str                        # val | test
    label: str
    available: bool
    detail: str | None = None       # what the source is (samples, file)


class ErrorsOverview(Model):
    """What the Errors tab can show for a run: sources, inspected epochs and the views."""
    available: bool
    reason: str | None = None
    task: str | None = None
    ordinal: bool = False
    classes: list[str] = Field(default_factory=list)
    sources: list[ErrorSource] = Field(default_factory=list)
    source: str = "val"
    epochs: list[int] = Field(default_factory=list)
    epoch: int | None = None
    best_epoch: int | None = None
    n_monitored: int | None = None          # samples of the monitor set (the subset)
    n_full: int | None = None               # samples of the full validation set at ``epoch``
    n_test: int | None = None
    threshold: float | None = None          # the one recorded with the data
    threshold_note: str | None = None
    threshold_warning: str | None = None
    has_thumbs: bool = False
    groups: list[str] = Field(default_factory=list)
    views: list[ErrorView] = Field(default_factory=list)
    origin: str = "monitor"                 # monitor | csv (a run with only the CSVs of --layers confusion)


class _Base(Model):
    """Fields every view of the tab answers with: what data the figures were measured on."""
    available: bool = True
    reason: str | None = None
    source: str = "val"
    epoch: int | None = None
    data: str = "subset"            # full | subset | test
    n: int = 0
    note: str = ""                  # one sentence: which samples the numbers are computed on
    origin: str = "monitor"         # monitor | test | csv: where the figures come from
    origin_note: str = ""           # one line saying it in words (the CSV case also gives the threshold)


# ── Confusion ──────────────────────────────────────────────────────────────────────────────

class ClassCounts(Model):
    name: str
    tp: int
    fp: int
    fn: int
    tn: int


class TopConfusion(Model):
    true: str
    pred: str
    value: float                    # P(model also predicts ``pred`` | ``true`` present)
    lift: float                     # that over how often ``pred`` is predicted in general


class ConfusionResult(_Base):
    kind: str = "single"            # single | binary | multilabel
    classes: list[str] = Field(default_factory=list)       # labels of the rows and columns
    matrix: list[list[float]] = Field(default_factory=list)   # counts; row shares when origin is csv
    per_class: list[ClassCounts] = Field(default_factory=list)
    threshold: float | None = None
    reading: str | None = None
    reading_detail: str | None = None
    top_confusions: list[TopConfusion] = Field(default_factory=list)
    clickable: bool = False         # the samples of a cell can be listed (monitor, with images)


# ── Samples ────────────────────────────────────────────────────────────────────────────────

class ClassProb(Model):
    index: int
    name: str
    prob: float


class SampleRow(Model):
    pos: int                        # position in the monitor set
    true: str
    pred: str
    confidence: float
    correct: bool
    loss: float | None = None
    flip: str = ""                  # to_wrong | to_right | empty
    top: list[ClassProb] = Field(default_factory=list)


class SamplePage(_Base):
    total: int = 0                  # samples that match the filters
    offset: int = 0
    rows: list[SampleRow] = Field(default_factory=list)
    threshold: float | None = None
    has_thumbs: bool = False
    previous_epoch: int | None = None
    n_right: int = 0                # of the whole monitor set at this epoch
    n_samples: int = 0


class TrajectoryLine(Model):
    index: int
    name: str
    is_true: bool
    probs: list[float | None]       # one per epoch of ``epochs``


class SampleDetail(_Base):
    row: SampleRow | None = None
    has_cam: bool = False
    cam_class: str | None = None
    epochs: list[int] = Field(default_factory=list)
    lines: list[TrajectoryLine] = Field(default_factory=list)


# ── Per class ──────────────────────────────────────────────────────────────────────────────

class ClassRow(Model):
    name: str
    support: int | None = None      # null when the scores come from a CSV (it keeps no counts)
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None


class ClassTrend(Model):
    name: str
    precision: list[float | None]
    recall: list[float | None]
    f1: list[float | None]


class PerClassResult(_Base):
    threshold_note: str | None = None     # which decision rule the scores use, in words
    classes: list[ClassRow] = Field(default_factory=list)
    threshold: float | None = None
    trend_epochs: list[int] = Field(default_factory=list)
    trend: list[ClassTrend] = Field(default_factory=list)


# ── ROC and PR ─────────────────────────────────────────────────────────────────────────────

class Curve(Model):
    x: list[float]
    y: list[float]
    score: float | None = None      # AUC (ROC) or average precision (PR)


class ClassCurves(Model):
    name: str
    roc: Curve
    pr: Curve


class Sweep(Model):
    thresholds: list[float]
    f1: list[float | None]
    precision: list[float | None]
    sensitivity: list[float | None]
    specificity: list[float | None]
    best_threshold: float
    best_f1: float


class ClassMetrics(Model):
    name: str
    support: int
    auc: float | None = None
    ap: float | None = None
    f1: float | None = None
    sensitivity: float | None = None
    specificity: float | None = None
    precision: float | None = None
    ci: dict[str, Interval] | None = None


class Intervals(Model):
    n_boot: int
    seed: int
    note: str
    metrics: dict[str, Interval]


class Evolution(Model):
    epochs: list[int]
    series: dict[str, list[float | None]]


class CurvesResult(_Base):
    task: str = "multilabel"
    macro_auc: float | None = None
    micro_auc: float | None = None
    macro_ap: float | None = None
    micro_ap: float | None = None
    classes: list[ClassCurves] = Field(default_factory=list)
    micro: ClassCurves | None = None
    sweep: Sweep | None = None
    threshold: float | None = None          # the one the table and the intervals use (null: argmax)
    threshold_note: str | None = None
    threshold_warning: str | None = None
    intervals: Intervals | None = None
    table: list[ClassMetrics] = Field(default_factory=list)
    evolution: Evolution | None = None


# ── Calibration ────────────────────────────────────────────────────────────────────────────

class CalBin(Model):
    lower: float
    upper: float
    count: int
    confidence: float | None = None
    accuracy: float | None = None


class CalClass(Model):
    name: str
    positives: int
    ece: float | None = None
    mce: float | None = None
    brier: float | None = None
    ace: float | None = None
    slope: float | None = None
    intercept: float | None = None


class CalibrationResult(_Base):
    task: str = "multilabel"
    bins: list[CalBin] = Field(default_factory=list)
    n_bins: int = 15
    ece: float | None = None
    mce: float | None = None
    brier: float | None = None
    slope: float | None = None
    slope_se: float | None = None
    intercept: float | None = None          # calibration-in-the-large
    adaptive_ece: float | None = None
    classwise_ece: float | None = None
    level: str = "none"                     # over | under | ok | none
    reading: str = ""
    basis: str = ""                         # what a "prediction" is for this task
    classes: list[CalClass] = Field(default_factory=list)
    evolution: Evolution | None = None


# ── Operating point ────────────────────────────────────────────────────────────────────────

class Cutoff(Model):
    label: str
    n_pos: int
    n_neg: int
    sensitivity: float | None = None
    specificity: float | None = None
    ppv: float | None = None
    npv: float | None = None
    auc: float | None = None


class OperatingResult(_Base):
    classes: list[str] = Field(default_factory=list)
    cls: int = 0
    criteria: list[str] = Field(default_factory=list)
    criterion: str = "fixed"
    threshold: float | None = None
    sens_target: float | None = None
    counts: dict[str, int] = Field(default_factory=dict)
    metrics: dict[str, Interval] = Field(default_factory=dict)
    prevalence_observed: float | None = None
    prevalence_used: float | None = None
    n_boot: int = 0
    interval_note: str | None = None
    roc_x: list[float] = Field(default_factory=list)
    roc_y: list[float] = Field(default_factory=list)
    auc: float | None = None
    point: list[float] = Field(default_factory=list)
    threshold_note: str | None = None
    threshold_warning: str | None = None
    cutoffs: list[Cutoff] = Field(default_factory=list)


# ── Subgroups ──────────────────────────────────────────────────────────────────────────────

class GroupRow(Model):
    group: str
    n: int
    small: bool
    metrics: dict[str, float | None]
    ci: dict[str, list[float | None]] | None = None


class GroupGap(Model):
    metric: str
    gap: float | None = None
    high_group: str | None = None       # the group with the highest value of the metric
    high: float | None = None
    low_group: str | None = None
    low: float | None = None


class SubgroupResult(_Base):
    variables: list[str] = Field(default_factory=list)
    variable: str | None = None
    threshold: float | None = None
    min_size: int = 20
    n_boot: int = 0
    interval_note: str | None = None
    overall: GroupRow | None = None
    groups: list[GroupRow] = Field(default_factory=list)
    gaps: list[GroupGap] = Field(default_factory=list)
