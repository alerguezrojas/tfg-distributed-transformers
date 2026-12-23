"""Página Comparar."""
from __future__ import annotations

from pydantic import BaseModel, Field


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
    label: str = Field(description="Date and short name of the series.")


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
