"""Runs: la lista, el resumen de cada uno y su mapa de capas."""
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
    has_cloud: bool = Field(default=False, description="The run saved embeddings (see /cloud).")
    has_depth: bool = Field(default=False, description="The run saved what the network knows after each block (see /depth).")
    has_sheets: bool = Field(default=False, description="The run saved how each block arranges the images (see /sheets).")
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
