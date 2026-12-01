"""Modelos de respuesta de la API: lo que describe el OpenAPI y de lo que salen los tipos del
frontend (``pnpm gen:api``)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class RunRow(BaseModel):
    """One row of the Runs table."""

    id: str = Field(description="Stable run id (the run's timestamp); safe to use in a URL.")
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
