"""El relieve de errores: las imágenes que sigue el monitor sobre un mapa fijo, con su error como altura."""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.api.xray_schemas import FlowArray


class ReliefEpoch(BaseModel):
    epoch: int = Field(description="0 is the network before its first step.")
    height: FlowArray = Field(description="`[image]`: what the right answer lacks to be sure, from 0 to 1.")
    pred: list[int] = Field(description="Predicted class of each image, index in `groups`.")
    correct: list[bool]
    around: FlowArray = Field(description="`[image]`: mean height of its neighbours.")
    alone: list[int] = Field(description="High images among low ones, the clearest first.")
    together: list[int] = Field(description="High images among other high ones, the clearest first.")
    high: int = Field(description="Images of 0.5 or more.")


class ReliefView(BaseModel):
    """Where the network fails and how that place changes while it trains (docs/diseno_relieve.md)."""

    available: bool
    reason: str | None = None
    task: str | None = None
    groups: list[str] = Field(default=[], description="The classes of the dataset, then `multiple` and `none`.")
    k: int = Field(default=0, description="Neighbours of each image that are looked at.")
    pos: list[int] = Field(default=[], description="Position of each image in the monitor set.")
    labels: list[list[int]] = Field(default=[], description="True class(es) of each image, index in `groups`.")
    ordered: bool = Field(default=False, description="The classes are the degrees of a scale.")
    floor: FlowArray | None = Field(default=None, description="`[image][2]`: its place on the map, the same at every epoch.")
    kept: float | None = Field(default=None, description="Fraction of the variance of that epoch that the map keeps.")
    drawn: int | None = Field(default=None, description="Epoch whose arrangement is the map.")
    epochs: list[ReliefEpoch] = []
    notes: list[str] = []
