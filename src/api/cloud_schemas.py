"""La nube de imágenes de un run: posiciones y vecinos de cada muestra del monitor, época a época."""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.api.xray_schemas import FlowArray


class CloudMix(BaseModel):
    """A class with more neighbours of another one than chance would give."""

    group: int = Field(description="Index in `groups`.")
    other: int = Field(description="The other class that is around it most above chance, index in `groups`.")
    share: float = Field(description="Fraction of its neighbours that are of the other class.")
    chance: float = Field(description="What `share` would be with random neighbours: how big the other class is.")


class CloudEpoch(BaseModel):
    epoch: int
    xyz: FlowArray = Field(description="`[sample][3]`: position on the axes common to every epoch.")
    kept: float = Field(description="Fraction of the variance of this epoch that the three axes keep.")
    share: FlowArray = Field(description="`[sample]`: labels each image has in common with its "
                             "neighbours, from 0 to 1, on the whole vector.")
    score: float = Field(description="Mean of `share`; the mean of the classes when each image has one.")
    pred: list[int] = Field(description="Predicted class of each image, index in `groups`.")
    correct: list[bool]
    mixed: list[CloudMix] = Field(description="The classes most mixed with another (one label per image).")


class CloudView(BaseModel):
    """The monitored images as points that move during training (docs/diseno_nube.md)."""

    available: bool
    reason: str | None = None
    task: str | None = None
    groups: list[str] = Field(default=[], description="The classes of the dataset, then `multiple` and `none`.")
    k: int = Field(default=0, description="Neighbours of each image that are looked at.")
    chance: float | None = Field(default=None, description="What `score` would be with random neighbours.")
    pos: list[int] = Field(default=[], description="Position of each point in the monitor set.")
    labels: list[list[int]] = Field(default=[], description="True class(es) of each point, index in `groups`; "
                                    "empty for an image without any.")
    ordered: bool = Field(default=False, description="The classes are the degrees of a scale.")
    epochs: list[CloudEpoch] = []
    notes: list[str] = []
