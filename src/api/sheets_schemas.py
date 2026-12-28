"""La red lámina a lámina: las imágenes que sigue el monitor, a la salida de cada bloque y en cada época."""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.api.xray_schemas import FlowArray


class SheetsEpoch(BaseModel):
    epoch: int = Field(description="0 is the network before its first step.")
    xy: FlowArray = Field(description="`[block][image][2]`: position on the plane of the block, at a mean square distance of 1 "
                          "from its centre. Turned so that an image can be followed from one epoch and block to the next.")
    score: list[float] = Field(description="`[block]`: labels each image has in common with its neighbours, from 0 to 1.")
    kept: list[float] = Field(description="`[block]`: fraction of the variance that the plane keeps.")
    same: list[float | None] | None = Field(default=None, description="`[block]`: likeness (linear CKA) to the arrangement "
                                            "of before the first step, 1 if nothing changed. `null` if that was not saved.")
    pred: list[int] = Field(description="Predicted class of each image, index in `groups`.")
    correct: list[bool]


class SheetsView(BaseModel):
    """What each block makes of the followed images, while the network trains (docs/diseno_laminas.md)."""

    available: bool
    reason: str | None = None
    task: str | None = None
    blocks: list[str] = Field(default=[], description="Blocks of the body in depth order.")
    shown: list[int] = Field(default=[], description="Number of each block from 1; not all of them in a very deep network.")
    groups: list[str] = Field(default=[], description="The classes of the dataset, then `multiple` and `none`.")
    k: int = Field(default=0, description="Neighbours of each image that are looked at.")
    chance: float | None = Field(default=None, description="What `score` would be with random neighbours.")
    pos: list[int] = Field(default=[], description="Position of each image in the monitor set.")
    labels: list[list[int]] = Field(default=[], description="True class(es) of each image, index in `groups`.")
    ordered: bool = Field(default=False, description="The classes are the degrees of a scale.")
    epochs: list[SheetsEpoch] = []
    notes: list[str] = []
