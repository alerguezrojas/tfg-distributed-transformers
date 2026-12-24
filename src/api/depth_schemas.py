"""En qué bloque se decide la respuesta: lo que la red ya respondería tras cada bloque."""
from __future__ import annotations

from pydantic import BaseModel, Field


class DepthEpoch(BaseModel):
    epoch: int
    settled: list[float] | None = Field(default=None, description="`[block]`: fraction of images whose answer is already "
                                        "the final one and no later block changes. `null` if the network cannot be read early.")
    right: list[float] | None = Field(default=None, description="`[block]`: fraction of images whose answer at that block is right.")
    near: list[float] | None = Field(default=None, description="`[block]`: labels each image has in common with its "
                                     "neighbours, from 0 to 1, on the mean of its patches.")
    half: int | None = Field(default=None, description="First block with half of the answers settled, from 1.")
    block: list[int] | None = Field(default=None, description="`[image]`: block at which its answer is settled, from 1.")
    correct: list[bool] = Field(default=[], description="`[image]`: whether its final answer is right.")


class DepthView(BaseModel):
    """What the network already knows after each block (docs/diseno_bloques.md)."""

    available: bool
    reason: str | None = None
    task: str | None = None
    blocks: list[str] = Field(default=[], description="Blocks of the body in depth order.")
    groups: list[str] = Field(default=[], description="The classes of the dataset, then `multiple` and `none`.")
    group: list[int] = Field(default=[], description="`[image]`: its true class, index in `groups`.")
    k: int = Field(default=0, description="Neighbours of each image that are looked at.")
    chance: float | None = Field(default=None, description="What `near` would be with random neighbours.")
    epochs: list[DepthEpoch] = []
    notes: list[str] = []
