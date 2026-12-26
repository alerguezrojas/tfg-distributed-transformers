"""Dos runs frente a frente: las respuestas de dos redes a las mismas imágenes."""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.api.xray_schemas import FlowArray


class DuelRun(BaseModel):
    id: str
    epoch: int = Field(description="Its best epoch or, if the monitor did not save it, the last one it did.")


class DuelSide(BaseModel):
    id: str
    epoch: int
    right: float = Field(description="Share of the images it answers well.")
    pred: list[int] = Field(description="Predicted class of each image, index in `groups`.")
    correct: list[bool]
    floor: FlowArray | None = Field(default=None, description="`[image][2]`: the map of the images as this network arranges them.")
    drawn: int | None = Field(default=None, description="Epoch whose arrangement is the map.")
    gathered: float | None = Field(default=None, description="On its map, correlation of the lead of each image with that of its neighbours.")
    random: float | None = Field(default=None, description="What chance gives 19 times out of 20 for `gathered`.")
    zones: bool = Field(default=False, description="Each network has its own part of this map.")


class DuelClass(BaseModel):
    group: int = Field(description="Index in `groups`.")
    images: int
    right: tuple[float, float] = Field(description="Share of its images in which each network says it.")


class DuelView(BaseModel):
    """The same images answered by two networks (docs/diseno_frente.md)."""

    available: bool
    reason: str | None = None
    runs: list[DuelRun] = Field(default=[], description="The ones of the selection that can be put face to face: they follow the same images.")
    task: str | None = None
    groups: list[str] = Field(default=[], description="The classes of the dataset, then `multiple` and `none`.")
    ordered: bool = Field(default=False, description="The classes are the degrees of a scale.")
    k: int = Field(default=0, description="Neighbours of each image that are looked at.")
    pos: list[int] = Field(default=[], description="Position of each image in the monitor set.")
    labels: list[list[int]] = Field(default=[], description="True class(es) of each image, index in `groups`.")
    sides: list[DuelSide] = Field(default=[], description="The two networks.")
    lead: FlowArray | None = Field(default=None, description="`[image]`, from -1 to 1: how much lower the error of the first is.")
    who: list[int] = Field(default=[], description="Who answers each image well: 0 both, 1 the first, 2 the second, 3 neither.")
    chance: float | None = Field(default=None, description="Probability of such a difference if both were as good (exact McNemar test).")
    joint: float | None = Field(default=None, description="Share answered well by the mean of the two.")
    joint_chance: float | None = Field(default=None, description="The same test for the mean against the better one.")
    ahead: tuple[list[int], list[int]] = Field(default=([], []), description="Images with the clearest lead of each one.")
    classes: list[DuelClass] = []
