"""El mapa de un dataset antes de entrenar (docs/diseno_mapa.md): qué hay hecho, y sus puntos."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.api.xray_schemas import FlowArray


class MapRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    network: str = Field(default="", max_length=120, description="One of `networks`; empty for the usual one.")


class MapState(BaseModel):
    task: str
    reason: str = Field(default="", description="Why it cannot be made here; empty when it can.")
    networks: list[str] = Field(description="Networks of timm on this machine, any of which can look at it.")
    network: str = Field(description="The one it would be made with if none is chosen.")
    state: Literal["none", "running", "failed"] = Field(description="Of the last attempt.")
    share: float | None = Field(default=None, description="Of the images already read, while it runs.")
    error: str = ""
    made: float | None = Field(default=None, description="When the saved one was made; it is also its version. Null: there is none.")
    made_with: str = Field(default="", description="The network of the saved one.")
    stale: bool = Field(default=False, description="The files of the dataset are not the ones it was made from.")


class MapClass(BaseModel):
    """What is around the images of a class that the network has not been trained with."""

    group: int = Field(description="Index in `groups`.")
    n: int = Field(description="Images looked at.")
    share: float = Field(description="Fraction of their neighbours that are of the class.")
    other: int | None = Field(description="The other class there is most of around them, index in `groups`.")
    other_share: float


class MapSplit(BaseModel):
    split: str
    n: int = Field(description="Images looked at.")
    total: int = Field(description="Images of the split.")
    beyond: float | None = Field(default=None, description="Only of test: fraction that is farther from train than all of val but `usual`.")
    differs: bool = Field(default=False, description="`beyond` is more than chance explains: the split is not like val.")


class DatasetMap(BaseModel):
    """A sample of the images as points, placed by a pretrained network that nobody has fine-tuned."""

    network: str
    task: str
    ordered: bool = Field(description="The classes are the degrees of a scale.")
    groups: list[str] = Field(description="The classes of the dataset, then `multiple` and `none`.")
    k: int = Field(description="Neighbours of each image that are looked at, always of train.")
    splits: list[MapSplit]
    usual: float
    split: list[int] = Field(description="Split of each point, index in `splits`.")
    index: list[int] = Field(description="Position of each image in its split.")
    labels: list[list[int]] = Field(description="Class(es) of each point, index in `groups`; empty for none.")
    xyz: FlowArray = Field(description="`[image][3]`.")
    kept: float = Field(description="Fraction of the differences that the three axes keep.")
    near: FlowArray = Field(description="`[image][k]`: positions of its neighbours, the nearest first.")
    share: FlowArray = Field(description="`[image]`: labels it has in common with its neighbours, from 0 to 1.")
    guess: list[int] = Field(default=[], description="Class most of its neighbours are of, index in `groups`; empty with several labels per image.")
    score: float = Field(description="Mean of `share` over val and test: the mean of the classes when each image has one, and of the images with some label when they can have several.")
    chance: float = Field(description="What `score` would be with random neighbours.")
    copying: float | None = Field(default=None, description="Accuracy in val of answering `guess`, without training anything.")
    largest: float | None = Field(default=None, description="Accuracy in val of always answering its most common class.")
    hard_in: str = Field(description="The split whose images `classes` is about: val when there is one.")
    least: int = Field(description="Images of `hard_in` that a class needs to be in `classes`.")
    classes: list[MapClass] = Field(default=[], description="The hardest first (one label per image).")
    doubtful: list[int] = Field(default=[], description="Positions of the images whose neighbours are all of one other class, the closest first.")
    n_doubtful: int = 0
