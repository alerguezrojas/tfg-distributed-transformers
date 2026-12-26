"""Esquemas de probar una imagen con un run (``src/api/classify_routes.py``)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClassifyInfo(BaseModel):
    reason: str = Field(description="Why images cannot be classified with this run; empty if they can.")
    samples: str = Field(default="", description="Why the monitored samples cannot be explained; empty if they can.")
    weights: str = Field(default="", description="Checkpoint file that will be read.")
    expects: str = Field(default="", description="The image the model was trained on, in words.")
    medical: Literal["yes", "no", "unknown"] = Field(default="no", description="Medical images: the answer is not a "
                                                     "diagnosis. Unknown for the datasets of Hugging Face.")
    max_bytes: int


class ClassProbability(BaseModel):
    name: str
    probability: float


class ClassMap(BaseModel):
    name: str
    drops: list[list[float]] = Field(description="Rows of the grid: what the probability of the class falls when "
                                                 "that part is covered (negative: it rises).")


class Explanation(BaseModel):
    """Occlusion maps of one image (``src/explain.py``) and the check of the predicted class."""
    reason: str = Field(description="Why there is no map; empty if there is.")
    grid: int = Field(default=0, description="Parts per side.")
    target: str = Field(default="", description="The class that the check is about.")
    under: bool = Field(default=False, description="Multi-label: no class passes the threshold; the target is the "
                                                   "most probable one.")
    maps: list[ClassMap] = Field(default=[], description="One per class, in the order of `classes`.")
    covered: float = Field(default=0, description="Share of the image the check covers.")
    before: float = Field(default=0, description="Probability of the target with the whole image.")
    hot: float = Field(default=0, description="With the parts that matter most covered.")
    moved: float = Field(default=0, description="With the same shape covered in other places (mean of four).")
    clear: bool = Field(default=False, description="The map points at something: covering it matters clearly more.")


class Place(BaseModel):
    """Where the image falls among the ones the monitor follows (``src/analysis/cloud.py``)."""
    reason: str = Field(description="Why it cannot be placed; empty if it can.")
    epoch: int = Field(default=0, description="The epoch of the weights: only there it can be compared.")
    xyz: list[float] = Field(default=[], description="On the axes of `/cloud`.")
    axes: int = Field(default=0, description="The last epoch of the cloud, which its axes come from. In a run in progress, a "
                                             "new epoch changes them and `xyz` is no longer on those of `/cloud`.")
    near: list[int] = Field(default=[], description="The most alike images, the first one the most: positions in the monitor set.")
    rarity: float = Field(default=0, description="Share of the followed images that are closer to their neighbours than "
                                                 "this one is to its own.")
    strange: bool = Field(default=False, description="It is like nothing the network knows: `rarity` is over 0.99.")


class Classification(BaseModel):
    predicted: list[str] = Field(description="One class; for multi-label datasets, those over the threshold.")
    expected_grade: float | None = Field(default=None, description="Ordinal datasets: sum of k times p_k.")
    threshold: float | None = Field(default=None, description="Decision threshold of multi-label and binary tasks.")
    threshold_stored: bool = Field(default=True, description="False: the checkpoint kept none and 0.5 was used.")
    classes: list[ClassProbability] = Field(description="Every class, in the order of the dataset.")
    explanation: Explanation | None = Field(default=None, description="Only if it was asked for.")
    place: Place | None = Field(default=None, description="Only if it was asked for.")
