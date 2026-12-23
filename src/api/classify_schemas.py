"""Esquemas de probar una imagen con un run (``src/api/classify_routes.py``)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ClassifyInfo(BaseModel):
    reason: str = Field(description="Why images cannot be classified with this run; empty if they can.")
    weights: str = Field(default="", description="Checkpoint file that will be read.")
    expects: str = Field(default="", description="The image the model was trained on, in words.")
    medical: bool = Field(default=False, description="Medical images: the answer is not a diagnosis.")
    max_bytes: int


class ClassProbability(BaseModel):
    name: str
    probability: float


class Classification(BaseModel):
    predicted: list[str] = Field(description="One class; for multi-label datasets, those over the threshold.")
    expected_grade: float | None = Field(default=None, description="Ordinal datasets: sum of k times p_k.")
    threshold: float | None = Field(default=None, description="Decision threshold of multi-label and binary tasks.")
    threshold_stored: bool = Field(default=True, description="False: the checkpoint kept none and 0.5 was used.")
    classes: list[ClassProbability] = Field(description="Every class, in the order of the dataset.")
