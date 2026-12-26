"""Esquemas de la inspección de un run con los pesos que guardó (``src/api/inspection_routes.py``)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class InspectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Added(BaseModel):
    epoch: int = Field(description="The only epoch it tells of: the one the weights are of.")
    everything: bool = Field(description="The run was not monitored: all there is comes from its weights. "
                                         "Otherwise, only the blocks of that epoch.")


class RunInspection(BaseModel):
    missing: Literal["everything", "blocks", "start", "nothing"] = Field(
        description="What the run did not save and its weights can still give; `start`: only how the network was before training.")
    possible: bool = Field(description="The run has ended, its weights are here and its dataset is known.")
    state: Literal["none", "running", "failed"] = Field(description="Of the last attempt.")
    share: float | None = Field(default=None, description="Of the validation already read, while it runs.")
    error: str = ""
    added: Added | None = Field(default=None, description="What was already added this way.")
