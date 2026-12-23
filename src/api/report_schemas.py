"""Esquemas del informe de un run pedido desde la web (``src/api/report_routes.py``)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReportFile(BaseModel):
    finished: float
    size: int = Field(description="Bytes of the file.")
    outdated: bool = Field(description="The run has written more events since.")


class RunReport(BaseModel):
    state: Literal["none", "running", "ready", "failed"] = Field(description="Of the last attempt.")
    reason: str = Field(description="Why no report can be written; empty if one can.")
    inspected: Literal["yes", "pending", "no"] = Field(
        description="Whether there is --monitor data (without it the report has no evaluation nor dynamics "
                    "sections); 'pending' if the run is still in its first epoch.")
    file: ReportFile | None = Field(default=None, description="The report that can be opened: the last one that "
                                                              "went well, even if a later attempt did not.")
    error: str = ""
