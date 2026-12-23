"""Esquemas del informe de un run pedido desde la web (``src/api/report_routes.py``)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunReport(BaseModel):
    state: Literal["none", "running", "ready", "failed"]
    reason: str = Field(description="Why no report can be written; empty if one can.")
    inspected: bool = Field(description="The run has --monitor data: without it the report has no "
                                        "evaluation nor dynamics sections.")
    started: float | None = None
    finished: float | None = None
    size: int | None = Field(default=None, description="Bytes of the file.")
    error: str = ""
