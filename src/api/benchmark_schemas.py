"""Esquemas de los benchmarks que lanza la web (``src/api/benchmark_routes.py``)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class BenchmarkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config: str = Field(max_length=200, description="Config whose dataset and options are measured.")
    model: str | None = Field(default=None, max_length=120, description="None: the config's.")
    batch_sizes: list[int] = Field(min_length=1, max_length=8)
    precision: Literal["fp32", "tf32", "amp", "bf16"] = "fp32"
    compare_precision: bool = Field(default=False, description="Also fp32 against the best Tensor-core precision.")
    tracing: bool = Field(default=False, description="Also with trace simple, to see what recording costs.")
    gpu: int = Field(default=0, ge=0, le=63)
    overrides: dict[str, str] = Field(default_factory=dict, max_length=4,
                                      description="Options of a run that change its speed: input size, gradient "
                                                  "checkpointing and accumulation.")


class BenchmarkStop(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BenchmarkJob(BaseModel):
    id: str
    status: Literal["running", "finished", "failed", "unknown"]
    stopped: bool
    model: str = Field(description="Empty: the config's.")
    config: str
    precision: str
    batch_sizes: list[int]
    gpu: int
    started: float
    step: int = Field(description="Measurements started, of ``steps``; 0 while it loads the model.")
    steps: int
    batch: int | None = Field(default=None, description="Batch size being measured.")
    report: str | None = Field(default=None, description="Id of the report it wrote.")
    error: str = ""
    command: str
