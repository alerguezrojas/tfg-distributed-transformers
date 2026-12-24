"""El diagnóstico de un run: preguntas con su respuesta."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DiagnosisAnswer(BaseModel):
    topic: Literal["epochs", "memory", "stable", "classes", "network", "speed", "test"]
    level: Literal["bad", "warn", "ok", "unknown"] = Field(description="bad: it spoilt the run; warn: worth a look; "
                                                           "ok: nothing to do; unknown: the run did not save what it takes.")
    question: str
    text: str = Field(description="The answer, with the figures of this run.")
    advice: str = Field(default="", description="What to do about it; empty if nothing.")


class Diagnosis(BaseModel):
    run_id: str
    answers: list[DiagnosisAnswer] = Field(description="What to look at first goes first.")
