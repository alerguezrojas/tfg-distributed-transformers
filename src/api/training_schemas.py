"""Páginas *Training* y *Log* de un run."""
from __future__ import annotations

from pydantic import BaseModel, Field


class TrainingCurves(BaseModel):
    """What the Curves view needs beyond ``RunDetail`` (losses, metrics and the test value are there)."""

    available: bool = Field(description="At least one epoch has finished.")
    needs: str = Field(description="Sentence shown when `available` is false.")
    epochs: list[int] = []
    lr: list[float | None] | None = Field(
        default=None, description="Learning rate per epoch, one value per entry of `epochs`; "
                                  "null when the epoch table has no such column.")


class PaceDiagnosis(BaseModel):
    level: str = Field(description="bad | warn | ok | none (inspector_data.diagnose_data_wait).")
    text: str


class PaceEpochs(BaseModel):
    """Per finished epoch; every list has one entry per epoch of `epochs`."""

    epochs: list[int]
    time_s: list[float | None]
    samples_per_s: list[float | None]
    data_wait_frac: list[float | None]


class PaceBatches(BaseModel):
    """Per-batch events (``--layers batch-monitor``), thinned to `max_points` at most."""

    n_events: int = Field(description="Batch events kept by the server (the most recent ones).")
    progress: list[float] = Field(description="Fractional epoch: (epoch - 1) + batch / n_batches.")
    samples_per_s: list[float | None]
    step_time_s: list[float | None]
    data_time_s: list[float | None]
    # Split of ``step_time_s`` (docs/eventos.md); all None in a run that predates it.
    prep_time_s: list[float | None]
    fwd_time_s: list[float | None]
    bwd_time_s: list[float | None]
    opt_time_s: list[float | None]
    other_time_s: list[float | None]


class PaceKpis(BaseModel):
    mean_samples_per_s: float | None = None
    data_wait_frac: float | None = None
    median_step_ms: float | None = None
    p95_step_ms: float | None = None


class TrainingPace(BaseModel):
    available: bool
    needs: str
    epochs: PaceEpochs | None = None
    batches: PaceBatches | None = None
    kpis: PaceKpis = PaceKpis()
    diagnosis: PaceDiagnosis | None = None
    batch_hint: str = Field(default="", description="What produces the per-batch chart when it is missing.")


class SystemGpu(BaseModel):
    """Samples of one GPU. Lists are parallel to `t_s` (seconds since the first sample)."""

    index: int
    name: str
    t_s: list[float]
    util_pct: list[float | None]
    mem_used_mb: list[float | None]
    power_w: list[float | None]
    temp_c: list[float | None]
    mem_total_mb: float | None = None


class SystemGpuSummary(BaseModel):
    index: int
    name: str
    util_mean_pct: float | None = None
    util_peak_pct: float | None = None
    mem_mean_mb: float | None = None
    mem_peak_mb: float | None = None
    power_mean_w: float | None = None
    power_peak_w: float | None = None
    temp_peak_c: float | None = None
    energy_wh: float | None = Field(default=None, description="Trapezoidal integral of the sampled "
                                    "power, without the holes in the sampling: an estimate, not a "
                                    "metered value.")


class SystemHost(BaseModel):
    t_s: list[float]
    cpu_pct: list[float | None]
    ram_used_pct: list[float | None]
    proc_cpu_pct: list[float | None]
    proc_rss_mb: list[float | None]


class TrainingSystem(BaseModel):
    available: bool
    needs: str
    n_samples: int = Field(default=0, description="``system`` events kept by the server.")
    thinned: bool = Field(default=False, description="The series were thinned to at most "
                          "`max_points` samples each (the summary uses all of them).")
    gpus: list[SystemGpu] = []
    summary: list[SystemGpuSummary] = []
    total_energy_wh: float | None = None
    mean_total_power_w: float | None = Field(default=None, description="Mean of the power summed over GPUs.")
    host: SystemHost | None = None
    unsampled_s: float = Field(default=0.0, description="Seconds in holes of the sampling (the process was "
                               "busy, e.g. writing a checkpoint). They add nothing to the energy.")


class TrainingView(BaseModel):
    run_id: str
    live: bool = Field(description="The run is still training: the data grow.")
    curves: TrainingCurves
    pace: TrainingPace
    system: TrainingSystem


class RunLog(BaseModel):
    """The tail of a run's training log."""

    available: bool
    name: str = ""
    note: str = Field(default="", description="Why the log is not served (missing, too large).")
    lines: list[str] = Field(default=[], description="The last `lines` lines at most, in order.")
    first_line: int = Field(default=1, description="1-based number of the first returned line.")
    total_lines: int = 0
    truncated: bool = Field(default=False, description="`total_lines` is more than were returned.")
    size_bytes: int = 0
    anomalies: list[str] = Field(default=[], description="Up to 5 lines that report an anomaly "
                                 "(exploding or vanishing gradients, dead units, OOM) over the whole log.")
    n_anomalies: int = 0
