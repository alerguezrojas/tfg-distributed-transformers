"""Lo que está en marcha (página *En curso*)."""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.api.launch_schemas import JobRow
from src.api.run_schemas import LiveProgress, RunRow


class LiveAlert(BaseModel):
    """The latest health alert of a run (event `alert`, docs/eventos.md)."""

    level: str = Field(description="warning | critical")
    code: str
    message: str
    epoch: int | None = None


class LiveGpu(BaseModel):
    """One GPU in the latest `system` event of a run."""

    name: str
    util_pct: float | None = None
    mem_used_mb: float | None = None
    mem_total_mb: float | None = None
    power_w: float | None = None
    temp_c: float | None = None


class LiveRun(BaseModel):
    """A run that is training, went silent or ended a short while ago."""

    run: RunRow
    progress: LiveProgress | None = Field(default=None, description="Only while it is `running`.")
    best_epoch: int | None = None
    eta: str | None = Field(default=None, description="Expected end, ISO 8601 (local time), while running.")
    started_at: float | None = Field(default=None, description="Unix time of `run_start`.")
    last_event_at: float | None = Field(default=None, description="Unix time of its latest event "
                                        "(or of its latest write when it has no events).")
    ended_at: float | None = Field(default=None, description="Unix time of `run_end`, once it ended.")
    samples_per_s: float | None = Field(default=None, description="Training images per second of one "
                                        "process: latest batch event, else the latest epoch.")
    gpus: list[LiveGpu] = Field(default=[], description="Latest `system` sample (inspection on).")
    gpus_at: float | None = Field(default=None, description="Unix time of that sample.")
    warnings: int = Field(default=0, description="Health alerts of level warning so far.")
    criticals: int = Field(default=0, description="Health alerts of level critical so far.")
    last_alert: LiveAlert | None = None
    last_critical: LiveAlert | None = Field(default=None, description="Latest alert of level critical.")
    job_id: str | None = Field(default=None, description="The web job that launched it, if any.")


class QueueJob(BaseModel):
    """One line of a remote cluster's queue (Slurm `squeue`)."""

    id: str
    name: str
    state: str = Field(description="Slurm state: PENDING, RUNNING, COMPLETING...")
    elapsed: str = Field(description="Time used, as the scheduler prints it (0:12:03).")
    where: str = Field(description="Node while running, reason while pending.")


class RemoteSync(BaseModel):
    """A remote cluster whose logs `paravit sync` copies here (read from `jobs/remote/<name>.json`)."""

    name: str
    env: str = Field(description="Folder of `logs/` its runs land in; the `env` of those runs.")
    last_try: float | None = Field(default=None, description="Unix time of the latest attempt.")
    last_ok: float | None = Field(default=None, description="Unix time of the latest good sync.")
    ok: bool = Field(description="The latest attempt worked.")
    error: str | None = Field(default=None, description="Short reason of the failure (no host or user).")
    error_code: str | None = None
    files_copied: int = 0
    bytes: int = 0
    runs: list[str] = Field(default=[], description="Run ids touched by the latest sync.")
    clock_offset_s: float | None = Field(default=None, description="Remote clock minus this one (s); "
                                         "applied to the age of the events of its runs.")
    queue: list[QueueJob] | None = Field(default=None, description="Null: not configured or unreadable.")
    queue_at: float | None = None


class LiveBoard(BaseModel):
    """Everything running on this machine's logs now, for the page Active (polled)."""

    now: float = Field(description="Server time (Unix), to measure ages against.")
    active: list[LiveRun] = Field(description="Runs `running` or `stalled` whose latest event is "
                                  "less than a day old, newest first.")
    ended: list[LiveRun] = Field(description="Runs that ended (`run_end`) in the last hours, newest first.")
    jobs: list[JobRow] = Field(description="Web jobs with no run yet: still starting, or ended "
                               "recently without producing one (they failed before training).")
    recent_hours: float = Field(description="How far back `ended` and `jobs` look.")
    remotes: list[RemoteSync] = Field(default=[], description="Remote clusters synced into `logs/` "
                                      "(`paravit sync`); empty when none was ever configured.")
