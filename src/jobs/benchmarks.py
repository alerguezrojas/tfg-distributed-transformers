"""Benchmarks lanzados desde la web: ``scripts/benchmark.py`` como proceso aparte, con la misma
maquinaria que los entrenamientos (``runner``) y en su carpeta, ``jobs/benchmarks/``.

Un benchmark mide la GPU, así que la necesita entera: no arranca si hay un entrenamiento u otro
benchmark en marcha, ni si otro proceso la ocupa (la medida saldría falsa y se guardaría en ``logs/``
como buena). Al revés también cuenta: Launch y la cola lo ven como un trabajo que ocupa la GPU
(``preflight.occupying``)."""
from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from src.jobs import hardware, job_queue, preflight, runner
from src.jobs.spec import RANGES, JobSpec

EPOCHS = 30                          # only scales the time estimate of the report
MAX_BATCHES = 8
SHOWN = 20                           # the newest benchmarks that are looked at
_STEP = re.compile(r"^Benchmark (\d+)/(\d+): batch=(\d+)", re.MULTILINE)
_REPORT = re.compile(r"CSV guardado: .*?(benchmark_\d{8}_\d{6})\.csv")
#: Options of the config that change what a step costs.
MEASURED = ("model.img_size", "data.image_size", "training.grad_checkpointing", "training.grad_accum_steps")
_LOCK = threading.Lock()


class Refused(ValueError):
    """The request is not a valid benchmark."""


class Busy(RuntimeError):
    """The GPU is not free. ``by`` is ``job`` (one of ours, its id in ``detail``), ``other`` (another
    process, its MB in ``detail``) or ``missing`` (nvidia-smi does not see that GPU)."""

    def __init__(self, by: str, detail: str = ""):
        super().__init__(f"{by}: {detail}")
        self.by, self.detail = by, detail


@dataclass(frozen=True)
class BenchSpec:
    config: str
    batch_sizes: tuple[int, ...]
    model: str | None = None
    precision: str = "fp32"
    compare_precision: bool = False
    tracing: bool = False              # measure each batch size with trace simple too
    gpu: int = 0
    overrides: tuple[str, ...] = ()    # ``key=value`` of MEASURED, to measure the setup of a run

    def validate(self) -> list[str]:
        problems = JobSpec(config=self.config, model=self.model, precision=self.precision, gpus=(self.gpu,),
                           overrides=self.overrides).validate()
        problems += [f"override '{o}' does not change a measurement" for o in self.overrides
                     if o.partition("=")[0] not in MEASURED]
        low, high = RANGES["batch_size"]
        sizes = self.batch_sizes
        if not 1 <= len(sizes) <= MAX_BATCHES:
            problems.append(f"between 1 and {MAX_BATCHES} batch sizes, got {len(sizes)}")
        if any(isinstance(b, bool) or not isinstance(b, int) or not low <= b <= high for b in sizes):
            problems.append(f"batch sizes must be integers in [{low}, {high}]")
        return problems

    def command(self) -> list[str]:
        """The argv. The GPU is pinned with ``CUDA_VISIBLE_DEVICES``, so the script sees it as 0."""
        from src import commands                       # lazy: it imports this package
        cmd = commands.build_benchmark_cmd(
            [self.model] if self.model else None, sorted(set(self.batch_sizes)), EPOCHS,
            ["off", "simple"] if self.tracing else ["off"], config=self.config,
            precision=self.precision, compare_precision=self.compare_precision,
            overrides=list(self.overrides) or None)
        return [cmd[0], "-u", *cmd[1:]]                # unbuffered: the page follows its lines


@dataclass(frozen=True)
class Bench:
    id: str
    status: str                      # running | finished | failed | unknown
    stopped: bool
    model: str
    config: str
    precision: str
    batch_sizes: list[int]
    gpu: int
    started: float
    step: int                        # batch sizes measured so far, counting the one in course
    steps: int
    batch: int | None                # the one in course
    report: str | None               # id of the report it wrote
    error: str
    command: str


def folder(jobs_dir: Path | None = None) -> Path:
    return Path(jobs_dir or runner.JOBS_DIR) / preflight.BENCHMARKS


def _error(text: str) -> str:
    """The last line that says something: an exception, or the message the script exits with."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _read(job: dict, base: Path) -> Bench:
    spec = job["spec"]
    text = runner.tail(job["id"], 0, base) or ""
    seen = _STEP.findall(text)
    step, steps, batch = (int(v) for v in seen[-1]) if seen else (0, 0, 0)
    report = _REPORT.search(text)
    stopped = bool((runner.exit_info(job["id"], base) or {}).get("stopped"))
    failed = job["status"] == runner.FAILED and not stopped
    return Bench(job["id"], job["status"], stopped, spec.get("model") or "", spec.get("config", ""),
                 spec.get("precision", ""), list(spec.get("batch_sizes") or []), int(spec.get("gpu") or 0),
                 job["started"], step, steps, batch or None, report[1] if report else None,
                 _error(text) if failed else "", " ".join(job["command"]))


def recent(jobs_dir: Path | None = None) -> list[Bench]:
    """Newest first."""
    base = folder(jobs_dir)
    return [_read(j, base) for j in runner.list_jobs(base)[:SHOWN]]


def _check_free(gpu: int, jobs_dir: Path | None) -> None:
    """Raises ``Busy`` unless nothing of ours runs (on any GPU: they share the disk and the CPU that the
    benchmark also measures) and nobody else computes on ``gpu``."""
    ours = preflight.occupying(jobs_dir)
    if ours:
        raise Busy("job", ours[0]["id"])
    info = next((g for g in hardware.gpus() if g.index == gpu), None)
    if info is None:
        raise Busy("missing", str(gpu))
    if preflight.is_taken(info):
        raise Busy("other", str(info.memory_used_mb))


def start(spec: BenchSpec, jobs_dir: Path | None = None) -> str:
    """Start it detached and return its id. Raises ``Refused`` or ``Busy``."""
    problems = spec.validate()
    if problems:
        raise Refused("; ".join(problems))
    with _LOCK, job_queue.launching(jobs_dir):
        _check_free(spec.gpu, jobs_dir)
        record = runner.start(spec.command(), asdict(spec), (spec.gpu,), jobs_dir=folder(jobs_dir))
    return record.id


def stop(job_id: str, jobs_dir: Path | None = None) -> str:
    return runner.stop(job_id, jobs_dir=folder(jobs_dir))
