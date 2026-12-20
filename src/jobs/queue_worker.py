"""The queue's worker: launches the pending entries one by one, each when no job is running.

Run as ``python -m src.jobs.queue_worker`` (``job_queue.ensure_worker`` starts it detached, with
its output in ``jobs/queue/worker.log``). One instance at a time (``flock``); it exits when the
queue is empty or paused. A job of the queue that fails does not stop the queue: the next entry
goes on when it ends. If the worker dies, running jobs are not touched (they have their own
session); the entry it was launching is not retried (``interrupted``) and the rest stay pending
until ``ensure_worker`` starts another worker.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

from src.jobs import hardware, job_queue, preflight, runner
from src.jobs.spec import JobSpec

POLL_S = 5.0


def problems_of(spec: JobSpec, jobs_dir: Path | None, gpus: Callable = hardware.gpus) -> str:
    """Why the entry cannot be launched now (empty if it can): the validation and the failing
    checks of the preflight, except those that only warn (the person confirmed them)."""
    found = spec.validate()
    if found:
        return "; ".join(found)
    bad = [c for c in preflight.preflight(spec, gpus(), jobs_dir)
           if not c.ok and c.name not in preflight.WARN_ONLY]
    return "; ".join(f"{c.name}: {c.detail}" for c in bad)


def busy(jobs_dir: Path | None) -> bool:
    """Some job (from the queue or not) runs, or has just been launched."""
    return any(preflight.occupies(j) for j in runner.list_jobs(jobs_dir))


def run(jobs_dir: Path | None = None, poll_s: float = POLL_S, sleep: Callable = time.sleep,
        launch: Callable = runner.launch, status: Callable = runner.status,
        gpus: Callable = hardware.gpus) -> int:
    """The worker's loop; returns how many entries it launched. Exits at once if another
    worker holds the lock."""
    lock = job_queue.acquire_worker_lock(jobs_dir)
    if lock is None:
        return 0
    launched = 0
    with lock:
        job_queue.mark_interrupted(jobs_dir)
        while not job_queue.is_paused(jobs_dir):
            if busy(jobs_dir):
                sleep(poll_s)
                continue
            entry = job_queue.claim_next(jobs_dir)
            if entry is None:
                break
            job_id = _launch(entry, jobs_dir, launch, gpus)
            if job_id is None:
                continue
            launched += 1
            while status(job_id, jobs_dir) == runner.RUNNING:
                sleep(poll_s)
    return launched


def _launch(entry: dict, jobs_dir: Path | None, launch: Callable, gpus: Callable) -> str | None:
    """Revalidate and launch a claimed entry; its job id, or ``None`` after discarding it."""
    try:
        spec = JobSpec.from_dict(entry["spec"])
        reason = problems_of(spec, jobs_dir, gpus)
        record = None if reason else launch(spec, jobs_dir)
    except (ValueError, OSError, TypeError) as err:
        reason, record = str(err), None
    if record is None:
        job_queue.finish(entry, reason=reason, jobs_dir=jobs_dir)
        return None
    job_queue.finish(entry, job_id=record.id, jobs_dir=jobs_dir)
    return record.id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch the queued trainings one at a time.")
    parser.add_argument("--jobs-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    launched = run(args.jobs_dir)
    print(f"queue worker ended: {launched} job(s) launched", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
