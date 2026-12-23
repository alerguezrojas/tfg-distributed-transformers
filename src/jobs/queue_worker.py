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
from dataclasses import dataclass
from pathlib import Path

from src.jobs import hardware, job_queue, preflight, runner
from src.jobs.spec import JobSpec

POLL_S = 5.0
LOCK_WAIT_S = 2.0                   # a starting worker may meet the lock of one that is leaving
LOCK_STEP_S = 0.1
BLIND_POLLS = 60                    # polls without any GPU in nvidia-smi before an entry is dropped
UNKNOWN_BUSY_S = 6 * 3600           # without /proc a recent job of unknown state counts as running


@dataclass(frozen=True)
class Verdict:
    reason: str = ""                # why the entry can never be launched (discard it)
    wait: bool = False              # it can be launched later (a GPU is busy, nvidia-smi blinked)
    blind: bool = False             # the wait is for GPUs that nvidia-smi does not list at all


def verdict(spec: JobSpec, jobs_dir: Path | None, gpus: Callable = hardware.gpus) -> Verdict:
    """Can this entry be launched now? Validation and failing preflight checks discard it, except:
    a GPU in use by someone else, a job that slipped in on its GPUs, and an empty ``nvidia-smi``
    answer (a blink) all mean wait, never discard."""
    found = spec.validate()
    if found:
        return Verdict(reason="; ".join(found))
    listed = gpus()
    bad = [c for c in preflight.preflight(spec, listed, jobs_dir) if not c.ok]
    if not listed and spec.gpus:
        return Verdict(wait=True, blind=True)
    hard = [c for c in bad if c.name not in preflight.WARN_ONLY and c.name != preflight.CLASH]
    if hard:
        return Verdict(reason="; ".join(f"{c.name}: {c.detail}" for c in hard))
    return Verdict(wait=bool(bad))


def problems_of(spec: JobSpec, jobs_dir: Path | None, gpus: Callable = hardware.gpus) -> str:
    """The reason an entry is discarded (empty if it can be launched or must wait)."""
    return verdict(spec, jobs_dir, gpus).reason


def busy(jobs_dir: Path | None) -> bool:
    """Some job (from the queue or not) runs, or has just been launched. Without ``/proc`` no
    state can be read (every job is ``unknown``), so a recent unknown job counts as running."""
    blind = not runner._PROC.exists()
    return any(preflight.occupies(j) or (blind and j["status"] == runner.UNKNOWN
                                         and time.time() - j["started"] < UNKNOWN_BUSY_S)
               for j in preflight.gpu_jobs(jobs_dir))


def _lock(jobs_dir: Path | None, sleep: Callable):
    """The worker lock, retried for ``LOCK_WAIT_S`` (the one that held it may be leaving)."""
    for _ in range(int(LOCK_WAIT_S / LOCK_STEP_S) + 1):
        lock = job_queue.acquire_worker_lock(jobs_dir)
        if lock is not None:
            return lock
        sleep(LOCK_STEP_S)
    return None


def run(jobs_dir: Path | None = None, poll_s: float = POLL_S, sleep: Callable = time.sleep,
        launch: Callable = runner.launch, status: Callable = runner.status,
        gpus: Callable = hardware.gpus) -> int:
    """The worker's loop; returns how many entries it launched. Leaves at once if another worker
    holds the lock. After releasing the lock it looks at the queue once more: an entry added in
    that window would otherwise wait for nobody."""
    launched = 0
    while True:
        lock = _lock(jobs_dir, sleep)
        if lock is None:
            return launched
        with lock:
            job_queue.mark_interrupted(jobs_dir)
            launched += _drain(jobs_dir, poll_s, sleep, launch, status, gpus)
        if job_queue.is_paused(jobs_dir) or not job_queue.pending(jobs_dir):
            return launched


def _drain(jobs_dir, poll_s, sleep, launch, status, gpus) -> int:
    launched = blind = 0
    while not job_queue.is_paused(jobs_dir):
        if busy(jobs_dir):
            sleep(poll_s)
            continue
        waiting = job_queue.pending(jobs_dir)
        if not waiting:
            break
        first = waiting[0]
        try:
            v = verdict(JobSpec.from_dict(first["spec"]), jobs_dir, gpus)
        except Exception as err:                       # an entry edited by hand
            v = Verdict(reason=f"{type(err).__name__}: {err}")
        blind = blind + 1 if v.blind else 0
        if v.wait and blind <= BLIND_POLLS:
            sleep(poll_s)
            continue
        if v.wait:
            v = Verdict(reason="nvidia-smi lists no GPU, so the chosen ones cannot be used")
        with job_queue.launching(jobs_dir):
            if not v.reason and busy(jobs_dir):
                continue                               # the web started something since the check
            entry = job_queue.claim_next(jobs_dir, expect=first["id"])
            if entry is None:
                continue                               # it moved or was removed meanwhile
            job_id, reason = (None, v.reason) if v.reason else _launch(entry, jobs_dir, launch)
        if job_id is None:
            job_queue.finish(entry, reason=reason, jobs_dir=jobs_dir)
            continue
        job_queue.finish(entry, job_id=job_id, jobs_dir=jobs_dir)
        launched += 1
        while status(job_id, jobs_dir) == runner.RUNNING:
            sleep(poll_s)
        try:
            runner.attach_run(job_id, jobs_dir)        # nobody may have been looking: say now which run it was
        except (OSError, ValueError) as err:
            print(f"{job_id}: its run was not saved ({err})", flush=True)
    return launched


def _launch(entry: dict, jobs_dir: Path | None, launch: Callable) -> tuple[str | None, str]:
    """Launch a claimed entry that passed the verdict: ``(job id, "")`` or ``(None, reason)``."""
    try:
        return launch(JobSpec.from_dict(entry["spec"]), jobs_dir).id, ""
    except Exception as err:                           # bad entry or a process that did not start
        return None, str(err) or type(err).__name__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch the queued trainings one at a time.")
    parser.add_argument("--jobs-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if not job_queue.queue_available():
        print("the job queue is not available on this platform (no fcntl)", flush=True)
        return 1
    launched = run(args.jobs_dir)
    print(f"queue worker ended: {launched} job(s) launched", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
