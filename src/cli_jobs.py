"""``paravit jobs`` and ``paravit train --detach/--queue/--sweep``: trainings as separate processes."""
from __future__ import annotations

from typing import Mapping, Optional

import typer
from rich.panel import Panel
from rich.table import Table

from src.cli_common import console, parse_gpus, split_csv
from src.jobs.spec import gpu_env
from src.training.strategies import available_strategies, get_strategy

# Options that only make sense for a foreground, hand-built command: a detached job is described
# by a JobSpec (src/jobs/spec.py), which does not carry them.
_NOT_DETACHABLE = {"data_root": None, "resume": None, "launcher": "local", "nnodes": 1,
                   "node_rank": 0, "master_addr": "localhost", "master_port": 29500}


def detach_train(opts: Mapping) -> None:
    """``train --detach``: validate, start the job in its own session and say how to follow it."""
    from src.jobs import job_queue, runner
    from src.jobs.spec import JobSpec
    if opts["queue"] and opts["detach"]:
        raise typer.BadParameter("--queue and --detach are alternatives: the queue detaches each job")
    used = [k for k, default in _NOT_DETACHABLE.items() if opts[k] != default]
    if used:
        raise typer.BadParameter(f"{'--queue' if opts['queue'] else '--detach'} does not support --" + ", --".join(
            k.replace("_", "-") for k in used))
    gpu_ids = parse_gpus(opts["gpus"])
    strat = get_strategy(opts["strategy"]) if opts["strategy"] in available_strategies() else None
    if strat and opts["precision"] not in (None, "fp32") and "precision" in strat.unsupported:
        console.print(f"[yellow]--precision {opts['precision']} ignored in '{strat.name}': "
                      f"{strat.unsupported['precision']}.[/]")
    spec = JobSpec(
        strategy=opts["strategy"], config=opts["config"], model=opts["model"],
        epochs=opts["epochs"], seed=opts["seed"], batch_size=opts["batch_size"],
        precision=opts["precision"], trace=opts["trace"], layers=tuple(split_csv(opts["layers"]) or ()),
        fn=tuple(split_csv(opts["fn"]) or ()), monitor=opts["monitor"], xray=opts["xray"],
        inspect=tuple(split_csv(opts["inspect"]) or ()), n_gpus=opts["n_gpus"],
        micro_batches=opts["micro_batches"], gpus=gpu_ids, machine=opts["machine"],
        overrides=tuple(opts["set_"] or ()))
    try:
        if opts["sweep"]:
            _enqueue_sweep(spec, opts["sweep"], opts["dry_run"], job_queue)
            return
        if opts["dry_run"]:
            pretty = " ".join([f"{k}={v}" for k, v in gpu_env(gpu_ids).items()] + spec.command())
            console.print(Panel(pretty, title="command", border_style="cyan", expand=False))
            console.print("[yellow]--dry-run: not executed.[/]")
            return
        if opts["queue"]:
            _enqueue(spec, job_queue)
            return
        record = runner.launch(spec)
    except (ValueError, job_queue.QueueUnavailable) as err:
        raise typer.BadParameter(str(err)) from None
    console.print(f"[green]Job {record.id} started[/] (pid {record.pid}).")
    console.print(f"  follow it:  paravit jobs log {record.id} --tail 50\n"
                  f"  status:     paravit jobs status {record.id}\n"
                  f"  stop it:    paravit jobs stop {record.id}")


def _enqueue(spec, job_queue) -> None:
    """``train --queue``: add the spec to the queue and make sure a worker is running it."""
    entry = job_queue.enqueue(spec, source="cli")
    console.print(f"[green]Queued {entry['id']}[/] (position {len(job_queue.pending())}).")
    _start_worker(job_queue)


def _enqueue_sweep(spec, option: str, dry_run: bool, job_queue) -> None:
    """``train --queue --sweep key=v1,v2``: one entry per value."""
    from src.jobs import sweeps
    key, values = sweeps.parse_option(option)
    specs = [sweeps.vary(spec, key, v) for v in values]
    if dry_run:
        for value, one in zip(values, specs):
            console.print(Panel(" ".join(one.command()), title=f"{key}={value}", border_style="cyan", expand=False))
        console.print("[yellow]--dry-run: not queued.[/]")
        return
    added = sweeps.add(key, values, specs)
    console.print(f"[green]Queued sweep {added['id']}[/]: {len(values)} trainings, {key} = {', '.join(values)}.")
    _start_worker(job_queue)
    console.print("  see its results:  paravit jobs sweeps")


def _start_worker(job_queue) -> None:
    started = job_queue.ensure_worker()
    console.print("  worker started." if started else "  "
                  + ("the queue is paused: `paravit jobs queue --resume`."
                     if job_queue.is_paused() else "a worker is already running."))
    console.print("  see the queue:  paravit jobs queue")


jobs_app = typer.Typer(no_args_is_help=True, help="Trainings launched with `train --detach` or `--queue`.")


@jobs_app.command("list")
def jobs_list() -> None:
    """List the jobs, newest first."""
    from datetime import datetime

    from src.jobs import runner
    rows = runner.list_jobs()
    if not rows:
        console.print("No jobs yet. Start one with `paravit train --detach ...`.")
        return
    table = Table(show_header=True, header_style="bold")
    for col in ("id", "status", "exit", "started", "gpus", "strategy", "model"):
        table.add_column(col, no_wrap=(col == "id"))
    for job in rows:
        spec = job["spec"]
        table.add_row(job["id"], job["status"], "" if job["exit_code"] is None else str(job["exit_code"]),
                      datetime.fromtimestamp(job["started"]).strftime("%d/%m %H:%M:%S"),
                      ",".join(map(str, job["gpus"])) or "all", spec.get("strategy", ""),
                      spec.get("model") or "(config)")
    console.print(table)


@jobs_app.command("sweeps")
def jobs_sweeps(cancel: Optional[str] = typer.Option(None, "--cancel", help="Take out of the queue what a sweep has not "
                                                     "started yet.")) -> None:
    """The latest sweeps (`train --queue --sweep`) and what became of each value."""
    from src.jobs import job_queue, sweeps
    if cancel:
        try:
            gone = sweeps.cancel(cancel)
        except job_queue.QueueUnavailable as err:
            raise typer.BadParameter(str(err)) from None
        if gone is None:
            console.print(f"[red]No sweep '{cancel}'.[/]")
            raise typer.Exit(1)
        console.print(f"{gone} training(s) taken out of the queue.")
    found = sweeps.recent()
    if not found:
        console.print("No sweeps yet. Queue one with `paravit train --queue --sweep training.lr=0.0001,0.0003 ...`.")
        return
    for s in found:
        table = Table(show_header=True, header_style="bold", title=f"{s.id}  {s.spec.get('model') or s.spec.get('config')}",
                      title_justify="left")
        for col in (s.key, "state", "job", "reason"):
            table.add_column(col)
        for i in s.items:
            table.add_row(i.value, i.state, i.job_id or "", i.reason or "")
        console.print(table)


@jobs_app.command("queue")
def jobs_queue(remove: Optional[str] = typer.Option(None, "--remove", help="Remove a pending entry by id."),
               pause: bool = typer.Option(False, "--pause", help="Stop launching entries (the running job is not touched)."),
               resume: bool = typer.Option(False, "--resume", help="Resume the queue and start its worker.")) -> None:
    """List the queue (pending entries, worker state, latest launched), or edit it."""
    from datetime import datetime

    from src.jobs import job_queue
    if sum(bool(x) for x in (remove, pause, resume)) > 1:
        raise typer.BadParameter("use only one of --remove, --pause, --resume")
    try:
        if remove:
            if not job_queue.remove(remove):
                console.print(f"[red]No pending entry {remove}.[/]")
                raise typer.Exit(1)
            console.print(f"Removed {remove}.")
        elif pause:
            job_queue.pause()
            console.print("Queue paused: nothing new is launched until `paravit jobs queue --resume`.")
        elif resume:
            job_queue.resume()
            started = job_queue.ensure_worker() if job_queue.pending() else False
            console.print("Queue resumed" + (", worker started." if started else "."))
    except job_queue.QueueUnavailable as err:
        raise typer.BadParameter(str(err)) from None
    waiting, done = job_queue.pending(), job_queue.history()
    console.print(f"worker: [bold]{job_queue.worker_state()}[/]  pending: {len(waiting)}")
    if waiting:
        table = Table(show_header=True, header_style="bold")
        for col in ("#", "id", "queued", "strategy", "model", "user"):
            table.add_column(col)
        for i, e in enumerate(waiting, 1):
            table.add_row(str(i), e["id"], datetime.fromtimestamp(e["queued"]).strftime("%d/%m %H:%M:%S"),
                          e["spec"].get("strategy", ""), e["spec"].get("model") or "(config)", e.get("user", ""))
        console.print(table)
    for e in done:
        console.print(f"  {e['id']}  {e.get('state')}  " + (f"job {e['job_id']}" if e.get("job_id") else e.get("reason") or ""))


@jobs_app.command("status")
def jobs_status(job_id: str = typer.Argument(..., help="Job id (see `paravit jobs list`).")) -> None:
    """Status of one job: running | finished | failed | unknown."""
    from src.jobs import runner
    try:
        state = runner.status(job_id)
        record = runner.load(job_id)
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    if record is None:
        console.print(f"[red]No job {job_id}.[/]")
        raise typer.Exit(1)
    runner.attach_run(job_id)
    record = runner.load(job_id)
    done = runner.exit_info(job_id) or {}
    console.print(f"{job_id}: [bold]{state}[/]  pid={record.pid}  exit={done.get('exit_code', '-')}"
                  f"  run={record.run_stamp or '-'}")


@jobs_app.command("stop")
def jobs_stop(job_id: str = typer.Argument(..., help="Job id."),
              timeout: Optional[float] = typer.Option(None, help="Seconds between SIGTERM and SIGKILL "
                                                       "(default 10; 35 for torchrun strategies).")) -> None:
    """Stop a job (SIGTERM to its process group, SIGKILL if it does not end)."""
    from src.jobs import runner
    try:
        state = runner.stop(job_id, timeout=timeout)
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    console.print(f"{job_id}: {state}")


@jobs_app.command("log")
def jobs_log(job_id: str = typer.Argument(..., help="Job id."),
             tail: int = typer.Option(50, "--tail", min=0, help="Last N lines (0 = all).")) -> None:
    """Show the output (stdout + stderr) of a job."""
    from src.jobs import runner
    try:
        text = runner.tail(job_id, tail)
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    if text is None:
        console.print(f"[red]No log for job {job_id}.[/]")
        raise typer.Exit(1)
    print(text)
