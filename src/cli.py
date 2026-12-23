"""ParaViT-Lab — unified command-line interface (``paravit <command>``).

One entry point for everything that runs in a terminal, where the compute lives:
launch trainings (any strategy), estimate before training (analytic), run a real
benchmark, evaluate on the test split, write a run report and open the dashboard. The web stays
read-only (visualisation); anything that needs a GPU is driven from here — the
same separation used by Weights & Biases / MLflow / TensorBoard.

    uv run paravit.py --help
    uv run paravit.py estimate --model vit_base_patch16_224 --gpu "Tesla T4" --strategy ddp --n-gpus 2
    uv run paravit.py train   --strategy single --config configs/train.yaml
    uv run paravit.py train   --strategy ddp --n-gpus 2 --config configs/train_demo_ddp.yaml
    uv run paravit.py eval    --checkpoint checkpoints/local/single/vit_base_patch16_224/<sello>/best.pt --split test
    uv run paravit.py dashboard

(``uv run tfg.py`` keeps working as a backward-compatible alias.)

The argv builders (``build_*_cmd``) are pure and unit-tested; the Typer commands
just assemble them and run them (or print them with ``--dry-run``).
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Mapping, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.jobs.spec import check_gpus, gpu_env
from src.slurm import LAUNCHERS, slurm_torchrun
from src.training.strategies import available_strategies, get_strategy

ROOT = Path(__file__).resolve().parents[1]
_DRY_RUN_HELP = "Print the command without running it."
_MACHINE_HELP = ("Machine profile (configs/machines/<name>.yaml; 'none' = no profile). Default: "
                 "$PARAVIT_MACHINE, else the profile matching this hostname.")
_SET_HELP = ("Override any config key, e.g. --set training.lr=1e-4 (repeatable; YAML value; "
             "applied after the machine profile).")
console = Console()
app = typer.Typer(
    add_completion=False, no_args_is_help=True,
    help="ParaViT-Lab — distributed Vision Transformers. Train, estimate, benchmark, evaluate and visualise.",
)

_DEFAULT_CONFIG = "configs/train.yaml"
_PIPELINE = "pipeline"

# Canonical names of the strategy registry (src/training/strategies.py); aliases such as
# "model-parallel" are also accepted wherever a strategy is given.
STRATEGIES = tuple(available_strategies())


# ── Pure command builders (unit-tested) ───────────────────────────────────────

def _config_flags(machine: str | None, overrides: list[str] | None) -> list[str]:
    """``--machine`` / ``--set`` forwarded to the script, which applies them to its config."""
    flags = ["--machine", machine] if machine else []
    for item in overrides or []:
        flags += ["--set", item]
    return flags


def _torchrun(nproc: int, nnodes: int, node_rank: int,
              master_addr: str, master_port: int) -> list[str]:
    """torchrun prefix (via ``python -m torch.distributed.run`` for a stable path)."""
    base = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}"]
    if nnodes > 1:
        base += [f"--nnodes={nnodes}", f"--node_rank={node_rank}",
                 f"--master_addr={master_addr}", f"--master_port={master_port}"]
    return base


def _strategy_flags(spec, **options) -> list[str]:
    """``--batch-size`` / ``--resume`` / ``--inspect``: forwarded when given, and an error if the
    strategy cannot honour them (the launcher would reject them anyway)."""
    flags = []
    for dest, value in options.items():
        if value is None:
            continue
        flag = "--" + dest.replace("_", "-")
        if dest in spec.unsupported:
            raise ValueError(f"{flag} is not available in strategy '{spec.name}': "
                             f"{spec.unsupported[dest]}")
        flags += [flag, *(value if isinstance(value, list) else [str(value)])]
    return flags


def build_train_cmd(strategy: str, config: str, *, model: str | None = None,
                    epochs: int | None = None, trace: str = "simple",
                    precision: str | None = None, layers: list[str] | None = None,
                    fn: list[str] | None = None, n_gpus: int = 2, nnodes: int = 1,
                    node_rank: int = 0, master_addr: str = "localhost",
                    master_port: int = 29500, monitor: bool = False, xray: bool = False,
                    seed: int | None = None, data_root: str | None = None,
                    machine: str | None = None,
                    overrides: list[str] | None = None, batch_size: int | None = None,
                    resume: str | None = None, inspect: list[str] | None = None,
                    launcher: str = "local", env: Mapping[str, str] | None = None,
                    micro_batches: int | None = None) -> list[str]:
    """Build the exact command for a training strategy.

    ``strategy`` is a canonical name or an alias of the strategy registry. Plain-process
    strategies run their script directly; the distributed ones run under torchrun. A flag the
    strategy cannot honour (``StrategySpec.unsupported``) is not forwarded, except
    ``batch_size`` / ``inspect`` / ``monitor`` / ``xray``, whose absence would change what the
    user asked for: those raise ``ValueError``.

    ``launcher="slurm"`` (torchrun strategies, inside a Slurm job) replaces the manual
    ``--nnodes/--node_rank/--master_*`` by the ``c10d`` rendezvous of :mod:`src.slurm`: the same
    command on every node. ``env`` is the environment it reads (default ``os.environ``).
    """
    spec = get_strategy(strategy)            # ValueError (with the available ones) if unknown
    if launcher not in LAUNCHERS:
        raise ValueError(f"--launcher {launcher} is not valid (one of {', '.join(LAUNCHERS)})")
    if launcher == "slurm" and not spec.torchrun:
        raise ValueError(f"--launcher slurm needs a torchrun strategy; '{spec.name}' runs as a "
                         "plain process (use --launcher local)")
    if trace not in spec.trace_choices:
        raise ValueError(f"--trace {trace} is not available in strategy '{spec.name}' "
                         f"(one of {', '.join(spec.trace_choices)})")

    common = []
    if model:
        common += ["--model", model]
    if epochs:
        common += ["--epochs", str(epochs)]
    if seed is not None:
        common += ["--seed", str(seed)]
    if data_root:
        common += ["--data-root", data_root]
    common += _config_flags(machine, overrides)
    common += ["--trace", trace]                      # every script accepts --trace
    for flag, on in (("monitor", monitor), ("xray", xray)):
        if on and flag in spec.unsupported:
            raise ValueError(f"--{flag} is not available in strategy '{spec.name}': "
                             f"{spec.unsupported[flag]}")
    if monitor:
        common += ["--monitor"]                       # every script accepts --monitor
    if xray:
        common += ["--xray"]                          # ... and --xray
    if precision and precision != "fp32" and "precision" not in spec.unsupported:
        common += ["--precision", precision]          # fp32 is the implicit default
    if layers:
        common += ["--layers", *layers]
    if fn:
        common += ["--fn", *fn]
    common += _strategy_flags(spec, batch_size=batch_size, resume=resume, inspect=inspect)
    if micro_batches is not None:
        if spec.name != _PIPELINE:
            raise ValueError(f"--micro-batches only applies to strategy '{_PIPELINE}', "
                             f"not '{spec.name}'")
        common += ["--micro-batches", str(micro_batches)]

    # Plain process, or torchrun: one process per GPU (ddp) / one per node (heterogeneous).
    if launcher == "slurm":
        prefix = slurm_torchrun(spec.nproc or n_gpus, os.environ if env is None else env,
                                master_port)
    elif spec.torchrun:
        prefix = _torchrun(spec.nproc or n_gpus, nnodes, node_rank, master_addr, master_port)
    else:
        prefix = [sys.executable]
    return prefix + [spec.script, "--config", config] + common


def build_benchmark_cmd(models: list[str] | None, batch_sizes: list[int] | None,
                          epochs: int, trace_modes: list[str] | None,
                          config: str | None = None, dataset_path: str | None = None,
                          precision: str = "fp32", compare_precision: bool = False,
                          convergence_study: bool = False, study_steps: int = 60,
                          nfs_factor: float = 1.0, device: int = 0,
                          train_size: int | None = None,
                          val_size: int | None = None, machine: str | None = None,
                          overrides: list[str] | None = None) -> list[str]:
    """Build the benchmark.py command (the GPU benchmark / measurement)."""
    cmd = [sys.executable, "scripts/benchmark.py", "--epochs", str(epochs)]
    if config:
        cmd += ["--config", config]
    if models:
        cmd += ["--model", *models]
    if batch_sizes:
        cmd += ["--batch-sizes", *[str(b) for b in batch_sizes]]
    if trace_modes:
        cmd += ["--trace-modes", *trace_modes]
    if dataset_path:
        cmd += ["--dataset-path", dataset_path]
    if train_size is not None:
        cmd += ["--train-size", str(train_size)]
    if val_size is not None:
        cmd += ["--val-size", str(val_size)]
    if precision and precision != "fp32":
        cmd += ["--precision", precision]
    if compare_precision:
        cmd += ["--compare-precision"]
    if convergence_study:
        cmd += ["--convergence-study", "--study-steps", str(study_steps)]
    if not math.isclose(nfs_factor, 1.0):
        cmd += ["--nfs-factor", str(nfs_factor)]
    if device:
        cmd += ["--device", str(device)]
    return cmd + _config_flags(machine, overrides)


def build_eval_cmd(checkpoint: str | list[str], config: str, *, model: str | None = None,
                   split: str = "test", output: str | None = None,
                   metadata: str | None = None, batch_size: int | None = None,
                   max_batches: int | None = None,
                   save_predictions: str | None = None,
                   save_predictions_auto: bool = False,
                   data_root: str | None = None, machine: str | None = None,
                   overrides: list[str] | None = None, tta: int = 1,
                   ffn_widths: list[str] | None = None) -> list[str]:
    """Build the eval.py command (held-out evaluation). Several checkpoints = an ensemble
    (eval.py averages their probabilities); ``tta`` > 1 averages flips/rotations too."""
    checkpoints = [checkpoint] if isinstance(checkpoint, str) else list(checkpoint)
    cmd = [sys.executable, "scripts/eval.py"]
    for ckpt in checkpoints:
        cmd += ["--checkpoint", ckpt]
    cmd += ["--config", config, "--split", split]
    if model:
        cmd += ["--model", model]
    if output:
        cmd += ["--output", output]
    if metadata:
        cmd += ["--metadata", metadata]
    if data_root:
        cmd += ["--data-root", data_root]
    if batch_size:
        cmd += ["--batch-size", str(batch_size)]
    if max_batches:
        cmd += ["--max-batches", str(max_batches)]
    if save_predictions:
        cmd += ["--save-predictions", save_predictions]
    elif save_predictions_auto:
        cmd += ["--save-predictions"]       # no path: eval.py picks the run's log folder
    if tta and tta > 1:
        cmd += ["--tta", str(tta)]
    for w in ffn_widths or []:
        cmd += ["--ffn-width", w]
    return cmd + _config_flags(machine, overrides)


def _abspath(path: str) -> str:
    """Paths given by the user are relative to WHERE they ran paravit, not to the repo root
    the scripts run from (``_run`` uses ``cwd=ROOT``)."""
    return str(Path(path).expanduser().resolve())


def build_predict_cmd(checkpoint: str | list[str], config: str, inputs: list[str], *,
                      model: str | None = None, out: str | None = None,
                      batch_size: int | None = None, device: str | None = None,
                      machine: str | None = None,
                      overrides: list[str] | None = None) -> list[str]:
    """Build the predict.py command (classify loose images or folders). Several checkpoints =
    an ensemble (predict.py averages their probabilities)."""
    checkpoints = [checkpoint] if isinstance(checkpoint, str) else list(checkpoint)
    cmd = [sys.executable, "scripts/predict.py"]
    for ckpt in checkpoints:
        cmd += ["--checkpoint", _abspath(ckpt)]
    cmd += ["--config", _abspath(config)]
    if model:
        cmd += ["--model", model]
    if out:
        cmd += ["--out", _abspath(out)]
    if batch_size:
        cmd += ["--batch-size", str(batch_size)]
    if device:
        cmd += ["--device", device]
    return cmd + _config_flags(machine, overrides) + [_abspath(i) for i in inputs]


def build_compare_cmd(a: list[str], b: list[str], *, label_a: str = "A", label_b: str = "B",
                      group: str | None = None, n_boot: int = 2000, seed: int = 0,
                      markdown: bool = False) -> list[str]:
    """Build the compare_predictions.py command (paired comparison of two groups of runs)."""
    cmd = [sys.executable, "scripts/compare_predictions.py", "--a", *a, "--b", *b,
           "--label-a", label_a, "--label-b", label_b,
           "--n-boot", str(n_boot), "--seed", str(seed)]
    if group:
        cmd += ["--group", group]
    if markdown:
        cmd += ["--markdown"]
    return cmd


def build_select_ensemble_cmd(runs: list[str], *, val_name: str = "val_preds.npz",
                              test_name: str = "test_preds.npz", groups: list[str] | None = None,
                              method: str = "per-group", max_size: int = 8,
                              reference: list[str] | None = None, n_boot: int = 2000,
                              seed: int = 0, markdown: bool = False) -> list[str]:
    """Build the select_ensemble.py command (ensemble chosen on val, evaluated once on test)."""
    cmd = [sys.executable, "scripts/select_ensemble.py", "--runs", *runs,
           "--val-name", val_name, "--test-name", test_name, "--method", method,
           "--max-size", str(max_size), "--n-boot", str(n_boot), "--seed", str(seed)]
    for g in groups or []:
        cmd += ["--group", g]
    if reference:
        cmd += ["--reference", *reference]
    if markdown:
        cmd += ["--markdown"]
    return cmd


# ── Runner ─────────────────────────────────────────────────────────────────────

def _run(cmd: list[str], dry_run: bool, env: Mapping[str, str] | None = None) -> None:
    """Run ``cmd`` (``env``: extra variables, shown as a prefix in the printed command)."""
    pretty = " ".join([f"{k}={v}" for k, v in (env or {}).items()] + cmd)
    console.print(Panel(pretty, title="command", border_style="cyan", expand=False))
    if dry_run:
        console.print("[yellow]--dry-run: not executed.[/]")
        return
    full_env = {**os.environ, **env} if env else None
    raise SystemExit(subprocess.run(cmd, cwd=str(ROOT), env=full_env).returncode)


def resolve_dataset_n(dataset: str, dataset_size: int | None = None) -> int:
    """Map a dataset choice to a train-image count. ``full``/``subset`` are the
    project's two canonical sizes; an explicit ``dataset_size`` overrides them."""
    from src.performance_model import N_FULL_TRAIN, N_SUBSET_TRAIN
    if dataset_size:
        return int(dataset_size)
    return N_FULL_TRAIN if str(dataset).lower().startswith("full") else N_SUBSET_TRAIN


def _parse_gpus(text: str | None) -> tuple[int, ...]:
    """``--gpus 0,1`` as GPU indices (nvidia-smi order)."""
    try:
        return tuple(int(g) for g in _csv(text) or ())
    except ValueError:
        raise typer.BadParameter("--gpus must be comma-separated integers") from None


def _csv(s: str | None) -> list[str] | None:
    """Parse a comma-separated option (e.g. ``32,64`` or ``plot,confusion``)."""
    if not s:
        return None
    return [x.strip() for x in s.split(",") if x.strip()]


def _fmt_secs(s: float) -> str:
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.1f} h"


# ── Commands ─────────────────────────────────────────────────────────────────

@app.command()
def train(
    strategy: str = typer.Option("single", help=f"One of {', '.join(STRATEGIES)} (aliases such as model-parallel also work)."),
    config: str = typer.Option(_DEFAULT_CONFIG, help="YAML config (paths, model, batch…)."),
    model: Optional[str] = typer.Option(None, help="Override the model (any timm ID)."),
    epochs: Optional[int] = typer.Option(None, help="Override the number of epochs."),
    seed: Optional[int] = typer.Option(None, help="Override training.seed (repetitions)."),
    data_root: Optional[str] = typer.Option(None, help="Override data.root (dataset location)."),
    trace: str = typer.Option("simple", help="off | simple | deep."),
    precision: Optional[str] = typer.Option(None, help="fp32 | tf32 | amp | bf16 (not heterogeneous: its loop is fp32)."),
    layers: Optional[str] = typer.Option(None, help="Comma-separated: plot,confusion,batch-monitor,hooks."),
    fn: Optional[str] = typer.Option(None, help="Comma-separated: timing,energy."),
    n_gpus: int = typer.Option(2, help="GPUs per node (ddp)."),
    nnodes: int = typer.Option(1, help="Number of nodes (multi-node ddp / heterogeneous)."),
    node_rank: int = typer.Option(0, help="This node's rank (multi-node)."),
    master_addr: str = typer.Option("localhost", help="Rendez-vous host (multi-node)."),
    master_port: int = typer.Option(29500, help="Rendez-vous port (multi-node)."),
    monitor: bool = typer.Option(False, "--monitor",
                                 help="Per-sample predictions, embeddings, Grad-CAM and "
                                      "layer stats every epoch (see the web Inspector)."),
    xray: bool = typer.Option(False, "--xray",
                              help="X-ray: one sample block by block and one training step "
                                   "module by module (implies --monitor; see docs/inspeccion.md)."),
    batch_size: Optional[int] = typer.Option(None, help="Override training.batch_size (per GPU in ddp)."),
    resume: Optional[str] = typer.Option(None, help="Checkpoint (.pt or run folder) to resume from."),
    inspect: Optional[str] = typer.Option(None, help="Comma-separated: model-summary,grad-monitor,"
                                                     "batch-table,anomalies (not model-parallel)."),
    micro_batches: Optional[int] = typer.Option(None, "--micro-batches",
                                                help="Micro-batches per batch (strategy pipeline; "
                                                     "default 4)."),
    launcher: str = typer.Option("local", help="local | slurm. slurm (inside a Slurm job, torchrun "
                                 "strategies): c10d rendezvous at the first node, the same "
                                 "command on every node; --nnodes/--node-rank/--master-addr "
                                 "are then ignored (--master-port is the rendezvous port)."),
    machine: Optional[str] = typer.Option(None, "--machine", help=_MACHINE_HELP),
    set_: Optional[List[str]] = typer.Option(None, "--set", help=_SET_HELP),
    dry_run: bool = typer.Option(False, "--dry-run", help=_DRY_RUN_HELP),
    detach: bool = typer.Option(False, "--detach", help="Run in the background as a job "
                                "(see `paravit jobs`); it survives closing the terminal."),
    queue: bool = typer.Option(False, "--queue", help="Add it to the queue instead of launching: "
                               "a worker starts it when no job is running (see `paravit jobs queue`)."),
    sweep: Optional[str] = typer.Option(None, "--sweep", metavar="KEY=V1,V2,...", help="With --queue: the same "
                                        "training once per value, e.g. --sweep training.lr=0.0001,0.0003 or "
                                        "--sweep seed=1,2,3 (see `paravit jobs sweeps`)."),
    gpus: Optional[str] = typer.Option(None, "--gpus", help="Comma-separated GPU indices (nvidia-smi order) "
                                       "to use: sets CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER."),
) -> None:
    """Launch a training run with the chosen distribution strategy."""
    if sweep and not queue:
        raise typer.BadParameter("--sweep needs --queue: its trainings run one after another")
    if detach or queue:
        _detach_train(locals())
        return
    try:
        spec = get_strategy(strategy)
        if precision and precision != "fp32" and "precision" in spec.unsupported:
            console.print(f"[yellow]--precision {precision} ignored in '{spec.name}': "
                          f"{spec.unsupported['precision']}.[/]")
        cmd = build_train_cmd(strategy, config, model=model, epochs=epochs, trace=trace,
                              precision=precision, layers=_csv(layers), fn=_csv(fn),
                              n_gpus=n_gpus, nnodes=nnodes, node_rank=node_rank,
                              master_addr=master_addr, master_port=master_port,
                              monitor=monitor, xray=xray, seed=seed, data_root=data_root,
                              machine=machine, overrides=set_, batch_size=batch_size, resume=resume,
                              inspect=_csv(inspect), launcher=launcher,
                              micro_batches=micro_batches)
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    ids = _parse_gpus(gpus)
    problems = check_gpus(strategy, n_gpus, ids)
    if problems:
        raise typer.BadParameter("; ".join(problems))
    pinned = gpu_env(ids)
    if pinned:
        _run(cmd, dry_run, env=pinned)
    else:
        _run(cmd, dry_run)


# Options that only make sense for a foreground, hand-built command: a detached job is described
# by a JobSpec (src/jobs/spec.py), which does not carry them.
_NOT_DETACHABLE = {"data_root": None, "resume": None, "launcher": "local", "nnodes": 1,
                   "node_rank": 0, "master_addr": "localhost", "master_port": 29500}


def _detach_train(opts: Mapping) -> None:
    """``train --detach``: validate, start the job in its own session and say how to follow it."""
    from src.jobs import job_queue, runner
    from src.jobs.spec import JobSpec
    if opts["queue"] and opts["detach"]:
        raise typer.BadParameter("--queue and --detach are alternatives: the queue detaches each job")
    used = [k for k, default in _NOT_DETACHABLE.items() if opts[k] != default]
    if used:
        raise typer.BadParameter(f"{'--queue' if opts['queue'] else '--detach'} does not support --" + ", --".join(
            k.replace("_", "-") for k in used))
    gpu_ids = _parse_gpus(opts["gpus"])
    strat = get_strategy(opts["strategy"]) if opts["strategy"] in available_strategies() else None
    if strat and opts["precision"] not in (None, "fp32") and "precision" in strat.unsupported:
        console.print(f"[yellow]--precision {opts['precision']} ignored in '{strat.name}': "
                      f"{strat.unsupported['precision']}.[/]")
    spec = JobSpec(
        strategy=opts["strategy"], config=opts["config"], model=opts["model"],
        epochs=opts["epochs"], seed=opts["seed"], batch_size=opts["batch_size"],
        precision=opts["precision"], trace=opts["trace"], layers=tuple(_csv(opts["layers"]) or ()),
        fn=tuple(_csv(opts["fn"]) or ()), monitor=opts["monitor"], xray=opts["xray"],
        inspect=tuple(_csv(opts["inspect"]) or ()), n_gpus=opts["n_gpus"],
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
app.add_typer(jobs_app, name="jobs")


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


@app.command(name="estimate")
# Sonar python:S107 (too many parameters) is suppressed below: each parameter is one CLI option.
def predict(
    model: str = typer.Option("vit_base_patch16_224", help="Model (timm ID)."),  # NOSONAR
    gpu: str = typer.Option("Tesla T4", help="GPU name, e.g. 'Tesla V100', 'RTX 3060 Ti'."),
    strategy: str = typer.Option("single", help=" | ".join(STRATEGIES) + "."),
    n_gpus: int = typer.Option(1, help="Number of GPUs."),
    batch: int = typer.Option(96, help="Global batch size."),
    precision: str = typer.Option("fp32", help="fp32 | amp | tf32 | bf16."),
    dataset: str = typer.Option("subset", help="Dataset size: full (237,871) | subset (5,000)."),
    dataset_size: Optional[int] = typer.Option(None, help="Custom train-image count (overrides --dataset)."),
    epochs: int = typer.Option(15, help="Number of epochs."),
    disk: str = typer.Option("ssd", help="ssd | nvme | hdd | nfs | ram (dataset held in memory: no disk floor)."),
    in_chans: int = typer.Option(3, help="Input channels (≠3 profiles the model instead of using its table entry)."),
    num_classes: int = typer.Option(19, help="Output classes (negligible effect on cost; head only)."),
    img_size: int = typer.Option(224, help="Input resolution (≠224 profiles the model instead of using its table entry)."),
    zero1: bool = typer.Option(False, "--zero1", help="ZeRO-1 (distributed.zero_optimizer): Adam's state split among the GPUs; memory only. Needs --strategy ddp."),
) -> None:
    """Analytic estimate of time, memory, cost and quality for a config — no GPU, just formulas.

    Models outside the curated table are profiled automatically (params and FLOPs
    measured with torch's FLOP counter on the meta device; no weights, no GPU)."""
    n = resolve_dataset_n(dataset, dataset_size)
    _show_prediction(model, gpu, strategy, n_gpus, batch, precision, n, epochs, disk,
                     in_chans=in_chans, num_classes=num_classes, img_size=img_size, zero1=zero1)


def _show_prediction(model: str, gpu: str, strategy: str, n_gpus: int, batch: int,
                     precision: str, dataset_size: int, epochs: int, disk: str,
                     in_chans: int = 3, num_classes: int = 19, img_size: int = 224,
                     zero1: bool = False) -> None:
    """Render the analytic prediction in full: a headline, the time and memory
    formulas with the values plugged in, expected quality, scaling and cloud cost.
    Shared by `predict` and `menu`."""
    from src.model_profile import resolve_model_spec
    from src.performance_model import (
        predict as _predict, predict_quality, gpu_spec,
        estimate_rio, SYNC_FORMULA, NOT_MODELLED,
        CUDA_OVERHEAD_GB, eval_power_fraction, vram_terms)
    nfs = disk == "nfs"
    try:
        strat = get_strategy(strategy).name
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    if zero1 and strat != "ddp":
        raise typer.BadParameter("--zero1 only applies to --strategy ddp.")
    if strat in NOT_MODELLED:
        console.print(f"[yellow]{NOT_MODELLED[strat]}[/]")
        return
    ms, gs = resolve_model_spec(model, in_chans, num_classes, img_size), gpu_spec(gpu)
    if ms is None:
        console.print(f"[red]Unknown model '{model}': not in the table and timm cannot build it.[/]")
        return
    if gs is None:
        console.print(f"[red]Unknown GPU '{gpu}': not in the table (see GPU_TABLE in "
                      "src/performance_model.py); a similar card is never assumed.[/]")
        return
    p = _predict(strat, model, gpu, n_gpus=n_gpus, dataset_size=dataset_size,
                 batch=batch, precision=precision, epochs=epochs, disk_type=disk, nfs=nfs,
                 model=ms, zero1=zero1)
    if p is None:
        console.print("[red]Unknown model or GPU spec.[/]")
        return
    q = predict_quality(model, dataset_size=dataset_size, epochs=epochs,
                        calibrated=ms.calibrated)

    # ── Headline ────────────────────────────────────────────────────────────────
    fit = "[green]fits[/]" if p.fits_in_memory else "[red]OOM[/]"
    sp = f" · {p.speedup:.2f}× ({p.efficiency*100:.0f}% eff)" if strat != "single" else ""
    console.print(Panel(
        f"[bold]{model}[/] · {gpu} · {strategy} ×{n_gpus} · {precision} · "
        f"{dataset_size:,} imgs/epoch\n"
        f"[bold]{_fmt_secs(p.time_per_epoch_total_s)}[/]/epoch "
        f"({_fmt_secs(p.time_per_epoch_train_s)} train + "
        f"{_fmt_secs(p.time_per_epoch_eval_s)} val){sp}  ·  "
        f"{p.vram_per_gpu_gb:.1f} GB/GPU {fit}  ·  "
        f"total [bold]{_fmt_secs(p.time_total_s)}[/] for {epochs} ep  ·  "
        f"~{p.energy_per_epoch_wh:.1f} Wh/epoch ([bold]{p.energy_total_wh:.0f} Wh[/] total)  ·  "
        f"bottleneck [bold]{p.bottleneck}[/]",
        title="Prediction", border_style="cyan", expand=False))

    # ── Time / epoch: the master formula with the values plugged in ──────────────
    tt = Table(title="Train time / epoch = max(compute, I/O) + sync", border_style="cyan")
    tt.add_column("Term", style="bold"); tt.add_column("Value", justify="right")
    tt.add_column("Formula", style="dim")
    tt.add_row("Compute", f"{p.t_compute_s:.0f} s", "N / (r_c(precision) · n_gpus)")
    tt.add_row("Data I/O", f"{p.t_io_s:.0f} s", "N / r_io  (fixed, shared disk)")
    tt.add_row("Grad sync", f"{p.t_sync_s:.1f} s", SYNC_FORMULA.get(strat, ""))
    tt.add_row("Time/epoch", _fmt_secs(p.time_per_epoch_train_s),
               f"max({p.t_compute_s:.0f}, {p.t_io_s:.0f}) + {p.t_sync_s:.1f} → "
               f"[bold]{p.bottleneck}[/]-bound")
    console.print(tt)

    # ── VRAM: the memory formula with the values plugged in ──────────────────────
    if ms and gs:
        amp = precision in ("amp", "bf16")
        vt = vram_terms(ms, p.batch_per_gpu, precision, p.optimizer_shards)
        mt = Table(title="VRAM / GPU = weights+grad+optimizer + activations + overhead",
                   border_style="cyan")
        mt.add_column("Term", style="bold"); mt.add_column("Value", justify="right")
        mt.add_column("Formula", style="dim")
        mt.add_row("Weights+grad+Adam", f"{vt.weights_opt_gb:.2f} GB",
                   f"16 B × {ms.params_m:.0f}M" + (" + fp16 copy" if vt.fp16_copy else "")
                   + (f" − (1 − 1/{p.optimizer_shards}) × 8 B × {ms.params_m:.0f}M (ZeRO-1)"
                      if p.optimizer_shards > 1 else ""))
        if vt.source == "rule":
            mt.add_row("Activations", f"{vt.act_gb:.2f} GB",
                       f"{p.batch_per_gpu} × {ms.act_gb_per_img:.3f} GB/img" + (" × 0.6" if amp else "")
                       + ("" if ms.calibrated else " (estimated by rule)"))
            mt.add_row("CUDA overhead", f"{CUDA_OVERHEAD_GB:.2f} GB", "context + cudnn")
        else:
            label = "saved bytes under autocast" if vt.source == "autocast" else "saved bytes"
            mt.add_row("Activations", f"{vt.act_gb:.2f} GB",
                       f"{p.batch_per_gpu} × {vt.k:.2f} × {vt.saved_gb:.3f} GB/img ({label})")
            mt.add_row("CUDA overhead", "—", "none: fitted on the allocator peak")
        mt.add_row("Total", f"{p.vram_per_gpu_gb:.1f} GB",
                   f"vs {gs.vram_gb:.0f} GB → {'fits' if p.fits_in_memory else 'OOM'} · "
                   f"max batch {p.recommended_batch}")
        console.print(mt)

    # ── Energy: power × time, with calibrated effective power ──────────────────────
    _n_work = round(p.power_total_w / p.avg_power_w) if p.avg_power_w else n_gpus
    _p_src = "measured calibration" if p.power_calibrated else "TDP fallback (not measured)"
    et = Table(title="Energy / epoch = power × time", border_style="cyan")
    et.add_column("Term", style="bold"); et.add_column("Value", justify="right")
    et.add_column("Formula", style="dim")
    et.add_row("Power / GPU", f"{p.avg_power_w:.0f} W", _p_src)
    et.add_row("Total power", f"{p.power_total_w:.0f} W",
               f"{p.avg_power_w:.0f} W × {_n_work} working GPU(s)")
    et.add_row("Energy train", f"{p.energy_train_wh:.2f} Wh",
               f"{p.power_total_w:.0f} W × {p.time_per_epoch_train_s:.0f} s / 3600")
    et.add_row("Energy eval", f"{p.energy_eval_wh:.2f} Wh",
               f"{eval_power_fraction(gs):g} × {p.power_total_w:.0f} W × {p.time_per_epoch_eval_s:.0f} s / 3600")
    et.add_row("Energy/epoch", f"{p.energy_per_epoch_wh:.2f} Wh", "train + eval")
    et.add_row(f"Energy total ({epochs} ep)", f"{p.energy_total_wh:.1f} Wh", "energy/epoch × epochs")
    console.print(et)

    # ── Expected quality ─────────────────────────────────────────────────────────
    if q is not None:
        qt = Table(title="Expected quality (empirical prior — not a measurement)",
                   border_style="cyan", show_header=False)
        qt.add_column("k", style="bold"); qt.add_column("v")
        qt.add_row("Expected Val F1", f"{q.expected_best_f1:.3f} ± {q.band:.3f}")
        qt.add_row("Best epoch ≈", str(q.best_epoch))
        qt.add_row("Early stop ≈", str(q.early_stop_epoch))
        qt.add_row("Confidence", str(q.confidence)
                   + ("" if ms.calibrated else " (architecture outside the curated table)"))
        console.print(qt)

    # ── Scaling 1→8 GPUs (data-parallel) ─────────────────────────────────────────
    if strat in ("ddp", "heterogeneous"):
        sct = Table(title="Scaling (predicted)", border_style="cyan")
        sct.add_column("GPUs", justify="right"); sct.add_column("Speedup", justify="right")
        sct.add_column("Efficiency", justify="right"); sct.add_column("Time/epoch", justify="right")
        for ng in (1, 2, 4, 8):
            pn = _predict(strat, model, gpu, n_gpus=ng, dataset_size=dataset_size, batch=batch,
                          precision=precision, epochs=1, disk_type=disk, nfs=nfs, model=ms,
                          zero1=zero1 and strat == "ddp")
            if pn:
                sct.add_row(str(ng), f"{pn.speedup:.2f}×", f"{pn.efficiency*100:.0f}%",
                            _fmt_secs(pn.time_per_epoch_train_s))
        console.print(sct)

    # ── Cloud cost ───────────────────────────────────────────────────────────────
    try:
        from src.cloud_cost import estimate_costs
        total_h = p.time_total_train_s / 3600 * (n_gpus if strat in ("ddp", "heterogeneous") else 1)
        rows = [r for r in estimate_costs(total_h, gpu) if r["usd_per_hour"] > 0][:5]
        if rows:
            ct = Table(title=f"Cloud cost · {total_h:.1f} GPU-hours", border_style="cyan")
            ct.add_column("Provider"); ct.add_column("GPU")
            ct.add_column("$/h", justify="right"); ct.add_column("Cost", justify="right")
            for r in rows:
                ct.add_row(r["provider"], r["gpu"], f"${r['usd_per_hour']:.2f}", f"${r['cost_usd']:.2f}")
            console.print(ct)
    except Exception:
        pass

    # ── Assumptions behind the formulas ──────────────────────────────────────────
    if ms and gs:
        rio = estimate_rio(disk, nfs)
        console.print(
            f"[dim]Assumptions: r_c ≈ {p.train_ips_per_gpu:.0f} img/s/GPU at {precision} "
            f"({_throughput_source(p.throughput_model, gs, precision)}) · "
            + ("dataset in memory, no disk floor" if math.isinf(rio)
               else f"r_io ≈ {rio:.0f} img/s ({disk}{'+NFS' if nfs else ''})")
            + f" · {ms.params_m:.0f}M params. "
            f"Calibrate with a measured throughput in the Benchmark CLI.[/]")
    if p.calibrated:
        console.print("[green]Calibrated with a measured throughput.[/]")
    for note in p.notes:
        console.print(f"[yellow]•[/] {note}")


def _throughput_source(model: str, gpu, precision: str) -> str:
    """One line on where the predicted throughput comes from (see performance_model)."""
    from src.performance_model import (MFU, THROUGHPUT_MEASURED, THROUGHPUT_THREE_TERM,
                                       precision_factor)
    if model == THROUGHPUT_THREE_TERM:
        return "compute + memory traffic + fixed cost per step"
    if model == THROUGHPUT_MEASURED:
        return "measured"
    return f"FLOPs only, MFU {MFU} × precision {precision_factor(gpu, precision):.2f}"


@app.command(name="benchmark")
def benchmark(
    model: Optional[str] = typer.Option(None, help="Comma-separated model(s), e.g. vit_base_patch16_224,resnet50."),
    batch_sizes: Optional[str] = typer.Option(None, help="Comma-separated batch sizes, e.g. 32,64."),
    epochs: int = typer.Option(30, help="Epochs for the time estimate."),
    trace_modes: Optional[str] = typer.Option(None, help="Comma-separated: off,simple,deep."),
    config: Optional[str] = typer.Option(None, help="YAML config (for dataset sizes/paths)."),
    dataset_path: Optional[str] = typer.Option(None, help="Dataset path to measure real I/O."),
    precision: str = typer.Option("fp32", help="Benchmark precision (Tensor-core switch)."),
    compare_precision: bool = typer.Option(False, "--compare-precision", help="FP32 vs Tensor."),
    convergence_study: bool = typer.Option(False, "--convergence-study", help="Real mini-training."),
    study_steps: int = typer.Option(60, help="Mini-training steps."),
    nfs_factor: float = typer.Option(1.0, help="NFS latency factor (Verode ≈ 1.3)."),
    device: int = typer.Option(0, help="CUDA device index."),
    train_size: Optional[int] = typer.Option(None, help="Train images (default: the config's dataset)."),
    val_size: Optional[int] = typer.Option(None, help="Val images (default: the config's dataset)."),
    machine: Optional[str] = typer.Option(None, "--machine", help=_MACHINE_HELP),
    set_: Optional[List[str]] = typer.Option(None, "--set", help=_SET_HELP),
    dry_run: bool = typer.Option(False, "--dry-run", help=_DRY_RUN_HELP),
) -> None:
    """Empirical benchmark on this machine — measures real throughput, memory and scaling."""
    _bs = [int(x) for x in (_csv(batch_sizes) or [])] or None
    cmd = build_benchmark_cmd(_csv(model), _bs, epochs, _csv(trace_modes), config=config,
                                dataset_path=dataset_path, precision=precision,
                                compare_precision=compare_precision,
                                convergence_study=convergence_study, study_steps=study_steps,
                                nfs_factor=nfs_factor, device=device,
                                train_size=train_size, val_size=val_size,
                                machine=machine, overrides=set_)
    _run(cmd, dry_run)


@app.command()
def eval(
    checkpoint: List[str] = typer.Option(
        ..., help="Path to the .pt checkpoint. Repeat it to evaluate an ensemble "
                  "(the probabilities of the checkpoints are averaged)."),
    config: str = typer.Option(_DEFAULT_CONFIG, help="YAML config (paths, model)."),
    model: Optional[str] = typer.Option(None, help="Override the model."),
    split: str = typer.Option("test", help="test | val."),
    output: Optional[str] = typer.Option(None, help="CSV path for per-class results."),
    metadata: Optional[str] = typer.Option(None, help="Override metadata.parquet."),
    data_root: Optional[str] = typer.Option(None, help="Override data.root (dataset location)."),
    batch_size: Optional[int] = typer.Option(None, help="Batch size."),
    max_batches: Optional[int] = typer.Option(None, help="Stop after N batches (sanity)."),
    save_predictions: Optional[str] = typer.Option(
        None, "--save-predictions", help=".npz path for the per-sample predictions."),
    save_predictions_auto: bool = typer.Option(
        False, "--save-predictions-auto",
        help="Save the predictions as test_preds_<ts>.npz in the run's log folder "
             "(the web Inspector reads them)."),
    tta: int = typer.Option(1, "--tta", help="Test-time augmentation: 1 (off), 2, 4 or 8 "
                            "flips/90° rotations averaged. Only for images without orientation."),
    ffn_width: Optional[List[str]] = typer.Option(
        None, "--ffn-width", help="Elastic model (matvit_*) only: FFN width to evaluate at "
                                  "(0.125, 0.25, 0.5, 1.0 or 'all'); repeat for several. Pair it "
                                  "with --threshold-from val in eval.py."),
    machine: Optional[str] = typer.Option(None, "--machine", help=_MACHINE_HELP),
    set_: Optional[List[str]] = typer.Option(None, "--set", help=_SET_HELP),
    dry_run: bool = typer.Option(False, "--dry-run", help=_DRY_RUN_HELP),
) -> None:
    """Evaluate a checkpoint (or an ensemble of several) on the held-out test (or val) split."""
    cmd = build_eval_cmd(checkpoint, config, model=model, split=split, output=output,
                         metadata=metadata, batch_size=batch_size, max_batches=max_batches,
                         data_root=data_root, save_predictions=save_predictions,
                         save_predictions_auto=save_predictions_auto,
                         machine=machine, overrides=set_, tta=tta)
    _run(cmd, dry_run)


@app.command("predict")
def predict_images(
    inputs: List[str] = typer.Argument(..., help="Image files or folders (recursive)."),
    checkpoint: List[str] = typer.Option(
        ..., help="Path to the .pt checkpoint or run folder. Repeat it for an ensemble "
                  "(the probabilities of the checkpoints are averaged)."),
    config: str = typer.Option(_DEFAULT_CONFIG, help="YAML config (dataset, model)."),
    model: Optional[str] = typer.Option(None, help="Override the model (default: the checkpoint's)."),
    out: Optional[str] = typer.Option(None, help="CSV path with the probability of every class."),
    batch_size: Optional[int] = typer.Option(None, help="Images per batch."),
    device: Optional[str] = typer.Option(None, help="cpu | cuda (default: cuda if available)."),
    machine: Optional[str] = typer.Option(None, "--machine", help=_MACHINE_HELP),
    set_: Optional[List[str]] = typer.Option(None, "--set", help=_SET_HELP),
    dry_run: bool = typer.Option(False, "--dry-run", help=_DRY_RUN_HELP),
) -> None:
    """Classify loose images (or folders of them) with a trained checkpoint, outside training.
    Uses the dataset's own evaluation transform; several checkpoints form an ensemble."""
    if device is not None and device not in ("cpu", "cuda"):
        raise typer.BadParameter("must be cpu or cuda", param_hint="--device")
    cmd = build_predict_cmd(checkpoint, config, inputs, model=model, out=out,
                            batch_size=batch_size, device=device,
                            machine=machine, overrides=set_)
    _run(cmd, dry_run)


@app.command("compare-preds")
def compare_preds(
    a: List[str] = typer.Option(..., "--a", help="Predictions .npz of group A. Repeat it per run."),
    b: List[str] = typer.Option(..., "--b", help="Predictions .npz of group B (reference). Repeat it per run."),
    label_a: str = typer.Option("A", help="Name of group A in the tables."),
    label_b: str = typer.Option("B", help="Name of group B in the tables."),
    group: Optional[str] = typer.Option(None, help="Subgroup variable of the .npz (e.g. data_provider)."),
    n_boot: int = typer.Option(2000, help="Bootstrap resamples."),
    seed: int = typer.Option(0, help="Bootstrap seed."),
    markdown: bool = typer.Option(False, "--markdown", help="Markdown tables (decimal comma) for docs/."),
    dry_run: bool = typer.Option(False, "--dry-run", help=_DRY_RUN_HELP),
) -> None:
    """Compare two groups of runs (e.g. 3 seeds of a variant vs 3 of the base) from their saved
    test predictions: mean ± std, ensemble and paired bootstrap of the difference. No GPU."""
    cmd = build_compare_cmd(a, b, label_a=label_a, label_b=label_b, group=group,
                            n_boot=n_boot, seed=seed, markdown=markdown)
    _run(cmd, dry_run)


@app.command("select-ensemble")
def select_ensemble(
    runs: List[str] = typer.Option(..., "--runs", help="Run folder with val and test predictions. Repeat it per run."),
    val_name: str = typer.Option("val_preds.npz", help="Validation predictions file in each run folder."),
    test_name: str = typer.Option("test_preds.npz", help="Test predictions file in each run folder."),
    group: Optional[List[str]] = typer.Option(None, "--group", help="PATTERN=GROUP on run folder names (e.g. 'swin_t*=swin_t'). Repeat it; default: every run its own group."),
    method: str = typer.Option("per-group", help="greedy | per-group."),
    max_size: int = typer.Option(8, help="Greedy: maximum ensemble size."),
    reference: Optional[List[str]] = typer.Option(None, "--reference", help="Run folder of the reference ensemble. Repeat it."),
    n_boot: int = typer.Option(2000, help="Bootstrap resamples."),
    seed: int = typer.Option(0, help="Bootstrap seed."),
    markdown: bool = typer.Option(False, "--markdown", help="Markdown tables (decimal comma) for docs/."),
    dry_run: bool = typer.Option(False, "--dry-run", help=_DRY_RUN_HELP),
) -> None:
    """Choose an ensemble of runs on validation only and evaluate it once on test (optionally
    against a reference ensemble with the paired bootstrap). From saved predictions; no GPU."""
    if method not in ("greedy", "per-group"):
        raise typer.BadParameter("must be greedy or per-group", param_hint="--method")
    cmd = build_select_ensemble_cmd(runs, val_name=val_name, test_name=test_name, groups=group,
                                    method=method, max_size=max_size, reference=reference,
                                    n_boot=n_boot, seed=seed, markdown=markdown)
    _run(cmd, dry_run)


@app.command("arch")
def arch(
    model: str = typer.Option(..., "--model", help="timm model name, e.g. swin_tiny_patch4_window7_224."),
    img_size: Optional[int] = typer.Option(None, "--img-size", help="Input side (default: the model's own)."),
    out: Optional[Path] = typer.Option(None, "--out", help="Save the figure here (SVG)."),
    num_classes: int = typer.Option(1000, "--num-classes", help="Outputs of the head."),
) -> None:
    """Formal description of a network: the table by stage (output shapes measured with one CPU
    forward pass of a zero image) and, with --out, the figure of the paper of its family (ViT,
    Swin, ConvNeXt, ResNet, EfficientNet). Weights are not loaded; no GPU."""
    from src.models.arch_spec import spec_for_model
    from src.web.arch_figure import render_svg

    spec = spec_for_model(model, img_size, num_classes)
    table = Table(title=f"{spec['model']} - {spec['family']}, input {spec['img_size']} px, "
                        f"{spec['params'] / 1e6:.2f} M parameters")
    for col in ("Stage", "Operator", "Output shape", "Blocks", "Parameters"):
        table.add_column(col)
    for r in spec["table"]:
        table.add_row(str(r["stage"]), str(r["operator"]), r["shape"],
                      "" if r["blocks"] is None else str(r["blocks"]), f"{r['params']:,}")
    console.print(table)
    if spec["family"] == "other":
        console.print("[yellow]No formal diagram for this family: only the module table.[/]")
    if not spec.get("measured"):
        console.print("[yellow]The forward pass failed: output shapes are missing.[/]")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_svg(spec), encoding="utf-8")
        console.print(f"Figure saved to {out}")


@app.command()
def doctor(
    config: Optional[str] = typer.Option(
        None, help="YAML config to check too (its paths, with the machine profile applied)."),
    machine: Optional[str] = typer.Option(None, "--machine", help=_MACHINE_HELP),
    set_: Optional[List[str]] = typer.Option(None, "--set", help=_SET_HELP),
    require_gpu: bool = typer.Option(False, "--require-gpu", help="FAIL if no GPU is usable."),
) -> None:
    """Check that this machine is ready: Python, torch/CUDA, GPUs, AVX2, profile, paths, disk.
    Only reads the state (the GPU is not touched). Exit code 1 if any check FAILs."""
    import argparse

    from src import doctor as dr
    from src.machine import select_machine
    from src.training.config_overrides import prepare_config

    cfg = None
    if config:
        cfg = prepare_config(argparse.Namespace(config=config, machine=machine, set_=set_ or []),
                             common=False)
    selection = select_machine(machine, os.environ)
    label = f"{selection.profile.name} ({selection.reason})" if selection else None
    checks = dr.evaluate(dr.collect(cfg, config, label), require_gpu=require_gpu)
    colors = {dr.OK: "green", dr.WARN: "yellow", dr.FAIL: "red"}
    table = Table(title="paravit doctor")
    for col in ("Check", "Status", "Detail"):
        table.add_column(col)
    for c in checks:
        table.add_row(c.name, f"[{colors[c.status]}]{c.status}[/]", c.detail)
    console.print(table)
    raise typer.Exit(dr.exit_code(checks))


@app.command()
def dashboard(
    port: int = typer.Option(8501, help="Port for the Streamlit server."),
    dry_run: bool = typer.Option(False, "--dry-run", help=_DRY_RUN_HELP),
) -> None:
    """Open the read-only web dashboard (Overview · Live · Inspector · Run results ·
    Compare · Estimate/Benchmark · Dataset). Plan a config without running with `paravit estimate`."""
    cmd = [sys.executable, "-m", "streamlit", "run", "src/web/app.py", "--server.port", str(port)]
    _run(cmd, dry_run)


@app.command()
def download(
    kind: str = typer.Argument(..., help="model | dataset"),
    name: str = typer.Argument(..., help="timm network with its weights tag, or a MedMNIST dataset (medmnist_blood)."),
) -> None:
    """Download the weights of a timm network or a MedMNIST dataset: the same check of space and
    checksum as the Explore pages of the web."""
    from src.explore import fetch

    if kind not in fetch.KINDS:
        console.print(f"[red]Unknown kind: {kind} (use {' or '.join(fetch.KINDS)}).[/red]")
        raise typer.Exit(2)
    raise typer.Exit(fetch.main([kind, name]))


@app.command()
def sync(
    machine: Optional[str] = typer.Option(None, "--machine", help="Profile of the remote cluster "
                                          "(its `remote:` section lists the log folders), e.g. verode."),
    host: Optional[str] = typer.Option(None, "--host", help="user@host or an ~/.ssh/config alias "
                                       "(else $PARAVIT_SYNC_HOST). Never stored in the repo."),
    ssh_option: Optional[List[str]] = typer.Option(None, "--ssh-option", help="Extra ssh option, e.g. "
                                                   "'-o ControlPath=~/.ssh/cm-verode' (repeatable; "
                                                   "else $PARAVIT_SYNC_SSH_OPTS)."),
    since_hours: float = typer.Option(24.0, "--since-hours", help="Only files modified in the last N hours."),
    every: Optional[float] = typer.Option(None, "--every", help="Repeat every S seconds (Ctrl+C stops)."),
) -> None:
    """Copy the logs of a remote cluster into logs/<env>/ so the web shows its runs live.
    Reuses an SSH connection you opened (BatchMode: never asks a password, never opens one)."""
    from src.jobs import runner
    from src.machine import load_profile
    from src.remote import sync as rs

    name = machine or os.environ.get("PARAVIT_MACHINE")
    if not name:
        console.print("[red]Missing --machine (the profile of the remote cluster, e.g. verode).[/red]")
        raise typer.Exit(2)
    profile = load_profile(name)
    try:
        config = rs.remote_config(profile.remote)
        opts = rs.resolve_options(host, ssh_option, since_hours)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2)
    if every is not None and every <= 0:
        console.print("[red]--every must be greater than 0.[/red]")
        raise typer.Exit(2)
    env = profile.env or profile.name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", env):
        console.print(f"[red]Invalid env in the profile: {env!r}[/red]")
        raise typer.Exit(2)
    console.print(f"Syncing {profile.name} -> logs/{env}/ (state: {runner.JOBS_DIR / 'remote' / (profile.name + '.json')})")
    raise typer.Exit(rs.run_sync(profile.name, env, config, opts, every=every, echo=console.print))


@app.command()
def web(
    port: int = typer.Option(8600, help="Port of the web v2 server (always on 127.0.0.1)."),
    no_token: bool = typer.Option(False, "--no-token", help="Do not ask for the write token (any "
                                  "local user who can reach the port could launch jobs)."),
    read_only: bool = typer.Option(False, "--read-only", help="Do not let the web launch or stop "
                                   "trainings (the Launch page only shows the jobs)."),
) -> None:
    """Serve the web v2 (FastAPI + React, docs/web_v2.md): API on /api and the built frontend on /.
    The Streamlit dashboard (`paravit dashboard`) stays until the new one reaches parity."""
    from src.api import write_security
    from src.api.app import DIST, dist_ready, serve

    if not dist_ready():
        console.print(f"[yellow]The frontend is not built ({DIST} is missing). The API still "
                      "works; to build the UI:[/yellow]\n  cd frontend && pnpm install "
                      "--frozen-lockfile && pnpm build")
    token = None
    url = f"http://127.0.0.1:{port}"
    if not no_token and not read_only:
        token = write_security.new_token()
        where = write_security.write_token_file(token)
        url += f"/?token={token}"
        console.print(f"Write token saved in {where} (mode 0600). Open the web with this link so "
                      "this browser can launch and stop jobs:")
    console.print(f"ParaViT-Lab web v2 at {url}  (OpenAPI schema: /openapi.json)"
                  + ("  [read-only]" if read_only else ""))
    serve(port, read_only=read_only, token=token)


def _run_row(r) -> dict:
    """Summarise a RunInfo for the `runs` table: the best validation value of the run's main
    metric (QWK for PANDA, AUC for MedMNIST, F1 otherwise; from the epoch CSV) and the
    held-out test value of that metric (from the run's own test_<ts>.csv, if present)."""
    from src.web.run_meta import resolve_metric
    metric = r.main_metric
    best_val = None
    epochs = None
    if r.epoch_csv_path and Path(r.epoch_csv_path).exists():
        try:
            import pandas as pd
            df = pd.read_csv(r.epoch_csv_path)
            epochs = len(df)
            metric = resolve_metric(metric, df)
            if metric.column in df.columns and df[metric.column].notna().any():
                best_val = float(df[metric.column].max())
        except Exception:
            pass
    test_val = None
    if getattr(r, "test_csv_paths", None):
        try:
            from src.web.eval_parser import parse_eval_csv
            _, agg = parse_eval_csv(r.test_csv_paths[0])
            # the eval CSV carries f1_* for every dataset, auc always, qwk for ordinal ones
            keys = {"qwk": ("qwk",), "auc": ("auc",)}.get(metric.key, ("f1_opt", "f1_t05"))
            test_val = next((agg[k] for k in keys if k in agg), None)
        except Exception:
            pass
    return {"label": r.label, "env": r.env, "mode": r.mode,
            "precision": r.precision or "fp32", "epochs": epochs,
            "metric": metric.name, "best_val": best_val, "test": test_val}


@app.command()
def runs(
    env: Optional[str] = typer.Option(None, help="Filter by environment (local/verode/kaggle)."),
    limit: int = typer.Option(20, help="Maximum number of rows."),
) -> None:
    """List the training runs in logs/ (best validation and held-out test value of each run's
    main metric: QWK for PANDA, AUC for MedMNIST, F1 otherwise)."""
    from src.web.run_registry import discover_runs
    found = discover_runs(ROOT)
    if env:
        found = [r for r in found if r.env == env]
    found = found[:limit]
    if not found:
        console.print("[yellow]No runs found in logs/.[/]")
        return
    t = Table(title=f"Runs ({len(found)})", border_style="cyan")
    for col in ("Run", "Env", "Mode", "Prec", "Epochs", "Metric", "Best Val", "Test"):
        t.add_column(col)
    for r in found:
        d = _run_row(r)
        t.add_row(d["label"], d["env"], d["mode"], d["precision"],
                  str(d["epochs"] or "—"), d["metric"],
                  f"{d['best_val']:.4f}" if d["best_val"] is not None else "—",
                  f"[bold green]{d['test']:.4f}[/]" if d["test"] is not None else "—")
    console.print(t)

@app.command()
def report(
    run: str = typer.Argument(..., help="An events_*.jsonl, a run folder, or a DDMMYYYY_HHMMSS "
                                        "stamp (searched under logs/)."),
    output: Optional[Path] = typer.Option(None, "--output", "-o",
                                          help="Output file (default: report_<stamp>.html next "
                                               "to the run's events file)."),
    epoch: Optional[int] = typer.Option(None, help="Inspected epoch to evaluate (default: the "
                                                   "last one)."),
    n_boot: int = typer.Option(1000, min=1, help="Bootstrap resamples for the confidence "
                                                 "intervals."),
    seed: int = typer.Option(0, help="Bootstrap random seed (written in the report)."),
    bins: int = typer.Option(15, min=1, help="Calibration bins."),
    errors: int = typer.Option(8, min=0, help="Worst-error thumbnails to show."),
) -> None:
    """Write a self-contained HTML report of a run (summary, training, evaluation with
    confidence intervals, calibration, dynamics and a TRIPOD+AI checklist). Reads logs only:
    no GPU, nothing is trained. Needs --monitor data for the evaluation sections."""
    from src.reporting import NoInspection, RunNotFound, write_report
    try:
        out = write_report(run, output, root=ROOT, epoch=epoch, n_boot=n_boot, seed=seed,
                           bins=bins, k_errors=errors)
    except (RunNotFound, NoInspection) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    console.print(f"[green]Report written:[/] {out}")


@app.command()
def health(
    run: str = typer.Argument(..., help="A run id or DDMMYYYY_HHMMSS stamp (searched under logs/), "
                                        "or a path to a file or folder of the run."),
    json_out: bool = typer.Option(False, "--json", help="Print the report as JSON (schema in "
                                  "docs/guia_de_uso.md) instead of text."),
) -> None:
    """Health report of a run in plain text or JSON: status, verdict, best epoch and main metric,
    and its alerts by code (count, first epoch), each with the datum that proves it and where to
    see it. Reads logs only (no torch, no GPU). Exit code 0, 1 if the run is not found, 3 if it
    raised a critical alert, 4 if it failed (2 is Typer's usage error)."""
    import json

    from src.api.service import RunStore
    from src.api import run_health as rh

    store = RunStore(ROOT)
    try:
        report = rh.build(store, rh.resolve(store, run))
    except rh.RunNotFound as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(rh.EXIT_ERROR)
    typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) if json_out
               else rh.render_text(report))
    raise typer.Exit(report.exit_code)


@app.command("import")
def import_cmd(
    origin: Path = typer.Argument(..., exists=True, help="A zip (the output of a Kaggle kernel) or a folder."),
    logs: Path = typer.Option(ROOT / "logs", "--logs", help="Folder of the runs."),
) -> None:
    """Bring into logs/ the runs trained on another machine, each to its folder. It never overwrites a
    file: what is already there stays."""
    from rich.markup import escape

    from src.log_storage import human
    from src.run_import import BadArchive, import_runs

    try:
        r = import_runs(origin, logs)
    except BadArchive as exc:
        raise typer.BadParameter(f"{origin}: {exc}") from None
    except OSError as exc:
        console.print(f"[red]Error:[/] {escape(str(exc))}. What was copied stays; run it again to finish.", soft_wrap=True)
        raise typer.Exit(1) from None
    console.print(f"{len(r.runs)} new runs, {r.benchmarks} benchmark reports: {r.files} files ({human(r.bytes)})")
    for path in r.runs:
        console.print(f"  {escape(path)}", soft_wrap=True)
    if r.repeated:
        console.print(f"{r.repeated} files were already here ({r.runs_present} runs)")
    for title, paths in (("another file has this name, left as it was", r.different),
                         ("the archive does not say which run folder it goes to", r.unplaced)):
        for path in paths:
            console.print(f"[yellow]not copied:[/] {escape(path)} ({title})", soft_wrap=True)


@app.command()
def compact(
    logs: Path = typer.Option(ROOT / "logs", "--logs", help="Folder of the runs."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only say how much space it would free."),
) -> None:
    """Store finished runs in less space without losing a byte: their events compressed
    (events_*.jsonl.gz) and the inspection files repeated from run to run kept once on disk. It
    leaves alone whatever was written in the last 24 hours. Every training does it when it ends."""
    from src import log_storage as ls

    before = ls.disk_usage(logs)
    report = ls.compact(logs, dry_run=dry_run)
    verb = "Would free" if dry_run else "Freed"
    console.print(f"{verb} {ls.human(report.freed)} of {ls.human(before)}")
    console.print(f"  events compressed: {report.packed} ({ls.human(report.packed_bytes)})")
    console.print(f"  repeated files stored once: {report.linked} ({ls.human(report.linked_bytes)})")
    for note in report.skipped:
        console.print(f"[yellow]left as it was:[/] {note}", soft_wrap=True)


@app.command()
def menu() -> None:
    """Interactive guided menu — pick an action and fill in the parameters.

    Each action asks the common parameters and then offers an "Advanced options"
    gate that exposes every flag the equivalent command accepts. The interactive
    walkthrough lives in src/cli_menu.py (single-responsibility split)."""
    from src.cli_menu import run_menu
    run_menu()


if __name__ == "__main__":
    app()
