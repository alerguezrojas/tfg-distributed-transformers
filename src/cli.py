"""ParaViT-Lab — unified command-line interface (``paravit <command>``).

One entry point for everything that runs in a terminal, where the compute lives:
launch trainings (any strategy), estimate before training (analytic), run a real
benchmark, evaluate on the test split, write a run report and open the web (`paravit web`), which launches
the same commands as separate processes and follows them reading ``logs/``.

    uv run paravit.py --help
    uv run paravit.py estimate --model vit_base_patch16_224 --gpu "Tesla T4" --strategy ddp --n-gpus 2
    uv run paravit.py train   --strategy single --config configs/train.yaml
    uv run paravit.py train   --strategy ddp --n-gpus 2 --config configs/train_demo_ddp.yaml
    uv run paravit.py eval    --checkpoint checkpoints/local/single/vit_base_patch16_224/<sello>/best.pt --split test
    uv run paravit.py web

(``uv run tfg.py`` keeps working as a backward-compatible alias.)

The argv builders are in ``src/commands.py``, pure and unit-tested; the Typer commands just assemble them
and run them (or print them with ``--dry-run``). ``paravit jobs`` is in ``src/cli_jobs.py`` and what
``paravit estimate`` prints, in ``src/cli_estimate.py``.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List, Optional

import typer
from rich.table import Table

from src.jobs.spec import check_gpus, gpu_env
from src.training.strategies import get_strategy
from src.cli_common import ROOT, console, parse_gpus, resolve_dataset_n, run_command, split_csv
from src.cli_estimate import show_prediction
from src.cli_jobs import detach_train, jobs_app
from src.cli_portable import receive, share
from src.commands import (
    STRATEGIES,
    build_benchmark_cmd,
    build_compare_cmd,
    build_eval_cmd,
    build_inspect_cmd,
    build_map_cmd,
    build_predict_cmd,
    build_select_ensemble_cmd,
    build_train_cmd,
)

_DRY_RUN_HELP = "Print the command without running it."
_MACHINE_HELP = ("Machine profile (configs/machines/<name>.yaml; 'none' = no profile). Default: "
                 "$PARAVIT_MACHINE, else the profile matching this hostname.")
_SET_HELP = ("Override any config key, e.g. --set training.lr=1e-4 (repeatable; YAML value; "
             "applied after the machine profile).")


app = typer.Typer(
    add_completion=False, no_args_is_help=True,
    help="ParaViT-Lab — distributed Vision Transformers. Train, estimate, benchmark, evaluate and visualise.",
)

_DEFAULT_CONFIG = "configs/train.yaml"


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
        detach_train(locals())
        return
    try:
        spec = get_strategy(strategy)
        if precision and precision != "fp32" and "precision" in spec.unsupported:
            console.print(f"[yellow]--precision {precision} ignored in '{spec.name}': "
                          f"{spec.unsupported['precision']}.[/]")
        cmd = build_train_cmd(strategy, config, model=model, epochs=epochs, trace=trace,
                              precision=precision, layers=split_csv(layers), fn=split_csv(fn),
                              n_gpus=n_gpus, nnodes=nnodes, node_rank=node_rank,
                              master_addr=master_addr, master_port=master_port,
                              monitor=monitor, xray=xray, seed=seed, data_root=data_root,
                              machine=machine, overrides=set_, batch_size=batch_size, resume=resume,
                              inspect=split_csv(inspect), launcher=launcher,
                              micro_batches=micro_batches)
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    ids = parse_gpus(gpus)
    problems = check_gpus(strategy, n_gpus, ids)
    if problems:
        raise typer.BadParameter("; ".join(problems))
    pinned = gpu_env(ids)
    if pinned:
        run_command(cmd, dry_run, env=pinned)
    else:
        run_command(cmd, dry_run)


app.add_typer(jobs_app, name="jobs")
app.command()(share)
app.command()(receive)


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
    show_prediction(model, gpu, strategy, n_gpus, batch, precision, n, epochs, disk,
                     in_chans=in_chans, num_classes=num_classes, img_size=img_size, zero1=zero1)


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
    _bs = [int(x) for x in (split_csv(batch_sizes) or [])] or None
    cmd = build_benchmark_cmd(split_csv(model), _bs, epochs, split_csv(trace_modes), config=config,
                                dataset_path=dataset_path, precision=precision,
                                compare_precision=compare_precision,
                                convergence_study=convergence_study, study_steps=study_steps,
                                nfs_factor=nfs_factor, device=device,
                                train_size=train_size, val_size=val_size,
                                machine=machine, overrides=set_)
    run_command(cmd, dry_run)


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
    run_command(cmd, dry_run)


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
    run_command(cmd, dry_run)


@app.command("explain")
def explain_images(
    inputs: List[str] = typer.Argument(..., help="Image files or folders (recursive)."),
    checkpoint: str = typer.Option(..., help="Path to the .pt checkpoint or run folder."),
    out: str = typer.Option(..., help="Folder for explain.json and one picture per image."),
    config: str = typer.Option(_DEFAULT_CONFIG, help="YAML config (dataset, model)."),
    model: Optional[str] = typer.Option(None, help="Override the model (default: the checkpoint's)."),
    grid: Optional[int] = typer.Option(None, min=2, max=32, help="Parts per side of the map (default 7, or the tiles of a mosaic)."),
    batch_size: Optional[int] = typer.Option(None, help="Images per batch."),
    device: Optional[str] = typer.Option(None, help="cpu | cuda (default: cuda if available)."),
    machine: Optional[str] = typer.Option(None, "--machine", help=_MACHINE_HELP),
    set_: Optional[List[str]] = typer.Option(None, "--set", help=_SET_HELP),
    dry_run: bool = typer.Option(False, "--dry-run", help=_DRY_RUN_HELP),
) -> None:
    """Classify images and show which parts held up each answer: each part is covered in turn and
    the model answers again. Every map comes with a check of whether it points at something."""
    if device is not None and device not in ("cpu", "cuda"):
        raise typer.BadParameter("must be cpu or cuda", param_hint="--device")
    run_command(build_predict_cmd(checkpoint, config, inputs, model=model, batch_size=batch_size,
                                  device=device, machine=machine, overrides=set_, explain=out,
                                  grid=grid), dry_run)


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
    run_command(cmd, dry_run)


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
    run_command(cmd, dry_run)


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
    from src.views.arch_figure import render_svg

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
def download(
    kind: str = typer.Argument(..., help="model | dataset | hub"),
    name: str = typer.Argument(..., help="timm network with its weights tag, a MedMNIST dataset (medmnist_blood) or, for hub, "
                                                "a dataset of Hugging Face (owner/name, or owner/name:column of the class)."),
) -> None:
    """Download the weights of a timm network, a MedMNIST dataset or an image dataset of Hugging Face
    (ready to train with): the same check of space and checksum as the Explore pages of the web."""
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


def _frontend_ready(root: Path) -> None:
    """Bring the built frontend of this version if the one here is missing or of another version."""
    from src.portable import frontend
    if frontend.is_current(root):
        return
    try:
        console.print(f"Bringing the web of version {frontend.version(root)}...")
        frontend.bring(root)
    except frontend.NotAvailable as err:
        have = frontend.built_version(root)
        console.print(f"[yellow]{err}." + (f" The one of version {have} is shown.[/yellow]" if have else "[/yellow]"))


@app.command()
def web(
    port: int = typer.Option(8600, help="Port of the web v2 server (always on 127.0.0.1)."),
    no_token: bool = typer.Option(False, "--no-token", help="Do not ask for the write token (any "
                                  "local user who can reach the port could launch jobs)."),
    read_only: bool = typer.Option(False, "--read-only", help="Do not let the web launch or stop "
                                   "trainings (the Launch page only shows the jobs)."),
    open_: bool = typer.Option(False, "--open/--no-open", help="Open it in the browser when it is ready."),
    check: bool = typer.Option(False, "--check", help="Ask it for everything its pages show, say what fails and close."),
) -> None:
    """Serve the web v2 (FastAPI + React, docs/web_v2.md): API on /api and the built frontend on /."""
    from src.api import write_security
    from src.api.app import DIST, dist_ready, port_taken, serve

    _frontend_ready(DIST.parents[1])
    if not dist_ready():
        console.print(f"[yellow]The frontend is not built ({DIST} is missing). The API still "
                      "works; to build the UI:[/yellow]\n  cd frontend && pnpm install "
                      "--frozen-lockfile && pnpm build")
    if port_taken(port):
        console.print(f"[yellow]Port {port} is taken: the web may be open already at http://127.0.0.1:{port}. "
                      f"For another one: --port {port + 1}[/yellow]")
        raise typer.Exit(1)
    if check:
        from src.portable.check import run
        raise typer.Exit(run(port))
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
    serve(port, read_only=read_only, token=token, open_url=url if open_ else None)


@app.command(hidden=True)
def dashboard() -> None:
    """Old name of the web (the Streamlit dashboard, removed in 2026): the same as `paravit web`."""
    console.print("[yellow]`paravit dashboard` is now `paravit web`.[/yellow]")
    web(port=8600, no_token=False, read_only=False, open_=False, check=False)


def _run_row(r) -> dict:
    """Summarise a RunInfo for the `runs` table: the best validation value of the run's main
    metric (QWK for PANDA, AUC for MedMNIST, F1 otherwise; from the epoch CSV) and the
    held-out test value of that metric (from the run's own test_<ts>.csv, if present)."""
    from src.runs.run_meta import resolve_metric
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
            from src.runs.eval_parser import parse_eval_csv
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
    from src.runs.run_registry import discover_runs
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


@app.command("inspect")
def inspect_run(
    run: str = typer.Argument(..., help="Run id (DDMMYYYY_HHMMSS), as `paravit runs` and the web give it."),
    device: Optional[str] = typer.Option(None, help="cuda or cpu (default: cuda if available)."),
    batch_size: Optional[int] = typer.Option(None, help="Images per batch (default: the run's, up to 64)."),
    machine: Optional[str] = typer.Option(None, "--machine", help=_MACHINE_HELP),
    dry_run: bool = typer.Option(False, "--dry-run", help=_DRY_RUN_HELP),
) -> None:
    """Add to a finished run what it did not save, read from the weights it kept: the whole
    inspection (followed images, cloud, errors) or only the blocks where each answer is decided.
    Nothing is trained, and nothing is written unless the weights give again what the run saved."""
    run_command(build_inspect_cmd(run, device=device, batch_size=batch_size, machine=machine), dry_run)


@app.command("map")
def map_dataset(
    dataset: str = typer.Argument(..., help="Name of the dataset, as in `data.name` (medmnist_derma, panda...)."),
    network: Optional[str] = typer.Option(None, help="Network of timm, with its tag, already on this machine "
                                                     "(default: a small ViT)."),
    device: Optional[str] = typer.Option(None, help="cuda or cpu (default: cuda if available)."),
    machine: Optional[str] = typer.Option(None, "--machine", help=_MACHINE_HELP),
    set_: Optional[List[str]] = typer.Option(None, "--set", help=_SET_HELP),
    dry_run: bool = typer.Option(False, "--dry-run", help=_DRY_RUN_HELP),
) -> None:
    """Look at a dataset with a pretrained network before training on it: which classes will be hard
    to tell apart, which images are worth a look and whether test is like val. The page of the
    dataset draws it in 3D. Nothing is trained or downloaded."""
    run_command(build_map_cmd(dataset, network=network, device=device, machine=machine, overrides=set_), dry_run)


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


@app.command("copies")
def copies_cmd(
    dataset: str = typer.Argument(..., help="Registry name: panda or medmnist_*."),
    save: bool = typer.Option(False, "--save", help="Update src/explore/copies.json, what the web shows."),
) -> None:
    """Search a dataset for repeated or nearly repeated images, above all test samples that are also in
    train (their metric is partly memory). Reads the images of this machine; no GPU."""
    from src.explore import copies
    from src.explore.data_paths import dataset_root

    root = dataset_root(dataset)
    try:
        if root is None:
            raise copies.NotSupported(f"{dataset}: its images are not on this machine (paravit doctor)")
        found = copies.scan(dataset, root)
    except (copies.NotSupported, OSError) as exc:
        console.print(f"[red]{exc}[/]", soft_wrap=True)
        raise typer.Exit(1) from None
    console.print(f"{found['groups']} groups of copies, {found['different_label']} with different labels")
    for split, c in found["splits"].items():
        leaked = "" if split == "train" else f", {len(c['in_train'])} with a copy in train"
        console.print(f"  {split}: {c['copies']} of {c['n']} samples have a copy{leaked}")
    if save:
        copies.save(dataset, found)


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
