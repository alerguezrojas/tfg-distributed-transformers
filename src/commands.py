"""The argv of every script that ``paravit`` and the web launch (``build_*_cmd``): pure, unit-tested."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Mapping

from src.slurm import LAUNCHERS, slurm_torchrun
from src.training.strategies import available_strategies, get_strategy

_PIPELINE = "pipeline"

# Canonical names of the strategy registry (src/training/strategies.py); aliases such as
# "model-parallel" are also accepted wherever a strategy is given.
STRATEGIES = tuple(available_strategies())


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
    the scripts run from (``run_command`` uses ``cwd=ROOT``)."""
    return str(Path(path).expanduser().resolve())


def build_predict_cmd(checkpoint: str | list[str], config: str, inputs: list[str], *,
                      model: str | None = None, out: str | None = None,
                      batch_size: int | None = None, device: str | None = None,
                      machine: str | None = None, overrides: list[str] | None = None,
                      explain: str | None = None, grid: int | None = None) -> list[str]:
    """Build the predict.py command (classify loose images or folders). Several checkpoints =
    an ensemble (predict.py averages their probabilities). ``explain``: folder of the maps."""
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
    if explain:
        cmd += ["--explain", _abspath(explain)]
    if grid:
        cmd += ["--explain-grid", str(grid)]
    return cmd + _config_flags(machine, overrides) + [_abspath(i) for i in inputs]


def build_inspect_cmd(run: str, *, device: str | None = None, batch_size: int | None = None,
                      machine: str | None = None) -> list[str]:
    """Build the inspect_run.py command (what a finished run did not save, from its weights)."""
    cmd = [sys.executable, "scripts/inspect_run.py", run]
    if device:
        cmd += ["--device", device]
    if batch_size:
        cmd += ["--batch-size", str(batch_size)]
    return cmd + _config_flags(machine, None)


def build_map_cmd(dataset: str, *, network: str | None = None, device: str | None = None,
                  machine: str | None = None, overrides: list[str] | None = None) -> list[str]:
    """Build the map_dataset.py command (a dataset as a pretrained network sees it, before training)."""
    cmd = [sys.executable, "scripts/map_dataset.py", dataset]
    if network:
        cmd += ["--network", network]
    if device:
        cmd += ["--device", device]
    return cmd + _config_flags(machine, overrides)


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
