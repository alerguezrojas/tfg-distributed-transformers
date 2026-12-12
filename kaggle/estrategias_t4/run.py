"""Kaggle (2x T4): the distribution strategies of the framework side by side on the same GPUs.

Downloads DermaMNIST (official .npz from Zenodo, MD5-checked; 7,007 training images, 28 px
resized to 224), measures the all-reduce bandwidth between the two T4 and trains each experiment
of ``EXPERIMENTS`` with ``--precision amp`` (fp16 + GradScaler: the T4 has no fast bf16):

* ``timing``: ViT-B/16 with the same global batch (64) and 3 epochs with every strategy: one T4,
  DDP, DDP + ZeRO-1, DDP with the all-reduce compressed to fp16 or with PowerSGD, FSDP2 as
  ZeRO-3 and as ZeRO-2, and the GPipe pipeline with 4 micro-batches. Time per epoch, images per
  second, peak GPU memory and validation AUC.
* ``memory``: ViT-L/16 (304 M parameters), 1 epoch, 16/24/32 images per GPU with DDP, DDP +
  ZeRO-1 and FSDP2 (ZeRO-3): which ones run out of memory on a 16 GB T4 and the peak memory of
  the others. Replicating weights, gradients and AdamW state costs ~4.9 GB per GPU with DDP; FSDP
  splits them in two.

Everything useful ends in /kaggle/working:

    results/<name>/train.log, config.yaml   one folder per experiment
    logs/                                   the run logs (same layout as the local logs/ folder)
    summary.csv                             one row per experiment (see ``SUMMARY_FIELDS``)
    allreduce.log                           bus bandwidth between the two T4

Pushed with ``scripts/kaggle_push.sh kaggle/estrategias_t4`` (see ``kaggle/README.md``).
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/alerguezrojas/tfg-distributed-transformers.git"
REF = os.environ.get("PARAVIT_REF", "develop")
REPO = Path("/tmp/repo")
DATA = Path("/tmp/medmnist")
OUT = Path("/kaggle/working")
BASE_CONFIG = "configs/medmnist_derma_local.yaml"

VIT_B = "vit_base_patch16_224.augreg2_in21k_ft_in1k"
VIT_L = "vit_large_patch16_224.augreg_in21k_ft_in1k"
GLOBAL_BATCH = 64                     # timing: the same global batch for every strategy


def deep_update(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def per_process_batch(strategy: str, global_batch: int) -> int:
    """``training.batch_size`` for that strategy: per GPU with the data-parallel ones (one
    process per T4), the whole batch with one T4 or with the model split in one process."""
    if strategy.split(":")[0] in ("ddp", "fsdp"):
        return global_batch // 2
    return global_batch


def experiment(name: str, strategy: str, model: str, global_batch: int, epochs: int,
               extra: dict | None = None) -> tuple[str, str, dict]:
    """``(name, strategy, overrides)``; ``strategy`` is ``single``, ``ddp``, ``fsdp`` or
    ``pipeline:<micro-batches>``."""
    overrides = {"model": {"name": model},
                 "training": {"epochs": epochs,
                              "batch_size": per_process_batch(strategy, global_batch)}}
    return name, strategy, deep_update(overrides, extra or {})


ZERO1 = {"distributed": {"zero_optimizer": True}}
FP16 = {"distributed": {"comm_hook": "fp16"}}
POWERSGD = {"distributed": {"comm_hook": "powersgd"}}
ZERO3 = {"fsdp": {"reshard_after_forward": True}}
ZERO2 = {"fsdp": {"reshard_after_forward": False}}
NO_WARMUP = {"training": {"warmup_epochs": 0}}       # one-epoch runs: no room for warm-up


def merged(*parts: dict | None) -> dict:
    out: dict = {}
    for part in parts:
        deep_update(out, json.loads(json.dumps(part or {})))
    return out

BATCHES = {
    # 12/12/2026: first comparison of the strategies on the same hardware (PRs #395, #397).
    "timing": [
        experiment("vitb_single", "single", VIT_B, GLOBAL_BATCH, 3),
        experiment("vitb_ddp", "ddp", VIT_B, GLOBAL_BATCH, 3),
        experiment("vitb_ddp_zero1", "ddp", VIT_B, GLOBAL_BATCH, 3, ZERO1),
        experiment("vitb_ddp_fp16", "ddp", VIT_B, GLOBAL_BATCH, 3, FP16),
        experiment("vitb_ddp_powersgd", "ddp", VIT_B, GLOBAL_BATCH, 3, POWERSGD),
        experiment("vitb_fsdp_zero3", "fsdp", VIT_B, GLOBAL_BATCH, 3, ZERO3),
        experiment("vitb_fsdp_zero2", "fsdp", VIT_B, GLOBAL_BATCH, 3, ZERO2),
        experiment("vitb_pipeline4", "pipeline:4", VIT_B, GLOBAL_BATCH, 3),
    ],
    "memory": [
        experiment(f"vitl_{tag}_b{b}", strategy, VIT_L, 2 * b, 1, merged(extra, NO_WARMUP))
        for b in (16, 24, 32)
        for tag, strategy, extra in (("ddp", "ddp", None), ("ddp_zero1", "ddp", ZERO1),
                                     ("fsdp_zero3", "fsdp", ZERO3))
    ],
}
RUN_BATCHES = ("timing", "memory")
COMMON = {
    "data": {"num_workers": 4},
    "training": {"early_stopping_patience": 100},
    "output": {"env": "kaggle"},
}


def build_config(repo: Path, name: str, overrides: dict) -> dict:
    """The YAML of one experiment: the base config + COMMON + its overrides (pure, tested)."""
    import yaml
    cfg = yaml.safe_load((repo / BASE_CONFIG).read_text())
    deep_update(cfg, json.loads(json.dumps(COMMON)))
    deep_update(cfg, json.loads(json.dumps(overrides)))
    cfg["data"]["root"] = str(DATA)
    cfg.setdefault("checkpoint", {})["dir"] = f"/tmp/ckpt/{name}"
    return cfg


def train_command(cfg: Path, strategy: str, python: str = sys.executable) -> tuple[list[str], dict | None]:
    """The training command and its extra environment (pure, tested). No --monitor: FSDP does
    not support it and the timing must be the same for every strategy."""
    common = ["--config", str(cfg), "--precision", "amp", "--fn", "energy", "timing"]
    name, _, micro = strategy.partition(":")
    if name == "single":
        return [python, "scripts/train_single_gpu.py", *common], {"CUDA_VISIBLE_DEVICES": "0"}
    if name == "pipeline":
        return [python, "scripts/train_pipeline.py", *common, "--micro-batches", micro or "4"], None
    if name in ("ddp", "fsdp"):
        return [python, "-m", "torch.distributed.run", "--nproc_per_node=2",
                f"scripts/train_{name}.py", *common], None
    raise ValueError(f"unknown strategy {strategy!r}")


SUMMARY_FIELDS = ["name", "strategy", "model", "batch_per_process", "rc", "oom", "wall_min",
                  "epochs_run", "epoch_time_s", "samples_per_s", "gpu_peak_alloc_mb",
                  "gpu_peak_reserved_mb", "val_auc", "events"]


def summarize_events(path: Path | None) -> dict:
    """From a run's ``events_*.jsonl``: epochs run, median epoch time and training images per
    second over the epochs after the first (all of them if there is only one), the largest peak
    GPU memory and the last validation AUC (pure, tested)."""
    out = {"epochs_run": 0, "epoch_time_s": "", "samples_per_s": "", "gpu_peak_alloc_mb": "",
           "gpu_peak_reserved_mb": "", "val_auc": ""}
    if path is None or not path.exists():
        return out
    ends = []
    for line in path.read_text().splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "epoch_end":
            ends.append(ev)
    if not ends:
        return out
    steady = ends[1:] or ends

    def median(values: list[float]) -> float | str:
        values = sorted(v for v in values if isinstance(v, (int, float)))
        if not values:
            return ""
        mid = len(values) // 2
        return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2

    def peak(key: str) -> float | str:
        values = [e.get("train", {}).get(key) for e in ends]
        values = [v for v in values if isinstance(v, (int, float))]
        return max(values) if values else ""

    out.update(epochs_run=len(ends),
               epoch_time_s=median([e.get("epoch_time_s") for e in steady]),
               samples_per_s=median([e.get("train", {}).get("samples_per_s") for e in steady]),
               gpu_peak_alloc_mb=peak("gpu_peak_alloc_mb"),
               gpu_peak_reserved_mb=peak("gpu_peak_reserved_mb"),
               val_auc=ends[-1].get("val", {}).get("auc", ""))
    return out


def is_oom(log_text: str) -> bool:
    return "CUDA out of memory" in log_text or "OutOfMemoryError" in log_text


def newest_events(root: Path, since: float) -> Path | None:
    found = [p for p in root.rglob("events_*.jsonl") if p.stat().st_mtime >= since]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def sh(*cmd: str, log: Path | None = None, env: dict | None = None) -> int:
    print("+", " ".join(cmd), flush=True)
    if log is None:
        return subprocess.run(cmd, check=False, env=env).returncode
    with open(log, "w") as f:
        proc = subprocess.run(cmd, check=False, env=env, stdout=f, stderr=subprocess.STDOUT)
    print(log.read_text()[-1500:], flush=True)
    return proc.returncode


def copy_new_logs(src: Path, dst: Path, since: float) -> None:
    """Copy the files written by this kernel (mtime >= ``since``), not the committed history."""
    for f in src.rglob("*"):
        if f.is_file() and f.stat().st_mtime >= since:
            target = dst / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)


def main() -> None:
    import yaml

    sh("git", "clone", "--depth", "1", "--branch", REF, REPO_URL, str(REPO))
    sh(sys.executable, "-m", "pip", "install", "-q", "timm", "nvidia-ml-py", "torchinfo")
    sh("nvidia-smi")
    sh(sys.executable, "-c", "import torch; print('torch', torch.__version__)")
    os.chdir(REPO)
    if sh(sys.executable, "scripts/download_medmnist.py", "--root", str(DATA),
          "--datasets", "medmnist_derma") != 0:
        raise SystemExit("DermaMNIST download failed")
    start = time.time()               # logs older than this came with the clone: not copied
    sh(sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2",
       "scripts/measure_allreduce.py", log=OUT / "allreduce.log")
    rows = []
    for batch in RUN_BATCHES:
        for name, strategy, overrides in BATCHES[batch]:
            cfg_path = REPO / "configs" / f"_kaggle_{name}.yaml"
            cfg = build_config(REPO, name, overrides)
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            dest = OUT / "results" / name
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy(cfg_path, dest / "config.yaml")
            cmd, extra_env = train_command(cfg_path, strategy)
            t0 = time.time()
            rc = sh(*cmd, log=dest / "train.log",
                    env={**os.environ, **extra_env} if extra_env else None)
            events = newest_events(REPO / "logs", since=t0)
            rows.append({"name": name, "strategy": strategy, "model": cfg["model"]["name"],
                         "batch_per_process": cfg["training"]["batch_size"], "rc": rc,
                         "oom": is_oom((dest / "train.log").read_text(errors="replace")),
                         "wall_min": round((time.time() - t0) / 60, 1),
                         **summarize_events(events),
                         "events": str(events.relative_to(REPO)) if events else ""})
            with open(OUT / "summary.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            copy_new_logs(REPO / "logs", OUT / "logs", since=start)
            shutil.rmtree(f"/tmp/ckpt/{name}", ignore_errors=True)   # ViT-L checkpoints are 1.2 GB
    print((OUT / "summary.csv").read_text(), flush=True)


if __name__ == "__main__":
    main()
