"""First real joint training of a nested ViT (MatViT) against one standalone network per width.

``docs/research/modelos_elasticos.md`` ("Experimento mínimo publicable") and
``docs/performance_model.md`` §10: the cost of joint training was measured with synthetic batches
(``elastic_cost_study.py``). This study reads REAL training runs on PathMNIST (224 px, AMP,
batch 128, 5 epochs, seed 42, ``vit_small_patch16_224`` pretrained weights): the joint model
``matvit_small_patch16_224`` and the standalone network of each FFN width (``.ffn12``, ``.ffn25``,
``.ffn50`` and ``vit_small_patch16_224``), all with the same epoch budget. It reports:

* **quality**: test accuracy, macro F1 and macro AUC of the joint model at each width
  (``eval.py --ffn-width all``) next to those of the standalone network of that width;
* **cost**: training seconds per epoch, img/s, peak GPU memory, mean power and energy per epoch,
  from the ``events_*.jsonl`` of each run (``epoch_end`` and the ``system`` samples);
* **the joint epoch against Σ n_i·(s_i + x_i)**: ``n_i`` are the steps each width really got in
  that epoch (the draw is deterministic: ``width_at(step, seed)``), ``s_i`` the measured step of
  the standalone network of that width and ``x_i`` the inactive-weights term of the predictor
  (``inactive_weights_step_s``). That checks §10 with data loading in the step;
* **the joint epoch from scratch**: ``predict_joint_training`` with the realised shares, against
  the measured epoch.

    python scripts/matvit_joint_study.py logs/local/medmnist_path/single --gpu "RTX 3060 Ti"
    python scripts/matvit_joint_study.py logs/verode/medmnist_path/single --gpu "Tesla V100" --write

The first epoch is left out of the time means (cuDNN autotuning and first data pass).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.log_storage import event_files, open_events, plain_name  # noqa: E402
from src.models.elastic import (DEFAULT_SEED, FFN_TAGS, FFN_WIDTHS,  # noqa: E402
                                width_at)

DATA = REPO / "docs" / "research" / "datos"
JOINT = "matvit_small_patch16_224"
STANDALONE = {0.125: f"{JOINT}.ffn12", 0.25: f"{JOINT}.ffn25", 0.5: f"{JOINT}.ffn50",
              1.0: "vit_small_patch16_224"}
SKIP_EPOCHS = 1
GPU_TAGS = {"RTX 3060 Ti": "3060ti", "Tesla V100": "v100", "Tesla T4": "t4"}
FIELDS = ["gpu", "seed", "model", "kind", "width", "run_id", "epochs", "steps_epoch", "train_s_epoch",
          "ips", "data_wait_pct", "peak_gb", "pred_vram_gb", "power_w", "energy_wh_epoch", "best_val_auc",
          "test_accuracy", "test_f1", "test_auc", "pred_train_s_epoch", "err_pct"]
_TRAIN_SIZE = re.compile(r"\btrain=(\d+)\b")
JOINT_KIND, STANDALONE_KIND = "conjunto", "independiente"
FROM_MEASURED, FROM_MEASURED_NO_X = "conjunto_desde_medidas", "conjunto_desde_medidas_sin_x"
#: r_io (img/s) passed to the predictor: MedMNIST is read from memory (an ``.npz``) and the measured
#: data wait is under 1 % of the step in every run, so I/O never limits. Without it the predictor
#: applies the disk floor calibrated on BigEarthNet's TIFFs (~130 img/s) and every width would
#: come out I/O-bound at the same time.
IN_MEMORY_RIO = 1e6
#: ``gpu_peak_alloc_mb`` of the events is in MiB (``src/training/throughput.py``); the predictor's
#: memory is in decimal GB (its constants were fitted on ``max_memory_allocated / 1e9``).
MIB_TO_GB = 1024 ** 2 / 1e9
DEFAULT_RUN_SEED = 42


@dataclass
class Epoch:
    train_s: float
    ips: float
    data_wait: float
    peak_gb: float
    power_w: float


@dataclass
class Run:
    model: str
    run_id: str
    steps: int
    train_size: int = 0
    batch: int = 0
    epochs: list[Epoch] = field(default_factory=list)
    best: float = math.nan

    def mean(self, attr: str) -> float:
        values = [getattr(e, attr) for e in self.epochs[SKIP_EPOCHS:]] or \
                 [getattr(e, attr) for e in self.epochs]
        values = [v for v in values if not math.isnan(v)]
        return statistics.fmean(values) if values else math.nan

    @property
    def step_s(self) -> float:
        return self.mean("train_s") / self.steps


# ── Reading the runs ──────────────────────────────────────────────────────────

def read_events(path: Path) -> list[dict]:
    with open_events(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def latest_events(model_dir: Path, seed: int = DEFAULT_RUN_SEED) -> Path | None:
    """The ``events_*.jsonl`` of the latest completed AMP run with ``seed`` in ``model_dir`` (by
    start time)."""
    best, best_t = None, -math.inf
    for path in event_files(model_dir, recursive=False):
        events = read_events(path)
        start = next((e for e in events if e.get("type") == "run_start"), None)
        done = any(e.get("type") == "run_end" and e.get("status") == "completed" for e in events)
        training = (start or {}).get("config", {}).get("training", {})
        if (start and done and training.get("precision") == "amp"
                and training.get("seed") == seed and start["time"] > best_t):
            best, best_t = path, start["time"]
    return best


def train_size_of(log_path: Path) -> int:
    """Training images of the run, from the log's ``Configuración:`` line."""
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "Configuración:" in line and (m := _TRAIN_SIZE.search(line)):
            return int(m.group(1))
    raise ValueError(f"sin 'train=' en la línea Configuración: de {log_path}")


def steps_per_epoch(log_path: Path, batch: int) -> int:
    """Training steps of one epoch: ``ceil(train / batch)`` (the single-GPU loader keeps the last,
    smaller batch)."""
    return math.ceil(train_size_of(log_path) / batch)


def parse_run(model: str, events: list[dict], steps: int) -> Run:
    """Per epoch: the training time, img/s, data wait and peak memory of ``epoch_end`` and the
    mean GPU power of the ``system`` samples taken during the training part of the epoch."""
    start = next(e for e in events if e["type"] == "run_start")
    run = Run(model=model, run_id=start["run_id"], steps=steps)
    samples = [(e["time"], e["gpus"][0].get("power_w")) for e in events
               if e["type"] == "system" and e.get("gpus")]
    t0 = None
    for e in events:
        if e["type"] == "epoch_start":
            t0 = e["time"]
        elif e["type"] == "epoch_end" and t0 is not None:
            train = e["train"]
            t1 = t0 + train["time"]
            power = [p for t, p in samples if t0 <= t <= t1 and p is not None]
            run.epochs.append(Epoch(
                train_s=train["time"], ips=train.get("samples_per_s", math.nan),
                data_wait=train.get("data_wait_frac", math.nan),
                peak_gb=train.get("gpu_peak_alloc_mb", math.nan) * MIB_TO_GB,
                power_w=statistics.fmean(power) if power else math.nan))
            if e.get("best") is not None:
                run.best = e["best"]
    return run


def load_run(model_dir: Path, seed: int = DEFAULT_RUN_SEED) -> Run | None:
    events_path = latest_events(model_dir, seed)
    if events_path is None:
        return None
    events = read_events(events_path)
    start = next(e for e in events if e["type"] == "run_start")
    log = events_path.with_name(plain_name(events_path).name.replace("events_", "train_")
                                .replace(".jsonl", ".log"))
    batch = start["config"]["training"]["batch_size"]
    run = parse_run(model_dir.name, events, steps_per_epoch(log, batch))
    run.train_size, run.batch = train_size_of(log), batch
    return run


def aggregate_values(line: str) -> dict[str, float]:
    """``key=number`` pairs of an ``eval.py`` ``# aggregate`` line (other fields are skipped)."""
    out = {}
    for item in line.split(","):
        key, sep, value = item.partition("=")
        if sep:
            try:
                out[key.strip()] = float(value)
            except ValueError:
                pass
    return out


def test_metrics(model_dir: Path, run_id: str, width: float | None = None) -> dict[str, float]:
    """``accuracy``, ``f1`` (at the default rule) and ``auc`` from the ``# aggregate`` line of the
    test CSV that ``eval.py --output`` writes for the run (``test_<run_id>.csv``, or
    ``ffn25_test_<run_id>.csv`` for a width of an elastic model). Empty if there is none."""
    prefix = f"{FFN_TAGS[width]}_test_" if width is not None else "test_"
    path = model_dir / f"{prefix}{run_id}.csv"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# aggregate"):
                vals = aggregate_values(line)
                return {"accuracy": vals.get("accuracy", math.nan),
                        "f1": vals.get("f1_t05", math.nan), "auc": vals.get("auc", math.nan)}
    return {}


# ── The joint epoch ───────────────────────────────────────────────────────────

def width_counts(epoch: int, steps: int, seed: int = DEFAULT_SEED) -> Counter:
    """Steps each width got in ``epoch`` (1-based): the draw is ``width_at(step, seed)`` with a
    step counter that runs across epochs."""
    first = (epoch - 1) * steps
    return Counter(width_at(s, seed) for s in range(first, first + steps))


def inactive_s(gpu_name: str) -> dict[float, float]:
    """``x_i`` of the predictor for each width of ViT-S (s per step), from the specs of
    ``resolve_model_spec`` (9 PathMNIST classes, 224 px)."""
    from src.model_profile import resolve_model_spec
    from src.performance_model import gpu_spec, inactive_weights_step_s
    gpu = gpu_spec(gpu_name)
    specs = {w: resolve_model_spec(STANDALONE[w], 3, 9, 224) for w in FFN_WIDTHS}
    return {w: inactive_weights_step_s(specs[1.0], specs[w], gpu) or 0.0 for w in FFN_WIDTHS}


def joint_from_measured(joint: Run, standalone: dict[float, Run],
                        extra: dict[float, float]) -> list[float]:
    """Predicted training seconds of each joint epoch: ``Σ n_i · (s_i + x_i)`` with the realised
    counts ``n_i``, the measured standalone steps ``s_i`` and the inactive-weights term ``x_i``."""
    out = []
    for e in range(1, len(joint.epochs) + 1):
        counts = width_counts(e, joint.steps)
        out.append(sum(n * (standalone[w].step_s + extra.get(w, 0.0)) for w, n in counts.items()))
    return out


def predicted_epochs(gpu_name: str, joint: Run, train_size: int, batch: int) -> dict:
    """From scratch: ``predict`` for each standalone width and ``predict_joint_training`` with the
    shares the joint run really drew (all epochs): ``{width or "joint": (training s per epoch,
    VRAM GB)}``."""
    from src.model_profile import resolve_model_spec
    from src.performance_model import predict, predict_joint_training
    specs = [resolve_model_spec(STANDALONE[w], 3, 9, 224) for w in FFN_WIDTHS]
    kw = {"dataset_size": train_size, "batch": batch, "precision": "amp", "epochs": 1,
          "rio_measured": IN_MEMORY_RIO}
    out = {}
    for w, spec in zip(FFN_WIDTHS, specs):
        p = predict("single", spec.name, gpu_name, model=spec, **kw)
        out[w] = (p.time_per_epoch_train_s, p.vram_per_gpu_gb) if p else (math.nan, math.nan)
    total = Counter()
    for e in range(1, len(joint.epochs) + 1):
        total.update(width_counts(e, joint.steps))
    probs = [total[w] / sum(total.values()) for w in FFN_WIDTHS]
    jp = predict_joint_training(specs, probs, gpu_name, **kw)    # epochs=1: per epoch
    out["joint"] = (jp.time_train_s, jp.vram_per_gpu_gb) if jp else (math.nan, math.nan)
    return out


# ── Report ────────────────────────────────────────────────────────────────────

def err_pct(pred: float, measured: float) -> float:
    return 100.0 * (pred - measured) / measured if measured else math.nan


def build_rows(root: Path, gpu_name: str, seed: int = DEFAULT_RUN_SEED) -> list[dict]:
    joint = load_run(root / JOINT, seed)
    standalone = {w: load_run(root / m, seed) for w, m in STANDALONE.items()}
    if joint is None or any(r is None for r in standalone.values()):
        missing = [m for w, m in STANDALONE.items() if standalone[w] is None]
        raise SystemExit(f"faltan runs de la semilla {seed} en {root}: "
                         f"{[JOINT] if joint is None else []} {missing}")
    pred = predicted_epochs(gpu_name, joint, joint.train_size, joint.batch)
    measured_joint = joint_from_measured(joint, standalone, inactive_s(gpu_name))
    rows = []

    def cost(run: Run) -> dict:
        energy = run.mean("power_w") * run.mean("train_s") / 3600
        return {"seed": seed, "run_id": run.run_id, "epochs": len(run.epochs), "steps_epoch": run.steps,
                "train_s_epoch": run.mean("train_s"), "ips": run.mean("ips"),
                "data_wait_pct": 100 * run.mean("data_wait"), "peak_gb": run.mean("peak_gb"),
                "power_w": run.mean("power_w"), "energy_wh_epoch": energy,
                "best_val_auc": run.best}

    for w in FFN_WIDTHS:
        run = standalone[w]
        t = test_metrics(root / STANDALONE[w], run.run_id)
        rows.append({"gpu": gpu_name, "model": STANDALONE[w], "kind": STANDALONE_KIND, "width": w,
                     **cost(run), "test_accuracy": t.get("accuracy", math.nan),
                     "test_f1": t.get("f1", math.nan), "test_auc": t.get("auc", math.nan),
                     "pred_train_s_epoch": pred[w][0], "pred_vram_gb": pred[w][1],
                     "err_pct": err_pct(pred[w][0], run.mean("train_s"))})
    for w in FFN_WIDTHS:
        t = test_metrics(root / JOINT, joint.run_id, w)
        rows.append({"gpu": gpu_name, "model": JOINT, "kind": JOINT_KIND, "width": w,
                     **cost(joint), "test_accuracy": t.get("accuracy", math.nan),
                     "test_f1": t.get("f1", math.nan), "test_auc": t.get("auc", math.nan),
                     "pred_train_s_epoch": pred["joint"][0], "pred_vram_gb": pred["joint"][1],
                     "err_pct": err_pct(pred["joint"][0], joint.mean("train_s"))})
    skip = slice(SKIP_EPOCHS, None) if len(joint.epochs) > SKIP_EPOCHS else slice(None)
    # With and without x_i: whether these runs can tell the inactive-weights term from zero.
    for kind, epochs in ((FROM_MEASURED, measured_joint),
                         (FROM_MEASURED_NO_X, joint_from_measured(joint, standalone, {}))):
        from_measured = statistics.fmean(epochs[skip])
        rows.append({"gpu": gpu_name, "model": JOINT, "kind": kind, "width": "",
                     **cost(joint), "test_accuracy": "", "test_f1": "", "test_auc": "",
                     "pred_train_s_epoch": from_measured, "pred_vram_gb": "",
                     "err_pct": err_pct(from_measured, joint.mean("train_s"))})
    return rows


def _fmt(v, nd: int = 3) -> str:
    if v == "" or v is None:
        return ""
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.{nd}f}"
    return str(v)


def print_report(rows: list[dict]) -> None:
    print(f"GPU: {rows[0]['gpu']}")
    print(f"{'modelo':<34} {'tipo':<14} {'ancho':>6} {'acc':>6} {'F1':>6} {'AUC':>6} "
          f"{'s/época':>8} {'img/s':>6} {'GB':>5} {'pred':>5} {'W':>5} {'Wh':>6} {'pred s':>7} {'err %':>6}")
    for r in rows:
        print(f"{r['model']:<34} {r['kind']:<14} {_fmt(r['width'], 3):>6} "
              f"{_fmt(r['test_accuracy']):>6} {_fmt(r['test_f1']):>6} {_fmt(r['test_auc'], 4):>6} "
              f"{_fmt(r['train_s_epoch'], 1):>8} {_fmt(r['ips'], 0):>6} {_fmt(r['peak_gb'], 2):>5} {_fmt(r['pred_vram_gb'], 2):>5} "
              f"{_fmt(r['power_w'], 0):>5} {_fmt(r['energy_wh_epoch'], 2):>6} "
              f"{_fmt(r['pred_train_s_epoch'], 1):>7} {_fmt(r['err_pct'], 1):>6}")


def paired_differences(rows: list[dict], metric: str = "test_accuracy") -> dict[float, list[float]]:
    """Per width, the joint model minus the standalone network of that width, one value per seed
    (same seed, same GPU)."""
    value = {(r["seed"], r["kind"], r["width"]): r[metric] for r in rows
             if r["kind"] in (JOINT_KIND, STANDALONE_KIND)}
    out: dict[float, list[float]] = {}
    for (seed, kind, width), v in sorted(value.items()):
        other = value.get((seed, STANDALONE_KIND, width))
        if kind == JOINT_KIND and other is not None and not math.isnan(v) and not math.isnan(other):
            out.setdefault(width, []).append(v - other)
    return out


def print_summary(rows: list[dict]) -> None:
    """Quality by width over the seeds (mean and range of joint − standalone) and the errors of
    the joint epoch."""
    seeds = sorted({r["seed"] for r in rows})
    print(f"\nSemillas: {seeds}")
    print("accuracy y AUC de test (%), media [mín; máx] entre semillas")
    for kind in (STANDALONE_KIND, JOINT_KIND):
        for w in FFN_WIDTHS:
            sel = [r for r in rows if r["kind"] == kind and r["width"] == w]
            acc = [100 * r["test_accuracy"] for r in sel]
            auc = [100 * r["test_auc"] for r in sel]
            if acc and not any(math.isnan(v) for v in acc + auc):
                print(f"  {kind:<14} {w:<6g} acc {statistics.fmean(acc):.2f} "
                      f"[{min(acc):.2f}; {max(acc):.2f}]  AUC {statistics.fmean(auc):.2f} "
                      f"[{min(auc):.2f}; {max(auc):.2f}]")
    for metric, scale in (("test_accuracy", 100), ("test_auc", 100)):
        diffs = paired_differences(rows, metric)
        print(f"{metric}: conjunto − independiente (puntos), media [mín; máx]")
        for w, d in diffs.items():
            print(f"  ancho {w:<5g} {scale * statistics.fmean(d):+6.2f} "
                  f"[{scale * min(d):+.2f}; {scale * max(d):+.2f}]  n={len(d)}")
    for kind in (FROM_MEASURED, FROM_MEASURED_NO_X, JOINT_KIND):
        errs = [r["err_pct"] for r in rows if r["kind"] == kind and r["width"] in ("", 1.0)]
        if errs:
            print(f"error de la época conjunta ({kind}): " + ", ".join(f"{e:+.1f} %" for e in errs))


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: _fmt(r[k], 4) if isinstance(r[k], float) else r[k]
                             for k in FIELDS})


def data_path(gpu_name: str) -> Path:
    return DATA / f"matvit_conjunto_{GPU_TAGS.get(gpu_name, 'gpu')}.csv"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("root", type=Path, help="carpeta con una subcarpeta por modelo "
                                           "(logs/<env>/medmnist_path/single)")
    p.add_argument("--gpu", required=True, choices=sorted(GPU_TAGS),
                   help="GPU de los runs (nombre de GPU_TABLE)")
    p.add_argument("--seeds", type=int, nargs="+", default=[DEFAULT_RUN_SEED],
                   help="semillas de los runs (una tanda completa por semilla)")
    p.add_argument("--write", action="store_true",
                   help="escribir docs/research/datos/matvit_conjunto_<gpu>.csv")
    args = p.parse_args(argv)
    rows = [r for seed in args.seeds for r in build_rows(args.root, args.gpu, seed)]
    print_report(rows)
    print_summary(rows)
    if args.write:
        write_rows(rows, data_path(args.gpu))
        print(f"\nEscrito {data_path(args.gpu).relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
