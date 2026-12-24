"""How much the predictor errs on the real runs, as a range that can be shown with a prediction.

    python scripts/prediction_range_study.py collect [--root .]   # logs/ -> CSV
    python scripts/prediction_range_study.py report               # CSV -> constants and checks

``collect`` writes *measured / predicted* epoch time (``src/api/predictor_runs.py``, the comparison
of *Predictor → How accurate*) of every finished run in git, with what the predictor does not
count in ``uncounted``. ``report`` keeps the runs that the range is for (``src/prediction_range.py``,
``backed``), one ratio per setup (the median of its repetitions: twenty seeds of one network are not
twenty tests), and prints the range and how often it holds what it was not made with: each dataset,
network and GPU left out in turn. ``docs/performance_model.md`` §11.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.performance_model import THROUGHPUT_THREE_TERM  # noqa: E402
from src.prediction_range import COVERAGE, JOINT_MODELS, RANGES, backed, quantile_range  # noqa: E402

OUT = ROOT / "docs/research/datos/error_predictor_runs.csv"
SETUP = ("gpu", "n_gpus", "strategy", "dataset", "model", "precision", "batch_per_gpu", "img_size")
FIELDS = ["run", *SETUP, "n_train", "throughput", "bottleneck", "uncounted", "predicted_s", "measured_s"]
DEEP, COLOR, CHECKPOINTING, JOINT = "deep", "color_jitter", "grad_checkpointing", "joint"
HOOKED = ("grad-monitor", "batch-table", "anomalies")          # ``--inspect`` options that hook every module


def uncounted(run, manifest: dict, grad_checkpointing: bool) -> str:
    """What the run did that the predictor leaves out, or empty."""
    command = str(manifest.get("command") or "")
    if run.trace_mode == "deep" or any(option in command for option in HOOKED):
        return DEEP
    config = manifest.get("config") or {}
    if (config.get("data") or {}).get("color_jitter"):
        return COLOR
    if grad_checkpointing:
        return CHECKPOINTING
    return JOINT if run.model in JOINT_MODELS else ""


def tracked(root: Path) -> set[str]:
    """Logs in git: a run that its author has not published stays out of the data."""
    out = subprocess.run(["git", "ls-files", "-z", "logs"], cwd=root, capture_output=True, text=True, check=True)
    return {str((root / f).resolve()) for f in out.stdout.split("\0") if f}


def collect(root: Path) -> list[dict]:
    from src.api.predictor_runs import RunEngine
    from src.api.profiles import ProfileStore
    from src.api.service import RunStore
    from src.run_manifest import read_manifest

    store = RunStore(root)
    engine = RunEngine(store, ProfileStore())
    engine.compute_pending()
    published, runs = tracked(root), {r.run_id: r for r in store.runs()}
    rows = []
    for p in engine.snapshot().records:
        run = runs[p.run_id]
        if not p.predicted_s or not p.measured_s or str(run.log_path.resolve()) not in published:
            continue
        found = engine.check(run)
        why = uncounted(run, read_manifest(run.manifest_path) or {}, found.inputs.grad_checkpointing)
        rows.append({"run": p.run_id, "gpu": p.gpu, "n_gpus": p.n_gpus, "strategy": run.mode, "dataset": run.dataset,
                     "model": network(run.model), "precision": run.precision or "fp32",
                     "batch_per_gpu": p.batch_per_gpu, "img_size": p.img_size, "n_train": p.n_train,
                     "throughput": p.throughput, "bottleneck": found.estimate.bottleneck, "uncounted": why,
                     "predicted_s": f"{p.predicted_s:.2f}", "measured_s": f"{p.measured_s:.2f}"})
    return sorted(rows, key=lambda r: (r["gpu"], r["dataset"], r["model"], r["run"]))


def ratio(row: dict) -> float:
    return float(row["measured_s"]) / float(row["predicted_s"])


def setups(rows: list[dict], precision: str) -> list[dict]:
    """One row per different setup that the range is for, with the median ``ratio`` of its runs."""
    found = defaultdict(list)
    for r in rows:
        if r["precision"] == precision and r["throughput"] == THROUGHPUT_THREE_TERM and not r["uncounted"] and backed(
                r["gpu"], r["strategy"], int(r["n_gpus"]), r["bottleneck"], int(r["n_train"]), r["model"], precision,
                int(r["batch_per_gpu"])):
            found[tuple(str(r[k]) for k in SETUP)].append(ratio(r))
    return [{**dict(zip(SETUP, key)), "ratio": statistics.median(v), "runs": len(v)} for key, v in found.items()]


def network(model: str) -> str:
    """Without the tag of its weights, which costs the same; the width of a nested network (``.ffn12``) stays."""
    base, _, tag = model.partition(".")
    return model if tag.startswith("ffn") else base


def left_out(found: list[dict], field: str) -> tuple[float, dict[str, tuple[int, int]]]:
    """Share of setups inside the range made without their own ``field``, and the hits of each value."""
    # The subsets of MedMNIST are one collection: the same images of 28 px read from memory.
    value = (lambda s: s[field].split("_")[0]) if field == "dataset" else (lambda s: s[field])
    hits = {}
    for v in sorted({value(s) for s in found}):
        others = [s["ratio"] for s in found if value(s) != v]
        if len(others) < 2:
            continue
        low, high = quantile_range(others)
        own = [s["ratio"] for s in found if value(s) == v]
        hits[v] = (sum(low <= r <= high for r in own), len(own))
    return sum(h for h, _ in hits.values()) / max(1, sum(n for _, n in hits.values())), hits


def mean_error(found: list[dict], gpu: str) -> float:
    """Mean of ``|predicted / measured - 1|`` over the setups of a GPU (what *Lanzar* shows)."""
    return statistics.fmean(abs(1 / s["ratio"] - 1) for s in found if s["gpu"] == gpu)


def report(rows: list[dict]) -> None:
    print(f"{len(rows)} runs")
    for why in (DEEP, COLOR, CHECKPOINTING, JOINT):
        own = [ratio(r) for r in rows if r["uncounted"] == why]
        print(f"  con {why}: {len(own)}, de x{min(own):.2f} a x{max(own):.2f}")
    for precision in RANGES:
        found = setups(rows, precision)
        ratios = [s["ratio"] for s in found]
        if len(ratios) < 2:
            print(f"\n{precision}: {len(ratios)} configuraciones, sin rango")
            continue
        low, high = quantile_range(ratios)
        inside = sum(low <= r <= high for r in ratios)
        print(f"\n{precision}: {len(found)} configuraciones ({sum(s['runs'] for s in found)} runs)")
        print(f"  rango del {COVERAGE:.0%}: x{low:.3f} a x{high:.3f}; mediana x{statistics.median(ratios):.2f}; "
              f"extremos x{min(ratios):.2f} y x{max(ratios):.2f}; dentro {inside}/{len(ratios)}")
        for gpu in sorted({s["gpu"] for s in found}):
            print(f"  error medio en {gpu}: {mean_error(found, gpu):.1%}")
        for field, name in (("model", "otra red"), ("gpu", "sin los runs de su GPU"), ("dataset", "otro dataset")):
            share, hits = left_out(found, field)
            print(f"  {name}: {share:.0%}   " + ", ".join(f"{v} {h}/{n}" for v, (h, n) in hits.items() if h < n))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("collect", "report"))
    ap.add_argument("--root", type=Path, default=ROOT, help="folder with logs/")
    ap.add_argument("--data", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.what == "collect":
        rows = collect(args.root)
        with args.data.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} runs en {args.data}")
    else:
        with args.data.open(encoding="utf-8") as f:
            report(list(csv.DictReader(f)))


if __name__ == "__main__":
    main()
