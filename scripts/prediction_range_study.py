"""How much the predictor errs on the real runs, as a range that can be shown with a prediction.

    python scripts/prediction_range_study.py collect [--root .]   # logs/ -> CSV
    python scripts/prediction_range_study.py report               # CSV -> constants and checks

``collect`` writes *measured / predicted* epoch time (``src/api/predictor_runs.py``, the comparison
of *Predictor → How accurate*) of every finished run. ``report`` keeps one ratio per setup (the
median of its repetitions: twenty seeds of one network are not twenty tests), leaves out the runs
with ``--inspect grad-monitor`` and prints, by origin of the throughput, the range of
``src/prediction_range.py`` and how often it holds what it was not made with: each dataset, network
and GPU left out in turn. ``docs/performance_model.md`` §11.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.performance_model import THROUGHPUT_MFU, THROUGHPUT_THREE_TERM  # noqa: E402
from src.prediction_range import COVERAGE, STRATEGIES, quantile_range  # noqa: E402

OUT = ROOT / "docs/research/datos/error_predictor_runs.csv"
SETUP = ("gpu", "n_gpus", "strategy", "dataset", "model", "precision", "batch_per_gpu", "img_size")
FIELDS = ["run", *SETUP, "throughput", "grad_monitor", "predicted_s", "measured_s"]
HEAVY = "grad-monitor"


def collect(root: Path) -> list[dict]:
    from src.api.predictor_runs import RunEngine
    from src.api.profiles import ProfileStore
    from src.api.service import RunStore
    from src.run_manifest import read_manifest

    store = RunStore(root)
    engine = RunEngine(store, ProfileStore())
    engine.compute_pending()
    runs = {r.run_id: r for r in store.runs()}
    rows = []
    for p in engine.snapshot().records:
        run = runs[p.run_id]
        if not p.predicted_s or not p.measured_s:
            continue
        command = str((read_manifest(run.manifest_path) or {}).get("command") or "")
        rows.append({"run": p.run_id, "gpu": p.gpu, "n_gpus": p.n_gpus, "strategy": run.mode, "dataset": run.dataset,
                     "model": run.model, "precision": run.precision or "fp32", "batch_per_gpu": p.batch_per_gpu,
                     "img_size": p.img_size, "throughput": p.throughput, "grad_monitor": int(HEAVY in command),
                     "predicted_s": f"{p.predicted_s:.2f}", "measured_s": f"{p.measured_s:.2f}"})
    return sorted(rows, key=lambda r: (r["gpu"], r["dataset"], r["model"], r["run"]))


def setups(rows: list[dict], throughput: str) -> list[dict]:
    """One row per different setup with the median ``ratio`` of its runs."""
    found = defaultdict(list)
    for r in rows:
        if r["throughput"] == throughput and r["strategy"] in STRATEGIES and not int(r["grad_monitor"]):
            found[tuple(str(r[k]) for k in SETUP)].append(float(r["measured_s"]) / float(r["predicted_s"]))
    return [{**dict(zip(SETUP, key)), "ratio": statistics.median(v), "runs": len(v)} for key, v in found.items()]


def network(model: str) -> str:
    """Without the tag of its weights: the same cost."""
    return model.split(".", 1)[0]


def left_out(found: list[dict], field: str) -> tuple[float, dict[str, tuple[int, int]]]:
    """Share of setups inside the range made without their own ``field``, and the hits of each value."""
    value = (lambda s: network(s[field])) if field == "model" else (lambda s: s[field])
    hits = {}
    for v in sorted({value(s) for s in found}):
        others = [s["ratio"] for s in found if value(s) != v]
        if len(others) < 2:
            continue
        low, high = quantile_range(others)
        own = [s["ratio"] for s in found if value(s) == v]
        hits[v] = (sum(low <= r <= high for r in own), len(own))
    return sum(h for h, _ in hits.values()) / max(1, sum(n for _, n in hits.values())), hits


def report(rows: list[dict]) -> None:
    heavy = [float(r["measured_s"]) / float(r["predicted_s"]) for r in rows if int(r["grad_monitor"])]
    print(f"{len(rows)} runs; con --inspect {HEAVY}: {len(heavy)}, de x{min(heavy):.1f} a x{max(heavy):.1f}")
    for throughput in (THROUGHPUT_THREE_TERM, THROUGHPUT_MFU):
        found = setups(rows, throughput)
        ratios = [s["ratio"] for s in found]
        low, high = quantile_range(ratios)
        inside = sum(low <= r <= high for r in ratios)
        print(f"\n{throughput}: {len(found)} configuraciones ({sum(s['runs'] for s in found)} runs)")
        print(f"  rango del {COVERAGE:.0%}: x{low:.3f} a x{high:.3f}; mediana x{statistics.median(ratios):.2f}; "
              f"extremos x{min(ratios):.2f} y x{max(ratios):.2f}; dentro {inside}/{len(ratios)}")
        for field, name in (("model", "otra red"), ("gpu", "otra GPU"), ("dataset", "otro dataset")):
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
