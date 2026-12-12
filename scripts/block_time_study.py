"""Block-by-block check of the three-term throughput model against x-ray steps.

For every run with ``step_*.npz`` (``--xray``) under the given log folders: the median per-block
forward + backward of the captured steps (the first epoch is left out: warm-up), next to
``a·F + b·A`` with the GPU's ``THROUGHPUT_FITS`` and each block's own GFLOPs and saved GB
(``src.model_profile.block_costs``). Also the whole step against ``a·F + b·A + d/B`` and how much
slower the measured step is than an ordinary one (hooks leaving the GPU idle).

    uv run python scripts/block_time_study.py logs/local/medmnist_derma/single --markdown
    uv run python scripts/block_time_study.py logs/local/medmnist_derma/single --csv out.csv

docs/performance_model.md §9 explains the method and the results.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.block_time import (compare_blocks, hook_gap, median_step,  # noqa: E402
                                     predict_step_ms)
from src.performance_model import THROUGHPUT_FITS, gpu_spec  # noqa: E402

SKIP_EPOCHS = 1      # the first epoch's step carries the warm-up (allocator, cuDNN autotune)


def find_runs(roots: list[Path]) -> list[Path]:
    """Manifests ``run_<stamp>.json`` whose ``inspect_<stamp>/`` holds step files."""
    out = []
    for root in roots:
        for manifest in sorted(root.rglob("run_*.json")):
            stamp = manifest.stem.removeprefix("run_")
            if any((manifest.parent / f"inspect_{stamp}").glob("step_*.npz")):
                out.append(manifest)
    return out


def epoch_rates(events: Path, epochs: set[int]) -> tuple[float, float]:
    """Median ``samples_per_s`` and ``data_wait_frac`` of the training part of those epochs."""
    sps, wait = [], []
    if events.exists():
        for line in events.read_text().splitlines():
            ev = json.loads(line)
            if ev.get("type") == "epoch_end" and ev.get("epoch") in epochs:
                train = ev.get("train", {})
                sps.append(float(train.get("samples_per_s", float("nan"))))
                wait.append(float(train.get("data_wait_frac", 0.0)))
    if not sps:
        return float("nan"), 0.0
    return float(np.nanmedian(sps)), float(np.nanmedian(wait))


def study_run(manifest: Path) -> dict | None:
    from src.model_profile import block_costs

    run = json.loads(manifest.read_text())
    stamp = manifest.stem.removeprefix("run_")
    cfg = run.get("config", {})
    model = cfg.get("model", {}).get("name") or run.get("model")
    batch = int(cfg.get("training", {}).get("batch_size", 0))
    precision = cfg.get("training", {}).get("precision", "fp32")
    devices = run.get("env", {}).get("devices") or []
    gpu = gpu_spec(devices[0]) if devices else None
    fit = THROUGHPUT_FITS.get(gpu.name) if gpu else None
    if fit is None or precision != "amp" or batch <= 0:
        print(f"skip {stamp} {model}: needs AMP and a GPU with a throughput fit", file=sys.stderr)
        return None

    steps, epochs = [], set()
    for path in sorted((manifest.parent / f"inspect_{stamp}").glob("step_*.npz")):
        z = dict(np.load(path))
        epoch = int(z["epoch"])
        if epoch > SKIP_EPOCHS:
            steps.append(z)
            epochs.add(epoch)
    if not steps:
        return None
    times = median_step(steps, batch)
    costs, outside = block_costs(model, num_classes=len(run.get("classes") or []) or 1000)
    if [c.name for c in costs] != times.blocks:
        print(f"skip {stamp} {model}: blocks differ from the profile", file=sys.stderr)
        return None
    cmp = compare_blocks(times, [c.gflops for c in costs], [c.saved_gb for c in costs],
                         fit.a_s_per_gflop, fit.b_s_per_gb)
    total_f = sum(c.gflops for c in costs) + outside.gflops
    total_a = sum(c.saved_gb for c in costs) + outside.saved_gb
    step_pred = predict_step_ms(fit.a_s_per_gflop, fit.b_s_per_gb, fit.d_s_per_step,
                                total_f, total_a, batch)
    sps, wait = epoch_rates(manifest.parent / f"events_{stamp}.jsonl", epochs)
    return {"run": stamp, "model": model, "batch": batch, "gpu": gpu.name, "steps": times.n_steps,
            "times": times, "cmp": cmp, "costs": costs,
            "step_ms": times.step_ms, "step_pred_ms": step_pred,
            "ordinary_step_ms": 1e3 * batch * (1 - wait) / sps if sps > 0 else float("nan"),
            "hook_gap": hook_gap(times.step_ms, batch, sps, wait)}


def _pct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{100 * x:+.0f} %"


def print_markdown(results: list[dict]) -> None:
    print("| Modelo | Lote | Pasos | Bloques: medido ms/img | Predicho | Error suma | Error de forma | bwd/fwd | Paso sin medida / normal |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        c = r["cmp"]
        print(f"| {r['model']} | {r['batch']} | {r['steps']} | {np.nansum(c.measured_ms):.3f} | "
              f"{np.nansum(c.predicted_ms):.3f} | {_pct(c.sum_error)} | {100 * c.shape_error:.0f} % | "
              f"{c.bwd_over_fwd:.2f} | {_pct(r['hook_gap'])} |")
    for r in results:
        c = r["cmp"]
        print(f"\n**{r['model']}, lote {r['batch']}** (run `{r['run']}`): paso medido sin la medida "
              f"{r['step_ms']:.1f} ms, normal {r['ordinary_step_ms']:.1f} ms, predicho {r['step_pred_ms']:.1f} ms.\n")
        print("| Bloque | GFLOPs | GB guardados | Medido ms/img | Predicho | Medido/predicho |")
        print("|---|---|---|---|---|---|")
        for name, cost, m, p, q in zip(c.blocks, r["costs"], c.measured_ms, c.predicted_ms, c.ratio):
            print(f"| `{name.removeprefix('backbone.')}` | {cost.gflops:.3f} | {cost.saved_gb:.4f} | "
                  f"{m:.4f} | {p:.4f} | {q:.2f} |")


def write_csv(results: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "model", "batch", "gpu", "steps", "block", "gflops", "saved_gb",
                    "fwd_ms_batch", "bwd_ms_batch", "measured_ms_img", "predicted_ms_img"])
        for r in results:
            t, c = r["times"], r["cmp"]
            for i, name in enumerate(c.blocks):
                w.writerow([r["run"], r["model"], r["batch"], r["gpu"], r["steps"], name,
                            f"{r['costs'][i].gflops:.6f}", f"{r['costs'][i].saved_gb:.6f}",
                            f"{t.fwd_ms[i]:.4f}", f"{t.bwd_ms[i]:.4f}",
                            f"{c.measured_ms[i]:.5f}", f"{c.predicted_ms[i]:.5f}"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("roots", nargs="+", type=Path, help="log folders to search for x-ray runs")
    ap.add_argument("--markdown", action="store_true", help="print the tables in Markdown")
    ap.add_argument("--csv", type=Path, help="write the per-block rows to this CSV")
    args = ap.parse_args(argv)
    results = [r for m in find_runs(args.roots) if (r := study_run(m)) is not None]
    if not results:
        print("no x-ray runs with AMP on a GPU with a throughput fit", file=sys.stderr)
        return 1
    if args.csv:
        write_csv(results, args.csv)
    if args.markdown or not args.csv:
        print_markdown(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
