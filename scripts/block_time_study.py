"""Block-by-block check of the three-term throughput model against x-ray steps.

For every run with ``step_*.npz`` (``--xray``) under the given log folders: the median per-block
forward + backward of the captured steps (the first epoch is left out: warm-up), next to
``a·F + b·A`` with the GPU's ``THROUGHPUT_FITS`` and each block's own GFLOPs and saved GB
(``src.model_profile.block_costs``). Also the whole step against ``a·F + b·A + d/B`` and against a
clean step of the same model and batch measured with ``paravit benchmark`` (no monitor, no hooks:
``--reference``), and whether each configuration was one of the points the GPU's fit was
calibrated on (``--fit-data``): those are in-sample for the whole step.

    uv run python scripts/block_time_study.py logs/local/medmnist_derma/single --markdown
    uv run python scripts/block_time_study.py logs/local/medmnist_derma/single --csv blocks.csv \
        --summary-csv runs.csv      # both written to docs/research/datos/

docs/performance_model.md §9 explains the method and the results.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.block_time import (compare_blocks, leaf_share, median_step,  # noqa: E402
                                     predict_step_ms, step_vs_reference)
from src.performance_model import THROUGHPUT_FITS, gpu_spec  # noqa: E402

SKIP_EPOCHS = 1      # the first epoch's step carries the warm-up (allocator, cuDNN autotune)
DEFAULT_IMG_SIZE = 224
REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "docs" / "research" / "datos"
DEFAULT_REFERENCE = DATA / "paso_limpio_3060ti.csv"
DEFAULT_FIT_DATA = DATA / "throughput_arquitecturas_amp.csv"


def data_file(value: str) -> Path:
    """A file of ``docs/research/datos/`` given by its name: the study reads its references and
    writes its tables there and nowhere else (any folder in ``value`` is dropped)."""
    name = os.path.basename(value)
    if not name or name in (".", ".."):
        raise argparse.ArgumentTypeError(f"{value!r} is not a file name")
    return DATA / name


def base_name(model: str) -> str:
    """timm name without the pretrained tag (``convnext_tiny.fb_in22k`` -> ``convnext_tiny``)."""
    return model.split(".", 1)[0]


def load_reference(path: Path) -> dict[tuple[str, str, int], float]:
    """Clean step in ms per (gpu, model, batch) from a CSV with ``gpu,model,batch,step_ms``
    (``#`` lines are comments). The GPU is part of the key so that runs of another GPU never
    meet the steps of this one."""
    if not path.exists():
        return {}
    rows = csv.DictReader(line for line in path.read_text().splitlines() if not line.startswith("#"))
    return {(r["gpu"], base_name(r["model"]), int(r["batch"])): float(r["step_ms"]) for r in rows}


def load_fit_points(path: Path) -> set[tuple[str, str, int, int]]:
    """(gpu, model, img_size, batch) of the benchmark points the throughput fits come from."""
    if not path.exists():
        return set()
    with path.open() as f:
        return {(r["gpu"], base_name(r["model"]), int(r["img_size"]), int(r["batch"]))
                for r in csv.DictReader(f)}


def fit_status(points: set, gpu: str, model: str, batch: int,
               img_size: int = DEFAULT_IMG_SIZE) -> str:
    """``in``: that exact point calibrated the fit; ``model``: the architecture did, at another
    batch; ``out``: neither."""
    m = base_name(model)
    if (gpu, m, img_size, batch) in points:
        return "in"
    if any(p[0] == gpu and p[1] == m and p[2] == img_size for p in points):
        return "model"
    return "out"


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


def study_run(manifest: Path, reference: dict, fit_points: set) -> dict | None:
    from src.model_profile import block_costs

    run = json.loads(manifest.read_text())
    stamp = manifest.stem.removeprefix("run_")
    cfg = run.get("config", {})
    model = cfg.get("model", {}).get("name") or run.get("model")
    batch = int(cfg.get("training", {}).get("batch_size", 0))
    precision = cfg.get("training", {}).get("precision", "fp32")
    img_size = int(cfg.get("model", {}).get("img_size") or DEFAULT_IMG_SIZE)
    devices = run.get("env", {}).get("devices") or []
    gpu = gpu_spec(devices[0]) if devices else None
    fit = THROUGHPUT_FITS.get(gpu.name) if gpu else None
    if fit is None or precision != "amp" or batch <= 0:
        print(f"skip {stamp} {model}: needs AMP and a GPU with a throughput fit", file=sys.stderr)
        return None

    steps, epochs, seen = [], set(), 0
    for path in sorted((manifest.parent / f"inspect_{stamp}").glob("step_*.npz")):
        z = dict(np.load(path))
        seen += 1
        epoch = int(z["epoch"])
        if epoch > SKIP_EPOCHS:
            steps.append(z)
            epochs.add(epoch)
    if not steps:
        print(f"skip {stamp} {model}: its {seen} step(s) are all from the first "
              f"{SKIP_EPOCHS} epoch(s) (warm-up)", file=sys.stderr)
        return None
    times = median_step(steps, batch)
    costs, outside = block_costs(model, num_classes=len(run.get("classes") or []) or 1000,
                                 img_size=img_size)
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
    ref = reference.get((gpu.name, base_name(model), batch), float("nan"))
    errors = cmp.block_errors
    return {"run": stamp, "model": model, "batch": batch, "gpu": gpu.name, "steps": times.n_steps,
            "times": times, "cmp": cmp, "costs": costs,
            "img_size": img_size, "fit": fit_status(fit_points, gpu.name, model, batch, img_size),
            "step_ms": times.step_ms, "step_pred_ms": step_pred, "reference_ms": ref,
            # the epoch's own rate, with --monitor on: an upper bound for the step, not a reference
            "monitored_step_ms": 1e3 * batch * (1 - wait) / sps if sps > 0 else float("nan"),
            "step_vs_reference": step_vs_reference(times.step_ms, ref),
            "pred_vs_reference": step_vs_reference(step_pred, ref),
            "block_error_min": float(np.nanmin(errors)), "block_error_max": float(np.nanmax(errors)),
            "leaf_share": float(np.nanmedian(leaf_share(steps)))}


def _pct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{100 * x:+.0f} %"


FIT_LABEL = {"in": "sí", "model": "otro lote", "out": "no"}


def print_markdown(results: list[dict]) -> None:
    print("| Modelo | Lote | En el ajuste | Pasos | Bloques: medido ms/img | Predicho | Error suma | "
          "Error por bloque | Error de forma | bwd/fwd | Fuera de las hojas |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        c = r["cmp"]
        print(f"| {r['model']} | {r['batch']} | {FIT_LABEL[r['fit']]} | {r['steps']} | "
              f"{np.nansum(c.measured_ms):.3f} | {np.nansum(c.predicted_ms):.3f} | {_pct(c.sum_error)} | "
              f"{_pct(r['block_error_min'])} a {_pct(r['block_error_max'])} | "
              f"{100 * c.shape_error:.0f} % | {c.bwd_over_fwd:.2f} | {100 * r['leaf_share']:.0f} % |")
    print("\n| Modelo | Lote | En el ajuste | Paso limpio (benchmark) ms | Paso radiografía sin medida | "
          "Diferencia | Predicho | Error del predicho |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['model']} | {r['batch']} | {FIT_LABEL[r['fit']]} | {r['reference_ms']:.1f} | "
              f"{r['step_ms']:.1f} | {_pct(r['step_vs_reference'])} | {r['step_pred_ms']:.1f} | "
              f"{_pct(r['pred_vs_reference'])} |")
    for r in results:
        c = r["cmp"]
        print(f"\n**{r['model']}, lote {r['batch']}** (run `{r['run']}`)\n")
        print("| Bloque | GFLOPs | GB guardados | Medido ms/img | Predicho | Medido/predicho |")
        print("|---|---|---|---|---|---|")
        for name, cost, m, p, q in zip(c.blocks, r["costs"], c.measured_ms, c.predicted_ms, c.ratio):
            print(f"| `{name.removeprefix('backbone.')}` | {cost.gflops:.3f} | {cost.saved_gb:.4f} | "
                  f"{m:.4f} | {p:.4f} | {q:.2f} |")


def write_summary_csv(results: list[dict], path: Path) -> None:
    keys = ["run", "model", "batch", "img_size", "gpu", "fit", "steps", "reference_ms", "step_ms",
            "monitored_step_ms", "step_pred_ms", "step_vs_reference", "pred_vs_reference",
            "block_error_min", "block_error_max", "leaf_share"]
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(keys + ["sum_error", "shape_error", "bwd_over_fwd"])
        for r in results:
            c = r["cmp"]
            w.writerow([f"{r[k]:.4f}" if isinstance(r[k], float) else r[k] for k in keys]
                       + [f"{c.sum_error:.4f}", f"{c.shape_error:.4f}", f"{c.bwd_over_fwd:.4f}"])


def write_csv(results: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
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
    ap.add_argument("--csv", type=data_file, help="write the per-block rows to this file of docs/research/datos/")
    ap.add_argument("--summary-csv", type=data_file, help="write one row per run to this file of docs/research/datos/")
    ap.add_argument("--reference", type=data_file, default=DEFAULT_REFERENCE,
                    help="clean benchmark steps (gpu,model,batch,step_ms), a file of docs/research/datos/")
    ap.add_argument("--fit-data", type=data_file, default=DEFAULT_FIT_DATA,
                    help="benchmark points the throughput fits were calibrated on, a file of docs/research/datos/")
    args = ap.parse_args(argv)
    reference, points = load_reference(args.reference), load_fit_points(args.fit_data)
    results = [r for m in find_runs(args.roots) if (r := study_run(m, reference, points)) is not None]
    if not results:
        print("no x-ray runs with AMP on a GPU with a throughput fit", file=sys.stderr)
        return 1
    if args.csv:
        write_csv(results, args.csv)
    if args.summary_csv:
        write_summary_csv(results, args.summary_csv)
    if args.markdown or not (args.csv or args.summary_csv):
        print_markdown(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
