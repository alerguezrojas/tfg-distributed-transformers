"""Training speed in full precision (fp32) as the trainings run it, and the fit of the predictor.

    python scripts/fp32_throughput_study.py measure     # GPU -> CSV, a few minutes
    python scripts/fp32_throughput_study.py report      # CSV -> coefficients and errors

``measure`` times optimizer steps on synthetic batches with cuDNN in deterministic mode, which is how
a run with a seed trains (``src/training/reproducibility.py``), and again without it: in fp32 the
deterministic kernels of the large depthwise convolutions (ConvNeXt) are over twice as slow.
``report`` fits ``t = a·F + b·A + d/B`` (``THROUGHPUT_FITS_FP32``) on the deterministic speeds without
ConvNeXt, which is slower than any of the three fits and by no single factor, and on the fp32 sweeps of the V100 and the T4, which
are not deterministic. It minimises the relative error: leaving each network out, 12 % instead of the
16 % of plain least squares on the 3060 Ti. ``docs/performance_model.md`` §8.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analysis.throughput_model import (  # noqa: E402
    fit_with_step_cost, leave_one_group_out, predict_ips, relative_errors)

DATA = ROOT / "docs/research/datos/throughput_fp32_determinista_3060ti.csv"
FEATURES = ROOT / "docs/research/datos/rasgos_arquitecturas.csv"
#: fp32 sweeps of the other GPUs (campaigns ``fp32_*``).
SWEEPS = {"Tesla V100": ROOT / "logs/verode/benchmark/throughput_v100_26112026.csv",
          "Tesla T4": ROOT / "logs/kaggle/benchmark/throughput_t4_24112026.csv"}
CONVNEXT = "convnext"
FIELDS = ("gpu", "model", "img_size", "batch", "deterministic", "train_ips", "gflops_fwd", "saved_gb")
#: (image side, batches): what fits in 8 GB; a batch that does not is skipped.
POINTS = ((224, (8, 16, 32, 64)), (384, (8, 16)), (512, (4, 8)))
MODELS = ("vit_small_patch16_224", "vit_base_patch16_224", "deit3_small_patch16_224", "eva02_small_patch14_224",
          "swin_tiny_patch4_window7_224", "resnet50", "efficientnet_b0", "tf_efficientnetv2_s", "convnext_tiny",
          "convnext_small")
WARMUP, STEPS = 3, 6


def _speed(model, batch: int, side: int, deterministic: bool) -> float:
    import torch
    torch.backends.cudnn.deterministic = deterministic
    x, y = torch.randn(batch, 3, side, side, device="cuda"), torch.zeros(batch, dtype=torch.long, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    start = 0.0
    for step in range(WARMUP + STEPS):
        if step == WARMUP:
            torch.cuda.synchronize()
            start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    torch.cuda.synchronize()
    return batch * STEPS / (time.perf_counter() - start)


def measure(out: Path) -> None:
    import torch
    from src.model_profile import resolve_model_spec, saved_activation_gb
    from src.models.vit import build_model
    from src.performance_model import gpu_spec

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    gpu, rows = gpu_spec(torch.cuda.get_device_name(0)).name, []
    for name in MODELS:
        for side, batches in POINTS:
            flops, saved = resolve_model_spec(name, 3, 7, side).gflops_fwd, saved_activation_gb(name, 3, 7, side)
            model = build_model(model_name=name, num_classes=7, pretrained=False, img_size=side).cuda().train()
            for batch in batches:
                for deterministic in (True, False):
                    try:
                        speed = _speed(model, batch, side, deterministic)
                    except torch.cuda.OutOfMemoryError:
                        break
                    finally:
                        torch.cuda.empty_cache()
                    rows.append((gpu, name, side, batch, int(deterministic), f"{speed:.1f}",
                                 f"{flops:.3f}", f"{saved:.4f}"))
                    print(*rows[-1], flush=True)
            del model
    with out.open("w", newline="", encoding="utf-8") as f:  # NOSONAR: the file its user names, on their machine
        csv.writer(f, lineterminator="\n").writerows([FIELDS, *rows])


def _rows(file: Path) -> list[dict]:
    with file.open(encoding="utf-8") as f:  # NOSONAR: the file its user names, on their machine
        return list(csv.DictReader(f))


def sweep(gpu: str) -> list[dict]:
    """The fp32 points of another GPU, with the features of each network at that resolution."""
    known = {(r["model"], r["img_size"]): r for r in _rows(FEATURES)}
    found = []
    for r in _rows(SWEEPS[gpu]):
        features = known.get((r["model"].split(".")[0], r["img_size"]))
        if r["precision"] == "fp32" and features and float(r["train_ips"] or 0) > 0:
            found.append({**r, "model": features["model"], "gflops_fwd": features["gflops_fwd"],
                          "saved_gb": features["saved_gb"]})
    return found


def columns(rows: list[dict]) -> tuple[np.ndarray, ...]:
    return tuple(np.array([float(r[k]) for r in rows]) for k in ("gflops_fwd", "saved_gb", "train_ips", "batch"))


def fit(rows: list[dict]) -> tuple[float, float, float]:
    """The coefficients of a GPU, without ConvNeXt."""
    data = columns([r for r in rows if not r["model"].startswith(CONVNEXT)])
    return fit_with_step_cost(*data, np.ones(len(data[0])), relative=True)


def slowdown(rows: list[dict], coefficients: tuple[float, float, float]) -> list[float]:
    """Measured time over the one of the fit, for every ConvNeXt point."""
    f, s, ips, batch = columns([r for r in rows if r["model"].startswith(CONVNEXT)])
    a, b, d = coefficients
    return list(predict_ips(a, b, f, s, d, batch) / ips)


def report(rows: list[dict]) -> None:
    trained = [r for r in rows if r["deterministic"] == "1"]
    for gpu, points in (("RTX 3060 Ti", trained), *((g, sweep(g)) for g in SWEEPS)):
        kept = [r for r in points if not r["model"].startswith(CONVNEXT)]
        a, b, d = fit(points)
        f, s, ips, batch = columns(kept)
        inside = np.abs(relative_errors(predict_ips(a, b, f, s, d, batch), ips))
        out = np.abs(leave_one_group_out(f, s, ips, batch, np.ones(len(kept)), [r["model"] for r in kept],
                                         relative=True))
        slow = slowdown(points, (a, b, d))
        print(f"{gpu}: {len(kept)} puntos, a={a:.4e} b={b:.4e} d={d * 1e3:.2f} ms; error medio {inside.mean():.0%} "
              f"(máx. {inside.max():.0%}), dejando fuera cada red {out.mean():.0%}")
        print(f"  ConvNeXt, tiempo medido / ajuste: mediana x{statistics.median(slow):.2f} "
              f"(de x{min(slow):.2f} a x{max(slow):.2f}, {len(slow)} puntos)")
    free = {(r["model"], r["img_size"], r["batch"]): float(r["train_ips"]) for r in rows if r["deterministic"] == "0"}
    print("Lo que cuesta el modo determinista (tiempo con / sin):")
    for name in MODELS:
        cost = [free[k] / float(r["train_ips"]) for r in trained
                if r["model"] == name and (k := (r["model"], r["img_size"], r["batch"])) in free]
        print(f"  {name}: de x{min(cost):.2f} a x{max(cost):.2f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("measure", "report"))
    ap.add_argument("--data", type=Path, default=DATA)
    args = ap.parse_args(argv)
    if args.what == "measure":
        measure(args.data)
    else:
        report(_rows(args.data))


if __name__ == "__main__":
    main()
