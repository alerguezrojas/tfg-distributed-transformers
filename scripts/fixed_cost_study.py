"""Fixed cost of a training step: one ``d`` per GPU or a cost per operation of each model?

The three-term model (docs/performance_model.md §8) charges every step the same fixed cost,
``t = a·F + b·A + d/B``. This study tries ``t = a·F + b·A + k·S/B``, with ``S`` the operations a
training step runs: ``src.model_profile.op_count`` (counted on CPU, no GPU needed) or the CUDA
kernels a step launches (``torch.profiler``). Checked on the calibration points of every GPU
(leaving out each architecture) and on architectures the fits never saw.

    python scripts/fixed_cost_study.py features   # F, A and ops per (model, size), CPU, slow
    python scripts/fixed_cost_study.py cuda        # CUDA kernels per step (torch.profiler, GPU)
    python scripts/fixed_cost_study.py compare     # the two forms, in and out of sample

Data in docs/research/datos/: ``throughput_arquitecturas_amp.csv`` (calibration),
``throughput_fuera_muestra_3060ti.csv`` (new architectures), ``rasgos_arquitecturas.csv`` and
``lanzamientos_cuda_3060ti.csv`` (written by the first two modes). Results in §8.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.throughput_model import (fit_with_step_cost,  # noqa: E402
                                           leave_one_group_out, relative_errors)

DATA = Path(__file__).resolve().parent.parent / "docs" / "research" / "datos"
CALIBRATION = DATA / "throughput_arquitecturas_amp.csv"
OUT_OF_SAMPLE = DATA / "throughput_fuera_muestra_3060ti.csv"
FEATURES = DATA / "rasgos_arquitecturas.csv"
CUDA_LAUNCHES = DATA / "lanzamientos_cuda_3060ti.csv"
GPUS = ("RTX 3060 Ti", "Tesla T4", "Tesla V100")
NUM_CLASSES = 6
LAUNCH_EVENTS = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx")


def base_name(model: str) -> str:
    """timm name without the pretrained tag."""
    return model.split(".", 1)[0]


def read_points(path: Path, gpu: str | None = None) -> list[dict]:
    with path.open(newline="") as f:
        return [r for r in csv.DictReader(f) if gpu is None or r["gpu"] == gpu]


def read_features(path: Path = FEATURES) -> dict[tuple[str, int], tuple[float, float, int]]:
    """``{(base model, size): (forward GFLOPs, saved GB, ops)}`` per image."""
    with path.open(newline="") as f:
        return {(r["model"], int(r["img_size"])): (float(r["gflops_fwd"]), float(r["saved_gb"]), int(r["ops"]))
                for r in csv.DictReader(f)}


def read_launches(path: Path = CUDA_LAUNCHES) -> dict[str, int]:
    """``{base model: CUDA kernels one training step launches}`` (RTX 3060 Ti, ``cuda`` mode)."""
    with path.open(newline="") as f:
        return {r["model"]: int(r["launches"]) for r in csv.DictReader(f)}


def arrays(points: list[dict], feats: dict, launches: dict | None = None) -> dict[str, np.ndarray]:
    """Columns of the fits for ``points`` (rows of a throughput CSV)."""
    keys = [(base_name(p["model"]), int(p["img_size"])) for p in points]
    return {
        "flops": np.array([feats[k][0] for k in keys]),
        "saved": np.array([feats[k][1] for k in keys]),
        "ops": np.array([feats[k][2] for k in keys], float),
        "batch": np.array([float(p["batch"]) for p in points]),
        "ips": np.array([float(p["train_ips"]) for p in points]),
        "arch": np.array([k[0] for k in keys]),
        "kernels": np.array([launches[k[0]] for k in keys], float) if launches else None,
    }


def _forms(c: dict) -> list[tuple[str, np.ndarray]]:
    """Fixed cost per step: one ``d``, ``k`` per CPU operation and, with the CUDA counts, ``k`` per kernel."""
    forms = [("d/B", np.ones(len(c["ips"]))), ("k·ops/B", c["ops"])]
    if c["kernels"] is not None:
        forms.append(("k·kernels/B", c["kernels"]))
    return forms


def compare_gpu(points: list[dict], feats: dict, launches: dict | None = None) -> dict[str, dict]:
    """Mean |error| in sample and leaving out each architecture, per form, and the fit."""
    c = arrays(points, feats, launches)
    out = {}
    for form, units in _forms(c):
        a, b, k = fit_with_step_cost(c["flops"], c["saved"], c["ips"], c["batch"], units)
        pred = 1.0 / (a * c["flops"] + b * c["saved"] + k * units / c["batch"])
        loo = leave_one_group_out(c["flops"], c["saved"], c["ips"], c["batch"], units, c["arch"])
        out[form] = {"fit": (a, b, k), "in": float(np.mean(np.abs(relative_errors(pred, c["ips"])))),
                     "loo": float(np.mean(np.abs(loo))), "n": len(points), "archs": len(set(c["arch"]))}
    return out


def out_of_sample(calibration: list[dict], new: list[dict], feats: dict,
                  launches: dict | None = None) -> list[dict]:
    """Each new point predicted by every form fitted on the whole calibration of its GPU."""
    c, n = arrays(calibration, feats, launches), arrays(new, feats, launches)
    rows = [{"model": p["model"], "img_size": int(p["img_size"]), "batch": int(p["batch"]),
             "measured": float(p["train_ips"])} for p in new]
    for (form, units), (_, new_units) in zip(_forms(c), _forms(n)):
        a, b, k = fit_with_step_cost(c["flops"], c["saved"], c["ips"], c["batch"], units)
        pred = 1.0 / (a * n["flops"] + b * n["saved"] + k * new_units / n["batch"])
        for row, p in zip(rows, pred):
            row[form] = float(p)
    return rows


# ── modes that need torch ─────────────────────────────────────────────────────────────────────

def write_features(path: Path = FEATURES) -> None:
    from src.model_profile import op_count, profile_model, saved_activation_gb
    keys = sorted({(base_name(p["model"]), int(p["img_size"]))
                   for src in (CALIBRATION, OUT_OF_SAMPLE) for p in read_points(src)})
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "img_size", "gflops_fwd", "saved_gb", "ops"])
        for model, size in keys:
            prof = profile_model(model, 3, NUM_CLASSES, size)
            row = [model, size, round(prof.gflops_fwd, 3),
                   round(saved_activation_gb(model, 3, NUM_CLASSES, size), 4), op_count(model, 3, NUM_CLASSES, size)]
            w.writerow(row)
            print(row, flush=True)


def _count_launches(net, size: int) -> int:
    """Kernels launched by one training step of ``net`` (on the GPU) after three warm-up steps."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler()
    x = torch.randn(4, 3, size, size, device="cuda")
    y = torch.randint(0, NUM_CLASSES, (4,), device="cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(net(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.name in LAUNCH_EVENTS)


def write_cuda_launches(path: Path = CUDA_LAUNCHES) -> None:
    """Kernels one training step launches (AMP, AdamW, GradScaler), batch 4, per architecture."""
    import timm
    import torch

    feats = read_features()
    sizes: dict[str, int] = {}
    for model, size in sorted(feats):
        sizes.setdefault(model, size)          # the smallest size of each architecture
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["gpu", "model", "img_size", "launches", "ops"])
        for model, size in sizes.items():
            try:
                net = timm.create_model(model, pretrained=False, num_classes=NUM_CLASSES, img_size=size)
            except TypeError:
                net = timm.create_model(model, pretrained=False, num_classes=NUM_CLASSES)
            launches = _count_launches(net.cuda().train(), size)
            row = [torch.cuda.get_device_name(0), model, size, launches, feats[(model, size)][2]]
            w.writerow(row)
            print(row, flush=True)
            torch.cuda.empty_cache()


def _pct(x: float) -> str:
    return f"{x * 100:+.0f} %"


def print_comparison() -> None:
    feats = read_features()
    launches = read_launches() if CUDA_LAUNCHES.exists() else None
    forms = ["d/B", "k·ops/B"] + (["k·kernels/B"] if launches else [])
    print("| GPU | Puntos | Arquitecturas | " + " | ".join(f"{f}: dentro / sin la arquitectura" for f in forms) + " |")
    print("|---|---|---|" + "---|" * len(forms))
    for gpu in GPUS:
        res = compare_gpu(read_points(CALIBRATION, gpu), feats, launches)
        cells = " | ".join(f"{res[f]['in']:.1%} / {res[f]['loo']:.1%}" for f in forms)
        print(f"| {gpu} | {res['d/B']['n']} | {res['d/B']['archs']} | {cells} |")
    print("\n| Red (fuera de muestra, RTX 3060 Ti) | Tamaño | Lote | Medido (img/s) | " + " | ".join(forms) + " |")
    print("|---|---|---|---|" + "---|" * len(forms))
    rows = out_of_sample(read_points(CALIBRATION, "RTX 3060 Ti"), read_points(OUT_OF_SAMPLE), feats, launches)
    for r in rows:
        cells = " | ".join(f"{r[f]:.1f} ({_pct(r[f] / r['measured'] - 1)})" for f in forms)
        print(f"| {r['model']} | {r['img_size']} | {r['batch']} | {r['measured']:.1f} | {cells} |")
    for form in forms:
        err = np.mean([abs(r[form] / r["measured"] - 1) for r in rows])
        print(f"\nError medio fuera de muestra, {form}: {err:.1%}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["features", "cuda", "compare"])
    args = p.parse_args(argv)
    {"features": write_features, "cuda": write_cuda_launches, "compare": print_comparison}[args.mode]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
