"""Fixed cost of a training step: one ``d`` per GPU or a cost per operation of each model?

The three-term model (docs/performance_model.md §8) charges every step the same fixed cost,
``t = a·F + b·A + d/B``. This study tries ``t = a·F + b·A + k·S/B``, with ``S`` the operations a
training step runs: ``src.model_profile.op_count`` (counted on CPU, no GPU needed) or the CUDA
kernels a step launches (``torch.profiler``). Checked on the calibration points of every GPU
(leaving out each architecture) and on architectures the fits never saw.

    python scripts/fixed_cost_study.py features   # F, A and ops per (model, size), CPU, slow
    python scripts/fixed_cost_study.py cuda        # CUDA kernels per step on this GPU (torch.profiler)
    python scripts/fixed_cost_study.py collect logs/.../benchmark_*.csv   # new architectures, measured
    python scripts/fixed_cost_study.py compare     # the forms, in and out of sample

Data in docs/research/datos/: ``throughput_arquitecturas_amp.csv`` (calibration),
``throughput_fuera_muestra_<gpu>.csv`` (new architectures, written by ``collect``),
``rasgos_arquitecturas.csv`` and ``lanzamientos_cuda_<gpu>.csv`` (written by ``features`` and
``cuda``; both only add what is missing). Results in §8.

Session drift: the same GPU can run a few per cent slower or faster from one day to the next. Each
batch of new points carries some calibration architectures measured again in the same session
(``control`` points, same model, size and batch as a calibration point); their mean ratio to the
calibration is the drift of that session (``session_drift``), and ``compare`` gives the errors
with and without dividing it out.

Two sets of new architectures: ``FORM_SELECTION`` chose the form (18/12/2026), so it is not a clean
validation of it; ``VALIDATION`` was fixed here before measuring it (19/12/2026), with the protocol
of ``out_of_sample``: each form fitted on the whole calibration of the GPU, kernels of that GPU.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.throughput_model import (fit_with_step_cost,  # noqa: E402
                                           leave_one_group_out, relative_errors)

DATA = Path(__file__).resolve().parent.parent / "docs" / "research" / "datos"
CALIBRATION = DATA / "throughput_arquitecturas_amp.csv"
FEATURES = DATA / "rasgos_arquitecturas.csv"
RTX_3060_TI, TESLA_T4, TESLA_V100 = "RTX 3060 Ti", "Tesla T4", "Tesla V100"
GPUS = (RTX_3060_TI, TESLA_T4, TESLA_V100)
GPU_TAGS = {RTX_3060_TI: "3060ti", TESLA_T4: "t4", TESLA_V100: "v100"}
REFERENCE_GPU = RTX_3060_TI             # its kernel counts stand in for a GPU that has none
ONE_COST, PER_OP, PER_KERNEL = "d/B", "k·ops/B", "k·kernels/B"     # the forms of the fixed cost
LOGS = Path(__file__).resolve().parent.parent / "logs"
FORM_SELECTION = frozenset({"pvt_v2_b2", "poolformer_s24", "regnety_032", "coatnet_0_rw_224",
                            "xcit_small_12_p16_224"})
VALIDATION = ("mixer_b16_224", "densenet121", "twins_svt_small", "mobilevitv2_100",
              "focalnet_tiny_srf", "edgenext_small", "hrnet_w18_small_v2")
VALIDATION_SIZE = 224
NUM_CLASSES = 6
LAUNCH_EVENTS = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx")


def base_name(model: str) -> str:
    """timm name without the pretrained tag."""
    return model.split(".", 1)[0]


def gpu_name(device_name: str) -> str:
    """Name of the study (``GPUS``) for what CUDA or the benchmark call the device."""
    for key, gpu in (("3060 Ti", RTX_3060_TI), ("V100", TESLA_V100), ("T4", TESLA_T4)):
        if key in device_name:
            return gpu
    raise ValueError(f"GPU without calibration in this study: {device_name!r}")


def launches_path(gpu: str) -> Path:
    return DATA / f"lanzamientos_cuda_{GPU_TAGS[gpu]}.csv"


def out_of_sample_path(gpu: str) -> Path:
    return DATA / f"throughput_fuera_muestra_{GPU_TAGS[gpu]}.csv"


CUDA_LAUNCHES = launches_path(REFERENCE_GPU)
OUT_OF_SAMPLE = out_of_sample_path(REFERENCE_GPU)


def read_points(path: Path, gpu: str | None = None) -> list[dict]:
    with path.open(newline="") as f:
        return [r for r in csv.DictReader(f) if gpu is None or r["gpu"] == gpu]


def read_features(path: Path = FEATURES) -> dict[tuple[str, int], tuple[float, float, int]]:
    """``{(base model, size): (forward GFLOPs, saved GB, ops)}`` per image."""
    with path.open(newline="") as f:
        return {(r["model"], int(r["img_size"])): (float(r["gflops_fwd"]), float(r["saved_gb"]), int(r["ops"]))
                for r in csv.DictReader(f)}


def read_launches(path: Path = CUDA_LAUNCHES) -> dict[str, int]:
    """``{base model: CUDA kernels one training step launches}`` (``cuda`` mode)."""
    with path.open(newline="") as f:
        return {r["model"]: int(r["launches"]) for r in csv.DictReader(f)}


def launches_for(gpu: str) -> tuple[dict[str, int] | None, str | None]:
    """The kernel counts of ``gpu`` if they were measured there, else those of ``REFERENCE_GPU``,
    and the GPU they come from (``(None, None)`` with no counts at all)."""
    for source in (gpu, REFERENCE_GPU):
        if launches_path(source).exists():
            return read_launches(launches_path(source)), source
    return None, None


def split_sets(points: list[dict]) -> dict[str, list[dict]]:
    """New points by set: the architectures that chose the form and those fixed to validate it."""
    return {"elección": [p for p in points if base_name(p["model"]) in FORM_SELECTION],
            "validación": [p for p in points if base_name(p["model"]) in VALIDATION]}


SESSION = re.compile(r"_(\d{8})_")


def session_of(point: dict) -> str:
    """Date ``DDMMYYYY`` of the benchmark a point comes from (``?`` if its source has none)."""
    m = SESSION.search(point["source"])
    return m.group(1) if m else "?"


def session_drift(gpu: str) -> dict[str, tuple[float, int]]:
    """``{session: (mean measured/calibration ratio, control points)}`` of the control points of
    ``gpu``: new measurements of a (model, size, batch) that is in its calibration."""
    cal = {(base_name(p["model"]), int(p["img_size"]), int(p["batch"])): float(p["train_ips"])
           for p in read_points(CALIBRATION, gpu)}
    ratios: dict[str, list[float]] = {}
    for p in read_points(out_of_sample_path(gpu)):
        key = (base_name(p["model"]), int(p["img_size"]), int(p["batch"]))
        if key in cal:
            ratios.setdefault(session_of(p), []).append(float(p["train_ips"]) / cal[key])
    return {k: (float(np.mean(v)), len(v)) for k, v in ratios.items()}


def without_drift(points: list[dict], drift: dict[str, tuple[float, int]]) -> list[dict]:
    """The points with the drift of their session divided out (unchanged without controls)."""
    return [dict(p, train_ips=str(float(p["train_ips"]) / drift.get(session_of(p), (1.0, 0))[0]))
            for p in points]


def mean_errors(rows: list[dict], forms: list[str]) -> dict[str, float]:
    """Mean |error| of each form over the rows of ``out_of_sample``."""
    return {f: float(np.mean([abs(r[f] / r["measured"] - 1) for r in rows])) for f in forms}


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
    forms = [(ONE_COST, np.ones(len(c["ips"]))), (PER_OP, c["ops"])]
    if c["kernels"] is not None:
        forms.append((PER_KERNEL, c["kernels"]))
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

def feature_keys() -> set[tuple[str, int]]:
    """Every (model, size) the study needs: calibration, measured new points and ``VALIDATION``."""
    sources = [CALIBRATION] + [out_of_sample_path(g) for g in GPUS if out_of_sample_path(g).exists()]
    keys = {(base_name(p["model"]), int(p["img_size"])) for src in sources for p in read_points(src)}
    return keys | {(m, VALIDATION_SIZE) for m in VALIDATION}


def write_features(path: Path = FEATURES) -> None:
    """Adds the rows of ``feature_keys`` that ``path`` lacks (the old ones are kept as they are)."""
    from src.model_profile import op_count, profile_model, saved_activation_gb
    rows = {}
    if path.exists():
        with path.open(newline="") as f:
            rows = {(r["model"], int(r["img_size"])): r for r in csv.DictReader(f)}
    for model, size in sorted(feature_keys() - set(rows)):
        prof = profile_model(model, 3, NUM_CLASSES, size)
        rows[(model, size)] = {"model": model, "img_size": size, "gflops_fwd": round(prof.gflops_fwd, 3),
                               "saved_gb": round(saved_activation_gb(model, 3, NUM_CLASSES, size), 4),
                               "ops": op_count(model, 3, NUM_CLASSES, size)}
        print(rows[(model, size)], flush=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, ["model", "img_size", "gflops_fwd", "saved_gb", "ops"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))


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


def write_cuda_launches(path: Path | None = None) -> None:
    """Kernels one training step launches (AMP, AdamW, GradScaler), batch 4, per architecture, on
    this GPU, into ``lanzamientos_cuda_<gpu>.csv``; only the architectures it lacks are counted."""
    import timm
    import torch

    device = torch.cuda.get_device_name(0)
    path = path or launches_path(gpu_name(device))
    feats = read_features()
    sizes: dict[str, int] = {}
    for model, size in sorted(feats):
        sizes.setdefault(model, size)          # the smallest size of each architecture
    rows = {}
    if path.exists():
        with path.open(newline="") as f:
            rows = {r["model"]: r for r in csv.DictReader(f)}
    for model, size in sizes.items():
        if model in rows:
            continue
        try:
            net = timm.create_model(model, pretrained=False, num_classes=NUM_CLASSES, img_size=size)
        except TypeError:
            net = timm.create_model(model, pretrained=False, num_classes=NUM_CLASSES)
        rows[model] = {"gpu": device, "model": model, "img_size": size,
                       "launches": _count_launches(net.cuda().train(), size), "ops": feats[(model, size)][2]}
        print(rows[model], flush=True)
        del net
        torch.cuda.empty_cache()
        with path.open("w", newline="") as f:      # after each model: a crash keeps what was counted
            w = csv.DictWriter(f, ["gpu", "model", "img_size", "launches", "ops"], lineterminator="\n")
            w.writeheader()
            w.writerows(rows.values())


def benchmark_path(path: Path) -> Path:
    """``path`` resolved, if it is a ``benchmark_*.csv`` inside the repository's ``logs/``."""
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(LOGS) or not (resolved.name.startswith("benchmark_")
                                                 and resolved.suffix == ".csv"):
        raise ValueError(f"not a benchmark CSV under logs/: {path}")
    return resolved


def read_benchmark(path: Path) -> tuple[str, str, list[dict]]:
    """(model, device, rows without tracing and without OOM) of a ``benchmark_*.csv``."""
    path = benchmark_path(path)
    meta: dict[str, list[str]] = {}
    table: list[str] = []
    with path.open(newline="") as f:
        for line in f:
            if line.startswith("#"):
                meta.setdefault(line.split(",", 1)[0], []).append(line.rstrip("\r\n"))
            else:
                table.append(line)
    head, values = (row.split(",") for row in meta["#meta"][:2])
    info = dict(zip(head, values))
    rows = [r for r in csv.DictReader(table) if r["trace_mode"] == "off" and r["oom"] == "no"]
    return info["model_name"], info["hardware_name"], rows


def collect(files: list[Path], img_size: int = VALIDATION_SIZE) -> None:
    """Adds the measured points of benchmark CSVs to the out-of-sample file of their GPU. A point
    measured again replaces the old one, whatever its pretrained tag, except a control point (one
    that is in the calibration), which is kept per session so that ``session_drift`` still sees
    every session. The benchmark CSV does not record the image size: every file is taken at
    ``img_size``."""
    by_gpu: dict[str, dict[tuple, dict]] = {}
    calibrated: dict[str, set] = {}

    def key(point: dict, gpu: str) -> tuple:
        k = (base_name(point["model"]), int(point["img_size"]), int(point["batch"]))
        return k + (session_of(point),) if k in calibrated[gpu] else k

    for path in files:
        model, device, rows = read_benchmark(path)
        gpu = gpu_name(device)
        if gpu not in by_gpu:
            calibrated[gpu] = {(base_name(p["model"]), int(p["img_size"]), int(p["batch"]))
                               for p in read_points(CALIBRATION, gpu)}
            out = out_of_sample_path(gpu)
            old = read_points(out) if out.exists() else []
            by_gpu[gpu] = {key(p, gpu): p for p in old}
        for r in rows:
            point = {"gpu": gpu, "model": model, "img_size": img_size, "batch": int(r["batch_size"]),
                     "train_ips": r["imgs_per_s_train"], "source": str(path)}
            by_gpu[gpu][key(point, gpu)] = point
    for gpu, points in by_gpu.items():
        with out_of_sample_path(gpu).open("w", newline="") as f:
            w = csv.DictWriter(f, ["gpu", "model", "img_size", "batch", "train_ips", "source"],
                               lineterminator="\n")
            w.writeheader()
            w.writerows(points.values())
        print(f"{out_of_sample_path(gpu).name}: {len(points)} puntos (nuevos a {img_size} px)")


def _pct(x: float) -> str:
    return f"{x * 100:+.0f} %"


def _forms_for(launches: dict | None) -> list[str]:
    return [ONE_COST, PER_OP] + ([PER_KERNEL] if launches else [])


def _print_out_of_sample(gpu: str, feats: dict) -> None:
    """Table of the new architectures measured on ``gpu``, by set, with each set's mean error."""
    launches, source = launches_for(gpu)
    forms = _forms_for(launches)
    print(f"\n| Red (fuera de muestra, {gpu}, kernels de {source}) | Tamaño | Lote | Medido (img/s) | "
          + " | ".join(forms) + " |")
    print("|---|---|---|---|" + "---|" * len(forms))
    drift = session_drift(gpu)
    calibration = read_points(CALIBRATION, gpu)
    for name, points in split_sets(read_points(out_of_sample_path(gpu))).items():
        if not points:
            continue
        rows = out_of_sample(calibration, points, feats, launches)
        for r in rows:
            cells = " | ".join(f"{r[f]:.1f} ({_pct(r[f] / r['measured'] - 1)})" for f in forms)
            print(f"| {r['model']} | {r['img_size']} | {r['batch']} | {r['measured']:.1f} | {cells} |")
        err = mean_errors(rows, forms)
        fixed = mean_errors(out_of_sample(calibration, without_drift(points, drift), feats, launches), forms)
        n_fixed = sum(session_of(p) in drift for p in points)
        print(f"| **Error medio, {name} ({len(rows)} puntos)** | | | | "
              + " | ".join(f"**{err[f]:.1%}**" for f in forms) + " |")
        print(f"| Sin el desfase de la sesión ({n_fixed} de {len(points)} puntos corregidos) | | | | "
              + " | ".join(f"{fixed[f]:.1%}" for f in forms) + " |")
    for session, (ratio, n) in sorted(drift.items()):
        print(f"\nDesfase de la sesión {session} en {gpu}: {ratio - 1:+.1%} ({n} puntos de control)")


def print_comparison() -> None:
    feats = read_features()
    print(f"| GPU | Puntos | Arquitecturas | Kernels de | {ONE_COST}: dentro / sin la arquitectura | "
          f"{PER_OP} | {PER_KERNEL} |")
    print("|---|---|---|---|---|---|---|")
    for gpu in GPUS:
        launches, source = launches_for(gpu)
        res = compare_gpu(read_points(CALIBRATION, gpu), feats, launches)
        cells = " | ".join(f"{res[f]['in']:.1%} / {res[f]['loo']:.1%}" for f in _forms_for(launches))
        print(f"| {gpu} | {res[ONE_COST]['n']} | {res[ONE_COST]['archs']} | {source} | {cells} |")
    for gpu in GPUS:
        if out_of_sample_path(gpu).exists():
            _print_out_of_sample(gpu, feats)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["features", "cuda", "collect", "compare"])
    p.add_argument("files", nargs="*", type=Path, help="benchmark_*.csv (collect)")
    p.add_argument("--img-size", type=int, default=VALIDATION_SIZE, help="size of the benchmarks (collect)")
    args = p.parse_args(argv)
    if args.mode == "collect":
        if not args.files:
            p.error("collect needs the benchmark CSVs")
        collect(args.files, args.img_size)
    else:
        {"features": write_features, "cuda": write_cuda_launches, "compare": print_comparison}[args.mode]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
