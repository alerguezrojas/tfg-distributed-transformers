"""Where the time of a training step goes, by class of operation, against its roofline.

The three-term model (docs/performance_model.md §8) charges an image ``a·F + b·A``: its FLOPs and the
bytes of the activations it saves. New architectures run slower than that predicts (§8, "Validación
limpia en dos GPU"). This study measures, on the GPU, the time of one AMP training step split by
class of operation (GEMM, dense convolution, grouped or depthwise convolution, attention,
normalisation, the optimizer step and the rest, mostly elementwise) and sets it against the roofline
of the class: ``max(FLOPs / peak, bytes / bandwidth)`` of the totals of all its operations (not the
sum of per-operation rooflines), with the peak and the bandwidth of ``GPU_TABLE``. The ratio says
which class runs far from what its FLOPs and bytes allow.

    python scripts/op_class_study.py measure [--batches 32 64] [--models m1 m2 ...]   # GPU
    python scripts/op_class_study.py report                                          # no GPU
    python scripts/op_class_study.py compare                                         # no GPU

Time: ``torch.profiler``, each kernel charged to the outermost operation of a known class above it.
FLOPs and bytes: a second step under a dispatch mode, with the real dtypes; the FLOPs of the
convolutions are counted from their shapes (PyTorch's counter overcounts the backward of grouped
ones). Data in ``docs/research/datos/tiempo_por_clase_<gpu>.csv``; results in §8.

Forms of the time per image (``compare``), each fitted by least squares on the calibration
architectures and checked leaving out each one and on the new ones: the current ``a·F + b·A + d/B``
and, per image, the roofline of four groups of classes, each with its own efficiency (GEMM and
attention, convolutions, normalisation and the rest, the optimizer step), plus ``d/B`` or ``k·K/B``
with ``K`` the kernels of a step. The two sets of new architectures of ``fixed_cost_study`` served to
develop these forms (19/12/2026). **Frozen before measuring ``VALIDATION_2``** (19/12/2026):
``FROZEN_FORM``, fitted on the calibration architectures of each GPU, judged by the mean |error| of
its time per image on ``VALIDATION_2`` against that of ``a·F + b·A + d/B`` fitted the same way.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fixed_cost_study as fcs  # noqa: E402

CLASSES = ("gemm", "conv_dense", "conv_grouped", "attention", "norm", "other", "step")
FIELDS = ["gpu", "model", "img_size", "batch", "class", "gflops_img", "gbytes_img", "device_ms_img",
          "roof_ms_img", "step_ms_img", "kernels_step", "gflops_fwd", "saved_gb"]
GROUPS = {"gemm": ("gemm", "attention"), "conv": ("conv_dense", "conv_grouped"),
          "memory": ("norm", "other"), "step": ("step",)}
VALIDATION_2 = ("mobilenetv3_large_100", "ghostnet_100", "dla34", "visformer_small", "davit_tiny",
                "gcvit_tiny", "cspresnet50")
FROZEN_FORM = "4 grupos + k·K/B"
GEMM = {"mm", "addmm", "bmm", "baddbmm", "addbmm", "_addmm_activation"}
CONV_GROUPS_ARG = {"convolution": 8, "convolution_backward": 9}
ATTENTION = ("_scaled_dot_product", "_efficient_attention", "_flash_attention", "scaled_dot_product")
NORM = ("layer_norm", "batch_norm", "group_norm", "rms_norm")
STEP = ("_foreach_", "_fused_adam", "_amp_")
VIEWS = ("empty", "new_empty", "detach", "alias", "_unsafe_view", "lift_fresh", "_reshape_alias")
NUM_CLASSES = 6


def op_class(name: str, groups: int | None = None) -> str | None:
    """Class of an ATen operation (``aten::`` prefix and overload allowed); ``None`` if it has none
    of its own, so a kernel under it goes to the first classed operation above it, or to ``other``."""
    base = name.removeprefix("aten::").split(".", 1)[0]
    if base in CONV_GROUPS_ARG:
        return "conv_dense" if (groups or 1) == 1 else "conv_grouped"
    if base in GEMM:
        return "gemm"
    if base.startswith(ATTENTION):
        return "attention"
    if any(n in base for n in NORM):
        return "norm"
    if base.startswith(STEP):
        return "step"
    return None


def _groups(event) -> int | None:
    base = event.name.removeprefix("aten::")
    i = CONV_GROUPS_ARG.get(base)
    if i is None:
        return None
    try:
        return int(event.concrete_inputs[i])
    except (IndexError, TypeError, ValueError):
        return None


def class_of_event(event) -> str:
    """Class of the outermost classed operation at or above a profiler event; ``step`` under the
    optimizer, else ``other``."""
    found, node = None, event
    while node is not None:
        cls = op_class(node.name, _groups(node))
        if cls is not None:
            found = cls
        elif "Optimizer.step" in node.name:
            found = found or "step"
        node = node.cpu_parent
    return found or "other"


def roofline_ms(flops: float, nbytes: float, gpu) -> float:
    """``max(FLOPs / peak, bytes / bandwidth)`` in ms, with the AMP peak of ``GPU_TABLE``."""
    peak = gpu.fp32_tflops * gpu.tensor_speedup * 1e12
    return 1e3 * max(flops / peak, nbytes / (gpu.mem_bw_gbs * 1e9))


# ── GPU ──────────────────────────────────────────────────────────────────────────────────────────

def _build(model: str, size: int):
    import timm
    try:
        return timm.create_model(model, pretrained=False, num_classes=NUM_CLASSES, img_size=size)
    except TypeError:
        return timm.create_model(model, pretrained=False, num_classes=NUM_CLASSES)


def _step_fn(net, batch: int, size: int):
    import torch
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler()
    x = torch.randn(batch, 3, size, size, device="cuda")
    y = torch.randint(0, NUM_CLASSES, (batch,), device="cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(net(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    return step


def _op_flops(func, args, kwargs, out) -> float:
    from torch.utils.flop_counter import flop_registry
    name = func.__name__
    if name.startswith("convolution_backward"):
        grad_out, weight, mask = args[0], args[2], args[10]
        return 2.0 * grad_out.numel() * weight[0].numel() * (int(mask[0]) + int(mask[1]))
    if name.startswith("convolution"):
        return 2.0 * out.numel() * args[1][0].numel()
    if func.overloadpacket in flop_registry:
        return float(flop_registry[func.overloadpacket](*args, **kwargs, out_val=out))
    return 0.0


def _flops_and_bytes(step) -> dict[str, list[float]]:
    """``{class: [FLOPs, bytes]}`` of one step, every operation below autograd, real dtypes."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])

    class Count(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            name = func.__name__
            if func.is_view or name.startswith(VIEWS):
                return out
            tensors = [t for t in tree_flatten((args, kwargs, out))[0] if isinstance(t, torch.Tensor)]
            groups = None
            base = name.split(".", 1)[0]
            if base in CONV_GROUPS_ARG:
                groups = int(args[CONV_GROUPS_ARG[base]])
            cls = op_class(name, groups) or "other"
            acc[cls][0] += _op_flops(func, args, kwargs, out)
            acc[cls][1] += sum(t.numel() * t.element_size() for t in tensors)
            return out

    with Count():
        step()
    torch.cuda.synchronize()
    return acc


def _device_time(step) -> tuple[dict[str, float], int]:
    """``{class: kernel time in ms}`` of one step and its number of kernels (``torch.profiler``)."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        step()
        torch.cuda.synchronize()
    out: dict[str, float] = defaultdict(float)
    kernels = 0
    for event in prof.events():
        if event.kernels:
            out[class_of_event(event)] += sum(k.duration for k in event.kernels) / 1e3
            kernels += len(event.kernels)
    return out, kernels


def _step_ms(step, repeats: int = 10) -> float:
    import torch
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        step()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def measure_point(model: str, size: int, batch: int, gpu_name: str) -> list[dict]:
    import torch
    from src.model_profile import profile_model, saved_activation_gb
    from src.performance_model import GPU_TABLE
    gpu = GPU_TABLE[gpu_name]
    gflops_fwd = profile_model(model, 3, NUM_CLASSES, size).gflops_fwd
    saved = saved_activation_gb(model, 3, NUM_CLASSES, size)
    net = _build(model, size).cuda().train()
    step = _step_fn(net, batch, size)
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    wall = _step_ms(step)
    times, kernels = _device_time(step)
    counts = _flops_and_bytes(step)
    del net, step
    torch.cuda.empty_cache()
    rows = []
    for cls in CLASSES:
        flops, nbytes = counts.get(cls, [0.0, 0.0])
        rows.append({"gpu": gpu_name, "model": model, "img_size": size, "batch": batch, "class": cls,
                     "gflops_img": round(flops / batch / 1e9, 4), "gbytes_img": round(nbytes / batch / 1e9, 5),
                     "device_ms_img": round(times.get(cls, 0.0) / batch, 5),
                     "roof_ms_img": round(roofline_ms(flops, nbytes, gpu) / batch, 5),
                     "step_ms_img": round(wall / batch, 5), "kernels_step": kernels,
                     "gflops_fwd": round(gflops_fwd, 3), "saved_gb": round(saved, 4)})
    return rows


def default_points() -> list[tuple[str, int]]:
    """Calibration architectures at 224 px and the two sets of new ones (``fixed_cost_study``)."""
    cal = {(fcs.base_name(p["model"]), int(p["img_size"])) for p in fcs.read_points(fcs.CALIBRATION)}
    models = sorted({m for m, s in cal if s == fcs.VALIDATION_SIZE} | fcs.FORM_SELECTION | set(fcs.VALIDATION)
                    | set(VALIDATION_2))
    return [(m, fcs.VALIDATION_SIZE) for m in models]


def data_path(gpu_name: str) -> Path:
    return fcs.DATA / f"tiempo_por_clase_{fcs.GPU_TAGS[gpu_name]}.csv"


def write_measurements(models: list[str] | None, batches: list[int]) -> None:
    """Measures the points that the file of this GPU lacks (it is rewritten after each one)."""
    import torch
    gpu_name = fcs.gpu_name(torch.cuda.get_device_name(0))
    path = data_path(gpu_name)
    rows = read_rows(path) if path.exists() else []
    done = {(r["model"], int(r["img_size"]), int(r["batch"])) for r in rows}
    points = [(m, fcs.VALIDATION_SIZE) for m in models] if models else default_points()
    for model, size in points:
        for batch in batches:
            if (model, size, batch) in done:
                continue
            try:
                new = measure_point(model, size, batch, gpu_name)
            except torch.OutOfMemoryError:
                print(f"{model} b{batch}: OOM", flush=True)
                torch.cuda.empty_cache()
                continue
            rows += new
            total = sum(r["device_ms_img"] for r in new)
            print(f"{model} b{batch}: paso {new[0]['step_ms_img']:.3f} ms/img, kernels {total:.3f}", flush=True)
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, FIELDS, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)


# ── report (no GPU) ──────────────────────────────────────────────────────────────────────────────

def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def group_of(model: str) -> str:
    if model in VALIDATION_2:
        return "validación 2"
    if model in fcs.VALIDATION:
        return "validación 19/12"
    if model in fcs.FORM_SELECTION:
        return "elección 18/12"
    return "calibración"


def efficiency_by_class(rows: list[dict]) -> dict[tuple[str, str], tuple[float, float]]:
    """``{(group, class): (measured ms, roofline ms)}`` summed over every point of the group."""
    out: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        key = (group_of(r["model"]), r["class"])
        out[key][0] += float(r["device_ms_img"])
        out[key][1] += float(r["roof_ms_img"])
    return {k: (v[0], v[1]) for k, v in out.items()}


def print_report(gpu_name: str = fcs.RTX_3060_TI) -> None:
    rows = read_rows(data_path(gpu_name))
    eff = efficiency_by_class(rows)
    groups = ["calibración", "elección 18/12", "validación 19/12", "validación 2"]
    print(f"Medido / roofline por clase ({gpu_name}; tiempo medido de la clase entre el de su roofline)")
    print("| Clase | " + " | ".join(groups) + " |")
    print("|---|" + "---|" * len(groups))
    for cls in CLASSES:
        cells = []
        for g in groups:
            meas, roof = eff.get((g, cls), (0.0, 0.0))
            cells.append(f"{meas / roof:.1f}×" if roof > 0 else "—")
        print(f"| {cls} | " + " | ".join(cells) + " |")
    print("\nReparto del tiempo de kernels por grupo")
    print("| Clase | " + " | ".join(groups) + " |")
    print("|---|" + "---|" * len(groups))
    totals = {g: sum(eff.get((g, c), (0.0, 0.0))[0] for c in CLASSES) for g in groups}
    for cls in CLASSES:
        print(f"| {cls} | " + " | ".join(f"{eff.get((g, cls), (0.0, 0.0))[0] / totals[g]:.0%}"
                                         if totals[g] else "—" for g in groups) + " |")


def points_of(rows: list[dict]) -> list[dict]:
    """One entry per measured (model, batch): time per image, roofline per class and features."""
    out: dict[tuple[str, int], dict] = {}
    for r in rows:
        p = out.setdefault((r["model"], int(r["batch"])), {
            "model": r["model"], "batch": int(r["batch"]), "ms_img": float(r["step_ms_img"]),
            "kernels": float(r["kernels_step"]), "F": float(r["gflops_fwd"]), "A": float(r["saved_gb"]),
            "roof": {}})
        p["roof"][r["class"]] = float(r["roof_ms_img"])
    return list(out.values())


def _grouped(p: dict) -> list[float]:
    return [sum(p["roof"].get(c, 0.0) for c in classes) for classes in GROUPS.values()]


FORMS = {
    "a·F + b·A + d/B": lambda p: [p["F"], p["A"], 1.0 / p["batch"]],
    "a·F + b·A + k·K/B": lambda p: [p["F"], p["A"], p["kernels"] / p["batch"]],
    "4 grupos + d/B": lambda p: _grouped(p) + [1.0 / p["batch"]],
    FROZEN_FORM: lambda p: _grouped(p) + [p["kernels"] / p["batch"]],
}


def _fit(points: list[dict], form) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(np.array([form(p) for p in points]), np.array([p["ms_img"] for p in points]),
                               rcond=None)
    return coef


def relative_errors(points: list[dict], form, coef) -> np.ndarray:
    """``predicted / measured − 1`` of the time per image (negative: optimistic)."""
    return np.array([form(p) for p in points]) @ coef / np.array([p["ms_img"] for p in points]) - 1


def compare_forms(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Mean |error| per form: in the calibration, leaving out each of its architectures, and on
    each group of new ones (fitted on the whole calibration)."""
    points = points_of(rows)
    cal = [p for p in points if group_of(p["model"]) == "calibración"]
    out = {}
    for name, form in FORMS.items():
        coef = _fit(cal, form)
        res = {"dentro": float(np.mean(np.abs(relative_errors(cal, form, coef))))}
        loo = []
        for model in sorted({p["model"] for p in cal}):
            rest = [p for p in cal if p["model"] != model]
            loo += list(np.abs(relative_errors([p for p in cal if p["model"] == model], form, _fit(rest, form))))
        res["sin la arquitectura"] = float(np.mean(loo))
        for group in ("elección 18/12", "validación 19/12", "validación 2"):
            new = [p for p in points if group_of(p["model"]) == group]
            if new:
                err = relative_errors(new, form, coef)
                res[group] = float(np.mean(np.abs(err)))
                res[group + " (signo)"] = float(np.mean(err))
        out[name] = res
    return out


def print_comparison(gpu_name: str = fcs.RTX_3060_TI) -> None:
    res = compare_forms(read_rows(data_path(gpu_name)))
    cols = [c for c in ("dentro", "sin la arquitectura", "elección 18/12", "validación 19/12", "validación 2")
            if c in next(iter(res.values()))]
    print(f"Error medio del tiempo por imagen ({gpu_name}; ajuste con las redes de calibración)")
    print("| Forma | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for name, r in res.items():
        print(f"| {name} | " + " | ".join(f"{r[c]:.1%}" for c in cols) + " |")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["measure", "report", "compare"])
    p.add_argument("--batches", type=int, nargs="+", default=[32, 64])
    p.add_argument("--models", nargs="+")
    p.add_argument("--gpu", default=fcs.RTX_3060_TI, choices=fcs.GPUS, help="GPU of the report")
    args = p.parse_args(argv)
    if args.mode == "measure":
        write_measurements(args.models, args.batches)
    elif args.mode == "compare":
        print_comparison(args.gpu)
    else:
        print_report(args.gpu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
