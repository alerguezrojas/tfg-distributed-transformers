"""The tables behind the Predictor's formulas (pure: no Streamlit, no torch).

Time, memory and energy of one ``performance_model.predict`` result as ``Row``s (term, value,
formula), so the Streamlit page and the web v2 API show the same numbers with the same wording.
The values are formatted from what ``predict`` returned; nothing is recomputed here except the
memory split, which ``Prediction`` only keeps as a total.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.performance_model import (
    BYTES_PER_PARAM_GRAD_OPT, CUDA_OVERHEAD_GB, MFU, SYNC_FORMULA, THROUGHPUT_MEASURED,
    THROUGHPUT_THREE_TERM, GpuSpec, ModelSpec, eval_power_fraction_for, estimate_rio,
    precision_factor, saved_bytes_factor, uses_saved_memory_model,
)


@dataclass(frozen=True)
class Row:
    """A line of the time, memory and energy tables."""
    term: str
    value: str
    formula: str


def fmt_secs(s: float) -> str:
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.1f} h"


def time_rows(strategy: str, p) -> list[Row]:
    """Time per epoch = max(compute, I/O) + sync."""
    return [
        Row("Compute", f"{p.t_compute_s:.0f} s", "N / (r_c(precision) x n_gpus)"),
        Row("Data I/O", f"{p.t_io_s:.0f} s", "N / r_io  (fixed, shared disk)"),
        Row("Grad sync", f"{p.t_sync_s:.1f} s", SYNC_FORMULA.get(strategy, "").replace("—", "-")),
        Row("Time per epoch", fmt_secs(p.time_per_epoch_train_s),
            f"max({p.t_compute_s:.0f}, {p.t_io_s:.0f}) + {p.t_sync_s:.1f}, {p.bottleneck}-bound"),
    ]


def memory_rows(spec: ModelSpec | None, gpu: GpuSpec | None, precision: str, p) -> list[Row]:
    """VRAM per GPU = weights, gradients and optimizer + activations + overhead (empty without a
    model card or a GPU)."""
    if not (spec and gpu):
        return []
    amp = precision in ("amp", "bf16")
    wo = (BYTES_PER_PARAM_GRAD_OPT * spec.params_m * 1e6 / 1e9
          + (2 * spec.params_m * 1e6 / 1e9 if amp else 0))
    if uses_saved_memory_model(spec):
        k = saved_bytes_factor(spec, precision)
        act = k * spec.saved_gb_per_img * p.batch_per_gpu
        act_formula = f"{p.batch_per_gpu} × {k:.2f} × {spec.saved_gb_per_img:.3f} GB/img (saved bytes)"
        overhead = Row("CUDA overhead", "-", "none, fitted on the allocator peak")
    else:
        act = spec.act_gb_per_img * p.batch_per_gpu * (0.6 if amp else 1.0)
        act_formula = (f"{p.batch_per_gpu} × {spec.act_gb_per_img:.3f} GB/img" + (" × 0.6" if amp else "")
                       + ("" if spec.calibrated else " (estimated by rule)"))
        overhead = Row("CUDA overhead", f"{CUDA_OVERHEAD_GB:.2f} GB", "context + cudnn")
    return [
        Row("Weights+grad+Adam", f"{wo:.2f} GB",
            f"16 B × {spec.params_m:.0f}M" + (" + fp16 copy" if amp else "")),
        Row("Activations", f"{act:.2f} GB", act_formula),
        overhead,
        Row("Total", f"{p.vram_per_gpu_gb:.1f} GB",
            f"{gpu.vram_gb:.0f} GB available, {'fits' if p.fits_in_memory else 'OOM'}, "
            f"max batch {p.recommended_batch}"),
    ]


def energy_rows(gpu_name: str, epochs: int, p, n_gpus: int) -> list[Row]:
    """Energy per epoch = power x time."""
    n_work = round(p.power_total_w / p.avg_power_w) if p.avg_power_w else n_gpus
    source = "measured calibration" if p.power_calibrated else "TDP fallback (not measured)"
    return [
        Row("Power / GPU", f"{p.avg_power_w:.0f} W", source),
        Row("Total power", f"{p.power_total_w:.0f} W", f"{p.avg_power_w:.0f} W x {n_work} working GPUs"),
        Row("Energy train", f"{p.energy_train_wh:.2f} Wh",
            f"{p.power_total_w:.0f} W x {p.time_per_epoch_train_s:.0f} s / 3600"),
        Row("Energy eval", f"{p.energy_eval_wh:.2f} Wh",
            f"{eval_power_fraction_for(gpu_name):g} x {p.power_total_w:.0f} W x "
            f"{p.time_per_epoch_eval_s:.0f} s / 3600"),
        Row("Energy per epoch", f"{p.energy_per_epoch_wh:.2f} Wh", "train + eval"),
        Row(f"Energy total ({epochs} ep)", f"{p.energy_total_wh:.1f} Wh", "energy per epoch x epochs"),
    ]


def energy_note(strategy: str, n_gpus: int, p) -> str:
    """What the strategy does to the energy, in a sentence (empty when nothing to add)."""
    if strategy == "ddp" and n_gpus > 1:
        if p.efficiency >= 0.85:
            return (" DDP scales well here (compute-bound): time drops about n times "
                    "and total energy stays close to the single-GPU value.")
        return (f" DDP is {p.bottleneck}-bound here: time barely drops while "
                f"{n_gpus} GPUs draw full power, so total energy rises toward "
                f"{n_gpus} times the single-GPU value.")
    if strategy == "heterogeneous":
        return (" Heterogeneous runs at the pace of the slow CPU worker and the GPU idles "
                "while it waits, so this energy is a conservative (high) estimate.")
    if strategy == "model_parallel" and n_gpus > 1:
        return (" Naive model parallelism keeps every GPU powered but idle between "
                "stages (counted at about 0.86 each) and does not save energy.")
    if strategy == "pipeline" and n_gpus > 1:
        return (" GPipe keeps every GPU busy except during the pipeline bubble. Power "
                "grows with the fraction of the step each GPU works (calibrated on "
                "2 T4).")
    return ""


ENERGY_CAPTION = ("Power does not depend on precision (AMP saves energy through time). It is "
                  "calibrated per GPU from measured `--fn energy` runs, with a TDP fallback for "
                  "unmeasured GPUs.")


def assumptions(spec: ModelSpec | None, gpu: GpuSpec | None, precision: str, disk_type: str,
                nfs: bool, p) -> str:
    """The inputs the formulas took (throughput and its source, disk rate, parameters)."""
    if not (spec and gpu):
        return ""
    rio = estimate_rio(disk_type, nfs)
    source = {THROUGHPUT_THREE_TERM: "compute + memory traffic + fixed cost per step",
              THROUGHPUT_MEASURED: "measured"}.get(
        p.throughput_model,
        f"FLOPs only, MFU {MFU} x precision {precision_factor(gpu, precision):.2f}")
    return (f"Assumptions: r_c = {p.train_ips_per_gpu:.0f} img/s per GPU at {precision} "
            f"({source}), r_io = {rio:.0f} img/s "
            f"({disk_type}{' with NFS' if nfs else ''}), {spec.params_m:.0f}M params.")
