"""The tables behind the Predictor's formulas (pure: no Streamlit, no torch).

Time, memory and energy of one ``performance_model.predict`` result as ``Row``s (term, value,
formula), so the Streamlit page and the web v2 API show the same numbers with the same wording.
The values are formatted from what ``predict`` returned; nothing is recomputed here except the
memory split, which ``Prediction`` only keeps as a total.
"""
from __future__ import annotations

import math

from dataclasses import dataclass

from src.i18n import is_es, tr

from src.performance_model import (
    CUDA_OVERHEAD_GB, MFU, SYNC_FORMULA, THROUGHPUT_MEASURED,
    THROUGHPUT_THREE_TERM, GpuSpec, ModelSpec, eval_power_fraction_for, estimate_rio,
    precision_factor, vram_terms,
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


_BOUND_ES = {"compute": "cómputo", "io": "E/S", "sync": "sincronización"}
_SYNC_ES = {"(one GPU)": "(una GPU)", "(ring all-reduce)": "(all-reduce en anillo)",
            "(activations between stages)": "(activaciones entre etapas)"}


def _sync_formula(strategy: str) -> str:
    text = SYNC_FORMULA.get(strategy, "").replace("—", "-")
    if is_es():
        for en, es in _SYNC_ES.items():
            text = text.replace(en, es)
    return text


def time_rows(strategy: str, p) -> list[Row]:
    """Time per epoch = max(compute, I/O) + sync."""
    bound = (f"limitado por {_BOUND_ES.get(p.bottleneck, p.bottleneck)}" if is_es()
             else f"{p.bottleneck}-bound")
    return [
        Row(tr("Compute", "Cómputo"), f"{p.t_compute_s:.0f} s", "N / (r_c(precision) x n_gpus)"),
        Row(tr("Data I/O", "E/S de datos"), f"{p.t_io_s:.0f} s",
            tr("N / r_io  (fixed, shared disk)", "N / r_io  (fijo, disco compartido)")),
        Row(tr("Grad sync", "Sincronización de gradientes"), f"{p.t_sync_s:.1f} s",
            _sync_formula(strategy)),
        Row(tr("Time per epoch", "Tiempo por época"), fmt_secs(p.time_per_epoch_train_s),
            f"max({p.t_compute_s:.0f}, {p.t_io_s:.0f}) + {p.t_sync_s:.1f}, {bound}"),
    ]


def memory_rows(spec: ModelSpec | None, gpu: GpuSpec | None, precision: str, p) -> list[Row]:
    """VRAM per GPU = weights, gradients and optimizer + activations + overhead (empty without a
    model card or a GPU)."""
    if not (spec and gpu):
        return []
    amp = precision in ("amp", "bf16")
    shards = getattr(p, "optimizer_shards", 1)
    t = vram_terms(spec, p.batch_per_gpu, precision, shards)
    act = t.act_gb
    if t.source == "rule":
        act_formula = (f"{p.batch_per_gpu} × {spec.act_gb_per_img:.3f} GB/img"
                       + (" × 0.6" if amp else "")
                       + ("" if spec.calibrated else tr(" (estimated by rule)", " (estimado por regla)")))
        overhead = Row(tr("CUDA overhead", "Sobrecarga de CUDA"), f"{CUDA_OVERHEAD_GB:.2f} GB",
                       tr("context + cudnn", "contexto + cudnn"))
    else:
        label = (tr("(saved bytes under autocast)", "(bytes guardados con autocast)")
                 if t.source == "autocast" else tr("(saved bytes)", "(bytes guardados)"))
        act_formula = f"{p.batch_per_gpu} × {t.k:.2f} × {t.saved_gb:.3f} GB/img {label}"
        overhead = Row(tr("CUDA overhead", "Sobrecarga de CUDA"), "-",
                       tr("none, fitted on the allocator peak", "ninguna, ajustada al pico del allocator"))
    static = f"16 B × {spec.params_m:.0f}M" + (tr(" + fp16 copy", " + copia fp16") if t.fp16_copy else "")
    if shards > 1:
        static += f" − (1 − 1/{shards}) × 8 B × {spec.params_m:.0f}M (ZeRO-1)"
    return [
        Row(tr("Weights+grad+Adam", "Pesos+gradientes+Adam"), f"{t.weights_opt_gb:.2f} GB", static),
        Row(tr("Activations", "Activaciones"), f"{act:.2f} GB", act_formula),
        overhead,
        Row("Total", f"{p.vram_per_gpu_gb:.1f} GB",
            tr("{g:.0f} GB available, {fit}, max batch {b}",
               "{g:.0f} GB disponibles, {fit}, batch máximo {b}", g=gpu.vram_gb,
               fit=tr("fits", "cabe") if p.fits_in_memory else "OOM", b=p.recommended_batch)),
    ]


def energy_rows(gpu_name: str, epochs: int, p, n_gpus: int) -> list[Row]:
    """Energy per epoch = power x time."""
    n_work = round(p.power_total_w / p.avg_power_w) if p.avg_power_w else n_gpus
    source = (tr("measured calibration", "calibración medida") if p.power_calibrated
              else tr("TDP fallback (not measured)", "valor de respaldo según el TDP (no medido)"))
    return [
        Row(tr("Power / GPU", "Potencia / GPU"), f"{p.avg_power_w:.0f} W", source),
        Row(tr("Total power", "Potencia total"), f"{p.power_total_w:.0f} W",
            tr("{w:.0f} W x {n} working GPUs", "{w:.0f} W x {n} GPU en uso", w=p.avg_power_w, n=n_work)),
        Row(tr("Energy train", "Energía de entrenamiento"), f"{p.energy_train_wh:.2f} Wh",
            f"{p.power_total_w:.0f} W x {p.time_per_epoch_train_s:.0f} s / 3600"),
        Row(tr("Energy eval", "Energía de evaluación"), f"{p.energy_eval_wh:.2f} Wh",
            f"{eval_power_fraction_for(gpu_name):g} x {p.power_total_w:.0f} W x "
            f"{p.time_per_epoch_eval_s:.0f} s / 3600"),
        Row(tr("Energy per epoch", "Energía por época"), f"{p.energy_per_epoch_wh:.2f} Wh",
            tr("train + eval", "entrenamiento + evaluación")),
        Row(tr("Energy total ({e} ep)", "Energía total ({e} ép.)", e=epochs),
            f"{p.energy_total_wh:.1f} Wh", tr("energy per epoch x epochs", "energía por época x épocas")),
    ]


def energy_note(strategy: str, n_gpus: int, p) -> str:
    """What the strategy does to the energy, in a sentence (empty when nothing to add)."""
    if strategy == "ddp" and n_gpus > 1:
        if p.efficiency >= 0.85:
            return tr(" DDP scales well here (compute-bound): time drops about n times and total "
                      "energy stays close to the single-GPU value.",
                      " El DDP escala bien aquí (limitado por cómputo): el tiempo baja unas n "
                      "veces y la energía total se mantiene cerca de la de una sola GPU.")
        return tr(" DDP is {b}-bound here: time barely drops while {n} GPUs draw full power, so "
                  "total energy rises toward {n} times the single-GPU value.",
                  " El DDP está limitado por {b} aquí: el tiempo apenas baja mientras {n} GPU "
                  "consumen a plena potencia, así que la energía total sube hacia {n} veces la de "
                  "una sola GPU.", b=tr(p.bottleneck, _BOUND_ES.get(p.bottleneck, p.bottleneck)),
                  n=n_gpus)
    if strategy == "heterogeneous":
        return tr(" Heterogeneous runs at the pace of the slow CPU worker and the GPU idles while "
                  "it waits, so this energy is a conservative (high) estimate.",
                  " El modo heterogéneo avanza al ritmo del worker lento de CPU y la GPU espera "
                  "parada, así que esta energía es una estimación conservadora (alta).")
    if strategy == "model_parallel" and n_gpus > 1:
        return tr(" Naive model parallelism keeps every GPU powered but idle between stages "
                  "(counted at about 0.86 each) and does not save energy.",
                  " El paralelismo de modelo simple mantiene todas las GPU encendidas pero "
                  "paradas entre etapas (se cuentan a unos 0.86 cada una) y no ahorra energía.")
    if strategy == "pipeline" and n_gpus > 1:
        return tr(" GPipe keeps every GPU busy except during the pipeline bubble. Power grows with "
                  "the fraction of the step each GPU works (calibrated on 2 T4).",
                  " GPipe mantiene ocupadas todas las GPU salvo durante la burbuja del pipeline. "
                  "La potencia crece con la fracción del paso en que trabaja cada GPU (calibrada "
                  "en 2 T4).")
    return ""


ENERGY_CAPTION = ("Power does not depend on precision (AMP saves energy through time). It is "
                  "calibrated per GPU from measured `--fn energy` runs, with a TDP fallback for "
                  "unmeasured GPUs.")
_ENERGY_CAPTION_ES = ("La potencia no depende de la precisión (AMP ahorra energía porque reduce el tiempo). "
                      "Se calibra por GPU con runs de `--fn energy` medidos, con un valor de "
                      "respaldo según el TDP para las GPU sin medir.")


def energy_caption() -> str:
    return tr(ENERGY_CAPTION, _ENERGY_CAPTION_ES)


def assumptions(spec: ModelSpec | None, gpu: GpuSpec | None, precision: str, disk_type: str,
                nfs: bool, p) -> str:
    """The inputs the formulas took (throughput and its source, disk rate, parameters)."""
    if not (spec and gpu):
        return ""
    rio = estimate_rio(disk_type, nfs)
    source = {THROUGHPUT_THREE_TERM: tr("compute + memory traffic + fixed cost per step",
                                        "cómputo + tráfico de memoria + coste fijo por paso"),
              THROUGHPUT_MEASURED: tr("measured", "medido")}.get(
        p.throughput_model,
        tr("FLOPs only, MFU {m} x precision {f:.2f}", "solo FLOPs, MFU {m} x precisión {f:.2f}",
           m=MFU, f=precision_factor(gpu, precision)))
    disk = (tr("dataset in memory, no disk floor", "dataset en memoria, sin suelo de disco")
            if math.isinf(rio) else
            tr("r_io = {rio:.0f} img/s ({disk}{nfs})", "r_io = {rio:.0f} img/s ({disk}{nfs})",
               rio=rio, disk=disk_type, nfs=tr(" with NFS", " con NFS") if nfs else ""))
    return tr("Assumptions: r_c = {rc:.0f} img/s per GPU at {pr} ({src}), {disk}, {p:.0f}M params.",
              "Supuestos: r_c = {rc:.0f} img/s por GPU con {pr} ({src}), {disk}, {p:.0f} M de "
              "parámetros.", rc=p.train_ips_per_gpu, pr=precision, src=source, disk=disk,
              p=spec.params_m)
