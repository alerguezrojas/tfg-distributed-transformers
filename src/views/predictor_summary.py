"""The sentences that open the Predictor page (pure: no torch).

One answers for the chosen configuration (time per epoch and in total, memory per GPU, energy) and
carries the predictor's typical error; the other says how well the predictor has done against the
real runs on that GPU. Another summarises a benchmark report. The numbers come from
``performance_model.predict`` and ``run_estimate``, already computed by the caller.
"""
from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from src.i18n import tr

_VENDOR_PREFIXES = ("NVIDIA ", "Tesla ", "GeForce ")
_MODEL_SUFFIX = "_patch16_224"
_KWH_PRECISE_BELOW = 0.1        # below this many kWh the energy shows three decimals
NO_VALUE = "-"
_SECONDS_PER_MINUTE = 60


def duration_text(seconds: float | None) -> str:
    """'45 s', '32 min', '1 h 05 min'; '-' when unknown."""
    if seconds is None:
        return NO_VALUE
    if seconds < _SECONDS_PER_MINUTE:
        return f"{round(seconds)} s"
    total = round(seconds / _SECONDS_PER_MINUTE)
    if total < _SECONDS_PER_MINUTE:
        return f"{total} min"
    return f"{total // _SECONDS_PER_MINUTE} h {total % _SECONDS_PER_MINUTE:02d} min"


@dataclass(frozen=True)
class Plan:
    """What the predictor says about one configuration."""
    model: str
    gpu: str
    n_gpus: int
    strategy: str
    epoch_s: float
    epochs: int
    total_s: float
    vram_gb: float
    gpu_vram_gb: float | None
    fits: bool
    energy_kwh: float


def short_model(name: str) -> str:
    return name.replace(_MODEL_SUFFIX, "")


def short_gpu(name: str) -> str:
    """'Tesla T4' -> 'T4'."""
    for prefix in _VENDOR_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def _energy_text(kwh: float) -> str:
    return f"{kwh:.2f} kWh" if kwh >= _KWH_PRECISE_BELOW else f"{kwh:.3f} kWh"


def _where(plan: Plan) -> str:
    on = f"{plan.n_gpus} x {short_gpu(plan.gpu)}" if plan.n_gpus > 1 else short_gpu(plan.gpu)
    split = "" if plan.strategy == "single" else f" ({plan.strategy})"
    return tr("{m} on {on}{s}", "{m} en {on}{s}", m=short_model(plan.model), on=on, s=split)


def prediction_line(plan: Plan, typical_error_pct: float | None = None) -> str:
    """'vit_small on 2 x T4 (ddp): 4 min per epoch, 1 h 02 min for 15 epochs, 3.1 GB per GPU,
    0.21 kWh. Typical error 15 %.' A configuration that does not fit says so first."""
    text = tr("{w}: {e} per epoch, {t} for {n} epochs, {v:.1f} GB per GPU, {kw}.",
              "{w}: {e} por época, {t} para {n} épocas, {v:.1f} GB por GPU, {kw}.",
              w=_where(plan), e=duration_text(plan.epoch_s), t=duration_text(plan.total_s),
              n=plan.epochs, v=plan.vram_gb, kw=_energy_text(plan.energy_kwh))
    if not plan.fits:
        have = ("" if plan.gpu_vram_gb is None
                else tr(" and the GPU has {g:.0f} GB", " y la GPU tiene {g:.0f} GB", g=plan.gpu_vram_gb))
        text = tr("Does not fit in memory: it needs {v:.1f} GB per GPU{h}. ",
                  "No cabe en memoria: necesita {v:.1f} GB por GPU{h}. ", v=plan.vram_gb, h=have) + text
    if typical_error_pct is not None:
        text += tr(" Typical error {e:.0f} %.", " Error típico del {e:.0f} %.", e=typical_error_pct)
    return text


def typical_error(errors_pct: Sequence[float]) -> float | None:
    """Median absolute error (percent) of the predicted epoch time, None without runs."""
    values = [abs(e) for e in errors_pct]
    return statistics.median(values) if values else None


def validation_sentence(errors_pct: Sequence[float], gpu: str) -> str:
    """How the time prediction did against the real runs on ``gpu`` (signed errors, in percent)."""
    err = typical_error(errors_pct)
    if err is None:
        return tr("No real run on {g} has the data the predictor needs, so its error on this GPU "
                  "is not checked.", "Ningún run real en {g} tiene los datos que necesita el "
                  "predictor, así que no se comprueba su error en esta GPU.", g=gpu)
    n = len(errors_pct)
    runs = (tr("1 real run", "1 run real") if n == 1
            else tr("{n} real runs", "{n} runs reales", n=n))
    return tr("Against {r} on this GPU the median time error is {e:.0f} %.",
              "Frente a {r} en esta GPU, el error mediano del tiempo es del {e:.0f} %.",
              r=runs, e=err)


def benchmark_line(model: str, gpu: str, best_img_s: float | None, fastest_epoch_min: float | None,
                   max_batch: int | None) -> str | None:
    """'vit_base on T4, measured: up to 210 img/s, fastest epoch 3.2 min, largest batch 128.'"""
    parts = []
    if best_img_s:
        parts.append(tr("up to {v:.0f} img/s", "hasta {v:.0f} img/s", v=best_img_s))
    if fastest_epoch_min:
        parts.append(tr("fastest epoch {v:.1f} min", "época más rápida {v:.1f} min", v=fastest_epoch_min))
    if max_batch:
        parts.append(tr("largest batch {v}", "mayor batch {v}", v=max_batch))
    if not parts:
        return None
    return tr("{m} on {g}, measured: {p}.", "{m} en {g}, medido: {p}.", m=short_model(model),
              g=short_gpu(gpu), p=", ".join(parts))
