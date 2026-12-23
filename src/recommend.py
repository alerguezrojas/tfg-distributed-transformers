"""Which batch, strategy and precision to train a network with, from the analytical predictor.

Pure, like ``performance_model``: it only compares its predictions, so it is as good as they are and
says nothing about the quality the network will reach. The rule, in the order it is applied:

1. Precision: AMP on every GPU with Tensor cores, fp32 on the rest. The two are not compared by
   their predicted time, because they come from different models (three terms and FLOPs only) and the
   difference between the models would pass for a difference between the precisions.
2. Strategy: DDP when there are several GPUs, unless one of them alone is as fast (a job bound by
   the disk). When the network does not fit in one GPU, ``pipeline``, which splits it in two.
3. Batch per GPU: the smallest one, from ``MIN_BATCH`` up, whose epoch takes at most ``TOLERANCE``
   more than the fastest one that fits, up to ``MAX_BATCH``. Beyond that a larger batch only takes
   memory.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.performance_model import (
    DEFAULT_MICRO_BATCHES, THROUGHPUT_THREE_TERM, GpuSpec, ModelSpec, Prediction, predict,
)

MIN_BATCH = 16            # per GPU; smaller ones only when this does not fit
MAX_BATCH = 64            # per GPU, the largest one the predictor has been checked against measurements with
MIN_STEPS = 20            # steps per epoch: a batch that leaves fewer is not offered
TOLERANCE = 0.05
SPLIT_GPUS = 2            # ModelParallelViT splits the network in two

# Why a batch was chosen: a larger one was compared and gains almost nothing; it is the largest one
# compared and the smaller ones are slower; it is the largest that fits, because this GPU has no
# throughput that depends on the batch; or because all the ones that fit are below MIN_BATCH.
SATURATED, FASTEST, BLIND, ONLY_SMALL = "saturated", "fastest", "blind", "only_small"


@dataclass(frozen=True)
class Option:
    """One batch with its prediction. ``batch_per_gpu`` is what the training options take."""

    batch_per_gpu: int
    prediction: Prediction


@dataclass(frozen=True)
class Recommendation:
    strategy: str
    n_gpus: int                  # the ones it uses, which may be fewer than there are
    precision: str
    chosen: Option
    options: tuple[Option, ...]  # every batch that fits, smallest first
    reason: str                  # SATURATED | FASTEST | BLIND | ONLY_SMALL
    single_as_fast: bool = False   # several GPUs available, and one is as fast


def precision_for(gpu: GpuSpec) -> str:
    return "amp" if gpu.tensor_speedup > 1 else "fp32"


def _options(model: ModelSpec, gpu: GpuSpec, strategy: str, n_gpus: int, precision: str,
             train: int, val: int | None, disk: str, rc: float | None) -> list[Option]:
    """Every power of two that fits and leaves ``MIN_STEPS`` steps per epoch, smallest first."""
    split = n_gpus if strategy == "ddp" else 1
    found = []
    batch = 1
    while batch <= MAX_BATCH:
        if batch > 1 and train // (batch * split) < MIN_STEPS:
            break
        p = predict(strategy, model.name, gpu.name, n_gpus=n_gpus, dataset_size=train,
                    batch=batch * split, precision=precision, epochs=1, disk_type=disk,
                    nfs=disk == "nfs", rc_measured=rc, val_size=val, model=model,
                    micro_batches=DEFAULT_MICRO_BATCHES)
        if p is None or not p.fits_in_memory:
            break
        found.append(Option(batch, p))
        batch *= 2
    return found


def _choose(options: list[Option]) -> tuple[Option, str]:
    usual = [o for o in options if o.batch_per_gpu >= MIN_BATCH]
    if not usual:
        return options[-1], ONLY_SMALL
    if usual[0].prediction.throughput_model != THROUGHPUT_THREE_TERM:
        return usual[-1], BLIND
    fastest = min(o.prediction.time_per_epoch_total_s for o in usual)
    chosen = next(o for o in usual
                  if o.prediction.time_per_epoch_total_s <= fastest * (1 + TOLERANCE))
    return chosen, FASTEST if chosen is usual[-1] else SATURATED


def recommend(model: ModelSpec, gpu: GpuSpec, n_gpus: int, train: int, val: int | None = None,
              disk: str = "ssd", rc: float | None = None) -> Recommendation | None:
    """The settings for ``model`` on ``n_gpus`` x ``gpu``, or ``None`` when it fits in no way."""
    precision = precision_for(gpu)

    def attempt(strategy: str, n: int) -> Recommendation | None:
        options = _options(model, gpu, strategy, n, precision, train, val, disk, rc)
        if not options:
            return None
        chosen, reason = _choose(options)
        return Recommendation(strategy, n, precision, chosen, tuple(options), reason)

    single = attempt("single", 1)
    if single is None:
        return attempt("pipeline", SPLIT_GPUS) if n_gpus >= SPLIT_GPUS else None
    if n_gpus == 1:
        return single
    ddp = attempt("ddp", n_gpus)
    if ddp is None:
        return single
    as_fast = (single.chosen.prediction.time_per_epoch_total_s
               <= ddp.chosen.prediction.time_per_epoch_total_s * (1 + TOLERANCE))
    if as_fast:
        return Recommendation(single.strategy, 1, precision, single.chosen, single.options,
                              single.reason, single_as_fast=True)
    return ddp


def epochs_in(hours: float, epoch_s: float, error_pct: float | None = None) -> int:
    """Whole epochs that fit in ``hours``; with ``error_pct``, if each took that much longer."""
    return int(hours * 3600 // (epoch_s * (1 + (error_pct or 0.0) / 100)))
