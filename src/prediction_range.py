"""How far a real epoch may fall from the predicted one, from what the predictor got wrong before
(pure: no torch, no I/O).

``predict`` gives one figure. The runs already trained say how much to trust it: the ratio
*measured / predicted* of each different setup, and the range that holds the central 80 % of them
(split-conformal quantiles). The ratios are in ``docs/research/datos/error_predictor_runs.csv`` and
the constants below come from ``scripts/prediction_range_study.py report``, which also checks the
range on what it has not seen (``docs/performance_model.md`` §11).

The range is only for setups like those behind it (:func:`time_range`): the same GPUs, with one
process or the two T4s of Kaggle, limited by the compute and with nothing that the predictor does
not count. In the rest there is none: the runs do not back one. Mixed and full precision have a range
each, since the speed comes from a different fit.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.performance_model import THROUGHPUT_THREE_TERM, Prediction, gpu_spec, slow_in_fp32

#: Share of the setups that the range is made to hold.
COVERAGE = 0.8
#: ``(GPU, strategy, number of GPUs)`` of the runs in mixed precision. Another GPU gets the speed of the
#: 3060 Ti moved by its datasheet, which on the T4 was 1.5 times too fast: its error is not the one
#: measured here.
MEASURED = frozenset({("RTX 3060 Ti", "single", 1), ("Tesla T4", "single", 1), ("Tesla T4", "ddp", 2),
                      ("Tesla V100", "single", 1)})
#: The V100 has no run in full precision limited by the compute.
MEASURED_IN = {"amp": MEASURED, "fp32": MEASURED - {("Tesla V100", "single", 1)}}
#: Nested networks (``elastic.ELASTIC_NAMES``) train a different width at each step
#: (docs/performance_model.md, section 10): their runs took 0.73 to 0.79 times the prediction, which
#: is for the full width alone. Their ``.ffnNN`` submodels are networks like any other.
JOINT_MODELS = ("matvit_tiny_patch16_224", "matvit_small_patch16_224", "matvit_base_patch16_224")
#: The smallest training set of the runs, rounded down: in a tiny one the fixed costs rule.
MIN_IMAGES = 3500
#: The smallest batch per GPU of the runs: below it the fixed cost per step rules.
MIN_BATCH = 8


@dataclass(frozen=True)
class RangeFit:
    low: float                  # measured / predicted
    high: float
    setups: int                 # different setups it comes from
    new_dataset: float          # share it held of the setups of a dataset left out when making it


#: Mixed precision (three terms): runs of 24/12/2026, ``scripts/prediction_range_study.py report``.
MIXED_PRECISION = RangeFit(0.92, 1.39, 70, 0.64)
#: Full precision, the same runs and script, without ConvNeXt (``slow_in_fp32``).
FULL_PRECISION = RangeFit(0.84, 1.19, 28, 0.79)
RANGES = {"amp": MIXED_PRECISION, "fp32": FULL_PRECISION}


def quantile_range(ratios: Sequence[float], coverage: float = COVERAGE) -> tuple[float, float]:
    """The range that a new ratio falls in with probability ``coverage`` if it is like the others:
    the order statistics of split-conformal prediction, a little wider than the plain quantiles."""
    ordered, n = sorted(ratios), len(ratios)
    if n < 2:
        raise ValueError("at least two ratios are needed")
    tail = round((n + 1) * (1 - coverage) / 2, 9)           # 100 * 0.1 is 9.999999...
    low, high = math.floor(tail) - 1, math.ceil((n + 1) - tail) - 1
    return ordered[max(low, 0)], ordered[min(high, n - 1)]


def backed(gpu: str, strategy: str, n_gpus: int, bottleneck: str, n_train: int, model: str, precision: str,
           batch_per_gpu: int) -> bool:
    """Whether a setup is like those of the runs (the study filters them with this same function)."""
    known = gpu_spec(gpu)
    return (known is not None and (known.name, strategy, n_gpus) in MEASURED_IN.get(precision, ())
            and bottleneck != "io" and n_train >= MIN_IMAGES and batch_per_gpu >= MIN_BATCH
            and not slow_in_fp32(model, precision))


def time_range(p: Prediction, n_train: int, *, uncounted: bool = False) -> RangeFit | None:
    """The range of *measured / predicted* for a prediction, or ``None`` if the runs do not back one.
    ``uncounted``: the run will do work that the predictor leaves out (deep inspection,
    ``data.color_jitter``, gradient checkpointing...)."""
    if uncounted or p.model_name in JOINT_MODELS or p.optimizer_shards > 1 \
            or p.throughput_model != THROUGHPUT_THREE_TERM:
        return None
    like_the_runs = backed(p.gpu_name, p.strategy, p.n_gpus, p.bottleneck, n_train, p.model_name, p.precision,
                           p.batch_per_gpu)
    return RANGES[p.precision] if like_the_runs else None
