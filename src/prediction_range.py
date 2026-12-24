"""How far a real epoch may fall from the predicted one, from what the predictor got wrong before
(pure: no torch, no I/O).

``predict`` gives one figure. The runs already trained say how much to trust it: the ratio
*measured / predicted* of each different setup, and the range that holds the central 80 % of them
(split-conformal quantiles). The ratios are in ``docs/research/datos/error_predictor_runs.csv`` and
the constants below come from ``scripts/prediction_range_study.py report``, which also checks the
range on what it has not seen (``docs/performance_model.md`` §11).

There is no range where the runs do not back one: a throughput measured by the user
(``rc_measured``), strategies with few or no runs, and full precision, whose 14 setups go from 0.24 to
1.82 times the prediction and tell nothing of a GPU or a dataset left out.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.performance_model import THROUGHPUT_THREE_TERM, Prediction

#: Share of the setups that the range is made to hold.
COVERAGE = 0.8
#: What it held of the setups of a dataset left out when making it: the hardest of the three checks
#: (78 % with another network and 82 % with another GPU).
NEW_DATASET_COVERAGE = 0.65
#: ``--inspect grad-monitor`` reads the gradient of every layer in every batch: the seven runs with it
#: took 2.4 to 9.2 times the prediction, and no other passed 2.2. The range does not count it.
EXCLUDED_OPTION = "--inspect grad-monitor"
#: Strategies whose runs are among the ratios.
STRATEGIES = ("single", "ddp")


@dataclass(frozen=True)
class RangeFit:
    low: float                  # measured / predicted
    high: float
    setups: int                 # different setups it comes from


#: Mixed precision (three terms): 179 runs of 24/12/2026, ``scripts/prediction_range_study.py report``.
RANGES = {THROUGHPUT_THREE_TERM: RangeFit(0.80, 1.40, 77)}


def quantile_range(ratios: Sequence[float], coverage: float = COVERAGE) -> tuple[float, float]:
    """The range that a new ratio falls in with probability ``coverage`` if it is like the others:
    the order statistics of split-conformal prediction, a little wider than the plain quantiles."""
    ordered, n = sorted(ratios), len(ratios)
    if n < 2:
        raise ValueError("at least two ratios are needed")
    tail = round((n + 1) * (1 - coverage) / 2, 9)           # 100 * 0.1 is 9.999999...
    low, high = math.floor(tail) - 1, math.ceil((n + 1) - tail) - 1
    return ordered[max(low, 0)], ordered[min(high, n - 1)]


def time_range(p: Prediction) -> RangeFit | None:
    """The range of *measured / predicted* for a prediction, or ``None`` if the runs do not back one."""
    return RANGES.get(p.throughput_model) if p.strategy in STRATEGIES else None
