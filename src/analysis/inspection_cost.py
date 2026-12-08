"""Measured cost of recording a run (``--monitor``, ``--trace deep``), from earlier runs (pure: no torch, no I/O).

The Launch page shows what the options cost **as measured**, never a prediction (``AGENTS.md``: do not
predict what cannot be contrasted). Two figures, both from runs already in ``logs/``:

* **monitor**: the ``seconds`` of its ``inspection`` events (what one capture took, written after the
  ``epoch_end`` of the epoch, so it is *not* part of ``epoch_time_s``) against the epoch time of the
  same run. It is the cost of the capture only: the per-batch part of the monitor is in the
  reference below.
* **deep**: the epoch time of runs with ``--trace deep`` over the epoch time of runs of the same
  configuration without it: model, dataset, environment, strategy, precision, batch size, training
  images, resolution and whether the monitor was on (so its cost is not mixed in). If no pair is
  that alike, there is no figure: the key is never relaxed.

The runs compared are those of the same model; else of the same family (``vit``, ``swinv``...);
else those of other models, and the result says which. Both are epoch times (training and
validation); the reference is the training time of the epoch only. ``REFERENCE`` is the controlled
measure of ``docs/inspeccion.md`` ("Inventario"), also shown. ``tests/unit/test_inspection_cost.py``
checks it against its source CSV.
"""
from __future__ import annotations

import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Scope = Literal["model", "family", "other"]

#: Controlled measure (DermaMNIST, ViT-Ti at 224, batch 128, RTX 3060 Ti; two repetitions per option):
#: ``--monitor`` costs +9 % of the training time of an epoch and ``--trace deep --inspect grad-monitor``
#: multiplies it by 3.0. Source: ``docs/research/datos/sobrecoste_inspeccion.csv`` (``train_s_epoch2``).
REFERENCE_MONITOR_PCT = 9.0
REFERENCE_DEEP_FACTOR = 3.0
REFERENCE_SOURCE = "docs/research/datos/sobrecoste_inspeccion.csv"
#: Runs listed as the evidence of a figure (the most recent ones).
MAX_RUN_IDS = 5

_FAMILY = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class RunMeasure:
    """What one finished run says about the cost of recording (``None``: it does not say)."""

    run_id: str
    model: str
    dataset: str
    env: str
    strategy: str
    precision: str
    deep: bool
    epoch_s: float | None                # median ``epoch_time_s`` of the run (training and validation)
    capture_s: float | None = None       # mean ``seconds`` of its ``inspection`` events
    batch_size: int | None = None
    n_train: int | None = None
    img_size: int | None = None
    sort_key: str = ""                   # chronological (``timestamp_sort_key``): newest sorts last

    @property
    def family(self) -> str:
        return family_of(self.model)

    @property
    def monitor(self) -> bool:
        return self.capture_s is not None

    @property
    def config(self) -> tuple:
        """What must be equal for two runs to be timed against each other (the model apart)."""
        return (self.dataset, self.env, self.strategy, self.precision, self.batch_size, self.n_train,
                self.img_size, self.monitor)


@dataclass(frozen=True)
class MonitorCost:
    """Seconds one capture of the monitor took, and what share of an epoch that is."""

    scope: Scope
    n_runs: int
    models: tuple[str, ...]
    run_ids: tuple[str, ...]
    capture_s: float
    epoch_s: float
    capture_pct: float


@dataclass(frozen=True)
class DeepCost:
    """How many times longer an epoch lasts with ``--trace deep`` than without it."""

    scope: Scope
    n_runs: int                          # deep runs and baselines the ratio comes from
    models: tuple[str, ...]
    run_ids: tuple[str, ...]
    factor: float


def family_of(model: str) -> str:
    """``vit`` for ``vit_base_patch16_224``, ``swinv`` for ``swinv2_tiny_...``: the leading letters."""
    m = _FAMILY.match(model.lower())
    return m.group(0) if m else model.lower()


def same_model(a: str, b: str) -> bool:
    """``vit_base_patch16_224.augreg_in21k`` is the same network as ``vit_base_patch16_224``."""
    return a.split(".", 1)[0] == b.split(".", 1)[0]


def _tiers(runs: Sequence[RunMeasure], model: str) -> list[tuple[Scope, list[RunMeasure]]]:
    return [("model", [r for r in runs if same_model(r.model, model)]),
            ("family", [r for r in runs if r.family == family_of(model)]),
            ("other", list(runs))]


def _evidence(runs: Sequence[RunMeasure]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    models = tuple(sorted({r.model for r in runs}))
    ids = tuple(r.run_id for r in sorted(runs, key=lambda r: r.sort_key, reverse=True)[:MAX_RUN_IDS])
    return models, ids


def monitor_cost(runs: Sequence[RunMeasure], model: str) -> MonitorCost | None:
    """Capture time of the monitor in the closest runs that recorded it, None if no run did."""
    for scope, subset in _tiers([r for r in runs if r.model], model):
        usable = [r for r in subset if r.capture_s is not None and r.epoch_s and r.epoch_s > 0]
        if usable:
            models, ids = _evidence(usable)
            capture = statistics.median(r.capture_s for r in usable)
            epoch = statistics.median(r.epoch_s for r in usable)
            pct = statistics.median(100.0 * r.capture_s / r.epoch_s for r in usable)
            return MonitorCost(scope, len(usable), models, ids, capture, epoch, pct)
    return None


def deep_cost(runs: Sequence[RunMeasure], model: str) -> DeepCost | None:
    """Epoch-time ratio deep / not deep over configurations that have both, None if none does.

    A pair shares model, dataset, environment, strategy, precision, batch size, training images,
    resolution and monitor (``RunMeasure.config``): nothing else differs but the deep trace."""
    usable = [r for r in runs if r.model and r.epoch_s and r.epoch_s > 0]
    for scope, subset in _tiers(usable, model):
        ratios, used = [], []
        for key in {(r.model.split(".", 1)[0], *r.config) for r in subset}:
            same = [r for r in subset if (r.model.split(".", 1)[0], *r.config) == key]
            deep = [r for r in same if r.deep]
            plain = [r for r in same if not r.deep]
            if deep and plain:
                ratios.append(statistics.median(r.epoch_s for r in deep)
                              / statistics.median(r.epoch_s for r in plain))
                used += deep + plain
        if ratios:
            models, ids = _evidence(used)
            return DeepCost(scope, len(used), models, ids, statistics.median(ratios))
    return None


def overhead(runs: Sequence[RunMeasure], model: str, *, monitor: bool, deep: bool,
             ) -> tuple[MonitorCost | None, DeepCost | None]:
    """The measured cost of the options that are on (the other one is not looked up)."""
    return (monitor_cost(runs, model) if monitor else None,
            deep_cost(runs, model) if deep else None)

