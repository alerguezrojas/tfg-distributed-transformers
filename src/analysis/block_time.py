"""Block-by-block check of the three-term throughput model against the x-ray step.

The predictor models the training time of one image as ``a·F + b·A + d/B`` (GFLOPs of the
forward, GB saved for the backward, a fixed cost per optimizer step; ``THROUGHPUT_FITS``,
docs/performance_model.md §8). The x-ray step (``step_<EEE>.npz``) measures the forward and the
backward of every block of one real step with CUDA events. Charging each block its own share of
``F`` and ``A`` turns the model into a prediction per block that can be put next to the
measurement: where the model fails, and in which kind of block.

Pure NumPy: the costs per block come from ``src.model_profile.block_costs`` and the measured
arrays from the ``.npz`` files; ``scripts/block_time_study.py`` joins them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StepTimes:
    """Median over the captured steps of one run: per block forward and backward (ms for the
    whole batch), and the step without the cost of the measurement itself."""
    blocks: list[str]
    fwd_ms: np.ndarray
    bwd_ms: np.ndarray
    step_ms: float                  # step_ms - overhead_ms (NaN without overhead_ms)
    outside_fwd_ms: float           # forward of the leaf modules outside the blocks
    batch: int
    n_steps: int


def median_step(steps: list[dict], batch: int) -> StepTimes:
    """Median of the per-block times over several ``step_*.npz`` of one run (each a dict of
    arrays with ``blocks``, ``block_fwd_ms``, ``block_bwd_ms``, ``step_ms``, ``fwd_ms``,
    ``block`` and, in newer captures, ``overhead_ms``). All steps must share the blocks."""
    if not steps:
        raise ValueError("no steps")
    blocks = [str(b) for b in steps[0]["blocks"]]
    for s in steps[1:]:
        if [str(b) for b in s["blocks"]] != blocks:
            raise ValueError("steps of different models")
    fwd = np.nanmedian(np.stack([np.asarray(s["block_fwd_ms"], float) for s in steps]), axis=0)
    bwd = np.nanmedian(np.stack([np.asarray(s["block_bwd_ms"], float) for s in steps]), axis=0)

    def clean(s: dict) -> float:
        if "overhead_ms" not in s:
            return float("nan")
        return float(s["step_ms"]) - float(s["overhead_ms"])

    def outside(s: dict) -> float:
        return float(np.nansum(np.asarray(s["fwd_ms"], float)[np.asarray(s["block"]) < 0]))

    cleaned = np.array([clean(s) for s in steps])
    step = float(np.median(cleaned[np.isfinite(cleaned)])) if np.isfinite(cleaned).any() else float("nan")
    return StepTimes(blocks, fwd, bwd, step,
                     float(np.median([outside(s) for s in steps])), int(batch), len(steps))


def predict_block_ms(a_s_per_gflop: float, b_s_per_gb: float, gflops, saved_gb) -> np.ndarray:
    """Predicted forward + backward of each block for ONE image, in ms: ``a·F + b·A``."""
    return 1e3 * (a_s_per_gflop * np.asarray(gflops, float) + b_s_per_gb * np.asarray(saved_gb, float))


def measured_block_ms(times: StepTimes) -> np.ndarray:
    """Measured forward + backward of each block for ONE image, in ms."""
    return (times.fwd_ms + times.bwd_ms) / max(1, times.batch)


@dataclass(frozen=True)
class BlockComparison:
    blocks: list[str]
    measured_ms: np.ndarray         # per image
    predicted_ms: np.ndarray        # per image
    ratio: np.ndarray               # measured / predicted
    sum_error: float                # (Σ predicted - Σ measured) / Σ measured
    shape_error: float              # mean |ratio / median(ratio) - 1|: error in the profile across blocks
    bwd_over_fwd: float             # Σ backward / Σ forward (≈ 2 when the blocks are compute-bound)

    @property
    def block_errors(self) -> np.ndarray:
        """Per block ``predicted / measured - 1`` (the sign of ``sum_error``)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.measured_ms > 0, self.predicted_ms / self.measured_ms - 1.0, np.nan)


def compare_blocks(times: StepTimes, gflops, saved_gb, a_s_per_gflop: float,
                   b_s_per_gb: float) -> BlockComparison:
    """Measured against predicted, block by block, for one run."""
    meas = measured_block_ms(times)
    pred = predict_block_ms(a_s_per_gflop, b_s_per_gb, gflops, saved_gb)
    if meas.shape != pred.shape:
        raise ValueError(f"{meas.size} measured blocks, {pred.size} costs")
    ok = np.isfinite(meas) & (pred > 0)
    ratio = np.full(meas.shape, np.nan)
    ratio[ok] = meas[ok] / pred[ok]
    total_m, total_p = float(np.sum(meas[ok])), float(np.sum(pred[ok]))
    med = float(np.median(ratio[ok])) if ok.any() else float("nan")
    return BlockComparison(
        times.blocks, meas, pred, ratio,
        (total_p - total_m) / total_m if total_m > 0 else float("nan"),
        float(np.mean(np.abs(ratio[ok] / med - 1.0))) if ok.any() and med > 0 else float("nan"),
        float(np.nansum(times.bwd_ms) / np.nansum(times.fwd_ms)) if np.nansum(times.fwd_ms) > 0
        else float("nan"))


def predict_step_ms(a_s_per_gflop: float, b_s_per_gb: float, d_s_per_step: float,
                    total_gflops: float, total_saved_gb: float, batch: int) -> float:
    """The three-term model for a whole step of ``batch`` images, in ms."""
    per_img = a_s_per_gflop * total_gflops + b_s_per_gb * total_saved_gb
    return 1e3 * (batch * per_img + d_s_per_step)


def step_vs_reference(step_clean_ms: float, reference_ms: float) -> float:
    """``step / reference - 1``: the measured step without the cost of its own statistics
    against a clean step of the same model and batch (``paravit benchmark``: synthetic data, no
    monitor). The x-ray step runs from the start of the forward to ``optimizer.step()``, so it
    leaves out the copy to the GPU, ``zero_grad`` and ``scaler.update`` that the benchmark
    includes: a few per cent below 0 is expected; well above 0 means the hooks slow the step."""
    if not (reference_ms > 0 and np.isfinite(step_clean_ms)):
        return float("nan")
    return step_clean_ms / reference_ms - 1.0


def leaf_share(steps: list[dict]) -> np.ndarray:
    """Per block, median over the steps of the share of its forward that runs outside its leaf
    modules: ``(block_fwd_ms - Σ fwd_ms of its leaves) / block_fwd_ms``. That is the work between
    the modules (attention products in SDPA, reshapes, window partition, residual sums, masks):
    some of it has FLOPs (the attention products), some only moves memory."""
    shares = []
    for s in steps:
        fwd = np.asarray(s["block_fwd_ms"], float)
        leaf = np.asarray(s["fwd_ms"], float)
        owner = np.asarray(s["block"])
        inside = np.array([np.nansum(leaf[owner == i]) for i in range(fwd.size)])
        with np.errstate(divide="ignore", invalid="ignore"):
            shares.append(np.where(fwd > 0, (fwd - inside) / fwd, np.nan))
    return np.nanmedian(np.stack(shares), axis=0)
