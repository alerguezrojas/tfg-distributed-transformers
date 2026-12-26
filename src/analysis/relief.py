"""Where the network fails: the followed images on a map, with their error as the height (docs/diseno_relieve.md).

* **The map** (:func:`floor`) is the arrangement of the last epoch, on two axes, and the same for all of
  them: only the heights change, so a place can be watched while it sinks or not.
* **The height** (:func:`shortfall`) is how far the network is from being sure of the right answer. It is
  bounded and means the same for every task, unlike the loss.
* **Alone or together** (:func:`company`): a failure among images that are answered well is one of that image
  (a doubtful label, an odd picture); one among other failures, of a whole group the network does not tell apart.
"""
from __future__ import annotations

import numpy as np

from src.analysis.cloud import K, common_axes, nearest, place

HIGH = 0.5                  # the right answer has less than half of the probability
LOW = 0.25

ALONE, TOGETHER = "alone", "together"


def shortfall(probs: np.ndarray, targets: np.ndarray, task: str) -> np.ndarray:
    """``(M,)`` 0-1: what the right answer lacks to be sure. With several labels per image (or a single
    yes or no), that of the one answered worst."""
    p, y = np.asarray(probs, dtype=np.float64), np.asarray(targets) > 0
    if task == "multiclass":
        return np.clip(1 - (p * y).sum(axis=1), 0, 1)
    return np.abs(p - y).max(axis=1)


def floor(last: np.ndarray) -> tuple[np.ndarray, float]:
    """``(M, 2)``, each image on the two principal axes of the last epoch, and the variance they keep."""
    axes = common_axes(last)
    axes.components[2] = 0
    xyz, kept = place(last, axes)
    return xyz[:, :2], kept


def company(height: np.ndarray, near: np.ndarray) -> tuple[np.ndarray, dict[str, list[int]]]:
    """The mean height of the neighbours of each image and, among the high ones, those that are alone and those
    in a high zone, the clearest first. The rest are in between and in neither list."""
    around = height[near].mean(axis=1)
    high = height >= HIGH
    alone, together = np.flatnonzero(high & (around <= LOW)), np.flatnonzero(high & (around >= HIGH))
    return around, {ALONE: alone[np.argsort(around[alone] - height[alone], kind="stable")].tolist(),
                    TOGETHER: together[np.argsort(-around[together] - height[together], kind="stable")].tolist()}


def neighbourhood(last: np.ndarray) -> np.ndarray:
    """``(M, K)``: the images most alike to each one at the last epoch, on the whole vector."""
    return nearest(last, K)
