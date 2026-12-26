"""Two networks on the same images (docs/diseno_frente.md): who answers what, whether the difference may be
chance, whether the two together do better and whether each one has its own kind of image. Pure NumPy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.analysis.dynamics import sample_correct
from src.analysis.relief import shortfall

BOTH, FIRST, SECOND, NEITHER = range(4)     # who answers an image well
CLEAR = 0.25                                # a difference in the error that is worth looking at
GATHERED = 0.2                              # correlation with the neighbours from which there are zones to look at
_SHUFFLES = 200


@dataclass(frozen=True)
class Answers:
    """Of one network: probabilities ``(M, C)`` and the threshold of the tasks that have one."""
    probs: np.ndarray
    threshold: float = 0.5


@dataclass(frozen=True)
class Duel:
    lead: np.ndarray        # (M,) from -1 to 1: how much lower the error of the first is; negative, that of the second
    who: np.ndarray         # (M,) BOTH, FIRST, SECOND or NEITHER
    right: tuple[float, float]
    chance: float           # probability of a difference as large as this one if both were as good
    joint: float            # share answered well by the mean of the two
    joint_chance: float     # the same probability, for the mean against the better one


def by_chance(only_one: int, only_other: int) -> float:
    """Exact McNemar test: of the images that only one of the two answers well, whether they are split as a coin
    would. The ones both answer alike say nothing of which is better."""
    n, k = only_one + only_other, min(only_one, only_other)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def _against(a: np.ndarray, b: np.ndarray) -> float:
    return by_chance(int((a & ~b).sum()), int((~a & b).sum()))


def duel(first: Answers, second: Answers, targets: np.ndarray, task: str) -> Duel:
    a, b = (np.asarray(sample_correct(x.probs, targets, task, x.threshold), dtype=bool) for x in (first, second))
    mean = (np.asarray(first.probs, dtype=np.float64) + np.asarray(second.probs, dtype=np.float64)) / 2
    joint = np.asarray(sample_correct(mean, targets, task, (first.threshold + second.threshold) / 2), dtype=bool)
    better = a if a.mean() >= b.mean() else b
    return Duel(
        lead=shortfall(second.probs, targets, task) - shortfall(first.probs, targets, task),
        who=np.select([a & b, a, b], [BOTH, FIRST, SECOND], NEITHER), right=(float(a.mean()), float(b.mean())),
        chance=_against(a, b), joint=float(joint.mean()), joint_chance=_against(joint, better))


def gathered(lead: np.ndarray, near: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """How much the lead of an image is like that of its neighbours (correlation, up to 1) and what chance alone gives
    19 times out of 20, by shuffling the images."""
    def likeness(v: np.ndarray) -> float:
        around = v[near].mean(axis=1)
        return float(np.corrcoef(v, around)[0, 1]) if v.std() > 0 and around.std() > 0 else 0.0

    rng = np.random.default_rng(seed)
    return likeness(lead), float(np.quantile([likeness(rng.permutation(lead)) for _ in range(_SHUFFLES)], 0.95))
