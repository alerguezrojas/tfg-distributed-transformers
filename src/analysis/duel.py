"""Two networks on the same images (docs/diseno_frente.md): who answers what, whether the difference may be
chance, whether the two together do better and whether the lead goes by kinds of image. Pure NumPy.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.analysis._common import predict
from src.analysis.dynamics import sample_correct
from src.analysis.relief import shortfall

BOTH, FIRST, SECOND, NEITHER = range(4)     # who answers an image well
CLEAR = 0.25                                # a difference in the error that is worth looking at
FEW = 10                                    # with fewer images with a clear lead, nothing is said of zones
GATHERED = 0.2                              # correlation with the neighbours from which the lead goes by zones
_SHUFFLES = 200


@dataclass(frozen=True)
class Answers:
    """Of one network: probabilities ``(N, C)`` and the threshold of the tasks that have one."""
    probs: np.ndarray
    threshold: float = 0.5

    def right(self, targets: np.ndarray, task: str) -> np.ndarray:
        return np.asarray(sample_correct(self.probs, targets, task, self.threshold), dtype=bool)


@dataclass(frozen=True)
class Score:
    """How many images each of the two answers well, and their mean."""
    images: int
    right: tuple[float, float]
    chance: float           # probability of a difference as large as this one if both were as good
    joint: float
    joint_chance: float     # the same probability, for the mean against the better one


def by_chance(only_one: int, only_other: int) -> float:
    """Exact McNemar test: of the images that only one of the two answers well, whether they are split as a coin
    would. The ones both answer alike say nothing of which is better."""
    n, k = only_one + only_other, np.arange(min(only_one, only_other) + 1)
    log = np.concatenate(([0.0], np.cumsum(np.log(np.arange(1, n + 1)))))       # of the factorials
    return min(1.0, 2 * float(np.exp(log[n] - log[k] - log[n - k] - n * np.log(2)).sum()))


def _against(a: np.ndarray, b: np.ndarray) -> float:
    return by_chance(int((a & ~b).sum()), int((~a & b).sum()))


def score(first: Answers, second: Answers, targets: np.ndarray, task: str) -> Score:
    a, b = first.right(targets, task), second.right(targets, task)
    mean = Answers((np.asarray(first.probs, dtype=np.float64) + np.asarray(second.probs, dtype=np.float64)) / 2,
                   (first.threshold + second.threshold) / 2).right(targets, task)
    best = max(a.mean(), b.mean())          # if both are, the one that leaves more to chance: the order says nothing
    return Score(len(a), (float(a.mean()), float(b.mean())), _against(a, b), float(mean.mean()),
                 max(_against(mean, x) for x in (a, b) if x.mean() == best))


def who(first: Answers, second: Answers, targets: np.ndarray, task: str) -> np.ndarray:
    """``(N,)`` BOTH, FIRST, SECOND or NEITHER."""
    a, b = first.right(targets, task), second.right(targets, task)
    return np.select([a & b, a, b], [BOTH, FIRST, SECOND], NEITHER)


def lead(first: Answers, second: Answers, targets: np.ndarray, task: str) -> np.ndarray:
    """``(N,)`` from -1 to 1: how much lower the error of the first is; negative, that of the second."""
    return shortfall(second.probs, targets, task) - shortfall(first.probs, targets, task)


def by_class(answers: Answers, targets: np.ndarray, task: str) -> tuple[np.ndarray, np.ndarray]:
    """``(C,)`` images of each class and in how many the network says it. A yes or no counts as two classes, the
    second one that of the no."""
    has, says = np.asarray(targets) > 0, predict(np.asarray(answers.probs, dtype=np.float64), task, answers.threshold)
    if task == "binary":
        has, says = np.hstack([has, ~has]), np.hstack([says, ~says])
    return has.sum(axis=0), (has & says).sum(axis=0)


def gathered(ahead: np.ndarray, near: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """How much the lead of an image is like that of its neighbours (correlation, up to 1) and what chance alone gives
    19 times out of 20, by shuffling the images."""
    def likeness(v: np.ndarray) -> float:
        around = v[near].mean(axis=1)
        return float(np.corrcoef(v, around)[0, 1]) if v.std() > 0 and around.std() > 0 else 0.0

    rng = np.random.default_rng(seed)
    return likeness(ahead), float(np.quantile([likeness(rng.permutation(ahead)) for _ in range(_SHUFFLES)], 0.95))


def zones(ahead: np.ndarray, maps: Sequence[tuple[float, float]]) -> str:
    """Whether the lead goes by kinds of image: ``yes``, ``some``, ``no``, or ``few`` if hardly any image has a clear
    one. ``maps``: what ``gathered`` gives on that of each network. They have to agree, or it is not said."""
    if (np.abs(ahead) >= CLEAR).sum() < FEW:
        return "few"
    if not maps or not all(found > random for found, random in maps):
        return "no"
    return "yes" if all(found >= GATHERED for found, _ in maps) else "some"
