"""A dataset as a pretrained network sees it, before training on it (docs/diseno_mapa.md). Pure NumPy.

Each image is the vector that a network nobody has fine-tuned gives of it. What is measured is always the same: the
:data:`K` images **of train** nearest to it (itself left out), on the whole vector. From there:

* which classes it will be hard to tell apart (:func:`by_class`): the ones whose images are near those of another;
* which images are worth a look (:func:`doubtful`): the ones whose neighbours are all of one other class;
* whether test is like train (:func:`beyond`), with val as the measure of what is usual.

How much each of them gets right, against real runs and labels changed on purpose: ``scripts/dataset_map_study.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.analysis.cloud import MIN_CLASS, common_axes, place

K = 10
USUAL = 0.05                # share of val that is farther from train than the limit, by construction
MIN_TRAIN = 3 * K           # with fewer images the neighbours are whatever there is
MIN_SPLIT = 50              # a split with fewer says nothing about where it falls
_BLOCK = 512


@dataclass(frozen=True)
class Seen:
    """What there is around each image ``(N,)``."""
    near: np.ndarray        # (N, K): positions of its neighbours in train, the nearest first
    share: np.ndarray       # 0-1: labels it has in common with its neighbours
    guess: np.ndarray       # the class most of them are of; -1 when an image can have several
    agree: np.ndarray       # 0-1: how many of them are of that class
    far: np.ndarray         # mean cosine distance to them


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def nearest(x: np.ndarray, train: np.ndarray, k: int = K) -> tuple[np.ndarray, np.ndarray]:
    """``(N, k)`` positions of the images of ``train`` nearest to each one, the nearest first and never itself, and their
    cosine distance. ``x``: unit vectors of all the images; ``train``: positions of the ones of train."""
    if len(train) < MIN_TRAIN:
        raise ValueError(f"{len(train)} images of train: at least {MIN_TRAIN} are needed")
    column = np.full(len(x), -1)
    column[train] = np.arange(len(train))
    who, dist = np.empty((len(x), k), dtype=np.int64), np.empty((len(x), k), dtype=np.float32)
    for a in range(0, len(x), _BLOCK):
        s = x[a:a + _BLOCK] @ x[train].T
        own = column[a:a + len(s)]
        s[np.flatnonzero(own >= 0), own[own >= 0]] = -np.inf
        some = np.argpartition(-s, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(some, np.argsort(-np.take_along_axis(s, some, axis=1), axis=1, kind="stable"), axis=1)
        who[a:a + len(s)] = train[order]
        dist[a:a + len(s)] = 1 - np.take_along_axis(s, order, axis=1)
    return who, dist


def _in_common(labels: np.ndarray, near: np.ndarray) -> np.ndarray:
    """``(N, k)``: labels in common over labels in total. Two images without any label count as alike."""
    y = np.asarray(labels) > 0
    out = np.empty(near.shape, dtype=np.float32)
    for i, row in enumerate(near):
        both, either = (y[row] & y[i]).sum(axis=1), (y[row] | y[i]).sum(axis=1)
        out[i] = np.where(either > 0, both / np.maximum(either, 1), 1.0)
    return out


def look(x: np.ndarray, train: np.ndarray, labels: np.ndarray, classes: np.ndarray | None, k: int = K) -> Seen:
    """``x``: unit vectors ``(N, D)``. ``classes``: the one of each image, or ``None`` if it can have several, and then the
    ``labels`` ``(N, C)`` in common are what counts."""
    near, dist = nearest(x, train, k)
    far = dist.mean(axis=1)
    if classes is None:
        share = _in_common(labels, near).mean(axis=1)
        return Seen(near, share, np.full(len(x), -1), np.zeros(len(x), dtype=np.float32), far)
    votes = np.zeros((len(x), int(classes.max()) + 1), dtype=np.float32)
    for rank in range(k):                       # a draw is for the class whose images are the nearer ones, all together
        votes[np.arange(len(x)), classes[near[:, rank]]] += 1 + (k - rank) / 1000
    count = np.floor(votes).astype(int)
    rows, guess = np.arange(len(x)), votes.argmax(axis=1)
    return Seen(near, (count[rows, classes] / k).astype(np.float32), guess, (count[rows, guess] / k).astype(np.float32), far)


@dataclass(frozen=True)
class ClassSeen:
    group: int
    n: int                  # images looked at
    share: float            # of their neighbours are of the class
    other: int              # the other class there is most of around them; -1 when there is none
    other_share: float


def by_class(near: np.ndarray, classes: np.ndarray, held: np.ndarray) -> list[ClassSeen]:
    """Each class by what is around its images among the ``held`` ones (positions), the hardest first; one with a handful of
    images is left out. The other class is the most common one, large or not: a trained network leans towards the large
    ones as well, and it is right about which one is confused more often than the one most above chance is."""
    c = int(classes.max()) + 1
    out = []
    for g in range(c):
        mine = held[classes[held] == g]
        if len(mine) < MIN_CLASS:
            continue
        around = np.bincount(classes[near[mine]].ravel(), minlength=c) / near[mine].size
        own = float(around[g])
        around[g] = 0.0
        o = int(around.argmax())
        out.append(ClassSeen(g, len(mine), own, o if around[o] > 0 else -1, float(around[o])))
    return sorted(out, key=lambda r: r.share)


def doubtful(seen: Seen, classes: np.ndarray) -> np.ndarray:
    """Positions of the images whose neighbours are *all* of one other class, the closest to them first: either the label is
    wrong or the image is one of the hard ones. Most of the wrong labels are not here."""
    odd = np.flatnonzero((seen.agree > 1 - 1e-6) & (seen.guess != classes))
    return odd[np.argsort(seen.far[odd], kind="stable")]


def beyond(far: np.ndarray, val: np.ndarray, split: np.ndarray) -> float | None:
    """Share of the images of ``split`` that are farther from train than all of val but its :data:`USUAL`. About that
    much means that it is like val; ``None`` when either has too few images."""
    if len(val) < MIN_SPLIT or len(split) < MIN_SPLIT:
        return None
    return float((far[split] > np.quantile(far[val], 1 - USUAL)).mean())


def differs(share: float | None, val: int, split: int) -> bool:
    """Whether :func:`beyond` is more than the draw of the images explains: three standard deviations over the usual, with
    the noise of the limit (which comes from ``val`` images) and that of the ``split`` ones."""
    return share is not None and share > USUAL + 3 * np.sqrt(USUAL * (1 - USUAL) * (1 / val + 1 / split))


def positions(x: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, float]:
    """``(N, 3)`` on the principal axes of train, and the share of the differences that they keep."""
    axes = common_axes(x[train])
    centre = x[train].mean(axis=0, dtype=np.float64)
    _, kept = place(x[train], axes)
    return ((x - centre) @ axes.components.T).astype(np.float32), kept
