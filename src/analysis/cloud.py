"""The monitored images as a cloud of points that moves during training.

Every image is a vector (the input of the last linear layer) at each inspected epoch. Two things
come out of it:

* **Where to draw it** (:func:`common_axes`): the three principal components of the *last* epoch, the
  same for all of them, so that a point can be followed from one epoch to the next. Each epoch is centred
  on its own mean: that the whole cloud drifts says nothing about the classes. These axes favour the
  last epoch by construction, so how separated the first ones look is not evidence on its own.
* **How ordered it is** (:func:`neighbours`): how much each image has in common with its nearest ones,
  measured on the *whole* vector, not on the drawing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

K = 10                      # neighbours of each image
MIN_CLASS = 5               # a class with fewer images says nothing about who is near it


@dataclass(frozen=True)
class Axes:
    components: np.ndarray  # (3, D); zero rows when the data have fewer than three


@dataclass(frozen=True)
class Neighbours:
    share: np.ndarray       # (M,) 0-1: labels each image has in common with its neighbours
    score: float            # their mean; per class first when each image has one class
    mixed: list[tuple[int, int, float]]     # (class, other, fraction of its neighbours of the other)


def common_axes(last: np.ndarray) -> Axes:
    """Principal axes of the last epoch, with a fixed sign (largest loading positive)."""
    x = np.asarray(last, dtype=np.float64)
    _, _, vt = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    comps = np.zeros((3, x.shape[1]))
    found = vt[:3]
    pivot = np.abs(found).argmax(axis=1)
    comps[:len(found)] = found * np.sign(found[np.arange(len(found)), pivot])[:, None]
    return Axes(comps)


def place(embeddings: np.ndarray, axes: Axes) -> tuple[np.ndarray, float]:
    """``(M, 3)`` positions of an epoch and the fraction of its variance they keep."""
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0)
    xyz = x @ axes.components.T
    total = float((x ** 2).sum())
    return xyz, float((xyz ** 2).sum()) / total if total > 0 else 0.0


def likeness(labels: np.ndarray) -> np.ndarray:
    """``(M, M)``: labels in common over labels in total (Jaccard) of each pair of images. With one
    class per image it is 1 for the same class and 0 for another."""
    y = (np.asarray(labels) > 0).astype(np.float32)
    both = y @ y.T
    n = y.sum(axis=1)
    either = n[:, None] + n[None, :] - both
    return np.where(either > 0, both / np.maximum(either, 1), 1.0)


def mean_share(share: np.ndarray, classes: np.ndarray | None) -> float:
    """Mean over the images, or over the classes, so that a big one does not decide the figure."""
    if classes is None:
        return float(share.mean())
    return float(np.mean([share[classes == c].mean() for c in np.unique(classes)]))


def chance(like: np.ndarray, classes: np.ndarray | None) -> float:
    """What :attr:`Neighbours.score` would be with neighbours taken at random."""
    m = len(like)
    return mean_share((like.sum(axis=1) - np.diag(like)) / (m - 1), classes)


def nearest(embeddings: np.ndarray, k: int = K) -> np.ndarray:
    """``(M, k)``: the images nearest to each one, itself left out, in no order."""
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0)
    sq = (x ** 2).sum(axis=1)
    dist = sq[:, None] + sq[None, :] - 2 * (x @ x.T)
    np.fill_diagonal(dist, np.inf)
    k = min(k, len(x) - 1)
    return np.argpartition(dist, k - 1, axis=1)[:, :k]


@dataclass(frozen=True)
class Newcomer:
    near: list[int]         # the images nearest to it, the nearest first
    rarity: float           # share of the images that are closer to their own neighbours than it is to its own


#: A newcomer farther from its neighbours than this share of the images is like nothing the network knows.
STRANGE = 0.99


def newcomer(vector: np.ndarray, embeddings: np.ndarray, k: int = K) -> Newcomer:
    """An image that is not among ``embeddings`` ``(M, D)``, by its vector ``(D,)`` at the same epoch. Its distance to
    the nearest ones is measured against that of the images themselves (Sun et al., 2022)."""
    x = np.asarray(embeddings, dtype=np.float64)
    centre = x.mean(axis=0)
    x = x - centre
    to_it = np.linalg.norm(x - (np.asarray(vector, dtype=np.float64) - centre), axis=1)
    near = np.argsort(to_it, kind="stable")[:min(k, len(x) - 1)]
    own = np.linalg.norm(x[nearest(x, k)] - x[:, None], axis=2).mean(axis=1)
    return Newcomer(near.tolist(), float((own < to_it[near].mean()).mean()))


def neighbours(embeddings: np.ndarray, like: np.ndarray, classes: np.ndarray | None, k: int = K) -> Neighbours:
    """``classes``: the class of each image, or ``None`` when an image can have several."""
    near = nearest(embeddings, k)
    share = np.take_along_axis(like, near, axis=1).mean(axis=1)
    return Neighbours(share, mean_share(share, classes), [] if classes is None else _mixed(near, classes))


def _mixed(near: np.ndarray, classes: np.ndarray, top: int = 3) -> list[tuple[int, int, float, float]]:
    """The classes with more neighbours of another one than chance would give, by how many more: ``(class, other,
    share, chance)``. Without chance, the largest class would come out as mixed with every other."""
    sizes = np.bincount(classes)
    random = sizes / (len(classes) - 1)
    out = []
    for a in np.unique(classes):
        mine = classes == a
        if mine.sum() < MIN_CLASS:
            continue
        around = np.bincount(classes[near[mine]].ravel(), minlength=len(sizes)).astype(float)
        around /= around.sum()
        more = around - random
        more[a] = 0.0
        b = int(more.argmax())
        if more[b] > 0:
            out.append((int(a), b, float(around[b]), float(random[b])))
    return sorted(out, key=lambda m: m[3] - m[2])[:top]
