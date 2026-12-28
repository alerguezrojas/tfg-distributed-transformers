"""The network sheet by sheet: how the followed images are arranged after each block, and how much
training has changed that (docs/diseno_laminas.md).

What a block says of an image is a vector of hundreds of values, too much to keep at every epoch. Two
things of it are kept, worked out while the monitor predicts:

* :func:`plane`: the two directions in which the images differ most **in that block and epoch**. It
  needs nothing of the other epochs, so every one can be kept;
* :func:`alike`: how much the arrangement looks like the one the network had before its first step.

A plane has no left or right of its own: :func:`arrange` turns each one, without deforming it, to look like
the ones beside it.
"""
from __future__ import annotations

import numpy as np

_EXTRA = 10                 # directions worked out besides the two that are kept
_ROUNDS = 30
_BESIDE = 0.5               # weight of the next sheet against the same one an epoch before


def _gram(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0)
    return x @ x.T


def plane(x: np.ndarray) -> tuple[np.ndarray, float]:
    """``(M, 2)``: each image on the two principal axes of ``x`` ``(M, D)``, at a mean square distance of 1
    from the centre, and the fraction of the variance they keep. Zeros if all the images are the same."""
    g = _gram(x)
    total = float(np.trace(g))
    if total <= 0 or not np.isfinite(total):
        return np.zeros((len(g), 2)), 0.0
    # Orthogonal iteration from a fixed start: the whole decomposition would take seconds with 2 000 images.
    size = min(2 + _EXTRA, len(g))
    q = np.linalg.qr(np.random.default_rng(0).normal(size=(len(g), size)))[0]
    for _ in range(_ROUNDS):
        q = np.linalg.qr(g @ q)[0]
    values, vectors = np.linalg.eigh(q.T @ g @ q)
    values, axes = np.maximum(values[::-1][:2], 0), q @ vectors[:, ::-1][:, :2]
    xy = np.zeros((len(g), 2))
    xy[:, :axes.shape[1]] = axes * np.sqrt(values)
    return xy / np.sqrt((xy ** 2).sum(axis=1).mean()), float(values.sum()) / total


def alike(x: np.ndarray, start: np.ndarray) -> float:
    """Linear CKA (Kornblith et al., 2019) between two sets of vectors of the same images: 1 when they are
    arranged alike, whatever the turn or the scale; NaN if one of the two does not tell them apart."""
    a, b = _gram(x), _gram(start)
    size = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float((a * b).sum()) / size if size > 0 else float("nan")


def _turn(xy: np.ndarray, towards: np.ndarray) -> np.ndarray:
    """``xy`` turned (and mirrored if need be) to be as close as it can to ``towards``: orthogonal Procrustes."""
    u, _, vt = np.linalg.svd(xy.T @ towards)
    return xy @ (u @ vt)


def arrange(epochs: list[np.ndarray]) -> list[np.ndarray]:
    """``[(L, M, 2)]`` planes, one entry per epoch, turned so that a point can be followed: each one towards
    the same block an epoch before and the next block of its own. An epoch never moves the earlier ones."""
    out: list[np.ndarray] = []
    for planes in epochs:
        placed = np.asarray(planes, dtype=np.float64).copy()
        for b in range(len(placed) - 1, -1, -1):
            beside = placed[b + 1] if b + 1 < len(placed) else None
            if out:
                placed[b] = _turn(placed[b], out[-1][b] + (0 if beside is None else _BESIDE * beside))
            elif beside is not None:
                placed[b] = _turn(placed[b], beside)
        out.append(placed)
    return out
