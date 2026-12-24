"""Occlusion maps: which parts of an image hold up a prediction (``paravit explain``).

The image is split in a grid; each cell is covered with the mean colour of the image and the
network answers again. What the probability of a class falls is how much that cell held it up (a
negative fall: covering it makes the class *more* likely). It works with any architecture, one
sweep serves every class, and the number can be read as it is.

Why not Grad-CAM, which the monitor stores: measured on ten trained models (``docs/explicar.md``),
covering what Grad-CAM marks hurt more than covering the same shape elsewhere in 54-96 % of the
images, and in ViT-Ti and ViT-S on DermaMNIST no more than a disc in the centre of the image.

A map always has a hottest cell, even when the network looks at nothing in particular, so every
map comes with a check: covering its hottest cells together against covering the same shape moved
elsewhere (:class:`Check`)."""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

#: Grids tried in order when there is a time limit: the finest that fits.
GRIDS = (7, 5, 4)
#: Parts per side at most when the grid follows the tiles of a mosaic.
_MAX_TILED = 8
#: Share of the cells that the check covers.
HOT_SHARE = 0.2
#: The fall must be at least this, and this many times that of the moved shape, to say that the
#: map points at something.
MIN_FALL, MIN_TIMES = 0.05, 2.0
#: Without a clear check, the fall that gets the full colour (a larger peak, its own): a map that
#: points at nothing stays pale. A clear map always uses its own peak, because in a saturated
#: answer (100 %) each part alone moves tenths of a point and all together, tens.
FULL_COLOUR = 0.1

#: ``(N, C, H, W)`` images to ``(N, K)`` probabilities.
Probabilities = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Check:
    """Probability of the explained class: whole image, hottest cells covered, and the same shape
    covered in other places (mean)."""
    covered: float                  # share of the image that is covered
    before: float
    hot: float
    moved: float

    @property
    def clear(self) -> bool:
        fall, other = self.before - self.hot, self.before - self.moved
        return fall >= MIN_FALL and fall >= MIN_TIMES * other


def full_colour(peak: float, clear: bool) -> float:
    """The change of probability that takes the strongest colour in the picture of a map."""
    return peak if clear and peak > 0 else max(peak, FULL_COLOUR)


@dataclass(frozen=True)
class Explanation:
    drops: torch.Tensor             # (K, g, g): fall of each class when each cell is covered
    probabilities: torch.Tensor     # (K,) of the whole image
    check: Check


def cover(image: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """``image`` (C, H, W) once per mask of ``cells`` (M, g, g; True = covered with the mean of the
    image). The edges are the nearest pixels: cells differ in one pixel at most."""
    (h, w), g = image.shape[-2:], cells.shape[-1]
    rows = torch.arange(h, device=image.device) * g // h
    cols = torch.arange(w, device=image.device) * g // w
    mask = cells.to(image.device)[:, rows][:, :, cols][:, None]
    return torch.where(mask, image.mean(dim=(1, 2), keepdim=True)[None], image[None])


def _batched(probabilities: Probabilities, image: torch.Tensor, cells: torch.Tensor,
             batch: int) -> torch.Tensor:
    return torch.cat([probabilities(cover(image, part)).float().cpu() for part in cells.split(batch)])


def hottest(drops: torch.Tensor) -> torch.Tensor:
    """Mask (g, g) of the ``HOT_SHARE`` cells with the largest fall."""
    k = max(1, round(HOT_SHARE * drops.numel()))
    mask = torch.zeros(drops.numel(), dtype=torch.bool)
    mask[drops.flatten().argsort(descending=True, stable=True)[:k]] = True
    return mask.view_as(drops)


def moved(mask: torch.Tensor) -> torch.Tensor:
    """The same shape in four other places (wrapping round the edges; three in a 2 x 2 grid)."""
    g = mask.shape[-1]
    half = g // 2
    # With an even side, moving by -half is moving by half: the fourth place needs another shift.
    last = (-half, half) if g % 2 else (half, g // 4)
    return torch.stack([mask.roll(shift, (0, 1)) for shift in
                        dict.fromkeys(((half, 0), (0, half), (half, half), last))])


@torch.inference_mode()
def occlusion(probabilities: Probabilities, image: torch.Tensor, target: int, *,
              negative: bool = False, grid: int = GRIDS[0], batch: int = 16) -> Explanation:
    """Map of every class for one transformed ``image`` (C, H, W), checked for ``target``. With
    ``negative`` what is explained is the absence of ``target`` (binary tasks)."""
    base = probabilities(image[None]).float().cpu()[0]
    cells = torch.eye(grid * grid, dtype=torch.bool).view(-1, grid, grid)
    drops = (base - _batched(probabilities, image, cells, batch)).T.reshape(-1, grid, grid)
    hot = hottest(-drops[target] if negative else drops[target])
    after = _batched(probabilities, image, torch.cat([hot[None], moved(hot)]), batch)[:, target]
    before = base[target]
    if negative:
        before, after = 1 - before, 1 - after
    return Explanation(drops, base, Check(float(hot.float().mean()), float(before), float(after[0]),
                                          float(after[1:].mean())))


def passes(grid: int) -> int:
    """Images the network sees for one map, at most."""
    return grid * grid + 6


def grids_for(tiles: int | None) -> tuple[int, ...]:
    """Grids for an image, the finest first. In a mosaic of ``tiles`` (4 x 4, 6 x 6) the parts are
    whole tiles or quarters of them, so that no part mixes two pieces of tissue."""
    side = math.isqrt(tiles) if tiles else 0
    if side < 2 or side * side != tiles:
        return GRIDS
    return (2 * side, side) if 2 * side <= _MAX_TILED else (side,)


def grid_that_fits(probabilities: Probabilities, image: torch.Tensor, seconds: float,
                   grids: tuple[int, ...] = GRIDS) -> int | None:
    """The finest of ``grids`` whose map should take under ``seconds`` here, by timing one pass
    (after another to warm up); ``None`` if not even the coarsest fits."""
    with torch.inference_mode():
        probabilities(image[None]).cpu()
        start = time.perf_counter()
        probabilities(image[None]).cpu()
    one = time.perf_counter() - start
    return next((g for g in grids if passes(g) * one <= seconds), None)
