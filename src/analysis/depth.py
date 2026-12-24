"""In which block each answer is settled (docs/diseno_bloques.md), from what
``src/training/depth.py`` saved: the answer the network would give after each block.

An image is **settled at a block** when the answer read there is already the final one and no later
block changes it. A block that happens to agree and is contradicted afterwards does not count.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.analysis._common import predict
from src.analysis.dynamics import sample_correct


@dataclass(frozen=True)
class Reading:
    block: np.ndarray       # (M,) 1..L: where each image is settled
    settled: np.ndarray     # (L,) 0-1: images settled at that block or before
    right: np.ndarray       # (L,) 0-1: images whose answer at that block is right


def settled_at(answers: np.ndarray) -> np.ndarray:
    """``(L, M, C)`` hard answers → ``(M,)`` the first block, from 1, from which none changes."""
    same = (answers == answers[-1:]).all(axis=2)
    after = np.logical_and.accumulate(same[::-1], axis=0)       # same as the last one, from the end
    return len(answers) - after.sum(axis=0) + 1


def read_blocks(probs: np.ndarray, targets: np.ndarray, task: str, threshold: float = 0.5) -> Reading:
    p = np.asarray(probs, dtype=np.float64)
    block = settled_at(np.stack([predict(q, task, threshold) for q in p]))
    counts = np.bincount(block, minlength=len(p) + 1)[1:]
    right = np.array([sample_correct(q, targets, task, threshold).mean() for q in p])
    return Reading(block, counts.cumsum() / len(block), right)
