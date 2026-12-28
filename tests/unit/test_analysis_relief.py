"""The error as a height over a map (src/analysis/relief.py)."""
import numpy as np
import pytest

from src.analysis.relief import ALONE, TOGETHER, company, floor, neighbourhood, shortfall


@pytest.mark.parametrize("task, probs, targets, want", [
    ("multiclass", [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], [[1, 0, 0], [0, 1, 0]], [0.3, 0.9]),
    ("binary", [[0.9], [0.9]], [[1], [0]], [0.1, 0.9]),
    ("multilabel", [[0.9, 0.2], [0.6, 0.6]], [[1, 1], [0, 1]], [0.8, 0.6]),         # the label answered worst
])
def test_the_height_is_what_the_right_answer_lacks(task, probs, targets, want):
    np.testing.assert_allclose(shortfall(np.array(probs), np.array(targets, np.uint8), task), want)


def test_the_map_has_the_two_axes_with_most_variance():
    x = np.random.default_rng(0).normal(size=(50, 6)) * [5, 3, 1, 0.1, 0.1, 0.1]
    xy, kept = floor(x)
    assert xy.shape == (50, 2) and xy[:, 0].var() > xy[:, 1].var() > 1 and 0.9 < kept < 1


def test_a_failure_alone_and_a_zone_of_failures():
    """Two groups far apart: one fails whole; in the other, a single image."""
    x = np.random.default_rng(0).normal(size=(40, 4))
    x[20:] += 100
    height = np.r_[np.full(20, 0.05), np.full(20, 0.9)]
    height[3] = 0.95
    near = neighbourhood(x)
    assert near.shape == (40, 10) and all(i not in row for i, row in enumerate(near))
    around, lists = company(height, near)
    assert lists[ALONE] == [3] and sorted(lists[TOGETHER]) == list(range(20, 40))
    assert around[3] == pytest.approx(0.05) and around[25] == pytest.approx(0.9)
    assert company(np.full(40, 0.1), near)[1] == {ALONE: [], TOGETHER: []}
