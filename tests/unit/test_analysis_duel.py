"""Two networks on the same images (src/analysis/duel.py)."""
from math import comb

import numpy as np
import pytest

from src.analysis.duel import BOTH, FIRST, NEITHER, SECOND, Answers, by_chance, duel, gathered

TRUE = np.eye(3)[[0, 1, 2, 0]]


def _sure(classes, p=0.8):
    return np.where(np.eye(3)[classes] > 0, p, (1 - p) / 2)


def test_who_answers_each_image_well_and_by_how_much():
    first, second = Answers(_sure([0, 1, 0, 1])), Answers(_sure([0, 0, 2, 1], 0.6))
    d = duel(first, second, TRUE, "multiclass")
    assert d.who.tolist() == [BOTH, FIRST, SECOND, NEITHER] and d.right == (0.5, 0.5)
    np.testing.assert_allclose(d.lead, [0.2, 0.6, -0.5, -0.1], atol=1e-9)      # nearer the right answer, also if both fail


def test_the_two_together_are_the_mean_of_their_answers():
    first, second = Answers(_sure([0, 1, 0, 0], 0.5)), Answers(_sure([0, 0, 2, 0], 0.9))
    d = duel(first, second, TRUE, "multiclass")
    assert d.joint == 0.75 and d.right == (0.75, 0.75)                          # the surer one prevails


def test_with_thresholds_each_one_uses_its_own_and_together_the_mean():
    y = np.array([[1], [1], [0]])
    d = duel(Answers(np.array([[0.35], [0.2], [0.1]]), 0.3), Answers(np.array([[0.6], [0.8], [0.2]]), 0.7), y, "binary")
    assert d.who.tolist() == [FIRST, SECOND, BOTH] and d.joint == pytest.approx(1 / 3)     # 0.475 and 0.5 against 0.5


@pytest.mark.parametrize("a, b", [(0, 0), (1, 0), (28, 41), (51, 42), (106, 35), (300, 310)])
def test_chance_is_the_exact_mcnemar_test(a, b):
    n = a + b                                               # every split that is no likelier than this one
    expected = sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= comb(n, a)) / 2 ** n
    assert by_chance(a, b) == by_chance(b, a) == pytest.approx(expected)


def test_differences_that_gather_are_told_from_scattered_ones():
    n, rng = 200, np.random.default_rng(1)
    near = np.array([[(i + k) % n for k in range(1, 11)] for i in range(n)])
    zone = np.where(np.arange(n) < n // 2, 0.5, -0.5) + rng.normal(0, 0.1, n)
    value, chance = gathered(zone, near)
    assert value > 0.8 > chance
    value, chance = gathered(rng.permutation(zone), near)
    assert abs(value) < 0.2 and 0 < chance < 0.3


def test_two_equal_networks_have_no_zones_nor_differences():
    d = duel(Answers(_sure([0, 1, 0, 1])), Answers(_sure([0, 1, 0, 1])), TRUE, "multiclass")
    assert d.chance == 1 and not d.lead.any() and gathered(d.lead, np.array([[1], [0], [3], [2]]))[0] == 0
