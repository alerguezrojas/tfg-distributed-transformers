"""Two networks on the same images (src/analysis/duel.py)."""
from math import comb

import numpy as np
import pytest

from src.analysis.duel import BOTH, FIRST, NEITHER, SECOND, Answers, by_chance, by_class, gathered, lead, score, who, zones

TRUE = np.eye(3)[[0, 1, 2, 0]]


def _sure(classes, p=0.8):
    return np.where(np.eye(3)[classes] > 0, p, (1 - p) / 2)


def test_who_answers_each_image_well_and_by_how_much():
    first, second = Answers(_sure([0, 1, 0, 1])), Answers(_sure([0, 0, 2, 1], 0.6))
    assert who(first, second, TRUE, "multiclass").tolist() == [BOTH, FIRST, SECOND, NEITHER]
    s = score(first, second, TRUE, "multiclass")
    assert s.images == 4 and s.right == (0.5, 0.5)
    np.testing.assert_allclose(lead(first, second, TRUE, "multiclass"), [0.2, 0.6, -0.5, -0.1], atol=1e-9)     # also if both fail


def test_the_two_together_are_the_mean_of_their_answers():
    first, second = Answers(_sure([0, 1, 0, 0], 0.5)), Answers(_sure([0, 0, 2, 0], 0.9))
    d = score(first, second, TRUE, "multiclass")
    assert d.joint == 0.75 and d.right == (0.75, 0.75)                          # the surer one prevails


def test_with_thresholds_each_one_uses_its_own_and_together_the_mean():
    y = np.array([[1], [1], [0]])
    two = Answers(np.array([[0.35], [0.2], [0.1]]), 0.3), Answers(np.array([[0.6], [0.8], [0.2]]), 0.7)
    assert who(*two, y, "binary").tolist() == [FIRST, SECOND, BOTH]
    assert score(*two, y, "binary").joint == pytest.approx(1 / 3)               # 0.475 and 0.5 against 0.5


def test_if_both_are_as_good_the_order_does_not_change_what_is_said_of_the_two_together():
    rng = np.random.default_rng(3)
    y, tied = np.eye(2)[rng.integers(0, 2, 60)], None
    for _ in range(500):
        a, b = (Answers(p / p.sum(axis=1, keepdims=True)) for p in rng.random((2, 60, 2)) + 0.5 * y)
        if score(a, b, y, "multiclass").right[0] == score(a, b, y, "multiclass").right[1]:
            tied = score(a, b, y, "multiclass"), score(b, a, y, "multiclass")
            assert tied[0].joint_chance == tied[1].joint_chance
    assert tied


def test_each_class_and_in_how_many_of_its_images_it_is_said():
    images, said = by_class(Answers(_sure([0, 1, 0, 1])), TRUE, "multiclass")
    assert (images.tolist(), said.tolist()) == ([2, 1, 1], [1, 1, 0])
    images, said = by_class(Answers(np.array([[0.9], [0.4], [0.1]])), np.array([[1], [1], [0]]), "binary")
    assert (images.tolist(), said.tolist()) == ([2, 1], [1, 1])                 # the yes, and the no
    # The probabilities are saved with half precision: the threshold is compared with all of its digits.
    p = np.array([[0.3]], dtype=np.float16)
    assert by_class(Answers(p, 0.3), np.array([[1]]), "multilabel")[1].tolist() == [int(float(p[0, 0]) > 0.3)]


@pytest.mark.parametrize("a, b", [(0, 0), (1, 0), (28, 41), (51, 42), (106, 35), (300, 310), (0, 40)])
def test_chance_is_the_exact_mcnemar_test(a, b):
    n = a + b                                               # every split that is no likelier than this one
    expected = sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= comb(n, a)) / 2 ** n
    assert by_chance(a, b) == by_chance(b, a) == pytest.approx(expected)


def test_chance_with_as_many_images_as_a_large_validation():
    assert by_chance(30_000, 30_000) == 1 and by_chance(29_000, 31_000) == pytest.approx(3.4e-16, rel=0.2)


def test_differences_that_gather_are_told_from_scattered_ones():
    n, rng = 200, np.random.default_rng(1)
    near = np.array([[(i + k) % n for k in range(1, 11)] for i in range(n)])
    zone = np.where(np.arange(n) < n // 2, 0.5, -0.5) + rng.normal(0, 0.1, n)
    value, chance = gathered(zone, near)
    assert value > 0.8 > chance
    value, chance = gathered(rng.permutation(zone), near)
    assert abs(value) < 0.2 and 0 < chance < 0.3


def test_two_equal_networks_have_no_zones_nor_differences():
    two = [Answers(_sure([0, 1, 0, 1]))] * 2
    ahead = lead(*two, TRUE, "multiclass")
    assert score(*two, TRUE, "multiclass").chance == 1 and not ahead.any() and gathered(ahead, np.array([[1], [0], [3], [2]]))[0] == 0


@pytest.mark.parametrize("clear, maps, said", [
    (9, [(0.9, 0.1), (0.9, 0.1)], "few"), (10, [(0.3, 0.1), (0.2, 0.1)], "yes"), (10, [(0.3, 0.1), (0.19, 0.1)], "some"),
    (10, [(0.3, 0.1), (0.05, 0.1)], "no"), (10, [(0.3, 0.4), (0.3, 0.1)], "no"), (10, [(0.3, 0.1)], "yes"), (10, [], "no")])
def test_zones_are_only_said_if_both_maps_agree_and_there_is_something_to_look_at(clear, maps, said):
    ahead = np.zeros(100)
    ahead[:clear] = -0.25
    assert zones(ahead, maps) == said
