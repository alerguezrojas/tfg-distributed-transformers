"""The cloud of monitored images: common axes and how ordered it is."""
import numpy as np
import pytest

from src.analysis.cloud import K, STRANGE, chance, common_axes, likeness, neighbours, newcomer, place


def _blobs(spread: float, n: int = 20, dim: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    classes = np.repeat([0, 1, 2], n)
    centres = np.eye(3, dim) * spread
    return centres[classes] + rng.normal(size=(3 * n, dim)), classes, np.eye(3)[classes]


def test_the_same_axes_place_every_epoch():
    early, _, _ = _blobs(0.0)
    late, _, _ = _blobs(20.0, seed=1)
    axes = common_axes(late)
    xyz, kept = place(late, axes)
    assert xyz.shape == (60, 3) and 0.9 < kept <= 1
    again, _ = place(late + 7.0, axes)              # the cloud drifting as a whole does not move it
    assert np.allclose(again, xyz)
    assert place(early, axes)[1] < 0.6


def test_axes_with_fewer_dimensions_than_three_are_filled_with_zeros():
    xyz, kept = place(np.array([[0.0, 1], [2, 0], [1, 5]]), common_axes(np.array([[0.0, 1], [2, 0], [1, 5]])))
    assert np.allclose(xyz[:, 2], 0) and kept == pytest.approx(1)
    assert place(np.zeros((4, 2)), common_axes(np.zeros((4, 2))))[1] == pytest.approx(0)


def test_separated_classes_have_neighbours_of_their_own_and_mixed_ones_do_not():
    late, classes, labels = _blobs(40.0)
    like = likeness(labels)
    assert neighbours(late, like, classes).score == pytest.approx(1)
    assert neighbours(late, like, classes).mixed == []
    mixed = neighbours(_blobs(0.0)[0], like, classes)
    assert mixed.score == pytest.approx(chance(like, classes), abs=0.12)
    assert all(a != b and share > random for a, b, share, random in mixed.mixed)


def test_chance_does_not_depend_on_how_big_the_classes_are():
    classes = np.repeat([0, 1], [90, 10])
    like = likeness(np.eye(2)[classes])
    assert chance(like, classes) == pytest.approx((89 / 99 + 9 / 99) / 2)
    assert chance(like, None) > 0.8                 # the plain mean would call that order


def test_the_pair_that_mixes_most_comes_first():
    x = np.concatenate([np.random.default_rng(0).normal(size=(20, 4)), np.random.default_rng(1).normal(size=(20, 4)) + 50])
    classes = np.repeat([0, 1, 2], [10, 10, 20])
    found = neighbours(x, likeness(np.eye(3)[classes]), classes).mixed
    assert {(a, b) for a, b, _, _ in found} == {(0, 1), (1, 0)}


def test_a_big_class_is_not_mixed_with_the_rest_just_for_being_big():
    rng = np.random.default_rng(3)
    classes = np.repeat([0, 1, 2], [200, 20, 20])
    x = rng.normal(size=(240, 4)) + np.array([0.0, 30, 30])[classes][:, None]
    x[200:204] = rng.normal(size=(4, 4))                       # a few of class 1 live in the big one
    found = neighbours(x, likeness(np.eye(3)[classes]), classes).mixed
    assert {(a, b) for a, b, _, _ in found} == {(1, 2), (2, 1)}
    assert all(share > random for _, _, share, random in found)


def test_images_with_several_labels_count_the_ones_they_share():
    like = likeness(np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 0]]))
    assert like[0].tolist() == pytest.approx([1, 0.5, 0, 0])
    assert like[3, 3] == pytest.approx(1)


def test_a_newcomer_is_told_by_its_neighbours_and_how_far_it_is():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, (60, 8)), rng.normal(0, 1, (60, 8)) + 12]) + 100       # two groups, far from the origin
    like_one = newcomer(x[3] + 0.01, x)
    assert like_one.near[0] == 3 and set(like_one.near) <= set(range(60)) and len(like_one.near) == K
    assert like_one.rarity < 0.9
    lost = newcomer(x.mean(axis=0) + np.r_[np.zeros(7), 40.0], x)
    assert lost.rarity == 1.0 > STRANGE


def test_a_newcomer_is_as_rare_as_the_images_of_its_own_group():
    """Of images like the ones that are followed, about one in a hundred goes over the limit."""
    rng = np.random.default_rng(1)
    x, new = rng.normal(size=(512, 16)), rng.normal(size=(400, 16))
    over = np.mean([newcomer(v, x).rarity > STRANGE for v in new])
    assert over < 0.04
