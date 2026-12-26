"""The images on the plane of each block (src/analysis/sheets.py)."""
import numpy as np
import pytest

from src.analysis.sheets import alike, arrange, plane


def _cloud(seed=0, m=60, d=24):
    return np.random.default_rng(seed).normal(size=(m, d)) * np.linspace(3, 0.2, d) + 5


@pytest.mark.parametrize("m, d", [(60, 24), (20, 200), (3, 5)])
def test_the_plane_is_the_two_principal_axes(m, d):
    x = _cloud(m=m, d=d)
    c = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(c, full_matrices=False)
    xy, kept = plane(x)
    want = u[:, :2] * s[:2]
    want /= np.sqrt((want ** 2).sum(axis=1).mean())
    np.testing.assert_allclose(np.abs((xy * want).sum(axis=0)), (want ** 2).sum(axis=0), rtol=1e-6)     # but for the sign
    assert kept == pytest.approx((s[:2] ** 2).sum() / (s ** 2).sum())


def test_images_that_are_all_the_same_have_no_plane():
    xy, kept = plane(np.ones((5, 4)))
    assert not xy.any() and kept == 0 and np.isnan(alike(np.ones((5, 4)), _cloud(m=5, d=4)))


def test_a_turn_or_a_scale_is_not_a_change():
    x = _cloud()
    q = np.linalg.qr(np.random.default_rng(1).normal(size=(24, 24)))[0]
    assert alike(x, x) == pytest.approx(1) and alike(3 * x @ q - 7, x) == pytest.approx(1)
    assert alike(_cloud(1), x) < 0.6


def test_each_plane_is_turned_and_never_deformed():
    x = plane(_cloud())[0]
    turned = x @ np.array([[0.0, 1.0], [1.0, 0.0]])
    epochs = [np.stack([x, turned]), np.stack([-x, turned @ np.array([[0.6, -0.8], [0.8, 0.6]])])]
    first, second = arrange(epochs)
    for placed in (*first, *second):
        np.testing.assert_allclose(placed, turned, atol=1e-9)            # all of them look like the last block of the first
    np.testing.assert_array_equal(epochs[0][0], x)                      # what came in is not touched


def test_a_new_epoch_does_not_move_the_ones_before():
    planes = [np.stack([plane(_cloud(3 * e + b))[0] for b in range(3)]) for e in range(4)]
    for a, b in zip(arrange(planes[:3]), arrange(planes)):
        np.testing.assert_array_equal(a, b)
