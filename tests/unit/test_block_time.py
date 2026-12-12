"""Block-by-block check of the three-term model (src/analysis/block_time.py): pure NumPy."""
import math

import numpy as np
import pytest

from src.analysis.block_time import (compare_blocks, hook_gap, measured_block_ms, median_step,
                                     predict_block_ms, predict_step_ms)


def _step(fwd, bwd, step_ms=100.0, overhead=None, outside_fwd=1.0, epoch=2):
    blocks = [f"backbone.blocks.{i}" for i in range(len(fwd))]
    z = {"blocks": np.array(blocks), "block_fwd_ms": np.array(fwd, float),
         "block_bwd_ms": np.array(bwd, float), "step_ms": np.array(step_ms),
         "fwd_ms": np.array([outside_fwd, 0.5, 0.5]), "block": np.array([-1, 0, 1]),
         "epoch": np.array(epoch)}
    if overhead is not None:
        z["overhead_ms"] = np.array(overhead)
    return z


def test_median_step_takes_the_median_per_block_and_drops_the_overhead():
    steps = [_step([1, 2], [2, 4], 100, 10), _step([3, 2], [6, 4], 120, 10), _step([2, 2], [4, 4], 110, 10)]
    t = median_step(steps, batch=8)
    assert t.blocks == ["backbone.blocks.0", "backbone.blocks.1"]
    np.testing.assert_allclose(t.fwd_ms, [2, 2])
    np.testing.assert_allclose(t.bwd_ms, [4, 4])
    assert t.step_ms == pytest.approx(100.0)       # median of 90, 110, 100
    assert t.outside_fwd_ms == pytest.approx(1.0)
    assert t.n_steps == 3


def test_median_step_without_overhead_gives_nan_step():
    t = median_step([_step([1], [2])], batch=4)
    assert math.isnan(t.step_ms)


def test_median_step_rejects_steps_of_different_models():
    with pytest.raises(ValueError):
        median_step([_step([1, 2], [2, 4]), _step([1], [2])], batch=4)


def test_median_step_needs_steps():
    with pytest.raises(ValueError):
        median_step([], batch=4)


def test_prediction_and_measure_are_per_image_in_ms():
    np.testing.assert_allclose(predict_block_ms(1e-3, 1e-1, [2.0], [0.01]), [3.0])  # 2 ms + 1 ms
    t = median_step([_step([8.0], [16.0])], batch=8)
    np.testing.assert_allclose(measured_block_ms(t), [3.0])


def test_compare_blocks_errors():
    t = median_step([_step([8.0, 16.0], [16.0, 32.0])], batch=8)   # 3 and 6 ms per image
    cmp = compare_blocks(t, gflops=[2.0, 4.0], saved_gb=[0.0, 0.0], a_s_per_gflop=1e-3,
                         b_s_per_gb=0.0)                            # predicted 2 and 4 ms
    np.testing.assert_allclose(cmp.ratio, [1.5, 1.5])
    assert cmp.sum_error == pytest.approx((6 - 9) / 9)
    assert cmp.shape_error == pytest.approx(0.0)                    # same ratio in every block
    assert cmp.bwd_over_fwd == pytest.approx(2.0)


def test_compare_blocks_shape_error_sees_one_block_off():
    t = median_step([_step([8.0, 8.0, 8.0], [16.0, 16.0, 40.0])], batch=8)  # 3, 3, 6 ms
    cmp = compare_blocks(t, [3.0, 3.0, 3.0], [0, 0, 0], 1e-3, 0.0)           # 3 ms each
    assert cmp.shape_error == pytest.approx(1.0 / 3.0)


def test_compare_blocks_rejects_mismatched_costs():
    t = median_step([_step([8.0], [16.0])], batch=8)
    with pytest.raises(ValueError):
        compare_blocks(t, [1.0, 2.0], [0.0, 0.0], 1e-3, 0.0)


def test_predict_step_adds_the_fixed_cost_once():
    assert predict_step_ms(1e-3, 0.0, 0.02, total_gflops=2.0, total_saved_gb=0.0, batch=10) \
        == pytest.approx(40.0)     # 10 · 2 ms + 20 ms


def test_hook_gap_compares_with_the_compute_part_of_an_ordinary_step():
    # 100 img/s with 20 % of the time waiting for data: an ordinary step of 10 images computes 80 ms.
    assert hook_gap(88.0, batch=10, samples_per_s=100.0, data_wait_frac=0.2) == pytest.approx(0.1)
    assert math.isnan(hook_gap(float("nan"), 10, 100.0))
    assert math.isnan(hook_gap(80.0, 10, 0.0))
