"""Block-by-block check of the three-term model (src/analysis/block_time.py): pure NumPy."""
import math

import numpy as np
import pytest

from src.analysis.block_time import (compare_blocks, leaf_share, measured_block_ms, median_step,
                                     predict_block_ms, predict_step_ms, step_vs_reference)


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
    steps = [_step([1, 2], [2, 4]), _step([1], [2])]
    with pytest.raises(ValueError):
        median_step(steps, batch=4)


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


def test_step_vs_reference():
    assert step_vs_reference(110.0, 100.0) == pytest.approx(0.1)
    assert math.isnan(step_vs_reference(float("nan"), 100.0))
    assert math.isnan(step_vs_reference(80.0, 0.0))


def test_block_errors_have_the_sign_of_the_sum_error():
    t = median_step([_step([8.0, 8.0], [16.0, 16.0])], batch=8)        # 3 ms each
    cmp = compare_blocks(t, [1.5, 3.3], [0, 0], 1e-3, 0.0)              # 1.5 and 3.3 ms
    np.testing.assert_allclose(cmp.block_errors, [-0.5, 0.1])


def test_leaf_share_is_the_forward_outside_the_leaves():
    # block 0: 4 ms forward, leaves 1 + 2 = 3 ms -> 25 %; block 1: 10 ms, leaf 5 ms -> 50 %.
    z = {"block_fwd_ms": np.array([4.0, 10.0]), "fwd_ms": np.array([9.0, 1.0, 2.0, 5.0]),
         "block": np.array([-1, 0, 0, 1])}
    np.testing.assert_allclose(leaf_share([z, z]), [0.25, 0.5])


# ── scripts/block_time_study.py: reference steps and fit membership ──────────────

def test_study_reads_reference_and_tells_fit_membership(tmp_path):
    import scripts.block_time_study as study

    ref = tmp_path / "ref.csv"
    ref.write_text("# comment\ngpu,model,batch,step_ms\nRTX 3060 Ti,vit_small_patch16_224,64,124.2\n")
    assert study.load_reference(ref) == {("RTX 3060 Ti", "vit_small_patch16_224", 64): 124.2}
    assert study.load_reference(tmp_path / "missing.csv") == {}

    fit = tmp_path / "fit.csv"
    fit.write_text("gpu,model,img_size,batch\n"
                   "RTX 3060 Ti,convnext_tiny.fb_in22k,224,32\n"
                   "RTX 3060 Ti,vit_small_patch16_224,512,16\n")
    points = study.load_fit_points(fit)
    assert study.fit_status(points, "RTX 3060 Ti", "convnext_tiny", 32) == "in"
    assert study.fit_status(points, "RTX 3060 Ti", "convnext_tiny", 64) == "model"
    # the same model only at another resolution does not count
    assert study.fit_status(points, "RTX 3060 Ti", "vit_small_patch16_224", 16) == "out"
    assert study.fit_status(points, "Tesla T4", "convnext_tiny", 32) == "out"
    assert study.fit_status(points, "RTX 3060 Ti", "vit_small_patch16_224", 16, img_size=512) == "in"


def test_study_names_its_files_after_the_gpu(tmp_path):
    import scripts.block_time_study as study

    assert study.gpu_slug("RTX 3060 Ti") == "3060ti"
    assert study.gpu_slug("Tesla T4") == "t4"
    assert study.gpu_slug("Tesla V100") == "v100"
    (tmp_path / "paso_limpio_t4.csv").write_text("gpu,model,batch,step_ms\nTesla T4,resnet50,64,300\n")
    (tmp_path / "paso_limpio_3060ti.csv").write_text("gpu,model,batch,step_ms\nRTX 3060 Ti,resnet50,64,146\n")
    refs = study.load_references(tmp_path)
    assert refs == {("Tesla T4", "resnet50", 64): 300.0, ("RTX 3060 Ti", "resnet50", 64): 146.0}
