"""Memory model from the measured saved bytes (29/11/2026).

Pure (no torch, no GPU): the calibration points are the committed CSV
docs/research/datos/memoria_bytes_guardados.csv and the 1536 px validation points are the
V100 probe of 29/11/2026 (batch 8, AMP, max_memory_allocated, GiB)."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pytest

from src.performance_model import (
    K_SAVED_AMP, K_SAVED_AMP_WINDOWED, K_SAVED_FP32, ModelSpec, estimate_vram_gb,
    fits_in_memory, gpu_spec, max_batch, model_spec, saved_bytes_factor, uses_saved_memory_model)

_CSV = Path(__file__).resolve().parents[2] / "docs" / "research" / "datos" / "memoria_bytes_guardados.csv"
_GIB = 1.073741824          # the probe reports GiB; the benchmark CSVs are GB (1e9 B)


def _rows():
    with open(_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _spec(r):
    return ModelSpec(r["model"], float(r["params_m"]), 1.0, 0.05, calibrated=False,
                     saved_gb_per_img=float(r["saved_gb_per_img"]))


def _err(r):
    pred = estimate_vram_gb(_spec(r), int(r["batch"]), r["precision"])
    return (pred - float(r["peak_gb"])) / float(r["peak_gb"])


def _static(r):
    return (18 if r["precision"] == "amp" else 16) * float(r["params_m"]) / 1e3


def _implied_k(r):
    return (float(r["peak_gb"]) - _static(r)) / (float(r["saved_gb_per_img"]) * int(r["batch"]))


# ── Calibration (in-sample): the constants are what the data say ──────────────────

def _mean_k_per_model(prec, windowed):
    by_model = defaultdict(list)
    for r in _rows():
        if r["precision"] == prec and r["model"].startswith("swin") == windowed:
            by_model[r["model"]].append(_implied_k(r))
    return mean(mean(v) for v in by_model.values())


def test_fp32_constant_is_the_mean_per_model_fit():
    assert _mean_k_per_model("fp32", False) == pytest.approx(K_SAVED_FP32, abs=0.02)


def test_amp_constants_are_the_mean_per_model_fit():
    # maxvit (0.44) is in the mean: it is the model the global factor over-predicts most.
    assert _mean_k_per_model("amp", False) == pytest.approx(K_SAVED_AMP, abs=0.02)
    assert _mean_k_per_model("amp", True) == pytest.approx(K_SAVED_AMP_WINDOWED, abs=0.02)


def test_calibration_error_is_small():
    for prec, mean_max, worst in (("amp", 0.06, 0.20), ("fp32", 0.04, 0.10)):
        errs = [abs(_err(r)) for r in _rows() if r["precision"] == prec]
        assert len(errs) > 30
        assert mean(errs) < mean_max
        assert max(errs) < worst


def test_swin_under_amp_needs_its_own_factor():
    swin = [r for r in _rows() if r["model"].startswith("swin") and r["precision"] == "amp"]
    assert swin
    # with the common AMP factor Swin would be under-predicted by 10-20 %
    common = [(_static(r) + K_SAVED_AMP * float(r["saved_gb_per_img"]) * int(r["batch"])
               - float(r["peak_gb"])) / float(r["peak_gb"]) for r in swin]
    assert mean(common) < -0.10
    assert mean(abs(_err(r)) for r in swin) < 0.08


def test_leave_one_resolution_out():
    """Fitting K without the 512 px points still predicts them (out-of-sample resolution)."""
    amp = [r for r in _rows() if r["precision"] == "amp" and not r["model"].startswith("swin")]
    train = [r for r in amp if r["img_size"] != "512"]
    test = [r for r in amp if r["img_size"] == "512"]
    num = den = 0.0
    for r in train:
        x = float(r["saved_gb_per_img"]) * int(r["batch"])
        w = 1 / float(r["peak_gb"]) ** 2
        num += w * x * (float(r["peak_gb"]) - _static(r))
        den += w * x * x
    k = num / den
    errs = [abs(_static(r) + k * float(r["saved_gb_per_img"]) * int(r["batch"])
                - float(r["peak_gb"])) / float(r["peak_gb"]) for r in test]
    assert mean(errs) < 0.08


# ── Validation (out-of-sample): 1536 px, batch 8, AMP, V100 32 GB ─────────────────

# (name, params M, saved GB/img at 1536 px = 512 px × 9, measured peak GiB or None)
_PROBE = [("convnext_tiny.fb_in22k", 27.835, 5.132, 22.4),
          ("efficientnet_b0", 4.032, 4.147, 15.9),
          ("swinv2_tiny_window8_256", 27.593, 6.543, None)]


def _probe(name, params, saved):
    return ModelSpec(name, params, 1.0, 0.05, calibrated=False, saved_gb_per_img=saved)


@pytest.mark.parametrize("probe,tol", [(_PROBE[0], 0.12), (_PROBE[1], 0.06)])
def test_1536px_peaks_are_within_error(probe, tol):
    name, params, saved, meas_gib = probe
    pred = estimate_vram_gb(_probe(name, params, saved), 8, "amp")
    assert pred == pytest.approx(meas_gib * _GIB, rel=tol)


def test_swinv2_at_1536px_does_not_fit_a_v100_32gb():
    name, params, saved, _ = _PROBE[2]
    spec = _probe(name, params, saved)
    v100 = gpu_spec("Tesla V100-PCIE-32GB")
    assert not fits_in_memory(spec, v100, 8, "amp")        # measured: OOM at 31.7 GiB
    assert estimate_vram_gb(spec, 8, "amp") > 31.7 * _GIB * 0.97   # and the peak is at the limit
    assert fits_in_memory(spec, v100, 4, "amp")            # half the batch is fine


# ── Formula and integration ───────────────────────────────────────────────────────

def test_formula_is_static_plus_k_times_saved():
    spec = ModelSpec("m", 10.0, 1.0, 0.05, saved_gb_per_img=0.2)
    assert estimate_vram_gb(spec, 10, "fp32") == pytest.approx(16 * 10e6 / 1e9 + K_SAVED_FP32 * 0.2 * 10)
    assert estimate_vram_gb(spec, 10, "amp") == pytest.approx(18 * 10e6 / 1e9 + K_SAVED_AMP * 0.2 * 10)
    assert estimate_vram_gb(spec, 10, "tf32") == estimate_vram_gb(spec, 10, "fp32")


def test_windowed_family_only_changes_amp():
    swin = ModelSpec("swin_tiny_patch4_window7_224", 27.5, 4.5, 0.1, saved_gb_per_img=0.1)
    plain = ModelSpec("convnext_tiny", 27.5, 4.5, 0.1, saved_gb_per_img=0.1)
    assert saved_bytes_factor(swin, "amp") == K_SAVED_AMP_WINDOWED
    assert saved_bytes_factor(plain, "amp") == K_SAVED_AMP
    assert saved_bytes_factor(swin, "fp32") == saved_bytes_factor(plain, "fp32") == K_SAVED_FP32


def test_without_saved_bytes_the_old_formula_applies():
    spec = ModelSpec("m", 10.0, 1.0, 0.05)                 # saved_gb_per_img = None
    assert not uses_saved_memory_model(spec)
    assert estimate_vram_gb(spec, 10, "fp32") == pytest.approx(16 * 10e6 / 1e9 + 0.05 * 10 + 0.6)
    assert estimate_vram_gb(spec, 10, "amp") == pytest.approx(18 * 10e6 / 1e9 + 0.05 * 10 * 0.6 + 0.6)
    assert not uses_saved_memory_model(ModelSpec("m", 10.0, 1.0, 0.05, saved_gb_per_img=0.0))


def test_stages_split_the_whole_estimate():
    spec = ModelSpec("m", 300.0, 1.0, 0.05, saved_gb_per_img=0.3)
    assert estimate_vram_gb(spec, 48, "fp32", stages=2) == pytest.approx(
        estimate_vram_gb(spec, 48, "fp32") / 2)


def test_table_model_follows_the_measured_peak():
    """resnet50, fp32, batch 96 on a T4: 8.64 GB measured (logs/kaggle/benchmark, 24/06/2026);
    the hand-calibrated per-image figure gave 10.61 GB."""
    spec, t4 = model_spec("resnet50"), gpu_spec("Tesla T4")
    assert estimate_vram_gb(spec, 96, "fp32") == pytest.approx(8.64, rel=0.06)
    assert max_batch(spec, t4, "fp32") >= 128
