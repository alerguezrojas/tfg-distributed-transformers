"""Memory model from the measured saved bytes (29/11/2026).

Pure (no torch, no GPU): the calibration points are the committed CSV
docs/research/datos/memoria_bytes_guardados.csv and the 1536 px validation points are the
V100 probe of 29/11/2026 (docs/research/datos/sonda_memoria_1536_v100.csv: batch 8, AMP,
max_memory_allocated, GiB) and the 10 OOMs measured in fp32 on the 3060 Ti."""
import csv
from pathlib import Path
from statistics import mean

import pytest

from src.performance_model import (
    K_SAVED_AMP, K_SAVED_AMP_WINDOWED, K_SAVED_FP32, ModelSpec, estimate_vram_gb,
    estimate_act_gb_per_img, fits_in_memory, gpu_spec, max_batch, model_spec, saved_bytes_factor,
    uses_saved_memory_model)

_CSV = Path(__file__).resolve().parents[2] / "docs" / "research" / "datos" / "memoria_bytes_guardados.csv"
_OOM_CSV = _CSV.with_name("memoria_oom_fp32_3060ti.csv")
_PROBE_CSV = _CSV.with_name("sonda_memoria_1536_v100.csv")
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

def _windowed(r):
    return r["model"].startswith(("swin_", "swinv2"))


def _lsq_k(prec, windowed):
    """Least squares on the relative error, one K for all the points of the group (in fp32 the
    windowed models share the common K, so the group is every point)."""
    num = den = 0.0
    for r in _rows():
        if r["precision"] == prec and (prec == "fp32" or _windowed(r) == windowed):
            x = float(r["saved_gb_per_img"]) * int(r["batch"])
            w = 1 / float(r["peak_gb"]) ** 2
            num += w * x * (float(r["peak_gb"]) - _static(r))
            den += w * x * x
    return num / den


def test_constants_are_the_least_squares_fit_by_points():
    # Same rule in both precisions. The per-model mean (0.978 in fp32) is NOT accepted: the
    # tolerance is smaller than its distance to the point fit (0.9917).
    assert _lsq_k("fp32", False) == pytest.approx(0.9917, abs=1e-3)
    assert K_SAVED_FP32 == pytest.approx(_lsq_k("fp32", False), abs=0.005)
    assert K_SAVED_AMP == pytest.approx(_lsq_k("amp", False), abs=0.005)
    assert K_SAVED_AMP_WINDOWED == pytest.approx(_lsq_k("amp", True), abs=0.005)
    assert abs(0.975 - K_SAVED_FP32) > 0.01


def test_calibration_error_is_small():
    for prec, mean_max, worst in (("amp", 0.06, 0.20), ("fp32", 0.03, 0.09)):
        errs = [abs(_err(r)) for r in _rows() if r["precision"] == prec]
        assert len(errs) > 30
        assert mean(errs) < mean_max
        assert max(errs) < worst


def test_swin_under_amp_needs_its_own_factor():
    swin = [r for r in _rows() if _windowed(r) and r["precision"] == "amp"]
    assert swin
    # with the common AMP factor Swin would be under-predicted by 10-20 %
    common = [(_static(r) + K_SAVED_AMP * float(r["saved_gb_per_img"]) * int(r["batch"])
               - float(r["peak_gb"])) / float(r["peak_gb"]) for r in swin]
    assert mean(common) < -0.10
    assert mean(abs(_err(r)) for r in swin) < 0.08


def test_leave_one_resolution_out():
    """Fitting K without the 512 px points still predicts them (out-of-sample resolution)."""
    amp = [r for r in _rows() if r["precision"] == "amp" and not _windowed(r)]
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

def _probe_rows():
    with open(_PROBE_CSV, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["checkpointing"] == "False"]


def _probe_spec(r):
    return ModelSpec(r["model"], float(r["params_m"]), 1.0, 0.05, calibrated=False,
                     saved_gb_per_img=float(r["saved_gb_per_img"]))


def test_1536px_peaks_are_within_error():
    errs = {}
    for r in _probe_rows():
        if r["peak_gib"] == "OOM":
            continue
        pred = estimate_vram_gb(_probe_spec(r), int(r["batch"]), r["precision"])
        errs[r["model"]] = pred / (float(r["peak_gib"]) * _GIB) - 1
    assert errs["convnext_tiny.fb_in22k"] == pytest.approx(-0.09, abs=0.03)
    assert errs["efficientnet_b0"] == pytest.approx(0.015, abs=0.03)
    assert mean(abs(e) for e in errs.values()) < 0.06          # 5.3 %


def test_swinv2_at_1536px_does_not_fit_a_v100_32gb():
    r = next(r for r in _probe_rows() if r["model"].startswith("swinv2"))
    assert r["peak_gib"] == "OOM"
    spec = _probe_spec(r)
    v100 = gpu_spec("Tesla V100-PCIE-32GB")
    assert not fits_in_memory(spec, v100, 8, "amp")        # measured: OOM at 31.7 GiB
    # Physically on the edge: 34.0 GB predicted against the 34.08 GB the card reports. The
    # predictor rejects it with margin only because GPU_TABLE holds the NOMINAL 32 GB.
    assert estimate_vram_gb(spec, 8, "amp") == pytest.approx(34.0, abs=0.2)
    assert estimate_vram_gb(spec, 8, "amp") > v100.vram_gb
    assert fits_in_memory(spec, v100, 4, "amp")            # half the batch is fine


# ── Boundary: the 10 OOMs measured in fp32 on the 3060 Ti (8 GB nominal) ──────────

def _oom_rows():
    with open(_OOM_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _oom_hits(with_saved):
    gpu = gpu_spec("RTX 3060 Ti")
    hits = []
    for r in _oom_rows():
        gf = float(r["gflops_fwd"])
        spec = ModelSpec(r["model"], float(r["params_m"]), gf,
                         estimate_act_gb_per_img(gf, bool(int(r["convolutional"]))), calibrated=False,
                         saved_gb_per_img=float(r["saved_gb_per_img"]) if with_saved else None)
        hits.append(not fits_in_memory(spec, gpu, int(r["batch"]), "fp32"))
    return hits


def test_oom_boundary_with_the_measured_ooms():
    """All 10 measured fp32 OOMs of the 3060 Ti: the saved-bytes model flags 9 (the missed one
    is swin_tiny 224 px batch 64, predicted 7.23 GB against 7.36 usable); the model of before
    flagged 2 (it under-predicted every 512 px CNN/transformer)."""
    assert len(_oom_rows()) == 10
    assert sum(_oom_hits(True)) == 9
    assert sum(_oom_hits(False)) == 2
    missed = [r["model"] for r, h in zip(_oom_rows(), _oom_hits(True)) if not h]
    assert missed == ["swin_tiny_patch4_window7_224"]


def test_vit_large_b32_on_the_t4_is_now_predicted_oom():
    """Known cost of the point fit (K_fp32 = 0.99): vit_large batch 32 on a T4 measured 13.78 GB
    and fits, but the estimate is 14.74 GB against 14.72 usable. The per-model mean (0.978)
    would keep it inside; the rule was fixed before looking at this."""
    v, t4 = model_spec("vit_large_patch16_224"), gpu_spec("Tesla T4")
    assert estimate_vram_gb(v, 32, "fp32") == pytest.approx(14.74, abs=0.02)
    assert not fits_in_memory(v, t4, 32, "fp32")


# ── Formula and integration ───────────────────────────────────────────────────────

def test_formula_is_static_plus_k_times_saved():
    spec = ModelSpec("m", 10.0, 1.0, 0.05, saved_gb_per_img=0.2)
    assert estimate_vram_gb(spec, 10, "fp32") == pytest.approx(16 * 10e6 / 1e9 + K_SAVED_FP32 * 0.2 * 10)
    assert estimate_vram_gb(spec, 10, "amp") == pytest.approx(18 * 10e6 / 1e9 + K_SAVED_AMP * 0.2 * 10)
    assert estimate_vram_gb(spec, 10, "tf32") == estimate_vram_gb(spec, 10, "fp32")


def test_windowed_detection_by_prefix():
    def k(name):
        return saved_bytes_factor(ModelSpec(name, 1, 1, 1, saved_gb_per_img=1), "amp")

    for name in ("swin_tiny_patch4_window7_224", "swinv2_tiny_window8_256",
                 "swin_base_patch4_window7_224.ms_in22k"):
        assert k(name) == K_SAVED_AMP_WINDOWED
    # not windowed: hiera_*_abswin_* has "swin" inside; maxvit measured 0.44 and takes the common K
    for name in ("hiera_tiny_224_abswin_x", "maxvit_tiny_tf_512.in1k", "vit_small_patch16_224"):
        assert k(name) == K_SAVED_AMP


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
