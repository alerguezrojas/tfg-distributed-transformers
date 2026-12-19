"""AMP memory from the bytes saved under autocast (19/12/2026, docs/performance_model.md §3.1).

Pure (no torch): the calibration points are memoria_bytes_guardados.csv, the out-of-sample ones
memoria_autocast_validacion.csv, both written by scripts/memory_autocast_study.py."""
import importlib.util
from dataclasses import replace
from pathlib import Path
from statistics import mean

import pytest

from src import performance_model as pm
from src.performance_model import ModelSpec, estimate_vram_gb, vram_terms

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("memory_autocast_study",
                                               _ROOT / "scripts" / "memory_autocast_study.py")
study = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(study)

CAL = study.amp_points(study.read_csv(study.CALIBRATION))
VAL = study.read_csv(study.VALIDATION)


def _configs(keep):
    """(error before, error after) per configuration of the validation rows ``keep`` accepts."""
    groups = {}
    for r in VAL:
        if r["peak_gb"] and keep(r):
            groups.setdefault(study.config_key(r) + (r["strategy"], r["optimizer_shards"]), []).append(r)
    return [(mean(study.rel_error(r, False) for r in rows), mean(study.rel_error(r, True) for r in rows))
            for rows in groups.values()]


def _single(r):
    return r["strategy"] == "single"


# ── Calibration (in-sample) ──────────────────────────────────────────────────────────

def test_calibration_has_the_amp_points_without_maxvit():
    assert len(CAL) == 109                      # the 111 AMP points without maxvit's two
    assert not any(r["model"].startswith("maxvit") for r in CAL)


def test_k_is_the_least_squares_fit_of_the_calibration():
    assert study.fit_k(CAL) == pytest.approx(pm.K_SAVED_AUTOCAST, abs=0.005)


def test_calibration_error_is_lower_than_with_the_fp32_count():
    before = [abs(study.rel_error(r, False)) for r in CAL]
    after = [abs(study.rel_error(r, True)) for r in CAL]
    assert mean(after) < 0.015
    assert mean(before) > 0.035
    assert max(after) < 0.055


def test_one_k_holds_leaving_out_each_family():
    lofo = study.leave_one_family_out(CAL)
    assert {fam for fam, _, _ in lofo} >= {"swin_tiny_patch4_window7_224", "resnet50", "vit_small_patch16_224"}
    assert all(1.01 < k < 1.035 for _, k, _ in lofo)
    errs = [abs(e) for _, _, es in lofo for e in es]
    assert mean(errs) < 0.02
    assert max(errs) < 0.06


def test_family_slopes_go_from_spread_to_uniform():
    fp32 = study.family_slopes([r for r in study.read_csv(study.CALIBRATION) if r["precision"] == "amp"],
                               "saved_gb_per_img")
    autocast = study.family_slopes(CAL, study.AMP_COLUMN)
    assert max(fp32.values()) - min(fp32.values()) > 0.15         # 0.50-0.67
    assert max(autocast.values()) - min(autocast.values()) < 0.06  # 1.00-1.05


# ── Validation (out-of-sample) ───────────────────────────────────────────────────────

def test_validation_does_not_repeat_calibration_setups():
    calibrated = {study.config_key(r) for r in study.read_csv(study.CALIBRATION) if r["precision"] == "amp"}
    assert not any(study.config_key(r) in calibrated for r in VAL)


def test_single_gpu_error_drops():
    configs = _configs(_single)
    assert len(configs) == 47
    assert mean(abs(a) for _, a in configs) < 0.04
    assert mean(abs(b) for b, _ in configs) > 0.11            # 12.1 % with the fp32 count
    assert max(abs(a) for _, a in configs) < 0.12


def test_real_runs_are_within_5_percent():
    configs = _configs(lambda r: _single(r) and r["source"].startswith("logs/") and "kaggle" not in r["source"])
    assert len(configs) == 12
    assert max(abs(a) for _, a in configs) < 0.051


def test_matvit_widths_fall_short_much_less():
    for r in (r for r in VAL if r["arch"].startswith("matvit_small") and r["peak_gb"]):
        assert study.rel_error(r, False) < -0.08             # 8.6-19.3 % short before
        assert -0.06 < study.rel_error(r, True) < 0.02


def test_small_networks_stay_short():
    """ViT-Ti is not in the calibration: the model extrapolates and falls short."""
    configs = _configs(lambda r: _single(r) and r["arch"].startswith(("vit_tiny", "matvit_tiny")))
    assert len(configs) == 12
    assert all(a < 0 for _, a in configs)


def test_ddp_is_worse_and_stays_short():
    """What DDP adds (the reducer's buckets) is not modelled: both versions fall short."""
    configs = _configs(lambda r: r["strategy"] == "ddp")
    assert len(configs) == 8
    assert all(b < 0 for b, _ in configs)
    assert all(a < 0 for _, a in configs)
    assert mean(abs(a) for _, a in configs) > mean(abs(b) for b, _ in configs)


def test_the_1536_px_oom_is_still_predicted():
    oom = [r for r in VAL if not r["peak_gb"]]
    assert [r["arch"] for r in oom] == ["swinv2_tiny_window8_256"]
    r = oom[0]
    usable = pm.gpu_spec(r["gpu"]).vram_gb * pm.USABLE_VRAM_FRACTION
    assert estimate_vram_gb(study.spec_of(r, True), int(r["batch"]), "amp") > usable


# ── The breakdown the CLI and the web show ───────────────────────────────────────────

_SPEC = ModelSpec("m", 100.0, 1.0, 0.05, calibrated=False, saved_gb_per_img=0.2,
                  saved_amp_gb_per_img=0.1)


def test_amp_with_the_autocast_figure():
    t = vram_terms(_SPEC, 10, "amp")
    assert t.source == "autocast"
    assert not t.fp16_copy
    assert t.overhead_gb == 0
    assert t.weights_opt_gb == pytest.approx(1.6)            # 16 B × 100 M
    assert t.act_gb == pytest.approx(pm.K_SAVED_AUTOCAST * 0.1 * 10)
    assert vram_terms(_SPEC, 10, "bf16") == t
    assert estimate_vram_gb(_SPEC, 10, "amp") == pytest.approx(t.weights_opt_gb + t.act_gb)


def test_fp32_keeps_the_saved_bytes_model():
    fp32 = vram_terms(_SPEC, 10, "fp32")
    assert fp32.source == "saved"
    assert fp32.k == pm.K_SAVED_FP32
    assert fp32.saved_gb == pytest.approx(0.2)


def test_amp_without_the_figure_keeps_the_previous_model():
    old = replace(_SPEC, saved_amp_gb_per_img=None)
    t = vram_terms(old, 10, "amp")
    assert t.source == "saved"
    assert t.fp16_copy
    assert t.k == pm.K_SAVED_AMP
    assert t.weights_opt_gb == pytest.approx(1.8)            # + 2 B fp16 copy
    rule = vram_terms(replace(old, saved_gb_per_img=None), 10, "amp")
    assert rule.source == "rule"
    assert rule.overhead_gb == pm.CUDA_OVERHEAD_GB


def test_zero1_and_stages_apply_to_the_autocast_path():
    plain = vram_terms(_SPEC, 10, "amp")
    zero = vram_terms(_SPEC, 10, "amp", optimizer_shards=2)
    assert plain.weights_opt_gb - zero.weights_opt_gb == pytest.approx(0.5 * 8 * 100e6 / 1e9)
    assert zero.act_gb == plain.act_gb
    assert estimate_vram_gb(_SPEC, 10, "amp", stages=2) == pytest.approx(
        (plain.weights_opt_gb + plain.act_gb) / 2)


def test_table_models_carry_both_counts():
    for spec in pm.MODEL_TABLE.values():
        assert 0 < spec.saved_amp_gb_per_img < spec.saved_gb_per_img
