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


def _configs(strategy):
    groups = {}
    for r in VAL:
        if r["peak_gb"] and r["strategy"] == strategy:
            key = (r["gpu"], r["arch"], r["optimizer_shards"], r["img_size"], r["batch"])
            groups.setdefault(key, []).append(r)
    return [(mean(study.rel_error(r, False) for r in rows), mean(study.rel_error(r, True) for r in rows))
            for rows in groups.values()]


# ── Calibration (in-sample) ──────────────────────────────────────────────────────────

def test_k_is_the_least_squares_fit_of_the_calibration():
    assert len(CAL) == 109                      # the 111 AMP points without maxvit's two
    assert not any(r["model"].startswith("maxvit") for r in CAL)
    assert study.fit_k(CAL) == pytest.approx(pm.K_SAVED_AUTOCAST, abs=0.005)


def test_calibration_error_is_lower_than_with_the_fp32_count():
    before = [abs(study.rel_error(r, False)) for r in CAL]
    after = [abs(study.rel_error(r, True)) for r in CAL]
    assert mean(after) < mean(before) and mean(after) < 0.035
    assert max(after) < 0.075 < max(before)


def test_one_k_holds_leaving_out_each_family():
    lofo = study.leave_one_family_out(CAL)
    assert {fam for fam, _, _ in lofo} >= {"swin_tiny_patch4_window7_224", "resnet50", "vit_small_patch16_224"}
    assert all(1.03 < k < 1.07 for _, k, _ in lofo)
    errs = [abs(e) for _, _, es in lofo for e in es]
    assert mean(errs) < 0.04 and max(errs) < 0.08


# ── Validation (out-of-sample) ───────────────────────────────────────────────────────

def test_single_gpu_runs_are_predicted_within_7_percent():
    configs = _configs("single")
    assert len(configs) == 15
    assert mean(abs(a) for _, a in configs) < 0.02
    assert max(abs(a) for _, a in configs) < 0.07
    assert mean(abs(b) for b, _ in configs) > 0.10           # it was 11.8 % with the fp32 count


def test_matvit_widths_no_longer_fall_short():
    for r in (r for r in VAL if r["arch"].startswith("matvit") and r["peak_gb"]):
        assert study.rel_error(r, False) < -0.09             # 9.6-19.3 % short before
        assert abs(study.rel_error(r, True)) < 0.02


def test_ddp_is_not_improved_and_stays_short():
    """What DDP adds (the reducer's buckets) is not modelled: both versions fall short."""
    configs = _configs("ddp")
    assert len(configs) == 8
    assert all(b < 0 and a < 0 for b, a in configs)
    assert mean(abs(a) for _, a in configs) == pytest.approx(mean(abs(b) for b, _ in configs), abs=0.01)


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
    assert t.source == "autocast" and not t.fp16_copy and t.overhead_gb == 0
    assert t.weights_opt_gb == pytest.approx(1.6)            # 16 B × 100 M
    assert t.act_gb == pytest.approx(pm.K_SAVED_AUTOCAST * 0.1 * 10)
    assert vram_terms(_SPEC, 10, "bf16") == t
    assert estimate_vram_gb(_SPEC, 10, "amp") == pytest.approx(t.weights_opt_gb + t.act_gb)


def test_fp32_and_amp_without_the_figure_keep_the_previous_model():
    fp32 = vram_terms(_SPEC, 10, "fp32")
    assert fp32.source == "saved" and fp32.k == pm.K_SAVED_FP32 and fp32.saved_gb == 0.2
    old = replace(_SPEC, saved_amp_gb_per_img=None)
    t = vram_terms(old, 10, "amp")
    assert t.source == "saved" and t.fp16_copy and t.k == pm.K_SAVED_AMP
    assert t.weights_opt_gb == pytest.approx(1.8)            # + 2 B fp16 copy
    rule = vram_terms(replace(old, saved_gb_per_img=None), 10, "amp")
    assert rule.source == "rule" and rule.overhead_gb == pm.CUDA_OVERHEAD_GB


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
