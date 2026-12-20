"""Unit tests for src/performance_model.py — the analytic prediction engine.

Validates the closed-form model against the REAL Kaggle 2×T4 measurements
(documented in docs/resultados_tfg.md / the benchmark brief) and the limit regimes.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.performance_model import (
    estimate_rc, estimate_vram_gb, fits_in_memory, max_batch,
    ModelSpec, gpu_spec, model_spec, predict, expected_best_f1, predict_quality, N_FULL_TRAIN,
    estimate_power, power_working_gpus, EVAL_POWER_FRACTION,
)


# ── Parameter estimation ─────────────────────────────────────────────────────────

def test_rc_vit_base_t4_matches_measured():
    """vit_base on a T4 fp32 measured ≈ 26 img/s — the MFU calibration anchor."""
    rc = estimate_rc(model_spec("vit_base_patch16_224"), gpu_spec("Tesla T4"), "fp32")
    assert 22 <= rc <= 30


def test_precision_multiplies_compute():
    m, g = model_spec("vit_base_patch16_224"), gpu_spec("Tesla T4")
    assert estimate_rc(m, g, "amp") == pytest.approx(estimate_rc(m, g, "fp32") * 3.8, rel=0.01)


def test_fuzzy_gpu_and_model_lookup():
    assert gpu_spec("NVIDIA Tesla T4").name == "Tesla T4"
    assert gpu_spec("NVIDIA GeForce RTX 3060 Ti").name == "RTX 3060 Ti"
    assert model_spec("vit_base_patch16_224").params_m == 85.8
    assert gpu_spec("totally unknown gpu") is None


# ── Headline validations from the brief (predicted → real, <~10%) ────────────────

def _train_s(strategy, n, precision, batch=96):
    return predict(strategy, "vit_base_patch16_224", "Tesla T4", n_gpus=n,
                   dataset_size=5000, batch=batch, precision=precision,
                   epochs=15).time_per_epoch_train_s


def test_single_fp32_time_matches():
    assert _train_s("single", 1, "fp32") == pytest.approx(194, rel=0.10)   # real 194 s


def test_ddp_2gpu_speedup_matches():
    p = predict("ddp", "vit_base_patch16_224", "Tesla T4", n_gpus=2,
                dataset_size=5000, batch=96, precision="fp32", epochs=15)
    assert p.speedup == pytest.approx(1.96, rel=0.10)   # real 1.96×
    assert p.efficiency > 0.9
    assert p.bottleneck == "compute"


def test_amp_speedup_matches():
    fp32 = _train_s("single", 1, "fp32")
    amp = _train_s("single", 1, "amp")
    assert fp32 / amp == pytest.approx(3.80, rel=0.10)   # real 3.80×


def test_model_parallel_does_not_accelerate():
    p = predict("model_parallel", "vit_base_patch16_224", "Tesla T4", n_gpus=2,
                dataset_size=5000, batch=96, precision="fp32", epochs=15)
    assert p.speedup == pytest.approx(1.0, abs=0.1)      # real 1.02×
    assert any("does not accelerate" in n for n in p.notes)


# ── Limit regimes (the "bonito" cases for the report) ────────────────────────────

def test_vit_tiny_is_io_bound():
    """A tiny model on the same disk is I/O-bound → DDP barely helps."""
    p = predict("ddp", "vit_tiny_patch16_224", "Tesla T4", n_gpus=2,
                dataset_size=5000, batch=96, precision="fp32", epochs=15)
    assert p.bottleneck == "io"
    assert p.speedup < 1.4                                # real 1.27×


def test_vit_base_is_compute_bound():
    p = predict("ddp", "vit_base_patch16_224", "Tesla T4", n_gpus=2,
                dataset_size=5000, batch=96, precision="fp32", epochs=15)
    assert p.bottleneck == "compute"


def test_heterogeneous_penalizes():
    """V100 + CPU synchronous DDP runs slower than the GPU alone."""
    p = predict("heterogeneous", "vit_tiny_patch16_224", "Tesla V100", n_gpus=2,
                dataset_size=5000, batch=96, precision="fp32", epochs=3)
    assert p.speedup < 1.0


# ── Memory / OOM (validate the measured cases) ────────────────────────────────────

def test_vit_large_fits_b32_oom_b48_on_t4():
    m, g = model_spec("vit_large_patch16_224"), gpu_spec("Tesla T4")
    assert fits_in_memory(m, g, 16, "fp32")
    # Real: batch 32 fits (13.78 GB). The saved-bytes model (K_fp32 = 0.99, point fit) predicts
    # 14.74 GB against 14.72 usable, so it calls it OOM: a known 0.1 % miss, see
    # test_memory_saved.py::test_vit_large_b32_on_the_t4_is_now_predicted_oom.
    assert not fits_in_memory(m, g, 48, "fp32")          # real OOM


def test_vit_large_b32_vram_close_to_measured():
    v = estimate_vram_gb(model_spec("vit_large_patch16_224"), 32, "fp32")
    assert v == pytest.approx(13.78, rel=0.10)


def test_vit_base_fits_b32_oom_b64_on_3060ti():
    """The real RTX 3060 Ti behaviour: batch 32 fits (~4.95 GB), batch 64 OOMs."""
    m, g = model_spec("vit_base_patch16_224"), gpu_spec("RTX 3060 Ti")
    assert fits_in_memory(m, g, 32, "fp32")              # real 4.95 GB ≤ 8
    assert not fits_in_memory(m, g, 64, "fp32")          # real OOM
    assert max_batch(m, g, "fp32") == 32                 # not 64 (the old optimism)


def test_vit_base_vram_b32_close_to_measured():
    v = estimate_vram_gb(model_spec("vit_base_patch16_224"), 32, "fp32")
    assert v == pytest.approx(4.95, rel=0.10)            # measured on the 3060 Ti


def test_amp_uses_less_vram_than_fp32():
    m = model_spec("vit_base_patch16_224")
    assert estimate_vram_gb(m, 64, "amp") < estimate_vram_gb(m, 64, "fp32")


# ── Calibration hook ─────────────────────────────────────────────────────────────

def test_measured_rc_overrides_estimate():
    """Passing a real r_c calibrates the prediction (and flags it)."""
    p = predict("single", "vit_base_patch16_224", "Tesla T4", n_gpus=1,
                dataset_size=5000, batch=96, precision="fp32", epochs=1,
                rc_measured=50.0)
    assert p.calibrated
    # 5000 / 50 = 100 s with the forced r_c
    assert p.time_per_epoch_train_s == pytest.approx(100, rel=0.05)


def test_unknown_specs_return_none():
    assert predict("single", "nonexistent_model", "Tesla T4") is None
    assert predict("single", "vit_base_patch16_224", "nonexistent_gpu") is None


# ── Quality model: expected Val F1 vs dataset size (the honest prior) ─────────────

def test_quality_vit_base_full_matches_documented():
    """Full BigEarthNet-S2 → the documented ~0.68 plateau (v1–v4)."""
    f1, conf, _ = expected_best_f1("vit_base_patch16_224", N_FULL_TRAIN)
    assert f1 == pytest.approx(0.68, abs=0.01)
    assert conf == "high"


def test_quality_vit_base_subset_matches_kaggle():
    """5 000-image subset → ~0.55, the REAL Kaggle vit_base result (data-scaling)."""
    f1, _, _ = expected_best_f1("vit_base_patch16_224", 5000)
    assert f1 == pytest.approx(0.55, abs=0.02)


def test_quality_vit_tiny_subset_matches_real():
    """vit_tiny on the 5 000 subset measured ~0.27 (Kaggle/Verode)."""
    f1, _, _ = expected_best_f1("vit_tiny_patch16_224", 5000)
    assert f1 == pytest.approx(0.27, abs=0.04)


def test_quality_more_data_is_never_worse():
    big, _, _ = expected_best_f1("vit_base_patch16_224", 100_000)
    small, _, _ = expected_best_f1("vit_base_patch16_224", 5000)
    assert big > small


def test_quality_prediction_curve_and_fields():
    q = predict_quality("vit_base_patch16_224", dataset_size=5000, epochs=15)
    assert q.method == "empirical-prior"
    assert q.early_stop_epoch > q.best_epoch
    assert len(q.curve_val_f1) == len(q.curve_epochs)
    # learning curve rises early, train sits above val (the overfitting gap)
    assert q.curve_val_f1[4] > q.curve_val_f1[0]
    assert q.curve_train_f1[-1] >= q.curve_val_f1[-1]
    assert any("planning prior" in n for n in q.notes)


def test_quality_unknown_model_falls_back_to_vit_base():
    q = predict_quality("some_unknown_xyz", dataset_size=N_FULL_TRAIN)
    assert q.expected_best_f1 == pytest.approx(0.68, abs=0.01)


# ── Energy model (calibrated from the project's --fn energy logs) ──────────────────

def test_power_table_calibrated_for_measured_gpus():
    """T4/V100/3060Ti effective power comes from real measurements (potencia media)."""
    t4 = gpu_spec("Tesla T4")
    assert t4.power_calibrated and t4.train_power_w == pytest.approx(64, abs=2)
    assert gpu_spec("Tesla V100").power_calibrated
    assert not gpu_spec("RTX 4090").power_calibrated  # TDP fallback, not measured here


def test_estimate_power_eval_is_a_fraction_of_train():
    g = gpu_spec("Tesla T4")
    assert estimate_power(g, "eval") == pytest.approx(estimate_power(g, "train") * EVAL_POWER_FRACTION)


def test_power_working_gpus_per_strategy():
    assert power_working_gpus("single", 1) == 1
    assert power_working_gpus("ddp", 2) == 2
    assert power_working_gpus("model_parallel", 2) == 2
    # heterogeneous = 1 GPU + 1 CPU worker → only ONE GPU draws power.
    assert power_working_gpus("heterogeneous", 2) == 1


def test_heterogeneous_energy_not_double_counted():
    """The 2nd heterogeneous worker is a CPU, not a GPU, so power is a single GPU's."""
    single = predict("single", "vit_tiny_patch16_224", "Tesla V100", n_gpus=1)
    het = predict("heterogeneous", "vit_tiny_patch16_224", "Tesla V100", n_gpus=2)
    assert het.power_total_w == pytest.approx(single.power_total_w)  # not ×2


def test_v100_power_matches_documented():
    # 8 PANDA trainings on verode21 (26/11/2026); it was 103 W from sparse eval-phase readings.
    assert gpu_spec("Tesla V100").train_power_w == pytest.approx(181, abs=1)
    # eval/train of the same runs (median 0.65; 0.58-0.69 for light models, 0.86-0.93 for Swin-T
    # and ViT-B); the default 0.9 would overstate the light ones.
    assert estimate_power(gpu_spec("Tesla V100"), "eval") == pytest.approx(0.65 * 181, abs=1)
    assert estimate_power(gpu_spec("Tesla T4"), "eval") == pytest.approx(
        EVAL_POWER_FRACTION * gpu_spec("Tesla T4").train_power_w)     # no ratio of its own


def test_tdp_fallback_derives_from_fraction():
    """Uncalibrated GPU power = round(TDP × POWER_TDP_FALLBACK_FRACTION), not a literal."""
    from src.performance_model import POWER_TDP_FALLBACK_FRACTION
    g = gpu_spec("RTX 4090")  # 450 W TDP
    assert g.train_power_w == pytest.approx(round(450 * POWER_TDP_FALLBACK_FRACTION))


def test_energy_equals_power_times_time():
    """The whole point: energy_train_wh = power_total_w × time_train_s / 3600."""
    p = predict("single", "vit_base_patch16_224", "Tesla T4", n_gpus=1,
                dataset_size=5000, batch=96, precision="fp32", epochs=15, val_size=1500)
    assert p.energy_train_wh == pytest.approx(p.power_total_w * p.time_per_epoch_train_s / 3600, rel=1e-6)
    assert p.energy_per_epoch_wh == pytest.approx(p.energy_train_wh + p.energy_eval_wh, rel=1e-6)
    assert p.energy_total_wh == pytest.approx(p.energy_per_epoch_wh * 15, rel=1e-6)


def test_energy_single_fp32_matches_measured_kaggle():
    """Single fp32 vit_base on a T4 measured ≈ 3.23 Wh/epoch train (Kaggle 24/06)."""
    p = predict("single", "vit_base_patch16_224", "Tesla T4", n_gpus=1,
                dataset_size=5000, batch=96, precision="fp32", epochs=15, val_size=1500)
    assert p.energy_train_wh == pytest.approx(3.23, abs=0.6)


def test_energy_amp_lower_than_fp32_via_time():
    """AMP draws ~the same power but finishes faster → less energy (measured ~0.84 Wh)."""
    fp32 = predict("single", "vit_base_patch16_224", "Tesla T4", precision="fp32",
                   dataset_size=5000, batch=96, val_size=1500)
    amp = predict("single", "vit_base_patch16_224", "Tesla T4", precision="amp",
                  dataset_size=5000, batch=96, val_size=1500)
    assert amp.avg_power_w == pytest.approx(fp32.avg_power_w)   # power precision-independent
    assert amp.energy_train_wh < fp32.energy_train_wh           # saved through time


def test_energy_ddp_scales_power_with_gpus():
    """DDP powers all GPUs: total power = per-GPU × n_gpus."""
    single = predict("single", "vit_base_patch16_224", "Tesla T4", n_gpus=1, batch=96)
    ddp = predict("ddp", "vit_base_patch16_224", "Tesla T4", n_gpus=2, batch=96)
    assert ddp.power_total_w == pytest.approx(2 * single.power_total_w)


def test_total_time_includes_eval():
    p = predict("single", "vit_base_patch16_224", "Tesla T4", batch=96,
                dataset_size=5000, val_size=1500)
    assert p.time_per_epoch_eval_s > 0
    assert p.time_per_epoch_total_s == pytest.approx(
        p.time_per_epoch_train_s + p.time_per_epoch_eval_s, rel=1e-6)


def test_uncalibrated_gpu_flags_power_and_notes():
    p = predict("single", "vit_base_patch16_224", "RTX 4090", batch=96)
    assert not p.power_calibrated
    assert p.avg_power_w > 0
    assert any("TDP-fallback" in n or "TDP fallback" in n for n in p.notes)


def test_unknown_strategy_returns_none():
    assert predict("frobnicate", "vit_base_patch16_224", "Tesla T4") is None


def test_model_parallel_powers_both_gpus_with_idle_factor():
    """MP keeps both GPUs powered but each idles between stages (×0.86)."""
    from src.performance_model import MODEL_PARALLEL_POWER_FRACTION
    single = predict("single", "vit_base_patch16_224", "Tesla T4", n_gpus=1, batch=96)
    mp = predict("model_parallel", "vit_base_patch16_224", "Tesla T4", n_gpus=2, batch=96)
    assert mp.power_total_w == pytest.approx(
        2 * single.avg_power_w * MODEL_PARALLEL_POWER_FRACTION, rel=1e-6)


# ── gpu_spec: exact match after normalizing, never by substring ──────────────────

@pytest.mark.parametrize("name,expected", [
    ("Tesla T4", "Tesla T4"),
    ("NVIDIA Tesla T4", "Tesla T4"),
    ("Tesla V100", "Tesla V100"),
    ("Tesla V100-PCIE-32GB", "Tesla V100"),
    ("Tesla V100-SXM2-32GB", "Tesla V100"),
    ("V100-PCIE", "V100-PCIE"),
    ("NVIDIA GeForce RTX 3060 Ti", "RTX 3060 Ti"),
    ("rtx 3060 ti", "RTX 3060 Ti"),
    ("NVIDIA GeForce RTX 3090", "RTX 3090"),
    ("NVIDIA GeForce RTX 4090", "RTX 4090"),
    ("A100 40GB", "A100 40GB"),
    ("NVIDIA A100 80GB PCIe", "A100 80GB"),
    ("Tesla P100-PCIE-16GB", "P100"),
    ("NVIDIA H100 80GB HBM3", "H100"),
])
def test_gpu_spec_real_names_resolve_as_before(name, expected):
    assert gpu_spec(name).name == expected


@pytest.mark.parametrize("name", [
    "NVIDIA GeForce RTX 3060",      # 12 GB card: not the 3060 Ti (8 GB)
    "RTX 3060",
    "RTX 3090 Ti",                  # not the 3090
    "NVIDIA A100",                  # 40 or 80 GB: ambiguous
    "Tesla T4G",
    "",
    None,
])
def test_gpu_spec_similar_but_different_gpu_is_unknown(name):
    assert gpu_spec(name) is None


# ── Ring all-reduce with the measured bandwidth (24/11/2026) ─────────────────────

def test_allreduce_time_is_the_ring_formula():
    from src.performance_model import allreduce_time
    assert allreduce_time(22.0, 1, 4.05e9, 100) == 0.0
    one_step = 4 * 22e6 / 4.05e9                    # n = 2: 2(n-1)/n = 1, fp32 gradients
    assert allreduce_time(22.0, 2, 4.05e9, 1) == pytest.approx(one_step)
    assert allreduce_time(22.0, 4, 4.05e9, 1) == pytest.approx(1.5 * one_step)


def test_measured_allreduce_bandwidth_wins_over_the_derated_nominal():
    from src.performance_model import INTERCONNECT_BW, NOMINAL_ALLREDUCE_DERATE, allreduce_bandwidth
    assert allreduce_bandwidth(gpu_spec("Tesla T4")) == (pytest.approx(4.05e9), True)
    assert allreduce_bandwidth(gpu_spec("RTX 3090")) == (
        INTERCONNECT_BW["pcie"] * NOMINAL_ALLREDUCE_DERATE, False)
    assert allreduce_bandwidth(gpu_spec("A100 80GB"))[0] == pytest.approx(
        INTERCONNECT_BW["nvlink"] * NOMINAL_ALLREDUCE_DERATE)


def test_unmeasured_gpu_keeps_its_previous_sync_and_says_so():
    """The ring at the derated nominal equals the former 8P/β for 2 GPUs."""
    p = predict("ddp", "vit_base_patch16_224", "RTX 3090", n_gpus=2, dataset_size=5000,
                batch=96, precision="fp32", epochs=15)
    steps = -(-5000 // 96)
    assert p.t_sync_s == pytest.approx(steps * 8 * 85.8e6 / 16e9, rel=1e-6)
    assert any("nominal interconnect bandwidth" in n for n in p.notes)
    t4 = predict("ddp", "vit_base_patch16_224", "Tesla T4", n_gpus=2, dataset_size=5000,
                 batch=96, precision="fp32", epochs=15)
    assert not any("nominal interconnect bandwidth" in n for n in t4.notes)


def test_ddp_sync_term_uses_the_measured_t4_bandwidth():
    p = predict("ddp", "vit_base_patch16_224", "Tesla T4", n_gpus=2, dataset_size=5000,
                batch=96, precision="fp32", epochs=15)
    steps = -(-5000 // 96)                          # 48 per GPU × 2 GPUs per step
    assert p.t_sync_s == pytest.approx(steps * 4 * 85.8e6 / 4.05e9, rel=1e-6)


# ── Pipeline (GPipe) and the VRAM of split strategies (24/11/2026) ──────────────

def _vit_large_t4(strategy, micro=4, batch=48):
    return predict(strategy, "vit_large_patch16_224", "Tesla T4", n_gpus=2, dataset_size=5000,
                   batch=batch, precision="fp32", epochs=1, micro_batches=micro)


def test_split_strategies_hold_half_the_model_per_gpu():
    """vit_large, batch 48, fp32: OOM on one T4 (measured), fits split over two (the
    logs/kaggle/model_parallel/vit_large_patch16_224/train_10062026_214332 run)."""
    single = predict("single", "vit_large_patch16_224", "Tesla T4", dataset_size=5000, batch=48,
                     precision="fp32", epochs=1)
    assert not single.fits_in_memory
    for strategy in ("model_parallel", "pipeline"):
        p = _vit_large_t4(strategy)
        assert p.fits_in_memory
        # the saved-bytes memory model is the allocator peak: no per-GPU context overhead
        assert p.vram_per_gpu_gb == pytest.approx(single.vram_per_gpu_gb / 2, rel=1e-6)


def test_pipeline_speedup_follows_the_gpipe_bubble():
    """fp32 (no batch-size term): speedup over one GPU = m·p / (m+p−1)."""
    for m in (1, 2, 4, 8):
        assert _vit_large_t4("pipeline", m).speedup == pytest.approx(2 * m / (m + 1), rel=0.02)
    assert _vit_large_t4("model_parallel").speedup == pytest.approx(1.0, rel=0.02)


def test_pipeline_power_grows_with_the_busy_fraction():
    from src.performance_model import MODEL_PARALLEL_POWER_FRACTION, split_power_fraction
    assert split_power_fraction("model_parallel", 2) == MODEL_PARALLEL_POWER_FRACTION
    assert split_power_fraction("pipeline", 2, 1) == pytest.approx(MODEL_PARALLEL_POWER_FRACTION)
    fracs = [split_power_fraction("pipeline", 2, m) for m in (1, 2, 4, 8, 16)]
    assert fracs == sorted(fracs)
    assert split_power_fraction("ddp", 2, 4) == 1.0
    assert any("bubble" in n for n in _vit_large_t4("pipeline").notes)


@pytest.mark.parametrize("strategy, micro, watts, calibration", [
    ("model_parallel", 1, 109.7, True), ("pipeline", 2, 118.8, True),
    ("pipeline", 4, 125.0, True), ("pipeline", 8, 129.2, True),
    ("pipeline", 16, 131.7, False),        # pipeline_micro1: out of sample
    ("pipeline", 8, 132.0, False),         # pipeline_micro1, batch 8 (same busy as m = 8)
])
def test_split_power_matches_the_kaggle_runs(strategy, micro, watts, calibration):
    """Power of the 2 T4 (train) in the 24/11/2026 Kaggle runs (ViT-B, 512 px), against the
    calibrated T4 power (64 W per GPU) × the split fraction: ≤0.5 % in calibration, ≤2.5 % out."""
    from src.performance_model import gpu_spec, split_power_fraction
    predicted = 2 * gpu_spec("Tesla T4").train_power_w * split_power_fraction(strategy, 2, micro)
    assert predicted == pytest.approx(watts, rel=0.005 if calibration else 0.025)


def test_pipeline_charges_the_step_cost_once_plus_a_small_cost_per_micro_batch():
    """With AMP (three-term throughput) the pipeline runs at the full batch's throughput plus
    PIPELINE_MICRO_BATCH_COST_S per extra micro-batch, not at the micro-batch's throughput."""
    from src.performance_model import (PIPELINE_MICRO_BATCH_COST_S, gpu_spec, model_spec,
                                       train_throughput)
    vit_b = model_spec("vit_base_patch16_224")
    gpu = gpu_spec("Tesla T4")
    full = train_throughput(vit_b, gpu, "amp", 16)[0]
    p = predict("pipeline", "vit_base_patch16_224", "Tesla T4", n_gpus=2, dataset_size=1600,
                batch=16, precision="amp", epochs=1, micro_batches=8)
    expected = 1 / (1 / full + PIPELINE_MICRO_BATCH_COST_S * 7 / 16)
    assert p.train_ips_per_gpu == pytest.approx(expected)
    assert p.train_ips_per_gpu > train_throughput(vit_b, gpu, "amp", 2)[0]


def test_pipeline_micro_batches_are_capped_at_the_batch():
    """ModelParallelViT never makes more micro-batches than images: m = 64 at batch 16 is m = 16."""
    capped = _vit_large_t4("pipeline", 64, batch=16)
    assert capped.time_per_epoch_train_s == pytest.approx(
        _vit_large_t4("pipeline", 16, batch=16).time_per_epoch_train_s)
    assert any("16 micro-batches" in n for n in capped.notes)


def test_split_calibration_is_flagged_outside_the_t4_with_amp():
    def flagged(gpu, precision):
        p = predict("pipeline", "vit_base_patch16_224", gpu, n_gpus=2, batch=16,
                    precision=precision, epochs=1)
        return any("extrapolated" in n for n in p.notes)
    assert not flagged("Tesla T4", "amp")
    assert flagged("Tesla T4", "fp32")
    assert flagged("Tesla V100", "amp")


def test_eval_power_fraction_for_by_name():
    from src.performance_model import EVAL_POWER_FRACTION, eval_power_fraction_for
    assert eval_power_fraction_for("Tesla V100-SXM2-32GB") == pytest.approx(0.65)
    assert eval_power_fraction_for("Tesla T4") == pytest.approx(EVAL_POWER_FRACTION)
    assert eval_power_fraction_for(None) == pytest.approx(EVAL_POWER_FRACTION)
    assert eval_power_fraction_for("unknown card") == pytest.approx(EVAL_POWER_FRACTION)


# ── ZeRO-1: Adam's state split among the GPUs (out-of-sample, 2 × T4, docs/estrategias_t4.md §5) ──

_MIB = 2 ** 20
# (name, parameters with the 7-class DermaMNIST head, measured DDP → ZeRO-1 saving in MiB)
_ZERO1_MEASURED = [
    ("ViT-B, batch 64", 85_804_039, 327),
    ("ViT-L, batch 32", 303_308_807, 1156),
    ("ViT-L, batch 48", 303_308_807, 1163),
    ("ViT-L, batch 64", 303_308_807, 1151),
]


def _spec(params: int):
    return ModelSpec("probe", params / 1e6, 1.0, 0.1, saved_gb_per_img=0.1)


@pytest.mark.parametrize("name,params,measured_mib", _ZERO1_MEASURED)
def test_zero1_saving_matches_the_measured_one(name, params, measured_mib):
    spec = _spec(params)
    saving = (estimate_vram_gb(spec, 32, "amp") - estimate_vram_gb(spec, 32, "amp",
                                                                   optimizer_shards=2)) * 1e9
    assert saving / _MIB == pytest.approx(measured_mib, rel=0.01)


def test_zero1_default_is_unchanged_and_shards_scale():
    spec = model_spec("vit_base_patch16_224")
    plain = estimate_vram_gb(spec, 32, "amp")
    assert estimate_vram_gb(spec, 32, "amp", optimizer_shards=1) == plain
    p = spec.params_m * 1e6
    for n in (2, 4):
        got = plain - estimate_vram_gb(spec, 32, "amp", optimizer_shards=n)
        assert got == pytest.approx((1 - 1 / n) * 8 * p / 1e9)


def test_predict_zero1_lowers_only_the_memory():
    kw = dict(n_gpus=2, dataset_size=5000, batch=64, precision="amp", model=model_spec("vit_base_patch16_224"))
    base, z = predict("ddp", "vit_base_patch16_224", "Tesla T4", **kw), \
        predict("ddp", "vit_base_patch16_224", "Tesla T4", zero1=True, **kw)
    assert base.optimizer_shards == 1
    assert z.optimizer_shards == 2
    assert z.vram_per_gpu_gb < base.vram_per_gpu_gb
    assert z.time_per_epoch_train_s == pytest.approx(base.time_per_epoch_train_s)
    assert any("ZeRO-1" in n for n in z.notes)
    assert not any("ZeRO-1" in n for n in base.notes)
    # one GPU: nothing to split
    one = predict("ddp", "vit_base_patch16_224", "Tesla T4", n_gpus=1, zero1=True)
    assert one.optimizer_shards == 1


@pytest.mark.parametrize("strategy", ["single", "fsdp", "pipeline"])
def test_predict_zero1_rejects_other_strategies(strategy):
    with pytest.raises(ValueError, match="ddp"):
        predict(strategy, "vit_base_patch16_224", "Tesla T4", n_gpus=2, zero1=True)


def test_zero1_fits_more_when_memory_is_tight():
    spec, gpu = model_spec("vit_large_patch16_224"), gpu_spec("Tesla T4")
    # The first batch that does not fit with plain DDP fits once Adam's state is split
    first_oom = next(b for b in range(1, 513) if not fits_in_memory(spec, gpu, b, "amp"))
    assert fits_in_memory(spec, gpu, first_oom, "amp", optimizer_shards=2)
    assert max_batch(spec, gpu, "amp", optimizer_shards=8) >= max_batch(spec, gpu, "amp")


def test_a_dataset_in_memory_has_no_disk_floor():
    """``disk_type="ram"``: no file read per image, so the epoch is compute plus sync."""
    import math
    from src.performance_model import DISK_RIO, estimate_rio, predict
    assert math.isinf(DISK_RIO["ram"]) and math.isinf(estimate_rio("ram"))
    assert estimate_rio("ram", measured=500.0) == 500.0               # a real probe still wins
    assert math.isinf(estimate_rio("ram", nfs=True))                   # in memory: NFS does not apply
    for strategy, n in (("single", 1), ("ddp", 2)):
        p = predict(strategy, "vit_small_patch16_224", "Tesla T4", n_gpus=n, dataset_size=10000,
                    batch=64, precision="amp", epochs=1, disk_type="ram")
        assert p.t_io_s == 0.0 and p.bottleneck != "io"
        assert p.time_per_epoch_train_s == pytest.approx(p.t_compute_s + p.t_sync_s)
        assert math.isfinite(p.time_per_epoch_total_s) and math.isfinite(p.energy_per_epoch_wh)
