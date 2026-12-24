"""Three-term throughput model in the predictor (src/performance_model.py, section 8 of
docs/performance_model.md): t = a·F + b·A + d/B, with coefficients for amp and for fp32.

The F/A features are the ones the architecture study measured at 512 px (CPU, no GPU), so
these tests run without torch; the throughputs are the versioned measurements."""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.performance_model import (  # noqa: E402
    FITS_BY_PRECISION, GPU_TABLE, THROUGHPUT_FITS, THROUGHPUT_FITS_FP32, THROUGHPUT_MEASURED, THROUGHPUT_MFU,
    THROUGHPUT_REFERENCE_GPU, THROUGHPUT_THREE_TERM, ModelSpec, estimate_rc, gpu_spec,
    model_spec, predict, three_term_ips, throughput_fit, train_throughput,
)

DATA = ROOT / "docs/research/datos/throughput_arquitecturas_amp.csv"
BATCH = 16
# (forward GFLOPs, saved activation GB) per image at 512 px — the study's features
# (scripts/predictor_architecture_study.py, output of 23/11/2026).
FEATURES_512 = {
    "vit_small_patch16_224": (31.7, 0.309),
    "deit3_small_patch16_224.fb_in22k_ft_in1k": (31.7, 0.347),
    "eva02_small_patch14_224.mim_in22k": (43.3, 0.522),
    "swin_tiny_patch4_window7_224": (25.5, 0.591),
    "convnext_tiny.fb_in22k": (23.3, 0.570),
    "resnet50": (21.4, 0.449),
    "efficientnet_b0": (2.0, 0.461),
    "tf_efficientnetv2_s": (14.9, 0.805),
    "vit_base_patch16_224.augreg2_in21k_ft_in1k": (107.0, 0.615),
    "efficientnet_b3": (5.0, 0.890),
    "convnext_small.fb_in22k": (45.4, 0.910),
    "maxvit_tiny_tf_512.in1k": (33.2, 1.877),
    "swinv2_tiny_window8_256": (23.7, 0.727),
}


def _measured(gpu: str) -> dict[str, float]:
    with open(DATA, newline="") as f:
        return {r["model"]: float(r["train_ips"]) for r in csv.DictReader(f)
                if r["gpu"] == gpu and r["img_size"] == "512"}


def _spec(name: str) -> ModelSpec:
    f, a = FEATURES_512[name]
    return ModelSpec(name, 20.0, f, 0.1, calibrated=False, saved_gb_per_img=a)


# Mean in-sample error at 512 px, batch 16, of each GPU's fit (8.3 %, 11.4 % and 12.3 % on
# 26/11/2026; the V100 refit of 18/12/2026, with 224/384 px points added, 12.7 %), with a small
# margin: a refit that gets worse shows up here.
_IN_SAMPLE_LIMIT = {"RTX 3060 Ti": 0.09, "Tesla T4": 0.12, "Tesla V100": 0.13}


@pytest.mark.parametrize("gpu", list(_IN_SAMPLE_LIMIT))
def test_fit_reproduces_its_own_measurements(gpu):
    """Calibration (in-sample): each GPU's fit against the throughputs it was fitted on."""
    errs = []
    for name, real in _measured(gpu).items():
        ips, calibrated = three_term_ips(_spec(name), gpu_spec(gpu), BATCH)
        assert calibrated
        errs.append(abs(ips / real - 1))
    assert sum(errs) / len(errs) < _IN_SAMPLE_LIMIT[gpu]
    assert max(errs) < 0.40          # the Swin family is the known worst case


def test_every_fit_is_checked_in_sample():
    """Every distinct fit (aliases share one) has its in-sample check above."""
    assert {id(f) for f in THROUGHPUT_FITS.values()} == \
        {id(THROUGHPUT_FITS[g]) for g in _IN_SAMPLE_LIMIT}


# (forward GFLOPs, saved activation GB) per image of the points added to the V100 on 18/12/2026
# (src/model_profile.py on CPU): 224 px and 384 px, the sizes its first fit lacked.
FEATURES_V100_18122026 = {
    ("vit_base_patch16_224", 224): (17.600, 0.1182),
    ("vit_tiny_patch16_224", 224): (1.300, 0.0300),
    ("deit3_small_patch16_224.fb_in22k_ft_in1k", 224): (4.599, 0.0667),
    ("efficientnet_b3", 224): (0.961, 0.1711),
    ("eva02_small_patch14_224.mim_in22k", 224): (6.124, 0.1035),
    ("tf_efficientnetv2_s", 224): (2.849, 0.1555),
    ("vit_base_patch16_224.augreg2_in21k_ft_in1k", 224): (17.600, 0.1182),
    ("convnext_tiny.fb_in22k", 384): (13.092, 0.3208),
    ("deit3_small_patch16_224.fb_in22k_ft_in1k", 384): (15.490, 0.1953),
    ("efficientnet_b0", 384): (1.129, 0.2593),
    ("efficientnet_b3", 384): (2.821, 0.5013),
    ("eva02_small_patch14_224.mim_in22k", 384): (20.576, 0.2940),
    ("resnet50", 384): (12.011, 0.2529),
    ("swin_tiny_patch4_window7_224", 384): (14.299, 0.3311),
    ("tf_efficientnetv2_s", 384): (8.364, 0.4538),
    ("vit_base_patch16_224.augreg2_in21k_ft_in1k", 384): (55.484, 0.3461),
    ("vit_small_patch16_224", 384): (15.490, 0.1740),
}


def _v100_points_18122026() -> list[tuple[ModelSpec, int, float]]:
    with open(DATA, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["gpu"] == "Tesla V100" and "18122026" in r["source"]]
    out = []
    for r in rows:
        fl, sv = FEATURES_V100_18122026[(r["model"], int(r["img_size"]))]
        out.append((ModelSpec(r["model"], 20.0, fl, 0.1, calibrated=False, saved_gb_per_img=sv),
                    int(r["batch"]), float(r["train_ips"])))
    return out


def test_v100_refit_takes_in_the_points_its_former_fit_missed():
    """The 19 points of 18/12/2026: out of sample, the former V100 fit (26/11/2026) missed them by
    16.5 % on average, almost always pessimistic; the refit, with them inside, does better."""
    from src.performance_model import ThroughputFit
    points = _v100_points_18122026()
    assert len(points) == 19
    gpu = gpu_spec("Tesla V100")
    current = THROUGHPUT_FITS["Tesla V100"]
    try:
        THROUGHPUT_FITS["Tesla V100"] = ThroughputFit(1.2392e-4, 8.7489e-3, 33.98e-3)
        before = [three_term_ips(m, gpu, b)[0] / ips - 1 for m, b, ips in points]
    finally:
        THROUGHPUT_FITS["Tesla V100"] = current
    after = [three_term_ips(m, gpu, b)[0] / ips - 1 for m, b, ips in points]
    mean_abs = lambda e: sum(abs(x) for x in e) / len(e)          # noqa: E731
    assert mean_abs(before) == pytest.approx(0.165, abs=0.005)
    assert sum(x < 0 for x in before) == 15
    assert mean_abs(after) < 0.15


def test_v100_fit_under_both_table_names():
    """The web offers "V100-PCIE": the same card measured on VERODE, not a datasheet transfer."""
    m = _spec("vit_small_patch16_224")
    ips, calibrated = three_term_ips(m, gpu_spec("V100-PCIE"), BATCH)
    assert calibrated
    assert ips == pytest.approx(three_term_ips(m, gpu_spec("Tesla V100"), BATCH)[0])


def test_transfer_to_the_v100_was_close_before_measuring_it():
    """Validation (out-of-sample): the 3060 Ti fit moved to the V100 by the datasheets only,
    before the V100 had a fit (26/11/2026): ×1.09 optimistic, 14 % relative-cost error."""
    ref = THROUGHPUT_FITS.pop("Tesla V100")
    try:
        assert not throughput_fit(gpu_spec("Tesla V100"))[1]
        ratios = [three_term_ips(_spec(n), gpu_spec("Tesla V100"), BATCH)[0] / real
                  for n, real in _measured("Tesla V100").items()]
    finally:
        THROUGHPUT_FITS["Tesla V100"] = ref
    common = sorted(ratios)[len(ratios) // 2]
    shape = [abs(r / common - 1) for r in ratios]
    assert 1.0 < common < 1.2
    assert sum(shape) / len(shape) < 0.16


def test_flops_only_is_far_worse_on_the_same_data():
    """Why the term exists: FLOPs only (MFU × π) misses the memory-bound architectures."""
    g = gpu_spec(THROUGHPUT_REFERENCE_GPU)
    errs = [abs(estimate_rc(_spec(n), g, "amp") / real - 1)
            for n, real in _measured(THROUGHPUT_REFERENCE_GPU).items()]
    assert sum(errs) / len(errs) > 1.0


def test_transfer_keeps_the_relative_cost_on_the_t4():
    """Validation (out-of-sample): the 3060 Ti fit moved to a T4 by the datasheets only.
    Absolute speed is off by a common factor (~1.5); the relative cost of architectures
    (error after removing the median ratio) stays small, including 3 unseen models."""
    ref = THROUGHPUT_FITS.pop("Tesla T4")      # pretend the T4 was never measured
    try:
        fit, calibrated = throughput_fit(gpu_spec("Tesla T4"))
        assert not calibrated
        ratios = {n: three_term_ips(_spec(n), gpu_spec("Tesla T4"), BATCH)[0] / real
                  for n, real in _measured("Tesla T4").items()}
    finally:
        THROUGHPUT_FITS["Tesla T4"] = ref
    common = sorted(ratios.values())[len(ratios) // 2]
    shape = [abs(r / common - 1) for r in ratios.values()]
    assert 1.2 < common < 1.8                   # optimistic, as documented (×1.49)
    assert sum(shape) / len(shape) < 0.15


def test_gpu_without_fit_uses_the_transferred_one():
    a100 = gpu_spec("A100 40GB")                     # no measurements of its own
    fit, calibrated = throughput_fit(a100)
    ref = THROUGHPUT_FITS[THROUGHPUT_REFERENCE_GPU]
    assert not calibrated
    assert fit.b_s_per_gb == pytest.approx(ref.b_s_per_gb * 448.0 / a100.mem_bw_gbs)
    assert fit.d_s_per_step == ref.d_s_per_step


def test_every_gpu_has_a_bandwidth():
    assert all(g.mem_bw_gbs > 0 for g in GPU_TABLE.values())


def test_bigger_batch_amortises_the_fixed_cost():
    m, g = _spec("efficientnet_b0"), gpu_spec("RTX 3060 Ti")
    assert three_term_ips(m, g, 64)[0] > three_term_ips(m, g, 8)[0]


def test_model_without_saved_figure_falls_back_to_mfu():
    m, g = ModelSpec("x", 20.0, 10.0, 0.1), gpu_spec("Tesla T4")
    assert three_term_ips(m, g, 16) is None
    ips, how, _ = train_throughput(m, g, "amp", 16)
    assert how == THROUGHPUT_MFU
    assert ips == pytest.approx(estimate_rc(m, g, "amp"))


@pytest.mark.parametrize("precision,expected", [("bf16", THROUGHPUT_MFU), ("tf32", THROUGHPUT_MFU),
                                                 *[(p, THROUGHPUT_THREE_TERM) for p in FITS_BY_PRECISION]])
def test_three_term_only_in_the_precisions_that_were_measured(precision, expected):
    _, how, _ = train_throughput(model_spec("vit_base_patch16_224"), gpu_spec("Tesla T4"),
                                 precision, 32)
    assert how == expected


def test_measured_throughput_wins():
    g = gpu_spec("Tesla T4")
    ips, how, calibrated = train_throughput(model_spec("vit_base_patch16_224"), g, "amp", 32,
                                            rc_measured=26.0)
    assert how == THROUGHPUT_MEASURED and calibrated
    assert ips == pytest.approx(26.0 * g.tensor_speedup)


def test_prediction_reports_the_throughput_and_its_source():
    p = predict("single", "vit_base_patch16_224", "Tesla T4", batch=32, precision="amp")
    assert p.throughput_model == THROUGHPUT_THREE_TERM
    assert p.train_ips_per_gpu > 0
    assert p.t_compute_s == pytest.approx(5000 / p.train_ips_per_gpu)
    v = predict("single", "vit_base_patch16_224", "A100 40GB", batch=32, precision="amp")
    assert any("datasheet" in n for n in v.notes)
    v100 = predict("single", "vit_base_patch16_224", "Tesla V100", batch=32, precision="amp")
    assert not any("datasheet" in n for n in v100.notes)    # measured on VERODE (26/11/2026)


def test_vit_base_amp_on_t4_matches_the_measured_speedup():
    """Validation (out-of-sample, BigEarthNet 224 px): the T4 fit was made on synthetic 512 px
    batches; vit_base fp32 → AMP measured 3.80× on Kaggle (section 4)."""
    fp32 = predict("single", "vit_base_patch16_224", "Tesla T4", batch=32, precision="fp32")
    amp = predict("single", "vit_base_patch16_224", "Tesla T4", batch=32, precision="amp")
    assert fp32.train_ips_per_gpu * 3.80 == pytest.approx(amp.train_ips_per_gpu, rel=0.10)


def test_fixed_cost_per_step_matches_the_batch_sweep():
    """Calibration (in-sample) of d: RTX 3060 Ti, 224 px, AMP, batch 8/32/64 (logs/local/benchmark/
    benchmark_23112026_223*). The table models predict those throughputs within ~9 %, and the
    fitted d agrees with the per-step intercepts measured per model (12-20 ms)."""
    measured = {"vit_small_patch16_224": {8: 318.5, 32: 507.8, 64: 573.5},
                "resnet50": {8: 282.6, 32: 409.1, 64: 446.7},
                "efficientnet_b0": {8: 286.6, 32: 657.4, 64: 718.0}}
    g = gpu_spec("RTX 3060 Ti")
    errs = [abs(three_term_ips(model_spec(m), g, b)[0] / ips - 1)
            for m, by_batch in measured.items() for b, ips in by_batch.items()]
    assert sum(errs) / len(errs) < 0.12
    assert 0.013 <= THROUGHPUT_FITS["RTX 3060 Ti"].d_s_per_step <= 0.020


# ── Full precision (scripts/fp32_throughput_study.py) ────────────────────────────────

sys.path.insert(0, str(ROOT / "scripts"))
import fp32_throughput_study as fp32  # noqa: E402


def _fp32_points(gpu: str) -> list[dict]:
    if gpu in fp32.SWEEPS:
        return fp32.sweep(gpu)
    return [r for r in fp32._rows(fp32.DATA) if r["deterministic"] == "1"]


@pytest.mark.parametrize("gpu,points,limit", [("RTX 3060 Ti", 61, 0.105), ("Tesla T4", 26, 0.05), ("Tesla V100", 27, 0.105)])
def test_fp32_coefficients_are_those_of_the_measurements(gpu, points, limit):
    """Calibration (in-sample): the constants come from the versioned data, ConvNeXt apart."""
    rows = [r for r in _fp32_points(gpu) if not r["model"].startswith(fp32.CONVNEXT)]
    assert len(rows) == points
    a, b, d = fp32.fit(rows)
    fit = THROUGHPUT_FITS_FP32[gpu]
    assert (fit.a_s_per_gflop, fit.b_s_per_gb, fit.d_s_per_step) == pytest.approx((a, b, d), rel=1e-3)
    f, s, ips, batch = fp32.columns(rows)
    assert abs(fp32.relative_errors(fp32.predict_ips(a, b, f, s, d, batch), ips)).mean() < limit


def test_the_deterministic_mode_only_slows_down_the_convolutions():
    rows = fp32._rows(fp32.DATA)
    key = lambda r: (r["model"], r["img_size"], r["batch"])  # noqa: E731
    free = {key(r): float(r["train_ips"]) for r in rows if r["deterministic"] == "0"}
    cost = {key(r): free[key(r)] / float(r["train_ips"]) for r in rows if r["deterministic"] == "1" and key(r) in free}
    assert max(v for k, v in cost.items() if k[0].startswith(("vit", "deit", "swin", "eva"))) < 1.06
    assert max(v for k, v in cost.items() if k[0] == "convnext_tiny") > 2.5


def test_an_unknown_gpu_gets_the_fp32_speed_of_the_reference_without_the_tensor_cores():
    """Transfer by the datasheet in fp32: checked on the T4 as if it had never been measured."""
    own = THROUGHPUT_FITS_FP32.pop("Tesla T4")
    try:
        fit, calibrated = throughput_fit(gpu_spec("Tesla T4"), "fp32")
    finally:
        THROUGHPUT_FITS_FP32["Tesla T4"] = own
    assert not calibrated
    ratio = GPU_TABLE[THROUGHPUT_REFERENCE_GPU].fp32_tflops / GPU_TABLE["Tesla T4"].fp32_tflops
    assert fit.a_s_per_gflop == pytest.approx(THROUGHPUT_FITS_FP32[THROUGHPUT_REFERENCE_GPU].a_s_per_gflop * ratio)
    rows = [r for r in fp32.sweep("Tesla T4") if not r["model"].startswith(fp32.CONVNEXT)]
    f, s, ips, batch = fp32.columns(rows)
    pred = fp32.predict_ips(fit.a_s_per_gflop, fit.b_s_per_gb, f, s, fit.d_s_per_step, batch)
    assert abs(fp32.relative_errors(pred, ips)).mean() < 0.25
