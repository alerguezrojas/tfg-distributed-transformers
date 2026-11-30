"""Reference models of the throughput predictor and their protocol (src/analysis/baselines.py).

Synthetic data where the answer is known, plus the real sweep of 23-26/11/2026 (RTX 3060 Ti,
T4, V100; 512 px, AMP, batch 16) to check that the three-term model beats the FLOPs-only one."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.analysis.baselines import (  # noqa: E402
    ARCH_FEATURES_512, BASELINES, SWEEP_BATCH, Datasheet, Point, leave_one_gpu_out,
    leave_one_model_out, load_sweep, roofline_seconds, summarize,
)
from src.performance_model import gpu_spec  # noqa: E402

DATA = ROOT / "docs/research/datos/throughput_arquitecturas_amp.csv"
BY_NAME = {b.name: b for b in BASELINES}
SHEETS = {"slow": Datasheet(10_000.0, 300.0), "mid": Datasheet(20_000.0, 500.0),
          "fast": Datasheet(40_000.0, 900.0)}


def _synthetic(time_of):
    """Points of the three fake GPUs whose seconds per image are ``time_of(features, sheet)``."""
    pts = []
    for gpu, ds in SHEETS.items():
        for i, (f, a, m) in enumerate(ARCH_FEATURES_512.values()):
            t = time_of(f, a, m, ds)
            pts.append(Point(gpu, f"m{i}", f, a, m, 1.0 / t))
    return pts


def _errors(pts, protocol, name):
    return np.array([e.rel for e in protocol(pts, SHEETS, BY_NAME[name])])


def test_three_term_is_exact_on_data_it_generates():
    """t = a·F + b·A + d/B, with a and b scaling as the datasheets say: both protocols recover it."""
    def t(f, a, m, ds):
        return 2.0e9 / ds.peak_gflops * f * 1e-4 + 5.0e3 / ds.bw_gbs * a * 1e-3 + 0.02 / SWEEP_BATCH
    pts = _synthetic(t)
    assert np.abs(_errors(pts, leave_one_model_out, "three_term")).max() < 1e-6
    assert np.abs(_errors(pts, leave_one_gpu_out, "three_term")).max() < 1e-6


def test_flops_only_is_exact_when_time_is_proportional_to_flops():
    pts = _synthetic(lambda f, a, m, ds: 1e6 * f / ds.peak_gflops)
    assert np.abs(_errors(pts, leave_one_model_out, "flops")).max() < 1e-9
    assert np.abs(_errors(pts, leave_one_gpu_out, "flops")).max() < 1e-9


def test_params_model_is_exact_when_time_is_proportional_to_parameters():
    pts = _synthetic(lambda f, a, m, ds: 3e-3 * m * 300.0 / ds.bw_gbs)
    assert np.abs(_errors(pts, leave_one_model_out, "params")).max() < 1e-9
    assert np.abs(_errors(pts, leave_one_gpu_out, "params")).max() < 1e-9


def test_roofline_takes_the_larger_of_compute_and_memory_time():
    ds = Datasheet(1_000.0, 100.0)
    # 100 GFLOPs·6 / 1000 GFLOP/s = 0.6 s of compute against 1 GB / 100 GB/s = 0.01 s of memory
    assert roofline_seconds(100.0, 1.0, ds) == pytest.approx(0.6)
    assert roofline_seconds(1.0, 50.0, ds) == pytest.approx(0.5)      # memory-bound


def test_roofline_fit_recovers_a_common_efficiency():
    """Time = peak time / η on every GPU: the fitted η is exact, even moved to another GPU."""
    eta = 0.37
    pts = _synthetic(lambda f, a, m, ds: roofline_seconds(f, a, ds) / eta)
    assert np.abs(_errors(pts, leave_one_model_out, "roofline_fit")).max() < 1e-9
    assert np.abs(_errors(pts, leave_one_gpu_out, "roofline_fit")).max() < 1e-9
    # and the unfitted peak is off by exactly 1/η in speed
    assert _errors(pts, leave_one_model_out, "roofline_peak") == pytest.approx(1 / eta - 1)


def test_free_regression_pools_the_other_gpus_without_datasheets():
    """The same time on every GPU: pooling is exact; with GPU-dependent time it cannot be."""
    same = _synthetic(lambda f, a, m, ds: 1e-4 * f + 1e-3 * a + 0.01)
    assert np.abs(_errors(same, leave_one_gpu_out, "free_ols")).max() < 1e-6
    scaled = _synthetic(lambda f, a, m, ds: (1e-4 * f + 1e-3 * a + 0.01) * 900.0 / ds.bw_gbs)
    assert np.abs(_errors(scaled, leave_one_gpu_out, "free_ols")).max() > 0.1
    assert np.abs(_errors(scaled, leave_one_gpu_out, "flops")).max() > 0.01   # not exact either


def test_leave_one_model_out_predicts_without_the_held_out_point():
    """With time proportional to FLOPs, tripling the throughput of one point leaves the others
    exact and its own error at 1/3 − 1: it was predicted by a fit that never saw it."""
    pts = _synthetic(lambda f, a, m, ds: 1e6 * f / ds.peak_gflops)
    bad = Point(pts[0].gpu, pts[0].model, pts[0].flops, pts[0].saved_gb, pts[0].params_m,
                pts[0].ips * 3.0)
    errs = leave_one_model_out([bad, *pts[1:]], SHEETS, BY_NAME["flops"])
    first = next(e for e in errs if e.gpu == bad.gpu and e.model == bad.model)
    assert first.rel == pytest.approx(1 / 3 - 1, rel=0.05)       # predicted without the outlier


@pytest.mark.parametrize("name", [b.name for b in BASELINES])
def test_leave_one_gpu_out_never_uses_the_validated_gpus_throughput(name):
    """Tripling every measured throughput of the held-out GPU leaves its predictions unchanged
    (so each error becomes (1 + e)/3 − 1): calibration only sees the other GPUs."""
    pts = _synthetic(lambda f, a, m, ds: 1e-4 * f + 1e-3 * a + 0.01 + 1e-9 * ds.peak_gflops)
    held = "mid"
    tripled = [Point(p.gpu, p.model, p.flops, p.saved_gb, p.params_m,
                     p.ips * 3.0 if p.gpu == held else p.ips) for p in pts]
    before = [e.rel for e in leave_one_gpu_out(pts, SHEETS, BY_NAME[name]) if e.gpu == held]
    after = [e.rel for e in leave_one_gpu_out(tripled, SHEETS, BY_NAME[name]) if e.gpu == held]
    assert after == pytest.approx([(1 + e) / 3 - 1 for e in before])


def test_free_regression_on_datasheet_features_transfers_across_gpus():
    """t = a·F/P + b·A/BW + c0 with the same constants everywhere: pooling after dividing by
    the peaks is exact on a GPU never seen, where the plain pooled regression is not."""
    pts = _synthetic(lambda f, a, m, ds: 1e6 * f / ds.peak_gflops + 1e3 * a / ds.bw_gbs + 0.01)
    assert np.abs(_errors(pts, leave_one_gpu_out, "free_ols_spec")).max() < 1e-6
    assert np.abs(_errors(pts, leave_one_gpu_out, "free_ols")).max() > 0.05


def test_summary_mean_and_percentile():
    from src.analysis.baselines import Err
    errs = [Err("g", f"m{i}", e) for i, e in enumerate([-0.1, 0.1, 0.2, -0.2, 0.0])]
    s = summarize(errs)
    assert s.mae == pytest.approx(0.12) and s.n == 5
    assert s.p90 == pytest.approx(0.2)
    assert summarize([*errs, Err("h", "x", 1.0)], gpu="h").mae == pytest.approx(1.0)


# ── The real sweep ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def real():
    pts = load_sweep(DATA)
    sheets = {}
    for g in {p.gpu for p in pts}:
        s = gpu_spec(g)
        sheets[g] = Datasheet(s.fp32_tflops * s.tensor_speedup * 1e3, s.mem_bw_gbs)
    return pts, sheets


def test_sweep_has_the_three_gpus(real):
    pts, _ = real
    assert {p.gpu for p in pts} == {"RTX 3060 Ti", "Tesla T4", "Tesla V100"}
    assert len(pts) == 36


@pytest.mark.parametrize("protocol", [leave_one_model_out, leave_one_gpu_out])
def test_three_term_does_not_lose_to_flops_only_on_the_real_sweep(real, protocol):
    """Validation (out-of-sample): the memory term pays off both leaving a model out and
    leaving a GPU out (measured: 15 % against 170 %, and 27 % against 191 %, mean error)."""
    pts, sheets = real
    three = summarize(protocol(pts, sheets, BY_NAME["three_term"]))
    flops = summarize(protocol(pts, sheets, BY_NAME["flops"]))
    assert three.mae <= flops.mae
    assert three.p90 <= flops.p90
