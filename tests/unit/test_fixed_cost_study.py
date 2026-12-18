"""Fixed cost of a step per GPU (``d/B``) against a cost per operation or per CUDA kernel of each
model (docs/performance_model.md §8, "Coste fijo por kernel"), from the study's data files.
No GPU: everything is read from docs/research/datos/."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fixed_cost_study as study  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return study.read_features(), study.read_launches()


@pytest.mark.parametrize("gpu, d_loo, ops_loo, kernels_loo", [
    ("RTX 3060 Ti", 0.108, 0.095, 0.089),
    ("Tesla T4", 0.142, 0.137, 0.129),
    ("Tesla V100", 0.153, 0.153, 0.143),
])
def test_leaving_out_each_architecture(data, gpu, d_loo, ops_loo, kernels_loo):
    """The cost per CUDA kernel predicts an unseen architecture better on all three GPUs; the
    CPU count of operations only on two of them."""
    res = study.compare_gpu(study.read_points(study.CALIBRATION, gpu), *data)
    assert res["d/B"]["loo"] == pytest.approx(d_loo, abs=0.002)
    assert res["k·ops/B"]["loo"] == pytest.approx(ops_loo, abs=0.002)
    assert res["k·kernels/B"]["loo"] == pytest.approx(kernels_loo, abs=0.002)


def test_one_fixed_cost_reproduces_the_predictor_fit(data):
    """With S = 1 the fit is THROUGHPUT_FITS's own form: same 9.0 % in sample on the 3060 Ti."""
    res = study.compare_gpu(study.read_points(study.CALIBRATION, "RTX 3060 Ti"), *data)
    assert res["d/B"]["in"] == pytest.approx(0.090, abs=0.002)


def test_new_architectures_out_of_sample(data):
    """Five architectures the fit never saw, ten points on the 3060 Ti: mean error 20.9 % with
    one fixed cost, 15.8 % with the CPU operations and 10.7 % with the CUDA kernels."""
    rows = study.out_of_sample(study.read_points(study.CALIBRATION, "RTX 3060 Ti"),
                               study.read_points(study.OUT_OF_SAMPLE), *data)
    assert len(rows) == 10
    mean = {f: np.mean([abs(r[f] / r["measured"] - 1) for r in rows]) for f in ("d/B", "k·ops/B", "k·kernels/B")}
    assert mean["d/B"] == pytest.approx(0.209, abs=0.003)
    assert mean["k·ops/B"] == pytest.approx(0.158, abs=0.003)
    assert mean["k·kernels/B"] == pytest.approx(0.107, abs=0.003)


def test_cpu_operations_follow_the_cuda_kernels(data):
    feats, launches = data
    ops = {m: o for (m, _), (_, _, o) in feats.items()}
    x = np.array([ops[m] for m in launches], float)
    y = np.array(list(launches.values()), float)
    pred = np.polyval(np.polyfit(x, y, 1), x)
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert len(launches) == 19
    assert r2 == pytest.approx(0.905, abs=0.005)
