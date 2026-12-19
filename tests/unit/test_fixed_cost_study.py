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


@pytest.mark.parametrize("gpu", study.GPUS)
def test_one_fixed_cost_reproduces_the_predictor_fit(data, gpu):
    """With S = 1 the fit gives THROUGHPUT_FITS's own coefficients: the features of
    rasgos_arquitecturas.csv are the ones the production fit used."""
    from src.performance_model import THROUGHPUT_FITS
    a, b, d = study.compare_gpu(study.read_points(study.CALIBRATION, gpu), *data)["d/B"]["fit"]
    fit = THROUGHPUT_FITS[gpu]
    assert (a, b, d) == pytest.approx((fit.a_s_per_gflop, fit.b_s_per_gb, fit.d_s_per_step), rel=0.01)


def test_new_architectures_out_of_sample(data):
    """Five architectures the fit never saw, ten points on the 3060 Ti: mean error 20.9 % with
    one fixed cost, 15.8 % with the CPU operations and 10.7 % with the CUDA kernels."""
    chosen = [p for p in study.split_sets(study.read_points(study.OUT_OF_SAMPLE))["elección"]
              if "19122026" not in p["source"]]         # the points of 18/12, before batch 64
    rows = study.out_of_sample(study.read_points(study.CALIBRATION, "RTX 3060 Ti"), chosen, *data)
    assert len(rows) == 10
    mean = {f: np.mean([abs(r[f] / r["measured"] - 1) for r in rows]) for f in ("d/B", "k·ops/B", "k·kernels/B")}
    assert mean["d/B"] == pytest.approx(0.209, abs=0.003)
    assert mean["k·ops/B"] == pytest.approx(0.158, abs=0.003)
    assert mean["k·kernels/B"] == pytest.approx(0.107, abs=0.003)


def test_cpu_operations_follow_the_cuda_kernels():
    """Both counts at the same size (the one the kernels were measured at)."""
    import csv
    with study.CUDA_LAUNCHES.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] not in study.VALIDATION]
    x = np.array([float(r["ops"]) for r in rows])
    y = np.array([float(r["launches"]) for r in rows])
    pred = np.polyval(np.polyfit(x, y, 1), x)
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert len(rows) == 19
    assert r2 == pytest.approx(0.905, abs=0.005)


def test_validation_architectures_on_the_3060_ti(data):
    """Seven architectures fixed before measuring them (19/12/2026), batches 32 and 64: the cost per
    kernel still predicts better, though less with the larger batch."""
    feats, launches = data
    points = study.split_sets(study.read_points(study.OUT_OF_SAMPLE))["validación"]
    rows = study.out_of_sample(study.read_points(study.CALIBRATION, "RTX 3060 Ti"), points, feats, launches)
    assert len(rows) == 14
    assert {r["model"] for r in rows} == set(study.VALIDATION)
    mean = study.mean_errors(rows, ["d/B", "k·ops/B", "k·kernels/B"])
    assert mean["d/B"] == pytest.approx(0.266, abs=0.003)
    assert mean["k·ops/B"] == pytest.approx(0.217, abs=0.003)
    assert mean["k·kernels/B"] == pytest.approx(0.166, abs=0.003)
    big = study.mean_errors([r for r in rows if r["batch"] == 64], ["d/B", "k·kernels/B"])
    assert big["k·kernels/B"] < big["d/B"]
    assert big["k·kernels/B"] > mean["k·kernels/B"]


def test_validation_set_was_not_used_to_choose_the_form():
    assert not set(study.VALIDATION) & study.FORM_SELECTION
    assert {(m, study.VALIDATION_SIZE) for m in study.VALIDATION} <= study.feature_keys()


@pytest.mark.parametrize("device, gpu", [
    ("NVIDIA GeForce RTX 3060 Ti", "RTX 3060 Ti"),
    ("Tesla V100-PCIE-32GB", "Tesla V100"),
    ("Tesla T4", "Tesla T4"),
])
def test_device_names_map_to_the_study_gpus(device, gpu):
    assert study.gpu_name(device) == gpu
    assert study.launches_path(gpu).name.startswith("lanzamientos_cuda_")


def test_a_gpu_without_calibration_is_refused():
    with pytest.raises(ValueError):
        study.gpu_name("NVIDIA A100-SXM4-40GB")


def test_a_gpu_without_its_own_counts_uses_the_reference_ones():
    launches, source = study.launches_for("Tesla T4")
    assert source == study.REFERENCE_GPU
    assert launches == study.read_launches()


def test_benchmark_csv_keeps_untraced_points_without_oom(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "LOGS", tmp_path)
    path = tmp_path / "benchmark_19122026_000000.csv"
    path.write_bytes((                                   # CRLF, as the benchmark writes it
        "#meta,model_name,hardware_name\r\n"
        "#meta,densenet121,Tesla V100-PCIE-32GB\r\n"
        "#precision,mode\r\n#precision,amp\r\n"
        "batch_size,trace_mode,imgs_per_s_train,oom\r\n"
        "32,off,390.1,no\r\n64,simple,500.0,no\r\n128,off,0,yes\r\n").encode())
    model, device, rows = study.read_benchmark(path)
    assert (model, device) == ("densenet121", "Tesla V100-PCIE-32GB")
    assert [(r["batch_size"], r["imgs_per_s_train"]) for r in rows] == [("32", "390.1")]


def test_validation_architectures_on_the_v100():
    """Same seven architectures on the V100 (batches 32, 64 and 128), kernels counted there: a
    smaller gain than on the 3060 Ti, almost gone with batch 128."""
    launches, source = study.launches_for("Tesla V100")
    assert source == "Tesla V100"
    points = study.split_sets(study.read_points(study.out_of_sample_path("Tesla V100")))["validación"]
    rows = study.out_of_sample(study.read_points(study.CALIBRATION, "Tesla V100"), points,
                               study.read_features(), launches)
    assert len(rows) == 21
    mean = study.mean_errors(rows, ["d/B", "k·kernels/B"])
    assert mean["d/B"] == pytest.approx(0.218, abs=0.003)
    assert mean["k·kernels/B"] == pytest.approx(0.181, abs=0.003)
    big = study.mean_errors([r for r in rows if r["batch"] == 128], ["d/B", "k·kernels/B"])
    assert big["d/B"] - big["k·kernels/B"] < 0.02


def test_counting_the_kernels_on_the_v100_itself_does_not_help():
    """Leaving out each architecture, the V100's own counts do no better than one fixed cost."""
    cal, feats = study.read_points(study.CALIBRATION, "Tesla V100"), study.read_features()
    own = study.compare_gpu(cal, feats, study.read_launches(study.launches_path("Tesla V100")))
    assert own["k·kernels/B"]["loo"] == pytest.approx(0.155, abs=0.002)
    assert own["k·kernels/B"]["loo"] >= own["d/B"]["loo"]


def test_collect_replaces_a_point_measured_again_whatever_its_tag(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "DATA", tmp_path)
    monkeypatch.setattr(study, "LOGS", tmp_path)
    out = study.out_of_sample_path("Tesla V100")
    out.write_text("gpu,model,img_size,batch,train_ips,source\n"
                   "Tesla V100,xcit_small_12_p16_224.fb_in1k,224,32,100.0,old.csv\n")
    bench = tmp_path / "benchmark_19122026_000001.csv"
    bench.write_text("#meta,model_name,hardware_name\n#meta,xcit_small_12_p16_224,Tesla V100-PCIE-32GB\n"
                     "batch_size,trace_mode,imgs_per_s_train,oom\n32,off,120.0,no\n64,off,130.0,no\n")
    study.collect([bench])
    points = study.read_points(out)
    assert [(p["batch"], p["train_ips"]) for p in points] == [("32", "120.0"), ("64", "130.0")]


@pytest.mark.parametrize("path", ["/etc/passwd", "logs/../pyproject.toml", "logs/local/notas.csv"])
def test_collect_only_reads_benchmark_csvs_under_logs(path):
    with pytest.raises(ValueError):
        study.benchmark_path(ROOT / path)


@pytest.mark.parametrize("gpu, drift, controls", [("RTX 3060 Ti", -0.057, 15), ("Tesla V100", -0.003, 18)])
def test_drift_of_the_19_12_session(gpu, drift, controls):
    """Calibration architectures measured again on 19/12/2026: the 3060 Ti ran 5.7 % slower than
    when it was calibrated (23/11), the V100 as fast."""
    ratio, n = study.session_drift(gpu)["19122026"]
    assert n == controls
    assert ratio - 1 == pytest.approx(drift, abs=0.002)


def test_without_the_drift_the_kernels_still_win_on_the_3060_ti(data):
    feats, launches = data
    points = study.split_sets(study.read_points(study.OUT_OF_SAMPLE))["validación"]
    fixed = study.without_drift(points, study.session_drift("RTX 3060 Ti"))
    rows = study.out_of_sample(study.read_points(study.CALIBRATION, "RTX 3060 Ti"), fixed, feats, launches)
    mean = study.mean_errors(rows, ["d/B", "k·kernels/B"])
    assert mean["d/B"] == pytest.approx(0.209, abs=0.003)
    assert mean["k·kernels/B"] == pytest.approx(0.124, abs=0.003)


def test_points_without_a_dated_source_keep_their_value():
    point = {"source": "docs/research/datos/throughput_xcit_3060ti.csv", "train_ips": "50.0"}
    assert study.session_of(point) == "?"
    assert study.without_drift([point], {"19122026": (0.9, 5)})[0]["train_ips"] == "50.0"


def test_collect_keeps_the_control_points_of_every_session(tmp_path, monkeypatch):
    """A calibration point measured again in a later session is added, not replaced: each session
    keeps its own drift."""
    monkeypatch.setattr(study, "DATA", tmp_path)
    monkeypatch.setattr(study, "LOGS", tmp_path)
    head = ("#meta,model_name,hardware_name\n#meta,resnet50,Tesla V100-PCIE-32GB\n"
            "batch_size,trace_mode,imgs_per_s_train,oom\n")
    for day, ips in (("19122026", "600.0"), ("20122026", "630.0")):
        (tmp_path / f"benchmark_{day}_000000.csv").write_text(head + f"32,off,{ips},no\n")
    study.collect([tmp_path / "benchmark_19122026_000000.csv"])
    study.collect([tmp_path / "benchmark_20122026_000000.csv"])
    drift = study.session_drift("Tesla V100")
    assert set(drift) == {"19122026", "20122026"}
    calibrated = next(float(p["train_ips"]) for p in study.read_points(study.CALIBRATION, "Tesla V100")
                      if p["model"] == "resnet50" and p["img_size"] == "224" and p["batch"] == "32")
    assert drift["20122026"][0] == pytest.approx(630.0 / calibrated)
