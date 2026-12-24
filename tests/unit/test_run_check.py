"""Un run frente a su predicción y a un benchmark de la misma configuración (src/runs/run_check.py):
el benchmark solo vale si es la misma red, GPU, resolución, batch y precisión, y cada cifra sale de
lo que dicen el informe y el run, sin rellenar huecos."""
from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from src.runs.run_check import (
    Measured, RunMeasures, check_rows, counts_every_gpu, match_benchmark, report_img_size,
    run_measures, typical,
)
from src.runs.run_estimate import RunEstimate, RunEstimateInputs
from src.runs.run_prediction import machine_gpu

RUN = RunEstimateInputs(
    model="vit_base_patch16_224.augreg2_in21k_ft_in1k", dataset="panda", strategy="single",
    precision="amp", img_size=224, in_chans=3, num_classes=6, n_train=6000, n_val=1000,
    batch_per_gpu=32, n_gpus=1, gpu="NVIDIA GeForce RTX 3060 Ti")


def _report(rid="benchmark_01122026_100000", model="vit_base_patch16_224", ips=200.0, batch=32, oom="no", **meta):
    base = {"report_id": rid, "model_name": model, "hardware_name": "NVIDIA GeForce RTX 3060 Ti",
            "precision": "amp", "img_size": 224}
    table = pd.DataFrame([{"batch_size": batch, "trace_mode": "off", "imgs_per_s_train": ips,
                           "imgs_per_s_eval": 500.0, "peak_vram_gb": 4.0, "avg_power_w": 180.0, "oom": oom}])
    return "local", model, {**base, **meta}, table


def test_the_benchmark_of_the_same_setup_gives_the_epoch():
    got, why = match_benchmark([_report()], RUN)
    assert why == "" and got.report == "benchmark_01122026_100000"
    assert got.train_s == pytest.approx(30.0) and got.eval_s == pytest.approx(2.0)
    assert got.epoch_s == pytest.approx(32.0) and got.vram_gb == pytest.approx(4.0)
    assert 180 * 30 / 3600 < got.energy_wh <= 180 * 32 / 3600


@pytest.mark.parametrize("report, word", [
    (_report(model="resnet50"), "Nobody"),
    (_report(hardware_name="Tesla T4"), "not on a"),
    (_report(img_size=512), "224 px"),
    (_report(precision="fp32"), "not in amp"),
    (_report(batch=64), "batch of 32"),
    (_report(oom="yes"), "batch of 32"),
])
def test_another_setup_is_not_taken_for_it_and_says_what_differs(report, word):
    got, why = match_benchmark([report], RUN)
    assert got is None and word in why


def test_the_memory_options_have_to_be_the_same():
    plain, saving = _report(), _report("benchmark_02122026_100000", grad_checkpointing=1, grad_accum_steps=1)
    assert match_benchmark([plain, saving], RUN)[0].report == plain[2]["report_id"]
    run = dataclasses.replace(RUN, grad_checkpointing=True)
    assert match_benchmark([plain, saving], run)[0].report == saving[2]["report_id"]
    got, why = match_benchmark([plain], run)
    assert got is None and "gradient checkpointing on" in why
    assert match_benchmark([plain], dataclasses.replace(RUN, grad_accum_steps=4))[0] is None


def test_the_latest_report_wins_by_date_not_by_text():
    old, new = _report("benchmark_30112026_100000", ips=100.0), _report("benchmark_02122026_100000")
    assert match_benchmark([new, old], RUN)[0].report == "benchmark_02122026_100000"


def test_a_report_in_fp32_is_converted_with_its_own_speedup_and_says_so():
    report = _report(ips=100.0, precision="fp32",
                     precision_cmp={"tc_precision": "amp", "speedup": 2.0, "tc_vram_gb": 3.0, "batch_size": 32.0})
    got, _ = match_benchmark([report], RUN)
    assert got.img_s == pytest.approx(200.0) and got.vram_gb == pytest.approx(3.0)
    assert len(got.notes) == 1
    # Measured in the run's own precision, even if older, is better than converted.
    direct = _report("benchmark_01012026_100000", ips=150.0)
    assert match_benchmark([report, direct], RUN)[0].img_s == pytest.approx(150.0)


def test_ddp_spreads_the_time_but_not_the_energy():
    run = dataclasses.replace(RUN, strategy="ddp", n_gpus=2)
    assert match_benchmark([_report()], run)[0] is None
    report = _report(ddp_scenarios=[{"n_gpus": "2", "speedup": "1.5"}])
    one, two = match_benchmark([report], RUN)[0], match_benchmark([report], run)[0]
    assert two.epoch_s == pytest.approx(one.epoch_s / 1.5)
    assert two.energy_wh == pytest.approx(one.energy_wh) and two.img_s == pytest.approx(one.img_s)


def test_a_split_model_has_no_benchmark():
    got, why = match_benchmark([_report()], dataclasses.replace(RUN, strategy="pipeline", n_gpus=2))
    assert got is None and "pipeline" in why


def test_the_size_of_an_old_report_comes_from_its_operations():
    assert report_img_size({"model_name": "resnet50", "flops_mflops": 4087.2}) == 224
    assert report_img_size({"model_name": "resnet50", "flops_mflops": 21353.3}) == 512
    assert report_img_size({"model_name": "resnet50", "flops_mflops": 1.0}) is None
    assert report_img_size({"model_name": "resnet50", "flops_mflops": 4087.2, "img_size": 384}) == 384


def test_the_typical_epoch_leaves_the_first_one_out():
    assert typical([100.0, 10.0, 12.0]) == pytest.approx(11.0)
    assert typical([100.0]) == pytest.approx(100.0)
    assert typical([]) is None and typical([None, None]) is None


def test_the_run_gives_what_it_measured_and_nothing_else():
    frame = pd.DataFrame({"epoch": [1, 2, 3], "epoch_time": [50.0, 30.0, 32.0]})
    ends = [{"train": {"time": t, "samples_per_s": s, "gpu_peak_alloc_mb": 4000.0}}
            for t, s in ((45.0, 90.0), (27.0, 200.0), (29.0, 210.0))]
    m = run_measures(frame, ends, None)
    assert m.epoch_s == pytest.approx(31.0) and m.train_s == pytest.approx(28.0)
    assert m.eval_s == pytest.approx(3.0) and m.img_s == pytest.approx(205.0)
    assert m.vram_gb == pytest.approx(4000 * 2 ** 20 / 1e9)
    assert m.energy_wh is None and m.f1 is None


def test_a_row_needs_the_measure_and_someone_to_compare_it_with():
    est = RunEstimate(predicted_s=33.0, train_s=30.0, eval_s=3.0)
    bench = Measured("b", 24.0, 3.0, None, None, 4.0)
    rows = {r.key: r for r in check_rows(est, bench, RunMeasures(epoch_s=30.0, img_s=200.0, vram_gb=5.0))}
    assert set(rows) == {"epoch", "vram"}
    assert rows["epoch"].predicted_error == pytest.approx(10.0)
    assert rows["epoch"].benchmark_error == pytest.approx(-10.0)
    assert rows["vram"].predicted is None and rows["vram"].predicted_error is None


def test_the_energy_of_old_runs_on_several_gpus_is_partial():
    assert not counts_every_gpu("10062026_190526", 2)
    assert counts_every_gpu("24062026_195359", 2) and counts_every_gpu("10062026_173904", 1)
    assert not counts_every_gpu("20260520_204832", 2)


def test_the_gpu_of_a_run_is_not_taken_from_another_machine():
    v100 = ("verode", *_report(hardware_name="Tesla V100-PCIE-32GB")[1:])
    model = "vit_base_patch16_224"
    assert machine_gpu([v100], "local", model) is None
    assert machine_gpu([v100, _report()], "local", model)[0] == "NVIDIA GeForce RTX 3060 Ti"
    assert machine_gpu([_report(), _report(hardware_name="CPU")], "local", model) is None
