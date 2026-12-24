"""The range shown with a predicted time (src/prediction_range.py) and the runs it comes from."""
import csv
import sys
from pathlib import Path

import pytest

from src import prediction_range as pr
from src.performance_model import predict, spec_from_profile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import prediction_range_study as study  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    with study.OUT.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _predict(precision="amp", strategy="single", gpu="RTX 3060 Ti", img=512, name="vit_small", **kw):
    kw.setdefault("batch", 32)
    kw.setdefault("disk_type", "nvme")                           # with a slower one the disk is the limit
    model = spec_from_profile(name, 21.8, 4.6 * (img / 224) ** 2, saved_gb_per_img=0.03 * (img / 224) ** 2)
    return predict(strategy, name, gpu, precision=precision, model=model, dataset_size=7433, **kw)


@pytest.mark.parametrize("precision", list(pr.RANGES))
def test_the_constants_are_those_of_the_runs(rows, precision):
    found = study.setups(rows, precision)
    fit = pr.RANGES[precision]
    low, high = pr.quantile_range([s["ratio"] for s in found])
    assert (fit.low, fit.high) == (pytest.approx(low, abs=0.005), pytest.approx(high, abs=0.005))
    assert fit.setups == len(found)
    assert study.left_out(found, "dataset")[0] == pytest.approx(fit.new_dataset, abs=0.005)


@pytest.mark.parametrize("precision", list(pr.RANGES))
def test_the_error_that_launch_shows_is_the_one_of_the_runs(rows, precision):
    from src.views.launch_form import _ERR_THREE_TERM
    found = study.setups(rows, precision)
    for gpu in {s["gpu"] for s in found}:
        assert _ERR_THREE_TERM[precision][gpu] == pytest.approx(100 * study.mean_error(found, gpu), abs=0.5)


def test_convnext_in_full_precision_is_slower_than_predicted_and_has_no_range(rows):
    slow = [study.ratio(r) for r in rows if r["precision"] == "fp32" and r["model"].startswith("convnext")]
    assert len(slow) == 4
    assert min(slow) >= 1.5
    assert max(slow) <= 2.9                 # what the note of the prediction says
    p = _predict("fp32", name="convnext_tiny", disk_type="ram")
    assert any("ConvNeXt" in n for n in p.notes)
    assert pr.time_range(p, 7433) is None
    amp = _predict("amp", name="convnext_tiny", disk_type="ram")
    assert not any("ConvNeXt" in n for n in amp.notes)
    assert pr.time_range(amp, 7433) == pr.MIXED_PRECISION


def test_what_the_predictor_leaves_out_is_what_goes_furthest(rows):
    kept = [s["ratio"] for s in study.setups(rows, "amp")]
    slow = [study.ratio(r) for r in rows if r["uncounted"] in (study.DEEP, study.COLOR) and r["precision"] == "amp"]
    assert max(kept) < 1.6
    assert min(slow) > 2


def test_the_range_of_a_few_ratios_is_their_extremes_and_of_many_the_central_share():
    assert pr.quantile_range([1.0, 2.0, 3.0]) == (1.0, 3.0)
    low, high = pr.quantile_range(list(range(1, 100)))
    assert (low, high) == (10, 90)
    with pytest.raises(ValueError):
        pr.quantile_range([1.0])


def test_there_is_a_range_only_where_the_runs_back_it():
    assert pr.time_range(_predict(), 7433) == pr.MIXED_PRECISION
    assert pr.time_range(_predict("fp32"), 7433) == pr.FULL_PRECISION
    assert pr.time_range(_predict(), 500) is None
    assert pr.time_range(_predict(batch=4), 7433) is None        # no run has fewer than 8 images per step
    assert pr.time_range(_predict(), 7433, uncounted=True) is None


@pytest.mark.parametrize("other", [
    {"precision": "bf16"}, {"precision": "fp32", "gpu": "Tesla V100"}, {"rc_measured": 300.0}, {"strategy": "pipeline", "n_gpus": 2}, {"gpu": "RTX 4090"},
    {"strategy": "ddp", "n_gpus": 2}, {"gpu": "Tesla T4", "strategy": "ddp", "n_gpus": 4},
    {"gpu": "Tesla T4", "strategy": "ddp", "n_gpus": 2, "zero1": True}, {"name": "matvit_tiny_patch16_224"}])
def test_without_runs_like_it_there_is_no_range(other):
    p = _predict(disk_type="ram", **other)
    assert p.bottleneck != "io"                                  # so it is not the disk that leaves it out
    assert pr.time_range(p, 7433) is None


def test_the_disk_as_the_limit_leaves_the_range_out():
    p = _predict(disk_type="hdd")
    assert p.bottleneck == "io"
    assert pr.time_range(p, 7433) is None


@pytest.mark.parametrize("like", [{"gpu": "Tesla T4", "strategy": "ddp", "n_gpus": 2}, {"gpu": "Tesla V100"},
                                  {"name": "matvit_small_patch16_224.ffn12"}])
def test_the_other_setups_of_the_runs_have_it_too(like):
    assert pr.time_range(_predict(disk_type="ram", **like), 7433) == pr.MIXED_PRECISION


def test_every_nested_network_is_left_out_and_its_widths_are_different_networks():
    from src.models.elastic import ELASTIC_NAMES
    assert set(pr.JOINT_MODELS) == set(ELASTIC_NAMES)
    assert study.network("matvit_small_patch16_224.ffn12") == "matvit_small_patch16_224.ffn12"
    assert study.network("vit_base_patch16_224.augreg2_in21k_ft_in1k") == "vit_base_patch16_224"
