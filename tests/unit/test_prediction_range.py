"""The range shown with a predicted time (src/prediction_range.py) and the runs it comes from."""
import csv
import sys
from pathlib import Path

import pytest

from src import prediction_range as pr
from src.performance_model import THROUGHPUT_THREE_TERM, predict, spec_from_profile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import prediction_range_study as study  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    with study.OUT.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _predict(precision="amp", strategy="single", gpu="RTX 3060 Ti", img=512, **kw):
    kw.setdefault("disk_type", "nvme")                           # with a slower one the disk is the limit
    model = spec_from_profile("vit_small", 21.8, 4.6 * (img / 224) ** 2, saved_gb_per_img=0.03 * (img / 224) ** 2)
    return predict(strategy, "vit_small", gpu, batch=32, precision=precision, model=model, dataset_size=7433, **kw)


def test_the_constants_are_those_of_the_runs(rows):
    found = study.setups(rows, THROUGHPUT_THREE_TERM)
    fit = pr.MIXED_PRECISION
    low, high = pr.quantile_range([s["ratio"] for s in found])
    assert (fit.low, fit.high) == (pytest.approx(low, abs=0.005), pytest.approx(high, abs=0.005))
    assert fit.setups == len(found)
    assert study.left_out(found, "dataset")[0] == pytest.approx(pr.NEW_DATASET_COVERAGE, abs=0.005)


def test_what_the_predictor_leaves_out_is_what_goes_furthest(rows):
    kept = [s["ratio"] for s in study.setups(rows, THROUGHPUT_THREE_TERM)]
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
    assert pr.time_range(_predict(), 7433).setups == pr.MIXED_PRECISION.setups
    assert pr.time_range(_predict(), 500) is None
    assert pr.time_range(_predict(), 7433, uncounted=True) is None


@pytest.mark.parametrize("other", [
    {"precision": "fp32"}, {"rc_measured": 300.0}, {"strategy": "pipeline", "n_gpus": 2}, {"gpu": "RTX 4090"},
    {"strategy": "ddp", "n_gpus": 2}, {"gpu": "Tesla T4", "strategy": "ddp", "n_gpus": 4},
    {"gpu": "Tesla T4", "strategy": "ddp", "n_gpus": 2, "zero1": True}, {"disk_type": "hdd"}])
def test_without_runs_like_it_there_is_no_range(other):
    p = _predict(**other)
    assert pr.time_range(p, 7433) is None
