"""The range shown with a predicted time (src/prediction_range.py) and the runs it comes from."""
import csv
import sys
from pathlib import Path

import pytest

from src import prediction_range as pr
from src.performance_model import THROUGHPUT_THREE_TERM, predict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import prediction_range_study as study  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    with study.OUT.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _predict(precision="amp", strategy="single", **kw):
    return predict(strategy, "vit_small_patch16_224", "RTX 3060 Ti", batch=32, precision=precision, **kw)


def test_the_constants_are_those_of_the_runs(rows):
    found = study.setups(rows, THROUGHPUT_THREE_TERM)
    fit = pr.RANGES[THROUGHPUT_THREE_TERM]
    low, high = pr.quantile_range([s["ratio"] for s in found])
    assert (fit.low, fit.high) == (pytest.approx(low, abs=0.005), pytest.approx(high, abs=0.005))
    assert fit.setups == len(found)
    assert study.left_out(found, "dataset")[0] == pytest.approx(pr.NEW_DATASET_COVERAGE, abs=0.005)


def test_only_the_runs_with_grad_monitor_are_left_out(rows):
    ratio = {int(k): [float(r["measured_s"]) / float(r["predicted_s"]) for r in rows if r["grad_monitor"] == k]
             for k in "01"}
    assert min(ratio[1]) > 2.3
    assert max(ratio[0]) < 2.3


def test_the_range_of_a_few_ratios_is_their_extremes_and_of_many_the_central_share():
    assert pr.quantile_range([1.0, 2.0, 3.0]) == (1.0, 3.0)
    low, high = pr.quantile_range(list(range(1, 100)))
    assert (low, high) == (10, 90)
    with pytest.raises(ValueError):
        pr.quantile_range([1.0])


def test_there_is_a_range_only_where_the_runs_back_it():
    assert pr.time_range(_predict()).setups == 77
    assert pr.time_range(_predict("fp32")) is None
    assert pr.time_range(_predict(rc_measured=300.0)) is None
    assert pr.time_range(_predict(strategy="pipeline", n_gpus=2)) is None
