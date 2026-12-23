"""El recomendador (src/recommend.py): la regla que dice aplicar, sobre las predicciones de ``predict``."""
from __future__ import annotations

import csv
import dataclasses
from collections import defaultdict
from pathlib import Path

import pytest

from src.performance_model import GPU_TABLE, MODEL_TABLE
from src.recommend import (
    BLIND, FASTEST, MAX_BATCH, MIN_BATCH, ONLY_SMALL, SATURATED, TOLERANCE, epochs_in, recommend,
)

TI, T4, P100 = GPU_TABLE["RTX 3060 Ti"], GPU_TABLE["Tesla T4"], GPU_TABLE["P100"]
SMALL = MODEL_TABLE["vit_small_patch16_224"]
MEASURED = Path(__file__).parents[2] / "docs/research/datos/throughput_arquitecturas_amp.csv"


def _epoch(option) -> float:
    return option.prediction.time_per_epoch_total_s


def test_the_smallest_batch_within_the_tolerance_of_the_fastest():
    r = recommend(SMALL, TI, 1, train=7433, val=1593, disk="ram")
    usual = [o for o in r.options if o.batch_per_gpu >= MIN_BATCH]
    limit = min(_epoch(o) for o in usual) * (1 + TOLERANCE)
    assert _epoch(r.chosen) <= limit
    assert all(_epoch(o) > limit for o in usual if o.batch_per_gpu < r.chosen.batch_per_gpu)


def test_it_only_says_that_a_larger_batch_gains_nothing_when_it_compared_one():
    at = lambda disk: recommend(SMALL, TI, 1, train=7433, val=1593, disk=disk)  # noqa: E731
    disk, memory = at("ssd"), at("ram")
    assert disk.reason == SATURATED and disk.chosen is not disk.options[-1]
    assert memory.reason == FASTEST and memory.chosen is memory.options[-1]


def test_a_job_bound_by_the_disk_needs_neither_a_large_batch_nor_a_second_gpu():
    r = recommend(SMALL, T4, 2, train=7433, val=1593, disk="hdd")
    assert (r.strategy, r.n_gpus, r.single_as_fast) == ("single", 1, True)
    assert r.chosen.batch_per_gpu == MIN_BATCH and r.chosen.prediction.bottleneck == "io"


def test_two_gpus_share_the_data_when_that_is_faster():
    r = recommend(MODEL_TABLE["vit_base_patch16_224"], T4, 2, train=7433, val=1593, disk="ram")
    assert (r.strategy, r.n_gpus, r.single_as_fast) == ("ddp", 2, False)
    # The batch of the options is the one per GPU: the prediction is for that one.
    assert all(o.prediction.batch_per_gpu == o.batch_per_gpu for o in r.options)


def test_a_gpu_without_tensor_cores_trains_in_fp32_with_the_largest_batch_that_fits():
    r = recommend(SMALL, P100, 1, train=7433, disk="ram")
    assert (r.precision, r.reason) == ("fp32", BLIND)
    assert r.chosen.batch_per_gpu == MAX_BATCH == r.options[-1].batch_per_gpu


def test_a_small_batch_only_when_the_usual_ones_do_not_fit():
    r = recommend(MODEL_TABLE["vit_large_patch16_224"], TI, 1, train=7433)
    assert r.reason == ONLY_SMALL and r.chosen is r.options[-1]
    assert r.chosen.batch_per_gpu < MIN_BATCH


def test_a_network_too_big_for_one_gpu_is_split_or_has_no_answer():
    # 15 GB of weights, gradients and Adam: more than a T4 has, less than two do.
    big = dataclasses.replace(MODEL_TABLE["vit_large_patch16_224"], name="big", params_m=1000.0)
    assert recommend(big, T4, 1, train=7433) is None
    r = recommend(big, T4, 2, train=7433)
    assert (r.strategy, r.n_gpus) == ("pipeline", 2) and r.chosen.prediction.fits_in_memory
    assert recommend(dataclasses.replace(big, params_m=9000.0), T4, 2, train=7433) is None


def test_a_small_dataset_keeps_enough_steps_per_epoch():
    r = recommend(SMALL, TI, 1, train=546, val=78, disk="ram")
    assert [o.batch_per_gpu for o in r.options] == [1, 2, 4, 8, 16]


def test_the_batch_is_among_the_fastest_measured():
    """In-sample (the predictor was fitted on these sweeps): the batch it chooses reached at least
    90 % of the best throughput measured for that network and GPU."""
    sweeps = defaultdict(dict)
    with MEASURED.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sweeps[row["gpu"], row["model"], row["img_size"]][int(row["batch"])] = float(row["train_ips"])
    checked = 0
    for (gpu, model, size), ips in sweeps.items():
        if len(ips) < 4 or size != "224" or model not in MODEL_TABLE:
            continue
        r = recommend(MODEL_TABLE[model], GPU_TABLE[gpu], 1, train=100_000, disk="ram")
        assert ips[r.chosen.batch_per_gpu] >= 0.9 * max(ips.values()), (gpu, model)
        checked += 1
    assert checked >= 3


@pytest.mark.parametrize(("error", "epochs"), [(None, 60), (0, 60), (20, 50)])
def test_epochs_in_the_time(error, epochs):
    assert epochs_in(1, 60, error) == epochs
