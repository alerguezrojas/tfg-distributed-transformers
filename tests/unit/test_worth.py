"""Qué run compensa: lo que llegó cada uno frente a lo que tardó (src/analysis/worth.py) y lo que da la página del dataset."""
from types import SimpleNamespace

import pytest

from src.analysis import worth

pytest.importorskip("fastapi")

from src.api.datasets import _worth  # noqa: E402

SECONDS = [600, 90, 900, 6000, 600]
VALUES = [0.84, 0.70, 0.80, 0.855, 0.83]


def test_the_frontier_leaves_out_what_another_equals_in_the_same_time_or_less():
    assert worth.frontier(SECONDS, VALUES) == [1, 0, 3]
    assert worth.frontier([10, 20, 30], [0.5, 0.5, 0.4]) == [0]          # the same for more time is not worth it
    assert worth.frontier([], []) == []


def test_the_quickest_that_is_nearly_as_good():
    assert worth.enough(SECONDS, VALUES) == 0
    assert worth.enough(SECONDS, VALUES, near=0.01) is None              # only the best one itself
    assert worth.enough([80, 100], [0.84, 0.85]) is None                 # it hardly saves any time
    assert worth.enough([75, 100], [0.84, 0.85]) == 0
    assert worth.enough([], []) is None


def test_nearly_as_good_is_less_in_auc():
    assert worth.near_of("AUC") < worth.near_of("QWK") == worth.near_of(None) == worth.NEAR


def _row(i, env="local", seconds=60.0, value=0.5, state="completed"):
    return SimpleNamespace(id=f"r{i}", title=f"t{i}", model="m", env=env, duration_s=seconds, best_val=value, state=state, started_at=f"2026-12-0{i}")


def test_each_machine_by_itself_and_only_the_runs_that_ended():
    rows = [_row(1, seconds=6000, value=0.855), _row(2, seconds=600, value=0.84), _row(3, seconds=90, value=0.7, state="early_stopped"),
            _row(4, seconds=5, value=0.99, state="interrupted"), _row(5, seconds=None, value=0.99), _row(6, value=None),
            _row(7, env="verode", seconds=1, value=0.99), _row(8, env="verode", seconds=2, value=0.98)]
    machines = _worth(rows, 0.02)
    assert [m.env for m in machines] == ["local"]                        # two runs of the other one are not enough
    m = machines[0]
    assert [r.run_id for r in m.runs] == ["r3", "r2", "r1"] and all(r.edge for r in m.runs)
    assert (m.best, m.enough) == ("r1", "r2")
    assert _worth(rows, 0.001)[0].enough is None
    rows += [_row(9, env="verode", value=0.5)] + [_row(i, env="kaggle") for i in range(4)]
    assert [m.env for m in _worth(rows, 0.02)] == ["kaggle", "local", "verode"]       # the one with most runs first
