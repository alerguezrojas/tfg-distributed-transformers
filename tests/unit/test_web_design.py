"""Compare tables and the state of a run."""
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.views import compare_tables as ct
from src.runs.run_meta import F1
from src.runs.run_status import run_state
from src.runs.seed_agg import Series

ROOT = Path(__file__).resolve().parents[2]


def test_hide_identical_columns_keeps_run_and_what_differs():
    df = pd.DataFrame({"Run": ["a", "b"], "Model": ["vit", "vit"], "LR": ["1e-4", "1e-3"]})
    assert list(ct.hide_identical_columns(df).columns) == ["Run", "LR"]
    assert list(ct.hide_identical_columns(df.iloc[:1]).columns) == ["Run", "Model", "LR"]
    same = df.assign(LR="1e-4")
    assert list(ct.hide_identical_columns(same).columns) == ["Run"]


def _series(label, f1, auc):
    run = SimpleNamespace(timestamp=label)
    df = pd.DataFrame({"epoch": [1, 2], "val_f1": f1, "val_auc": auc})
    return Series(label, [run], [df])


def test_metric_matrix_and_best():
    s = [_series("a", [0.5, 0.6], [0.7, 0.8]), _series("b", [0.4, 0.7], [0.9, 0.85])]
    m = ct.metric_matrix(s, F1)
    assert list(m.index) == ["F1", "AUC"]
    assert m.loc["F1", "a"] == pytest.approx(0.6)
    assert m.loc["F1", "b"] == pytest.approx(0.7)
    assert ct.best_per_row(m) == {"F1": "b", "AUC": "b"}
    assert ct.leading_number("0.721 ± 0.011") == 0.721


def test_run_state_from_events_and_log(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("x")
    old = time.time() - 3600
    os.utime(log, (old, old))
    assert run_state(SimpleNamespace(events_path=None, log_path=log)) == "completed"
    assert run_state(SimpleNamespace(events_path=None, log_path=log), now=old + 5) == "running"
    ev = tmp_path / "events.jsonl"
    ev.write_text('{"type": "run_end", "status": "failed", "v": 1}\n')
    assert run_state(SimpleNamespace(events_path=ev, log_path=log)) == "failed"
    ev.write_text('{"type": "heartbeat", "v": 1}\n')
    os.utime(ev, (old, old))
    assert run_state(SimpleNamespace(events_path=ev, log_path=log)) == "stalled"
