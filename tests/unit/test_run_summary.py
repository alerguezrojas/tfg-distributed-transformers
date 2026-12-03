"""Summary of a run for the Runs table and the Run page (src/web/run_summary.py) and the rows of
the table (src/web/runs_table.py)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from src.analysis.verdict import RunSnapshot, State, verdict
from src.web.events_reader import RunState
from src.web.run_registry import RunInfo
from src.web.run_summary import RunSummary, energy_kwh, fold_events, held_out_metric, summarize
from src.web.runs_table import (
    comparison_line, dataset_title, duration_text, run_title, summary_text, table_rows,
)

NOW = 1_800_000_000.0
_OLD = NOW - 7200


def _run(tmp_path: Path, ts="17102026_100000", *, dataset="panda", log_age=_OLD, events=None,
         **kw) -> RunInfo:
    log = tmp_path / f"train_{ts}.log"
    log.write_text("x\n", encoding="utf-8")
    os.utime(log, (log_age, log_age))
    run = RunInfo(timestamp=ts, log_path=log, trace_mode="simple", dataset=dataset,
                  model="vit_tiny_patch16_224", **kw)
    if events is not None:
        run.events_path = events
    return run


def _frame(qwk=(0.5, 0.7, 0.6), **extra) -> pd.DataFrame:
    n = len(qwk)
    return pd.DataFrame({"epoch": list(range(1, n + 1)), "train_loss": [0.9] * n,
                         "val_loss": [1.0] * n, "val_qwk": list(qwk),
                         "epoch_time": [60.0] * n, **extra})


def _events(path: Path, *, epochs_done=2, planned=5, end: dict | None = None,
            mtime: float = NOW - 5) -> Path:
    lines = [{"type": "run_start", "time": NOW - 600, "dataset": "panda", "model": "vit_tiny",
              "select_metric": "qwk", "epochs": planned, "ordinal": True}]
    for e in range(1, epochs_done + 1):
        lines.append({"type": "epoch_start", "time": NOW - 500 + e, "epoch": e, "epochs": planned})
        lines.append({"type": "epoch_end", "time": NOW - 400 + e, "epoch": e, "epochs": planned,
                      "train": {"loss": 0.9}, "val": {"loss": 1.0, "qwk": 0.5 + 0.1 * e},
                      "epoch_time_s": 100.0})
    if end:
        lines.append({"type": "run_end", "time": NOW - 10, **end})
    path.write_text("".join(json.dumps({"v": 1, **ln}) + "\n" for ln in lines), encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


# ── summarize ───────────────────────────────────────────────────────────────────

def test_finished_run_with_only_its_epoch_table(tmp_path):
    run = _run(tmp_path)
    df = _frame(energy_train_j=[3.6e6, 3.6e6, 3.6e6], energy_eval_wh=[100.0, 100.0, 100.0])
    s = summarize(run, df, None, test=0.65, now=NOW)
    assert s.state == "completed" and s.verdict.state is State.FINISHED
    assert s.metric_name == "QWK" and s.best == pytest.approx(0.7) and s.best_epoch == 2
    assert s.test == pytest.approx(0.65) and s.duration_s == pytest.approx(180.0)
    assert s.energy_kwh == pytest.approx(3.3)          # 3 x 1 kWh of training + 3 x 0.1 of eval
    assert not s.running and s.eta is None and s.progress == pytest.approx(1.0)
    assert "test 0.650" in s.verdict.headline


def test_run_without_a_metric_column_falls_back_to_f1_and_drops_the_test(tmp_path):
    run = _run(tmp_path)                                      # PANDA: its metric is the QWK
    df = pd.DataFrame({"epoch": [1, 2], "val_f1": [0.3, 0.4], "epoch_time": [10.0, 10.0]})
    s = summarize(run, df, None, test=0.8, now=NOW)
    assert s.metric_name == "F1" and s.best == pytest.approx(0.4)
    assert s.test is None                                     # a QWK test is not an F1


def test_run_still_written_is_running_with_progress_and_eta(tmp_path):
    ev = _events(tmp_path / "events_17102026_100000.jsonl", epochs_done=2, planned=5)
    run = _run(tmp_path, log_age=NOW - 5, events=ev)
    s = summarize(run, _frame(), fold_events(ev), now=NOW)
    assert s.state == "running" and s.running
    assert (s.epochs_done, s.planned_epochs) == (2, 5) and s.progress == pytest.approx(0.4)
    assert s.eta is not None and s.eta.timestamp() == pytest.approx(NOW + 300, abs=2)
    assert s.best == pytest.approx(0.7) and s.best_epoch == 2


def test_run_with_events_and_run_end_failed(tmp_path):
    ev = _events(tmp_path / "events_17102026_100000.jsonl", epochs_done=1,
                 end={"status": "failed", "error": "CUDA out of memory", "total_time_s": 90.0})
    run = _run(tmp_path, events=ev)
    s = summarize(run, None, fold_events(ev), now=NOW)
    assert s.state == "failed" and s.verdict.state is State.FAILED
    assert "out of memory" in s.verdict.headline and s.duration_s == pytest.approx(90.0)


def test_events_file_without_a_write_for_minutes_is_stalled(tmp_path):
    ev = _events(tmp_path / "events_17102026_100000.jsonl", mtime=NOW - 3600)
    s = summarize(_run(tmp_path, events=ev), None, fold_events(ev), now=NOW)
    assert s.state == "stalled" and s.verdict.state is State.STALLED


def test_run_that_just_started_has_no_metric(tmp_path):
    ev = _events(tmp_path / "events_17102026_100000.jsonl", epochs_done=0)
    run = _run(tmp_path, log_age=NOW - 5, events=ev)
    s = summarize(run, None, fold_events(ev), now=NOW)
    assert s.verdict.state is State.STARTING and s.best is None and s.epochs_done == 0


# ── pieces ──────────────────────────────────────────────────────────────────────

def test_energy_kwh_needs_a_column():
    assert energy_kwh(None) is None
    assert energy_kwh(_frame()) is None
    assert energy_kwh(_frame(energy_eval_wh=[500.0, 500.0, 0.0])) == pytest.approx(1.0)


def test_held_out_metric_is_the_best_of_the_runs_csvs(tmp_path):
    run = _run(tmp_path)
    run.test_csv_paths = [Path("a.csv"), Path("b.csv"), Path("c.csv")]
    aggregates = {"a.csv": {"qwk": 0.6}, "b.csv": {"qwk": 0.7}, "c.csv": {"f1_t05": 0.9}}
    assert held_out_metric(run, lambda p: (None, aggregates[p.name])) == pytest.approx(0.7)
    run.test_csv_paths = []
    assert held_out_metric(run) is None


def test_fold_events_reads_the_whole_file(tmp_path):
    ev = _events(tmp_path / "events_17102026_100000.jsonl", epochs_done=3)
    state = fold_events(ev)
    assert isinstance(state, RunState) and state.epochs_done == 3 and state.planned_epochs == 5


# ── rows of the table ───────────────────────────────────────────────────────────

def test_duration_text():
    assert duration_text(None) == "-" and duration_text(45) == "45 s"
    assert duration_text(1920) == "32 min" and duration_text(3900) == "1 h 05 min"


def test_dataset_title_and_run_title(tmp_path):
    assert dataset_title("panda") == "PANDA" and dataset_title("medmnist_chest") == "medmnist_chest"
    run = _run(tmp_path, precision="amp")
    assert run_title(run) == "vit_tiny, AMP (17 Oct 10:00)"


def _summary(best, test=None, name="QWK", state="completed") -> RunSummary:
    return RunSummary(state=state, verdict=verdict(RunSnapshot(), NOW), metric_name=name,
                      best=best, test=test)


def test_table_rows_show_dashes_for_missing_values(tmp_path):
    runs = [_run(tmp_path, "17102026_100000"), _run(tmp_path, "17102026_110000")]
    sums = {runs[0].timestamp: _summary(0.8123, 0.79), runs[1].timestamp: _summary(None)}
    rows = table_rows(runs, sums)
    assert rows[0]["Best val"] == "0.812" and rows[0]["Test"] == "0.790"
    assert rows[0]["Status"] == "● Finished" and rows[0]["Metric"] == "QWK"
    assert rows[1]["Best val"] == "-" and rows[1]["Test"] == "-" and rows[1]["Duration"] == "-"


def test_summary_column_only_says_what_the_other_columns_do_not(tmp_path):
    run = _run(tmp_path)
    df = _frame()
    finished = summarize(run, df, None, now=NOW)
    assert summary_text(finished) == ""
    early = summarize(_run(tmp_path, "17102026_110000"), _frame((0.5, 0.7)), None, now=NOW)
    early_row = RunSummary(state="early_stopped", verdict=early.verdict.__class__(
        early.verdict.state, "ok", "Finished in 2 min (early stopped at epoch 7)."), metric_name="QWK")
    assert summary_text(early_row) == "Early stopped at epoch 7"
    ev = _events(tmp_path / "events_17102026_100000.jsonl", epochs_done=1,
                 end={"status": "failed", "error": "boom"})
    failed = summarize(_run(tmp_path, events=ev), None, fold_events(ev), now=NOW)
    assert summary_text(failed) == failed.verdict.headline


def test_comparison_with_the_best_run_of_the_dataset(tmp_path):
    runs = [_run(tmp_path, f"1710202{i}_100000") for i in range(4)]
    runs[3].dataset = "medmnist_chest"
    sums = {runs[0].timestamp: _summary(0.80), runs[1].timestamp: _summary(0.83),
            runs[2].timestamp: _summary(0.90, name="F1"),      # another metric: not comparable
            runs[3].timestamp: _summary(0.99)}                 # another dataset
    below = comparison_line(runs[0], sums[runs[0].timestamp], runs, sums)
    assert below.startswith("0.030 below the best of the 2 PANDA runs here (vit_tiny")
    best = comparison_line(runs[1], sums[runs[1].timestamp], runs, sums)
    assert best == "Best validation QWK among the 2 PANDA runs here (0.030 above the next)."
    assert comparison_line(runs[3], sums[runs[3].timestamp], runs, sums) is None   # no rival


def test_comparison_uses_the_test_value_when_the_run_has_one(tmp_path):
    runs = [_run(tmp_path, "17102026_100000"), _run(tmp_path, "17102026_110000")]
    sums = {runs[0].timestamp: _summary(0.9, test=0.80), runs[1].timestamp: _summary(0.7, test=0.85)}
    line = comparison_line(runs[0], sums[runs[0].timestamp], runs, sums)
    assert line.startswith("0.050 below the best of the 2 PANDA runs evaluated here (")
    assert comparison_line(runs[0], _summary(None), runs, sums) is None
    best = comparison_line(runs[1], sums[runs[1].timestamp], runs, sums)
    assert best == "Best test QWK among the 2 PANDA runs evaluated here (0.050 above the next)."


def test_comparison_says_tied_when_the_gap_is_below_the_decimals_shown(tmp_path):
    runs = [_run(tmp_path, "17102026_100000"), _run(tmp_path, "17102026_110000")]
    sums = {runs[0].timestamp: _summary(0.8301), runs[1].timestamp: _summary(0.8302)}
    line = comparison_line(runs[0], sums[runs[0].timestamp], runs, sums)
    assert line == "Tied for best validation QWK among the 2 PANDA runs here."
