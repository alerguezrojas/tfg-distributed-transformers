"""Adapters that build a :class:`~src.analysis.verdict.RunSnapshot` from what the web reads.

The verdict itself (``src/analysis/verdict.py``) is pure and knows no file format. Here the
events stream (:class:`~src.web.events_reader.RunState`) and the ``epoch_metrics_*.csv`` of
older runs are normalised. The main metric comes from ``src/web/run_meta.py``
(QWK in PANDA, AUC in MedMNIST, F1 otherwise), the same logic as the Live tab and the registry.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

from src.analysis.verdict import EpochPoint, RunSnapshot
from src.web.events_reader import RunState
from src.web.run_meta import F1, MetricInfo, RunMeta, metric_info

#: Key of ``epoch_end.val`` for the metrics whose name differs from the CSV column.
_EVENT_KEY = {"f1_optimal": "f1_at_optimal_threshold"}


def _float(value) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _event_key(metric: MetricInfo) -> str:
    return _EVENT_KEY.get(metric.key, metric.column.removeprefix("val_"))


def snapshot_from_state(state: RunState) -> RunSnapshot:
    """Snapshot of a run followed through its events stream."""
    start = state.run_start or {}
    metric = metric_info(start.get("select_metric"), str(start.get("dataset") or ""),
                         start.get("ordinal"))
    key = _event_key(metric)
    points = [EpochPoint(
        epoch=int(ev.get("epoch") or i + 1),
        train_loss=_float((ev.get("train") or {}).get("loss")),
        val_loss=_float((ev.get("val") or {}).get("loss")),
        metric=_float((ev.get("val") or {}).get(key)),
        epoch_time_s=_float(ev.get("epoch_time_s")),
    ) for i, ev in enumerate(state.epoch_ends)]
    end = state.run_end or {}
    last = state.mtime if state.mtime is not None else state.last_event_time
    return RunSnapshot(
        epochs=points, metric_name=metric.name, higher_is_better=True,
        planned_epochs=state.planned_epochs, alerts=list(state.alerts),
        ended=state.run_end is not None, end_status=end.get("status"), error=end.get("error"),
        last_event_time=last, started_at=start.get("time"),
        early_stopped=state.early_stop is not None or end.get("status") == "early_stopped",
        total_time_s=_float(end.get("total_time_s")))


def snapshot_from_csv(csv_path: Path | str, meta: RunMeta | None = None, *,
                      test_metric: float | None = None) -> RunSnapshot:
    """Snapshot of a finished run that only has its ``epoch_metrics_*.csv`` (older runs).

    ``meta`` (``load_run_meta``) gives the main metric and the planned epochs; without it the
    metric is the macro F1. If the CSV lacks the main metric's column (older runs did not log
    the AUC or the QWK) the F1 is used, as everywhere else in the web.
    """
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    metric = meta.metric if meta else F1
    if not any(_float(r.get(metric.column)) is not None for r in rows):
        metric = F1
    points = [EpochPoint(
        epoch=int(_float(r.get("epoch")) or i + 1),
        train_loss=_float(r.get("train_loss")), val_loss=_float(r.get("val_loss")),
        metric=_float(r.get(metric.column)), epoch_time_s=_float(r.get("epoch_time_s")),
    ) for i, r in enumerate(rows)]
    planned = meta.epochs if meta and meta.epochs else len(points)
    return RunSnapshot(
        epochs=points, metric_name=metric.name, planned_epochs=planned, ended=True,
        end_status="completed", early_stopped=len(points) < planned, test_metric=test_metric)
