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
        budget_stop=str((state.early_stop or {}).get("reason") or "").endswith("_budget"),
        total_time_s=_float(end.get("total_time_s")),
        grad_clip=_float(((start.get("config") or {}).get("training") or {}).get("grad_clip")))


def snapshot_from_rows(rows: list[dict], metric: MetricInfo, planned: int | None, *,
                       ended: bool = True, last_event_time: float | None = None,
                       test_metric: float | None = None,
                       early_stop_epoch: int | None = None,
                       log_finished: bool = False, budget_stop: bool = False) -> RunSnapshot:
    """Snapshot of a run that has only its epoch table (older runs: CSV or parsed log).

    ``rows`` carry the epoch table's columns (``epoch_time_s`` of the CSV or ``epoch_time`` of
    the parsed log). A run still being written (``ended=False``) is judged by ``last_event_time``
    (the file's modification time).
    """
    points = [EpochPoint(
        epoch=int(_float(r.get("epoch")) or i + 1),
        train_loss=_float(r.get("train_loss")), val_loss=_float(r.get("val_loss")),
        metric=_float(r.get(metric.column)),
        epoch_time_s=_float(r.get("epoch_time_s", r.get("epoch_time"))),
    ) for i, r in enumerate(rows)]
    # A log has no end marker, so what it says decides: ``[Early stopping]`` (with epochs missing,
    # or with no plan to compare) is an early stop; epochs missing and neither that line nor
    # ``Entrenamiento completado`` is a run that was cut off (interrupted).
    short = bool(planned) and len(points) < planned
    early = ended and early_stop_epoch is not None and (short or not planned)
    interrupted = ended and short and early_stop_epoch is None and not log_finished
    planned = planned or len(points)
    status = "interrupted" if interrupted else "completed"
    return RunSnapshot(
        epochs=points, metric_name=metric.name, planned_epochs=planned, ended=ended,
        end_status=status if ended else None, early_stopped=early,
        budget_stop=budget_stop, last_event_time=last_event_time, test_metric=test_metric)


def _rows_metric(rows: list[dict], meta: RunMeta | None,
                 metric: MetricInfo | None = None) -> MetricInfo:
    """The run's main metric, or the macro F1 when the table lacks its column."""
    metric = metric or (meta.metric if meta else F1)
    if not any(_float(r.get(metric.column)) is not None for r in rows):
        return F1
    return metric


def snapshot_from_csv(csv_path: Path | str, meta: RunMeta | None = None, *,
                      test_metric: float | None = None) -> RunSnapshot:
    """Snapshot of a finished run that only has its ``epoch_metrics_*.csv`` (older runs).

    ``meta`` (``load_run_meta``) gives the main metric and the planned epochs; without it the
    metric is the macro F1. If the CSV lacks the main metric's column (older runs did not log
    the AUC or the QWK) the F1 is used, as everywhere else in the web.
    """
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return snapshot_from_rows(rows, _rows_metric(rows, meta), meta.epochs if meta else None,
                              test_metric=test_metric,
                              early_stop_epoch=meta.early_stop_epoch if meta else None,
                              log_finished=bool(meta and meta.log_finished),
                              budget_stop=bool(meta and meta.budget_stop))


def snapshot_from_frame(df, meta: RunMeta | None = None, *, metric: MetricInfo | None = None,
                        ended: bool = True, last_event_time: float | None = None,
                        test_metric: float | None = None) -> RunSnapshot:
    """Same as :func:`snapshot_from_csv` for the epoch DataFrame the web loads (CSV or log).

    ``metric`` overrides the one of ``meta`` (``RunInfo.main_metric`` knows the dataset's default
    even when the run has no metadata)."""
    rows = df.to_dict("records") if df is not None and not df.empty else []
    return snapshot_from_rows(rows, _rows_metric(rows, meta, metric),
                              meta.epochs if meta else None,
                              ended=ended, last_event_time=last_event_time,
                              test_metric=test_metric,
                              early_stop_epoch=meta.early_stop_epoch if meta else None,
                              log_finished=bool(meta and meta.log_finished),
                              budget_stop=bool(meta and meta.budget_stop))
