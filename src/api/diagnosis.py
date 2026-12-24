"""Diagnóstico de un run para la web: reúne lo que hay guardado y lo pasa a ``src/analysis/diagnosis.py``."""
from __future__ import annotations

import math
import time

from src.analysis.diagnosis import Classes, Facts, diagnose, inside
from src.api import cases, diagnosis_schemas
from src.api.service import RunStore
from src.api.training import data_wait
from src.runs.perclass_parser import parse_perclass_csv
from src.runs.run_registry import RunInfo
from src.runs.run_summary import snapshot


def _classes(run: RunInfo, best: int | None) -> Classes | None:
    """From the predictions of the monitor or, with several labels per image, from the table per class."""
    try:
        report = cases.class_report(run, best, None)
    except cases.BadEpoch:          # a damaged file: the rest of the answers do not need it
        report = None
    if report is not None and report.available:
        return Classes(report.classes, report.recall, report.support, report.confusion)
    if run.perclass_csv_path is None:
        return None
    table = parse_perclass_csv(run.perclass_csv_path)
    if not {"epoch", "class_name", "recall"} <= set(table.columns) or table.empty:
        return None
    epoch = best if best in set(table["epoch"]) else table["epoch"].max()
    table = table[table["epoch"] == epoch]
    return Classes([str(x) for x in table["class_name"]], [None if math.isnan(x) else float(x) for x in table["recall"]])


def view(store: RunStore, run: RunInfo) -> diagnosis_schemas.Diagnosis:
    summary, state = store.summary(run), store.state(run)
    frame = store.frame(run)
    snap = snapshot(run, frame, state, summary.state, time.time())
    looked, collapsed = inside(state.activations if state else ())
    facts = Facts(
        metric_name=summary.metric_name, epochs=[e.epoch for e in snap.epochs], metric=[e.metric for e in snap.epochs],
        train_loss=[e.train_loss for e in snap.epochs], val_loss=[e.val_loss for e in snap.epochs],
        running=summary.state == "running", test=summary.test, alerts=[*snap.alerts, *collapsed], grad_clip=snap.grad_clip,
        has_monitor=bool(state and (state.monitor_start or state.layers or state.activations)), looked=looked,
        one_class=bool(run.meta and run.meta.task == "binary"), classes=_classes(run, summary.verdict.best_epoch),
        data_wait=data_wait(run, state, frame))
    return diagnosis_schemas.Diagnosis(run_id=run.run_id, answers=[
        diagnosis_schemas.DiagnosisAnswer(topic=a.topic, level=a.level, question=a.question, text=a.text, advice=a.advice)
        for a in diagnose(facts)])
