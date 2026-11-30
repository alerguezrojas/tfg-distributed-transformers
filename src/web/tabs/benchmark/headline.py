"""Predictor: the sentences at the top (the answer for the chosen configuration and how far the
predictor can be trusted on that GPU)."""
from __future__ import annotations

import streamlit as st

from src.performance_model import gpu_spec
from src.run_manifest import read_manifest
from src.web.benchmark_parser import parse_benchmark_csv
from src.web.predictor_summary import (Plan, prediction_line, typical_error, validation_sentence)
from src.web.run_estimate import estimate_run, inputs_from_run
from src.web.tabs.benchmark.validate import (
    _epoch_times, _is_linear_probe, _PRIOR_DATASET, _resolve_cached, _run_batch,
    _run_gpu, _run_sizes, _select_benchmark)
from src.web.ui.helpers import _get_benchmark_csvs, _get_runs, _run_config


def _benchmarks() -> list[tuple[str, str, dict, object]]:
    """(environment, model, meta, table) of every benchmark report, as the comparison matches runs."""
    parsed = []
    for path in _get_benchmark_csvs():
        meta, df = parse_benchmark_csv(path)
        parsed.append((path.parent.parent.name, meta.get("model_name", "?"), meta, df))
    return parsed


def _time_error_pct(run, parsed) -> tuple[str | None, float | None]:
    """(GPU, signed time error in percent) of one run, from what it recorded; None for what it
    did not."""
    meta, _table = _select_benchmark(parsed, run.env, run.model, _run_batch(run))
    n_train, n_val = _run_sizes(run, meta)
    inputs = inputs_from_run(
        model=run.model, dataset=getattr(run, "dataset", _PRIOR_DATASET), mode=run.mode,
        precision=run.precision or "fp32", manifest=read_manifest(getattr(run, "manifest_path", None)),
        config_line=_run_config(str(run.log_path)), fallback_sizes=(n_train, n_val),
        fallback_gpu=_run_gpu(run, meta))
    if inputs.gpu is None or gpu_spec(inputs.gpu) is None:
        return None, None
    estimate = estimate_run(inputs, _epoch_times(run), resolve=_resolve_cached)
    return gpu_spec(inputs.gpu).name, estimate.error_pct


@st.cache_data(show_spinner="Checking the predictor against the real runs", max_entries=16)
def errors_on(gpu_name: str, signature: tuple) -> list[float]:
    """Signed time errors (percent) of the predictor on the real runs recorded on ``gpu_name``.

    ``signature`` (the runs' timestamps) only keys the cache. Linear probes are left out: the
    predictor models full fine-tuning."""
    target = gpu_spec(gpu_name)
    parsed = _benchmarks()
    errors = []
    for run in _get_runs():
        if _is_linear_probe(run):
            continue
        gpu, error = _time_error_pct(run, parsed)
        if target is not None and gpu == target.name and error is not None:
            errors.append(error)
    return errors


def show_prediction(slot, plan: Plan, error_pct: float | None = None) -> None:
    """The first line, into ``slot`` (an ``st.empty``): the prediction, with its typical error."""
    slot.markdown(f"**{prediction_line(plan, error_pct)}**")


def show_validation(line_slot, note_slot, plan: Plan, gpu_name: str) -> None:
    """The line again with the typical error, and the predictor's record on this GPU under it.
    Checking the real runs takes a while the first time, so the page draws before it."""
    errors = errors_on(gpu_name, tuple(r.timestamp for r in _get_runs()))
    show_prediction(line_slot, plan, typical_error(errors))
    note_slot.caption(validation_sentence(errors, gpu_name))
