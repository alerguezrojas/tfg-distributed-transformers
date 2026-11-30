"""Predictor page, orchestrator. It opens with the answer for the chosen configuration and how far
the predictor can be trusted on that GPU; the detail sits behind one segmented control.

The configuration is the analytic predictor's (closed form, no GPU), drawn under the two sentences.
Views: Formulas, Quality, Scaling and cost (all of that configuration), Benchmark (a report
generated in the terminal with `paravit benchmark`) and Against real runs (the predictor next to
what the runs measured). The web never trains: it only computes formulas and reads reports."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.web.benchmark_parser import parse_benchmark_csv
from src.web.tabs.benchmark import headline, predict
from src.web.tabs.benchmark.ddp import render_ddp_analysis
from src.web.tabs.benchmark.report import render_report
from src.web.tabs.benchmark.study import render_study
from src.web.tabs.benchmark.validate import render_f1_prediction, render_validate
from src.web.ui.context import DashboardContext
from src.web.ui.helpers import _bench_label, _get_benchmark_csvs

FORMULAS, QUALITY, SCALING, BENCHMARK, RUNS = (
    "Formulas", "Quality", "Scaling and cost", "Benchmark", "Against real runs")
VIEWS = [FORMULAS, QUALITY, SCALING, BENCHMARK, RUNS]
_VIEW_KEY = "predictor_view"
_BENCH_KEY = "bench_sel"


def _chosen_benchmark(csvs: list[Path]) -> tuple[dict, pd.DataFrame]:
    """Meta and table of the benchmark report selected in the Benchmark view (the first one until
    it is opened)."""
    if not csvs:
        return {}, pd.DataFrame()
    chosen = st.session_state.get(_BENCH_KEY)
    path = Path(chosen) if chosen and Path(chosen) in csvs else csvs[0]
    return parse_benchmark_csv(path)


def _benchmark_view(csvs: list[Path]) -> None:
    if not csvs:
        st.info("No benchmark reports. Generate one with "
                "`uv run paravit.py benchmark --model vit_base_patch16_224 "
                "--batch-sizes 32,64`.")
        return
    st.selectbox("Benchmark report", [str(p) for p in csvs], format_func=_bench_label,
                 key=_BENCH_KEY, help="Used here and by the F1 curve of Against real runs.")
    meta, table = _chosen_benchmark(csvs)
    ddp_slot = render_report(meta, table, csvs)
    with ddp_slot:
        render_ddp_analysis(meta, csvs)
    st.markdown("---")
    render_study(meta, csvs)


def _runs_view(ctx: DashboardContext, csvs: list[Path]) -> None:
    meta, _table = _chosen_benchmark(csvs)
    prediction_slot = render_validate(ctx)
    with prediction_slot:
        with st.expander("Expected F1 curve against the active run"):
            render_f1_prediction(meta, ctx.selected_run, csvs)


def render(ctx: DashboardContext) -> None:
    st.markdown("## Predictor")
    line_slot, note_slot = st.empty(), st.empty()       # filled below, once the page is drawn
    setup = predict.read_setup()
    if setup is None:
        return
    p = setup.run()
    if p is None:
        st.error("Unknown model or GPU.")
        return
    plan = predict.plan_of(setup, p)
    headline.show_prediction(line_slot, plan)

    view = st.segmented_control("Predictor view", VIEWS, default=FORMULAS, key=_VIEW_KEY,
                                label_visibility="collapsed") or FORMULAS
    csvs = _get_benchmark_csvs()
    if view == FORMULAS:
        predict.render_formulas(setup, p)
    elif view == QUALITY:
        predict.render_quality(setup)
    elif view == SCALING:
        predict.render_scaling_cost(setup, p)
    elif view == BENCHMARK:
        _benchmark_view(csvs)
    else:
        _runs_view(ctx, csvs)
    headline.show_validation(line_slot, note_slot, plan, setup.gpu_name)
