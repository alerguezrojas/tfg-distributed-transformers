"""Compare: the sentence that opens the page (who is better, by how much, whether it is real)."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.analysis.io import load_predictions
from src.web.compare_headline import (TEST_BASIS, Entry, Paired, basis_of, compare_sentence,
                                      paired_difference, series_entries, top_two)
from src.web.run_meta import MetricInfo
from src.web.run_summary import held_out_metric
from src.web.seed_agg import Series
from src.web.tabs.run_view.context import test_preds_path
from src.web.ui.helpers import _load_test_aggregate

_MULTICLASS = "multiclass"


def held_out_values(series: list[Series], metric: MetricInfo) -> dict[str, float | None]:
    """``{timestamp: held-out value of the page's metric}`` of every selected run."""
    return {r.timestamp: held_out_metric(r, lambda p: _load_test_aggregate(str(p)), metric.key)
            for s in series for r in s.runs}


def _pred_paths(s: Series) -> tuple[str, ...] | None:
    """The test predictions of every run of the series, None if any run has none."""
    paths = [test_preds_path(r) for r in s.runs]
    return None if any(p is None for p in paths) else tuple(str(p) for p in paths)


def _stamp(paths: tuple[str, ...]) -> tuple[float, ...]:
    return tuple(Path(p).stat().st_mtime for p in paths)


@st.cache_data(show_spinner="Comparing the test predictions", max_entries=64)
def _paired(paths_a: tuple[str, ...], paths_b: tuple[str, ...], stamp: tuple) -> Paired | None:
    """Paired bootstrap of A minus B from their ``test_preds`` files (``stamp``: their mtimes)."""
    try:
        a = [load_predictions(p) for p in paths_a]
        b = [load_predictions(p) for p in paths_b]
    except (OSError, ValueError, KeyError):
        return None
    if any(p.task != _MULTICLASS for p in (*a, *b)):
        return None
    return paired_difference([p.probs for p in a], [p.probs for p in b],
                             [p.targets for p in a], [p.targets for p in b], a[0].ordinal)


def _paired_for(series: list[Series], entries: list[Entry]) -> Paired | None:
    """Bootstrap of the best series against the second, when both have test predictions and the
    comparison is on test."""
    pair = top_two(entries)
    if pair is None or basis_of(entries) != TEST_BASIS:
        return None
    paths = [_pred_paths(series[next(i for i, x in enumerate(entries) if x is e)]) for e in pair]
    if paths[0] is None or paths[1] is None:
        return None
    return _paired(paths[0], paths[1], _stamp(paths[0] + paths[1]))


def entries_of(series: list[Series], metric: MetricInfo, test_metric: MetricInfo) -> list[Entry]:
    """One entry per series: ``metric`` on validation, ``test_metric`` on the held-out test."""
    return series_entries(series, metric, held_out_values(series, test_metric))


def render(series: list[Series], metric: MetricInfo, test_metric: MetricInfo,
           entries: list[Entry]) -> None:
    sentence = compare_sentence(entries, metric.name, _paired_for(series, entries),
                                test_metric.name)
    if sentence:
        st.markdown(f"**{sentence}**")
