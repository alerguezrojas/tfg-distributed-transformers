"""Compare: the sentence that opens the page (who is better, by how much, whether it is real)."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.web.compare_headline import (Entry, Paired, compare_sentence, held_out_values as _held,
                                      load_paired, paired_paths, series_entries)
from src.web.run_meta import MetricInfo
from src.web.seed_agg import Series
from src.web.ui.helpers import _load_test_aggregate


def held_out_values(series: list[Series], metric: MetricInfo) -> dict[str, float | None]:
    """``{timestamp: held-out value of the page's metric}`` of every selected run."""
    return _held(series, metric, lambda p: _load_test_aggregate(str(p)))


def _stamp(paths: tuple[str, ...]) -> tuple[float, ...]:
    return tuple(Path(p).stat().st_mtime for p in paths)


@st.cache_data(show_spinner="Comparing the test predictions", max_entries=64)
def _paired(paths_a: tuple[str, ...], paths_b: tuple[str, ...], stamp: tuple) -> Paired | None:
    """Paired bootstrap of A minus B from their ``test_preds`` files (``stamp``: their mtimes)."""
    return load_paired(paths_a, paths_b)


def _paired_for(series: list[Series], entries: list[Entry]) -> Paired | None:
    """Bootstrap of the best series against the second, when both have test predictions and the
    comparison is on test."""
    paths = paired_paths(series, entries)
    return None if paths is None else _paired(paths[0], paths[1], _stamp(paths[0] + paths[1]))


def entries_of(series: list[Series], metric: MetricInfo, test_metric: MetricInfo) -> list[Entry]:
    """One entry per series: ``metric`` on validation, ``test_metric`` on the held-out test."""
    return series_entries(series, metric, held_out_values(series, test_metric))


def render(series: list[Series], metric: MetricInfo, test_metric: MetricInfo,
           entries: list[Entry]) -> None:
    sentence = compare_sentence(entries, metric.name, _paired_for(series, entries),
                                test_metric.name)
    if sentence:
        st.markdown(f"**{sentence}**")
