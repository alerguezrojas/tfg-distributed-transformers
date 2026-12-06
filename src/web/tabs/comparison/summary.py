"""Compare: summary."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.web.compare_headline import Entry
from src.web.compare_summary import is_empty as _empty
from src.web.compare_summary import protected as _protected
from src.web.compare_summary import summary_frame as _summary_frame
from src.web.compare_tables import best_positions, hide_identical_columns
from src.web.run_meta import MetricInfo
from src.web.seed_agg import Series
from src.web.ui import theme
from src.web.ui.charts import _dl_csv
from src.web.ui.helpers import _dur_str

_BEST_STYLE = f"font-weight: 700; color: {theme.GOOD}"


def summary_frame(series: list[Series], metric: MetricInfo, entries: list[Entry] | None = None,
                  test_metric: MetricInfo | None = None) -> pd.DataFrame:
    """The summary of the pure module, with the status as a dot and a name and the time as 'Xh Ym'."""
    return _summary_frame(series, metric, entries, test_metric, status=theme.status_text,
                          duration=_dur_str)


def _style(frame: pd.DataFrame, entries: list[Entry]):
    """Status coloured and the best value of every result column in bold green."""
    best = best_positions(frame, [e.time_s for e in entries])
    styler = frame.style
    if "Status" in frame.columns:           # hidden when every run has the same one
        styler = styler.map(theme.style_status, subset=["Status"])
    for column, rows in best.items():
        styler = styler.apply(
            lambda col, rows=rows: [_BEST_STYLE if i in rows else "" for i in range(len(col))],
            subset=[column])
    return styler


def _summary_table(series: list[Series], metric: MetricInfo, test_metric: MetricInfo,
                   entries: list[Entry]) -> None:
    """Final values of the selected series, the best of each column highlighted, and only the
    settings that differ between them. Seed groups show mean ± std."""
    frame = summary_frame(series, metric, entries, test_metric)
    n_agg = sum(1 for s in series if s.n > 1)
    st.markdown("#### Final values")
    hide = st.toggle("Hide identical columns", value=True, key="compare_hide_identical",
                     help="Shows only the settings and details that differ between the selected "
                          "runs. The results always stay.")
    shown = hide_identical_columns(frame, protect=_protected(frame)) if hide else frame
    shown = shown.drop(columns=[c for c in _protected(shown) if _empty(shown[c])])
    st.dataframe(
        _style(shown, entries), width="stretch", hide_index=True,
        column_config={"Run": st.column_config.TextColumn("Run", width=220, pinned=True)})
    notes = ["Bold green marks the best of each result column."]
    if n_agg:
        notes.append(f"{n_agg} rows aggregate runs that differ only in the seed "
                     "(mean ± sample std).")
    st.caption(" ".join(notes))
    _dl_csv(frame, "runs_comparison.csv", "Download comparison")
