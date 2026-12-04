"""Details tab: settings and command to reproduce, test results, full alerts and the log."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.web.run_details import command_of, run_settings
from src.web.size_limit import too_large_note
from src.web.tabs.inspector import alerts
from src.web.tabs.run.curves import _test_callout
from src.web.tabs.run_view.context import RunCtx
from src.web.tabs.run_view.sections import View, draw_views
from src.web.ui.helpers import _detect_anomalies

TAB = "Details"
_LOG_TAIL_LINES = 400


def _settings(rc: RunCtx) -> None:
    command = command_of(rc.run)
    if command:
        st.code(command, language="bash")
        st.caption("Command as recorded. Run it from the repository root.")
    start = rc.state.run_start if rc.state is not None else None
    rows = run_settings(rc.run, start)
    st.dataframe(pd.DataFrame(rows, columns=["Setting", "Value"]), hide_index=True,
                 width="stretch", height=min(38 + 35 * len(rows), 420),
                 column_config={"Setting": st.column_config.TextColumn(width="medium"),
                                "Value": st.column_config.TextColumn(width="large")})


def _log(rc: RunCtx) -> None:
    anomalies = _detect_anomalies(rc.run.log_path)
    if anomalies:
        st.warning(f"{len(anomalies)} log lines report anomalies.")
        st.code("\n".join(anomalies[:5]), language="text")
    term = st.text_input("Filter log lines", "", key=f"run_log_filter_{rc.run.run_id}")
    note = too_large_note(rc.run.log_path)
    if note:
        st.warning(note)
        return
    try:
        lines = rc.run.log_path.read_text(errors="replace").splitlines()
    except OSError as exc:
        st.error(str(exc))
        return
    shown = [ln for ln in lines if term.lower() in ln.lower()] if term else lines
    st.caption(f"{len(shown)} of {len(lines)} lines" if term else f"{len(lines)} lines")
    st.code("\n".join(shown[-_LOG_TAIL_LINES:]), language="text")


VIEWS = [
    View("Settings", _settings, lambda rc: True, ""),
    View("Test set", lambda rc: _test_callout(rc.dash),
         lambda rc: bool(rc.run.test_csv_paths), "Needs `paravit eval` on this run."),
    View("Alerts", lambda rc: alerts.render(rc.ic()), lambda rc: rc.state is not None,
         "Needs the events stream (events_*.jsonl)."),
    View("Log", _log, lambda rc: True, ""),
]


def render(rc: RunCtx) -> None:
    draw_views(rc, TAB, VIEWS)
