"""Header banner with the active alerts of a run (shared by Live and the Inspector).

Critical alerts with a red edge, warnings with an amber one, each with its epoch. The alerts are the ``alert``
events of the trainer (docs/eventos.md); a run without them shows nothing.
"""
from __future__ import annotations

import html

import streamlit as st

from src.web.events_reader import FINAL_STATES, RunState
from src.web.inspector_data import CRITICAL, active_alerts, alert_detail, alert_title
from src.web.ui import theme


def render_alert_banner(state: RunState | None, status: str | None) -> None:
    """One block per active alert; nothing if there are none.

    While the run goes, *active* means fired in the current or the previous epoch; once it has
    ended, every code that fired is listed (the banner then summarises the run).
    """
    if state is None or not state.alerts:
        return
    current = None if status in FINAL_STATES else state.current_epoch
    for ev in active_alerts(state.alerts, current_epoch=current):
        st.markdown(
            theme.alert_html("critical" if ev["level"] == CRITICAL else "warning",
                             html.escape(alert_title(ev)), html.escape(alert_detail(ev))),
            unsafe_allow_html=True)
