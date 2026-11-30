"""Summary of the Run page, always visible: state and verdict, four figures, problems, progress
while it runs and how the run stands against the best of its dataset."""
from __future__ import annotations

import html

import streamlit as st

from src.web.events_reader import RunState
from src.web.run_summary import RunSummary
from src.web.runs_table import NO_VALUE, duration_text
from src.web.ui import theme

_MAX_PROBLEMS = 3
_MISSING = {
    "test": "Needs `paravit eval` on this run.",
    "energy": "Needs --fn energy.",
}


def epoch_fraction(state: RunState | None) -> float:
    """Progress inside the epoch being trained (0..1), from the latest batch event."""
    if state is None or not state.batches or state.current_epoch != state.epochs_done + 1:
        return 0.0
    last = state.batches[-1]
    done, total = last.get("batch"), last.get("n_batches")
    if last.get("epoch") == state.current_epoch and isinstance(done, int) and total:
        return min(done / total, 1.0)
    return 0.0


def _value(x: float | None, digits: int = 3) -> str:
    return NO_VALUE if x is None else f"{x:.{digits}f}"


def _time_figure(s: RunSummary) -> tuple[str, str]:
    """Label and value of the third figure: the expected end while it runs, else the duration."""
    if s.running and s.eta is not None:
        return "Expected end", s.eta.strftime("%H:%M")
    return "Duration", duration_text(s.duration_s)


def figures(s: RunSummary) -> None:
    """Best validation metric, test, time and energy as four bordered figures."""
    cols = st.columns(4)
    epoch = "" if s.best_epoch is None else f" (epoch {s.best_epoch})"
    cols[0].metric(f"Best val {s.metric_name}{epoch}", _value(s.best), border=True)
    cols[1].metric(f"Test {s.metric_name}", _value(s.test), border=True,
                   help=None if s.test is not None else _MISSING["test"])
    label, value = _time_figure(s)
    cols[2].metric(label, value, border=True)
    cols[3].metric("Energy", NO_VALUE if s.energy_kwh is None else f"{s.energy_kwh:.3f} kWh",
                   border=True, help=None if s.energy_kwh is not None else _MISSING["energy"])


def _progress(s: RunSummary, state: RunState | None) -> None:
    if not (s.running and s.planned_epochs):
        return
    frac = (s.epochs_done + epoch_fraction(state)) / s.planned_epochs
    st.progress(min(max(frac, 0.0), 1.0), text=f"{s.epochs_done} of {s.planned_epochs} epochs")


def _problems(problems: tuple[str, ...]) -> None:
    """The first few alerts of the verdict; the rest are in Details."""
    shown = problems[:_MAX_PROBLEMS]
    st.caption("Alerts")
    st.markdown("\n".join(f"- {p}" for p in shown))
    if len(problems) > len(shown):
        st.caption(f"{len(problems) - len(shown)} more in Details, Alerts.")


def _state_line(s: RunSummary) -> str:
    """Status dot with its name, unless the headline already starts with it ('Finished in ...')."""
    headline = html.escape(s.verdict.headline)
    label = theme.status_label(s.state)
    shown = headline if headline.lower().startswith(label.lower()) else f"{label} &nbsp; {headline}"
    return f"<span class='pv-status'><i style='background:{theme.status_color(s.state)}'></i></span>{shown}"


def render(s: RunSummary, state: RunState | None, comparison: str | None) -> None:
    st.markdown(_state_line(s), unsafe_allow_html=True)
    _progress(s, state)
    figures(s)
    if s.verdict.problems:
        _problems(s.verdict.problems)
    if comparison:
        st.caption(comparison)
