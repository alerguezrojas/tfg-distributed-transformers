"""Second level of the Run page: one segmented control per tab, showing only its first view.

Each tab of the Run page is a list of :class:`View`. The segmented control offers the views that
have data first and the ones without at the end (marked "no data"); picking one of those shows a
single sentence with the option that produces it. A tab never holds another row of tabs.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import streamlit as st

from src.web.tabs.run_view.context import RunCtx, epoch_controls

NO_DATA = " (no data)"


@dataclass(frozen=True)
class View:
    label: str
    draw: Callable[[RunCtx], None]
    ready: Callable[[RunCtx], bool]     # does the run have what the view draws?
    needs: str                          # one sentence: the option that produces the data
    per_epoch: bool = False             # reads one inspected epoch (shows the epoch controls)


def ordered(rc: RunCtx, views: list[View]) -> list[View]:
    """Views with data first, in their own order, then the ones without."""
    return sorted(views, key=lambda v: not v.ready(rc))


def draw_views(rc: RunCtx, tab: str, views: list[View]) -> None:
    """The segmented control of a tab and the view it selects."""
    shown = ordered(rc, views)
    ready = {v.label: v.ready(rc) for v in shown}
    label = st.segmented_control(
        f"{tab} view", [v.label for v in shown], default=shown[0].label,
        key=f"run_{tab}_{rc.run.timestamp}", label_visibility="collapsed",
        format_func=lambda name: name if ready[name] else name + NO_DATA) or shown[0].label
    view = next(v for v in shown if v.label == label)
    if not ready[label]:
        st.caption(view.needs)
        return
    if view.per_epoch:
        epoch_controls(rc.ic(), rc.run)
    view.draw(rc)
