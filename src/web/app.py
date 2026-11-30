"""Streamlit web dashboard, ParaViT-Lab (English).

Thin orchestrator: sets the page config, resolves the active run, assembles the shared context and
registers the pages with the native navigation (``st.navigation``). Each page is a ``render(ctx)``
under ``src/web/tabs/``; reusable chart helpers and cached loaders live in ``src/web/ui/``.

Pages, in order: Runs (what is going on and what came out), Run (one run, from the verdict to the
details), Compare, Predictor and Dataset. The active run is ``st.session_state["run_label"]``,
shared by every page.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from src.web import run_select
from src.web.tabs import benchmark, comparison, dataset, launch, run_view, runs as runs_page
from src.web.ui import theme
from src.web.ui.context import DashboardContext
from src.web.ui.helpers import _get_runs

st.set_page_config(
    page_title="ParaViT-Lab",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Design system: the Plotly template follows the native Streamlit theme (light or dark, from
# the OS or the Settings menu) and the CSS is the single block of theme.py.
theme.register_plotly_template(theme.current_mode())
theme.inject_css()

# Page key -> (title, render). The keys are the url paths; Runs is the home page.
_PAGES = {
    "runs": ("Runs", runs_page.render),
    "run": ("Run", run_view.render),
    "launch": ("Launch", launch.render),
    "compare": ("Compare", comparison.render),
    "predictor": ("Predictor", benchmark.render),
    "dataset": ("Dataset", dataset.render),
}
_HOME = "runs"
_RUN_LABEL = "run_label"        # session key of the active run, shared by every page
# Direct links written before the navigation (``?run=<id>&tab=<page>``) keep working.
_LEGACY_TAB = {"overview": "runs", "live": "run", "inspector": "run", "benchmark": "predictor",
               "data": "dataset"}
_TAB_KEYS = [*_LEGACY_TAB, *_PAGES]

runs = _get_runs()

# Direct link: read once per session (the URL is rewritten below as the user navigates).
_link_page = None
if not st.session_state.get("_deeplink_done"):
    st.session_state["_deeplink_done"] = True
    _label, _tab = run_select.query_target(st.query_params, runs, _TAB_KEYS)
    if _label:
        st.session_state[_RUN_LABEL] = _label
    _link_page = _LEGACY_TAB.get(_tab, _tab)

# Active run, shared by every page: the label in the session, else the newest run.
_by_label = {r.label: r for r in runs}
run = _by_label.get(st.session_state.get(_RUN_LABEL)) or (runs[0] if runs else None)
if run is not None:
    st.session_state[_RUN_LABEL] = run.label
ctx = DashboardContext(runs=runs, selected_run=run, run=run)


def _page(render):
    def draw() -> None:
        render(ctx)
    return draw


ctx.pages = {key: st.Page(_page(render), title=title, url_path=key, default=key == _HOME)
             for key, (title, render) in _PAGES.items()}
current = st.navigation(list(ctx.pages.values()), position="top")

if _link_page in ctx.pages and ctx.pages[_link_page].url_path != current.url_path:
    st.switch_page(ctx.pages[_link_page])

# Keep the URL pointing at the active run, so it can be copied as a direct link.
if run is not None and st.query_params.get("run") != run_select.run_id(run):
    st.query_params["run"] = run_select.run_id(run)

current.run()
