"""Streamlit web dashboard — ParaViT-Lab (English).

Thin orchestrator: sets the page config, builds the sidebar, assembles the
shared context, and dispatches to the per-tab render modules under
``src/web/tabs/``. Reusable chart helpers and cached loaders live in
``src/web/ui/``. This keeps every concern (sidebar, each tab, charts, loaders)
in its own module — single responsibility instead of one 3000-line file.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from streamlit_option_menu import option_menu

from src.web.ui import theme
from src.web.ui.context import DashboardContext
from src.web import run_select, run_status
from src.web.ui.helpers import _get_runs
from src.web.tabs import (
    home,
    run as run_tab,
    comparison,
    benchmark,
    dataset,
    live,
    inspector,
    launch,
)

# ── Page configuration ──────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ParaViT-Lab",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Design system: the Plotly template follows the native Streamlit theme (light or dark, from
# the OS or the Settings menu) and the CSS is the single block of theme.py.
_mode = theme.current_mode()
_dark = _mode == "dark"
theme.register_plotly_template(_mode)
theme.inject_css()


# ── Sidebar ────────────────────────────────────────────────────────────────────

runs = _get_runs()

# Single-level sidebar navigation. Each entry renders one page module full-width. Pages keep
# at most ONE row of tabs inside, never 3 levels. "Live" follows a training in progress from its
# events_*.jsonl stream (it refreshes only its own fragment; every other page is a snapshot of
# logs/ taken when it renders). The keys are the values of ``?tab=``: do not rename them.
_NAV_KEYS = ["overview", "live", "inspector", "run", "compare", "benchmark", "data", "launch"]
_NAV_LABELS = ["Overview", "Live", "Inspector", "Run results", "Compare", "Cost model", "Dataset", "Launch"]
_NAV_ICONS = ["house", "broadcast", "search", "graph-up", "bar-chart-line", "speedometer2", "database", "rocket"]
_PAGES = {
    "overview": home.render,
    "live": live.render,
    "inspector": inspector.render,
    "run": run_tab.render,
    "compare": comparison.render,
    "benchmark": benchmark.render,
    "data": dataset.render,
    "launch": launch.render,
}

# Direct links: ?run=<id>&tab=<page> opens that run and page. Read once per session (the
# URL is rewritten below as the user navigates, so later reruns must not re-apply it).
if not st.session_state.get("_deeplink_done"):
    st.session_state["_deeplink_done"] = True
    _lk_label, _lk_tab = run_select.query_target(st.query_params, runs, _NAV_KEYS)
    if _lk_label:
        st.session_state["run_label"] = _lk_label
    if _lk_tab:
        st.session_state["nav"] = _lk_tab

with st.sidebar:
    st.markdown("### ParaViT-Lab")

    # Navigation (icon menu, single level). A page can request a jump via "_nav_jump":
    # option_menu's manual_select forces the menu to that entry on the next run.
    if "nav" not in st.session_state:
        st.session_state["nav"] = "overview"
    _manual = None
    if st.session_state.get("_nav_jump"):
        _manual = _NAV_KEYS.index(st.session_state.pop("_nav_jump"))
    _chosen = option_menu(
        menu_title=None, options=_NAV_LABELS, icons=_NAV_ICONS,
        default_index=_NAV_KEYS.index(st.session_state["nav"]),
        manual_select=_manual, key=f"navmenu_{_mode}",  # the key depends on the mode: the
        # option_menu is cached per key and must re-render with the other colours
        styles={
            "container": {"padding": "0", "background-color": "transparent"},
            "icon": {"display": "none"},
            "nav-link": {"font-size": "0.875rem", "font-weight": "400",
                         "color": "#C9D1D9" if _dark else "#1F2328",
                         "padding": "0.35rem 0.7rem", "margin": "0.05rem 0",
                         "border-radius": "4px", "--hover-color": "#21262D" if _dark else "#EAEEF2"},
            "nav-link-selected": {"background-color": "#1C2D3F" if _dark else "#E8F1F8",
                                  "color": "#4A9BD9" if _dark else "#2272B4",
                                  "font-weight": "600"},
        },
    )
    _page = _NAV_KEYS[_NAV_LABELS.index(_chosen)]
    st.session_state["nav"] = _page

    st.markdown("---")
    # Active run, shared across pages. Source of truth: st.session_state["run_label"], set
    # here, by a row of the Overview table or by a direct link.
    if not runs:
        st.warning("No runs found in logs/.")
        selected_run = None
        run = None
    else:
        _by_label = {r.label: r for r in runs}
        _active = st.session_state.get("run_label")
        if _active not in _by_label:
            _active = runs[0].label
        run = _by_label[_active]
        selected_run = run

        # The search box and the filters narrow the options of the run selector (the active
        # run always stays an option). The dataset filter also scopes the Overview.
        _q = st.text_input("Search runs", key="run_search", placeholder="Model, environment, date")
        _f = {k: st.session_state.get(k, run_select.ALL) for k in
              ("run_env_filter", "run_dataset_filter", "run_model_filter", "run_mode_filter")}
        _shown = run_select.filter_runs_by(runs, _q, dataset=_f["run_dataset_filter"],
                                           model=_f["run_model_filter"],
                                           mode=_f["run_mode_filter"], env=_f["run_env_filter"])

        # A searchable dropdown over the filtered runs. Labels are those of the Overview table
        # (RunInfo.label). The active run is always an option, so filters never unselect it.
        _labels = [r.label for r in _shown]
        if _active not in _labels:
            _labels.insert(0, _active)
        # The active run can also change outside this widget (an Overview row, a direct
        # link). When it did, sync the widget's state first, or its stale value would
        # switch the run back; when it did not, leave it (it may hold the user's new pick).
        if st.session_state.get("_picker_active") != _active:
            st.session_state["_picker_active"] = _active
            st.session_state["run_picker"] = _active
        _picked = st.selectbox("Run", _labels, key="run_picker",
                               help="Also selectable from a row of the Overview table.")
        if _picked != _active:
            st.session_state["run_label"] = _picked
            st.session_state["_picker_active"] = _picked
            st.rerun()
        st.markdown(f"{theme.status_html(run_status.run_state(run))} &nbsp; "
                    f"{html.escape(run.dataset)}, {html.escape(run.env)}",
                    unsafe_allow_html=True)

        with st.expander(f"Filters ({len(_shown)} of {len(runs)} runs)"):
            st.selectbox("Environment", run_select.filter_options(runs, "env"),
                         key="run_env_filter")
            st.selectbox("Dataset", run_select.filter_options(runs, "dataset"),
                         key="run_dataset_filter")
            st.selectbox("Model", run_select.filter_options(runs, "model"),
                         key="run_model_filter")
            st.selectbox("Strategy", run_select.filter_options(runs, "mode"),
                         key="run_mode_filter")

# ── Build shared context and render the selected page ───────────────────────────
# Keep the URL pointing at what is on screen, so it can be copied as a direct link.
_wanted = run_select.query_params_for(run, _page)
if st.session_state.get("_qp_written") != _wanted:
    st.session_state["_qp_written"] = _wanted
    st.query_params.from_dict(_wanted)

ctx = DashboardContext(
    runs=runs,
    selected_run=selected_run,
    run=run,
)
_PAGES.get(_page, home.render)(ctx)
