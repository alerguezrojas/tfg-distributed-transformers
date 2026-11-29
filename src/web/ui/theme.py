"""Design system of the dashboard: tokens, Plotly template, run colours and the CSS.

Streamlit's native theme (``.streamlit/config.toml``, ``[theme.light]`` and ``[theme.dark]``)
covers fonts, radii, borders and the colours of widgets and tables, in both modes. This module
holds what the native theme cannot: the Plotly template (charts do not read the TOML), the
semantic colours (split, status, run) and the few CSS rules that remain.

The categorical palette lives here and in the TOML (``chartCategoricalColors``); a test checks
that both match. The CSS of the whole app is the single ``_CSS`` constant below.
"""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ── Colour tokens ───────────────────────────────────────────────────────────────
ACCENT = "#2272B4"
INK = "#1F2328"             # text on the light theme
MUTED = "#59636E"           # secondary text and axis labels
GRID = "#EEF0F2"            # gridlines
BORDER = "#D1D9E0"          # 1 px borders
SURFACE = "#FFFFFF"

# Chart surface per mode (the page background of the native theme).
_MODES = {
    "light": {"ink": INK, "muted": MUTED, "grid": GRID, "line": "#9AA0A6", "paper": SURFACE,
              "border": BORDER},
    "dark": {"ink": "#E6EDF3", "muted": "#9198A1", "grid": "#232A33", "line": "#5B626B",
             "paper": "#0F1419", "border": "#30363D"},
}

# One colour per run (assigned by order of appearance, see ``run_color``). Same list as
# ``chartCategoricalColors`` in .streamlit/config.toml.
CATEGORICAL = [
    "#2272B4",  # blue
    "#C57B27",  # ochre
    "#2E8B57",  # green
    "#9E3A47",  # maroon
    "#7E5AA2",  # purple
    "#4AA3DF",  # light blue
    "#D44E8C",  # pink
    "#6B7785",  # slate
    "#8C8C2E",  # olive
    "#1B9E9E",  # teal
]
SEQUENTIAL = "Blues"
DIVERGING = ["#9E3A47", "#E4E7EB", "#2272B4"]   # worse, neutral, better

GOOD, WARN, BAD = "#2E8B57", "#C57B27", "#B0413E"

# Colour-blind-safe trio (Okabe-Ito) for series that must stay distinguishable with red-green
# colour blindness: analytic, benchmark and real in the cost model.
CB_BLUE, CB_ORANGE, CB_PURPLE = "#0072B2", "#E69F00", "#CC79A7"

# The split a curve belongs to has the same colour on every chart of the dashboard.
SPLIT_COLORS = {"train": CATEGORICAL[0], "val": CATEGORICAL[1], "test": CATEGORICAL[4]}
_SPLIT_BY_NAME = {"train": "train", "val": "val", "validation": "val", "test": "test"}

# Run status (text with a dot, never an icon). Keys are the derived states of
# ``events_reader`` plus "unknown". Colours: Primer accent, success, danger and attention.
STATUS = {
    "running": ("Running", "#0969DA"),
    "completed": ("Finished", "#1A7F37"),
    "early_stopped": ("Early stopped", "#1A7F37"),
    "failed": ("Failed", "#D1242F"),
    "interrupted": ("Interrupted", "#9A6700"),
    "stalled": ("Stalled", "#9A6700"),
    "waiting": ("Waiting", "#59636E"),
    "unknown": ("Unknown", "#59636E"),
}

_FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
_RUN_COLORS_KEY = "_run_colors"
_fallback_registry: dict[str, int] = {}


def split_color(name: str) -> str | None:
    """Colour of a split from a trace name ('Train', 'Val', 'Validation', 'Test'), else None."""
    key = _SPLIT_BY_NAME.get(str(name).strip().lower())
    return SPLIT_COLORS[key] if key else None


def status_label(state: str) -> str:
    return STATUS.get(state, STATUS["unknown"])[0]


def status_color(state: str) -> str:
    return STATUS.get(state, STATUS["unknown"])[1]


def status_text(state: str) -> str:
    """Status for a table cell: a dot and the name (``st.dataframe`` colours it by ``style_status``)."""
    return f"● {status_label(state)}"


def status_html(state: str) -> str:
    """Status as HTML for ``st.markdown(..., unsafe_allow_html=True)``: coloured dot and text."""
    return f"<span class='pv-status'><i style='background:{status_color(state)}'></i>{status_label(state)}</span>"


def style_status(value: str) -> str:
    """``Styler`` cell function: colours a ``status_text`` value."""
    for state in STATUS:
        if value == status_text(state):
            return f"color: {status_color(state)}; font-weight: 500"
    return ""


def assign_run_color(registry: dict[str, int], run_id: str) -> str:
    """Colour of ``run_id`` in ``registry`` (order of first appearance, cyclic palette)."""
    if run_id not in registry:
        registry[run_id] = len(registry)
    return CATEGORICAL[registry[run_id] % len(CATEGORICAL)]


def run_color(run_id: str) -> str:
    """Stable colour of a run across every view and page of the session."""
    try:
        registry = st.session_state.setdefault(_RUN_COLORS_KEY, {})
    except Exception:           # outside a script run (tests, scripts)
        registry = _fallback_registry
    return assign_run_color(registry, str(run_id))


def current_mode() -> str:
    """'dark' or 'light' as the native Streamlit theme currently resolves."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


# ── Plotly template ─────────────────────────────────────────────────────────────
def register_plotly_template(mode: str = "light") -> None:
    """Template ``tfg``: flat, 1 px gridlines, muted 11 px ticks, horizontal legend on top."""
    t = _MODES["dark" if mode == "dark" else "light"]
    axis = {
        "gridcolor": t["grid"], "linecolor": t["line"], "zeroline": False, "ticks": "outside",
        "tickcolor": t["line"], "ticklen": 4, "gridwidth": 1,
        "title": {"font": {"size": 12, "color": t["muted"]}},
        "tickfont": {"size": 11, "color": t["muted"]},
    }
    tmpl = go.layout.Template()
    tmpl.layout = go.Layout(
        font={"family": _FONT, "size": 12, "color": t["ink"]},
        title={"font": {"size": 13, "color": t["ink"]}, "x": 0, "xanchor": "left",
               "pad": {"b": 6}},
        paper_bgcolor=t["paper"], plot_bgcolor=t["paper"],
        colorway=CATEGORICAL,
        margin={"l": 56, "r": 20, "t": 40, "b": 42},
        xaxis=axis, yaxis=axis,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "right", "x": 1,
                "font": {"size": 11}, "bgcolor": "rgba(0,0,0,0)"},
        hoverlabel={"font": {"family": _FONT, "size": 12}, "bgcolor": t["paper"],
                    "bordercolor": t["border"]},
        colorscale={"sequential": SEQUENTIAL, "diverging": DIVERGING},
    )
    tmpl.data.scatter = [go.Scatter(line={"width": 1.8}, marker={"size": 6})]
    tmpl.data.bar = [go.Bar(marker={"line": {"width": 0}})]
    pio.templates["tfg"] = tmpl
    pio.templates.default = "tfg"


register_plotly_template()


# ── CSS ─────────────────────────────────────────────────────────────────────────
# Only what the native theme does not cover. Colours come from ``currentColor`` so the same
# rules work in light and dark mode.
_CSS = """
<style>
  .block-container { padding-top: 2rem; padding-left: 2rem; padding-right: 2rem; max-width: 1400px; }

  /* Sidebar: narrower than the default and resizable by hand. */
  [data-testid="stSidebar"] { min-width: 300px; }
  [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.6rem; }
  [data-testid="stSidebar"] .nav-link i, [data-testid="stSidebar"] i.bi { display: none !important; }

  /* Cards: 1 px border, 6 px radius, no shadow. */
  [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 6px !important; box-shadow: none !important; }

  /* Tabs: thin underline. */
  [data-baseweb="tab-list"] { overflow-x: auto; flex-wrap: nowrap; gap: 0;
    border-bottom: 1px solid color-mix(in srgb, currentColor 15%, transparent); }
  [data-baseweb="tab"] { white-space: nowrap; font-size: 0.875rem; padding: 0.4rem 0.85rem; min-width: unset; }

  /* Metric widgets: sentence-case labels, tabular figures. */
  [data-testid="stMetricLabel"] { text-transform: none; letter-spacing: 0; }
  [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }

  /* KPI strip. */
  .kpi-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); margin: 0.25rem 0 0.75rem;
    border: 1px solid color-mix(in srgb, currentColor 18%, transparent); border-radius: 6px; overflow: hidden; }
  .kpi { padding: 0.55rem 0.8rem; border-right: 1px solid color-mix(in srgb, currentColor 18%, transparent); min-width: 0; }
  .kpi:last-child { border-right: none; }
  .kpi .l { font-size: 0.75rem; opacity: 0.7; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .kpi .v { font-size: 1.25rem; font-weight: 600; line-height: 1.3; font-variant-numeric: tabular-nums; white-space: nowrap; }

  /* Status: coloured dot and text. */
  .pv-status i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }

  /* Compact metadata row. */
  .pv-meta { display: flex; flex-wrap: wrap; gap: 0.35rem 0.5rem; font-size: 0.8rem; margin: 0 0 0.6rem; }
  .pv-meta span { opacity: 0.65; margin-left: 1rem; }
  .pv-meta span:first-child { margin-left: 0; }

  /* Active run in the sidebar. */
  .pv-active { font-size: 0.8rem; line-height: 1.3; padding: 0.4rem 0.6rem; border-radius: 4px;
    border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
    background: color-mix(in srgb, currentColor 5%, transparent); word-break: break-word; margin-bottom: 0.4rem; }

  /* Alerts. */
  .pv-alert { padding: 0.5rem 0.75rem; margin-bottom: 0.4rem; border-radius: 4px; border-left: 3px solid; font-size: 0.875rem;
    background: color-mix(in srgb, currentColor 4%, transparent); }
  .pv-alert b { display: block; }
  .pv-alert span { opacity: 0.8; }
</style>
"""


def inject_css() -> None:
    """Injects the app's CSS once per run (call after ``st.set_page_config``)."""
    st.markdown(_CSS, unsafe_allow_html=True)


# ── Small HTML helpers shared by the pages ──────────────────────────────────────
def kpi_strip(items: list[tuple[str, str]]) -> None:
    """One row of stat cards: short label, large tabular value."""
    cells = "".join(
        f"<div class='kpi'><div class='l'>{label}</div><div class='v'>{value}</div></div>"
        for label, value in items)
    st.markdown(f"<div class='kpi-strip'>{cells}</div>", unsafe_allow_html=True)


def alert_html(level: str, title: str, detail: str) -> str:
    """Alert block: bold title and one detail line, left border in the level's colour."""
    color = BAD if level == "critical" else "#9A6700"
    return (f"<div class='pv-alert' style='border-left-color:{color}'><b>{title}</b>"
            f"<span>{detail}</span></div>")
