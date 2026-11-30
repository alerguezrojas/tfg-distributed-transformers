"""Compare: summary."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src.web.compare_headline import Entry
from src.web.compare_tables import best_positions, hide_identical_columns
from src.web.run_meta import AUC, MetricInfo
from src.web.run_status import run_state
from src.web.runs_table import NO_VALUE
from src.web.seed_agg import Series, fmt_mean_std, run_numbers
from src.web.tabs.comparison._common import _prec
from src.web.ui import theme
from src.web.ui.charts import _dl_csv
from src.web.ui.helpers import _dur_str

_DASH = "-"
_ENERGY = "Energy (kWh)"
# Result columns stay in the table even when every run has the same value.
_RESULT_PREFIXES = ("Run", "Best val", "Final", "Test", "Duration", "Energy")
_BEST_STYLE = f"font-weight: 700; color: {theme.GOOD}"


def _cell(values: list[float], digits: int = 3) -> str:
    """'0.722' for one run, '0.722 ± 0.011' for several (strings: one dtype for Arrow)."""
    return fmt_mean_std(values, digits)


def _epochs_cell(values: list[float]) -> str:
    """An epoch count: a plain integer for one run, 'mean ± std' for several."""
    return str(int(values[0])) if len(values) == 1 else _cell(values, 1)


def _hms(seconds: list[float]) -> str:
    vals = [s for s in seconds if isinstance(s, (int, float)) and not math.isnan(s)]
    if not vals:
        return _DASH
    mean = sum(vals) / len(vals)
    return _dur_str(mean) + ("" if len(vals) == 1 else " (mean)")


def _optional(value: float | None, digits: int = 3) -> str:
    return NO_VALUE if value is None else f"{value:.{digits}f}"


def _same(values: list) -> str:
    """The value shared by every run of the series; the distinct ones joined otherwise."""
    shown = sorted({str(v) for v in values if v not in (None, "")})
    return "/".join(shown) if shown else _DASH


def _series_state(s: Series) -> str:
    """State of a series: its run's, or for a seed group the first one that is not finished."""
    states = [run_state(r) for r in s.runs]
    return next((x for x in states if x != "completed"), "completed")


def summary_frame(series: list[Series], metric: MetricInfo, entries: list[Entry] | None = None,
                  test_metric: MetricInfo | None = None) -> pd.DataFrame:
    """One row per series: results first (the metric must stay in view), then what the
    run was (hyperparameters). Several runs give the mean ± std of every numeric column.
    ``entries`` (one per series) add the test value and the energy."""
    entries = entries or [Entry(s.label) for s in series]
    show_auc = metric.key != AUC.key and any(
        "val_auc" in d.columns and d["val_auc"].notna().any() for s in series for d in s.dfs)
    rows = []
    for s, entry in zip(series, entries):
        nums = [run_numbers(d, metric.column) for d in s.dfs]
        metas = [r.meta for r in s.runs if r.meta]
        auc_best = [run_numbers(d, AUC.column).get("best") for d in s.dfs]
        row = {
            "Run": (s.runs[0].short_name() if s.n == 1
                    else f"{s.runs[0].short_name(with_seed=False)} \u00d7{s.n}"),
            "Status": theme.status_text(_series_state(s)),
            "Started": s.runs[0].started if s.n == 1 else "-",
            "Env": s.runs[0].env,
            "Dataset": s.runs[0].dataset,
            f"Best val {metric.name}": _cell([n["best"] for n in nums if "best" in n]),
            "Best epoch": _epochs_cell([n["best_epoch"] for n in nums if "best_epoch" in n]),
            f"Final {metric.name}": _cell([n["final"] for n in nums if "final" in n]),
            **({"Best val AUC": _cell([a for a in auc_best if a is not None])}
               if show_auc else {}),
            f"Test {(test_metric or metric).name}": _optional(entry.test),
            "Seeds": ", ".join(str(x) for x in s.seeds) if s.seeds else _DASH,
            "Epochs": _epochs_cell([n["epochs"] for n in nums if "epochs" in n]),
            "Duration": _hms([n["duration_s"] for n in nums if "duration_s" in n]),
            _ENERGY: _optional(entry.energy_kwh),
            "Model": (s.runs[0].model or _DASH).replace("_patch16_224", ""),
            "Strategy": s.runs[0].mode,
            "Precision": _prec(s.runs[0]),
            "Loss": _same([m.effective_loss for m in metas]),
            "Providers": _same([m.providers_label for m in metas]),
            "Color jitter": _same([m.color_jitter for m in metas if m.color_jitter]),
            "Input (px)": _same([m.img_size for m in metas]),
            "Batch": _same([m.batch_size for m in metas]),
            "LR": _same([m.lr for m in metas]),
            "Train and val": _same([f"{m.n_train} and {m.n_val}" for m in metas if m.n_train]),
        }
        rows.append(row)
    return pd.DataFrame(rows)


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


def _empty(column: pd.Series) -> bool:
    """A result column nobody has a value for (no test evaluation, no energy measured)."""
    return bool((column == NO_VALUE).all())


def _protected(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith(_RESULT_PREFIXES)]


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
