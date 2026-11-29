"""Compare: summary."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src.web.compare_tables import hide_identical_columns, leading_number
from src.web.run_meta import AUC, MetricInfo
from src.web.run_status import run_state
from src.web.seed_agg import Series, fmt_mean_std, run_numbers
from src.web.tabs.comparison._common import _prec
from src.web.ui import theme
from src.web.ui.charts import _dl_csv
from src.web.ui.helpers import _dur_str

_DASH = "-"
# Columns of the results table; the rest of the summary are the run's settings.
_LAST_RESULT_COLUMN = "Duration"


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


def _same(values: list) -> str:
    """The value shared by every run of the series; the distinct ones joined otherwise."""
    shown = sorted({str(v) for v in values if v not in (None, "")})
    return "/".join(shown) if shown else _DASH


def _series_state(s: Series) -> str:
    """State of a series: its run's, or for a seed group the first one that is not finished."""
    states = [run_state(r) for r in s.runs]
    return next((x for x in states if x != "completed"), "completed")


def split_summary(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(results, settings): the columns up to ``Duration``, and ``Run`` with the rest."""
    cols = list(frame.columns)
    cut = cols.index(_LAST_RESULT_COLUMN) + 1 if _LAST_RESULT_COLUMN in cols else len(cols)
    return frame[cols[:cut]], frame[["Run", *cols[cut:]]]


def summary_frame(series: list[Series], metric: MetricInfo) -> pd.DataFrame:
    """One row per series: results first (the metric must stay in view), then what the
    run was (hyperparameters). Several runs give the mean ± std of every numeric column."""
    show_auc = metric.key != AUC.key and any(
        "val_auc" in d.columns and d["val_auc"].notna().any() for s in series for d in s.dfs)
    rows = []
    for s in series:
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
            "Seeds": ", ".join(str(x) for x in s.seeds) if s.seeds else _DASH,
            "Epochs": _epochs_cell([n["epochs"] for n in nums if "epochs" in n]),
            "Duration": _hms([n["duration_s"] for n in nums if "duration_s" in n]),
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


def _style_results(df: pd.DataFrame, metric: MetricInfo):
    """Status coloured and best value of the main metric in bold."""
    best_col = f"Best val {metric.name}"
    nums = df[best_col].map(leading_number) if best_col in df.columns else pd.Series(dtype=float)
    top = nums.max() if len(nums) and nums.notna().any() else None
    styler = df.style.map(theme.style_status, subset=["Status"])
    if top is not None:
        styler = styler.apply(
            lambda col: ["font-weight: 700" if leading_number(v) == top else "" for v in col],
            subset=[best_col])
    return styler


def _summary_table(series: list[Series], metric: MetricInfo) -> None:
    """Results table and settings table of the selected series. Seed groups show mean ± std."""
    results, settings = split_summary(summary_frame(series, metric))
    n_agg = sum(1 for s in series if s.n > 1)
    st.markdown("#### Summary")
    if n_agg:
        st.caption(f"{n_agg} rows aggregate runs that differ only in the seed (mean ± sample std).")
    st.dataframe(
        _style_results(results, metric), width="stretch", hide_index=True,
        column_config={
            "Run": st.column_config.TextColumn("Run", width=220, pinned=True),
            "Status": st.column_config.TextColumn("Status", width="small"),
            "Started": st.column_config.TextColumn("Started", width="small"),
            "Env": st.column_config.TextColumn("Env", width="small"),
            "Dataset": st.column_config.TextColumn("Dataset", width="small"),
            f"Best val {metric.name}": st.column_config.TextColumn(
                f"Best val {metric.name}", width="small"),
        })

    st.markdown("#### Settings")
    hide = st.toggle("Hide identical columns", value=True, key="compare_hide_identical",
                     help="Shows only the settings that differ between the selected runs.")
    shown = hide_identical_columns(settings) if hide else settings
    if len(shown.columns) == 1:
        st.caption("All settings are identical across the selected runs.")
    else:
        st.dataframe(shown, width="stretch", hide_index=True,
                     column_config={"Run": st.column_config.TextColumn("Run", width=460, pinned=True)})
    _dl_csv(summary_frame(series, metric), "runs_comparison.csv", "Download comparison")
