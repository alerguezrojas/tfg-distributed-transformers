"""Table of final values of the Compare page, without Streamlit: one row per series, results first
and then what each run was. Shared by the Streamlit tab and the API of the web v2.

Pure (pandas): the caller supplies how a state and a duration are shown, since those differ between
the two webs.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import pandas as pd

from src.web.compare_headline import Entry
from src.web.i18n import is_es, tr
from src.web.compare_tables import best_positions, hide_identical_columns
from src.web.run_meta import AUC, MetricInfo
from src.web.run_registry import RunInfo
from src.web.run_status import run_state
from src.web.seed_agg import Series, fmt_mean_std, run_numbers

DASH = "-"          # a value that does not exist (same text as ``runs_table.NO_VALUE``)
ENERGY = "Energy (kWh)"
# Result columns stay in the table even when every run has the same value.
RESULT_PREFIXES = ("Run", "Best val", "Final", "Test", "Train time", "Energy")


def precision_of(r: RunInfo) -> str:
    """Runs without a precision marker predate the selector: fp32."""
    return r.precision or "fp32"


def hms_text(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h {rem // 60}m"


def cell(values: list[float], digits: int = 3) -> str:
    """'0.722' for one run, '0.722 ± 0.011' for several (strings: one dtype for Arrow)."""
    return fmt_mean_std(values, digits)


def epochs_cell(values: list[float]) -> str:
    """An epoch count: a plain integer for one run, 'mean ± std' for several."""
    return str(int(values[0])) if len(values) == 1 else cell(values, 1)


def duration_cell(seconds: list[float], fmt: Callable[[float], str] = hms_text) -> str:
    """Mean training time of the series, with '(mean)' when it averages several runs."""
    vals = [s for s in seconds if isinstance(s, (int, float)) and not math.isnan(s)]
    if not vals:
        return DASH
    return fmt(sum(vals) / len(vals)) + ("" if len(vals) == 1 else tr(" (mean)", " (media)"))


def optional(value: float | None, digits: int = 3) -> str:
    return DASH if value is None else f"{value:.{digits}f}"


def same(values: list) -> str:
    """The value shared by every run of the series; the distinct ones joined otherwise."""
    shown = sorted({str(v) for v in values if v not in (None, "")})
    return "/".join(shown) if shown else DASH


def series_state(s: Series) -> str:
    """State of a series: its run's, or for a seed group the first one that is not finished."""
    states = [run_state(r) for r in s.runs]
    return next((x for x in states if x != "completed"), "completed")


def summary_frame(series: list[Series], metric: MetricInfo, entries: list[Entry] | None = None,
                  test_metric: MetricInfo | None = None,
                  status: Callable[[str], str] = lambda state: state,
                  duration: Callable[[float], str] = hms_text) -> pd.DataFrame:
    """One row per series: results first (the metric must stay in view), then what the
    run was (hyperparameters). Several runs give the mean ± std of every numeric column.
    ``entries`` (one per series) add the test value and the energy; ``status`` and ``duration``
    say how a state and a time in seconds are written."""
    entries = entries or [Entry(s.label) for s in series]
    show_auc = metric.key != AUC.key and any(
        "val_auc" in d.columns and d["val_auc"].notna().any() for s in series for d in s.dfs)
    rows = []
    for s, entry in zip(series, entries):
        nums = [run_numbers(d, metric.column) for d in s.dfs]
        metas = [r.meta for r in s.runs if r.meta]
        auc_best = [run_numbers(d, AUC.column).get("best") for d in s.dfs]
        rows.append({
            "Run": (s.runs[0].short_name() if s.n == 1
                    else f"{s.runs[0].short_name(with_seed=False)} ×{s.n}"),
            "Status": status(series_state(s)),
            "Started": s.runs[0].started if s.n == 1 else "-",
            "Env": s.runs[0].env,
            "Dataset": s.runs[0].dataset,
            f"Best val {metric.name}": cell([n["best"] for n in nums if "best" in n]),
            "Best epoch": epochs_cell([n["best_epoch"] for n in nums if "best_epoch" in n]),
            f"Final {metric.name}": cell([n["final"] for n in nums if "final" in n]),
            **({"Best val AUC": cell([a for a in auc_best if a is not None])}
               if show_auc else {}),
            f"Test {(test_metric or metric).name}": optional(entry.test),
            "Seeds": ", ".join(str(x) for x in s.seeds) if s.seeds else DASH,
            "Epochs": epochs_cell([n["epochs"] for n in nums if "epochs" in n]),
            # Sum of the epoch times (train + validation): inspection, checkpoints and setup are
            # left out, so it is shorter than the wall-clock duration of the Runs table.
            "Train time": duration_cell([n["duration_s"] for n in nums if "duration_s" in n],
                                      duration),
            ENERGY: optional(entry.energy_kwh),
            "Model": (s.runs[0].model or DASH).replace("_patch16_224", ""),
            "Strategy": s.runs[0].mode,
            "Precision": precision_of(s.runs[0]),
            "Loss": same([m.effective_loss for m in metas]),
            "Providers": same([m.providers_label for m in metas]),
            "Color jitter": same([m.color_jitter for m in metas if m.color_jitter]),
            "Input (px)": same([m.img_size for m in metas]),
            "Batch": same([m.batch_size for m in metas]),
            "LR": same([m.lr for m in metas]),
            "Train and val": same([tr("{a} and {b}", "{a} y {b}", a=m.n_train, b=m.n_val)
                                   for m in metas if m.n_train]),
        })
    return pd.DataFrame(rows)


_COLUMN_ES = {
    "Status": "Estado", "Started": "Inicio", "Env": "Entorno", "Best epoch": "Mejor época",
    "Seeds": "Semillas", "Epochs": "Épocas", "Train time": "Tiempo de entrenamiento",
    ENERGY: "Energía (kWh)", "Model": "Modelo", "Strategy": "Estrategia",
    "Precision": "Precisión", "Loss": "Pérdida", "Providers": "Proveedores",
    "Input (px)": "Entrada (px)", "Train and val": "Entrenamiento y validación",
}


def column_label(key: str) -> str:
    """Header of a column of :func:`summary_frame` in the language of the request. The key is the
    stable name (English); the metric columns are ``Best val X``, ``Final X`` and ``Test X``."""
    if not is_es():
        return key
    for prefix, text in (("Best val ", "Mejor {} de validación"), ("Final ", "{} final"),
                         ("Test ", "{} de test")):
        if key.startswith(prefix):
            return text.format(key[len(prefix):])
    return _COLUMN_ES.get(key, key)


def is_empty(column: pd.Series) -> bool:
    """A result column nobody has a value for (no test evaluation, no energy measured)."""
    return bool((column == DASH).all())


def protected(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith(RESULT_PREFIXES)]


def table_layout(frame: pd.DataFrame, durations: Sequence[float | None]
                 ) -> list[tuple[str, bool, bool, bool, set[int]]]:
    """What the page needs of each column of ``frame``: ``(name, is a result, identical in every
    row, empty, rows holding the best value)``. A column is *identical* when
    :func:`hide_identical_columns` would drop it, and *empty* when it is a result column that
    nobody has a value for."""
    keep = set(hide_identical_columns(frame, protect=protected(frame)).columns)
    results = set(protected(frame))
    best = best_positions(frame, durations)
    return [(c, c in results, c not in keep, c in results and is_empty(frame[c]),
             best.get(c, set())) for c in frame.columns]
