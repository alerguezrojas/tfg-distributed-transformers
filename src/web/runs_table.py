"""Rows of the Runs table and the comparison with the best run of a dataset (pure: no Streamlit calls).

``table_rows`` turns runs and their :class:`~src.web.run_summary.RunSummary` into the dicts the
page shows; ``comparison_line`` says how a run stands against the best of its dataset in one
sentence. The datasets are never mixed: each is compared with its own main metric.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from src.web.run_summary import RunSummary

NO_VALUE = "-"
_DATASET_TITLES = {"panda": "PANDA", "bigearthnet": "BigEarthNet"}
_SECONDS_PER_MINUTE = 60
_TIE = 0.0005                   # below this gap the three decimals shown are the same


def dataset_title(dataset: str) -> str:
    return _DATASET_TITLES.get(dataset, dataset)


def duration_text(seconds: float | None) -> str:
    """'45 s', '32 min', '1 h 05 min'; '-' when unknown."""
    if seconds is None:
        return NO_VALUE
    if seconds < _SECONDS_PER_MINUTE:
        return f"{round(seconds)} s"
    total = round(seconds / _SECONDS_PER_MINUTE)
    if total < _SECONDS_PER_MINUTE:
        return f"{total} min"
    return f"{total // _SECONDS_PER_MINUTE} h {total % _SECONDS_PER_MINUTE:02d} min"


def run_title(run) -> str:
    """Readable first column: what was trained and when ('vit_base, AMP (29 Nov 22:35)')."""
    return f"{run.short_name()} ({run.started})"


def _value(x: float | None) -> str:
    return NO_VALUE if x is None else f"{x:.3f}"


_EARLY_STOP = re.compile(r"early stopped at epoch \d+|parada temprana en la época \d+|"
                         r"stopped by its budget at epoch \d+|parado por su presupuesto en la época \d+")


def summary_text(s: RunSummary) -> str:
    """What the Summary column adds to the other columns: the verdict while the run is going or
    when it went wrong, and only the early stop of a finished run (its figures have columns)."""
    if s.state in ("completed", "early_stopped"):
        m = _EARLY_STOP.search(s.verdict.headline)
        return m.group(0).capitalize() if m else ""
    return s.verdict.headline


_DUPLICATE = " (same timestamp as a run in another folder)"


def table_rows(runs: Sequence, summaries: Mapping[str, RunSummary]) -> list[dict]:
    """One row per run, keyed by the run's id in ``summaries``."""
    from src.web.ui import theme      # Streamlit lives behind it: the API reads this module too
    rows = []
    for r in runs:
        s = summaries[r.run_id]
        rows.append({
            "Run": run_title(r), "Dataset": r.dataset, "Env": r.env,
            "Status": theme.status_text(s.state),
            "Summary": summary_text(s) + (_DUPLICATE if r.dup_tag else ""),
            "Metric": s.metric_name, "Best val": _value(s.best), "Test": _value(s.test),
            "Duration": duration_text(s.duration_s),
        })
    return rows


def _scored(runs, summaries, dataset: str, field: str, metric_name: str) -> list:
    """(value, run) of the dataset's runs that have ``field`` measured with ``metric_name``."""
    out = []
    for r in runs:
        s = summaries.get(r.run_id)
        value = getattr(s, field, None) if s is not None else None
        if r.dataset == dataset and value is not None and s.metric_name == metric_name:
            out.append((value, r))
    return out


def comparison_line(run, summary: RunSummary, runs: Sequence,
                    summaries: Mapping[str, RunSummary]) -> str | None:
    """'Best test QWK among the 2 PANDA runs evaluated here (0.021 above the next).', or '0.012
    below the best of the 3 PANDA runs evaluated here (vit_base ...).' None without a rival.

    Compares the test value when the run has one (against the best test of its dataset), else the
    best validation value. Only runs scored with the same metric count, and the sentence says how
    many they are: the dataset's best result may not be among the runs in ``logs/``."""
    field = "test" if summary.test is not None else "best"
    mine = getattr(summary, field)
    if mine is None:
        return None
    pool = _scored(runs, summaries, run.dataset, field, summary.metric_name)
    others = [(v, r) for v, r in pool if r.run_id != run.run_id]
    if not others:
        return None
    top_value, top_run = max(others, key=lambda p: p[0])
    split = "test" if field == "test" else "validation"
    group = f"the {len(pool)} {dataset_title(run.dataset)} runs" + (
        " evaluated here" if field == "test" else " here")
    if abs(mine - top_value) < _TIE:
        return f"Tied for best {split} {summary.metric_name} among {group}."
    if mine >= top_value:
        return (f"Best {split} {summary.metric_name} among {group} "
                f"({mine - top_value:.3f} above the next).")
    return f"{top_value - mine:.3f} below the best of {group} ({top_run.short_name()})."
