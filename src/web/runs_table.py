"""Rows of the Runs table and the comparison with the best run of a dataset (pure: no Streamlit calls).

``table_rows`` turns runs and their :class:`~src.web.run_summary.RunSummary` into the dicts the
page shows; ``comparison_line`` says how a run stands against the best of its dataset in one
sentence. The datasets are never mixed: each is compared with its own main metric.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.web.run_summary import RunSummary
from src.web.ui import theme

NO_VALUE = "-"
_DATASET_TITLES = {"panda": "PANDA", "bigearthnet": "BigEarthNet"}
_SECONDS_PER_MINUTE = 60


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


def table_rows(runs: Sequence, summaries: Mapping[str, RunSummary]) -> list[dict]:
    """One row per run, keyed by the run's timestamp in ``summaries``."""
    rows = []
    for r in runs:
        s = summaries[r.timestamp]
        rows.append({
            "Run": run_title(r), "Dataset": r.dataset, "Env": r.env,
            "Status": theme.status_text(s.state), "Metric": s.metric_name,
            "Best val": _value(s.best), "Test": _value(s.test),
            "Duration": duration_text(s.duration_s), "Summary": s.verdict.headline,
        })
    return rows


def _scored(runs, summaries, dataset: str, field: str, metric_name: str) -> list:
    """(value, run) of the dataset's runs that have ``field`` measured with ``metric_name``."""
    out = []
    for r in runs:
        s = summaries.get(r.timestamp)
        value = getattr(s, field, None) if s is not None else None
        if r.dataset == dataset and value is not None and s.metric_name == metric_name:
            out.append((value, r))
    return out


def comparison_line(run, summary: RunSummary, runs: Sequence,
                    summaries: Mapping[str, RunSummary]) -> str | None:
    """'0.012 below the best PANDA run on test (vit_base ...)', or None without a rival.

    Compares the test value when the run has one (against the best test of its dataset), else the
    best validation value. Only runs scored with the same metric count."""
    field = "test" if summary.test is not None else "best"
    mine = getattr(summary, field)
    if mine is None:
        return None
    pool = _scored(runs, summaries, run.dataset, field, summary.metric_name)
    others = [(v, r) for v, r in pool if r.timestamp != run.timestamp]
    if not others:
        return None
    top_value, top_run = max(others, key=lambda p: p[0])
    split = "test" if field == "test" else "validation"
    where = f"{dataset_title(run.dataset)} run on {split}"
    if mine >= top_value:
        return f"The best {where} so far, {mine - top_value:.3f} above the next ({top_run.short_name()})."
    return f"{top_value - mine:.3f} below the best {where} ({top_run.short_name()})."
