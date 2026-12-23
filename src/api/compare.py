"""Página Compare de la API: reutiliza ``src/views/compare_*`` y ``src/runs/seed_agg`` y la
deja en el formato de ``*_schemas.py``. Solo lee ``logs/``.

Los ids de los runs vienen de la query (``?runs=a,b,c``): cada uno se valida con la expresión
regular de ``service.valid_run_id`` y se busca en el registro ya descubierto; nunca forma parte de
una ruta. Un dataset cada vez (su métrica principal es la vara común) y hasta ``MAX_RUNS`` runs.
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.analysis.config_diff import (
    diff_settings, is_complete, run_config, run_environment, split_paths,
)
from src.api import compare_schemas
from src.machine import DEFAULT_DATASET
from src.run_manifest import read_config_line, read_manifest
from src.api.service import RunStore, _num, state_label, valid_run_id
from src.views.compare_headline import (
    Entry, Paired, basis_of, compare_sentence, held_out_values, load_paired, paired_paths,
    pred_paths, series_entries,
)
from src.views.compare_perclass import last_epoch_f1, never_detected, perclass_matrix
from src.views.compare_speedup import (
    DISTRIBUTED_MODES, HETERO_NOTE, MODEL_PARALLEL_NOTE, PREDICTION_TOLERANCE, baseline_rank,
    is_plain_ddp, note_text, predicted_2gpu_speedup, speedup_notes,
)
from src.views.compare_summary import column_label, summary_frame, table_layout
from src.i18n import cat, get_lang, tr
from src.views.compare_tables import METRIC_LABELS, best_per_row, metric_matrix
from src.runs.eval_parser import parse_eval_csv
from src.runs.log_parser import load_epoch_frame
from src.runs.run_details import flatten_config
from src.runs.run_meta import F1, MetricInfo, resolve_metric
from src.runs.run_registry import RunInfo, discover_benchmark_csvs
from src.runs.run_status import run_state
from src.runs.seed_agg import Series, build_series, curve_band, group_runs

MAX_RUNS = 12
_CONFIG = "config"
_DATA_NAME = "data.name"
_WORKERS = (1, 2, 4, 8)
_MAX_CACHED = 32
_CURVE_ORDER = ("val_loss", "val_f1", "train_f1", "train_loss", "val_prec", "val_rec", "val_auc",
                "val_qwk")
_CURVE_NAMES = {
    "val_loss": "Validation loss", "train_loss": "Training loss", "train_f1": "Training F1",
    "epoch_time": "Epoch time (s)", "energy_train_wh": "Training energy per epoch (Wh)",
    "energy_eval_wh": "Evaluation energy per epoch (Wh)", "power_train_w": "Training power (W)",
}
_CURVE_NAMES_ES = {
    "Validation loss": "Pérdida de validación", "Training loss": "Pérdida de entrenamiento",
    "Training F1": "F1 de entrenamiento", "Epoch time (s)": "Tiempo por época (s)",
    "Training energy per epoch (Wh)": "Energía de entrenamiento por época (Wh)",
    "Evaluation energy per epoch (Wh)": "Energía de evaluación por época (Wh)",
    "Training power (W)": "Potencia de entrenamiento (W)",
}
_LOWER_IS_BETTER = ("val_loss", "train_loss", "epoch_time", "energy_train_wh", "energy_eval_wh",
                    "power_train_w")


class BadSelection(ValueError):
    """The runs asked for cannot be compared (422): bad id, none, too many, or several datasets."""


class UnknownRun(LookupError):
    """A well-formed id that is not in the registry (404)."""


# ── Selection ──────────────────────────────────────────────────────────────────────────────

def resolve_runs(store: RunStore, raw: str) -> list[RunInfo]:
    """The runs of ``?runs=a,b,c`` in that order, without repeats. Every id is checked against the
    registry; they must be 1 to ``MAX_RUNS`` and of one dataset."""
    ids = list(dict.fromkeys(x.strip() for x in raw.split(",") if x.strip()))
    if not ids:
        raise BadSelection(tr("Select at least one run.", "Seleccionar al menos un run."))
    if len(ids) > MAX_RUNS:
        raise BadSelection(tr("Compare at most {n} runs.", "Comparar como máximo {n} runs.", n=MAX_RUNS))
    runs = []
    for run_id in ids:
        if not valid_run_id(run_id):
            raise BadSelection(tr("Not a run id.", "No es el id de un run."))
        run = store.get(run_id)
        if run is None:
            raise UnknownRun(tr("Run not found", "Run no encontrado"))
        runs.append(run)
    if len({r.dataset for r in runs}) > 1:
        raise BadSelection(tr("Compare runs of one dataset: each has its own main metric.",
                              "Comparar runs de un solo dataset: cada uno tiene su propia métrica principal."))
    return runs


def _stamp(runs: Sequence[RunInfo]) -> tuple:
    """Versions of every file the comparison reads (a change in any of them invalidates it)."""
    out = []
    for r in runs:
        paths = [r.log_path, r.manifest_path, r.epoch_csv_path, r.perclass_csv_path, *r.test_csv_paths]
        paths += list(pred_paths(Series("", [r], [])) or ())
        out.append(tuple(_mtime(Path(p)) for p in paths if p is not None))
    return tuple(out)


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


_cache: OrderedDict[tuple, object] = OrderedDict()
_lock = threading.Lock()


def _cached(key: tuple, build):
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    value = build()
    with _lock:
        _cache[key] = value
        while len(_cache) > _MAX_CACHED:
            _cache.popitem(last=False)
    return value


# ── Pieces ─────────────────────────────────────────────────────────────────────────────────

def _fmt_duration(seconds: float) -> str:
    """'45 s', '32 min', '1 h 05 min' (the frontend's ``fmtDuration``)."""
    if seconds < 60:
        return f"{round(seconds)} s"
    total = round(seconds / 60)
    return f"{total} min" if total < 60 else f"{total // 60} h {total % 60:02d} min"


def _epoch_frames(runs: Sequence[RunInfo]) -> dict[str, pd.DataFrame]:
    """The epoch table of every run (by ``run_id``), with the training energy in Wh as well."""
    out = {}
    for r in runs:
        df = load_epoch_frame(str(r.log_path), str(r.epoch_csv_path) if r.epoch_csv_path else None)
        if "energy_train_j" in df.columns:        # the log reports Joules: Wh like the eval energy
            df = df.assign(energy_train_wh=df["energy_train_j"] / 3600.0)
        out[r.run_id] = df
    return out


def _has(df: pd.DataFrame, column: str) -> bool:
    return column in df.columns and bool(df[column].notna().any())


def _metric_of(pool: Sequence[RunInfo], runs: Sequence[RunInfo],
               frames: dict[str, pd.DataFrame]) -> tuple[MetricInfo, MetricInfo]:
    """The dataset's main metric (that of its newest run) and the one the page compares on: the
    same, unless some selected run did not log it (then F1 for all, so the numbers stay
    comparable)."""
    test_metric = metric = pool[0].main_metric
    if any(resolve_metric(metric, frames[r.run_id]) is F1 and metric is not F1 for r in runs):
        metric = F1
    return metric, test_metric


@lru_cache(maxsize=64)
def _paired(paths_a: tuple[str, ...], paths_b: tuple[str, ...], stamp: tuple) -> Paired | None:
    """Bootstrap of A minus B (``stamp``: the files' mtimes, so a rewritten file is read again)."""
    return load_paired(paths_a, paths_b)


def _paired_for(series: Sequence[Series], entries: Sequence[Entry]) -> Paired | None:
    paths = paired_paths(series, entries)
    if paths is None:
        return None
    return _paired(paths[0], paths[1], tuple(_mtime(Path(p)) for p in paths[0] + paths[1]))


def _headline(series: Sequence[Series], entries: list[Entry], metric: MetricInfo,
              test_metric: MetricInfo) -> compare_schemas.CompareHeadline | None:
    paired = _paired_for(series, entries)
    text = compare_sentence(entries, metric.name, paired, test_metric.name)
    if not text:
        return None
    # The same sentence with a placeholder for each series, so the page can name them itself.
    holes = [replace(e, label=f"{{s{i}}}") for i, e in enumerate(entries)]
    template = compare_sentence(holes, metric.name, paired, test_metric.name)
    return compare_schemas.CompareHeadline(
        text=text, template=template, basis=basis_of(entries),
        paired=None if paired is None else compare_schemas.ComparePaired(
            diff=paired.diff, lo=paired.lo, hi=paired.hi, metric=paired.metric))


def _table(series: list[Series], entries: list[Entry], metric: MetricInfo,
           test_metric: MetricInfo) -> compare_schemas.CompareTable:
    frame = summary_frame(series, metric, entries, test_metric,
                          status=state_label,
                          duration=_fmt_duration)
    layout = table_layout(frame, [e.time_s for e in entries])
    return compare_schemas.CompareTable(
        columns=[compare_schemas.CompareColumn(key=name, label=column_label(name), result=result,
                                       identical=identical, empty=empty, best=sorted(best))
                 for name, result, identical, empty, best in layout],
        rows=[[str(v) for v in row] for row in frame.itertuples(index=False)])


def _metrics(series: list[Series], metric: MetricInfo) -> list[compare_schemas.CompareMetricRow]:
    matrix = metric_matrix(series, metric)
    if matrix.empty:
        return []
    best = best_per_row(matrix)
    labels = list(matrix.columns)
    return [compare_schemas.CompareMetricRow(
        name=str(name), values=[_num(v) for v in row],
        best=labels.index(best[name]) if name in best else None)
        for name, row in matrix.iterrows()]


def _curve_columns(series: Sequence[Series], metric: MetricInfo) -> list[str]:
    """Columns of the epoch table that can be drawn: the main metric first, then the others that
    some run logged, the epoch time and (when measured) the energy."""
    dfs = [d for s in series for d in s.dfs]
    energy = [c for c in ("energy_train_wh", "energy_eval_wh", "power_train_w")
              if any(_has(d, c) for d in dfs)]
    columns = ([metric.column]
               + [c for c in _CURVE_ORDER if c != metric.column and any(_has(d, c) for d in dfs)]
               + ["epoch_time"] + energy)
    return [c for c in columns if any(_has(d, c) for d in dfs)]


def _curve(index: int, s: Series, column: str) -> compare_schemas.CompareCurve | None:
    """One series of a curve set: a single run's values, or the per-epoch mean and standard
    deviation over the seeds of a group."""
    if s.n == 1:
        df = s.dfs[0]
        if "epoch" not in df.columns or not _has(df, column):
            return None
        rows = df[["epoch", column]].dropna(subset=["epoch"])
        return compare_schemas.CompareCurve(series=index, epochs=[int(e) for e in rows["epoch"]],
                                    mean=[_num(v) for v in rows[column]])
    band = curve_band(s.dfs, column)
    if band.empty or not band["mean"].notna().any():
        return None
    return compare_schemas.CompareCurve(
        series=index, epochs=[int(e) for e in band["epoch"]], mean=[_num(v) for v in band["mean"]],
        std=[_num(v) for v in band["std"]], n=[int(v) for v in band["n"]])


def _curve_sets(series: list[Series], metric: MetricInfo) -> list[compare_schemas.CompareCurveSet]:
    out = []
    for column in _curve_columns(series, metric):
        curves = [c for i, s in enumerate(series) if (c := _curve(i, s, column)) is not None]
        if not curves:
            continue
        name = METRIC_LABELS.get(column)
        higher = None if column == "epoch_time" else column not in _LOWER_IS_BETTER
        label = (cat(_CURVE_NAMES[column], _CURVE_NAMES_ES) if column in _CURVE_NAMES
                 else tr("Validation {n}", "{n} de validación", n=name) if name else column)
        out.append(compare_schemas.CompareCurveSet(
            key=column, label=label,
            higher_is_better=higher, curves=curves))
    return out


def _energy(runs: Sequence[RunInfo], frames: dict[str, pd.DataFrame]) -> list[compare_schemas.CompareEnergy]:
    """Energy of each run split in training and evaluation (Wh), for the runs that measured it."""
    out = []
    for r in runs:
        df = frames[r.run_id]
        train = float(df["energy_train_wh"].dropna().sum()) if _has(df, "energy_train_wh") else 0.0
        evals = float(df["energy_eval_wh"].dropna().sum()) if _has(df, "energy_eval_wh") else 0.0
        if train or evals:
            out.append(compare_schemas.CompareEnergy(run_id=r.run_id, train_wh=train, eval_wh=evals))
    return out


def _perclass(runs: Sequence[RunInfo]) -> compare_schemas.ComparePerClass | None:
    """F1 per class at the last epoch of each run, for the runs that wrote a per-class CSV (two or
    more are needed to compare)."""
    f1: dict[str, pd.Series] = {}
    for r in runs:
        if r.perclass_csv_path is not None and Path(r.perclass_csv_path).exists():
            try:
                f1[r.run_id] = last_epoch_f1(r.perclass_csv_path)
            except (OSError, ValueError, KeyError):
                continue            # an unreadable CSV leaves the run out
    if len(f1) < 2:
        return None
    mat = perclass_matrix(f1)
    if mat.empty:
        return None
    return compare_schemas.ComparePerClass(
        classes=[str(c) for c in mat.index], run_ids=list(mat.columns),
        f1=[[_num(v) for v in row] for row in mat.itertuples(index=False)],
        never_detected=never_detected(mat))


def _setting(row) -> compare_schemas.CompareSetting:
    return compare_schemas.CompareSetting(key=row.key, values=list(row.values),
                                  unset=list(row.unset) or [False] * len(row.values))


def _settings(rows) -> list[compare_schemas.CompareSetting]:
    return [_setting(r) for r in rows]


TRACE = "trace"
_SPLIT, _OPTIONS = "split_block", ("micro_batches", "split_block")


def _launch_options(run: RunInfo, config: dict[str, str]) -> dict[str, str]:
    """What was chosen on the command line and is not in ``config``: how a model was split between
    GPUs (from the log line) and the trace. They leave ``config``: a run of another strategy does
    not have them at their default, it does not have them."""
    line = read_config_line(run.log_path)
    out = {TRACE: run.trace_mode}
    for key in _OPTIONS:
        value = config.pop(key, None) or line.get(key)
        if value:
            out[key] = value
    first, _, blocks = out.get(_SPLIT, "").partition("/")
    if first.isdigit() and blocks.isdigit() and 2 * int(first) == int(blocks):
        out[_SPLIT] = "auto"        # older logs wrote the half that "auto" picks
    return out


def settings_diff(runs: Sequence[RunInfo]) -> compare_schemas.CompareDiff:
    """What differs between the runs' configuration and environment (manifest, else the log line
    for the configuration; the environment only exists in the manifest). Only a manifest written
    by the run (``training`` or ``events``) has its whole configuration: a key it lacks was left at
    its *default*; one rebuilt from the log, or the log line itself, only says what it recorded."""
    manifests = [read_manifest(r.manifest_path) or {} for r in runs]
    configs = [run_config(m, flatten_config(m.get(_CONFIG) or {}), read_config_line(r.log_path))
               for m, r in zip(manifests, runs)]
    envs = [run_environment(m.get("env")) for m in manifests]
    complete = [is_complete(m) for m in manifests]
    for cfg, m, full in zip(configs, manifests, complete):
        if full:           # the dataset the code picks without ``data.name`` (the registry needs torch)
            cfg.setdefault(_DATA_NAME, DEFAULT_DATASET)
    options = [_launch_options(r, cfg) for r, cfg in zip(runs, configs)]
    others, paths = split_paths(configs)
    config, config_same, config_single = (
        a + b for a, b in zip(diff_settings(others, complete), diff_settings(options)))
    path_rows = [r for group in diff_settings(paths, complete) for r in group]
    env, env_same, env_single = diff_settings(envs)
    return compare_schemas.CompareDiff(
        config=_settings(config), environment=_settings(env),
        config_same=_settings(config_same), environment_same=_settings(env_same),
        config_single=_settings(config_single), environment_single=_settings(env_single),
        paths=_settings(path_rows))


def _run_ref(r: RunInfo, state: str) -> compare_schemas.CompareRun:
    return compare_schemas.CompareRun(
        id=r.run_id, started=r.started, model=r.model, parts=r.name_parts(), dataset=r.dataset,
        env=r.env, mode=r.mode, precision=r.precision or "fp32", state=state,
        state_label=state_label(state))


def _series_ref(s: Series) -> compare_schemas.CompareSeries:
    r = s.runs[0]
    return compare_schemas.CompareSeries(
        run_ids=[x.run_id for x in s.runs], n=s.n, seeds=s.seeds,
        parts=r.name_parts(with_seed=s.n == 1), model=r.model,
        started=r.started if s.n == 1 else "", label=s.label)


def _unique_labels(series: list[Series]) -> None:
    """Two series with the same label would share a column of the metric table: tell them apart."""
    seen: dict[str, int] = {}
    for s in series:
        seen[s.label] = seen.get(s.label, 0) + 1
        if seen[s.label] > 1:
            s.label = f"{s.label} #{seen[s.label]}"


# ── Views ──────────────────────────────────────────────────────────────────────────────────

def compare_view(store: RunStore, runs: Sequence[RunInfo], aggregate: bool | None
                 ) -> compare_schemas.CompareView:
    """Everything of the Compare page for ``runs`` (one dataset). ``aggregate`` None means
    "average the seeds when there are some"."""
    key = ("view", get_lang(), str(store.root), tuple(r.run_id for r in runs), aggregate, _stamp(runs))
    return _cached(key, lambda: _build_view(store, runs, aggregate))  # type: ignore[return-value]


def _build_view(store: RunStore, runs: Sequence[RunInfo], aggregate: bool | None
                ) -> compare_schemas.CompareView:
    dataset = runs[0].dataset
    pool = [r for r in store.runs() if r.dataset == dataset]
    frames = _epoch_frames(runs)
    metric, test_metric = _metric_of(pool, runs, frames)
    can_aggregate = any(len(g) > 1 for g in group_runs(list(runs)))
    aggregated = can_aggregate if aggregate is None else aggregate and can_aggregate
    series = build_series(list(runs), {r.label: frames[r.run_id] for r in runs}, aggregated)
    _unique_labels(series)
    tests = held_out_values(series, test_metric, parse_eval_csv)
    entries = series_entries(series, metric, tests)
    return compare_schemas.CompareView(
        dataset=dataset, metric_name=metric.name, test_metric_name=test_metric.name,
        can_aggregate=can_aggregate, aggregated=aggregated,
        runs=[_run_ref(r, run_state(r)) for r in runs],
        series=[_series_ref(s) for s in series],
        headline=_headline(series, entries, metric, test_metric),
        table=_table(series, entries, metric, test_metric),
        metrics=_metrics(series, metric), curve_sets=_curve_sets(series, metric),
        energy=_energy(runs, frames), perclass=_perclass(runs),
        diff=settings_diff(runs))


def speedup_view(store: RunStore, runs: Sequence[RunInfo], baseline: str | None
                 ) -> compare_schemas.SpeedupView:
    """Every selected run against one baseline: the epoch time over theirs. The default baseline
    is a single-GPU fp32 simple-trace run (the natural 1.00x); ``baseline`` is a run id."""
    key = ("speedup", get_lang(), str(store.root), tuple(r.run_id for r in runs), baseline, _stamp(runs))
    return _cached(key, lambda: _build_speedup(store, runs, baseline))  # type: ignore[return-value]


def _build_speedup(store: RunStore, runs: Sequence[RunInfo], baseline: str | None
                   ) -> compare_schemas.SpeedupView:
    frames = _epoch_frames(runs)
    timed = [(r, float(frames[r.run_id]["epoch_time"].dropna().mean())) for r in runs
             if _has(frames[r.run_id], "epoch_time")]
    if len(timed) < 2:
        return compare_schemas.SpeedupView(
            available=False, reason=tr("Speedup needs two selected runs with epoch timing.",
                                       "El speedup necesita dos runs seleccionados con tiempos por época."))
    ids = [r.run_id for r, _ in timed]
    if baseline is not None and baseline not in ids:
        raise BadSelection(tr("The baseline is not one of the selected runs with epoch timing.",
                              "La referencia no es uno de los runs seleccionados con tiempos por época."))
    base_r, base_t = (next(t for t in timed if t[0].run_id == baseline) if baseline
                      else max(timed, key=lambda t: baseline_rank(t[0])))

    def speed(t: float) -> float | None:
        s = base_t / t if t > 0 else math.nan
        return _num(s)

    rows = []
    for r, t in timed:
        sp = speed(t)
        is_base = r.run_id == base_r.run_id
        rows.append(compare_schemas.SpeedupRow(
            run_id=r.run_id, mean_epoch_s=t, speedup=sp, baseline=is_base,
            notes=[] if is_base or sp is None else speedup_notes(r, base_r, sp)))
    others = [(r, speed(t)) for r, t in timed if r.run_id != base_r.run_id]
    notes = []
    if any(r.mode == "model_parallel" for r, _ in others):
        notes.append(compare_schemas.SpeedupNote(level="info", text=note_text(MODEL_PARALLEL_NOTE)))
    if any(r.mode == "ddp_hetero" and sp is not None and sp < 1 for r, sp in others):
        notes.append(compare_schemas.SpeedupNote(level="warn", text=note_text(HETERO_NOTE)))

    prediction = None
    if base_r.mode == "single":
        for r, sp in others:
            if (is_plain_ddp(r) and r.model == base_r.model and r.env == base_r.env
                    and (r.precision or "fp32") == (base_r.precision or "fp32")):
                predicted = predicted_2gpu_speedup(discover_benchmark_csvs(store.root), r.env,
                                                   r.model)
                if predicted and sp:
                    err = (predicted - sp) / sp * 100
                    prediction = compare_schemas.SpeedupPrediction(
                        run_id=r.run_id, predicted=predicted, measured=sp, error_pct=err,
                        within=abs(err) <= PREDICTION_TOLERANCE)
                break           # the first comparable run, with or without a prediction

    scaling = None
    # Perfect scaling is drawn from the baseline, so only runs of its machine are placed on it.
    distributed = [(r, t) for r, t in timed if r.mode in DISTRIBUTED_MODES and r.env == base_r.env]
    if base_r.mode == "single" and distributed:
        scaling = compare_schemas.ScalingView(
            workers=list(_WORKERS), theoretical_min=[base_t / w / 60 for w in _WORKERS],
            points=[compare_schemas.ScalingPoint(run_id=r.run_id, workers=2, epoch_min=t / 60)
                    for r, t in distributed])
    return compare_schemas.SpeedupView(
        available=True, excluded=len(runs) - len(timed), baseline_id=base_r.run_id,
        candidates=ids, rows=rows, notes=notes, prediction=prediction, scaling=scaling)
