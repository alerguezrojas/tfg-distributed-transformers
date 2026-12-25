"""Pestañas *Training* y *Log* de la página Run: ritmo, sistema y registro de un run.

Reutiliza la lógica pura de ``src/runs`` (``inspector_data``: ``system_frames``, ``energy_wh``,
``batch_performance``, ``diagnose_data_wait``; ``log_anomalies``) y solo lee ficheros ya
descubiertos en el ``RunInfo``: el id de la URL nunca forma parte de una ruta. Sin torch.
Las curvas por época (pérdidas, métricas de validación, test) salen de ``RunDetail``;
aquí solo va lo que no está en él.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.api import training_schemas
from src.api.service import _num
from src.runs.events_reader import RunState
from src.i18n import cat, tr
from src.runs.inspector_data import (
    batch_performance, diagnose_data_wait, energy_wh, epoch_performance, system_frames, unsampled_s,
)
from src.runs.log_anomalies import is_anomaly
from src.runs.run_meta import has_values
from src.runs.run_registry import RunInfo
from src.runs.size_limit import too_large_note

MAX_POINTS = 600            # samples per series of the System charts (longer ones are thinned)
MAX_BATCH_POINTS = 1500     # points of the per-batch chart
DEFAULT_LOG_LINES = 5000
MAX_LOG_LINES = 20000
_MAX_LINE_CHARS = 4000      # a progress bar rewriting itself can make one enormous line
_MAX_ANOMALIES = 5

# One sentence per view: the option that produces its data (or why there is none).
NEEDS_EPOCH = "No epoch has finished yet."
NEEDS_PACE = "Needs an epoch time or --layers batch-monitor."
NEEDS_SYSTEM = "Needs --trace with monitor.system_interval_s above 0."
NEEDS_BATCH = "Per batch: needs --layers batch-monitor."
_NEEDS_ES = {
    NEEDS_EPOCH: "Todavía no ha terminado ninguna época.",
    NEEDS_PACE: "Se necesita el tiempo por época o `--layers batch-monitor`.",
    NEEDS_SYSTEM: "Se necesita `--trace` con `monitor.system_interval_s` mayor que 0.",
    NEEDS_BATCH: "Por batch: se necesita `--layers batch-monitor`.",
}


def _needs(en: str) -> str:
    return cat(en, _NEEDS_ES)

_GPU_FIELDS = ("util_pct", "mem_used_mb", "power_w", "temp_c")
_HOST_FIELDS = ("cpu_pct", "ram_used_pct", "proc_cpu_pct", "proc_rss_mb")


def _thin(n: int, limit: int) -> list[int]:
    """At most ``limit`` evenly spaced indices of ``range(n)``, the first and last included."""
    if n <= limit:
        return list(range(n))
    idx = np.unique(np.linspace(0, n - 1, limit).round().astype(int))
    return [int(i) for i in idx]


def _col(df: pd.DataFrame, name: str, idx: Sequence[int]) -> list[float | None]:
    if name not in df.columns:
        return [None] * len(idx)
    values = df[name].to_numpy(dtype=float)
    return [_num(values[i]) for i in idx]


def _mean(values: pd.Series) -> float | None:
    return _num(values.mean()) if values.notna().any() else None


# ── Curves ─────────────────────────────────────────────────────────────────────────────────

def _curves(frame: pd.DataFrame, epochs: list[int]) -> training_schemas.TrainingCurves:
    """The epochs there are and, if the epoch table has an ``lr`` column, the LR of each one."""
    lr = None
    if has_values(frame, "lr") and "epoch" in frame.columns:
        by_epoch = {int(e): _num(v) for e, v in zip(frame["epoch"], frame["lr"]) if _num(e) is not None}
        lr = [by_epoch.get(e) for e in epochs]
    return training_schemas.TrainingCurves(available=bool(epochs), needs=_needs(NEEDS_EPOCH), epochs=epochs, lr=lr)


# ── Pace ───────────────────────────────────────────────────────────────────────────────────

def _epoch_times(state: RunState | None, frame: pd.DataFrame) -> dict[int, float]:
    """Seconds of each finished epoch: from the events, else from the epoch table."""
    out: dict[int, float] = {}
    if state is not None:
        for ev in state.epoch_ends:
            t, e = _num(ev.get("epoch_time_s")), _num(ev.get("epoch"))
            if t is not None and e is not None:
                out[int(e)] = t
    if not out and has_values(frame, "epoch_time") and "epoch" in frame.columns:
        for e, t in zip(frame["epoch"], frame["epoch_time"]):
            if _num(e) is not None and _num(t) is not None:
                out[int(e)] = float(t)
    return out


def _pace(state: RunState | None, frame: pd.DataFrame, batch_table: bool = False) -> training_schemas.TrainingPace:
    times = _epoch_times(state, frame)
    perf = epoch_performance(state.epoch_ends) if state is not None else pd.DataFrame()
    batches = batch_performance(state.batch_rows()) if state is not None else pd.DataFrame()
    if not times and perf.empty and batches.empty:
        return training_schemas.TrainingPace(available=False, needs=_needs(NEEDS_PACE))
    wait = _data_wait(perf, batches)
    level, text = diagnose_data_wait(wait)
    pace_batches = _pace_batches(batches)
    return training_schemas.TrainingPace(
        available=True, needs=_needs(NEEDS_PACE), epochs=_pace_epochs(times, perf), batches=pace_batches,
        kpis=_pace_kpis(perf, batches, wait),
        diagnosis=training_schemas.PaceDiagnosis(level=level, text=text),
        batch_hint="" if pace_batches or batch_table else _needs(NEEDS_BATCH))


def _pace_epochs(times: dict[int, float], perf: pd.DataFrame) -> training_schemas.PaceEpochs:
    per_epoch = {} if perf.empty else {
        int(e): (sps, wait) for e, sps, wait in
        zip(perf["epoch"], perf["samples_per_s"], perf["data_wait_frac"]) if _num(e) is not None}
    epochs = sorted(set(times) | set(per_epoch))
    measured = [per_epoch.get(e, (None, None)) for e in epochs]
    return training_schemas.PaceEpochs(
        epochs=epochs, time_s=[times.get(e) for e in epochs],
        samples_per_s=[_num(sps) for sps, _ in measured], data_wait_frac=[_num(wait) for _, wait in measured])


def _data_wait(perf: pd.DataFrame, batches: pd.DataFrame) -> float | None:
    """The latest epoch's measurement, else the mean of the per-batch estimate."""
    if not perf.empty and perf["data_wait_frac"].notna().any():
        return float(perf["data_wait_frac"].dropna().iloc[-1])
    if "data_frac" in batches.columns and batches["data_frac"].notna().any():
        return float(batches["data_frac"].mean())
    return None


def _pace_kpis(perf: pd.DataFrame, batches: pd.DataFrame, wait: float | None) -> training_schemas.PaceKpis:
    speed = batches if "samples_per_s" in batches.columns else perf
    step = batches["step_time_s"] if "step_time_s" in batches.columns else pd.Series(dtype=float)
    has_step = bool(step.notna().any())
    return training_schemas.PaceKpis(
        mean_samples_per_s=None if speed.empty else _mean(speed["samples_per_s"]), data_wait_frac=_num(wait),
        median_step_ms=_num(1000 * step.median()) if has_step else None,
        p95_step_ms=_num(1000 * step.quantile(0.95)) if has_step else None)


def _pace_batches(batches: pd.DataFrame) -> training_schemas.PaceBatches | None:
    if batches.empty:
        return None
    idx = _thin(len(batches), MAX_BATCH_POINTS)
    return training_schemas.PaceBatches(
        n_events=len(batches), progress=[float(batches["progress"].iloc[i]) for i in idx],
        samples_per_s=_col(batches, "samples_per_s", idx), step_time_s=_col(batches, "step_time_s", idx),
        data_time_s=_col(batches, "data_time_s", idx),
        **{f"{ph}_time_s": _col(batches, f"{ph}_time_s", idx) for ph in ("prep", "fwd", "bwd", "opt", "other")})


# ── System ─────────────────────────────────────────────────────────────────────────────────

def _system(state: RunState | None) -> training_schemas.TrainingSystem:
    if state is None or not state.systems:
        return training_schemas.TrainingSystem(available=False, needs=_needs(NEEDS_SYSTEM))
    gpu, host = system_frames(state.systems)
    thinned = False
    gpus: list[training_schemas.SystemGpu] = []
    summary: list[training_schemas.SystemGpuSummary] = []
    energy = energy_wh(gpu)
    for index, df in (gpu.groupby("gpu") if not gpu.empty else []):
        df = df.sort_values("t_s").reset_index(drop=True)
        idx = _thin(len(df), MAX_POINTS)
        thinned = thinned or len(idx) < len(df)
        total = df["mem_total_mb"].dropna()
        name = str(df["name"].iloc[-1])
        gpus.append(training_schemas.SystemGpu(
            index=int(index), name=name, mem_total_mb=_num(total.iloc[-1]) if len(total) else None,
            t_s=[float(df["t_s"].iloc[i]) for i in idx],
            **{f: _col(df, f, idx) for f in _GPU_FIELDS}))
        summary.append(training_schemas.SystemGpuSummary(
            index=int(index), name=name, util_mean_pct=_mean(df["util_pct"]),
            util_peak_pct=_num(df["util_pct"].max()), mem_mean_mb=_mean(df["mem_used_mb"]),
            mem_peak_mb=_num(df["mem_used_mb"].max()), power_mean_w=_mean(df["power_w"]),
            power_peak_w=_num(df["power_w"].max()), temp_peak_c=_num(df["temp_c"].max()),
            energy_wh=_num(energy.get(int(index)))))
    total_power = _num(gpu.groupby("t_s")["power_w"].sum().mean()) if not gpu.empty else None

    host_out = None
    if not host.empty and any(host[f].notna().any() for f in _HOST_FIELDS):
        idx = _thin(len(host), MAX_POINTS)
        thinned = thinned or len(idx) < len(host)
        host_out = training_schemas.SystemHost(t_s=[float(host["t_s"].iloc[i]) for i in idx],
                                      **{f: _col(host, f, idx) for f in _HOST_FIELDS})
    return training_schemas.TrainingSystem(
        available=True, needs=_needs(NEEDS_SYSTEM), n_samples=len(state.systems), thinned=thinned, gpus=gpus,
        summary=summary, total_energy_wh=_num(sum(energy.values())) if energy else None,
        mean_total_power_w=total_power, host=host_out,
        unsampled_s=unsampled_s(host["t_s"].sort_values().to_numpy()))


def data_wait(run: RunInfo, state: RunState | None, frame: pd.DataFrame) -> float | None:
    """Share of the time the run spent waiting for data; ``None`` if it was not measured."""
    return _pace(state, frame, run.batch_csv_path is not None).kpis.data_wait_frac


def training_view(run: RunInfo, state: RunState | None, frame: pd.DataFrame,
                  epochs: list[int], live: bool) -> training_schemas.TrainingView:
    return training_schemas.TrainingView(
        run_id=run.run_id, live=live, curves=_curves(frame, epochs), pace=_pace(state, frame, run.batch_csv_path is not None),
        system=_system(state))


# ── Log ────────────────────────────────────────────────────────────────────────────────────

def log_view(run: RunInfo, lines: int = DEFAULT_LOG_LINES) -> training_schemas.RunLog:
    """The last ``lines`` lines of the run's log, its line count and the anomalies it reports.

    One streaming pass: the file is never held whole (a deque keeps the tail), so a log near the
    ``PARAVIT_WEB_MAX_BYTES`` limit costs time, not memory. Over the limit it is not read at all.
    """
    path = run.log_path          # from the discovered RunInfo, never from the request
    if not path.is_file():
        return training_schemas.RunLog(available=False, name=path.name, note=tr("This run has no log file.", "Este run no tiene fichero de log."))
    note = too_large_note(path)
    if note:
        return training_schemas.RunLog(available=False, name=path.name, note=note, size_bytes=path.stat().st_size)
    tail: deque[str] = deque(maxlen=lines)
    total = 0
    hits: list[str] = []
    n_hits = 0
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.rstrip("\r\n")
                total += 1
                if is_anomaly(line):
                    n_hits += 1
                    if len(hits) < _MAX_ANOMALIES:
                        hits.append(line.strip()[:_MAX_LINE_CHARS])
                tail.append(line[:_MAX_LINE_CHARS])
        size = path.stat().st_size
    except OSError as exc:
        return training_schemas.RunLog(available=False, name=path.name, note=tr("The log cannot be read: {e}", "No se puede leer el log: {e}", e=exc.strerror))
    return training_schemas.RunLog(
        available=True, name=path.name, lines=list(tail), first_line=total - len(tail) + 1,
        total_lines=total, truncated=total > len(tail), size_bytes=size, anomalies=hits,
        n_anomalies=n_hits)
