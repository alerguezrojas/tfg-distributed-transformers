"""Parse training log files into pandas DataFrames."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.runs.size_limit import too_large_note

# ── Simple-trace patterns ────────────────────────────────────────────────────
_SIMPLE_EPOCH = re.compile(r"── Epoch (\d+)/(\d+)")
_SIMPLE_METRIC = re.compile(r"\s+(loss|f1|accuracy)\s+train=([0-9.]+)\s+val=([0-9.]+)")
_SIMPLE_PRECISION = re.compile(r"\s+precision\s+val=([0-9.]+)")
_SIMPLE_RECALL = re.compile(r"\s+recall\s+val=([0-9.]+)")
_SIMPLE_ETA = re.compile(r"ETA:.*?\(([0-9.]+)s/epoch")
_SIMPLE_THRESHOLD = re.compile(r"threshold óptimo=([0-9.]+),\s*F1=([0-9.]+)")
# \w* allows any subclass: Trainer, DDPTrainer, HeterogeneousDDPTrainer
_ENERGY_TRAIN = re.compile(r"\[energy\]\s+\w*Trainer\.train_epoch:\s+([0-9.]+)\s+J\s+\([0-9.]+ Wh\)\s+potencia media\s+([0-9.]+) W")
_ENERGY_EVAL = re.compile(r"\[energy\]\s+\w*Trainer\.eval_epoch:\s+([0-9.]+)\s+J\s+\(([0-9.]+) Wh\)\s+potencia media\s+([0-9.]+) W")
_TIMED_TRAIN = re.compile(r"\[timed\]\s+\w*Trainer\.train_epoch:\s+([0-9.]+)s")
_TIMED_EVAL = re.compile(r"\[timed\]\s+\w*Trainer\.eval_epoch:\s+([0-9.]+)s")

# ── Line timestamps ───────────────────────────────────────────────────────────
# The `time=` field of the old logs (legacy and deep, pre epoch_metrics CSV)
# only timed the TRAIN phase, so summing it under-reports the epoch (it leaves
# out the evaluation). When the log carries line timestamps, the full epoch
# time is recovered as the clock delta between consecutive per-epoch summary
# lines (anchored to the session start for the first epoch); `time=` is kept
# as a fallback for logs without timestamps.
_TS_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_SESSION_START = re.compile(r"Iniciando entrenamiento")


def _line_ts(line: str) -> datetime | None:
    m = _TS_LINE.match(line)
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") if m else None


# ── Deep-trace patterns ───────────────────────────────────────────────────────
# There are (at least) two field-order variants of the RESUMEN line:
#   A) ... val_f1=X  best=X  val_acc=X | ...   (cluster, May 2026)
#   B) ... val_f1=X  val_acc=X  best=X | ...   (local, May 2026)
# That is why a single positional regex is NOT used: the RESUMEN line is
# anchored and each field is extracted by name, regardless of order.
_DEEP_ANCHOR = re.compile(r"\[E(\d+)/\d+\]\s+══\s+RESUMEN")

# ── Legacy format (pre-refactor simple trace) ─────────────────────────────────
_LEGACY_LINE = re.compile(
    r"\[Epoch (\d+)/\d+\]\s+"
    r"train_loss=([0-9.]+)\s+train_f1=([0-9.]+)\s+train_acc=([0-9.]+)\s*\|\s*"
    r"val_loss=([0-9.]+)\s+val_f1=([0-9.]+)\s+best=[0-9.]+\s+val_acc=([0-9.]+)\s*\|\s*"
    r"time=([0-9.]+)s"
)

_COLS = [
    "epoch", "train_loss", "val_loss", "train_f1", "val_f1",
    "train_acc", "val_acc", "val_prec", "val_rec", "epoch_time",
    "optimal_threshold", "f1_at_threshold",
    "energy_train_j", "energy_eval_j", "energy_eval_wh",
    "power_train_w", "power_eval_w",
    "time_train_s", "time_eval_s",
]


def parse_log(log_path: Path, max_bytes: int | None = None) -> pd.DataFrame:
    """Return one-row-per-epoch DataFrame from a training log file.

    A log over the size limit (src/runs/size_limit.py) is not read: the frame is empty and its
    ``attrs["too_large"]`` says why."""
    note = too_large_note(log_path, max_bytes)
    if note:
        df = _to_df([])[_COLS]
        df.attrs["too_large"] = note
        return df
    text = log_path.read_text(errors="replace")
    is_deep = "train_deep" in log_path.name
    if is_deep:
        df = _parse_deep(text)
    elif _LEGACY_LINE.search(text):
        df = _parse_legacy(text)
    else:
        df = _parse_simple(text)
    return df[_COLS]


def _parse_simple(text: str) -> pd.DataFrame:
    rows: list[dict] = []
    cur: dict = {}
    # Época completa por reloj: cada época se cierra con la hora de su última
    # línea (el ETA/checkpoint del final) menos el cierre de la anterior (o el
    # inicio de sesión para la primera). El s/epoch del ETA de los logs
    # antiguos solo cronometraba el entrenamiento, así que se usa de respaldo.
    epoch_start_ts = None   # cierre de la época anterior o inicio de sesión
    cur_end_ts = None       # última hora vista dentro de la época en curso

    def _close(cur: dict) -> dict:
        nonlocal epoch_start_ts
        if epoch_start_ts is not None and cur_end_ts is not None:
            delta = (cur_end_ts - epoch_start_ts).total_seconds()
            if delta > 0:
                cur["epoch_time"] = delta
        if cur_end_ts is not None:
            epoch_start_ts = cur_end_ts
        return cur

    for line in text.splitlines():
        ts = _line_ts(line)
        if ts is not None:
            if _SESSION_START.search(line):
                if cur:
                    rows.append(_close(cur))
                    cur = {}
                epoch_start_ts = ts
                cur_end_ts = None
            elif cur:
                cur_end_ts = ts
            elif epoch_start_ts is None:
                epoch_start_ts = ts

        m = _SIMPLE_EPOCH.search(line)
        if m:
            if cur:
                rows.append(_close(cur))
            cur = {"epoch": int(m.group(1))}
            cur_end_ts = None
            continue

        if not cur:
            continue

        m = _SIMPLE_METRIC.search(line)
        if m:
            raw_key = m.group(1)
            key = "acc" if raw_key == "accuracy" else raw_key
            cur[f"train_{key}"] = float(m.group(2))
            cur[f"val_{key}"] = float(m.group(3))
            continue

        m = _SIMPLE_PRECISION.search(line)
        if m:
            cur["val_prec"] = float(m.group(1))
            continue

        m = _SIMPLE_RECALL.search(line)
        if m:
            cur["val_rec"] = float(m.group(1))
            continue

        m = _SIMPLE_ETA.search(line)
        if m:
            cur["epoch_time"] = float(m.group(1))
            continue

        m = _SIMPLE_THRESHOLD.search(line)
        if m:
            cur["optimal_threshold"] = float(m.group(1))
            cur["f1_at_threshold"] = float(m.group(2))
            continue

        m = _ENERGY_TRAIN.search(line)
        if m:
            cur["energy_train_j"] = float(m.group(1))
            cur["power_train_w"] = float(m.group(2))
            continue

        m = _ENERGY_EVAL.search(line)
        if m:
            cur["energy_eval_j"] = float(m.group(1))
            cur["energy_eval_wh"] = float(m.group(2))
            cur["power_eval_w"] = float(m.group(3))
            continue

        m = _TIMED_TRAIN.search(line)
        if m:
            cur["time_train_s"] = float(m.group(1))
            continue

        m = _TIMED_EVAL.search(line)
        if m:
            cur["time_eval_s"] = float(m.group(1))

    if cur:
        rows.append(_close(cur))

    return _to_df(rows)


def _deep_field(name: str, line: str) -> float | None:
    """Extracts `name=<float>` from a line, or None if absent."""
    m = re.search(rf"\b{name}=([0-9.]+)", line)
    return float(m.group(1)) if m else None


# Campo del log → columna del DataFrame
_DEEP_FIELDS = [
    ("train_loss", "train_loss"), ("train_f1", "train_f1"), ("train_acc", "train_acc"),
    ("val_loss", "val_loss"), ("val_f1", "val_f1"), ("val_acc", "val_acc"),
    ("val_prec", "val_prec"), ("val_rec", "val_rec"), ("time", "epoch_time"),
]


def _parse_deep(text: str) -> pd.DataFrame:
    rows: list[dict] = []
    anchor_ts = None   # inicio de sesión, o resumen de la época anterior
    prev_epoch = None
    for line in text.splitlines():
        ts = _line_ts(line)
        if ts is not None and (anchor_ts is None or _SESSION_START.search(line)):
            anchor_ts = ts
            prev_epoch = None
        a = _DEEP_ANCHOR.search(line)
        if not a:
            continue
        row: dict = {"epoch": int(a.group(1))}
        for field, col in _DEEP_FIELDS:
            val = _deep_field(field, line)
            if val is not None:
                row[col] = val
        if ts is not None and anchor_ts is not None and \
                (prev_epoch is None or row["epoch"] == prev_epoch + 1):
            delta = (ts - anchor_ts).total_seconds()
            if delta > 0:
                row["epoch_time"] = delta
        if ts is not None:
            anchor_ts = ts
            prev_epoch = row["epoch"]
        rows.append(row)
    return _to_df(rows)


def _parse_legacy(text: str) -> pd.DataFrame:
    rows: list[dict] = []
    anchor_ts = None
    prev_epoch = None
    for line in text.splitlines():
        ts = _line_ts(line)
        if ts is not None and (anchor_ts is None or _SESSION_START.search(line)):
            anchor_ts = ts
            prev_epoch = None
        m = _LEGACY_LINE.search(line)
        if not m:
            continue
        row = {
            "epoch": int(m.group(1)),
            "train_loss": float(m.group(2)),
            "train_f1": float(m.group(3)),
            "train_acc": float(m.group(4)),
            "val_loss": float(m.group(5)),
            "val_f1": float(m.group(6)),
            "val_acc": float(m.group(7)),
            "epoch_time": float(m.group(8)),
        }
        if ts is not None and anchor_ts is not None and \
                (prev_epoch is None or row["epoch"] == prev_epoch + 1):
            delta = (ts - anchor_ts).total_seconds()
            if delta > 0:
                row["epoch_time"] = delta
        if ts is not None:
            anchor_ts = ts
            prev_epoch = row["epoch"]
        rows.append(row)
    return _to_df(rows)


def _to_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in _COLS:
        if col not in df.columns:
            df[col] = float("nan") if col != "epoch" else None
    return df


def load_epoch_frame(log_path: str, epoch_csv: str | None) -> pd.DataFrame:
    """Epoch table of a run: the epoch CSV when it exists (completed with the energy columns of the
    log), else the parsed log."""
    if epoch_csv and Path(epoch_csv).exists():
        df = pd.read_csv(epoch_csv)
        if not df.empty:
            if "epoch_time_s" in df.columns:
                df = df.rename(columns={"epoch_time_s": "epoch_time"})
            # Energy/power and timings only live in the log (they are not
            # written to the epoch_metrics CSV). If the log exists, we merge
            # them by epoch so the energy panel also shows up with the CSV.
            _energy_cols = ["energy_train_j", "energy_eval_j", "energy_eval_wh",
                            "power_train_w", "power_eval_w", "time_train_s", "time_eval_s"]
            missing = [c for c in _energy_cols if c not in df.columns
                       or not df[c].notna().any()]
            if missing and log_path and Path(log_path).exists():
                log_df = parse_log(Path(log_path))
                merge_cols = [c for c in missing if c in log_df.columns]
                if merge_cols and "epoch" in log_df.columns:
                    df = df.merge(
                        log_df[["epoch", *merge_cols]], on="epoch", how="left"
                    )
            return df
    return parse_log(Path(log_path))
