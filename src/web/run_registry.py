"""Discovers and indexes training runs from logs/.

Scans recursively to handle both the old flat layout
(logs/{env}/train_*.log) and the new deep one
(logs/{env}/{mode}/{model}/train_*.log).

Only indexes CSVs (and the live-events JSONL) — PNGs are no longer generated
during training. The web dashboard renders every chart interactively from them.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from src.i18n import is_es
from src.log_storage import event_files
from src.web.run_meta import MetricInfo, RunMeta, load_run_meta, metric_info

_TIMESTAMP_RE = re.compile(r"(\d{8}_\d{6})")
_TEST_CSV_RE = re.compile(r"^(?:test|eval)_(\d{8}_\d{6})\.csv$")
_ID_TAG_LEN = 4                 # hex digits of the folder hash that tell duplicated stamps apart
_PRECISION_RE = re.compile(r"precision=(fp32|tf32|amp|bf16)")


def _read_precision(log_path: Path) -> str:
    """Reads the precision from the run's 'Configuración:' header line.

    Returns "" when the log has no precision marker (pre-precision runs).
    Only the first ~4 KB are read — the config line is always at the top.
    """
    try:
        with log_path.open(encoding="utf-8", errors="ignore") as f:
            head = f.read(4096)
    except OSError:
        return ""
    m = _PRECISION_RE.search(head)
    return m.group(1) if m else ""



# Kept as a literal (not imported from src.data) so the web stays torch-free.
_DEFAULT_DATASET = "bigearthnet"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTHS_ES = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic")

def timestamp_sort_key(ts: str) -> str:
    """Chronological sort key (YYYYMMDD_HHMMSS) of a run timestamp.

    Timestamps are written as DDMMYYYY_HHMMSS (current format) or
    YYYYMMDD_HHMMSS (legacy). Sorting the raw string is NOT chronological
    for the DDMMYYYY format ('27052026' > '02062026' even though May < June).
    This normalizes both to YYYYMMDD_HHMMSS for a correct order.
    """
    time_part = ts[9:15] if len(ts) >= 15 else "000000"
    if len(ts) >= 8 and int(ts[4:8]) >= 2000:  # DDMMYYYY
        yyyymmdd = f"{ts[4:8]}{ts[2:4]}{ts[:2]}"
    else:                                        # legacy YYYYMMDD
        yyyymmdd = ts[:8]
    return f"{yyyymmdd}_{time_part}"


@dataclass
class RunInfo:
    timestamp: str
    log_path: Path
    trace_mode: str
    env: str = "local"
    mode: str = "single"
    model: str = ""
    precision: str = ""
    dataset: str = _DEFAULT_DATASET
    confusion_matrix_csv_path: Path | None = None
    batch_csv_path: Path | None = None
    epoch_csv_path: Path | None = None
    perclass_csv_path: Path | None = None
    # Live-events stream (events_*.jsonl, written by rank 0 while training).
    events_path: Path | None = None
    # Run manifest (run_<ts>.json, docs/eventos.md): dataset, task, metric, config.
    manifest_path: Path | None = None
    # What the run is (src/web/run_meta.py), read once by discover_runs.
    meta: RunMeta | None = None
    # Show seconds in the label: set when two runs would otherwise share one.
    label_seconds: bool = False
    # Held-out test-set results (from scripts/eval.py): the test_<ts>.csv / eval_<ts>.csv
    # whose stamp is this run's.
    test_csv_paths: list[Path] = field(default_factory=list)
    # test_*/eval_*.csv of the folder that no run claims by stamp (not attributed to any run)
    unassigned_test_csv_paths: list[Path] = field(default_factory=list)

    # Set by discover_runs when another run (another folder) has the same timestamp: a short,
    # stable tag derived from this run's folder, so the two stay distinguishable.
    dup_tag: str = ""

    @property
    def run_id(self) -> str:
        """Identifier of the run in the web: its timestamp, plus ``-<tag>`` when the timestamp is
        shared with a run of another folder. Safe in a URL; never used to build a path."""
        return f"{self.timestamp}-{self.dup_tag}" if self.dup_tag else self.timestamp

    @property
    def sort_key(self) -> str:
        """Chronological sort key (YYYYMMDD_HHMMSS); see :func:`timestamp_sort_key`."""
        return timestamp_sort_key(self.timestamp)

    @property
    def started(self) -> str:
        """Short start date, e.g. '29 Nov 07:47' (with seconds when the label needs them)."""
        ts = self.timestamp
        if int(ts[4:8]) >= 2000:  # DDMMYYYY
            day, month = ts[:2], ts[2:4]
        else:                      # legacy YYYYMMDD
            day, month = ts[6:8], ts[4:6]
        time_str = f"{ts[9:11]}:{ts[11:13]}" + (f":{ts[13:15]}" if self.label_seconds else "")
        months = _MONTHS_ES if is_es() else _MONTHS
        return f"{int(day)} {months[int(month) - 1]} {time_str}"

    def name_parts(self, with_seed: bool = True) -> list[str]:
        """What follows the model in :meth:`short_name`: the strategy (if not single), the
        precision (if not fp32), 'deep' and the run's tags."""
        parts = []
        if self.mode != "single":
            parts.append(self.mode)
        if self.precision and self.precision != "fp32":
            parts.append(self.precision.upper())
        if self.trace_mode == "deep":
            parts.append("deep")
        return parts + self._tags(with_seed=with_seed)

    def short_name(self, with_seed: bool = True) -> str:
        """Presentation name without date, environment or dataset (those are table columns):
        'swinv2_tiny_window8_256, AMP, seed 42, 1024 px'. Defaults (single, fp32, simple
        trace) are implicit and the ubiquitous '_patch16_224' model suffix is dropped."""
        head = self.model.replace("_patch16_224", "") if self.model else self.dataset
        return ", ".join([head, *self.name_parts(with_seed)])

    @property
    def label(self) -> str:
        """Display label and key of the run in the web: short start date and short name,
        e.g. '10 Jun 21:18 vit_base, ddp, AMP'. Two runs that would share it get their
        seconds (a timestamp is unique per run)."""
        base = f"{self.started} {self.short_name()}"
        return f"{base} [{self.dup_tag}]" if self.dup_tag else base

    def _tags(self, with_seed: bool = True) -> list[str]:
        return self.meta.tags(with_seed=with_seed) if self.meta else []

    @property
    def group_label(self) -> str:
        """Label of the runs that differ only in the seed: no date, no seed."""
        return f"{self.short_name(with_seed=False)} ({self.env})"

    @property
    def seed_group_key(self) -> tuple:
        """Equal for runs that differ at most in the seed (never shared by a run that
        does not record its seed)."""
        extra = self.meta.group_key(self.run_id) if self.meta else ("single", self.run_id)
        return (self.env, self.dataset, self.model, self.mode, self.trace_mode, *extra)

    @property
    def main_metric(self) -> MetricInfo:
        """The run's main metric (QWK for PANDA, AUC for MedMNIST, F1 otherwise)."""
        return self.meta.metric if self.meta else metric_info(None, self.dataset)


def _env_mode_model_from_path(log_path: Path, logs_root: Path) -> tuple[str, str, str, str]:
    """(env, mode, model, dataset) from the run's folder.

    BigEarthNet runs use logs/{env}/{mode}/{model}/ (the historical layout); runs of
    any other dataset add a level: logs/{env}/{dataset}/{mode}/{model}/.
    """
    try:
        parts = log_path.relative_to(logs_root).parts
    except ValueError:
        return "unknown", "single", "", _DEFAULT_DATASET
    if len(parts) >= 5:
        return parts[0], parts[2], parts[3], parts[1]
    if len(parts) == 4:
        return parts[0], parts[1], parts[2], _DEFAULT_DATASET
    if len(parts) == 2:
        return parts[0], "single", "", _DEFAULT_DATASET
    return "legacy", "single", "", _DEFAULT_DATASET


def discover_runs(root: Path = Path(".")) -> list[RunInfo]:
    """Scans logs/ recursively and returns runs sorted by timestamp desc."""
    logs_root = root / "logs"
    # A run is its stamp *in its folder*: the same DDMMYYYY_HHMMSS in two folders are two runs.
    runs: dict[tuple[Path, str], RunInfo] = {}

    if not logs_root.exists():
        return []

    for log_path in logs_root.rglob("train_*.log"):
        name = log_path.stem
        if name in ("train", "train_legacy", "train_local"):
            continue
        m = _TIMESTAMP_RE.search(name)
        if not m:
            continue
        ts = m.group(1)
        is_deep = "deep" in name
        env, mode, model, dataset = _env_mode_model_from_path(log_path, logs_root)
        runs[(log_path.parent, ts)] = RunInfo(
            timestamp=ts,
            log_path=log_path,
            trace_mode="deep" if is_deep else "simple",
            env=env, mode=mode, model=model, dataset=dataset,
            precision=_read_precision(log_path),
        )

    if not runs:
        return []

    by_stamp: dict[str, list[RunInfo]] = {}
    for r in runs.values():
        by_stamp.setdefault(r.timestamp, []).append(r)

    def owner(path: Path, ts: str) -> RunInfo | None:
        """The run an artifact belongs to: the one with that stamp in the artifact's folder, else
        (an artifact kept apart from its log) the only run with that stamp. An ambiguous stamp
        in another folder is nobody's."""
        own = runs.get((path.parent, ts))
        if own is not None:
            return own
        same = by_stamp.get(ts, [])
        return same[0] if len(same) == 1 else None

    def attach(paths: Iterable[Path], attr: str) -> None:
        for path in paths:
            m = _TIMESTAMP_RE.search(path.stem)
            r = owner(path, m.group(1)) if m else None
            if r is not None and getattr(r, attr) is None:
                setattr(r, attr, path)

    attach(logs_root.rglob("batch_metrics_*.csv"), "batch_csv_path")
    attach(logs_root.rglob("epoch_metrics_*.csv"), "epoch_csv_path")
    attach(logs_root.rglob("perclass_metrics_*.csv"), "perclass_csv_path")
    attach(event_files(logs_root), "events_path")
    attach(logs_root.rglob("run_*.json"), "manifest_path")
    attach(logs_root.rglob("confusion_matrix_*.csv"), "confusion_matrix_csv_path")

    # Held-out test CSVs: test_<ts>.csv / eval_<ts>.csv belong to the run with that stamp.
    # Any other test_*/eval_*.csv (no stamp, or one of no run) is NOT attributed: the folder's
    # runs only list it in unassigned_test_csv_paths. Exception: a folder with a single run
    # gives its loose CSVs to that run.
    _unassigned_by_dir: dict[Path, list[Path]] = {}
    for pat in ("test_*.csv", "eval_*.csv"):
        for csv_path in logs_root.rglob(pat):
            m = _TEST_CSV_RE.match(csv_path.name)
            r = owner(csv_path, m.group(1)) if m else None
            if r is not None:
                r.test_csv_paths.append(csv_path)
            else:
                _unassigned_by_dir.setdefault(csv_path.parent, []).append(csv_path)
    runs_per_dir: dict[Path, int] = {}
    for r in runs.values():
        runs_per_dir[r.log_path.parent] = runs_per_dir.get(r.log_path.parent, 0) + 1
    for r in runs.values():
        loose = sorted(_unassigned_by_dir.get(r.log_path.parent, []))
        if runs_per_dir[r.log_path.parent] == 1:
            # the folder's only run: no ambiguity, an unstamped CSV (test_best_epoch007.csv) is its
            r.test_csv_paths.extend(loose)
            loose = []
        r.test_csv_paths.sort()
        r.unassigned_test_csv_paths = loose

    # Same stamp in several folders: each gets a tag from its folder (stable while it stays put).
    # If two folders share the 4-digit tag, the tag grows until every id is distinct.
    for twins in by_stamp.values():
        if len(twins) > 1:
            digests = [hashlib.sha1(r.log_path.parent.relative_to(logs_root).as_posix().encode(),
                                    usedforsecurity=False).hexdigest() for r in twins]
            n = _ID_TAG_LEN
            while len({d[:n] for d in digests}) < len(twins) and n < 40:
                n += 1
            for r, d in zip(twins, digests):
                r.dup_tag = d[:n]

    for r in runs.values():
        r.meta = load_run_meta(r)
    ordered = sorted(runs.values(), key=lambda r: r.sort_key, reverse=True)
    # The label is the run's key in the web: two runs of the same minute and settings
    # get their seconds so they stay distinguishable.
    seen: dict[str, list[RunInfo]] = {}
    for r in ordered:
        seen.setdefault(r.label, []).append(r)
    for twins in seen.values():
        if len(twins) > 1:
            for r in twins:
                r.label_seconds = True
    return ordered


def filter_runs(runs: list[RunInfo], env: str | None = None,
                dataset: str | None = None) -> list[RunInfo]:
    """Runs matching an environment and/or a dataset (None = no filter)."""
    return [r for r in runs
            if (env is None or r.env == env)
            and (dataset is None or r.dataset == dataset)]


def discover_benchmark_csvs(root: Path = Path(".")) -> list[Path]:
    """Returns all benchmark CSVs sorted by modification time."""
    logs_root = root / "logs"
    if not logs_root.exists():
        return []
    paths = list(logs_root.rglob("benchmark_*.csv"))
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)
