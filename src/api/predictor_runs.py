"""The predictor against the real runs: what it said for each run's own setup, and how far off.

For every run (a linear probe is left out: the predictor models full fine-tuning) the setup is read
from what the run recorded (manifest, then the ``Configuración:`` line, as ``run_estimate`` does)
and fed to ``performance_model.predict``; the answer is set next to the run's median epoch time
(training and validation, first epoch left out) and its energy. A run that does not record what the
predictor needs is listed with the reason, never guessed.

Profiling a model outside the curated table needs torch, so it happens in a child process
(``profiles.ProfileStore``) and the first pass over the logs can take a while: it runs in a
background thread and ``snapshot`` reports how far it has got. Calibration against validation:
only the single-GPU fp32 ViT-B on a T4 pinned a constant (the MFU, docs/performance_model.md, 4);
every other run is a test the predictor did not see.
"""
from __future__ import annotations

import statistics
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.api.profiles import ProfileStore
from src.performance_model import expected_best_f1, gpu_spec
from src.run_manifest import read_config_line, read_manifest
from src.i18n import get_lang, use_lang
from src.runs.benchmark_parser import parse_benchmark_csv
from src.runs.run_estimate import RunEstimate, RunEstimateInputs, estimate_run, inputs_from_run
from src.runs.run_prediction import (
    PRIOR_DATASET, is_linear_probe, machine_gpu, real_energy_per_epoch, run_batch, run_sizes, select_benchmark,
)
from src.runs.run_check import (
    architecture,
    CheckRow, Measured, check_rows, counts_every_gpu, error_pct, match_benchmark, run_measures,
)
from src.runs.run_registry import RunInfo, discover_benchmark_csvs

#: The one setup whose own measurement set a constant of the predictor (MFU, section 4 of
#: docs/performance_model.md): single-GPU fp32 ViT-B on a T4.
CALIBRATION_MODEL = "vit_base_patch16_224"
CALIBRATION_GPU = "Tesla T4"
IN_SAMPLE = "calibration"
OUT_OF_SAMPLE = "validation"
WITHIN_PCT = 20.0            # "close" for the share of runs inside +-20 %


@dataclass(frozen=True)
class RunPrediction:
    """The predictor's answer for one run's own setup, next to what the run measured."""
    run_id: str
    gpu: str | None                  # canonical name in GPU_TABLE, else what the run recorded
    gpu_known: bool
    n_gpus: int | None
    batch_per_gpu: int | None
    img_size: int
    n_train: int | None
    predicted_s: float | None
    measured_s: float | None
    error_pct: float | None          # (predicted - measured) / measured, in percent
    predicted_wh: float | None
    measured_wh: float | None
    kind: str                        # IN_SAMPLE or OUT_OF_SAMPLE
    throughput: str                  # where the predicted throughput comes from, in words
    skipped: str = ""                # why there is no estimate ("" when there is)
    notes: tuple[str, ...] = field(default_factory=tuple)
    benchmark_s: float | None = None          # the same epoch by a benchmark of the same setup
    benchmark_error_pct: float | None = None


@dataclass(frozen=True)
class RunCheck:
    """One run against its prediction and a benchmark of the same setup, quantity by quantity."""
    inputs: RunEstimateInputs
    estimate: RunEstimate
    benchmark: Measured | None
    no_benchmark: str                # why there is none ("" when there is)
    rows: list[CheckRow]
    kind: str
    partial_energy: bool = False     # the run measured the energy of one of its GPUs


def kind_of(strategy: str, precision: str, model: str, gpu: str | None) -> str:
    """Calibration (in-sample) for the setup that pinned the MFU, validation otherwise."""
    pinned = (strategy == "single" and precision == "fp32"
              and model.split(".", 1)[0] == CALIBRATION_MODEL and gpu == CALIBRATION_GPU)
    return IN_SAMPLE if pinned else OUT_OF_SAMPLE


@dataclass(frozen=True)
class Snapshot:
    records: list[RunPrediction]
    total: int
    done: int
    running: bool


def _version(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
    except OSError:
        return 0, 0
    return st.st_mtime_ns, st.st_size


class RunEngine:
    """Predictions for every run of a store, computed once per run version (thread-safe)."""

    def __init__(self, store, profiles: ProfileStore,
                 describe: Callable[[str], str] | None = None) -> None:
        self._store = store
        self._profiles = profiles
        self._describe = describe or (lambda t: t)
        self._lock = threading.Lock()
        # Records carry text (notes, the reason a run was skipped): one set per language.
        self._done: dict[tuple[str, str], tuple[tuple, RunPrediction | None]] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._benchmarks: tuple[tuple, list] | None = None

    # ── what there is to do ─────────────────────────────────────────────────────

    def _benchmark_reports(self) -> list:
        """``(env, model, meta, table)`` of every benchmark report (parsed once per set of files)."""
        paths = discover_benchmark_csvs(self._store.root)
        key = tuple((str(p), _version(p)) for p in paths)
        if self._benchmarks is None or self._benchmarks[0] != key:
            parsed = []
            for p in paths:
                try:
                    meta, table = parse_benchmark_csv(p)
                except (OSError, ValueError):
                    continue
                meta["report_id"], meta["version"] = p.stem, (str(p), _version(p))
                parsed.append((p.parent.parent.name, meta.get("model_name", "?"), meta, table))
            self._benchmarks = (key, parsed)
        return self._benchmarks[1]

    def _pending(self, lang: str) -> list[RunInfo]:
        runs, key = self._store.runs(), self._keys()
        with self._lock:
            return [r for r in runs
                    if self._done.get((lang, r.run_id), (None,))[0] != key(r)]

    def _keys(self) -> Callable[[RunInfo], tuple]:
        """The version of what a run's prediction reads: its log, its epoch table and the benchmark
        reports of its network (a new report changes what the run is compared with)."""
        of_network: dict[str, tuple] = {}
        for _env, model, meta, _table in self._benchmark_reports():
            of_network[architecture(model)] = (*of_network.get(architecture(model), ()), meta["version"])

        def key(run: RunInfo) -> tuple:
            return (_version(run.log_path), _version(run.epoch_csv_path) if run.epoch_csv_path else (0, 0),
                    of_network.get(architecture(run.model), ()))
        return key

    # ── one run ─────────────────────────────────────────────────────────────────

    def _inputs(self, run: RunInfo, reports: Sequence) -> RunEstimateInputs | None:
        """What the predictor needs about ``run``, as it recorded it (None for a linear probe)."""
        config = read_config_line(run.log_path)
        if is_linear_probe(config):
            return None
        meta, _table = select_benchmark(reports, run.env, run.model, run_batch(config))
        return inputs_from_run(
            model=run.model, dataset=run.dataset, mode=run.mode,
            precision=run.precision or "fp32", manifest=read_manifest(run.manifest_path),
            config_line=config, fallback_sizes=run_sizes(config, meta),
            fallback_gpu=machine_gpu(reports, run.env, run.model),
            dataset_info=lambda name: self._profiles.dataset(name) or None)

    def _estimate(self, inputs: RunEstimateInputs, times: Sequence) -> RunEstimate:
        return estimate_run(inputs, times, resolve=lambda n, c, k, s: self._profiles.model(n, c, k, s))

    def live_estimate(self, run: RunInfo) -> tuple[RunEstimateInputs, RunEstimate] | None:
        """The predictor's answer for ``run`` without its measurements, for a run that may still
        be training (the live console compares it with what arrives). None for a linear probe."""
        inputs = self._inputs(run, self._benchmark_reports())
        return None if inputs is None else (inputs, self._estimate(inputs, []))

    def check(self, run: RunInfo) -> RunCheck | None:
        """``run`` against the predictor and against a benchmark of the same setup (None for a
        linear probe, which neither of them models)."""
        reports = self._benchmark_reports()
        inputs = self._inputs(run, reports)
        if inputs is None:
            return None
        frame = self._store.frame(run)
        state = self._store.state(run)
        estimate = self._estimate(inputs, [])
        benchmark, why = match_benchmark(reports, inputs)
        whole = counts_every_gpu(run.run_id, inputs.n_gpus)
        measured = run_measures(frame, state.epoch_ends if state is not None else [],
                                real_energy_per_epoch(frame) if whole else None)
        prior = (expected_best_f1(run.model, inputs.n_train)[0]
                 if inputs.dataset == PRIOR_DATASET and inputs.n_train else None)
        known = gpu_spec(inputs.gpu) if inputs.gpu else None
        return RunCheck(inputs=inputs, estimate=estimate, benchmark=benchmark, no_benchmark=why,
                        rows=check_rows(estimate, benchmark, measured, prior),
                        kind=kind_of(inputs.strategy, inputs.precision, run.model,
                                     known.name if known else inputs.gpu),
                        partial_energy=not whole and real_energy_per_epoch(frame) is not None)

    def predict_run(self, run: RunInfo, reports: Sequence) -> RunPrediction | None:
        """The prediction of ``run`` (None for a linear probe)."""
        inputs = self._inputs(run, reports)
        if inputs is None:
            return None
        frame = self._store.frame(run)
        times = frame["epoch_time"].tolist() if "epoch_time" in frame.columns else []
        estimate = self._estimate(inputs, times)
        known = gpu_spec(inputs.gpu) if inputs.gpu else None
        gpu = known.name if known else inputs.gpu
        benchmark, _why = match_benchmark(reports, inputs)
        benchmark_s = benchmark.epoch_s if benchmark else None
        return RunPrediction(
            run_id=run.run_id, gpu=gpu, gpu_known=known is not None, n_gpus=inputs.n_gpus,
            batch_per_gpu=inputs.batch_per_gpu, img_size=inputs.img_size, n_train=inputs.n_train,
            predicted_s=estimate.predicted_s, measured_s=estimate.measured_s,
            error_pct=estimate.error_pct, predicted_wh=estimate.energy_wh,
            measured_wh=real_energy_per_epoch(frame),
            kind=kind_of(inputs.strategy, inputs.precision, run.model, gpu),
            throughput=self._describe(estimate.throughput_model) if estimate.predicted_s else "",
            skipped=estimate.skipped, notes=tuple(estimate.notes), benchmark_s=benchmark_s,
            benchmark_error_pct=error_pct(benchmark_s, estimate.measured_s))

    # ── the pass over the logs ──────────────────────────────────────────────────

    def compute_pending(self, lang: str | None = None) -> None:
        """Predict every run that is new or changed (newest first), with the texts in ``lang``
        (default: the request's). Blocking: tests call it directly, the page lets a thread do it."""
        lang = lang or get_lang()
        reports, key_of = self._benchmark_reports(), self._keys()
        with use_lang(lang):
            for run in sorted(self._pending(lang), key=lambda r: r.sort_key, reverse=True):
                key = key_of(run)
                try:
                    record = self.predict_run(run, reports)
                except Exception:      # a log that cannot be read must not stop the others
                    record = None
                with self._lock:
                    self._done[(lang, run.run_id)] = (key, record)

    def _worker(self, lang: str) -> None:
        try:
            self.compute_pending(lang)
        finally:
            with self._lock:
                self._threads.pop(lang, None)

    def snapshot(self, start: bool = True) -> Snapshot:
        """What is known now, starting the background pass if some run is still to do."""
        lang = get_lang()
        runs = self._store.runs()
        todo = self._pending(lang)
        ids = {r.run_id for r in runs}
        with self._lock:
            if start and todo and lang not in self._threads:
                thread = threading.Thread(target=self._worker, args=(lang,), name="predictor-runs",
                                          daemon=True)
                self._threads[lang] = thread
                thread.start()
            running = lang in self._threads
            records = [rec for (lg, rid), (_key, rec) in self._done.items()
                       if lg == lang and rec is not None and rid in ids]
        return Snapshot(records=records, total=len(runs), done=len(runs) - len(todo),
                        running=running)


# ── Summaries ──────────────────────────────────────────────────────────────────────────────

def typical_abs_error(errors: Sequence[float]) -> float | None:
    """Median absolute error (percent), None without runs."""
    return statistics.median(abs(e) for e in errors) if errors else None


@dataclass(frozen=True)
class ErrorGroup:
    gpu: str
    kind: str
    n: int
    median_abs_pct: float
    mean_signed_pct: float
    within_pct: float                # share of the runs whose |error| <= WITHIN_PCT, 0..1


def error_groups(records: Sequence[RunPrediction]) -> list[ErrorGroup]:
    """Error of the epoch time per GPU and kind (calibration or validation), largest group first."""
    groups: dict[tuple[str, str], list[float]] = {}
    for r in records:
        if r.error_pct is not None and r.gpu:
            groups.setdefault((r.gpu, r.kind), []).append(r.error_pct)
    out = [ErrorGroup(gpu=g, kind=k, n=len(v), median_abs_pct=statistics.median(abs(e) for e in v),
                      mean_signed_pct=statistics.fmean(v),
                      within_pct=sum(abs(e) <= WITHIN_PCT for e in v) / len(v))
           for (g, k), v in groups.items()]
    return sorted(out, key=lambda g: (-g.n, g.gpu, g.kind))
