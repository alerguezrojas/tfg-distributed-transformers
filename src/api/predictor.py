"""Página Predictor de la API: llama a ``performance_model`` (puro) y deja el resultado en el
formato de ``*_schemas.py``. Solo lee ``logs/``. Sin torch ni timm: un modelo o una resolución que
necesite perfil se perfila en un proceso aparte (``profiles.ProfileStore``) y se guarda.

Cada parámetro de la configuración se valida contra una lista blanca o un rango (``check``); el
nombre de un modelo fuera de la tabla solo con la expresión regular de ``profiles``. Nada de lo
que se calcula aquí se vuelve a calcular en el navegador.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from src.api import predictor_schemas
from src.i18n import cat, fmt_int, tr
from src.api.predictor_runs import (
    IN_SAMPLE, OUT_OF_SAMPLE, RunEngine, error_groups, kind_of, typical_abs_error,
)
from src.api.profiles import ProfileStore
from src.api.service import RunStore
from src.cloud_cost import estimate_costs
from src.performance_model import (
    DEFAULT_MICRO_BATCHES, DISK_RIO, GPU_TABLE, MODEL_TABLE, N_FULL_TRAIN, N_SUBSET_TRAIN,
    STRATEGIES, THROUGHPUT_FITS, ModelSpec, Prediction, gpu_spec, predict, predict_quality, throughput_fit,
)
from src.prediction_range import COVERAGE, NEW_DATASET_COVERAGE, time_range
from src.recommend import epochs_in, recommend
from src.run_manifest import read_config_line, read_manifest
from src.views import predictor_tables as tables
from src.runs.benchmark_parser import parse_benchmark_csv, parse_ddp_scenarios
from src.views.predictor_summary import Plan, benchmark_line, prediction_line, validation_sentence
from src.runs.run_estimate import (
    DEFAULT_IMG_SIZE, describe_throughput, inputs_from_run,
)
from src.runs.run_prediction import PRIOR_DATASET, benchmark_gpu, run_sizes
from src.runs.run_registry import RunInfo, discover_benchmark_csvs

PRECISIONS = ("fp32", "amp", "tf32", "bf16")
DISKS = tuple(d for d in DISK_RIO if d != "unknown")
IMG_SIZES = (224, 256, 320, 384, 448, 512, 768, 1024)
DISTRIBUTED = ("ddp", "heterogeneous")
SCALING_GPUS = (1, 2, 4, 8)
LIMITS = predictor_schemas.PredictorLimits(
    n_gpus=(1, 8), batch=(1, 4096), epochs=(1, 1000), train=(100, 5_000_000),
    micro_batches=(1, 64), rc=(0.0, 5000.0))
_MODEL_NAME = re.compile(r"[A-Za-z0-9_.\-]{1,120}")
_BENCHMARK_ID = re.compile(r"benchmark_\d{8}_\d{6}")
_WH_PER_KWH = 1000.0
_MAX_NEAR = 12

PRESETS = (
    predictor_schemas.DatasetPreset(id="bigearthnet_subset", label="BigEarthNet, 5,000-image subset",
                          train=N_SUBSET_TRAIN, val=None, in_chans=3, num_classes=19),
    predictor_schemas.DatasetPreset(id="bigearthnet_full", label="BigEarthNet, full train split",
                          train=N_FULL_TRAIN, val=None, in_chans=3, num_classes=19),
    predictor_schemas.DatasetPreset(id="panda", label="PANDA, project split", train=7433, val=1593,
                          in_chans=3, num_classes=6),
)
_PRESET_LABEL_ES = {
    "BigEarthNet, 5,000-image subset": "BigEarthNet, subconjunto de 5\u202f000 imágenes",
    "BigEarthNet, full train split": "BigEarthNet, split de entrenamiento completo",
    "PANDA, project split": "PANDA, split del proyecto",
}
CUSTOM = "custom"
DEFAULT = predictor_schemas.PredictorParams(
    model="vit_base_patch16_224", gpu="Tesla T4", strategy="ddp", n_gpus=2,
    micro_batches=DEFAULT_MICRO_BATCHES, precision="fp32", disk="ssd", dataset="bigearthnet_subset",
    train=N_SUBSET_TRAIN, val=None, batch=96, epochs=15, img_size=DEFAULT_IMG_SIZE, in_chans=3,
    num_classes=19, rc=None)


class BadParams(ValueError):
    """A parameter outside its whitelist or range (422)."""


class CannotProfile(LookupError):
    """The model cannot be built or profiled (404)."""


# ── Shared state ───────────────────────────────────────────────────────────────────────────

@dataclass
class Predictor:
    """What the page's endpoints share: the profile cache and the pass over the real runs."""

    store: RunStore
    profiles: ProfileStore
    engine: RunEngine

    @classmethod
    def for_store(cls, store: RunStore, profiles: ProfileStore | None = None) -> Predictor:
        profiles = profiles or ProfileStore()
        return cls(store, profiles, RunEngine(store, profiles, describe_throughput))

    def known_models(self) -> set[str]:
        """Models the page may profile: the curated table and every model a run used. Any other
        name is refused before a child process is started, so a request (even one a foreign page
        fires at 127.0.0.1) cannot make the server build arbitrary models."""
        names = set(MODEL_TABLE)
        for r in self.store.runs():
            if r.model:
                names.update((r.model, r.model.split(".", 1)[0]))
        return names


# ── Options and validation ─────────────────────────────────────────────────────────────────

def _gpu_option(name: str) -> predictor_schemas.PredictorGpu:
    gpu = GPU_TABLE[name]
    if name in THROUGHPUT_FITS:
        fit = "measured"
    else:
        fit = "transferred" if throughput_fit(gpu) is not None else "none"
    return predictor_schemas.PredictorGpu(name=name, vram_gb=gpu.vram_gb, fp32_tflops=gpu.fp32_tflops,
                                power_calibrated=gpu.power_calibrated, throughput_fit=fit)


def options(store: RunStore) -> predictor_schemas.PredictorOptions:
    seen = sorted({r.model.split(".", 1)[0] for r in store.runs()
                   if r.model and r.model.split(".", 1)[0] not in MODEL_TABLE})
    return predictor_schemas.PredictorOptions(
        models=[predictor_schemas.PredictorModelOption(name=m.name, params_m=m.params_m, gflops_fwd=m.gflops_fwd)
                for m in MODEL_TABLE.values()],
        seen_models=seen, gpus=[_gpu_option(n) for n in GPU_TABLE],
        strategies=list(STRATEGIES), precisions=list(PRECISIONS), disks=list(DISKS),
        img_sizes=list(IMG_SIZES),
        datasets=[d.model_copy(update={"label": cat(d.label, _PRESET_LABEL_ES)}) for d in PRESETS],
        defaults=DEFAULT, limits=LIMITS)


def _not_modelled() -> str:
    return tr("The predictor does not model this configuration.",
              "El predictor no modela esta configuración.")


def _in_range(name: str, value: float, bounds: tuple) -> None:
    if not bounds[0] <= value <= bounds[1]:
        raise BadParams(tr("{n} must be between {a} and {b}.", "{n} debe estar entre {a} y {b}.",
                           n=name, a=bounds[0], b=bounds[1]))


def check(p: predictor_schemas.PredictorParams, known: set[str] | None = None) -> predictor_schemas.PredictorParams:
    """The parameters themselves when every one is inside its whitelist or range; ``BadParams``
    otherwise. A data-parallel or split run needs a GPU count; a single run is forced to one."""
    if not _MODEL_NAME.fullmatch(p.model):
        raise BadParams(tr("Not a model name.", "No es un nombre de modelo."))
    if known is not None and p.model not in known and p.model.split(".", 1)[0] not in known:
        raise BadParams(tr("Unknown model '{m}': pick one of the table or one a run used.",
                           "Modelo '{m}' desconocido: elegir uno de la tabla o uno que haya usado "
                           "un run.", m=p.model))
    known = gpu_spec(p.gpu)     # a run's own name ("Tesla V100-PCIE-32GB") resolves to its table entry
    if known is not None and known.name in GPU_TABLE:
        p = p.model_copy(update={"gpu": known.name})
    for name, value, allowed in (
            ("gpu", p.gpu, GPU_TABLE), ("strategy", p.strategy, STRATEGIES),
            ("precision", p.precision, PRECISIONS), ("disk", p.disk, DISKS),
            ("img_size", p.img_size, IMG_SIZES),
            ("dataset", p.dataset, [*(d.id for d in PRESETS), CUSTOM])):
        if value not in allowed:
            raise BadParams(tr("Unknown {n}.", "Valor desconocido de {n}.", n=name))
    _in_range("n_gpus", p.n_gpus, LIMITS.n_gpus)
    _in_range("batch", p.batch, LIMITS.batch)
    _in_range("epochs", p.epochs, LIMITS.epochs)
    _in_range("train", p.train, LIMITS.train)
    _in_range("micro_batches", p.micro_batches, LIMITS.micro_batches)
    _in_range("in_chans", p.in_chans, (1, 64))
    _in_range("num_classes", p.num_classes, (1, 10000))
    if p.val is not None:
        _in_range("val", p.val, LIMITS.train)
    if p.rc is not None:
        _in_range("rc", p.rc, LIMITS.rc)
    return p.model_copy(update={"n_gpus": 1 if p.strategy == "single" else p.n_gpus,
                                "rc": p.rc or None})


def model_card(profiles: ProfileStore, p: predictor_schemas.PredictorParams) -> ModelSpec:
    spec = profiles.model(p.model, p.in_chans, p.num_classes, p.img_size)
    if spec is None:
        raise CannotProfile(tr("timm cannot build or profile '{m}'.",
                               "timm no puede construir ni perfilar '{m}'.", m=p.model))
    return spec


def _predict(p: predictor_schemas.PredictorParams, spec: ModelSpec, n_gpus: int | None = None,
             epochs: int | None = None, strategy: str | None = None):
    n = n_gpus or p.n_gpus
    return predict(
        strategy or p.strategy, p.model, p.gpu, n_gpus=n, dataset_size=p.train, batch=p.batch,
        precision=p.precision, epochs=epochs or p.epochs, disk_type=p.disk, nfs=p.disk == "nfs",
        rc_measured=p.rc if n_gpus is None else None, val_size=p.val, model=spec,
        micro_batches=p.micro_batches)


# ── Estimate (the answer and its formulas) ─────────────────────────────────────────────────

def trust(predictor: Predictor, gpu: str) -> predictor_schemas.PredictorTrust:
    """The predictor's record on ``gpu``: the median error of its epoch time over the real runs."""
    snap = predictor.engine.snapshot()
    target = gpu_spec(gpu)
    errors = [r.error_pct for r in snap.records
              if r.error_pct is not None and target is not None and r.gpu == target.name]
    median = typical_abs_error(errors)
    # Until every run has been checked, finding none on this GPU says nothing.
    sentence = "" if snap.running and not errors else \
        validation_sentence(errors, target.name if target else gpu)
    if snap.running:
        sentence += tr(" Still checking the runs ({d} of {t}).",
                       " Aún se están comprobando los runs ({d} de {t}).", d=snap.done, t=snap.total)
    return predictor_schemas.PredictorTrust(gpu=gpu, n_runs=len(errors), median_abs_pct=median,
                                  sentence=sentence.strip(), done=snap.done, total=snap.total,
                                  running=snap.running)


def _time_range(pred: Prediction, n_train: int) -> predictor_schemas.TimeRange | None:
    fit = time_range(pred, n_train)
    if fit is None:
        return None
    epoch_s, total_s = pred.time_per_epoch_total_s, pred.time_total_s
    return predictor_schemas.TimeRange(
        epoch_low_s=epoch_s * fit.low, epoch_high_s=epoch_s * fit.high, total_low_s=total_s * fit.low,
        total_high_s=total_s * fit.high, setups=fit.setups, coverage=COVERAGE,
        new_dataset_coverage=NEW_DATASET_COVERAGE)


def estimate(predictor: Predictor, params: predictor_schemas.PredictorParams) -> predictor_schemas.PredictionView:
    p = check(params, predictor.known_models())
    spec = model_card(predictor.profiles, p)
    pred = _predict(p, spec)
    if pred is None:
        raise BadParams(_not_modelled())
    gpu = GPU_TABLE[p.gpu]
    n_trust = trust(predictor, p.gpu)
    plan = Plan(model=p.model, gpu=p.gpu, n_gpus=p.n_gpus, strategy=p.strategy,
                epoch_s=pred.time_per_epoch_train_s, epochs=p.epochs,
                total_s=pred.time_total_train_s, vram_gb=pred.vram_per_gpu_gb,
                gpu_vram_gb=gpu.vram_gb, fits=pred.fits_in_memory,
                energy_kwh=pred.energy_total_wh / _WH_PER_KWH)
    rows = lambda items: [predictor_schemas.FormulaRow(term=r.term, value=r.value, formula=r.formula)  # noqa: E731
                          for r in items]
    answer = predictor_schemas.PredictorAnswer(
        sentence=prediction_line(plan, n_trust.median_abs_pct),
        epoch_s=pred.time_per_epoch_total_s, train_epoch_s=pred.time_per_epoch_train_s,
        eval_epoch_s=pred.time_per_epoch_eval_s, total_s=pred.time_total_s,
        train_total_s=pred.time_total_train_s, range=_time_range(pred, p.train), epochs=p.epochs, batch_per_gpu=pred.batch_per_gpu,
        vram_gb=pred.vram_per_gpu_gb, gpu_vram_gb=gpu.vram_gb, fits=pred.fits_in_memory,
        recommended_batch=pred.recommended_batch, energy_epoch_wh=pred.energy_per_epoch_wh,
        energy_total_wh=pred.energy_total_wh, bottleneck=pred.bottleneck, speedup=pred.speedup,
        efficiency=pred.efficiency, train_ips_per_gpu=pred.train_ips_per_gpu,
        throughput_source=describe_throughput(pred.throughput_model))
    return predictor_schemas.PredictionView(
        params=p,
        profile=predictor_schemas.PredictorProfile(
            name=spec.name, params_m=spec.params_m, gflops_fwd=spec.gflops_fwd,
            calibrated=spec.calibrated, saved_gb_per_img=spec.saved_gb_per_img),
        answer=answer, time_rows=rows(tables.time_rows(p.strategy, pred)),
        memory_rows=rows(tables.memory_rows(spec, gpu, p.precision, pred)),
        energy_rows=rows(tables.energy_rows(p.gpu, p.epochs, pred, p.n_gpus)),
        assumptions=tables.assumptions(spec, gpu, p.precision, p.disk, p.disk == "nfs", pred),
        energy_note=tables.energy_note(p.strategy, p.n_gpus, pred).strip(),
        energy_caption=tables.energy_caption(), notes=list(pred.notes),
        calibrated_with_rc=pred.calibrated, trust=n_trust)


# ── Quality ────────────────────────────────────────────────────────────────────────────────

def quality(predictor: Predictor, params: predictor_schemas.PredictorParams) -> predictor_schemas.QualityView:
    p = check(params, predictor.known_models())
    spec = model_card(predictor.profiles, p)
    q = predict_quality(p.model, dataset_size=p.train, epochs=p.epochs, calibrated=spec.calibrated)
    snap = predictor.engine.snapshot()
    on_bigearthnet = p.dataset.startswith(PRIOR_DATASET)
    note = (tr("Anchored to BigEarthNet runs of this model family and scaled to the dataset size.",
               "Anclado a runs de BigEarthNet de esta familia de modelos y escalado al tamaño del "
               "dataset.")
            if on_bigearthnet else
            tr("The prior is anchored to BigEarthNet runs: for another dataset it is only a "
               "starting point, not something to compare with.",
               "El prior está anclado a runs de BigEarthNet: para otro dataset es solo un punto "
               "de partida, no algo con lo que comparar."))
    return predictor_schemas.QualityView(
        prior_applies=on_bigearthnet, prior_note=note, expected_best_f1=q.expected_best_f1,
        band=q.band, confidence=q.confidence, best_epoch=q.best_epoch,
        early_stop_epoch=q.early_stop_epoch,
        curve=[predictor_schemas.QualityPoint(epoch=e, val_f1=v, train_f1=t)
               for e, v, t in zip(q.curve_epochs, q.curve_val_f1, q.curve_train_f1, strict=True)],
        notes=list(q.notes),
        groups=[predictor_schemas.ErrorGroupRow(gpu=g.gpu, kind=_kind_label(g.kind), n=g.n,
                                      median_abs_pct=g.median_abs_pct,
                                      mean_signed_pct=g.mean_signed_pct, within_pct=g.within_pct)
                for g in error_groups(snap.records)],
        done=snap.done, total=snap.total, running=snap.running)


def _kind_label(kind: str) -> str:
    return {IN_SAMPLE: "calibration (in-sample)",
            OUT_OF_SAMPLE: "validation (out-of-sample)"}.get(kind, kind)


# ── Scaling and cost ───────────────────────────────────────────────────────────────────────

def _costs(total_hours: float, gpu_name: str) -> list[predictor_schemas.CostRow]:
    rows = [r for r in estimate_costs(total_hours, gpu_name) if r["usd_per_hour"] > 0][:6]
    return [predictor_schemas.CostRow(provider=r["provider"], gpu=r["gpu"], usd_per_hour=r["usd_per_hour"],
                            cost_usd=r["cost_usd"], scaled=bool(r["scaled"])) for r in rows]


def scaling(predictor: Predictor, params: predictor_schemas.PredictorParams) -> predictor_schemas.PredictorScalingView:
    p = check(params, predictor.known_models())
    spec = model_card(predictor.profiles, p)
    used = p.strategy if p.strategy in DISTRIBUTED else "ddp"
    note = ("" if p.strategy in DISTRIBUTED else
            tr("{s} does not scale with data parallelism; the points show what the same job "
               "would do with DDP.",
               "{s} no escala con paralelismo de datos; los puntos muestran lo que haría el mismo "
               "trabajo con DDP.", s=p.strategy.replace("_", " ").capitalize()))
    points = []
    for n in SCALING_GPUS:
        pr = _predict(p, spec, n_gpus=n, strategy=used)
        if pr is None:
            continue
        points.append(predictor_schemas.PredictorScalingPoint(
            n_gpus=n, epoch_s=pr.time_per_epoch_total_s, train_epoch_s=pr.time_per_epoch_train_s,
            speedup=pr.speedup, efficiency=pr.efficiency, bottleneck=pr.bottleneck,
            vram_gb=pr.vram_per_gpu_gb, fits=pr.fits_in_memory,
            energy_total_wh=pr.energy_total_wh))
    chosen = _predict(p, spec)
    if chosen is None:
        raise BadParams(_not_modelled())
    hours = chosen.time_total_s / 3600 * (p.n_gpus if p.strategy in DISTRIBUTED else 1)
    return predictor_schemas.PredictorScalingView(strategy_used=used, note=note, points=points, gpu_hours=hours,
                               cost=_costs(hours, p.gpu))


# ── Recommended settings ───────────────────────────────────────────────────────────────────

def recommend_settings(predictor: Predictor, params: predictor_schemas.PredictorParams,
                       hours: float | None = None) -> predictor_schemas.RecommendView:
    """Batch, strategy and precision for the network and the GPUs of ``params`` (its own are ignored),
    and the epochs that fit in ``hours``."""
    p = check(params.model_copy(update={"strategy": "ddp" if params.n_gpus > 1 else "single"}),
              predictor.known_models())
    spec = model_card(predictor.profiles, p)
    gpu = GPU_TABLE[p.gpu]
    record = trust(predictor, p.gpu)
    rec = recommend(spec, gpu, p.n_gpus, p.train, p.val, p.disk, p.rc)
    base = {"n_gpus_available": p.n_gpus, "gpu_vram_gb": gpu.vram_gb, "hours": hours, "trust": record}
    if rec is None:
        return predictor_schemas.RecommendView(params=None, **base)
    split = rec.n_gpus if rec.strategy == "ddp" else 1

    def fit(epoch_s: float, error_pct: float = 0.0) -> int | None:
        return None if hours is None else epochs_in(hours, epoch_s, error_pct)

    best = rec.chosen.prediction
    epoch_s = best.time_per_epoch_total_s
    epochs_fit = fit(epoch_s)
    chosen = p.model_copy(update={
        "strategy": rec.strategy, "n_gpus": rec.n_gpus, "precision": rec.precision,
        "batch": rec.chosen.batch_per_gpu * split, "micro_batches": DEFAULT_MICRO_BATCHES,
        "epochs": min(max(epochs_fit, 1), LIMITS.epochs[1]) if epochs_fit is not None else p.epochs})
    return predictor_schemas.RecommendView(
        params=chosen, batch_per_gpu=rec.chosen.batch_per_gpu, epoch_s=epoch_s,
        vram_gb=best.vram_per_gpu_gb, bottleneck=best.bottleneck, reason=rec.reason,
        epochs_fit=epochs_fit,
        epochs_safe=(fit(epoch_s, record.median_abs_pct)
                     if record.median_abs_pct is not None and record.median_abs_pct < 100 else None),
        options=[predictor_schemas.RecommendedBatch(
            batch_per_gpu=o.batch_per_gpu, batch=o.batch_per_gpu * split,
            epoch_s=o.prediction.time_per_epoch_total_s, vram_gb=o.prediction.vram_per_gpu_gb,
            energy_epoch_wh=o.prediction.energy_per_epoch_wh,
            epochs_fit=fit(o.prediction.time_per_epoch_total_s), chosen=o is rec.chosen)
            for o in rec.options],
        notes=list(best.notes), **base)


# ── Benchmark reports ──────────────────────────────────────────────────────────────────────

def _bench_paths(store: RunStore) -> dict[str, Path]:
    return {p.stem: p for p in discover_benchmark_csvs(store.root)}


def _bench_label(path: Path, meta: Mapping) -> str:
    when = re.search(r"(\d{2})(\d{2})(\d{4})_(\d{2})(\d{2})", path.name)
    stamp = f"{when[1]}/{when[2]}/{when[3]} {when[4]}:{when[5]}" if when else path.stem
    gpu = str(meta.get("hardware_name", "?"))
    return tr("{m} on {g}, {s}", "{m} en {g}, {s}", m=str(meta.get("model_name", "?")), g=gpu, s=stamp)


def _env_of(path: Path, root: Path) -> str:
    try:
        parts = path.relative_to(root / "logs").parts
    except ValueError:
        return "?"
    return parts[0] if len(parts) > 1 else "?"


def benchmarks(store: RunStore) -> list[predictor_schemas.BenchmarkItem]:
    items = []
    for stem, path in _bench_paths(store).items():
        try:
            meta, _table = parse_benchmark_csv(path)
        except (OSError, ValueError):
            continue
        items.append(predictor_schemas.BenchmarkItem(
            id=stem, label=_bench_label(path, meta), env=_env_of(path, store.root),
            model=str(meta.get("model_name", "?")), gpu=str(meta.get("hardware_name", "?"))))
    return items


def _float(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _int(value) -> int | None:
    v = _float(value)
    return None if v is None else int(v)


def _throughput_column(table) -> str | None:
    for col in ("imgs_per_s_train", "imgs_per_s"):
        if col in table.columns and table[col].notna().any():
            return col
    return None


def benchmark(store: RunStore, bench_id: str, epochs: int = 30) -> predictor_schemas.BenchmarkView | None:
    """One report of ``paravit benchmark`` (None if there is none with that id)."""
    if not _BENCHMARK_ID.fullmatch(bench_id):
        return None
    path = _bench_paths(store).get(bench_id)
    if path is None:
        return None
    meta, table = parse_benchmark_csv(path)
    viable = table[table["oom"] == "no"].copy() if "oom" in table.columns else table.copy()
    col = _throughput_column(viable)
    per_epoch = next((c for c in ("est_total_min_per_epoch", "est_min_per_epoch_30ep")
                      if c in table.columns), None)
    best = _float(viable[col].max()) if col and not viable.empty else None
    fastest = _float(viable[per_epoch].min()) if per_epoch and not viable.empty else None
    max_batch = (_int(viable["batch_size"].max())
                 if "batch_size" in viable.columns and not viable.empty else None)
    ratio = _float((meta.get("dataset") or {}).get("io_bottleneck_ratio")) or 0.0
    bound = "io" if ratio > 1.2 else ("compute" if ratio else "")
    gpu_name = str(meta.get("hardware_name", "-"))

    rows = []
    for rec in table.to_dict("records"):
        batch = _int(rec.get("batch_size"))
        if batch is None:
            continue
        rows.append(predictor_schemas.BenchmarkRow(
            batch=batch, trace=str(rec.get("trace_mode", "")),
            img_s_train=_float(rec.get(col)) if col else None,
            img_s_eval=_float(rec.get("imgs_per_s_eval")), peak_vram_gb=_float(rec.get("peak_vram_gb")),
            oom=str(rec.get("oom", "no")) == "yes",
            epoch_min=_float(rec.get(per_epoch)) if per_epoch else None))

    cmp = meta.get("precision_cmp") or {}
    precision = None
    if _float(cmp.get("fp32_imgs_s")) and _float(cmp.get("tc_imgs_s")):
        precision = predictor_schemas.BenchmarkPrecision(
            fp32_img_s=_float(cmp["fp32_imgs_s"]) or 0.0, tc_img_s=_float(cmp["tc_imgs_s"]) or 0.0,
            tc_precision=str(cmp.get("tc_precision", "amp")), speedup=_float(cmp.get("speedup")) or 0.0)

    ddp = []
    scen = parse_ddp_scenarios(meta)
    if not scen.empty and "n_gpus" in scen.columns:
        for rec in scen.to_dict("records"):
            n = _int(rec.get("n_gpus"))
            if n is None:
                continue
            ddp.append(predictor_schemas.BenchmarkDdpRow(
                n_gpus=n, global_batch=_int(rec.get("global_batch")), speedup=_float(rec.get("speedup")),
                efficiency_pct=_float(rec.get("efficiency_pct")), bottleneck=str(rec.get("bottleneck", "") or ""),
                train_epoch_min=_float(rec.get("time_train_epoch_min")), total_h=_float(rec.get("time_total_h"))))

    gpu_hours = fastest * epochs / 60.0 if fastest else None
    return predictor_schemas.BenchmarkView(
        id=bench_id, model=str(meta.get("model_name", "-")), gpu=gpu_name,
        vram_gb=_float(meta.get("total_vram_gb")), free_vram_gb=_float(meta.get("free_vram_gb")),
        params_m=_float(meta.get("total_params_M")),
        sentence=benchmark_line(str(meta.get("model_name", "-")), gpu_name, best, fastest, max_batch) or "",
        best_img_s=best, fastest_epoch_min=fastest, max_batch=max_batch, bound=bound, rows=rows,
        precision=precision, ddp=ddp, study=_study(meta), details=_details(meta), epochs=epochs, gpu_hours=gpu_hours,
        cost=_costs(gpu_hours, gpu_name) if gpu_hours else [])


def _study(meta: Mapping) -> predictor_schemas.BenchmarkStudy | None:
    """The learning-rate sweep and the loss of the short training of the report, if it did them."""
    study = meta.get("study") or {}

    def points(xs: str, losses: str) -> list[predictor_schemas.StudyPoint]:
        return [predictor_schemas.StudyPoint(x=x, loss=y) for x, y in zip(study.get(xs, []), study.get(losses, []))
                if math.isfinite(x) and math.isfinite(y)]

    curve, steps = points("lr_curve_lrs", "lr_curve_losses"), points("conv_steps", "conv_losses")
    if not curve and not steps:
        return None
    lr = study.get("lr") or {}
    suggested = _float(lr.get("suggested_lr"))
    if suggested and curve and suggested <= curve[0].x * 1.01:
        suggested = None
    # The reports without ``n_images`` always said 8 (docs/web_v2.md): their batch is left out.
    grad = study.get("grad") or {}
    images = _float(grad.get("n_images")) if grad.get("noise_scale") else None
    batch = _float(grad.get("suggested_batch_size")) if images else None
    return predictor_schemas.BenchmarkStudy(
        pretrained=study.get("weights") == "pretrained",
        suggested_lr=suggested or None, min_loss_lr=_float(lr.get("min_loss_lr")) or None,
        diverged_lr=_float(lr.get("diverged_lr")) or None, suggested_batch=int(batch) if batch else None,
        noise_images=int(images) if images else None, lr_curve=curve, steps=steps)


def _details(meta: Mapping) -> list[str]:
    """System, memory and disk lines of a report."""
    out = []
    gpu = meta.get("gpu") or {}
    if gpu.get("cuda_cores"):
        out.append(tr("{a}, compute capability {c}, {s} SMs, {cc} CUDA cores, {t} Tensor cores",
                      "{a}, compute capability {c}, {s} SM, {cc} núcleos CUDA, {t} Tensor Cores",
                      a=gpu.get("architecture", "-"), c=gpu.get("compute_capability", "-"),
                      s=gpu.get("sm_count", "-"), cc=fmt_int(float(gpu["cuda_cores"])),
                      t=fmt_int(float(gpu.get("tensor_cores", 0) or 0))))
    cpu = meta.get("cpu") or {}
    if cpu:
        out.append(tr("CPU: {l} logical and {p} physical cores, {r} GB RAM",
                      "CPU: {l} núcleos lógicos y {p} físicos, {r} GB de RAM",
                      l=cpu.get("logical_cores", "-"), p=cpu.get("physical_cores", "-"),
                      r=cpu.get("ram_total_gb", "-")))
    disk = meta.get("disk") or {}
    if disk:
        out.append(tr("Disk: {t}, NFS {n}, {r} MB/s", "Disco: {t}, NFS {n}, {r} MB/s",
                      t=disk.get("type", "-"), n=disk.get("is_nfs", "no"),
                      r=disk.get("read_mb_per_s", "-")))
    if any(k in meta for k in ("weight_mb", "gradient_mb", "optimizer_mb", "activation_mb_per_image")):
        out.append(tr("Memory: weights {w} MB, gradients {g} MB, AdamW {o} MB, activations {a} MB "
                      "per image",
                      "Memoria: pesos {w} MB, gradientes {g} MB, AdamW {o} MB, activaciones {a} MB "
                      "por imagen", w=meta.get("weight_mb", "-"), g=meta.get("gradient_mb", "-"),
                      o=meta.get("optimizer_mb", "-"), a=meta.get("activation_mb_per_image", "-")))
    return out


# ── Against real runs ──────────────────────────────────────────────────────────────────────

def run_predictions(predictor: Predictor) -> predictor_schemas.RunPredictions:
    snap = predictor.engine.snapshot()
    rows = [predictor_schemas.RunPredictionRow(
        run_id=r.run_id, gpu=r.gpu, gpu_known=r.gpu_known, n_gpus=r.n_gpus,
        batch_per_gpu=r.batch_per_gpu, img_size=r.img_size, n_train=r.n_train,
        predicted_s=r.predicted_s, measured_s=r.measured_s, error_pct=r.error_pct,
        predicted_wh=r.predicted_wh, measured_wh=r.measured_wh, kind=_kind_label(r.kind),
        throughput=r.throughput, skipped=r.skipped, notes=list(r.notes),
        benchmark_s=r.benchmark_s, benchmark_error_pct=r.benchmark_error_pct) for r in snap.records]
    return predictor_schemas.RunPredictions(rows=rows, done=snap.done, total=snap.total, running=snap.running)


# ── From a run to the form ─────────────────────────────────────────────────────────────────

def run_setup(store: RunStore, run: RunInfo) -> predictor_schemas.PredictionSetup:
    """The Predictor's form as the run was set up (what it recorded, nothing guessed)."""
    config = read_config_line(run.log_path)
    meta, _table = None, None
    inputs = inputs_from_run(
        model=run.model, dataset=run.dataset, mode=run.mode, precision=run.precision or "fp32",
        manifest=read_manifest(run.manifest_path), config_line=config,
        fallback_sizes=run_sizes(config, meta), fallback_gpu=benchmark_gpu(meta),
        dataset_info=lambda _name: None)
    gpu = gpu_spec(inputs.gpu) if inputs.gpu else None
    missing = [what for what, ok in (
        (tr("the model", "el modelo"), bool(run.model)), (tr("the GPU", "la GPU"), gpu is not None),
        (tr("the dataset size", "el tamaño del dataset"), inputs.n_train is not None),
        (tr("the batch size", "el tamaño del batch"), inputs.batch_per_gpu is not None),
        (tr("the number of GPUs", "el número de GPU"), inputs.n_gpus is not None)) if not ok]
    if missing or inputs.strategy not in STRATEGIES:
        reason = (tr("The run does not record {m}.", "El run no registra {m}.", m=", ".join(missing))
                  if missing else tr("The predictor does not model the {s} strategy.",
                                     "El predictor no modela la estrategia {s}.", s=inputs.strategy))
        return predictor_schemas.PredictionSetup(available=False, reason=reason)
    n_gpus = inputs.n_gpus or 1
    data_parallel = inputs.strategy in DISTRIBUTED
    batch = (inputs.batch_per_gpu or 1) * (n_gpus if data_parallel else 1)
    img = inputs.img_size if inputs.img_size in IMG_SIZES else None
    notes = list(inputs.notes)
    if img is None:
        notes.append(tr("The run used {s} px, which the form does not offer; 224 px is set.",
                        "El run usó {s} px, que el formulario no ofrece; se fija 224 px.",
                        s=inputs.img_size))
    epochs = _epochs_of(read_manifest(run.manifest_path), config)
    dataset = next((d.id for d in PRESETS if inputs.dataset == d.id.split("_")[0]
                    and d.train == inputs.n_train), CUSTOM)
    params = predictor_schemas.PredictorParams(
        model=run.model,
        gpu=gpu.name if gpu else "", strategy=inputs.strategy, n_gpus=n_gpus,
        micro_batches=inputs.micro_batches or DEFAULT_MICRO_BATCHES, precision=inputs.precision if inputs.precision in PRECISIONS else "fp32",
        disk=inputs.disk, dataset=dataset, train=inputs.n_train or 0, val=inputs.n_val, batch=batch,
        epochs=epochs, img_size=img or DEFAULT_IMG_SIZE, in_chans=3, num_classes=19, rc=None)
    return predictor_schemas.PredictionSetup(available=True, params=params, notes=notes)


def run_live_estimate(predictor: Predictor, run: RunInfo) -> predictor_schemas.RunLiveEstimate:
    """The predictor's answer for ``run`` as it was set up (manifest, then the ``Configuración:``
    line; nothing guessed), for the live console. A model outside the curated table is profiled in
    a child process the first time, which can take a few seconds."""
    found = predictor.engine.live_estimate(run)
    if found is None:
        return predictor_schemas.RunLiveEstimate(available=False, reason=tr(
            "The predictor models full fine-tuning, not a linear probe.",
            "El predictor modela el ajuste completo, no una sonda lineal."))
    inputs, est = found
    known = gpu_spec(inputs.gpu) if inputs.gpu else None
    gpu = known.name if known else inputs.gpu
    common = dict(gpu=gpu, n_gpus=inputs.n_gpus, batch_per_gpu=inputs.batch_per_gpu,
                  img_size=inputs.img_size, precision=inputs.precision, notes=list(est.notes))
    if est.predicted_s is None:
        return predictor_schemas.RunLiveEstimate(available=False, reason=est.skipped, **common)
    return predictor_schemas.RunLiveEstimate(
        available=True, epoch_s=est.predicted_s, train_epoch_s=est.train_s,
        eval_epoch_s=est.eval_s, train_samples_per_s=est.process_rate,
        compute_samples_per_s=est.train_ips_per_gpu, vram_gb=est.vram_gb,
        energy_epoch_wh=est.energy_wh, throughput=describe_throughput(est.throughput_model),
        bottleneck=est.bottleneck,
        kind=kind_of(inputs.strategy, inputs.precision, run.model, gpu), **common)


def run_check(predictor: Predictor, run: RunInfo) -> predictor_schemas.RunCheckView:
    """``run`` next to what the predictor says of its setup and to a benchmark of that setup. The
    prediction is computed now, with today's formulas; the run never fed it."""
    c = predictor.engine.check(run)
    if c is None:
        return predictor_schemas.RunCheckView(available=False, reason=tr(
            "The predictor models full fine-tuning, not a linear probe.",
            "El predictor modela el ajuste completo, no una sonda lineal."))
    inp = c.inputs
    known = gpu_spec(inp.gpu) if inp.gpu else None
    gpu = known.name if known else inp.gpu
    setup = ", ".join(filter(None, (
        f"{inp.n_gpus} x {gpu}" if gpu and (inp.n_gpus or 1) > 1 else gpu,
        tr("batch {b}", "batch {b}", b=inp.batch_per_gpu) if inp.batch_per_gpu else "",
        inp.precision, f"{inp.img_size} px")))
    view = predictor_schemas.RunCheckView(
        available=bool(c.rows), setup=setup, no_prediction=c.estimate.skipped,
        prediction_notes=list(c.estimate.notes), kind=_kind_label(c.kind),
        benchmark_id=c.benchmark.report if c.benchmark else None, no_benchmark=c.no_benchmark,
        benchmark_notes=list(c.benchmark.notes) if c.benchmark else [], gpu=gpu,
        run_notes=[tr("This run recorded the energy of only one of its GPUs, so it is not compared.",
                      "Este run solo registró la energía de una de sus GPU, así que no se compara.")]
        if c.partial_energy else [],
        can_measure=inp.strategy in ("single", "ddp") and gpu is not None,
        rows=[predictor_schemas.RunCheckRow(
            key=r.key, predicted=r.predicted, benchmark=r.benchmark, measured=r.measured,
            predicted_error_pct=r.predicted_error, benchmark_error_pct=r.benchmark_error)
            for r in c.rows if r.measured is not None])
    if not view.available:
        view.reason = (tr("No epoch has finished yet.", "Todavía no ha terminado ninguna época.")
                       if not c.estimate.skipped or c.benchmark else
                       tr("There is no prediction or benchmark to compare with. {p}. {b}",
                          "No hay predicción ni benchmark con los que comparar. {p}. {b}",
                          p=c.estimate.skipped[:1].upper() + c.estimate.skipped[1:], b=c.no_benchmark))
    return view


def _epochs_of(manifest: Mapping | None, config: Mapping[str, str]) -> int:
    """Epochs the run was planned for: its manifest, then its config line."""
    planned = ((manifest or {}).get("config") or {}).get("training", {}).get("epochs")
    m = re.match(r"\d+", str(planned if planned is not None else config.get("epochs", "")))
    return min(max(int(m.group()), 1), LIMITS.epochs[1]) if m else DEFAULT.epochs
