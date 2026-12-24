"""Logic of the Launch page: form options, the ``JobSpec`` and the estimate.

The page (``frontend/src/pages/Launch.tsx``) only draws the form. What each strategy needs from the GPUs,
how the form values become a ``JobSpec`` and what the analytic predictor says about it lives
here, so it can be tested without a browser. Nothing in this module imports torch: the model
profile (needed only for models outside the curated table) is imported where it is used.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import yaml

from src.config_io import load_config
from src.jobs.hardware import GpuInfo
from src.jobs.preflight import is_taken
from src.jobs.spec import (CONFIGS_DIR, FNS, INSPECTS, LAYERS, OVERRIDE_KEYS, PRECISIONS, PRESETS,
                           TRACES, JobSpec)
from src.performance_model import (
    DEFAULT_MICRO_BATCHES, MODEL_TABLE, THROUGHPUT_FITS, THROUGHPUT_MEASURED, USABLE_VRAM_FRACTION,
    ModelSpec, estimate_vram_gb, gpu_spec, predict, slow_in_fp32,
)
from src.prediction_range import time_range
from src.training.strategies import available_strategies, get_strategy
from src.runs import run_estimate

#: Words that mark a config as not meant to be launched from the form.
_EXCLUDED_WORDS = ("demo", "test")
_EXCLUDED_PREFIX = "eval_"
_DEFAULT_DATASET = "bigearthnet"
_MB_PER_GB = 1024.0
#: Strategies that put one process on several GPUs or one process per GPU.
_MULTI_GPU = ("ddp", "fsdp", "model_parallel", "pipeline")
_DATA_PARALLEL = ("ddp", "fsdp", "heterogeneous")
LOGGING_LEVELS = ("Basic", "Full", "Custom")
_FULL = "full"


# ── Configs ──────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ConfigOption:
    """A training config of ``configs/`` and what it declares (the form's defaults)."""
    path: str                         # relative to the repository, e.g. configs/train.yaml
    dataset: str
    model: str | None
    epochs: int | None
    batch_size: int | None
    seed: int | None
    img_size: int | None
    precision: str | None = None      # only if the config fixes it
    uncounted: bool = False           # work that the predictor leaves out (see _uncounted)
    zero_optimizer: bool = False      # distributed.zero_optimizer (ZeRO-1; only ddp honours it)

    @property
    def label(self) -> str:
        return f"{Path(self.path).name} ({self.dataset})"


def _int(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _uncounted(cfg: dict) -> bool:
    """Whether the config asks for work whose time the predictor does not count."""
    data, model, train, spread = (cfg.get(k) or {} for k in ("data", "model", "training", "distributed"))
    return bool(data.get("color_jitter") or model.get("freeze_backbone") or train.get("grad_checkpointing")
                or spread.get("comm_hook") not in (None, "none"))


def _deep_or_uncounted(spec: JobSpec) -> bool:
    """The same for what the form adds: every inspection but the summary hooks every module."""
    if spec.trace == "deep" or set(spec.inspect) - {"model-summary"}:
        return True
    changed: dict[str, dict] = {}
    for key, _, value in (o.partition("=") for o in spec.overrides):
        section, _, name = key.strip().partition(".")
        try:
            changed.setdefault(section, {})[name] = yaml.safe_load(value)
        except yaml.YAMLError:                                   # the form says what is wrong with it
            return True
    return _uncounted(changed)


def config_option(path: Path, root: Path | None = None) -> ConfigOption | None:
    """What the config at ``path`` declares, or ``None`` if it cannot be read."""
    try:
        cfg = load_config(path)
    except SystemExit:
        return None
    data, model, train = (cfg.get(k) or {} for k in ("data", "model", "training"))
    rel = path.relative_to(root) if root and root in path.parents else path
    name = model.get("name")
    return ConfigOption(
        path=str(rel), dataset=str(data.get("name", _DEFAULT_DATASET)).lower(),
        model=str(name) if name else None, epochs=_int(train.get("epochs")),
        batch_size=_int(train.get("batch_size")), seed=_int(train.get("seed")),
        img_size=_int(model.get("img_size")) or _int(data.get("image_size")),
        precision=str(train["precision"]) if train.get("precision") else None,
        uncounted=_uncounted(cfg),
        zero_optimizer=(cfg.get("distributed") or {}).get("zero_optimizer") is True)


def is_launchable(path: Path) -> bool:
    """Training configs only: evaluation, demo and test configs are left out."""
    stem = path.stem.lower()
    if stem.startswith("hf_"):               # written by the download of a dataset, whose name can say anything
        return True
    return not (stem.startswith(_EXCLUDED_PREFIX) or any(w in stem for w in _EXCLUDED_WORDS))


def train_configs(configs_dir: Path | None = None, root: Path | None = None) -> list[ConfigOption]:
    """The training configs of ``configs/`` (top level), ``train.yaml`` first."""
    base = Path(configs_dir or CONFIGS_DIR)
    root = root or base.parent
    found = [c for p in sorted(base.glob("*.yaml")) if is_launchable(p)
             and (c := config_option(p, root)) is not None]
    found.sort(key=lambda c: (Path(c.path).name != "train.yaml", c.path))
    return found


def frequent_models(run_models: Sequence[str] = (), extra: Sequence[str | None] = ()) -> list[str]:
    """Models worth offering: the curated table, those of past runs and the configs' own."""
    names = {*MODEL_TABLE, *(m for m in run_models if m), *(m for m in extra if m)}
    return sorted(names)


# ── Strategies and GPUs ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class StrategyOption:
    name: str
    enabled: bool
    reason: str = ""                  # why it is disabled (shown as the widget's help)
    min_gpus: int = 1
    max_gpus: int | None = None       # None = no limit


def _requirements(name: str) -> tuple[int, int | None]:
    """``(min, max)`` GPUs the strategy needs on one machine."""
    if name == "single" or name == "heterogeneous":
        return 1, 1
    return 2, None


def strategy_options(gpus: Sequence[GpuInfo]) -> list[StrategyOption]:
    """Every registered strategy, enabled only when this machine can run it."""
    have = len(gpus)
    options = []
    for name in available_strategies():
        low, high = _requirements(name)
        reason = ""
        if have == 0:
            reason = "No NVIDIA GPU detected."
        elif have < low:
            reason = f"Needs {low} GPUs, this machine has {have}."
        options.append(StrategyOption(name, not reason, reason, low, high))
    return options


def is_free(gpu: GpuInfo) -> bool:
    return not is_taken(gpu) and not gpu.processes


def default_gpus(strategy: str, gpus: Sequence[GpuInfo]) -> list[int]:
    """GPU indices to preselect: the free ones (as many as the strategy takes), else none."""
    low, high = _requirements(strategy)
    free = [g.index for g in gpus if is_free(g)]
    free = free[:high] if high else free
    return free if len(free) >= low else []


def gpu_selection_problems(strategy: str, selected: Sequence[int]) -> list[str]:
    """What is wrong with the chosen GPUs for the strategy (beyond ``JobSpec.validate``)."""
    low, high = _requirements(strategy)
    n = len(selected)
    if n == 0:
        return ["Select at least one GPU."]
    if n < low:
        return [f"{strategy} needs at least {low} GPUs, {n} selected."]
    if high is not None and n > high:
        return [f"{strategy} uses {high} GPU, {n} selected."]
    return []


# ── Logging ──────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Logging:
    monitor: bool = False
    trace: str = "simple"
    layers: tuple[str, ...] = ()
    fn: tuple[str, ...] = ()
    inspect: tuple[str, ...] = ()


def logging_for_preset(level: str, strategy: str, custom: Logging | None = None) -> Logging:
    """The logging options of Basic / Full / Custom, trimmed to what the strategy honours
    (model-parallel strategies have no deep trace or inspection)."""
    if level == "Custom" and custom is not None:
        chosen = custom
    elif level == "Full":
        p = PRESETS[_FULL]
        chosen = Logging(p["monitor"], p["trace"], tuple(p["layers"]), tuple(p["fn"]),
                         tuple(p["inspect"]))
    else:
        chosen = Logging(**{k: v for k, v in PRESETS["basic"].items()})
    try:
        spec = get_strategy(strategy)
    except ValueError:
        return chosen
    trace = chosen.trace if chosen.trace in spec.trace_choices else spec.trace_choices[-1]
    inspect = () if "inspect" in spec.unsupported else chosen.inspect
    monitor = chosen.monitor and "monitor" not in spec.unsupported
    return Logging(monitor, trace, chosen.layers, chosen.fn, inspect)


def trace_choices(strategy: str) -> tuple[str, ...]:
    """Trace modes the strategy has, without ``off`` (a detached job needs a manifest)."""
    try:
        return tuple(t for t in get_strategy(strategy).trace_choices if t in TRACES and t != "off")
    except ValueError:
        return ("simple",)


def monitor_supported(strategy: str) -> bool:
    try:
        return "monitor" not in get_strategy(strategy).unsupported
    except ValueError:
        return True


def inspect_supported(strategy: str) -> bool:
    try:
        return "inspect" not in get_strategy(strategy).unsupported
    except ValueError:
        return True


def hides_batch_and_precision(strategy: str) -> bool:
    """Strategies whose own loop ignores the batch size and the precision of the form."""
    try:
        u = get_strategy(strategy).unsupported
    except ValueError:
        return False
    return "batch_size" in u or "precision" in u


# ── Values -> JobSpec ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FormValues:
    strategy: str
    config: str
    model: str | None = None
    gpus: tuple[int, ...] = ()
    epochs: int | None = None
    batch_size: int | None = None
    precision: str | None = None
    seed: int | None = None
    logging: Logging = field(default_factory=Logging)
    micro_batches: int | None = None
    overrides: dict[str, str] = field(default_factory=dict)   # allowed --set keys -> value
    machine: str | None = None


def build_spec(values: FormValues, defaults: ConfigOption | None = None) -> JobSpec:
    """The ``JobSpec`` of the form. Values equal to the config's own are left out of the
    command so the config keeps being the source of truth; nothing is validated here
    (``JobSpec.validate`` does, with the same rules as the CLI)."""
    def _differs(value, default):
        return None if value is None or value == default else value

    d = defaults
    hetero = hides_batch_and_precision(values.strategy)
    log = values.logging
    overrides = tuple(f"{k}={str(v).strip()}" for k, v in values.overrides.items()
                      if k in OVERRIDE_KEYS and str(v).strip())
    return JobSpec(
        strategy=values.strategy, config=values.config,
        model=_differs(values.model, d.model if d else None),
        epochs=_differs(values.epochs, d.epochs if d else None),
        seed=_differs(values.seed, d.seed if d else None),
        batch_size=None if hetero else _differs(values.batch_size, d.batch_size if d else None),
        precision=None if hetero or values.precision in (None, "fp32") else values.precision,
        trace=log.trace, layers=log.layers, fn=log.fn, monitor=log.monitor, inspect=log.inspect,
        n_gpus=(len(values.gpus) or 2) if values.strategy == "ddp" else 2,
        micro_batches=values.micro_batches if values.strategy == "pipeline" else None,
        gpus=values.gpus, machine=values.machine, overrides=overrides)


def form_problems(values: FormValues, spec: JobSpec) -> list[str]:
    """Every reason the launch is not possible: the GPU rules and ``JobSpec.validate``."""
    return gpu_selection_problems(values.strategy, values.gpus) + spec.validate()


# ── Estimate ─────────────────────────────────────────────────────────────────────────

#: Typical error of the predictor, by how the throughput is obtained (docs/performance_model.md
#: section 8 and "Validación con entrenamientos reales"). Time per epoch of real trainings, mean
#: absolute error over the different setups (``scripts/prediction_range_study.py report``, 24/12/2026).
#: The V100 has no such training in fp32: its figure is the one of its benchmarks, each network left out.
_ERR_THREE_TERM = {"amp": {"RTX 3060 Ti": 11, "Tesla T4": 17, "Tesla V100": 15, "V100-PCIE": 15},
                   "fp32": {"RTX 3060 Ti": 11, "Tesla T4": 11, "Tesla V100": 14, "V100-PCIE": 14}}
_ERR_SLOW_FP32 = "up to 3 times slower"       # ConvNeXt, performance_model.slow_in_fp32
_ERR_TRANSFERRED = "20 to 45 %"      # datasheet transfer to a GPU without its own fit (19 % at
                                     # 512 px on the 3060 Ti, x1.46 on the T4 at 224 px)
_ERR_FLOPS_ONLY = "50 % or more"     # MFU only (tf32/bf16): 54 % at 512 px, 114 % at 224 px
_ERR_MEMORY = "about 4 %"            # 150 measured peaks, in-sample (AMP 3.9 %, fp32 2.3 %)


@dataclass(frozen=True)
class Estimate:
    """What the predictor says about a form (``skipped`` is why there is no estimate)."""
    skipped: str = ""
    gpu: str = ""
    n_gpus: int = 1
    epoch_s: float = 0.0
    total_s: float = 0.0
    vram_gb: float = 0.0
    free_gb: float | None = None          # free memory of the chosen GPU, None if unknown
    capacity_gb: float = 0.0
    fits: bool = True
    max_batch: int = 0                    # largest batch per GPU that fits (0 = none)
    energy_wh: float = 0.0                # whole run
    total_range_s: tuple[float, float] | None = None      # where total_s will probably fall
    time_error: str = ""                  # typical error of the time, in words
    memory_error: str = _ERR_MEMORY
    calibrated: bool = False              # the GPU has its own throughput fit
    basis: str = ""                       # how the throughput is obtained
    notes: tuple[str, ...] = ()


def time_error_text(gpu: str, precision: str, throughput_model: str, model: str = "") -> tuple[str, bool]:
    """``(typical error of the time per epoch, throughput fitted on this GPU)`` for this case."""
    spec = gpu_spec(gpu)
    own = spec is not None and spec.name in THROUGHPUT_FITS
    if throughput_model == THROUGHPUT_MEASURED:
        return "calibrated with a measurement", True
    if throughput_model == "three-term":
        if slow_in_fp32(model, precision):
            return _ERR_SLOW_FP32, own
        if own:
            return f"about {_ERR_THREE_TERM[precision].get(spec.name, 15)} %", True
        return _ERR_TRANSFERRED, False
    return _ERR_FLOPS_ONLY, False


def _largest_batch(spec: ModelSpec, free_gb: float, precision: str, stages: int,
                   optimizer_shards: int = 1) -> int:
    """Largest per-GPU batch whose estimated peak fits ``free_gb`` (0 if none, capped at 1024)."""
    best, low, high = 0, 1, 1024
    while low <= high:
        mid = (low + high) // 2
        if estimate_vram_gb(spec, mid, precision, stages, optimizer_shards) <= free_gb:
            best, low = mid, mid + 1
        else:
            high = mid - 1
    return best


def estimate(spec: JobSpec, *, gpu_name: str, n_train: int | None, n_val: int | None,
             in_chans: int | None, num_classes: int | None, img_size: int | None,
             model_name: str | None, epochs: int | None, batch_size: int | None,
             free_gb: float | None = None,
             resolve: run_estimate.SpecResolver | None = None,
             zero_optimizer: bool = False, dataset: str | None = None, uncounted: bool = False) -> Estimate:
    """Analytic estimate of the run of ``spec`` on ``gpu_name``, as ``paravit estimate`` does.

    The per-GPU batch of the form is the global one divided over the data-parallel GPUs (the
    predictor takes the global batch). ``zero_optimizer`` (the config's ``distributed.zero_optimizer``)
    only counts with ``ddp``: Adam's state is split among the GPUs, which lowers the memory (the
    time is not modelled). ``dataset`` gives the disk: no disk floor for a dataset held in memory
    (``run_estimate.disk_of``), as for the run once launched. Nothing is guessed: with a missing
    figure the answer is ``skipped`` with the reason."""
    resolve = resolve or run_estimate.resolve_spec
    need = {"model": model_name, "batch size": batch_size, "epochs": epochs,
            "training images": n_train, "input channels": in_chans, "number of classes": num_classes}
    missing = [k for k, v in need.items() if not v]
    if missing:
        return Estimate(skipped="Missing: " + ", ".join(missing) + ".")
    gpu = gpu_spec(gpu_name)
    if gpu is None:
        return Estimate(skipped=f"GPU '{gpu_name}' is not in the predictor's table.")
    size = img_size or run_estimate.DEFAULT_IMG_SIZE
    model = resolve(model_name, in_chans, num_classes, size)
    if model is None:
        return Estimate(skipped=f"Model '{model_name}' cannot be profiled.")
    strategy = get_strategy(spec.strategy).name
    n = len(spec.gpus) if strategy != "single" and spec.gpus else 1
    n = 1 if strategy == "heterogeneous" else n
    precision = spec.precision or "fp32"
    extra = {"micro_batches": spec.micro_batches or DEFAULT_MICRO_BATCHES} \
        if strategy == "pipeline" else {}
    if zero_optimizer and strategy == "ddp":
        extra["zero1"] = True
    batch = batch_size * (n if strategy in _DATA_PARALLEL else 1)
    p = predict(strategy, model_name, gpu.name, n_gpus=n, dataset_size=n_train, batch=batch,
                precision=precision, epochs=epochs, val_size=n_val, model=model,
                disk_type=run_estimate.disk_of(dataset), **extra)
    if p is None:
        return Estimate(skipped="The predictor does not model this configuration.")
    stages = n if strategy in ("model_parallel", "pipeline") else 1
    per_gpu_batch = p.batch_per_gpu or batch_size
    capacity = gpu.vram_gb
    limit = free_gb if free_gb is not None else capacity * USABLE_VRAM_FRACTION
    fits = p.vram_per_gpu_gb <= limit
    error, calibrated = time_error_text(gpu.name, precision, p.throughput_model, p.model_name)
    around = time_range(p, n_train, uncounted=uncounted or _deep_or_uncounted(spec))
    return Estimate(
        gpu=gpu.name, n_gpus=n, epoch_s=p.time_per_epoch_total_s, total_s=p.time_total_s,
        vram_gb=p.vram_per_gpu_gb, free_gb=free_gb, capacity_gb=capacity, fits=fits,
        max_batch=_largest_batch(model, limit, precision, stages, p.optimizer_shards) if not fits else per_gpu_batch,
        energy_wh=p.energy_total_wh, time_error=error,
        total_range_s=(p.time_total_s * around.low, p.time_total_s * around.high) if around else None,
        calibrated=calibrated,
        basis=run_estimate.describe_throughput(p.throughput_model),
        notes=tuple(p.notes))


def memory_advice(est: Estimate, precision: str) -> str:
    """One line on what to change when the run does not fit (empty if it fits)."""
    if est.skipped or est.fits:
        return ""
    limit = f"{est.free_gb:.1f} GB free" if est.free_gb is not None else \
        f"{est.capacity_gb * USABLE_VRAM_FRACTION:.1f} GB usable"
    tips = []
    if est.max_batch:
        tips.append(f"a batch of {est.max_batch} or less")
    else:
        tips.append("a smaller batch")
    if precision not in ("amp", "bf16"):
        tips.append("mixed precision (amp)")
    tips.append("gradient checkpointing (advanced option training.grad_checkpointing=true)")
    return (f"Needs {est.vram_gb:.1f} GB per GPU and the GPU has {limit}. Try "
            + ", ".join(tips[:-1]) + " or " + tips[-1] + ".")


def free_gb_of(gpu: GpuInfo) -> float:
    """Free memory of a GPU as nvidia-smi reports it, in GB."""
    return max(0.0, (gpu.memory_total_mb - gpu.memory_used_mb) / _MB_PER_GB)


def default_precision(cfg: ConfigOption) -> str:
    """The config's own precision; otherwise ``amp``, which every GPU of the project supports
    (3060 Ti, T4, V100) and what the project trains with almost always."""
    return cfg.precision if cfg.precision in PRECISIONS else "amp"


@dataclass(frozen=True)
class DatasetSize:
    n_train: int
    n_val: int | None
    source: str                       # short phrase for the page


def sizes_from_config(config_path: Path, environ=None) -> DatasetSize | None:
    """Split sizes the config itself points to, once the machine profile is applied.

    BigEarthNet: the ``split`` column of ``data.metadata``; the other datasets: their spec's
    ``class_counts`` (reads only CSV/npz). ``None`` when the files are not on this machine:
    nothing is guessed."""
    from src.machine import apply_profile, select_machine
    try:
        cfg = load_config(config_path)
        selection = select_machine(None, environ=os.environ if environ is None else environ)
        if selection is not None:
            apply_profile(cfg, selection.profile)
        data = cfg.get("data") or {}
        if str(data.get("name", _DEFAULT_DATASET)).lower() == _DEFAULT_DATASET:
            meta = data.get("metadata")
            if not meta or not Path(str(meta)).expanduser().exists():
                return None
            import pandas as pd
            counts = pd.read_parquet(Path(str(meta)).expanduser(),
                                     columns=["split"])["split"].value_counts()
            n_train = int(counts.get("train", 0))
            if not n_train:
                return None
            return DatasetSize(n_train, int(counts.get("validation", 0)) or None,
                               "the config's metadata")
        from src.data.registry import dataset_spec_from_config
        spec = dataset_spec_from_config(cfg)
        if spec.class_counts is None:
            return None
        return DatasetSize(int(spec.class_counts(data, "train")[1]),
                           int(spec.class_counts(data, "val")[1]), "the config's split files")
    except (SystemExit, Exception):         # files missing, unreadable or an unknown dataset
        return None


def sizes_from_runs(runs: Sequence, config: str) -> DatasetSize | None:
    """Sizes of the newest run launched with this very config (not just the same dataset)."""
    for run in sorted(runs, key=lambda r: r.sort_key, reverse=True):
        meta = getattr(run, "meta", None)
        if meta is not None and meta.n_train and config in (meta.command or ""):
            return DatasetSize(meta.n_train, meta.n_val, "the latest run with this config")
    return None


def format_duration(seconds: float) -> str:
    """``1 h 05 min``, ``12 min 30 s`` or ``45 s``."""
    s = int(round(seconds))
    h, rest = divmod(s, 3600)
    m, sec = divmod(rest, 60)
    if h:
        return f"{h} h {m:02d} min"
    if m:
        return f"{m} min {sec:02d} s"
    return f"{sec} s"


# ── Jobs ─────────────────────────────────────────────────────────────────────────────

def short_command(command: Sequence[str], width: int = 80) -> str:
    """The job's command without the interpreter and the module path, cut to ``width``."""
    parts = [c for c in command if c not in ("python", "-m", "torchrun")]
    text = " ".join(str(c) for c in parts)
    return text if len(text) <= width else text[:width - 3] + "..."


def active_machine(environ=None) -> tuple[str, str] | None:
    """``(profile name, why it was selected)`` of this machine, or ``None``."""
    from src.machine import select_machine
    try:
        sel = select_machine(None, environ=os.environ if environ is None else environ)
    except SystemExit:
        return None
    return (sel.profile.name, sel.reason) if sel else None


def image_size(cfg: ConfigOption, overrides: dict[str, str]) -> int | None:
    """Resolution of the run: a ``--set`` of the form wins over the config's own."""
    for key in ("model.img_size", "data.image_size"):
        value = str(overrides.get(key, "")).strip()
        if value.isdigit():
            return int(value)
    return cfg.img_size


def overrides_from(values: dict[str, str]) -> dict[str, str]:
    """Only the allowed ``--set`` keys with a value."""
    return {k: v for k, v in values.items() if k in OVERRIDE_KEYS and str(v).strip()}


__all__ = [  # the names the page imports; the rest is internal
    "ConfigOption", "Estimate", "FormValues", "Logging", "LOGGING_LEVELS", "StrategyOption",
    "build_spec", "default_gpus", "estimate", "form_problems", "format_duration",
    "frequent_models", "free_gb_of", "hides_batch_and_precision", "inspect_supported",
    "monitor_supported",
    "is_free", "image_size", "logging_for_preset", "memory_advice", "short_command", "strategy_options",
    "train_configs", "trace_choices", "default_precision", "sizes_from_config", "sizes_from_runs", "DatasetSize", "active_machine", "overrides_from",
    "FNS", "INSPECTS", "LAYERS", "PRECISIONS", "OVERRIDE_KEYS",
]
