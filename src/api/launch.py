"""Lógica de la página Launch sin HTTP: opciones, comprobación, estimación y vistas de jobs.

Reutiliza ``src/views/launch_form.py`` (lógica pura) y ``src/jobs/``; aquí
solo se traducen sus resultados a los esquemas de la API y a las frases en inglés/español de
``tr()``. Nada de esto importa torch: los perfiles de modelo y de dataset los da el
``ProfileStore`` en un proceso hijo. Las rutas y su seguridad están en ``launch_routes.py``.
"""
from __future__ import annotations

import re
import shlex
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from src.analysis import inspection_cost as ic
from src.api import launch_schemas as ls
from src.api.predictor import IMG_SIZES, Predictor
from src.api.service import RunStore
from src.i18n import tr
from src.jobs import hardware, preflight, runner
from src.jobs.spec import CONFIGS_DIR, OVERRIDE_KEYS, RANGES, JobSpec, gpu_env
from src.performance_model import GPU_TABLE, MODEL_TABLE
from src.training.strategies import available_strategies, get_strategy
from src.views import launch_form as lf

DEFAULT_ESTIMATE_GPU = "Tesla T4"
TAIL_LINES = 200
MAX_TAIL_LINES = 1000
MAX_TAIL_CHARS = 64_000
JOBS_SHOWN = 50
_ATTACH_WINDOW_S = 600           # look for the run of a finished job only this long after launch
_SIZES_TTL_S = 300
_PRESETS = ("basic", "full")
_SEED_MAX = RANGES["seed"]
_WARN_ONLY = preflight.WARN_ONLY
QUEUE_IGNORED = {"no-clash-with-other-jobs"}       # id of the check "no clash with other jobs"

_SIZES: dict[str, tuple[float, lf.DatasetSize | None]] = {}


# ── Options ─────────────────────────────────────────────────────────────────────────────────

def _gb(mb: float) -> float:
    return round(mb / 1024, 2)


def gpu_views(gpus: list[hardware.GpuInfo]) -> list[ls.GpuView]:
    return [ls.GpuView(index=g.index, name=g.name, memory_total_gb=_gb(g.memory_total_mb),
                       memory_used_gb=_gb(g.memory_used_mb), free_gb=round(lf.free_gb_of(g), 2),
                       utilization_pct=g.utilization_pct, processes=len(g.processes),
                       free=lf.is_free(g)) for g in gpus]


def _strategy_reason(have: int, low: int) -> str:
    if have == 0:
        return tr("No NVIDIA GPU detected.", "No se detecta ninguna GPU NVIDIA.")
    if have < low:
        return tr("Needs {low} GPUs, this machine has {have}.",
                  "Necesita {low} GPU y esta máquina tiene {have}.", low=low, have=have)
    return ""


def strategy_choices(gpus: list[hardware.GpuInfo]) -> list[ls.StrategyChoice]:
    out = []
    for name in available_strategies():
        low, high = lf._requirements(name)
        reason = _strategy_reason(len(gpus), low)
        fixed = lf.hides_batch_and_precision(name)
        out.append(ls.StrategyChoice(
            name=name, enabled=not reason, reason=reason, min_gpus=low, max_gpus=high,
            trace_choices=list(lf.trace_choices(name)), inspect_supported=lf.inspect_supported(name),
            fixed_batch_precision=fixed,
            note=tr("Set per rank in the config for this strategy.",
                    "Con esta estrategia se fija por rank en la config.") if fixed else ""))
    return out


def _preset_view(chosen: lf.Logging) -> ls.LoggingPreset:
    return ls.LoggingPreset(monitor=chosen.monitor, trace=chosen.trace, layers=list(chosen.layers),
                            fn=list(chosen.fn), inspect=list(chosen.inspect))


def known_models(predictor: Predictor, configs: list[lf.ConfigOption]) -> list[str]:
    return lf.frequent_models([r.model.split(".", 1)[0] for r in predictor.store.runs() if r.model],
                              [c.model for c in configs])


def options(predictor: Predictor, read_only: bool, locked: bool = False) -> ls.LaunchOptions:
    gpus = hardware.gpus()
    configs = lf.train_configs()
    machine = lf.active_machine()
    return ls.LaunchOptions(
        read_only=read_only, write_locked=locked,
        configs=[ls.ConfigChoice(path=c.path, label=c.label, dataset=c.dataset, model=c.model,
                                 epochs=c.epochs, batch_size=c.batch_size, seed=c.seed,
                                 img_size=c.img_size, precision=lf.default_precision(c))
                 for c in configs],
        strategies=strategy_choices(gpus), gpus=gpu_views(gpus),
        gpus_note="" if gpus else tr(
            "No NVIDIA GPU detected on this machine. You can still estimate, and copy the "
            "command to run it elsewhere.",
            "No se detecta ninguna GPU NVIDIA en esta máquina. Se puede estimar y copiar el "
            "comando para ejecutarlo en otra."),
        default_gpus={n: lf.default_gpus(n, gpus) for n in available_strategies()},
        models=known_models(predictor, configs), estimate_gpus=sorted(GPU_TABLE),
        presets={name: _preset_view(lf.logging_for_preset(level, "single"))
                 for name, level in (("basic", "Basic"), ("full", "Full"))},
        precisions=list(lf.PRECISIONS), traces=["simple", "deep"], layers=list(lf.LAYERS),
        fns=list(lf.FNS), inspects=list(lf.INSPECTS), override_keys=list(OVERRIDE_KEYS),
        machine=machine[0] if machine else None,
        limits=ls.LaunchLimits(epochs=RANGES["epochs"], batch_size=RANGES["batch_size"],
                               seed=(0, _SEED_MAX[1]), micro_batches=RANGES["micro_batches"]))


# ── Form to spec ────────────────────────────────────────────────────────────────────────────

@dataclass
class Assessment:
    """The server's own reading of a form: spec, problems and checks (no estimate)."""
    form: ls.LaunchForm
    config: lf.ConfigOption | None
    values: lf.FormValues
    spec: JobSpec
    logging: lf.Logging
    problems: list[str]
    checks: list[ls.CheckItem]
    gpus: list[hardware.GpuInfo]
    # Memory in use on the chosen GPUs that no running job of ours explains (another user, a
    # foreground training): the only busy GPU the queue warns about.
    foreign_busy: bool = True

    @property
    def errors(self) -> list[ls.CheckItem]:
        return [c for c in self.checks if c.level == "error"]

    @property
    def warnings(self) -> list[ls.CheckItem]:
        return [c for c in self.checks if c.level == "warn"]

    # The queue launches when the GPUs are free, so a job running on them now is no obstacle.
    @property
    def queue_errors(self) -> list[ls.CheckItem]:
        return [c for c in self.errors if c.id not in QUEUE_IGNORED]

    @property
    def queue_warnings(self) -> list[ls.CheckItem]:
        return [c for c in self.warnings
                if c.id not in QUEUE_IGNORED and (c.id != "gpus-free" or self.foreign_busy)]


def _logging_of(form: ls.LaunchForm) -> lf.Logging:
    custom = lf.Logging(form.logging.monitor, form.logging.trace, tuple(form.logging.layers),
                        tuple(form.logging.fn), tuple(form.logging.inspect))
    level = {"basic": "Basic", "full": "Full", "custom": "Custom"}[form.logging.preset]
    return lf.logging_for_preset(level, form.strategy, custom)


def _gpu_problems(strategy: str, selected: list[int], have: int) -> list[str]:
    """What is wrong with the GPU selection (translated). With no GPU on the machine the
    selection is not asked for: the launch is blocked by its own check instead."""
    if have == 0:
        return []
    try:
        low, high = lf._requirements(get_strategy(strategy).name)
    except ValueError:
        return []                               # JobSpec.validate names the strategy problem
    n = len(selected)
    if n == 0:
        return [tr("Select at least one GPU.", "Hay que elegir al menos una GPU.")]
    if n < low:
        return [tr("{s} needs at least {low} GPUs, {n} selected.",
                   "{s} necesita al menos {low} GPU y hay {n} elegidas.", s=strategy, low=low, n=n)]
    if high is not None and n > high:
        return [tr("{s} uses {high} GPU, {n} selected.",
                   "{s} usa {high} GPU y hay {n} elegidas.", s=strategy, high=high, n=n)]
    return []


def _form_problems(form: ls.LaunchForm, spec: JobSpec, have: int,
                   config: lf.ConfigOption | None) -> list[str]:
    problems = _gpu_problems(form.strategy, form.gpus, have)
    if config is None:
        problems.append(tr("The config '{c}' is not one of the training configs of configs/.",
                           "La config '{c}' no es una de las de entrenamiento de configs/.",
                           c=form.config))
    bad = sorted(k for k in form.overrides if k not in OVERRIDE_KEYS)
    if bad:
        problems.append(tr("These advanced options are not allowed: {k}.",
                           "Estas opciones avanzadas no están permitidas: {k}.", k=", ".join(bad)))
    return problems + spec.validate()


_CHECK_LABELS = {
    preflight.TORCH: ("PyTorch", "PyTorch"),
    "config": ("Config", "Config"),
    "dataset": ("Dataset", "Dataset"),
    "gpus": ("GPUs", "GPU"),
    "gpus exist": ("GPUs exist", "Las GPU existen"),
    "gpus free": ("GPUs are free", "Las GPU están libres"),
    "no clash with other jobs": ("No clash with other jobs", "Sin choque con otros jobs"),
}
_OK_DETAILS = {
    "installed": ("Installed.", "Instalado."),
    "data.root found": ("The dataset folder exists.", "La carpeta del dataset existe."),
    "all found": ("All found.", "Todas encontradas."),
    "free": ("Free.", "Libres."),
    "none running on these GPUs": ("None running on these GPUs.",
                                   "Ninguno en marcha en estas GPU."),
}


_PREFIXES = (
    ("data.root not found: ", "The dataset folder was not found: ", "No se encuentra la carpeta del dataset: "),
    ("already running on them: ", "Already running on them: ", "Ya hay jobs en marcha en ellas: "),
    ("in use: ", "In use: ", "En uso: "),
    ("not found: ", "Not found: ", "No encontradas: "),
)


def _prefixed(detail: str) -> str:
    """The fixed start of a preflight detail in the request's language; the rest (paths, ids)
    stays as it is."""
    for raw, en, es in _PREFIXES:
        if detail.startswith(raw):
            return tr(en, es) + detail[len(raw):]
    return detail


def _check_item(c: preflight.Check) -> ls.CheckItem:
    level = "ok" if c.ok else ("warn" if c.name in _WARN_ONLY else "error")
    label = tr(*_CHECK_LABELS.get(c.name, (c.name.capitalize(),) * 2))
    detail = tr(*_OK_DETAILS[c.detail]) if c.detail in _OK_DETAILS else _prefixed(c.detail)
    if c.name == "config" and c.ok:
        detail = c.detail                      # the path
    if c.name == preflight.TORCH and not c.ok:
        detail = hardware.no_torch()
    return ls.CheckItem(id=c.name.replace(" ", "-"), level=level, label=label, detail=detail)


def _foreign_busy(spec: JobSpec, gpus: list[hardware.GpuInfo], jobs_dir: Path) -> bool:
    """Is a chosen GPU taken by something other than a running job of ParaViT?"""
    taken = {g.index for g in gpus if g.index in spec.gpus and preflight.is_taken(g)}
    if not taken:
        return False
    ours = {i for j in preflight.occupying(jobs_dir) for i in j["gpus"]}
    return bool(taken - ours)


def assess(form: ls.LaunchForm, jobs_dir: Path, gpus: list[hardware.GpuInfo] | None = None) -> Assessment:
    """Read a form the way the server will launch it: every rule is applied here, so the
    launch never trusts an earlier check."""
    gpus = hardware.gpus() if gpus is None else gpus
    configs = {c.path: c for c in lf.train_configs()}
    config = configs.get(form.config)
    logging = _logging_of(form)
    values = lf.FormValues(
        strategy=form.strategy, config=form.config, model=form.model, gpus=tuple(form.gpus),
        epochs=form.epochs, batch_size=form.batch_size, precision=form.precision, seed=form.seed,
        logging=logging, micro_batches=form.micro_batches, overrides=dict(form.overrides))
    spec = lf.build_spec(values, config)
    problems = _form_problems(form, spec, len(gpus), config)
    checks = [ls.CheckItem(id="form", level="ok" if not problems else "error",
                           label=tr("Form", "Formulario"),
                           detail=tr("Valid.", "Válido.") if not problems else " ".join(problems))]
    if not gpus:
        checks.append(ls.CheckItem(
            id="machine", level="error", label=tr("This machine", "Esta máquina"),
            detail=tr("No NVIDIA GPU detected: copy the command and run it elsewhere.",
                      "No se detecta ninguna GPU NVIDIA: copiar el comando y ejecutarlo en otra máquina.")))
    if not problems:
        checks += [_check_item(c) for c in preflight.preflight(spec, gpus, jobs_dir)
                   if c.name != "spec"]
    return Assessment(form, config, values, spec, logging, problems, checks, gpus,
                      _foreign_busy(spec, gpus, jobs_dir))


# ── Measured cost of recording ──────────────────────────────────────────────────────────────

def overhead(a: Assessment, store: RunStore) -> ls.OverheadView | None:
    """What ``--monitor`` and ``--trace deep`` cost in earlier runs of this model (else its family,
    else the closest), when the form turns one on; None otherwise. Only measured figures."""
    monitor, deep = a.logging.monitor, a.logging.trace == "deep"
    if not (monitor or deep):
        return None
    model = a.form.model or (a.config.model if a.config else None) or ""
    measures = store.measures()
    m, d = ic.overhead(measures, model, monitor=monitor, deep=deep)
    return ls.OverheadView(
        monitor_on=monitor, deep_on=deep,
        model_runs=any(r.model and ic.same_model(r.model, model) for r in measures),
        monitor=m and ls.MonitorCostView(
            scope=m.scope, n_runs=m.n_runs, models=list(m.models), run_ids=list(m.run_ids),
            capture_s=m.capture_s, epoch_s=m.epoch_s, capture_pct=m.capture_pct),
        deep=d and ls.DeepCostView(
            scope=d.scope, n_runs=d.n_runs, models=list(d.models), run_ids=list(d.run_ids),
            factor=d.factor),
        reference_monitor_pct=ic.REFERENCE_MONITOR_PCT, reference_deep_factor=ic.REFERENCE_DEEP_FACTOR,
        reference_source=ic.REFERENCE_SOURCE)


# ── Command ─────────────────────────────────────────────────────────────────────────────────

def command_of(spec: JobSpec) -> tuple[list[str], dict[str, str], str]:
    """``(argv, environment, text)``: the exact command, with ``python`` for this interpreter."""
    env = gpu_env(spec.gpus)
    argv = ["python" if part == sys.executable else part for part in spec.command()]
    text = " ".join(f"{k}={v}" for k, v in env.items())
    return argv, env, (text + " " if text else "") + shlex.join(argv)


# ── Estimate ────────────────────────────────────────────────────────────────────────────────

def _skipped(reason: str) -> ls.EstimateView:
    return ls.EstimateView(
        skipped=reason, gpu="", n_gpus=0, epoch_s=0.0, total_s=0.0, vram_gb=0.0, free_gb=None,
        capacity_gb=0.0, fits=True, max_batch=0, energy_wh=0.0, time_error="", memory_error="",
        calibrated=False, basis="", notes=[], advice="", n_train=None, size_source="")


_ERR_ES = {"calibrated with a measurement": "calibrado con una medida",
           "20 to 45 %": "del 20 al 45 %", "50 % or more": "50 % o más",
           "up to 3 times slower": "hasta 3 veces más lento"}


def _error_text(text: str) -> str:
    """The predictor's typical-error phrase in the language of the request."""
    from src.i18n import cat, is_es
    m = re.fullmatch(r"about (\d+) %", text)
    if m:
        return tr("about {n} %", "alrededor del {n} %", n=m.group(1))
    return cat(text, _ERR_ES) if is_es() else text


def _sizes(config: lf.ConfigOption, runs, manual: int | None) -> lf.DatasetSize | None:
    if manual:
        return lf.DatasetSize(manual, None, "set by hand")
    now = time.monotonic()
    hit = _SIZES.get(config.path)
    if hit is None or now - hit[0] > _SIZES_TTL_S:
        hit = (now, lf.sizes_from_config(CONFIGS_DIR.parent / config.path))
        _SIZES[config.path] = hit
    return hit[1] or lf.sizes_from_runs(runs, config.path)


_SOURCE_ES = {"set by hand": "indicado a mano", "the config's metadata": "los metadatos de la config",
              "the config's split files": "los ficheros de split de la config",
              "the latest run with this config": "el último run con esta config"}


def _memory_advice(est: lf.Estimate, precision: str) -> str:
    if est.skipped or est.fits:
        return ""
    limit = (tr("{g:.1f} GB free", "{g:.1f} GB libres", g=est.free_gb) if est.free_gb is not None
             else tr("{g:.1f} GB usable", "{g:.1f} GB utilizables",
                     g=est.capacity_gb * lf.USABLE_VRAM_FRACTION))
    tips = [tr("a batch of {n} or less", "un batch de {n} o menos", n=est.max_batch) if est.max_batch
            else tr("a smaller batch", "un batch menor")]
    if precision not in ("amp", "bf16"):
        tips.append(tr("mixed precision (amp)", "precisión mixta (amp)"))
    tips.append(tr("gradient checkpointing (advanced option training.grad_checkpointing=true)",
                   "gradient checkpointing (opción avanzada training.grad_checkpointing=true)"))
    return tr("Needs {v:.1f} GB per GPU and the GPU has {limit}. Try {tips}.",
              "Necesita {v:.1f} GB por GPU y la GPU tiene {limit}. Se puede probar {tips}.",
              v=est.vram_gb, limit=limit,
              tips=", ".join(tips[:-1]) + tr(" or ", " o ") + tips[-1])


def estimate(a: Assessment, predictor: Predictor) -> ls.EstimateView:
    """The predictor's answer for the form, as ``paravit estimate`` gives."""
    cfg, form = a.config, a.form
    if cfg is None or a.problems:
        return _skipped(tr("The estimate appears when the form is valid.",
                           "La estimación aparece cuando el formulario es válido."))
    model = form.model or cfg.model
    table = {n.split(".", 1)[0] for n in MODEL_TABLE}
    if model and model.split(".", 1)[0] not in table and model not in known_models(predictor, [cfg]):
        return _skipped(tr(
            "Model '{m}' is not in the predictor's table or in any earlier run; estimate it in the "
            "Predictor page.", "El modelo '{m}' no está en la tabla del predictor ni en ningún run "
            "anterior; estimarlo en la página Predictor.", m=model))
    size_px = lf.image_size(cfg, a.values.overrides)
    if size_px is not None and size_px not in IMG_SIZES:
        # Another resolution would be profiled by running the model: only the sizes the
        # Predictor page offers are.
        return _skipped(tr("A resolution of {s} px is not one the predictor offers ({l}); estimate it in the Predictor page.",
                           "Una resolución de {s} px no es de las que ofrece el predictor ({l}); estimarla en la página Predictor.",
                           s=size_px, l=", ".join(str(i) for i in IMG_SIZES)))
    by_index = {g.index: g for g in a.gpus}
    spec = a.spec
    free_gb = None
    if a.gpus:
        target = by_index.get(form.gpus[0]) if form.gpus else a.gpus[0]
        if target is None:
            return _skipped(tr("The chosen GPU does not exist.", "La GPU elegida no existe."))
        gpu_name, free_gb = target.name, lf.free_gb_of(target)
    else:
        gpu_name = form.estimate_gpu or DEFAULT_ESTIMATE_GPU
        if gpu_name not in GPU_TABLE:
            return _skipped(tr("GPU '{g}' is not in the predictor's table.",
                               "La GPU '{g}' no está en la tabla del predictor.", g=gpu_name))
        n = form.estimate_n_gpus or (2 if form.strategy in lf._MULTI_GPU else 1)
        if not 1 <= n <= 16:
            return _skipped(tr("The number of GPUs must be between 1 and 16.",
                               "El número de GPU debe estar entre 1 y 16."))
        spec = replace(spec, gpus=tuple(range(n)))
    size = _sizes(cfg, predictor.store.runs(), form.n_train)
    n_train, n_val = (size.n_train, size.n_val) if size else (None, None)
    info = predictor.profiles.dataset(cfg.dataset)
    in_chans, classes = info if isinstance(info, tuple) else (None, None)
    est = lf.estimate(
        spec, gpu_name=gpu_name, n_train=n_train, n_val=n_val, in_chans=in_chans,
        num_classes=classes, img_size=lf.image_size(cfg, a.values.overrides), model_name=model,
        epochs=form.epochs or cfg.epochs, batch_size=form.batch_size or cfg.batch_size,
        free_gb=free_gb, resolve=lambda *args: _resolve(predictor, *args),
        zero_optimizer=cfg.zero_optimizer, dataset=cfg.dataset, uncounted=cfg.uncounted)
    if est.skipped:
        return _skipped(_skip_text(est.skipped))
    from src.i18n import cat
    return ls.EstimateView(
        skipped="", gpu=est.gpu, n_gpus=est.n_gpus, epoch_s=est.epoch_s, total_s=est.total_s,
        total_range_s=est.total_range_s, vram_gb=est.vram_gb, free_gb=est.free_gb, capacity_gb=est.capacity_gb, fits=est.fits,
        max_batch=est.max_batch, energy_wh=est.energy_wh, time_error=_error_text(est.time_error),
        memory_error=_error_text(est.memory_error), calibrated=est.calibrated, basis=est.basis,
        notes=list(est.notes), advice=_memory_advice(est, spec.precision or "fp32"),
        n_train=n_train, size_source=cat(size.source, _SOURCE_ES) if size else "")


def _resolve(predictor: Predictor, name: str, in_chans: int, num_classes: int, img_size: int):
    spec = predictor.profiles.model(name, in_chans, num_classes, img_size)
    return None if spec is None else spec


def _skip_text(text: str) -> str:
    """``lf.estimate``'s reasons, in the language of the request."""
    names = {"model": ("el modelo"), "batch size": "el tamaño del batch", "epochs": "las épocas",
             "training images": "las imágenes de entrenamiento",
             "input channels": "los canales de entrada", "number of classes": "el número de clases"}
    if text.startswith("Missing: "):
        items = [i.strip() for i in text[len("Missing: "):].rstrip(".").split(",")]
        from src.i18n import is_es
        shown = [names.get(i, i) for i in items] if is_es() else items
        return tr("Missing: {m}.", "Falta: {m}.", m=", ".join(shown))
    if "cannot be profiled" in text:
        return tr(text, "No se puede perfilar el modelo en esta máquina.")
    if "does not model" in text:
        return tr(text, "El predictor no modela esta configuración.")
    return text


# ── Jobs ────────────────────────────────────────────────────────────────────────────────────

def _spec_field(job: dict, name: str):
    return (job.get("spec") or {}).get(name)


def _run_id_of(store: RunStore, job: dict, jobs_dir: Path, logs_dir: Path) -> str | None:
    """The run of a job, once its manifest exists and the run is listed (``None`` before)."""
    stamp = job.get("run_stamp")
    fresh = job["status"] == runner.RUNNING or time.time() - job["started"] < _ATTACH_WINDOW_S
    if not stamp and fresh:
        stamp = runner.attach_run(job["id"], jobs_dir, logs_dir)
    return stamp if stamp and store.get(stamp) is not None else None


def job_row(job: dict, store: RunStore, jobs_dir: Path, logs_dir: Path) -> ls.JobRow:
    return ls.JobRow(
        id=job["id"], status=job["status"], started=job["started"], gpus=list(job["gpus"]),
        strategy=str(_spec_field(job, "strategy") or ""), config=str(_spec_field(job, "config") or ""),
        model=_spec_field(job, "model"), command_short=lf.short_command(job["command"]),
        exit_code=job.get("exit_code"), run_id=_run_id_of(store, job, jobs_dir, logs_dir))


def job_detail(job_id: str, store: RunStore, jobs_dir: Path, logs_dir: Path,
               lines: int = TAIL_LINES) -> ls.JobDetail | None:
    """One job with the tail of its output; ``None`` if there is no such job."""
    record = runner.load(job_id, jobs_dir)
    if record is None:
        return None
    job = {**asdict(record), "status": runner.status(job_id, jobs_dir),
           "exit_code": (runner.exit_info(job_id, jobs_dir) or {}).get("exit_code")}
    row = job_row(job, store, jobs_dir, logs_dir)
    text = runner.tail(job_id, lines, jobs_dir) or ""
    cut = len(text) > MAX_TAIL_CHARS
    if cut:
        text = text[-MAX_TAIL_CHARS:]
    return ls.JobDetail(
        **row.model_dump(), command=list(job["command"]),
        command_text=shlex.join(job["command"]), tail=text, tail_truncated=cut,
        user=job.get("user", ""), git=job.get("git"))
