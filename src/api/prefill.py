"""Relanzar con cambios: el formulario de Launch reconstruido a partir de un trabajo o de un run.

Nada se lanza. Con un trabajo (``jobs/<id>/job.json``) se parte de su ``JobSpec``, que es exactamente
lo que se lanzó; con un run, del job que lo lanzó si su ``job.json`` sigue ahí y, si no, del
manifiesto (``run_<sello>.json``: ``mode``, ``command`` y la config completa). Lo que el formulario
no puede reproducir (config que ya no existe, opciones que no admite, GPU que esta máquina no
tiene, run de otro entorno) no se inventa: va a ``notes``.
"""
from __future__ import annotations

import shlex
from collections.abc import Mapping
from pathlib import Path

from src.api import launch_schemas as ls
from src.i18n import tr
from src.jobs import hardware, runner
from src.jobs.spec import OVERRIDE_KEYS, RANGES, ROOT, JobSpec
from src.run_manifest import read_manifest
from src.training.strategies import get_strategy
from src.views import launch_form as lf
from src.runs.run_registry import RunInfo

_ONE = {"--config": "config", "--model": "model", "--epochs": "epochs", "--seed": "seed",
        "--batch-size": "batch_size", "--precision": "precision", "--trace": "trace",
        "--machine": "machine", "--micro-batches": "micro_batches"}
_MANY = {"--layers": "layers", "--fn": "fn", "--inspect": "inspect"}
_FLAGS = {"--monitor": "monitor", "--xray": "xray"}
_INT_FIELDS = ("epochs", "seed", "batch_size", "micro_batches")


def _int(value) -> int | None:
    try:
        return int(value) if value is not None and not isinstance(value, bool) else None
    except (TypeError, ValueError):
        return None


# ── From a command line ──────────────────────────────────────────────────────────────────

def parse_command(command: str) -> tuple[dict, list[str]]:
    """``(values, ignored flags)`` of a recorded training command (``--config``, ``--model``,
    ``--set k=v``, ``--layers a b``...). Flags the form has no place for are returned apart."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        tokens = command.split()
    values: dict = {"overrides": []}
    ignored: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        key, eq, inline = tok.partition("=") if tok.startswith("--") else (tok, "", "")
        i += 1
        if key == "--set" or key in _ONE:
            value = inline if eq else (tokens[i] if i < len(tokens) else "")
            i += 0 if eq else 1
            if key == "--set":
                values["overrides"].append(value)
            else:
                values[_ONE[key]] = value
        elif key in _MANY:
            items = []
            while i < len(tokens) and not tokens[i].startswith("--"):
                items.append(tokens[i])
                i += 1
            values[_MANY[key]] = items
        elif key in _FLAGS:
            values[_FLAGS[key]] = True
        elif tok.startswith("--"):
            ignored.append(key)
            while i < len(tokens) and not tokens[i].startswith("--"):
                i += 1                                  # its values
    return values, ignored


# ── Form from a spec ─────────────────────────────────────────────────────────────────────

def _logging_of(spec: JobSpec) -> ls.LoggingForm:
    mine = (spec.monitor, spec.trace, set(spec.layers), set(spec.fn), set(spec.inspect))
    for name, level in (("basic", "Basic"), ("full", "Full")):
        p = lf.logging_for_preset(level, spec.strategy)
        if mine == (p.monitor, p.trace, set(p.layers), set(p.fn), set(p.inspect)):
            return ls.LoggingForm(preset=name)
    return ls.LoggingForm(preset="custom", monitor=spec.monitor, trace=spec.trace,
                          layers=list(spec.layers), fn=list(spec.fn), inspect=list(spec.inspect))


def _overrides(items, notes: list[str]) -> dict[str, str]:
    out, dropped = {}, []
    for item in items:
        key, _, value = str(item).partition("=")
        if key in OVERRIDE_KEYS and value and len(value) <= 64:
            out[key] = value
        else:
            dropped.append(key or str(item))
    if dropped:
        notes.append(tr("These --set options are not in the form and were left out: {k}.",
                        "Estas opciones --set no están en el formulario y se omiten: {k}.",
                        k=", ".join(dropped)))
    return out


def _gpus_of(spec: JobSpec, have: list[hardware.GpuInfo], notes: list[str]) -> list[int]:
    chosen = list(spec.gpus)
    if not chosen:
        if spec.strategy == "ddp" and spec.n_gpus:
            notes.append(tr("The original asked for {n} GPUs without naming them; the form preselects free ones.",
                            "El original pedía {n} GPU sin indicar cuáles; el formulario preselecciona libres.",
                            n=spec.n_gpus))
        return []
    present = {g.index for g in have}
    missing = [g for g in chosen if g not in present]
    if have and missing:
        notes.append(tr("GPUs {m} of the original do not exist on this machine; choose others.",
                        "Las GPU {m} del original no existen en esta máquina; elegir otras.",
                        m=", ".join(map(str, missing))))
        return [g for g in chosen if g in present]
    return chosen


def _config_of(path: str, notes: list[str]) -> str:
    known = {c.path for c in lf.train_configs()}
    if not path:
        notes.append(tr("The original did not record which config it used; the form starts from another one.",
                        "El original no guardó qué config usó; el formulario parte de otra."))
        return ""
    if path in known:
        return path
    resolved = JobSpec(config=path).config_path()
    if resolved is not None:
        try:
            rel = str(resolved.relative_to(ROOT))
        except ValueError:
            rel = ""
        if rel in known:
            return rel
    notes.append(tr("The config '{c}' of the original is not available here; the form starts from another one.",
                    "La config '{c}' del original no está disponible aquí; el formulario parte de otra.",
                    c=path))
    return ""


def form_of_spec(spec: JobSpec, have: list[hardware.GpuInfo], notes: list[str]) -> ls.LaunchForm:
    """The form that would launch ``spec`` again."""
    try:
        strategy = get_strategy(spec.strategy).name
    except ValueError:
        strategy = spec.strategy
        notes.append(tr("Strategy '{s}' does not exist in this version.",
                        "La estrategia '{s}' no existe en esta versión.", s=spec.strategy))
    if spec.xray:
        notes.append(tr("The original recorded the radiograph (--xray); the form has no switch for it.",
                        "El original grabó la radiografía (--xray); el formulario no tiene interruptor para ella."))
    if spec.machine:
        notes.append(tr("The original used the machine profile '{m}'; it applies if this machine has it.",
                        "El original usó el perfil de máquina '{m}'; solo se aplica si esta máquina lo tiene.",
                        m=spec.machine))
    low, high = RANGES["seed"]
    return ls.LaunchForm(
        strategy=strategy, config=_config_of(spec.config, notes), model=spec.model,
        epochs=spec.epochs, seed=spec.seed if spec.seed is None or low <= spec.seed <= high else None,
        batch_size=spec.batch_size, precision=spec.precision,
        gpus=_gpus_of(spec, have, notes), micro_batches=spec.micro_batches,
        logging=_logging_of(spec), overrides=_overrides(spec.overrides, notes))


# ── Sources ──────────────────────────────────────────────────────────────────────────────

def from_job(job_id: str, jobs_dir: Path) -> ls.PrefillResult | None:
    """The form of a job from its ``job.json``; ``None`` if there is no such job."""
    record = runner.load(job_id, jobs_dir)
    if record is None:
        return None
    notes: list[str] = []
    form = form_of_spec(JobSpec.from_dict(record.spec), hardware.gpus(), notes)
    return ls.PrefillResult(source=ls.PrefillSource(kind="job", id=job_id, label=job_id),
                            form=form, notes=notes)


#: ``--set`` keys that the scripts write for the form's own fields (``--epochs 3`` is recorded as
#: ``--set training.epochs=3``): they go back to their field, not to the overrides.
_SET_FIELDS = {"training.epochs": "epochs", "model.name": "model", "training.seed": "seed",
               "training.batch_size": "batch_size", "training.precision": "precision"}


def _fields_from_sets(values: dict) -> None:
    rest = []
    for item in values["overrides"]:
        key, _, value = str(item).partition("=")
        field = _SET_FIELDS.get(key)
        if field is None:
            rest.append(item)
        elif values.get(field) in (None, ""):
            values[field] = value
    values["overrides"] = rest


def _spec_from_manifest(manifest: Mapping, notes: list[str]) -> JobSpec:
    cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
    values, ignored = parse_command(str(manifest.get("command") or ""))
    _fields_from_sets(values)
    if ignored:
        notes.append(tr("These options of the original command are not in the form and were left out: {o}.",
                        "Estas opciones del comando original no están en el formulario y se omiten: {o}.",
                        o=", ".join(sorted(set(ignored)))))
    training, model = cfg.get("training") or {}, cfg.get("model") or {}
    pick = lambda name, fallback: values.get(name) if values.get(name) not in (None, "") else fallback  # noqa: E731
    precision = pick("precision", training.get("precision"))
    return JobSpec(
        strategy=str(manifest.get("mode") or "single"), config=str(values.get("config") or ""),
        model=pick("model", model.get("name")),
        epochs=_int(pick("epochs", manifest.get("epochs") or training.get("epochs"))),
        seed=_int(pick("seed", training.get("seed"))),
        batch_size=_int(pick("batch_size", training.get("batch_size"))),
        precision=None if precision in (None, "fp32") else str(precision),
        trace=str(values.get("trace") or "simple"), layers=tuple(values.get("layers", ())),
        fn=tuple(values.get("fn", ())), monitor=bool(values.get("monitor")),
        xray=bool(values.get("xray")), inspect=tuple(values.get("inspect", ())),
        micro_batches=_int(values.get("micro_batches")), machine=values.get("machine") or None,
        overrides=tuple(values["overrides"]))


def from_run(run: RunInfo, jobs_dir: Path) -> ls.PrefillResult:
    """The form of a run: its job's spec if ``job.json`` still exists, else its manifest."""
    source = ls.PrefillSource(kind="run", id=run.run_id, label=run.label)
    manifest = read_manifest(run.manifest_path) or {}
    notes: list[str] = []
    job_id = manifest.get("job_id")
    record = runner.load(job_id, jobs_dir) if isinstance(job_id, str) and runner._ID_RE.fullmatch(job_id) else None
    have = hardware.gpus()
    if record is not None:
        spec = JobSpec.from_dict(record.spec)
    elif not manifest:
        notes.append(tr("This run has no manifest: only its model could be recovered.",
                        "Este run no tiene manifiesto: solo se pudo recuperar el modelo."))
        spec = JobSpec(strategy=run.mode or "single", config="", model=run.model or None)
    else:
        spec = _spec_from_manifest(manifest, notes)
        if not manifest.get("command"):
            notes.append(tr("The manifest has no command line: values come from its config.",
                            "El manifiesto no guarda la línea de comandos: los valores salen de su config."))
    form = form_of_spec(spec, have, notes)
    if record is None:
        _origin_notes(run, manifest, form, have, notes)
    return ls.PrefillResult(source=source, form=form, notes=notes)


def _origin_notes(run: RunInfo, manifest: Mapping, form: ls.LaunchForm,
                  have: list[hardware.GpuInfo], notes: list[str]) -> None:
    """Differences of the machine the run came from that the form cannot carry."""
    if run.env and run.env != "local":
        notes.append(tr("This run was made in the environment '{e}': paths and GPUs may not match this machine.",
                        "Este run se hizo en el entorno '{e}': las rutas y las GPU pueden no coincidir con esta máquina.",
                        e=run.env))
    world = _int(manifest.get("world_size"))
    if form.strategy in lf._MULTI_GPU:
        form.gpus = lf.default_gpus(form.strategy, have)
        if world and form.gpus and len(form.gpus) != world:
            notes.append(tr("The original used {w} GPUs; the form preselects {n}.",
                            "El original usó {w} GPU; el formulario preselecciona {n}.",
                            w=world, n=len(form.gpus)))
