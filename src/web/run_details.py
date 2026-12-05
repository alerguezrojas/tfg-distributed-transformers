"""Settings of a run as (name, value) rows for the Details tab (pure: no Streamlit).

What identifies the run comes from its metadata (``run_meta``) and the training configuration from
the best source the run has: the manifest ``run_<ts>.json``, the ``run_start`` event, or the
``Configuración:`` line of the log (older runs).
"""
from __future__ import annotations

from collections.abc import Mapping

from src.run_manifest import read_config_line, read_manifest
from src.web.i18n import fmt_int, tr

Row = tuple[str, str]


def flatten_config(cfg: Mapping, prefix: str = "") -> list[Row]:
    """``{"training": {"lr": 0.1}}`` as ``[("training.lr", "0.1")]``; lists are joined."""
    rows: list[Row] = []
    for key, value in cfg.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            rows += flatten_config(value, f"{name}.")
        elif isinstance(value, (list, tuple)):
            rows.append((name, ", ".join(map(str, value))))
        else:
            rows.append((name, str(value)))
    return rows


def _identity(run) -> list[Row]:
    meta = run.meta
    rows: list[Row] = [("Dataset", run.dataset), (tr("Model", "Modelo"), run.model or "-"),
                       (tr("Strategy", "Estrategia"), run.mode),
                       (tr("Environment", "Entorno"), run.env)]
    if meta is None:
        return rows
    task = (meta.task or "-") + (tr(" (ordered classes)", " (clases ordenadas)") if meta.ordinal else "")
    rows.append((tr("Task", "Tarea"), task))
    rows.append((tr("Loss", "Pérdida"), meta.loss_label))
    if meta.seed is not None:
        rows.append((tr("Seed", "Semilla"), str(meta.seed)))
    if meta.n_train and meta.n_val:
        rows.append((tr("Train and val samples", "Muestras de entrenamiento y validación"),
                     tr("{a} and {b}", "{a} y {b}", a=fmt_int(meta.n_train), b=fmt_int(meta.n_val))))
    return rows


def _config(run, run_start: Mapping | None) -> list[Row]:
    """Training configuration: manifest, else the events' ``run_start``, else the log line."""
    manifest = read_manifest(getattr(run, "manifest_path", None)) or {}
    cfg = manifest.get("config") or (run_start or {}).get("config")
    if isinstance(cfg, Mapping) and cfg:
        return flatten_config(cfg)
    return list(read_config_line(run.log_path).items())


def run_settings(run, run_start: Mapping | None = None) -> list[Row]:
    """Identity of the run followed by its training configuration."""
    return _identity(run) + _config(run, run_start)


def command_of(run) -> str | None:
    """The command line that launched the run, if its manifest recorded it."""
    return run.meta.command if run.meta is not None else None
