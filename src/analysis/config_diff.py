"""What differs between the runs of a comparison: their configuration and their environment.

Pure (no torch, no I/O): the caller gives each run's settings already flattened to ``a.b.c`` keys
with text values. A run that did not record a setting has no entry for it: it is *absent*
(``None`` in the table), never a difference. Only the values that were recorded are compared.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Keys of the environment table, in reading order (``env`` of the manifest plus the GPU count).
ENV_KEYS = ("gpu", "n_gpus", "python", "torch", "timm", "git_commit", "git_dirty")
_TRUE, _FALSE = "true", "false"


@dataclass(frozen=True)
class SettingRow:
    """One setting: its value in each run (``None``: the run did not record it)."""

    key: str
    values: tuple[str | None, ...]


def diff_settings(runs: Sequence[Mapping[str, str]], missing_differs: bool = False
                  ) -> tuple[list[SettingRow], list[SettingRow]]:
    """``(changed, same)`` over the settings of ``runs``, keys in order of first appearance.

    ``changed``: two or more recorded values are different. ``same``: every recorded value is
    equal (some runs may have none: those cells stay ``None``).

    With ``missing_differs``, a key a run lacks counts as a value of its own for the runs that
    recorded *some* settings: a configuration is complete, so a key that is not in it was left at
    its default (``--set training.grad_accum_steps=2`` against nothing). A run with no settings
    at all recorded nothing and is never the cause of a difference.
    """
    keys: dict[str, None] = {}
    for settings in runs:
        keys.update(dict.fromkeys(settings))
    changed: list[SettingRow] = []
    same: list[SettingRow] = []
    for key in keys:
        values = tuple(s.get(key) for s in runs)
        seen = {v for v, s in zip(values, runs) if v is not None or (missing_differs and s)}
        (changed if len(seen) > 1 else same).append(SettingRow(key, values))
    return changed, same


def run_config(manifest: Mapping | None, flat_config: Sequence[tuple[str, str]],
               log_line: Mapping[str, str]) -> dict[str, str]:
    """Configuration of one run as ``a.b.c`` keys: ``flat_config`` (the manifest's ``config``,
    flattened) plus the model actually trained (older manifests keep the YAML's ``model.name``),
    the strategy and the number of processes; without a ``config``, the ``Configuración:`` line of
    the log."""
    if not flat_config:
        return dict(log_line)
    out = dict(flat_config)
    for key, name in (("model", "model.name"), ("mode", "strategy"), ("world_size", "world_size")):
        value = (manifest or {}).get(key)
        if value is not None:
            out[name] = str(value)
    return out


def run_environment(env: Mapping | None) -> dict[str, str]:
    """Software and hardware of one run from its ``env`` (manifest or ``run_start``).

    ``gpu`` is the device name (several different ones are joined) and ``n_gpus`` their count.
    The machine name is not here: the event stream never records it (SECURITY.md).
    """
    if not isinstance(env, Mapping):
        return {}
    out: dict[str, str] = {}
    devices = env.get("devices")
    names = [str(d) for d in devices] if isinstance(devices, list) else []
    if names:
        out["gpu"] = ", ".join(dict.fromkeys(names))
        out["n_gpus"] = str(len(names))
    for key in ("python", "torch", "timm", "git_commit"):
        if env.get(key) is not None:
            out[key] = str(env[key])
    if isinstance(env.get("git_dirty"), bool):
        out["git_dirty"] = _TRUE if env["git_dirty"] else _FALSE
    return {k: out[k] for k in ENV_KEYS if k in out}
