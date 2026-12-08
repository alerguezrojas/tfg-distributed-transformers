"""What differs between the runs of a comparison: their configuration and their environment.

Pure (no torch, no I/O): the caller gives each run's settings already flattened to ``a.b.c`` keys
with text values. Two kinds of "no value" are told apart:

- *not recorded*: the run did not save that datum (an old run, a manifest rebuilt from the log).
  It is never a difference;
- *default*: the run's configuration is complete and does not have the key, so the run used the
  code's default (``--set training.grad_accum_steps=2`` against nothing). That is a difference.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

GIT_DIRTY = "git_dirty"
# Keys of the environment table, in reading order (``env`` of the manifest plus the GPU count).
ENV_KEYS = ("gpu", "n_gpus", "python", "torch", "timm", "git_commit", GIT_DIRTY)
# Where a manifest's ``config`` is the run's whole configuration; a ``log`` manifest is rebuilt from
# the ``Configuración:`` line and only has a part of it.
COMPLETE_SOURCES = ("training", "events")
_TRUE, _FALSE = "true", "false"
_PATH_NAMES = {"root", "dir", "path", "metadata", "file"}
_PATH_SUFFIXES = ("_root", "_dir", "_path", "_file")
_PATH_STARTS = ("/", "~")


@dataclass(frozen=True)
class SettingRow:
    """One setting: its value in each run. ``None`` is no value; ``unset[i]`` tells that run ``i``
    has none because its configuration is complete (default), not because it did not record it."""

    key: str
    values: tuple[str | None, ...]
    unset: tuple[bool, ...] = ()


def is_complete(manifest: Mapping | None) -> bool:
    """The manifest's ``config`` is the run's whole configuration."""
    return bool(manifest and manifest.get("config") and manifest.get("source") in COMPLETE_SOURCES)


def diff_settings(runs: Sequence[Mapping[str, str]], complete: Sequence[bool] | None = None
                  ) -> tuple[list[SettingRow], list[SettingRow], list[SettingRow]]:
    """``(changed, same, single)`` over the settings of ``runs``, keys in order of first appearance.

    ``complete[i]``: run ``i`` has all its keys, so one it lacks is *default* and counts as a value
    of its own. Without it (the environment) a missing key is only *not recorded*.

    - ``changed``: two or more different values;
    - ``same``: at least two runs recorded it and every recorded value is equal;
    - ``single``: only one run recorded it and nothing contradicts it.
    """
    full = list(complete) if complete is not None else [False] * len(runs)
    keys: dict[str, None] = {}
    for settings in runs:
        keys.update(dict.fromkeys(settings))
    changed: list[SettingRow] = []
    same: list[SettingRow] = []
    single: list[SettingRow] = []
    for key in keys:
        values = tuple(s.get(key) for s in runs)
        unset = tuple(v is None and c for v, c in zip(values, full))
        row = SettingRow(key, values, unset)
        recorded = [v for v in values if v is not None]
        distinct = set(recorded) | ({None} if any(unset) else set())
        if len(distinct) > 1:
            changed.append(row)
        elif len(recorded) > 1:
            same.append(row)
        else:
            single.append(row)
    return changed, same, single


def is_path_setting(key: str, value: str | None) -> bool:
    """A path (machine-dependent, different in every run): by its key (``checkpoint.dir``,
    ``data.root``, ``*_path``) or because its value starts with ``/`` or ``~``."""
    last = key.rsplit(".", 1)[-1]
    if last in _PATH_NAMES or last.endswith(_PATH_SUFFIXES):
        return True
    return bool(value and value.startswith(_PATH_STARTS))


def split_paths(runs: Sequence[Mapping[str, str]]
                ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """``(others, paths)``: each run's settings split by key, so a key is a path in every run if it
    is in any of them."""
    path_keys = {k for s in runs for k, v in s.items() if is_path_setting(k, v)}
    return ([{k: v for k, v in s.items() if k not in path_keys} for s in runs],
            [{k: v for k, v in s.items() if k in path_keys} for s in runs])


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
    if isinstance(env.get(GIT_DIRTY), bool):
        out[GIT_DIRTY] = _TRUE if env[GIT_DIRTY] else _FALSE
    return {k: out[k] for k in ENV_KEYS if k in out}
