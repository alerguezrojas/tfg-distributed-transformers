"""Manifest of a run: ``run_<timestamp>.json`` next to its ``train_<timestamp>.log``.

A small JSON file (a few KB) with what the ``run_start`` event of the event stream
carries — dataset, task, classes, model, strategy, selection metric and the full
config — plus the command line. The event stream (``events_*.jsonl``) is too big to
commit (the pre-commit hook rejects >2 MB), so the manifest is what lets the web
know, for any committed run, which dataset and metric it is about. Schema in
``docs/eventos.md``.

Pure (stdlib only, no torch): shared by the trainer (``JsonlEventSink``), the web and
``scripts/backfill_run_manifests.py``.
"""
from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from src.log_storage import first_line

#: Version of the manifest schema (docs/eventos.md). Adding keys keeps it.
MANIFEST_VERSION = 1

# Keys of the ``run_start`` event copied into the manifest (the rest of the event —
# v/type/time — is bookkeeping of the stream).
_RUN_START_KEYS = ("run_id", "dataset", "task", "classes", "model", "mode", "world_size",
                   "select_metric", "ordinal", "config", "env", "epochs")

_CONFIG_LINE = "Configuración:"


# ── Anonymised paths (SECURITY.md, "Datos personales en logs") ───────────────

#: Folders under which a path is a personal one (user name in it) even if no profile knows it.
_PERSONAL_PREFIXES = ("/home/", "/media/", "/mnt/", "/Users/")


def _norm_roots(roots: Mapping[str, str | Iterable[str]] | None) -> list[tuple[str, str]]:
    """``(prefix, label)`` pairs, longest prefix first (the most specific root wins)."""
    pairs = []
    for label, paths in (roots or {}).items():
        for p in ([paths] if isinstance(paths, str) else paths):
            if isinstance(p, str) and p.startswith("/") and p.rstrip("/"):
                pairs.append((p.rstrip("/"), label))
    return sorted(pairs, key=lambda pl: -len(pl[0]))


def _anonymize_str(value: str, pairs: list[tuple[str, str]], home: str) -> str:
    if not value.startswith("/"):
        return value
    for prefix, label in pairs:
        if value == prefix or value.startswith(prefix + "/"):
            return f"<data_root:{label}>{value[len(prefix):]}"
    if home and (value == home or value.startswith(home + "/")):
        return "~" + value[len(home):]          # keeps which folder under $HOME it was
    if value.startswith(_PERSONAL_PREFIXES):
        return f"<abs>/{os.path.basename(value.rstrip('/'))}"
    return value


def anonymize_paths(cfg: Any, roots: Mapping[str, str | Iterable[str]] | None = None,
                    home: str | None = None) -> Any:
    """Copy of ``cfg`` with absolute paths made anonymous (pure; idempotent).

    A string under one of the ``roots`` (label -> folder or folders, e.g. the ``data_roots`` of
    the machine profiles) becomes ``<data_root:LABEL>/rest``; any other string that starts with
    ``/media/``, ``/mnt/``, ``/Users/`` or ``/home/`` becomes ``<abs>/<basename>``, except under
    ``home`` (default: ``$HOME``), which becomes ``~/rest`` (the folder is kept). Relative paths and the rest of the values are left as they are.
    """
    pairs = _norm_roots(roots)
    home = (os.path.expanduser("~") if home is None else home).rstrip("/")

    def walk(node: Any) -> Any:
        if isinstance(node, str):
            return _anonymize_str(node, pairs, home)
        if isinstance(node, Mapping):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, (list, tuple)):
            return [walk(v) for v in node]
        return node

    return walk(cfg)


def for_this_machine(data_cfg: Mapping) -> dict:
    """The ``data`` section of a manifest as a config of this machine: the hidden ``root`` goes, for the
    machine profile to fill it, and of any other hidden path (``<data_root:bigearthnet.metadata>/x.parquet``,
    ``<abs>/splits.csv``) stays its name, which the profile or the dataset place in its folder."""
    out = {}
    for key, value in data_cfg.items():
        if isinstance(value, str) and value.startswith("<"):
            _, _, value = value.partition("/")
            value = value.rsplit("/", 1)[-1]
            if key == "root" or not value:
                continue
        out[key] = value
    return out


def anonymize_argv(argv: Iterable[str], roots: Mapping[str, str | Iterable[str]] | None = None,
                   home: str | None = None) -> list[str]:
    """Each argument anonymised as in ``anonymize_paths``; ``key=/path`` (``--set
    checkpoint.dir=/abs/ck``) anonymises the path part. Done on the arguments, before they are
    quoted into a line, so a path with spaces or parentheses is one piece."""
    def arg(a: str) -> str:
        i = a.find("=/")                           # also ``--set=data.root=/abs``
        if i >= 0:
            return a[:i + 1] + anonymize_paths(a[i + 1:], roots, home)
        return anonymize_paths(a, roots, home)

    return [arg(a) for a in argv]


def anonymize_command(command: str, roots: Mapping[str, str | Iterable[str]] | None = None,
                      home: str | None = None) -> str:
    """A ``command_line`` text with its arguments anonymised (quoted ones too: it is split
    POSIX-style and quoted again). For commands already written, e.g. by ``anonymize_logs``."""
    try:
        argv = shlex.split(command)
    except ValueError:                              # unbalanced quotes: plain words
        argv = command.split()
    return command_line(anonymize_argv(argv, roots, home))


def anonymize_run_start(run_start: Mapping, roots: Mapping[str, str | Iterable[str]] | None = None,
                        home: str | None = None) -> dict:
    """``run_start``/manifest fields without personal data: config and command with anonymous
    paths and ``env.host`` set to the environment label (``config.output.env``) instead of the
    machine name. Idempotent."""
    out = dict(run_start)
    if "config" in out:
        out["config"] = anonymize_paths(out["config"], roots, home)
    if isinstance(out.get("command"), str):
        out["command"] = anonymize_command(out["command"], roots, home)
    env = out.get("env")
    if isinstance(env, Mapping) and "host" in env:
        label = ((out.get("config") or {}).get("output") or {}).get("env")
        out["env"] = {**env, "host": label or "unknown"}
    return out


def manifest_path(directory: str | Path, run_id: str) -> Path:
    return Path(directory) / f"run_{run_id}.json"


def build_manifest(run_start: Mapping, *, command: str | None = None,
                   source: str = "training") -> dict:
    """Manifest from the fields of a ``run_start`` event (or of the sink's ``run_info``).

    ``source`` says where it comes from: ``training`` (written by the run itself),
    ``events`` (backfilled from ``events_*.jsonl``) or ``log`` (backfilled from the
    ``Configuración:`` line of the log, with whatever that line records).
    """
    out: dict[str, Any] = {"v": MANIFEST_VERSION, "type": "run_manifest", "source": source}
    out.update({k: run_start[k] for k in _RUN_START_KEYS if k in run_start})
    for extra in ("n_train", "n_val", "job_id"):   # split sizes: only the log line; job_id: detached jobs
        if extra in run_start:
            out[extra] = run_start[extra]
    if command:
        out["command"] = command
    return out


def write_manifest(path: str | Path, manifest: Mapping) -> Path:
    """Write atomically (temp file + rename): a reader never sees a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)        # only left behind if writing or renaming failed
    return path


def read_manifest(path: str | Path | None) -> dict | None:
    """The manifest at ``path``, or None if missing, unreadable or not a v1 manifest."""
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("type") != "run_manifest":
        return None
    v = data.get("v", MANIFEST_VERSION)
    if not isinstance(v, int) or isinstance(v, bool) or v > MANIFEST_VERSION:
        return None
    return data


# ── Backfill sources ──────────────────────────────────────────────────────────

def read_run_start(events_path: str | Path | None) -> dict | None:
    """The ``run_start`` event of an ``events_*.jsonl`` (its first line), or None."""
    if events_path is None:
        return None
    try:
        ev = json.loads(first_line(events_path))
        if isinstance(ev, dict) and ev.get("type") == "run_start":
            return ev
    except (OSError, ValueError):
        pass
    return None


def parse_config_line(text: str) -> dict[str, str]:
    """``k=v | k=v`` fields of the log's ``Configuración:`` line (``{}`` if absent).

    Values keep their text: ``batch`` is ``16/GPU (global=16)``, ``loss`` can carry
    its parameters (``ce_emd(w=1.0)``).
    """
    for line in text.splitlines():
        i = line.find(_CONFIG_LINE)
        if i < 0:
            continue
        out: dict[str, str] = {}
        for part in line[i + len(_CONFIG_LINE):].split("|"):
            if "=" in part:
                k, v = part.split("=", 1)
                out[k.strip()] = v.strip()
        return out
    return {}


def read_config_line(log_path: str | Path, head_bytes: int = 16384) -> dict[str, str]:
    """:func:`parse_config_line` on the top of a log (the line is written at the start)."""
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            return parse_config_line(f.read(head_bytes))
    except OSError:
        return {}


_PLAN_LINE = re.compile(r"Iniciando entrenamiento[^\n]*?(\d+) epochs")
_EARLY_LINE = re.compile(r"\[Early stopping\][^\n]*?Parado en epoch (\d+)")


def read_log_markers(log_path: str | Path, head_bytes: int = 16384,
                     tail_bytes: int = 16384) -> tuple[int | None, int | None]:
    """``(planned epochs, early-stop epoch)`` from the log's own lines, None for what is absent.

    ``Iniciando entrenamiento — N epochs`` opens the log and ``[Early stopping] ... Parado en
    epoch N`` is among its last lines. Older BigEarthNet runs have no ``Configuración:`` line
    and these two are all their log says about the plan.
    """
    try:
        with open(log_path, "rb") as f:
            head = f.read(head_bytes).decode("utf-8", errors="replace")
            size = f.seek(0, 2)
            f.seek(max(size - tail_bytes, 0))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None, None
    plan = _PLAN_LINE.search(head)
    stops = _EARLY_LINE.findall(tail)
    return (int(plan.group(1)) if plan else None), (int(stops[-1]) if stops else None)


def log_finished(log_path: str | Path, tail_bytes: int = 16384) -> bool:
    """Does the log end with ``Entrenamiento completado`` (the fit ran to its last epoch)? A log
    that stops without it (and without ``[Early stopping]``) belongs to an interrupted run."""
    try:
        with open(log_path, "rb") as f:
            size = f.seek(0, 2)
            f.seek(max(size - tail_bytes, 0))
            return b"Entrenamiento completado" in f.read()
    except OSError:
        return False


def stopped_by_budget(log_path: str | Path, tail_bytes: int = 16384) -> bool:
    """Did ``training.max_hours`` / ``max_energy_wh`` end the run (``BudgetDecorator``)? Its
    training is incomplete, unlike the one that stopped because it no longer improved."""
    try:
        with open(log_path, "rb") as f:
            size = f.seek(0, 2)
            f.seek(max(size - tail_bytes, 0))
            return b"[Early stopping] Presupuesto de " in f.read()
    except OSError:
        return False


_LEADING_INT = re.compile(r"\d+")


def _int(text: str | None) -> int | None:
    m = _LEADING_INT.match(text or "")
    return int(m.group()) if m else None


def _float(text: str | None) -> float | None:
    try:
        return float(text) if text is not None else None
    except ValueError:
        return None


def loss_name(text: str | None) -> str | None:
    """``ce_emd(w=1.0)`` → ``ce_emd``."""
    return text.split("(")[0].strip().lower() or None if text else None


def manifest_from_log(log_path: str | Path, *, dataset: str, model: str, mode: str,
                      run_id: str, env: str | None = None,
                      task: str | None = None, select_metric: str | None = None,
                      classes: list[str] | None = None) -> dict:
    """Best-effort manifest of a run that has no event stream, from its log line.

    ``dataset``, ``model`` and ``mode`` come from the folder layout (the caller knows
    it); the ``Configuración:`` line adds the seed, loss, precision, batch, lr,
    epochs and the train/val sizes — all that older runs recorded. Unknown fields are
    left out, never invented.
    """
    cfg = read_config_line(log_path)
    train = _training_from_config_line(cfg, select_metric)
    config: dict[str, Any] = {"data": {"name": cfg.get("dataset", dataset)},
                              "model": {"name": cfg.get("modelo", model)},
                              "training": train}
    if env:
        config["output"] = {"env": env}
    run_start: dict[str, Any] = {"run_id": run_id, "dataset": cfg.get("dataset", dataset),
                                 "model": cfg.get("modelo", model), "mode": mode,
                                 "config": config}
    optional = {"task": task, "classes": classes, "select_metric": select_metric,
                "epochs": train.get("epochs"),
                "n_train": _int(cfg.get("train")), "n_val": _int(cfg.get("val"))}
    run_start.update({k: v for k, v in optional.items() if v not in (None, [], "")})
    return build_manifest(run_start, source="log")


def _training_from_config_line(cfg: Mapping[str, str], select_metric: str | None) -> dict:
    """The ``training`` section that a ``Configuración:`` line can tell (known fields only)."""
    train: dict[str, Any] = {}
    for key, conv in (("epochs", _int), ("lr", _float), ("seed", _int), ("precision", str)):
        value = conv(cfg[key]) if key in cfg and cfg[key] != "None" else None
        if value is not None:
            train[key] = value
    if (bs := _int(cfg.get("batch"))) is not None:
        train["batch_size"] = bs        # per GPU
    if (loss := loss_name(cfg.get("loss"))):
        train["loss"] = loss
    if (ousm_k := _int(cfg.get("ousm"))):
        train["ousm_k"] = ousm_k
    if select_metric:
        train["select_by"] = select_metric
    return train


_SAFE_ARG = re.compile(r"[\w@%+=:,./~-]+")


def command_line(argv: list[str]) -> str:
    """The command that launched the run, **for display only** (it is never executed): the
    script name and its arguments, quoted POSIX-style when they contain spaces or symbols so
    it can be copied back into a shell."""
    def quote(arg: str) -> str:
        if _SAFE_ARG.fullmatch(arg):
            return arg
        return "'" + arg.replace("'", "'\"'\"'") + "'"
    if not argv:
        return ""
    return " ".join([Path(argv[0]).name, *(quote(a) for a in argv[1:])])
