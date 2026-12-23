"""Sweeps: the same training several times with one setting changed, put in the queue in one go.

A sweep is a set of ordinary queue entries plus ``jobs/sweeps/<id>.json``, which remembers what was
varied and what became of each value. The queue forgets old entries (``HISTORY_KEPT``); that file
does not, so the runs of a sweep can be compared weeks later. ``job_queue`` writes in it the job (or
the reason) of each entry when the worker is done with it; the rest is read from the queue and the jobs.

No torch and no FastAPI: the web and ``paravit train --queue --sweep`` share it.
"""
from __future__ import annotations

import json
import re
import secrets
import time
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path

from src.jobs import job_queue, runner
from src.jobs.spec import OVERRIDE_KEYS, PRECISIONS, JobSpec

MIN_VALUES, MAX_VALUES = 2, 12            # 12: what a comparison takes
SHOWN = 10
SWEEP_ID_RE = re.compile(r"^[0-9]{8}_[0-9]{6}_[0-9a-f]{4}$")

_WHOLE_FIELDS = ("seed", "batch_size", "epochs")
_WHOLE = ("data.num_workers", "training.grad_accum_steps", "training.warmup_epochs",
          "training.early_stopping_patience")
_FROM_ONE = ("training.grad_accum_steps", "training.early_stopping_patience", "batch_size", "epochs")
_DECAY = "training.ema_decay"
# The image and the network have to change together, and some datasets have a fixed size: varying one
# of the two either fails or trains the same thing several times.
_NOT_ALONE = ("data.image_size", "model.img_size")
_SWITCHES = ("training.grad_checkpointing",)
#: What a sweep can vary: fields of ``JobSpec`` and the config keys that Launch lets change.
SWEEP_KEYS = ("training.lr", "seed", "model", "batch_size", "precision", "epochs",
              *(k for k in OVERRIDE_KEYS if k != "training.lr" and k not in _NOT_ALONE))

# State of a value that has no job: the queue's own words, plus the entry the user took out.
WAITING, REMOVED = "waiting", "removed"


class BadSweep(ValueError):
    """Values that cannot be a sweep. ``code`` says why, for whoever has to translate it."""

    TEXT = {"key": "'{key}' cannot be varied", "whole": "{key}: '{value}' is not a whole number",
            "switch": "{key}: '{value}' is not true or false", "number": "{key}: '{value}' is not a positive number",
            "one": "{key}: '{value}' must be 1 or more", "decay": "{key}: '{value}' is not between 0 and 1",
            "precision": "precision: '{value}' is not one of " + ", ".join(PRECISIONS),
            "repeated": "{key}: repeated values ({value})",
            "count": f"a sweep takes between {MIN_VALUES} and {MAX_VALUES} values, not {{value}}"}

    def __init__(self, code: str, key: str, value: str = "") -> None:
        super().__init__(self.TEXT[code].format(key=key, value=value))
        self.code, self.key, self.value = code, key, value


def parse_value(key: str, text: str) -> str:
    """``text`` as it is written in the command, so that the same number typed two ways (``1e-4``,
    ``0.0001``) is one value. Raises ``BadSweep`` for what ``key`` cannot take."""
    raw = str(text).strip()
    if key not in SWEEP_KEYS:
        raise BadSweep("key", key)
    if key in _WHOLE_FIELDS or key in _WHOLE:
        if not re.fullmatch(r"\d{1,10}", raw):
            raise BadSweep("whole", key, raw)
        if key in _FROM_ONE and int(raw) == 0:
            raise BadSweep("one", key, raw)
        return str(int(raw))
    if key in _SWITCHES:
        if raw.lower() not in ("true", "false"):
            raise BadSweep("switch", key, raw)
        return raw.lower()
    if key == "precision":
        if raw not in PRECISIONS:
            raise BadSweep("precision", key, raw)
        return raw
    if key == "model":
        return raw                            # its characters are checked by JobSpec
    try:
        number = Decimal(raw)
        if not number.is_finite() or number <= 0 or len(raw) > 24 \
                or not -12 <= number.adjusted() <= 12:
            raise InvalidOperation
    except InvalidOperation:
        raise BadSweep("number", key, raw) from None
    if key == _DECAY and number >= 1:
        raise BadSweep("decay", key, raw)
    plain = format(number, "f")
    return plain.rstrip("0").rstrip(".") if "." in plain else plain


def parse_values(key: str, texts) -> list[str]:
    """The values of a sweep, in the order given. Raises ``BadSweep``."""
    values = [parse_value(key, t) for t in texts if str(t).strip()]
    twice = sorted({v for v in values if values.count(v) > 1})
    if twice:
        raise BadSweep("repeated", key, ", ".join(twice))
    if not MIN_VALUES <= len(values) <= MAX_VALUES:
        raise BadSweep("count", key, str(len(values)))
    return values


def parse_option(text: str) -> tuple[str, list[str]]:
    """``key=v1,v2,...`` of the command line."""
    key, sep, rest = text.partition("=")
    if not sep:
        raise ValueError(f"'{text}' must have the form key=value1,value2")
    return key.strip(), parse_values(key.strip(), rest.split(","))


def vary(spec: JobSpec, key: str, value: str) -> JobSpec:
    """``spec`` with that setting changed and nothing else."""
    if key in _WHOLE_FIELDS:
        return replace(spec, **{key: int(value)})
    if key in ("model", "precision"):
        return replace(spec, **{key: value})
    others = tuple(o for o in spec.overrides if o.partition("=")[0] != key)
    return replace(spec, overrides=(*others, f"{key}={value}"))


def same_command(specs: list[JobSpec]) -> bool:
    """Two of the trainings would be the same one: the strategy or the config ignores the setting."""
    return len({tuple(s.command()) for s in specs}) < len(specs)


# ── On disk ──────────────────────────────────────────────────────────────────────────────

def add(key: str, values: list[str], specs: list[JobSpec], jobs_dir: Path | None = None,
        source: str = "cli") -> dict:
    """Queue ``specs`` (one per value, already varied), together and in order. Raises ``ValueError``
    with nothing queued if any of them is not valid."""
    if len(values) != len(specs):
        raise ValueError("one training per value")
    for value, spec in zip(values, specs):
        problems = spec.validate()
        if problems:
            raise ValueError(f"{key}={value}: {'; '.join(problems)}")
    if same_command(specs):
        raise ValueError(f"changing {key} does not change this training: the strategy or the config ignores it")
    sweep_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(2)}"
    entries = job_queue.enqueue_all(
        specs, jobs_dir, source, sweep={"id": sweep_id, "key": key, "values": list(values)})
    return {"id": sweep_id, "entries": entries}


@dataclass(frozen=True)
class Item:
    value: str
    entry_id: str
    state: str                        # waiting | launching | removed | discarded | interrupted | a job's state
    job_id: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class Sweep:
    id: str
    key: str
    created: float
    user: str
    spec: dict                        # of the first value: what they all share, but for ``key``
    items: tuple[Item, ...]


def _state(item: dict, waiting: set[str], taken: dict[str, dict], jobs_dir: Path | None) -> Item:
    entry_id = item["entry_id"]
    # What the file does not say yet (a worker that died, a full disk) is in the history.
    kept = taken.get(entry_id, {})
    job_id, reason = item.get("job_id") or kept.get("job_id"), item.get("reason") or kept.get("reason")
    if job_id:
        try:
            state = runner.status(job_id, jobs_dir)
        except ValueError:
            state = runner.UNKNOWN
    elif item.get("state"):
        state = item["state"]
    elif entry_id in waiting:
        state = WAITING
    else:
        state = kept.get("state", REMOVED)
    return Item(str(item["value"]), entry_id, state, job_id, reason)


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        ok = (data["id"] == path.stem and isinstance(data["key"], str) and isinstance(data["spec"], dict)
              and isinstance(data["created"], (int, float))
              and all(isinstance(i["entry_id"], str) and "value" in i for i in data["items"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return data if ok else None


def _files(jobs_dir: Path | None) -> list[Path]:
    """The files of the sweeps, newest first."""
    try:
        return sorted((p for p in job_queue.sweeps_dir(jobs_dir).iterdir()
                       if p.suffix == ".json" and SWEEP_ID_RE.fullmatch(p.stem)), reverse=True)
    except OSError:
        return []


def recent(jobs_dir: Path | None = None, limit: int = SHOWN) -> list[Sweep]:
    """The latest sweeps, newest first. Only reads."""
    paths = _files(jobs_dir)[:limit]
    if not paths:
        return []
    # The queue first: an entry that leaves it meanwhile is found in the history or in the file.
    waiting = {e["id"] for e in job_queue.pending(jobs_dir)}
    taken = {e["id"]: e for e in job_queue.history(jobs_dir, job_queue.HISTORY_KEPT)}
    out = []
    for path in paths:
        data = _read(path)
        if data is not None:
            out.append(Sweep(data["id"], data["key"], float(data["created"]), str(data.get("user", "")), data["spec"],
                             tuple(_state(i, waiting, taken, jobs_dir) for i in data["items"])))
    return out


def cancel(sweep_id: str, jobs_dir: Path | None = None) -> int | None:
    """Take out of the queue the values that have not started; how many (``None``: no such sweep)."""
    # Looked for among the files there are: no path is made from what was asked.
    data = next((_read(p) for p in _files(jobs_dir) if p.stem == sweep_id), None)
    if data is None:
        return None
    return sum(job_queue.remove(i["entry_id"], jobs_dir) for i in data["items"])
