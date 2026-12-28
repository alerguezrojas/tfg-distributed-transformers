"""What the prediction monitor would have saved, taken from the weights a finished run kept
(``paravit inspect``, docs/inspeccion.md).

Two cases, both for the one epoch the checkpoint is of:

* **the run was monitored**: only what its epoch lacks of the blocks is added (or, if they are there, how
  it all was before training), once the weights have given again the answers that the monitor stored;
* **it was not**: the whole capture, in a new ``inspect_<stamp>/``, once the validation metrics are
  the ones written in the checkpoint.

With ``start``, the network as it was before training, ``start.npz`` as well: what training changed is
told by comparing the two.

If the check fails nothing is written: the page would tell something of another model. ``AFTER_FILE``
says what was added later, so that nobody takes it for something measured during the training.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.analysis.io import AFTER_FILE, START_FILE, load_epoch, load_monitor_set
from src.training.depth import KEYS as DEPTH_KEYS
from src.training.monitor import (PredictionMonitor, monitor_config, rewrite_arrays, same_thumbnail,
                                  write_arrays)
from src.training.trainer import Trainer

MEAN_GAP = 0.01             # mean difference in a probability with the stored one
METRIC_GAP = 0.005          # difference in a validation metric with the checkpoint's
CHECKED = ("auc", "f1", "accuracy", "qwk")
SEVERAL = 16                # samples whose picture is compared


class Refused(ValueError):
    """Nothing was written; the message says why."""


class Loaded:
    """What :class:`PredictionMonitor` asks of a trainer, with weights that no longer change."""

    def __init__(self, model, device: torch.device, autocast_dtype):
        self.model, self.device, self._dtype = model, device, autocast_dtype

    def _autocast(self):                        # the name the trainers give it
        if self._dtype is None or self.device.type != "cuda":
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self._dtype)


class _Silent:
    def emit(self, *_a, **_k) -> None:
        """Nobody follows the events of a run that has ended."""


def _monitor(loaded: Loaded, val, task, classes, folder: Path, stamp: str, cfg: dict, batch: int,
             workers: int) -> PredictionMonitor:
    return PredictionMonitor(loaded, val, task, classes, _Silent(), folder, stamp, cfg, batch_size=batch,
                             num_workers=workers)


def _same_images(stored, val, task) -> None:
    """The validation split of this machine is the one the monitor followed. Labels and pictures of
    some samples, spread over the set: reading them all would take as long as the capture."""
    if len(stored.indices) and int(stored.indices.max()) >= len(val):
        raise Refused("la validación de esta máquina no es la del entrenamiento")
    for pos in np.unique(np.linspace(0, len(stored.indices) - 1, SEVERAL).astype(int)):
        image, target = val[int(stored.indices[pos])]
        label = task.hard_targets(target[None].float())[0].numpy()
        if not np.array_equal(label, stored.targets[pos]) or (
                stored.thumbs is not None and not same_thumbnail(image, stored.thumbs[pos])):
            raise Refused("la validación de esta máquina no es la del entrenamiento")


def _same_answers(probs: np.ndarray, before: np.ndarray, epoch: int) -> None:
    """The weights are the ones the monitor read at that epoch."""
    if probs.shape != before.shape:
        raise Refused("los pesos no tienen las clases que guardó el monitor")
    gap = float(np.abs(probs.astype(np.float32) - before.astype(np.float32)).mean())
    if not gap <= MEAN_GAP:
        raise Refused(f"los pesos no dan las respuestas que guardó el monitor en la época {epoch} "
                      f"(se separan {gap:.3f} de media)")


def add_blocks(folder: Path, epoch: int, loaded: Loaded, val, task, batch: int, workers: int,
               start: Loaded | None = None) -> tuple[bool, bool]:
    """What ``epoch`` of a monitored run lacks of the reading of its blocks. Returns whether the blocks were added, and
    whether the network before training was."""
    stored = load_monitor_set(folder)
    try:
        before = load_epoch(folder, epoch)
    except FileNotFoundError:
        raise Refused(f"el monitor no guardó la época {epoch}, que es la de los pesos") from None
    has = [k for k in DEPTH_KEYS if getattr(before, k) is not None]
    whole, started = "depth_plane" in has, (folder / START_FILE).exists()
    if whole and (started or start is None):
        raise Refused(f"la época {epoch} ya tiene la lectura de los bloques"
                      + ("" if started else ", y los pesos de los que partió el run no están en esta máquina"))
    _same_images(stored, val, task)
    cfg = {**monitor_config({}), "gradcam": 0}
    monitor = _monitor(loaded, val, task, stored.classes, folder.parent, "", cfg, batch, workers)
    monitor.follow(stored.indices, stored.targets)
    first = monitor.read_start(start) if start is not None else None
    arrays = monitor.read()
    _same_answers(arrays["probs"], before.probs, epoch)
    found = {k: arrays[k] for k in DEPTH_KEYS if k in arrays and k not in has}
    if not (whole or set(found) - {"depth_blocks"}) or (before.depth_blocks or arrays["depth_blocks"].tolist()) != arrays["depth_blocks"].tolist():
        raise Refused("los bloques de esta red no se pueden leer")
    # Signed first: blocks without a signature could not be found, and a signature without blocks says nothing.
    _sign(folder, epoch, list(found))
    if found:
        rewrite_arrays(folder / f"epoch_{epoch:03d}.npz", found)
    if first is not None and not started:       # last: while it is not there, it can be tried again
        write_arrays(folder / START_FILE, first)
    return not whole, first is not None and not started


def capture(folder: Path, epoch: int, loaded: Loaded, val, task, classes, metrics: dict, batch: int, workers: int,
            say: Callable[[str], None] = print, start: Loaded | None = None) -> None:
    """The whole capture of a run without monitor. The folder appears at once, when it is complete."""
    if folder.exists():
        raise Refused(f"ya hay una carpeta {folder.name} sin ninguna época: hay que quitarla o moverla antes")
    val_m = _validate(loaded, val, task, batch, workers, say)
    pairs = {k: (float(val_m[k]), float(metrics[k])) for k in CHECKED if k in val_m and metrics.get(k) is not None}
    # Not defined now nor then (one class only): it does not tell.
    pairs = {k: p for k, p in pairs.items() if not (math.isnan(p[0]) and math.isnan(p[1]))}
    if not pairs:
        raise Refused("el checkpoint no guarda ninguna métrica con la que comprobar los pesos")
    for name, (now, then) in pairs.items():
        if not abs(now - then) <= METRIC_GAP:
            raise Refused(f"la validación de esta máquina da {name} {now:.4f} y la del entrenamiento fue {then:.4f}")
    if metrics.get("optimal_threshold") is not None:
        val_m["_optimal_threshold"] = metrics["optimal_threshold"]
    cfg = monitor_config({})
    parent = folder.parent
    _sweep(folder)
    stamp = f"{folder.name.removeprefix('inspect_')}.{os.getpid()}.tmp"
    monitor = _monitor(loaded, val, task, classes, parent, stamp, cfg, batch, workers)
    try:
        monitor.prepare()
        say("Lectura de las imágenes seguidas")
        if start is not None:
            write_arrays(monitor.dir / START_FILE, monitor.read_start(start))
        monitor.capture(epoch, val_m)
        _sign(monitor.dir, epoch, ["all"])
        os.rename(monitor.dir, folder)              # it fails if somebody made it meanwhile
    finally:
        shutil.rmtree(monitor.dir, ignore_errors=True)


@torch.no_grad()
def _validate(loaded: Loaded, val, task, batch: int, workers: int, say) -> dict:
    """The metrics of the whole validation, as the training works them out."""
    loader = DataLoader(val, batch_size=batch, shuffle=False, num_workers=workers)
    loaded.model.eval()
    probs, labels, told = [], [], time.monotonic()
    for i, (images, y) in enumerate(loader, 1):
        with loaded._autocast():
            logits = loaded.model(images.to(loaded.device))
        probs.append(task.probabilities(logits.float()).cpu())
        labels.append(y.clone())        # y itself is shared with the worker: it would keep a file open per batch
        if i in (1, len(loader)) or time.monotonic() - told > 5:
            told = time.monotonic()
            say(f"Validación {i}/{len(loader)}")
    return Trainer.metrics_of(task, torch.cat(probs), torch.cat(labels))


def _sweep(folder: Path) -> None:
    """The temporary folders of tries that were killed half way."""
    for left in folder.parent.glob(f"{folder.name}.*.tmp"):
        pid = left.name.removeprefix(f"{folder.name}.").removesuffix(".tmp")
        if pid.isdigit() and not Path("/proc", pid).exists():
            shutil.rmtree(left, ignore_errors=True)


def _sign(folder: Path, epoch: int, added: list[str]) -> None:
    """Say what was added, also the times before."""
    path = folder / AFTER_FILE
    signed = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"epoch": epoch, "added": []}
    if "all" in signed["added"]:
        added = ["all"]                         # it was all added after the run, and what comes now too
    elif signed["epoch"] == epoch:
        added = [*signed["added"], *(k for k in added if k not in signed["added"])]
    text = json.dumps({"epoch": epoch, "added": added, "date": time.strftime("%Y-%m-%dT%H:%M:%S")})
    tmp = folder / f".{AFTER_FILE}.{os.getpid()}.tmp"
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, path)
