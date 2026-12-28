"""Dos runs frente a frente (docs/diseno_frente.md): lee lo que el monitor guardó de las mismas imágenes en cada uno
y da forma JSON a ``src/analysis/duel.py``. Sin torch.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.analysis.cloud import K
from src.analysis.duel import CLEAR, Answers, by_class, gathered, lead, score, who, zones
from src.analysis.io import EpochData, MonitorSet
from src.analysis.relief import floor, neighbourhood
from src.api import cases, duel_schemas
from src.api.flow import _blob
from src.api.followed import Followed, read
from src.api.monitor_views import _open, _version
from src.api.service import RunStore
from src.i18n import tr
from src.runs.run_registry import RunInfo

SHOWN = 16                  # images of each side that are sent as its clearest

_MEMO = cases._ImageCache(16)


class NotHere(ValueError):
    """The run asked for is not among the ones that can be put face to face."""


@dataclass(frozen=True)
class _Side:
    run: RunInfo
    monitor: MonitorSet
    directory: Path
    files: dict[int, Path]
    epoch: int


def view(store: RunStore, runs: Sequence[RunInfo], first: str | None, second: str | None) -> duel_schemas.DuelView:
    """``runs``: the selection. Without ``first`` and ``second``, the first two that follow the same images."""
    sides = _same_images([s for s in (_side(store, r) for r in runs) if s])
    here = [duel_schemas.DuelRun(id=s.run.run_id, epoch=s.epoch) for s in sides]
    if len(sides) < 2:
        return duel_schemas.DuelView(available=False, runs=here, reason=tr(
            "Two runs with --monitor that follow the same images are needed: same dataset, split and `monitor.samples`.",
            "Hacen falta dos runs con --monitor que sigan las mismas imágenes: mismo dataset, partición y `monitor.samples`."))
    by_id = {s.run.run_id: s for s in sides}
    if missing := {first, second} - {None} - set(by_id):
        raise NotHere(tr("Not among the runs that can be compared image by image: {r}",
                         "No está entre los runs que se pueden comparar imagen a imagen: {r}", r=", ".join(sorted(missing))))
    a = by_id[first] if first else next(s for s in sides if s.run.run_id != second)
    b = by_id[second] if second else next(s for s in sides if s is not a)
    if a is b:
        raise NotHere(tr("Two different runs are needed.", "Hacen falta dos runs distintos."))
    key = ("duel", *(v for s in (a, b) for v in (str(s.directory), s.epoch, _version(
        *s.files.values(), s.directory / "monitor_set.npz"))))
    made = _MEMO.get(key, lambda: _build(a, b))
    if made is None:
        return duel_schemas.DuelView(available=False, runs=here, reason=tr(
            "The answers of these runs cannot be read.", "Las respuestas de estos runs no se pueden leer."))
    return duel_schemas.DuelView(available=True, runs=here, task=a.monitor.task, ordered=cases._single_label(a.run, a.monitor)[1], **made)


def _side(store: RunStore, run: RunInfo) -> _Side | None:
    directory, monitor, files, reason = _open(run)
    if reason or monitor is None or directory is None or not files:
        return None
    return _Side(run, monitor, directory, files, cases._choose(sorted(files), None, store.summary(run).verdict.best_epoch))


def _same_images(sides: list[_Side]) -> list[_Side]:
    """The largest set of runs that follow the same images; of two as large, the one that comes first."""
    sets: dict[tuple, list[_Side]] = {}
    for s in sides:
        m = s.monitor
        sets.setdefault((m.task, tuple(m.classes), np.asarray(m.indices).tobytes(), np.asarray(m.targets).tobytes()), []).append(s)
    return max(sets.values(), key=len, default=[])


def _build(a: _Side, b: _Side) -> dict | None:
    """The expensive part, without words in any language."""
    monitor, task = a.monitor, a.monitor.task
    shape = np.asarray(monitor.targets).shape

    def usable(d: EpochData) -> bool:
        return d.probs.shape == shape and bool(np.isfinite(d.probs).all())

    data = [read(s.directory, s.files, [s.epoch], ("val_probs", "val_targets"), usable).get(s.epoch) for s in (a, b)]
    if data[0] is None or data[1] is None:
        return None
    images = Followed.of(monitor, data[0])
    answers = [_answers(d, d.probs) for d in data]
    ahead = lead(*answers, images.targets, task)
    order = np.argsort(-np.abs(ahead), kind="stable")
    clearest = tuple([int(i) for i in order if sign * ahead[i] >= CLEAR][:SHOWN] for sign in (1, -1))
    maps = [_map(s, ahead) for s in (a, b)]
    # The monitor follows more of the rare classes than there are: which one is better is told by the whole validation.
    whole = _same_validation(data)
    targets, scored = (data[0].val_targets, [_answers(d, d.val_probs) for d in data]) if whole else (images.targets, answers)
    found = score(*scored, targets, task)
    return {
        "groups": images.groups, "k": min(K, shape[0] - 1), "pos": images.pick.tolist(), "labels": images.labels(),
        "lead": _blob(ahead.astype(np.float16)), "who": who(*answers, images.targets, task).tolist(), "ahead": clearest,
        "whole": whole, "images": found.images, "chance": found.chance, "joint": round(found.joint, 4), "joint_chance": found.joint_chance,
        "classes": _classes(images.groups, scored, targets, task),
        "zones": zones(ahead, [(m["gathered"], m["random"]) for m in maps if m]) if any(maps) else None,
        "sides": [duel_schemas.DuelSide(id=s.run.run_id, epoch=s.epoch, right=round(right, 4), **images.answers(d), **m)
                  for s, d, m, right in zip((a, b), data, maps, found.right)]}


def _answers(d: EpochData, probs: np.ndarray) -> Answers:
    return Answers(probs, 0.5 if d.threshold is None else d.threshold)


def _same_validation(data: list[EpochData]) -> bool:
    """Whether both kept their answers to every image of validation, and it was the same one."""
    p, y = [d.val_probs for d in data], [d.val_targets for d in data]
    return all(x is not None for x in (*p, *y)) and all(x.shape == y[0].shape and bool(np.isfinite(x).all()) for x in p) \
        and np.array_equal(y[0], y[1])


def _map(side: _Side, ahead: np.ndarray) -> dict:
    """The images as this network arranges them, at the last epoch that can be read."""
    n = len(ahead)

    def has_map(d: EpochData) -> bool:
        x = d.embeddings
        return x is not None and x.ndim == 2 and len(x) == n and bool(np.isfinite(x).all())

    for e in reversed(cases._epochs_with(side.files, "embeddings")):
        if data := read(side.directory, side.files, [e], ("embeddings",), has_map):
            x = data[e].embeddings
            together, random = gathered(ahead, neighbourhood(x))
            return {"floor": _blob(floor(x)[0].astype(np.float32)), "drawn": e, "gathered": round(together, 3), "random": round(random, 3)}
    return {}


def _classes(groups: list[str], answers: list[Answers], targets: np.ndarray, task: str) -> list[duel_schemas.DuelClass]:
    """Of the images of each class, in how many each network says it. The largest first."""
    (images, first), (_, second) = (by_class(a, targets, task) for a in answers)
    at = [0, len(groups) - 1] if task == "binary" else range(len(images))       # the last group is "none"
    out = [duel_schemas.DuelClass(group=g, images=int(n), right=(round(a / n, 4), round(b / n, 4)))
           for g, n, a, b in zip(at, images, first, second) if n]
    return sorted(out, key=lambda c: -c.images)
