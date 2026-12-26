"""Dos runs frente a frente (docs/diseno_frente.md): lee lo que el monitor guardó de las mismas imágenes en cada uno
y da forma JSON a ``src/analysis/duel.py``. Sin torch.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.analysis._common import predict
from src.analysis.cloud import K
from src.analysis.duel import CLEAR, GATHERED, Answers, Duel, duel, gathered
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

    data = [read(s.directory, s.files, [s.epoch], (), usable).get(s.epoch) for s in (a, b)]
    if data[0] is None or data[1] is None:
        return None
    images = Followed.of(monitor, data[0])
    found = duel(*(Answers(d.probs, 0.5 if d.threshold is None else d.threshold) for d in data), images.targets, task)
    order = np.argsort(-np.abs(found.lead), kind="stable")
    ahead = tuple([int(i) for i in order if sign * found.lead[i] >= CLEAR][:SHOWN] for sign in (1, -1))
    return {
        "groups": images.groups, "k": min(K, shape[0] - 1), "pos": images.pick.tolist(), "labels": images.labels(),
        "lead": _blob(found.lead.astype(np.float16)), "who": found.who.tolist(), "chance": found.chance,
        "joint": round(found.joint, 4), "joint_chance": found.joint_chance, "ahead": ahead,
        "classes": _classes(images, data, task),
        "sides": [duel_schemas.DuelSide(id=s.run.run_id, epoch=s.epoch, right=round(right, 4), **images.answers(d), **_map(s, found))
                  for s, d, right in zip((a, b), data, found.right)]}


def _map(side: _Side, found: Duel) -> dict:
    """The images as this network arranges them, at the last epoch that can be read."""
    n = len(found.lead)

    def has_map(d: EpochData) -> bool:
        x = d.embeddings
        return x is not None and x.ndim == 2 and len(x) == n and bool(np.isfinite(x).all())

    for e in reversed(cases._epochs_with(side.files, "embeddings")):
        if data := read(side.directory, side.files, [e], ("embeddings",), has_map):
            x = data[e].embeddings
            together, random = gathered(found.lead, neighbourhood(x))
            return {"floor": _blob(floor(x)[0].astype(np.float32)), "drawn": e, "gathered": round(together, 3),
                    "random": round(random, 3), "zones": together >= max(GATHERED, random)}
    return {}


def _classes(images: Followed, data: list[EpochData], task: str) -> list[duel_schemas.DuelClass]:
    """Of the images of each class, in how many each network says it. The largest first."""
    if images.one is None:
        has = images.targets > 0
        says = [predict(d.probs, task, 0.5 if d.threshold is None else d.threshold) > 0 for d in data]
    else:
        has = np.eye(len(images.groups), dtype=bool)[images.group]
        says = [np.asarray(images.answers(d)["correct"])[:, None] & has for d in data]
    out = [duel_schemas.DuelClass(group=g, images=int(has[:, g].sum()), right=tuple(round(float(s[has[:, g], g].mean()), 4) for s in says))
           for g in range(has.shape[1]) if has[:, g].any()]
    return sorted(out, key=lambda c: -c.images)
