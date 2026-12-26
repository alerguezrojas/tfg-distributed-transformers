"""Las imágenes que sigue el monitor, para las vistas que las enseñan época a época (nube, bloques, láminas
y relieve): qué clase tiene cada una, cuánto se parecen sus etiquetas y qué épocas se pueden leer. La
época 0 es la red antes de su primer paso (``start.npz``). Sin torch.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.analysis.cloud import chance, likeness
from src.analysis.dynamics import sample_correct
from src.analysis.io import START_FILE, EpochData, MonitorSet
from src.api import cases
from src.api.monitor_views import _groups
from src.i18n import tr


def with_start(directory: Path, files: dict[int, Path]) -> dict[int, Path]:
    start = directory / START_FILE
    return {0: start, **files} if start.is_file() else files


def read(directory: Path, files: dict[int, Path], epochs: list[int], only: Collection[str],
         usable: Callable[[EpochData], bool]) -> dict[int, EpochData]:
    """The epochs, in order, without the ones thinned out meanwhile, damaged or not ``usable``. All of them are
    in memory at once: of the arrays, ``only`` those the view needs besides the answers."""
    out = {}
    for e in sorted(epochs):
        try:
            data = cases._epoch(directory, files, e, {*only, "threshold"})
        except cases.BadEpoch:
            continue
        if usable(data):
            out[e] = data
    return out


def skipped_note(skipped: list[int]) -> list[str]:
    if not skipped:
        return []
    return [tr("Without valid data: epoch {e}.", "Sin datos válidos: época {e}.", e=", ".join(map(str, skipped)))]


@dataclass(frozen=True)
class Followed:
    """The images at the positions ``pick`` of the monitor set."""
    pick: np.ndarray
    targets: np.ndarray
    task: str
    classes: list[str]
    groups: list[str]           # the classes, then "multiple" and "none"
    group: np.ndarray           # (M,) index in ``groups`` of the true one

    @classmethod
    def of(cls, monitor: MonitorSet, last: EpochData, pick: Iterable[int] | None = None) -> Followed:
        at = np.arange(len(monitor.targets)) if pick is None else np.asarray(pick)
        targets, classes = np.asarray(monitor.targets)[at], list(monitor.classes)
        groups = [*classes, "multiple", "none"]
        names = _groups(last.probs[at], targets, monitor.task, classes, 0.5)[0]
        return cls(at, targets, monitor.task, classes, groups, _index(groups, names))

    @property
    def one(self) -> np.ndarray | None:
        """The class of each image; ``None`` when it can have several, which are compared by the labels shared."""
        return None if self.task == "multilabel" else self.group

    def like(self) -> np.ndarray:
        return likeness(self.targets if self.one is None else np.eye(len(self.groups))[self.one])

    def chance(self) -> float:
        return round(chance(self.like(), self.one), 4)

    def answers(self, d: EpochData) -> dict:
        """``pred`` (index in ``groups``) and ``correct`` of each image at an epoch."""
        thr = 0.5 if d.threshold is None else d.threshold
        probs = d.probs[self.pick]
        return {"pred": _index(self.groups, _groups(probs, self.targets, self.task, self.classes, thr)[1]).tolist(),
                "correct": [bool(v) for v in sample_correct(probs, self.targets, self.task, thr)]}

    def labels(self) -> list[list[int]]:
        return [np.flatnonzero(row > 0).tolist() for row in self.targets]


def _index(groups: list[str], names) -> np.ndarray:
    number = {name: i for i, name in enumerate(groups)}
    return np.array([number[str(n)] for n in names])
