"""Learning tasks — the kind of prediction problem a dataset poses.

A :class:`Task` (Strategy pattern) owns everything that depends on the problem
type and NOT on the dataset or on the distribution strategy:

  • the loss, and how label smoothing softens the training targets,
  • how logits become probabilities and hard 0/1 predictions,
  • the metric definitions (accuracy differs between multi-label and multi-class),
  • whether a decision threshold can be tuned on validation.

Targets are always float tensors of shape (N, C): multi-hot for multi-label,
one-hot for multi-class and (N, 1) for binary. A single shape keeps mixup, the
trainers and the decorator stack task-agnostic — they ask the task instead of
assuming sigmoid/0.5.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.training import metrics as m

_DEFAULT_THRESHOLD = 0.5


class Task(ABC):
    """A prediction problem type. Stateless: instances are freely shareable."""

    name: ClassVar[str]
    #: Element-wise sigmoid outputs (True) vs. a softmax over the classes (False).
    #: Losses that sum per (sample, class) element — the heterogeneous DDP gradient
    #: normalization — are only defined for sigmoid tasks.
    sigmoid_outputs: ClassVar[bool]
    #: Whether an optimal decision threshold can be searched on validation.
    searches_threshold: ClassVar[bool]
    default_loss: ClassVar[str]
    #: Trailing output/target columns that are auxiliary heads (0 = none). Only the
    #: leading "main" columns are the task's prediction: probabilities, hard targets,
    #: metrics and saved predictions never see the rest.
    aux_columns: int = 0
    #: Number of main columns; only meaningful with auxiliary heads (``aux_columns`` > 0).
    num_main: int = 0

    def main_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """The main (non-auxiliary) columns of the model output. Idempotent: an already
        trimmed tensor comes back unchanged."""
        return logits[:, :self.num_main] if self.aux_columns else logits

    def main_targets(self, targets: torch.Tensor) -> torch.Tensor:
        """The main (non-auxiliary) columns of the targets (idempotent, like main_logits)."""
        return targets[:, :self.num_main] if self.aux_columns else targets

    # ── Loss ──────────────────────────────────────────────────────────────────

    @abstractmethod
    def build_criterion(self, loss: str | None = None, *,
                        pos_weight: torch.Tensor | None = None,
                        focal_gamma: float = 2.0,
                        focal_alpha: float = -1.0,
                        emd_weight: float = 1.0) -> nn.Module:
        """Loss module for ``training.loss`` (None → the task default).

        ``emd_weight`` only applies to the ordinal ``ce_emd`` loss of a multi-class
        task with ordered classes; the other losses ignore it.
        """

    @abstractmethod
    def smooth_targets(self, targets: torch.Tensor, eps: float) -> torch.Tensor:
        """Label-smoothed copy of the (possibly mixup-blended) targets."""

    # ── Predictions ───────────────────────────────────────────────────────────

    @abstractmethod
    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """Logits (N, C) → probabilities (N, C)."""

    @abstractmethod
    def predict(self, probs: torch.Tensor,
                threshold: float = _DEFAULT_THRESHOLD) -> torch.Tensor:
        """Probabilities → hard 0/1 predictions (long, N × C)."""

    @abstractmethod
    def hard_targets(self, targets: torch.Tensor) -> torch.Tensor:
        """Targets (possibly soft) → hard 0/1 ground truth (long, N × C)."""

    # ── Metrics ───────────────────────────────────────────────────────────────

    @abstractmethod
    def accuracy(self, preds: torch.Tensor, hard: torch.Tensor) -> float:
        """Task-appropriate accuracy on hard predictions and targets."""

    def metrics(self, preds: torch.Tensor, hard: torch.Tensor) -> dict[str, float]:
        """Macro F1/precision/recall (per-class columns) + task accuracy."""
        return {
            "f1": m.f1_score(preds, hard),
            "accuracy": self.accuracy(preds, hard),
            "precision": m.precision(preds, hard),
            "recall": m.recall(preds, hard),
        }

    def random_targets(self, n: int, num_classes: int) -> torch.Tensor:
        """Synthetic float targets (n, C) in this task's format (for benchmarks)."""
        return torch.randint(0, 2, (n, num_classes)).float()

    def search_threshold(self, probs: torch.Tensor,
                         hard: torch.Tensor) -> tuple[float, float] | None:
        """(best threshold, macro F1 at it) over ``metrics.THRESHOLD_GRID``, or
        None when the task has no tunable threshold."""
        return None


class MultiLabelTask(Task):
    """Several independent yes/no labels per sample (e.g. BigEarthNet, ChestX-ray14)."""

    name = "multilabel"
    sigmoid_outputs = True
    searches_threshold = True
    default_loss = "bce"

    _BCE_ALIASES = ("bce", "bcewithlogits", "bce_with_logits")

    def build_criterion(self, loss=None, *, pos_weight=None,
                        focal_gamma=2.0, focal_alpha=-1.0, emd_weight=1.0) -> nn.Module:
        from src.training.losses import FocalLoss
        kind = str(loss or self.default_loss).lower()
        if kind in self._BCE_ALIASES:
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        if kind == "focal":
            return FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
        raise ValueError(f"loss {kind!r} is not valid for a {self.name} task "
                         f"(use 'bce' or 'focal')")

    def smooth_targets(self, targets, eps):
        # Each label is its own binary problem → smooth towards 0.5.
        return targets * (1.0 - eps) + 0.5 * eps

    def probabilities(self, logits):
        return torch.sigmoid(logits)

    def predict(self, probs, threshold=_DEFAULT_THRESHOLD):
        return (probs > threshold).long()

    def hard_targets(self, targets):
        return (targets > 0.5).long()

    def accuracy(self, preds, hard):
        return m.accuracy(preds, hard)       # sample-averaged label accuracy

    def search_threshold(self, probs, hard):
        best_t = _DEFAULT_THRESHOLD
        best_f1 = m.f1_score(self.predict(probs, best_t), hard)
        for t in m.THRESHOLD_GRID:
            f1_t = m.f1_score(self.predict(probs, t), hard)
            if f1_t > best_f1:
                best_t, best_f1 = t, f1_t
        return best_t, best_f1


class BinaryTask(MultiLabelTask):
    """One yes/no label per sample (e.g. tumour present) — a single sigmoid output.

    Mathematically the one-column case of multi-label, so it reuses its loss,
    predictions and threshold search; macro metrics reduce to the positive class.
    """

    name = "binary"


class MultiClassTask(Task):
    """Exactly one class per sample (e.g. lesion type) — softmax over the classes.

    ``ordinal=True`` marks classes whose order means something (e.g. a cancer
    grade): the metrics then add the quadratic weighted kappa (``"qwk"``) and the
    ``ce_emd`` loss becomes available (cross-entropy plus a squared Earth Mover's
    Distance term that makes errors by several grades cost more). The predictions
    stay the plain multi-class ones, so the task keeps the name ``"multiclass"``
    everywhere downstream (inspection files, web).
    """

    name = "multiclass"
    sigmoid_outputs = False
    searches_threshold = False
    default_loss = "ce"

    _CE_ALIASES = ("ce", "cross_entropy", "crossentropy")
    _ORDINAL_LOSSES = ("ce_emd",)

    def __init__(self, ordinal: bool = False, aux_sizes: tuple[int, ...] = (),
                 aux_weight: float = 0.5, num_main: int = 0):
        """``num_main``: classes of the main head (required with ``aux_sizes``).
        ``aux_sizes``: classes of each auxiliary softmax head (e.g. the Gleason
        patterns of PANDA), stacked after the main classes in both the logits and the
        targets. The loss adds ``aux_weight`` x the cross-entropy of each of them; every
        other method only looks at the main columns."""
        if aux_weight < 0:
            raise ValueError(f"aux_weight must be >= 0, got {aux_weight}")
        self.ordinal = ordinal
        self.aux_sizes = tuple(int(n) for n in aux_sizes)
        self.aux_weight = float(aux_weight)
        self.aux_columns = sum(self.aux_sizes)
        if self.aux_columns and num_main < 2:
            raise ValueError("num_main (classes of the main head) is required with aux_sizes")
        self.num_main = int(num_main)

    def metrics(self, preds, hard):
        result = super().metrics(preds, hard)
        if self.ordinal:
            result["qwk"] = m.quadratic_weighted_kappa(preds, hard)
        return result

    def build_criterion(self, loss=None, *, pos_weight=None,
                        focal_gamma=2.0, focal_alpha=-1.0, emd_weight=1.0) -> nn.Module:
        kind = str(loss or self.default_loss).lower()
        if kind in self._ORDINAL_LOSSES and not self.ordinal:
            raise ValueError(f"loss {kind!r} needs ordered (graded) classes; this "
                             f"{self.name} task has unordered classes (use 'ce')")
        if kind not in self._CE_ALIASES + self._ORDINAL_LOSSES:
            valid = "'ce' or 'ce_emd'" if self.ordinal else "'ce'"
            raise ValueError(f"loss {kind!r} is not valid for a {self.name} task "
                             f"(use {valid})")
        if pos_weight is not None:
            raise ValueError("pos_weight applies to sigmoid (multi-label/binary) "
                             "tasks only")
        if kind == "ce_emd":
            from src.training.losses import CrossEntropyEMDLoss
            base = CrossEntropyEMDLoss(emd_weight=emd_weight)
        else:
            # Soft (one-hot / mixed / smoothed) probability targets are supported.
            base = nn.CrossEntropyLoss()
        if self.aux_columns:
            from src.training.losses import AuxHeadsLoss
            return AuxHeadsLoss(base, self.aux_sizes, self.aux_weight)
        return base

    def smooth_targets(self, targets, eps):
        # Spread eps uniformly over the C main classes (standard multi-class smoothing);
        # the auxiliary targets are left as they are.
        main = self.main_targets(targets)
        smoothed = main * (1.0 - eps) + eps / main.shape[1]
        return torch.cat([smoothed, targets[:, main.shape[1]:]], dim=1) if self.aux_columns \
            else smoothed

    def probabilities(self, logits):
        return torch.softmax(self.main_logits(logits), dim=1)

    def predict(self, probs, threshold=_DEFAULT_THRESHOLD):
        return F.one_hot(probs.argmax(dim=1), probs.shape[1]).long()

    def hard_targets(self, targets):
        targets = self.main_targets(targets)
        return F.one_hot(targets.argmax(dim=1), targets.shape[1]).long()

    def accuracy(self, preds, hard):
        return (preds.argmax(dim=1) == hard.argmax(dim=1)).float().mean().item()

    def random_targets(self, n, num_classes):
        # ``num_classes`` son las de la cabeza principal; las auxiliares se apilan detrás,
        # como en los objetivos reales (columnas principales + una por clase auxiliar).
        blocks = [F.one_hot(torch.randint(0, k, (n,)), k).float()
                  for k in (num_classes, *self.aux_sizes)]
        return torch.cat(blocks, dim=1)


TASKS: dict[str, type[Task]] = {
    t.name: t for t in (MultiLabelTask, BinaryTask, MultiClassTask)
}


def get_task(name: str, ordinal: bool = False, aux_sizes: tuple[int, ...] = (),
             aux_weight: float = 0.5, num_main: int = 0) -> Task:
    """Task instance by name ('multilabel' | 'binary' | 'multiclass');
    ``ordinal`` (ordered classes) and ``aux_sizes``/``aux_weight`` (auxiliary softmax
    heads) only apply to 'multiclass'."""
    try:
        cls = TASKS[name]
    except KeyError:
        raise ValueError(f"unknown task {name!r}; available: {sorted(TASKS)}") from None
    if aux_sizes and cls is not MultiClassTask:
        raise ValueError(f"auxiliary heads are only supported for the multiclass "
                         f"task, not {name!r}")
    if ordinal:
        if cls is not MultiClassTask:
            raise ValueError(f"ordinal classes are only supported for the multiclass "
                             f"task, not {name!r}")
    if cls is MultiClassTask and (ordinal or aux_sizes):
        return MultiClassTask(ordinal=ordinal, aux_sizes=aux_sizes, aux_weight=aux_weight,
                              num_main=num_main)
    return cls()
