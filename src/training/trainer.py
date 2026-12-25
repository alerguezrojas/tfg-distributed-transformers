"""Single-process trainer — the pure training logic shared by every strategy."""

import contextlib
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import precision as precision_mod
from src.training.base_trainer import BaseTrainer
from src.training.checkpoints import (BEST_NAME, DEFAULT_KEEP, LAST_NAME, atomic_save,
                                      resolve_checkpoint, strip_wrapper_prefix, unwrap_model)
from src.training import metrics as m
from src.training.augmentations import mixup_batch
from src.training.tasks import MultiLabelTask, Task
from src.training.throughput import StepTimer


class Trainer(BaseTrainer):
    """Single-process trainer for any classification task.

    Pure training logic — no logging or printing. What depends on the problem type
    (loss default, label smoothing, logits → predictions, metrics, threshold search)
    is delegated to ``task`` (multi-label by default, as BigEarthNet).
    Wrap with an OOP decorator or apply Python @ decorators to its methods.

    Batch hooks
    -----------
    Register callables via ``register_batch_hook(fn)`` to receive a
    notification after every training batch without reimplementing the loop:

        fn(epoch, batch_idx, n_batches, metrics: dict)

    where ``metrics`` contains:
        running_loss — average loss over all batches so far in the epoch
        batch_loss   — loss of this specific batch (instantaneous)
        lr           — current learning rate (first param group)
        batch_f1     — macro F1 of this batch (indicative; post-mixup labels)
        batch_acc    — accuracy of this batch (as defined by the task)
        batch_prec   — macro precision of this batch
        data_time_s  — DataLoader wait before this batch (s)
        step_time_s  — rest of the step: transfer, forward, backward, optimizer (s)
        prep/fwd/bwd/opt/other_time_s — split of step_time_s (see StepTimer; only in this loop)
        samples_per_s — samples of this batch / (data_time_s + step_time_s)

    BatchMonitorDecorator uses this mechanism instead of duplicating train_epoch.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        device: torch.device,
        checkpoint_dir: str = "checkpoints",
        criterion: nn.Module | None = None,
        grad_clip: float | None = None,
        label_smoothing: float = 0.0,
        mixup_alpha: float = 0.0,
        precision: str = "fp32",
        task: Task | None = None,
        checkpoint_keep: str = DEFAULT_KEEP,
        model_name: str | None = None,
        grad_accum_steps: int = 1,
    ):
        self.task: Task = task if task is not None else MultiLabelTask()
        self.model = self._place_model(model, device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_keep = checkpoint_keep   # 'best_last' | 'all' (checkpoint.keep)
        # Modelo efectivo del run (puede venir de --model): va en el checkpoint para que
        # scripts/eval.py construya la arquitectura correcta sin depender de la config.
        self.model_name = model_name
        # Épocas ya hechas por el run del que se reanuda: el 'epoch' del checkpoint es global
        # (el bucle cuenta desde 1 en cada run) para que reanudaciones sucesivas encadenen.
        self._epoch_offset: int = 0
        self.resume_state: dict | None = None   # mejor métrica y paciencia del checkpoint
        self.criterion = criterion if criterion is not None else self.task.build_criterion()
        self.grad_clip = grad_clip
        # Acumulación de gradientes: el optimizador da un paso cada k lotes (training.grad_accum_steps).
        self.grad_accum_steps = grad_accum_steps
        self.label_smoothing = label_smoothing
        self.mixup_alpha = mixup_alpha
        self._current_epoch: int = 0
        self._batch_hooks: list = []
        self.last_grad_norm: float | None = None   # pre-clip norm of the last hooked batch
        # True when the last backward ran through this loop's GradScaler (the loss was scaled):
        # observers that read activation gradients (ArchitectureMonitor) unscale them only
        # then. Loops of their own (--trace deep, heterogeneous) do not scale and leave it False.
        self.last_backward_scaled: bool = False

        # ── Numeric precision (the practical Tensor-core switch) ───────────────
        # fp32 -> CUDA cores; tf32/amp/bf16 -> Tensor cores. autocast/GradScaler
        # only apply on CUDA; on CPU we always run fp32.
        self.precision = precision if device.type == "cuda" else "fp32"
        precision_mod.apply_backend_flags(self.precision)
        self._amp_dtype = precision_mod.autocast_dtype(self.precision)
        self._use_amp = self._amp_dtype is not None and device.type == "cuda"
        _scaler_on = precision_mod.needs_scaler(self.precision) and device.type == "cuda"
        try:                                   # torch >= 2.3
            self._scaler = torch.amp.GradScaler("cuda", enabled=_scaler_on)
        except (AttributeError, TypeError):    # older torch
            self._scaler = torch.cuda.amp.GradScaler(enabled=_scaler_on)

    def _place_model(self, model: nn.Module, device: torch.device) -> nn.Module:
        """Move the model onto the training device. Overridable extension point:
        a model already split across several devices (model parallelism) overrides
        this to leave it in place instead of collapsing it onto one device."""
        return model.to(device)

    def peak_devices(self) -> list:
        """Devices whose peak memory the epoch records (one per process; model parallelism
        overrides it with both stages)."""
        return [self.device]

    def _autocast(self):
        """Autocast context for the forward pass (no-op for fp32/tf32)."""
        if self._use_amp:
            return torch.autocast(device_type="cuda", dtype=self._amp_dtype)
        return contextlib.nullcontext()

    def _accum_group(self, batch_idx: int, n_batches: int) -> tuple[int, bool]:
        """``(tamaño, cierra)`` del grupo de acumulación al que pertenece el lote ``batch_idx``
        (desde 1). El último grupo de la época puede ser más corto que ``grad_accum_steps``:
        divide por su tamaño real y también da su paso."""
        k = self.grad_accum_steps
        first = (batch_idx - 1) // k * k
        size = min(k, n_batches - first)
        return size, batch_idx == first + size

    def _no_sync_unless(self, closes_group: bool):
        """Contexto del micro-lote: en DDP, ``no_sync()`` si no cierra el grupo (el all-reduce
        de gradientes se hace solo en el último); en el resto de estrategias, nada."""
        if not closes_group and hasattr(self.model, "no_sync"):
            return self.model.no_sync()
        return contextlib.nullcontext()

    def _optimizer_step(self):
        """Recorte (sobre el gradiente ya acumulado), paso y actualización de la escala AMP.
        Devuelve la norma previa al recorte (``None`` sin ``grad_clip``)."""
        pre_clip = None
        if self.grad_clip is not None:
            self._scaler.unscale_(self.optimizer)
            # Returns the norm before clipping: kept for `grad_norm_total` (alerts).
            pre_clip = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self._scaler.step(self.optimizer)
        self._scaler.update()
        return pre_clip

    def register_batch_hook(self, fn) -> None:
        """Register a callable called after every training batch."""
        self._batch_hooks.append(fn)

    def train_epoch(self, loader: DataLoader) -> dict:
        if len(loader) == 0:
            raise ValueError("empty training loader — check the split/subset/sampler "
                             "(a rank with 0 samples would also hang the collectives)")
        self.model.train()
        self._current_epoch += 1
        total_loss = 0.0
        all_preds: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []
        start = time.time()
        n_batches = len(loader)
        timer = StepTimer(self.peak_devices(), phases=bool(self._batch_hooks))
        timer.start()

        for batch_idx, (images, labels) in enumerate(loader, 1):
            timer.batch_ready()
            images = images.to(self.device)
            labels = labels.to(self.device)

            # `labels` keeps the original 0/1 targets — used for METRICS.
            # The loss is computed on the augmented targets (`train_labels`); mixing
            # those into the reported train F1 would bias it (thresholding a soft
            # mixed label at 0.5 fabricates wrong "true" labels). See test_trainer.
            train_images, train_labels = images, labels
            mixed = self.mixup_alpha > 0.0 and random.random() < 0.5
            if mixed:
                train_images, train_labels = mixup_batch(images, labels, self.mixup_alpha)
            if self.label_smoothing > 0.0:
                train_labels = self.task.smooth_targets(train_labels, self.label_smoothing)

            group_size, closes_group = self._accum_group(batch_idx, n_batches)
            if (batch_idx - 1) % self.grad_accum_steps == 0:
                self.optimizer.zero_grad()
            timer.mark("prep")
            with self._no_sync_unless(closes_group):
                with self._autocast():
                    logits = self.model(train_images)
                    loss = self.criterion(logits, train_labels)
                timer.mark("fwd")
                # La pérdida del micro-lote se divide entre el tamaño del grupo: el gradiente
                # acumulado es la media del lote efectivo.
                self.last_backward_scaled = self._scaler.is_enabled()
                self._scaler.scale(loss / group_size if group_size > 1 else loss).backward()
            timer.mark("bwd")
            pre_clip = self._optimizer_step() if closes_group else None
            if closes_group:
                timer.mark("opt")

            total_loss += loss.item()
            with torch.no_grad():
                hard_labels = self.task.hard_targets(labels)   # ORIGINAL targets, not mixed
                preds = self.task.predict(self.task.probabilities(logits))
                preds_cpu = preds.cpu()
                hard_labels_cpu = hard_labels.cpu()
                # Epoch train metrics aggregate only un-mixed batches: on a mixed
                # batch the image itself is a blend, so preds-vs-original-labels is
                # not a clean signal. (When mixup is off, every batch is kept.)
                if not mixed:
                    all_preds.append(preds_cpu)
                    all_labels.append(hard_labels_cpu)
            timing = timer.step_done(labels.shape[0])   # after the syncs above: real time

            if self._batch_hooks:
                # Out of `batch_metrics` (its keys are a contract): read by the alerts.
                # Con acumulación, solo al cerrar el grupo (antes el gradiente es parcial).
                if closes_group:
                    self.last_grad_norm = m.grad_norm_value(self.model, pre_clip)
                batch_metrics = {
                    "running_loss": total_loss / batch_idx,
                    "batch_loss": loss.item(),
                    "lr": self.optimizer.param_groups[0]["lr"],
                    "batch_f1": m.f1_score(preds_cpu, hard_labels_cpu),
                    "batch_acc": self.task.accuracy(preds_cpu, hard_labels_cpu),
                    "batch_prec": m.precision(preds_cpu, hard_labels_cpu),
                    **timing,
                }
                for hook in self._batch_hooks:
                    hook(self._current_epoch, batch_idx, n_batches, batch_metrics)
            timer.iteration_end()

        if self.scheduler:
            self.scheduler.step()

        # Degenerate fallback: if every batch was mixed (tiny loader + mixup), keep
        # the last batch so the epoch metric is defined rather than crashing on cat([]).
        if not all_preds:
            all_preds.append(preds_cpu)
            all_labels.append(hard_labels_cpu)

        all_preds_t = torch.cat(all_preds)
        all_labels_t = torch.cat(all_labels)

        return {
            "loss": total_loss / n_batches,
            "f1": m.f1_score(all_preds_t, all_labels_t),
            "accuracy": self.task.accuracy(all_preds_t, all_labels_t),
            "time": time.time() - start,
            **timer.epoch_stats(),
        }

    @torch.no_grad()
    def eval_epoch(self, loader: DataLoader) -> dict:
        if len(loader) == 0:
            raise ValueError("empty validation loader — check the split/subset/sampler")
        self.model.eval()
        total_loss = 0.0
        all_probs: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        for images, labels in loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            with self._autocast():
                logits = self.model(images)
                loss = self.criterion(logits, labels)
            total_loss += loss.item()

            all_probs.append(self.task.probabilities(logits.float()).cpu())
            all_labels.append(labels.cpu())

        return {"loss": total_loss / len(loader),
                **self._evaluate(torch.cat(all_probs), torch.cat(all_labels))}

    def _evaluate(self, probs: torch.Tensor, labels: torch.Tensor) -> dict:
        """Validation metrics from the probabilities and targets of a whole split.

        Shared by every strategy: DDP calls it again on the probabilities gathered
        from all ranks, so the metrics and the threshold search are always global.
        """
        return self.metrics_of(self.task, probs, labels)

    @staticmethod
    def metrics_of(task, probs: torch.Tensor, labels: torch.Tensor) -> dict:
        """:meth:`_evaluate` without a trainer, for weights that are read once the run has ended."""
        hard = task.hard_targets(labels)
        preds = task.predict(probs)
        result = task.metrics(preds, hard)   # f1 @ default threshold = checkpoint criterion
        result["auc"] = m.roc_auc_macro(probs, hard)   # threshold-free (select_by: auc)
        found = task.search_threshold(probs, hard)
        if found is not None:
            result["_optimal_threshold"], result["_f1_at_optimal_threshold"] = found
        # Raw tensors for ConfusionMatrixDecorator and the prediction monitor (private
        # "_" keys never reach the checkpoint or the logs) and the probabilities
        # DDPTrainer gathers across ranks.
        result.update({"_preds": preds, "_labels": hard, "_probs": probs})
        return result

    def save_checkpoint(self, epoch: int, metrics: dict):
        """Guarda el checkpoint de una época que mejora: ``best.pt`` (se sobrescribe) o,
        con ``keep: all``, un ``checkpoint_epoch_NNN.pt`` por época mejorada."""
        epoch += self._epoch_offset
        name = f"checkpoint_epoch_{epoch:03d}.pt" if self.checkpoint_keep == "all" else BEST_NAME
        atomic_save(self._checkpoint_state(epoch, metrics), self.checkpoint_dir / name)

    def save_last_checkpoint(self, epoch: int, metrics: dict, extra: dict | None = None):
        """Guarda ``last.pt`` (última época, para reanudar); con ``keep: all`` no hace nada.
        ``extra`` (mejor métrica, épocas sin mejora) se guarda para restaurar el bucle."""
        if self.checkpoint_keep == "all":
            return
        state = self._checkpoint_state(epoch + self._epoch_offset, metrics)
        state.update(extra or {})
        atomic_save(state, self.checkpoint_dir / LAST_NAME)

    def _checkpoint_map_location(self):
        """Where ``load_checkpoint`` puts the tensors it reads (FSDP keeps them on CPU)."""
        return self.device

    def _model_state_dict(self) -> dict:
        """Pesos para el checkpoint. Punto de extensión: FSDP los reúne de todos los ranks."""
        return unwrap_model(self.model).state_dict()

    def _optimizer_state_dict(self) -> dict:
        return self.optimizer.state_dict()

    def _load_model_state(self, state_dict: dict) -> None:
        unwrap_model(self.model).load_state_dict(state_dict)

    def _load_optimizer_state(self, state_dict: dict) -> None:
        self.optimizer.load_state_dict(state_dict)

    def _checkpoint_state(self, epoch: int, metrics: dict) -> dict:
        state = {
            "epoch": epoch,
            "model_state_dict": self._model_state_dict(),    # sin "module." de DDP
            "optimizer_state_dict": self._optimizer_state_dict(),
            "metrics": {k: v for k, v in metrics.items() if not k.startswith("_")},
        }
        if self.model_name is not None:
            state["model_name"] = self.model_name
        if self.scheduler is not None:
            state["scheduler_state_dict"] = self.scheduler.state_dict()
        if self._scaler.is_enabled():   # AMP fp16: la escala de pérdida forma parte del estado
            state["scaler_state_dict"] = self._scaler.state_dict()
        return state

    def load_checkpoint(self, path: str | Path) -> dict:
        """Restore model, optimizer and scheduler from a checkpoint file.

        Returns the checkpoint dict (contains 'epoch' and 'metrics').
        """
        ckpt = torch.load(resolve_checkpoint(path, prefer="last"),
                          map_location=self._checkpoint_map_location(), weights_only=True)
        # last.pt of a run with EMA: `model_state_dict` is the average, training goes on from these
        weights = ckpt.get("train_model_state_dict", ckpt["model_state_dict"])
        self._load_model_state(strip_wrapper_prefix(weights))
        self._load_optimizer_state(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt and self.scheduler is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and self._scaler.is_enabled():
            self._scaler.load_state_dict(ckpt["scaler_state_dict"])
        resumed_epoch = ckpt.get("epoch", 0)
        self._current_epoch = resumed_epoch
        self._epoch_offset = resumed_epoch
        if "best_metric" in ckpt:   # solo last.pt: el bucle retoma el mejor valor y la paciencia
            self.resume_state = {"best_metric": ckpt["best_metric"],
                                 "epochs_no_improve": ckpt.get("epochs_no_improve", 0)}
        return ckpt

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int):
        """Not implemented on a bare Trainer — the training loop is owned by the
        controller (Template Method in ``EpochController``), the single source of
        truth for epoch iteration, best-model tracking, early stopping and DDP
        barriers. A bare ``Trainer.fit`` would silently lack all of those.

        Wrap the trainer with a controller (use ``TrainingSessionBuilder`` or
        ``TracingDecorator``) and call ``.fit()`` on the wrapped object instead.
        """
        raise NotImplementedError(
            "Trainer.fit() is intentionally not implemented: the training loop "
            "lives only in EpochController (Template Method). Build the trainer "
            "with TrainingSessionBuilder, or wrap it in a TracingDecorator, and "
            "call .fit() on that."
        )
