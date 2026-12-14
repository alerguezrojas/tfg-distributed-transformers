"""HeterogeneousDDPTrainer — DDP para clústeres heterogéneos GPU+CPU.

Extiende DDPTrainer para manejar correctamente batch sizes diferentes por rank.

Problema con DDP estándar + batch sizes distintos
--------------------------------------------------
DDP promedia gradientes entre todos los ranks con igual peso. Si rank 0
tiene batch_size=64 y rank 1 tiene batch_size=4, promediar sus losses
con igual peso sobrepondera al rank 1 (1/2 en lugar del correcto 4/68).

Solución: normalización de gradientes por batch global
-------------------------------------------------------
Cada rank computa la BCE como SUMA (sobre batch × clases) y la escala por:

    scale = world_size / (global_batch_size × n_clases)

donde global_batch_size = Σ local_batch_size_i (suma sobre todos los ranks, vía
all_reduce al inicio de cada batch). El factor `world_size` deshace el promedio
÷world_size que DDP aplica a los gradientes, y `n_clases` lleva la suma a la
escala de `BCEWithLogitsLoss(reduction='mean')`. Resultado tras el all_reduce de
DDP: exactamente el gradiente BCE-mean del mini-batch global concatenado, con
cada rank ponderado por su batch real.

(Histórico: hasta el 24/06 la escala era `loss_sum / global_bs`, que sobre-escalaba
×n_clases/world_size ≈ 9.5×; AdamW lo absorbía casi del todo —es invariante a un
factor constante del gradiente— por eso los resultados eran válidos, pero no exacto.)

Backend: gloo — soporta CPU y GPU. NCCL requiere CUDA en todos los ranks.

Lanzar con torchrun (gloo backend, nodos mixtos GPU+CPU):
    # Nodo GPU (verode21, rank 0):
    torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \\
      --master_addr=verode21 --master_port=29500 \\
      scripts/train_heterogeneous_ddp.py \\
      --config configs/train_heterogeneous_ddp.yaml --trace simple

    # Nodo CPU (verode16, rank 1):
    torchrun --nnodes=2 --nproc_per_node=1 --node_rank=1 \\
      --master_addr=verode21 --master_port=29500 \\
      scripts/train_heterogeneous_ddp.py \\
      --config configs/train_heterogeneous_ddp.yaml --trace simple
"""

from __future__ import annotations

import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.ddp_trainer import DDPTrainer
from src.training import metrics as m
from src.training.augmentations import mixup_batch
from src.training.throughput import StepTimer


class HeterogeneousDDPTrainer(DDPTrainer):
    """DDP trainer que maneja batch sizes heterogéneos entre ranks.

    Parámetros
    ----------
    local_batch_size:
        Número de muestras que procesa este rank por step.
        Necesario para la ponderación correcta del gradiente.
    Resto de parámetros: heredados de DDPTrainer / Trainer.
    """

    def __init__(self, *args, local_batch_size: int, **kwargs):
        if kwargs.get("grad_accum_steps", 1) > 1:
            raise NotImplementedError(
                "heterogeneous DDP normalizes the gradient by hand with the global batch of "
                "each step; training.grad_accum_steps > 1 is not supported on this strategy")
        super().__init__(*args, **kwargs)
        self.local_batch_size = local_batch_size
        if not self.task.sigmoid_outputs:
            raise NotImplementedError(
                f"heterogeneous DDP normalizes an element-wise sigmoid loss; the "
                f"{self.task.name!r} task is not supported on this strategy yet")
        # Criterio con reducción sum para la normalización manual del gradiente.
        # Hereda el pos_weight del criterion configurado (self.criterion) para que la
        # pérdida de entrenamiento use los mismos pesos de clase que la de validación
        # (antes se forzaba BCE sin pesos, descartando silenciosamente pos_weight).
        # Solo BCE: con otra pérdida configurada (focal…) se entrenaría con BCE sin avisar.
        if not isinstance(self.criterion, nn.BCEWithLogitsLoss):
            raise NotImplementedError(
                f"heterogeneous DDP trains with BCE (+pos_weight) only; the configured loss "
                f"{type(self.criterion).__name__} is not supported on this strategy")
        pos_weight = getattr(self.criterion, "pos_weight", None)
        self._criterion_sum = nn.BCEWithLogitsLoss(reduction="sum", pos_weight=pos_weight)

    # ── train_epoch con normalización de gradientes ────────────────────────────

    def train_epoch(self, loader: DataLoader) -> dict:
        self._epoch += 1
        self._current_epoch += 1  # requerido para batch hooks y checkpoints

        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(self._epoch)

        self.model.train()
        total_loss = 0.0
        all_preds: list[torch.Tensor] = []
        all_labels_list: list[torch.Tensor] = []
        start = time.time()
        n_batches = len(loader)
        timer = StepTimer(self.peak_devices())
        timer.start()

        for batch_idx, (images, labels) in enumerate(loader, 1):
            timer.batch_ready()
            images = images.to(self.device)
            labels = labels.to(self.device)
            step_bs = labels.shape[0]

            # All-reduce del batch size real para obtener el global de este step
            bs_tensor = torch.tensor(float(step_bs), device=self.device)
            dist.all_reduce(bs_tensor, op=dist.ReduceOp.SUM)
            global_bs = bs_tensor.item()

            self.optimizer.zero_grad()

            # Mixup: devuelve (mixed_images, mixed_labels) — dos valores
            if self.mixup_alpha > 0 and torch.rand(1).item() < 0.5:
                images, labels_mixed = mixup_batch(images, labels, self.mixup_alpha)
                labels_for_loss = self.task.smooth_targets(labels_mixed, self.label_smoothing)
                labels_for_metrics = labels > 0.5  # usar labels originales para métricas
            else:
                labels_for_loss = (
                    self.task.smooth_targets(labels, self.label_smoothing)
                    if self.label_smoothing > 0 else labels
                )
                labels_for_metrics = labels

            logits = self.model(images)

            # Gradiente ponderado por el batch GLOBAL. criterion_sum suma sobre
            # batch×clases; DDP luego PROMEDIA los gradientes por rank (÷ world_size).
            # Para recuperar exactamente el gradiente BCE-mean del batch global
            # concatenado hay que dividir por (global_bs × n_clases) y deshacer el
            # ÷world_size de DDP → factor world_size / (global_bs × n_clases).
            # (Antes era loss_sum/global_bs, que sobre-escalaba ×n_clases/world_size;
            #  AdamW lo absorbía casi del todo, pero no era exacto.)
            n_classes = logits.shape[1]
            loss_sum = self._criterion_sum(logits, labels_for_loss)
            loss = loss_sum * self.world_size / (global_bs * n_classes)
            loss.backward()

            pre_clip = None
            if self.grad_clip is not None:
                pre_clip = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                          self.grad_clip)

            self.optimizer.step()

            # Loss media para reportar: criterion_sum suma sobre batch × clases,
            # así que dividimos por ambos para obtener la BCE media (mean), en la
            # misma escala que la val_loss (Trainer.eval_epoch usa reduction=mean).
            # Si no, la train_loss saldría ~n_clases× inflada y no comparable.
            n_elems = step_bs * logits.shape[1]
            batch_loss = loss_sum.detach().item() / n_elems
            total_loss += batch_loss

            with torch.no_grad():
                preds = self.task.predict(self.task.probabilities(logits.detach())).cpu()
                labels_metrics = self.task.hard_targets(labels_for_metrics.detach().float()).cpu()
                all_preds.append(preds)
                all_labels_list.append(labels_metrics)
            timing = timer.step_done(step_bs)

            # Batch hooks — necesario para BatchMonitorDecorator
            if self._batch_hooks:
                self.last_grad_norm = m.grad_norm_value(self.model, pre_clip)
                batch_metrics = {
                    "running_loss": total_loss / batch_idx,
                    "batch_loss": batch_loss,
                    "lr": self.optimizer.param_groups[0]["lr"],
                    "batch_f1": m.f1_score(preds, labels_metrics),
                    "batch_acc": self.task.accuracy(preds, labels_metrics),
                    "batch_prec": m.precision(preds, labels_metrics),
                    **timing,
                }
                for hook in self._batch_hooks:
                    hook(self._current_epoch, batch_idx, n_batches, batch_metrics)
            timer.iteration_end()

        if self.scheduler is not None:
            self.scheduler.step()

        preds_t = torch.cat(all_preds)
        labels_t = torch.cat(all_labels_list)

        return {
            "loss": total_loss / n_batches if n_batches > 0 else 0.0,
            "f1": m.f1_score(preds_t, labels_t),
            "accuracy": self.task.accuracy(preds_t, labels_t),
            "time": time.time() - start,
            **timer.epoch_stats(),
            "_preds": preds_t,
            "_labels": labels_t,
        }
