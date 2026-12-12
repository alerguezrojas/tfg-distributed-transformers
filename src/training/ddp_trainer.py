"""DDPTrainer — multi-GPU trainer using PyTorch DistributedDataParallel.

Inherits from Trainer and overrides only the three methods that differ in a
distributed context:
  - train_epoch: sets the DistributedSampler epoch for correct per-epoch shuffling
  - eval_epoch:  all_gathers _probs and _labels from every rank before computing metrics
  - save_checkpoint: only rank 0 writes to disk

The decorator stack (TracingDecorator, PlottingDecorator, etc.) remains entirely
unchanged — it wraps DDPTrainer the same way it wraps Trainer.

Launch with torchrun:
    torchrun --nproc_per_node=N scripts/train_ddp.py --config configs/train_ddp_verode.yaml
"""

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from src.training.checkpoints import DEFAULT_KEEP
from src.training.ddp_options import DDPOptions, register_comm_hook
from src.training.trainer import Trainer


def ddp_device_ids(device: torch.device) -> list[int] | None:
    """``device_ids`` for ``DDP(...)``: the index of the device the model really lives on.

    Not the global rank: on several nodes with one GPU each (VERODE) rank 1 uses ``cuda:0``
    of its node, and the script places the model on ``cuda:(local_rank % device_count)``.
    ``None`` on CPU (gloo), where ``device_ids`` must be omitted.
    """
    if device.type != "cuda":
        return None
    return [device.index if device.index is not None else torch.cuda.current_device()]


class DDPTrainer(Trainer):
    """DDP-aware trainer for multi-GPU training on a single node.

    Parameters
    ----------
    rank:       Global rank of this process (0 … world_size-1). Not used to pick the GPU:
                that is ``device``'s index.
    world_size: Total number of processes / GPUs.

    The model is wrapped with DDP in __init__, AFTER the optimizer is built
    by the builder (LLRD requires access to model.backbone.blocks before wrapping).
    """

    ddp_options = DDPOptions()      # class default: instances replace it in __init__

    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        device: torch.device,
        checkpoint_dir: str = "checkpoints",
        criterion=None,
        grad_clip: float | None = None,
        label_smoothing: float = 0.0,
        mixup_alpha: float = 0.0,
        precision: str = "fp32",
        task=None,
        rank: int = 0,
        world_size: int = 1,
        checkpoint_keep: str = DEFAULT_KEEP,
        model_name: str | None = None,
        grad_accum_steps: int = 1,
        ddp_options: DDPOptions | None = None,
    ):
        super().__init__(model, optimizer, scheduler, device, checkpoint_dir,
                         criterion, grad_clip, label_smoothing, mixup_alpha,
                         precision=precision, task=task, checkpoint_keep=checkpoint_keep,
                         model_name=model_name, grad_accum_steps=grad_accum_steps)
        self.rank = rank
        self.world_size = world_size
        self._epoch = 0
        self.ddp_options = ddp_options or DDPOptions()
        # ZeRO-1: the optimizer state changes with every train_epoch and load_checkpoint;
        # _consolidated_state remembers which version rank 0 already holds.
        self._state_version = 0
        self._consolidated_state: int | None = None
        self.model = self._wrap_model(device)

    def _wrap_model(self, device: torch.device):
        """Replicate the model across the ranks (FSDPTrainer shards it instead)."""
        # device_ids only valid for CUDA (the model's own device, not the global rank);
        # omitted for CPU (gloo backend)
        device_ids = ddp_device_ids(device)
        wrapped = DDP(self.model, device_ids=device_ids) if device_ids else DDP(self.model)
        register_comm_hook(wrapped, self.ddp_options)
        return wrapped

    # ── Overrides ────────────────────────────────────────────────────────────

    def load_checkpoint(self, path) -> dict:
        # After --resume the sampler must continue with the next epoch's shuffle, not repeat
        # epoch 1's (Trainer.load_checkpoint only sets _current_epoch / _epoch_offset).
        ckpt = super().load_checkpoint(path)
        self._epoch = ckpt.get("epoch", 0)
        self._state_version += 1
        return ckpt

    def train_epoch(self, loader: DataLoader) -> dict:
        self._epoch += 1
        self._state_version += 1
        # DistributedSampler must know the epoch to produce different shuffles
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(self._epoch)
        return super().train_epoch(loader)

    @torch.no_grad()
    def eval_epoch(self, loader: DataLoader) -> dict:
        result = super().eval_epoch(loader)

        # Gather the raw PROBABILITIES and labels from every rank, so all the
        # global metrics — including the optimal-threshold search — are computed on
        # the FULL validation set, not just this rank's shard. (Gathering binary
        # preds would force the threshold search to stay per-rank.)
        probs_gpu = result["_probs"].float().to(self.device)
        labels_gpu = result["_labels"].float().to(self.device)

        gathered_probs = [torch.zeros_like(probs_gpu) for _ in range(self.world_size)]
        gathered_labels = [torch.zeros_like(labels_gpu) for _ in range(self.world_size)]
        dist.all_gather(gathered_probs, probs_gpu)
        dist.all_gather(gathered_labels, labels_gpu)

        all_probs = torch.cat(gathered_probs).cpu()
        all_labels = torch.cat(gathered_labels).cpu()

        # Average loss across all ranks.
        # NOTE: the AVG reduce op is NOT supported by the gloo backend (only
        # NCCL), and Verode runs gloo on torch 2.7.1. Use SUM + manual division,
        # which is portable across both backends and torch versions.
        loss_t = torch.tensor(result["loss"], device=self.device)
        dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
        loss_t /= self.world_size

        # Metrics and optimal-threshold search on the GLOBAL probabilities.
        return {"loss": loss_t.item(), **self._evaluate(all_probs, all_labels)}

    def _consolidate_optimizer(self) -> None:
        """ZeRO-1: each rank holds a shard of the optimizer state; rank 0 needs all of it before
        reading ``state_dict()``. It is a collective, so every rank calls it (before the
        rank-0 guard of the save methods). It is slow (about 35 s for ViT-B and 2 min for ViT-L
        on 2 x T4), so ``best.pt`` and ``last.pt`` of the same epoch share one consolidation.
        The key is ``_state_version`` (bumped by every ``train_epoch`` and ``load_checkpoint``),
        not the loop's epoch number, which can repeat across ``fit`` calls."""
        if self._consolidated_state == self._state_version:
            return
        self.optimizer.consolidate_state_dict(to=0)
        self._consolidated_state = self._state_version

    def save_checkpoint(self, epoch: int, metrics: dict):
        # Only rank 0 writes to disk (Trainer saves the unwrapped module: no "module." prefix)
        if self.ddp_options.zero_optimizer:
            self._consolidate_optimizer()
        if self.rank == 0:
            super().save_checkpoint(epoch, metrics)

    def save_last_checkpoint(self, epoch: int, metrics: dict, extra: dict | None = None):
        if self.ddp_options.zero_optimizer and self.checkpoint_keep != "all":   # keep=all: no last.pt
            self._consolidate_optimizer()
        if self.rank == 0:
            super().save_last_checkpoint(epoch, metrics, extra)
