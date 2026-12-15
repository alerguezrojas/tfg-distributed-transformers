"""FSDPTrainer — fully sharded data parallel (FSDP2, ``torch.distributed.fsdp.fully_shard``).

Same bucle, loaders and metrics as DDP (it inherits from :class:`DDPTrainer`); what changes is
that parameters, gradients and optimizer state are split among the ranks instead of replicated:

* the model is sharded BEFORE the optimizer exists (``fully_shard`` replaces the parameters by
  ``DTensor`` shards, so an optimizer built earlier would hold stale ones), by
  :func:`shard_model`, which the builder calls; the trainer only receives the sharded model;
* ``reshard_after_forward=True`` (ZeRO-3, default) frees the gathered weights after each forward
  and gathers them again for the backward; ``False`` keeps them (ZeRO-2: more memory, less traffic);
* AMP keeps working with the stock ``GradScaler``: its ``found_inf`` is global over DTensor grads
  (checked in ``tests/integration/test_fsdp.py``), and ``clip_grad_norm_`` returns the GLOBAL norm;
* checkpoints hold a complete, ordinary ``state_dict`` (``eval``/``predict`` open them as any
  other), gathered to rank 0 with ``torch.distributed.checkpoint.state_dict``. Gathering is a
  collective, so every rank takes part and only rank 0 writes.

The monitors (``--monitor``, ``--xray``, ``--inspect``) read weights or run forwards on rank 0
only, which would block FSDP's collectives: the strategy declares them unsupported.

Launch with torchrun, like DDP:
    torchrun --nproc_per_node=2 scripts/train_fsdp.py --config configs/train_fsdp_kaggle.yaml
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.training.ddp_trainer import DDPTrainer
from src.training.trainer import Trainer

# First release with the public ``torch.distributed.fsdp.fully_shard``. Only torch 2.15 has run it
# here; the project (pyproject) requires torch >= 2.11, which is the minimum really supported.
MIN_TORCH = (2, 6)


def _torch_version() -> tuple[int, int]:
    major, minor = torch.__version__.split("+")[0].split(".")[:2]
    return int(major), int(minor)


def require_fsdp2() -> None:
    """Fail at start-up, clearly, if this torch has no FSDP2 (Kaggle images can be older)."""
    found = torch.__version__
    needed = ".".join(map(str, MIN_TORCH))
    if _torch_version() < MIN_TORCH:
        raise RuntimeError(f"la estrategia fsdp necesita torch >= {needed} (FSDP2, "
                           f"torch.distributed.fsdp.fully_shard); versión encontrada: {found}")
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(f"la estrategia fsdp necesita torch >= {needed} con "
                           f"torch.distributed.fsdp.fully_shard; versión encontrada: {found} "
                           f"({exc})") from exc


def broadcast_from_rank0(tensors) -> None:
    """Copy rank 0's values into every rank's ``tensors`` (parameters or buffers)."""
    import torch.distributed as dist
    for tensor in tensors:
        dist.broadcast(tensor.data, src=0)


def shard_model(model: nn.Module, reshard_after_forward: bool = True) -> nn.Module:
    """``fully_shard`` on every block of the body (innermost first) and then on the root, in place.

    Each block is its own communication unit, so only one block's weights are gathered at a time.
    The blocks come from :func:`src.training.xray.block_modules` (ViT ``backbone.blocks.N``, Swin,
    ResNet); parameter names do not change, so the LLRD groups are the same as with DDP.

    Ranks seed their RNG with ``seed + rank``, so each built its own initial weights; DDP equalises
    them by broadcasting rank 0's at wrap time and ``fully_shard`` does not, so rank 0's parameters
    and buffers are broadcast here first (every rank then shards the same model).

    The mesh is built on the device type the model already lives on (``fully_shard`` would pick
    CUDA whenever it exists, even for a gloo/CPU run)."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from src.training.xray import block_modules
    if getattr(getattr(model, "backbone", None), "elastic", False):
        raise ValueError("el modelo elástico (matvit_*) no se puede usar con fsdp: su contador de "
                         "pasos y el recorte del FFN no están pensados para parámetros repartidos. "
                         "Usen single o ddp.")
    broadcast_from_rank0([*model.parameters(), *model.buffers()])
    mesh = init_device_mesh(next(model.parameters()).device.type, (dist.get_world_size(),))
    options = {"mesh": mesh, "reshard_after_forward": reshard_after_forward}
    for _, block in sorted(block_modules(model), key=lambda item: -item[0].count(".")):
        fully_shard(block, **options)
    fully_shard(model, **options)
    return model


def _full_state_options():
    from torch.distributed.checkpoint.state_dict import StateDictOptions
    # Full (unsharded) state; cpu_offload gathers it onto rank 0 only (the other ranks get {})
    return StateDictOptions(full_state_dict=True, cpu_offload=True)


class FSDPTrainer(DDPTrainer):
    """DDPTrainer whose model is already sharded by ``shard_model`` (nothing to wrap here)."""

    def _place_model(self, model: nn.Module, device: torch.device) -> nn.Module:
        return model          # already placed and sharded by the builder (shard_model)

    def _wrap_model(self, device: torch.device):
        return self.model

    # ── Buffers (BatchNorm running stats): DDP broadcasts them each forward, FSDP2 does not ──

    @torch.no_grad()
    def eval_epoch(self, loader):
        # Training updates each rank's own running stats; evaluate (and checkpoint) with rank 0's,
        # as DDP's broadcast_buffers does. A few small tensors: cheap, and none for a plain ViT.
        broadcast_from_rank0(self.model.buffers())
        return super().eval_epoch(loader)

    def _checkpoint_map_location(self):
        return "cpu"          # the full state dict must not land on every GPU (OOM for big models)

    # ── Optimizer step: the norm is a collective on every rank ───────────────

    def _optimizer_step(self):
        """Unscale, clip and step like :class:`Trainer`, but always compute the global gradient
        norm (``max_norm=inf`` clips nothing) and return it as a float: with DTensor gradients the
        norm is a collective, and reading it only where a batch hook exists (rank 0) would hang
        the other ranks."""
        self._scaler.unscale_(self.optimizer)
        max_norm = self.grad_clip if self.grad_clip is not None else float("inf")
        pre_clip = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm))
        self._scaler.step(self.optimizer)
        self._scaler.update()
        return pre_clip

    # ── Checkpoints: full state_dict on rank 0 ───────────────────────────────

    def _model_state_dict(self) -> dict:
        from torch.distributed.checkpoint.state_dict import get_model_state_dict
        return get_model_state_dict(self.model, options=_full_state_options())

    def _optimizer_state_dict(self) -> dict:
        from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict
        return get_optimizer_state_dict(self.model, self.optimizer, options=_full_state_options())

    def _load_model_state(self, state_dict: dict) -> None:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
        set_model_state_dict(self.model, model_state_dict=state_dict,
                             options=StateDictOptions(full_state_dict=True))

    def _load_optimizer_state(self, state_dict: dict) -> None:
        from torch.distributed.checkpoint.state_dict import (StateDictOptions,
                                                              set_optimizer_state_dict)
        set_optimizer_state_dict(self.model, self.optimizer, optim_state_dict=state_dict,
                                 options=StateDictOptions(full_state_dict=True))

    def save_checkpoint(self, epoch: int, metrics: dict):
        # Gathering the state is collective: every rank builds it, only rank 0 writes.
        if self.rank != 0:
            self._checkpoint_state(epoch + self._epoch_offset, metrics)
            return
        Trainer.save_checkpoint(self, epoch, metrics)

    def save_last_checkpoint(self, epoch: int, metrics: dict, extra: dict | None = None):
        if self.checkpoint_keep == "all":      # no last.pt in this mode: nothing to gather
            return
        if self.rank != 0:
            self._checkpoint_state(epoch + self._epoch_offset, metrics)
            return
        Trainer.save_last_checkpoint(self, epoch, metrics, extra)

