"""The network at work: what one image does inside a ViT, during the training
(docs/diseno_red3d.md).

Two kinds of file, next to the inspection data (``inspect_<ts>/``) and part of the x-ray
(``monitor.xray.flow``):

* ``flow_<SSSSSS>.npz`` — a light *snapshot* after ``SSSSSS`` training batches, many per epoch:
  for the followed images, the attention of the query (class token) per head, the activation of
  **every** MLP neuron of every block, how much each neuron can write, and the answer.
* ``tensors_<SSSSSS>.npz`` — every matrix the first image goes through (``x``, ``Q``, ``K``,
  ``V``, attention, MLP…) and, if the model is small enough, the weights that produce them.
  Nothing is summarised: one stored value per value of the model. Only the first one (before
  training) and the latest are kept.

Everything comes from separate forwards in eval mode with no gradient. They draw no random
numbers, restore the mode of every module and only read; any error disables the capture with one
warning. The other monitors ignore these forwards (they only act on ``module.training``).
"""
from __future__ import annotations

import contextlib
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.training.architecture_monitor import _is_vit_attention
from src.training.events import TrainingListener
from src.training.monitor import core_classifier, forward_module, whole_batch
from src.training.xray import _patch_grid, attention_probs, block_modules

#: Steps always captured: the network changes fastest at the start.
EARLY_STEPS = (0, 1, 2, 4, 8, 16)

#: Tensors of a block in ``tensors_<SSSSSS>.npz``, in the order they are computed.
BLOCK_TENSORS = ("x", "ln1", "q", "k", "v", "attn", "attn_out", "mid", "ln2", "hidden", "mlp_out")
BLOCK_WEIGHTS = ("w_qkv", "w_proj", "w_fc1", "w_fc2")


# ── Supported networks ────────────────────────────────────────────────────────

def _is_standard_block(block: nn.Module) -> bool:
    """timm's pre-norm ViT ``Block``: ``x + ls1(attn(norm1(x)))``, then ``x + ls2(mlp(norm2(x)))``
    with an ``fc1 → act → fc2`` MLP. Only timm's own classes: BEiT or SAM have a ``Block`` and an
    ``Attention`` that look the same and add a relative position bias."""
    mlp = getattr(block, "mlp", None)
    return (type(block).__name__ == "Block"
            and type(block).__module__ == "timm.models.vision_transformer"
            and type(mlp).__module__ == "timm.layers.mlp" and _is_vit_attention(getattr(block, "attn", None))
            and all(isinstance(getattr(block, n, None), nn.Module) for n in ("norm1", "norm2"))
            and isinstance(getattr(mlp, "fc1", None), nn.Linear)
            and isinstance(getattr(mlp, "fc2", None), nn.Linear)
            and isinstance(getattr(mlp, "act", None), nn.Module))


def unsupported_reason(core: nn.Module) -> str | None:
    """Why the network cannot be followed, or ``None`` if it can: every block a standard ViT
    block, all of the same size, over a known patch grid."""
    blocks = [b for _, b in block_modules(core)]
    if not blocks or not all(_is_standard_block(b) for b in blocks):
        return "only ViT networks with timm's standard blocks are supported"
    if len({(b.attn.num_heads, b.mlp.fc1.in_features, b.mlp.fc2.in_features) for b in blocks}) > 1:
        return "the blocks do not all have the same size"
    if _patch_grid(core) is None:
        return "the patch grid is unknown"
    return None


def shape_of(core: nn.Module) -> dict:
    """The sizes of a network that :func:`unsupported_reason` accepts: enough to draw every matrix
    of its blocks to scale."""
    blocks = [b for _, b in block_modules(core)]
    backbone = getattr(core, "backbone", core)
    return {"grid": list(_patch_grid(core)),
            "n_prefix": int(getattr(backbone, "num_prefix_tokens", 0) or 0),
            "has_cls": getattr(backbone, "cls_token", None) is not None,
            "heads": int(blocks[0].attn.num_heads), "dim": int(blocks[0].attn.qkv.in_features),
            "units": int(blocks[0].mlp.fc2.in_features), "blocks": len(blocks),
            "params": sum(p.numel() for p in core.parameters())}


def tensor_values(core: nn.Module) -> int:
    """Values in the matrices of one image, summed over the blocks (:data:`BLOCK_TENSORS`)."""
    blocks = [b for _, b in block_modules(core)]
    h, w = _patch_grid(core)
    n = h * w + int(getattr(getattr(core, "backbone", core), "num_prefix_tokens", 0) or 0)
    dim, heads, units = (blocks[0].attn.qkv.in_features, blocks[0].attn.num_heads,
                         blocks[0].mlp.fc2.in_features)
    return len(blocks) * n * (9 * dim + heads * n + units)


# ── One forward, observed ─────────────────────────────────────────────────────

@contextlib.contextmanager
def evaluating(model: nn.Module):
    """Eval mode inside, and every module back in *its own* mode after it (a frozen backbone
    kept in eval must not come back in train)."""
    modes = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for m, mode in modes:
            m.training = mode


def _cpu16(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy().astype(np.float16)


class _Observer:
    """Hooks of one forward over the standard blocks. ``light()`` gives the snapshot arrays;
    ``tensors()`` the matrices of image 0 (only if ``full``)."""

    def __init__(self, core: nn.Module, full: bool):
        self.blocks = [b for _, b in block_modules(core)]
        backbone = getattr(core, "backbone", core)
        self.n_prefix = int(getattr(backbone, "num_prefix_tokens", 0) or 0)
        self.has_cls = getattr(backbone, "cls_token", None) is not None
        self.full = full
        self.attn: list = [None] * len(self.blocks)
        self.units: list = [None] * len(self.blocks)
        self.kept: dict[str, np.ndarray] = {}
        self._handles: list = []

    def _query(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        """The row of the query (on the CPU: the blocks may be on several GPUs): the class
        token, or the mean of the patches without one."""
        row = x.select(dim, 0) if self.has_cls else \
            x.narrow(dim, self.n_prefix, x.shape[dim] - self.n_prefix).mean(dim=dim)
        return row.cpu()

    def _keep(self, i: int, name: str, x: torch.Tensor) -> None:
        if self.full:
            self.kept[f"b{i:02d}.{name}"] = _cpu16(x[0])          # out of the GPU at once

    def _on_qkv(self, i: int, attn: nn.Module, out: torch.Tensor) -> None:
        rows = []
        for s in range(out.shape[0]):                    # one image at a time: H·N·N each
            probs = attention_probs(out[s], attn)
            rows.append(self._query(probs, 1))
            if s == 0:
                self._keep(i, "attn", probs[None])
        self.attn[i] = torch.stack(rows)
        if self.full:
            for name, part in zip("qkv", out[0].detach().float().chunk(3, dim=-1)):
                self._keep(i, name, part[None])

    def _on_hidden(self, i: int, x: torch.Tensor) -> None:
        self.units[i] = self._query(x.detach().float(), 1)
        self._keep(i, "hidden", x)

    def _hook(self, module: nn.Module | None, fn, pre: bool = False) -> None:
        if module is None:
            return
        self._handles.append(module.register_forward_pre_hook(lambda _m, a: fn(a[0])) if pre
                             else module.register_forward_hook(lambda _m, _a, o: fn(o)))

    def __enter__(self) -> "_Observer":
        for i, b in enumerate(self.blocks):
            self._hook(b.attn.qkv, lambda o, i=i, a=b.attn: self._on_qkv(i, a, o))
            # What fc2 reads: the output of the activation (after the MLP's norm, if any).
            self._hook(b.mlp.fc2, lambda x, i=i: self._on_hidden(i, x), pre=True)
            if self.full:
                def keep(name, i=i):
                    return lambda t: self._keep(i, name, t)
                self._hook(b, keep("x"), pre=True)
                self._hook(b.norm1, keep("ln1"))
                self._hook(getattr(b, "ls1", None) or b.attn, keep("attn_out"))
                self._hook(b.norm2, keep("mid"), pre=True)
                self._hook(b.norm2, keep("ln2"))
                self._hook(getattr(b, "ls2", None) or b.mlp, keep("mlp_out"))
        if self.full:
            self._hook(self.blocks[-1], lambda t: self.kept.__setitem__("out", _cpu16(t[0])))
        return self

    def __exit__(self, *_exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def light(self) -> dict:
        return {"attn": _cpu16(torch.stack(self.attn, dim=1)),         # (S, B, H, N)
                "units": _cpu16(torch.stack(self.units, dim=1))}       # (S, B, U)


def write_norms(blocks: list[nn.Module]) -> torch.Tensor:
    """``(B, U)``: length of the vector each neuron writes into the residual stream per unit of
    activation (the column of ``fc2``, after layer scale). ``|activation| × this`` is exactly the
    size of what the neuron adds."""
    out = []
    for b in blocks:
        w = b.mlp.fc2.weight.detach().float()
        gamma = getattr(getattr(b, "ls2", None), "gamma", None)
        out.append((w if gamma is None else w * gamma.detach().float()[:, None]).norm(dim=0).cpu())
    return torch.stack(out)


def block_weights(blocks: list[nn.Module]) -> dict[str, np.ndarray]:
    """The matrices of every block as the model applies them (``out × in``)."""
    out = {}
    for i, b in enumerate(blocks):
        for name, layer in zip(BLOCK_WEIGHTS, (b.attn.qkv, b.attn.proj, b.mlp.fc1, b.mlp.fc2)):
            out[f"b{i:02d}.{name}"] = _cpu16(layer.weight)
    return out


def observe(model: nn.Module, core: nn.Module, images: torch.Tensor, to_probs,
            autocast=None, full: bool = False) -> tuple[dict, dict | None]:
    """``(snapshot, tensors)`` of one forward over ``images`` (``tensors`` only if ``full``).
    ``to_probs`` is the task's ``probabilities`` (it knows about auxiliary heads)."""
    with evaluating(model), whole_batch(model), torch.no_grad(), _Observer(core, full) as seen, \
            (autocast() if autocast is not None else contextlib.nullcontext()):
        logits = model(images)
    if any(a is None for a in seen.attn) or any(u is None for u in seen.units):
        raise RuntimeError("some blocks did not run")
    light = seen.light()
    # float32: with a layer scale of 1e-6 these norms are below what a float16 resolves.
    light["write"] = write_norms(seen.blocks).numpy().astype(np.float32)
    light["probs"] = to_probs(logits.detach().float()).cpu().numpy().astype(np.float32)
    if not full:
        return light, None
    tensors = {**seen.kept, "image": _cpu16(images[0])}
    tensors["logits"] = logits[0].detach().float().cpu().numpy().astype(np.float32)
    return light, tensors


# ── Listener ──────────────────────────────────────────────────────────────────

class FlowMonitor(TrainingListener):
    """Takes the snapshots during the training and the tensors before it and at the last batch of
    each inspected epoch: always the weights being trained, never the average that the EMA decorator
    leaves in the model for the validation. ``predictions`` is the prediction monitor, whose Grad-CAM panel gives the
    followed images."""

    def __init__(self, trainer, predictions, task, sink, cfg: dict, every_epochs: int = 1):
        self._trainer, self._predictions, self._task, self._sink = trainer, predictions, task, sink
        self._dir = Path(predictions.dir)
        self._n = max(1, int(cfg["samples"]))
        self._every = max(1, int(cfg["flow_every"]))
        self._max = max(8, int(cfg["flow_max"]))
        self._share = float(cfg["flow_share"])
        self._full = bool(cfg["tensors"])
        self._tensors_mb = float(cfg["tensors_max_mb"])
        self._weights_max = int(cfg["weights_max_params"])
        self._every_epochs = max(1, int(every_epochs))
        self.step = 0
        self._images = self._positions = None
        self._files: dict[int, Path] = {}
        self._tensors: dict[int, Path] = {}
        self._epoch = 0
        self._inspected = False
        self._t0 = self._spent = self._epoch_spent = 0.0
        self._epoch_files: list[Path] = []

    # ── guard ────────────────────────────────────────────────────────────────

    def _off(self, message: str) -> None:
        self._images = None
        warnings.warn(f"network in motion disabled: {message}; the training continues",
                      RuntimeWarning, stacklevel=3)

    def _guarded(self, fn, *args) -> None:
        if self._images is None:
            return
        t = time.perf_counter()
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 — never stop the training
            self._off(repr(exc))
        dt = time.perf_counter() - t
        self._spent += dt
        self._epoch_spent += dt

    # ── TrainingListener ─────────────────────────────────────────────────────

    def on_fit_start(self, epochs):
        self._t0 = time.perf_counter()
        try:
            reason = unsupported_reason(core_classifier(self._trainer.model))
            if reason:
                self._off(reason)
                return
            images, self._positions = self._predictions.panel_images(self._n)
            if images is None:
                self._off("there is no image panel (monitor.gradcam: 0)")
                return
            self._images = images.to(self._trainer.device)
            self._full = self._full and self._tensors_fit()
        except Exception as exc:  # noqa: BLE001
            self._off(repr(exc))
            return
        self._guarded(self._take, 0, self._full)

    def on_epoch_start(self, epoch, epochs):
        self._epoch, self._epoch_spent, self._epoch_files = epoch, 0.0, []
        self._inspected = epoch % self._every_epochs == 0 or epoch == epochs

    def on_batch(self, epoch: int, batch_idx: int, n_batches: int, metrics: dict) -> None:
        self.step += 1
        if self._inspected and batch_idx == n_batches:
            self._guarded(self._take, batch_idx, self._full)
        elif self._due():
            self._guarded(self._take, batch_idx, False)

    def on_epoch_end(self, epoch, epochs, train_m, val_m, best, is_best, epoch_time_s):
        if self._epoch_files:
            kept = [self._rel(p) for p in self._epoch_files if p in self._files.values()]
            self._sink.emit("flow", epoch=epoch, step=self.step, snapshots=len(self._epoch_files),
                            files=kept[-2:], seconds=round(self._epoch_spent, 3))

    # ── capture ──────────────────────────────────────────────────────────────

    def _tensors_fit(self) -> bool:
        """The matrices of one image fit in ``tensors_max_mb`` (the attention grows with the
        square of the patches: a ViT-B at 512 px would need 400 MB each time)."""
        core = core_classifier(self._trainer.model)
        mb = tensor_values(core) * 2 / 1e6
        if mb > self._tensors_mb:
            warnings.warn(f"network in motion: the matrices of an image would take {mb:.0f} MB "
                          f"(monitor.xray.tensors_max_mb: {self._tensors_mb:g}); only the "
                          "snapshots are saved", RuntimeWarning, stacklevel=2)
        return mb <= self._tensors_mb

    def _due(self) -> bool:
        """An early step, or one of every ``flow_every``, unless the snapshots already take more
        than ``flow_share`` of the time of the run."""
        if self.step in EARLY_STEPS:
            return True
        return (self.step % self._every == 0
                and self._spent <= self._share * (time.perf_counter() - self._t0))

    def _take(self, batch: int, full: bool) -> None:
        trainer = self._trainer
        model, core = forward_module(trainer.model), core_classifier(trainer.model)
        light, tensors = observe(model, core, self._images, self._task.probabilities,
                                 getattr(trainer, "_autocast", None), full)
        where = {"step": np.int64(self.step), "epoch": np.int64(self._epoch),
                 "batch": np.int64(batch), "positions": np.asarray(self._positions, np.int64)}
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._dir / f"flow_{self.step:06d}.npz"
        self._save(path, {**where, **self._shape(core), **light})
        self._files[self.step] = path
        self._epoch_files.append(path)
        if tensors is not None:
            if sum(p.numel() for p in core.parameters()) <= self._weights_max:
                tensors.update(block_weights([b for _, b in block_modules(core)]))
            self._save_tensors({**where, **self._shape(core), **tensors})
        self._thin()

    @staticmethod
    def _save(path: Path, arrays: dict) -> None:
        """Atomic (the web reads while the run trains). Not compressed: float16 activations
        barely shrink, and the reader opens one matrix without decoding the rest."""
        tmp = path.with_suffix(".tmp")
        try:
            with open(tmp, "wb") as f:
                np.savez(f, **arrays)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)                  # a full disk must not leave it behind

    def _save_tensors(self, arrays: dict) -> None:
        path = self._dir / f"tensors_{self.step:06d}.npz"
        self._save(path, arrays)
        self._tensors[self.step] = path
        for step in sorted(self._tensors)[1:-1]:         # the first one and the latest stay
            self._tensors.pop(step).unlink(missing_ok=True)

    def _thin(self) -> None:
        """Over ``flow_max`` snapshots: twice the interval and drop the ones off it, so a long
        run keeps an even sampling of its whole length in a bounded space. The steps that have
        matrices keep their snapshot."""
        while len(self._files) > self._max:
            self._every *= 2
            keep = {max(self._files), *self._tensors}
            for step in [s for s in self._files if s % self._every and s not in keep]:
                self._files.pop(step).unlink(missing_ok=True)

    def _rel(self, path: Path) -> str:
        return f"{self._dir.name}/{path.name}"

    @staticmethod
    def _shape(core: nn.Module) -> dict:
        # The snapshot carries the neurons and the blocks in the shape of its arrays.
        return {k: np.bool_(v) if k == "has_cls" else np.array(v, np.int64)
                for k, v in shape_of(core).items() if k not in ("units", "blocks")}
