"""What the network already knows after each block (docs/diseno_bloques.md).

For the images of the prediction monitor, in the same forward that gives their predictions:

* **the answer read early**: the output of every block goes through the network's own last
  normalisation, pooling and linear layer, as if the ones after it did not exist (the *logit
  lens*). Only where every block has the width the head reads (ViT and alike), and only if doing
  so with the last block gives back the real predictions: a network that reads its head in another
  way is left without it instead of getting a wrong figure;
* **how ordered the images are**: the labels each one shares with its nearest ones
  (:func:`src.analysis.cloud.neighbours`) on the mean of the patches. Valid for any network.

Nothing of the training changes: no gradients, no random numbers, and the head's hooks do not run.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.analysis.cloud import likeness, neighbours

MAX_IMAGES = 2000               # the neighbours need a distance for each pair
MAX_VALUES = 4_000_000          # blocks × images × classes of the early answers
SAME = 0.02                     # largest difference in a probability with the real prediction
KEYS = ("depth_blocks", "depth_probs", "depth_near")
_CLASS_ATTENTION = ("cls_attn_blocks", "blocks_token_only")     # their class token joins later


def _device(module: nn.Module, default: torch.device) -> torch.device:
    return next((p.device for p in module.parameters()), default)


class DepthReader:
    """Reads each block of ``core`` as it runs, between its creation and :meth:`close`. A failure
    never reaches the forward: it stops reading and stays in ``error``."""

    def __init__(self, core: nn.Module, head: nn.Linear | None, probabilities, n_images: int):
        self.error: Exception | None = None
        self._handles: list = []
        try:
            self._open(core, head, probabilities, n_images)
        except Exception as exc:  # noqa: BLE001 — never stop the training
            self._fail(exc)

    def _open(self, core, head, probabilities, n_images) -> None:
        from src.training.xray import _layout, block_modules
        backbone = getattr(core, "backbone", core)
        blocks = block_modules(core)
        n = len(blocks)
        self._names = [name for name, _ in blocks]
        self._backbone, self._head, self._probabilities = backbone, head, probabilities
        self._prefix = int(getattr(backbone, "num_prefix_tokens", 0) or 0)
        self._spatial = (1, 2) if _layout(core) == "nhwc" else (2, 3)
        self._mean: list[list[torch.Tensor]] = [[] for _ in blocks]
        self._probs: list[list[torch.Tensor]] = [[] for _ in blocks]
        self._near = n > 1 and n_images <= MAX_IMAGES
        self._early = (
            n > 1 and head is not None and head.out_features * n * n_images <= MAX_VALUES
            and all(hasattr(backbone, a) for a in ("blocks", "norm", "forward_head", "num_prefix_tokens"))
            and not any(getattr(backbone, a, None) for a in _CLASS_ATTENTION))
        if self._near or self._early:
            self._handles = [m.register_forward_hook(lambda _m, _a, out, i=i: self._block(i, out))
                             for i, (_, m) in enumerate(blocks)]

    def _fail(self, exc: Exception) -> None:
        self.error = self.error or exc
        self.close()

    def _block(self, i: int, out) -> None:
        """A block has run. A pipelined model comes here once per micro-batch, in order."""
        if self.error is not None:
            return
        try:
            x = out[0] if isinstance(out, tuple | list) else out
            tokens = x.dim() == 3
            if self._near:
                mean = x[:, self._prefix:].float().mean(1) if tokens else x.float().mean(self._spatial)
                self._mean[i].append(mean.cpu())
            self._early = self._early and tokens
            if self._early:
                self._probs[i].append(self._read(x))
        except Exception as exc:  # noqa: BLE001 — the forward goes on
            self._fail(exc)

    def _read(self, x: torch.Tensor) -> torch.Tensor:
        # ``forward`` and ``F.linear``, not the modules: their hooks (the monitor's own one keeps the
        # input of the head) must only see the real pass.
        norm = self._backbone.norm
        z = self._backbone.forward_head(norm.forward(x.to(_device(norm, x.device))))
        z = z.to(self._head.weight.device)
        return self._probabilities(F.linear(z, self._head.weight, self._head.bias).float()).cpu()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def arrays(self, probs: np.ndarray, targets: np.ndarray) -> dict[str, np.ndarray]:
        """The arrays for the epoch's file; empty if there was nothing to read."""
        self.close()
        if self.error is not None:
            return {}
        try:
            return self._arrays(probs, targets)
        except Exception as exc:  # noqa: BLE001 — never stop the training
            self._fail(exc)
            return {}

    def _arrays(self, probs: np.ndarray, targets: np.ndarray) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if self._early and all(self._probs):
            read = torch.stack([torch.cat(p) for p in self._probs]).numpy()
            if read[-1].shape == probs.shape and np.abs(read[-1] - probs).max() <= SAME:
                out["depth_probs"] = read.astype(np.float16)
        means = [torch.cat(m).numpy() for m in self._mean] if self._near and all(self._mean) else []
        if means and all(np.isfinite(m).all() for m in means):      # not in a run that diverged
            like = likeness(targets)
            out["depth_near"] = np.stack([neighbours(m, like, None).share for m in means]).astype(np.float16)
        if out:
            out["depth_blocks"] = np.array(self._names, dtype=str)
        return out
