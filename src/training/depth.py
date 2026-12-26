"""What the network already knows after each block (docs/diseno_bloques.md).

For the images of the prediction monitor, in the same forward that gives their predictions:

* **the answer read early**: the output of every block goes through the network's own last
  normalisation, pooling and linear layer, as if the ones after it did not exist (the *logit
  lens*). Only where every block has the width the head reads (ViT and alike), and only if doing
  so with the last block gives back the real predictions: a network that reads its head in another
  way is left without it instead of getting a wrong figure;
* **how ordered the images are**: the labels each one shares with its nearest ones
  (:func:`src.analysis.cloud.neighbours`) on the mean of the patches. Valid for any network;
* **how they are arranged** (:mod:`src.analysis.sheets`): that same mean on a plane, and how much it looks
  like the one of before the first step.

Nothing of the training changes: no gradients, no random numbers, and the head's hooks do not run.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.analysis.cloud import likeness, neighbours
from src.analysis.sheets import alike, plane

MAX_IMAGES = 2000               # the neighbours need a distance for each pair
MAX_VALUES = 4_000_000          # blocks × images × classes of the early answers
SAME = 0.02                     # largest difference in a probability with the real prediction
HEAVY = "depth_probs"           # not kept at every epoch (``monitor.embeddings_every``)
KEYS = ("depth_blocks", HEAVY, "depth_near", "depth_plane", "depth_kept", "depth_same")
_CLASS_ATTENTION = ("cls_attn_blocks", "blocks_token_only")     # their class token joins later


def _device(module: nn.Module, default: torch.device) -> torch.device:
    return next((p.device for p in module.parameters()), default)


def _channel_axis(shape: tuple[int, ...]) -> int | None:
    """Where the channels of a 4-D output are: the two sides of a square image are equal and the
    channels are not. ``None`` when the shape does not tell."""
    _, a, b, c = shape
    if a == b != c:
        return 3
    return 1 if b == c != a else None


def _blocks(core: nn.Module) -> list[tuple[str, nn.Module]]:
    """The blocks, trained or frozen. A bare list of them (Twins) never runs as a module: it is opened."""
    from src.training.xray import block_modules
    out: list[tuple[str, nn.Module]] = []
    for name, module in block_modules(core, frozen=True):
        if isinstance(module, nn.ModuleList):
            out += [(f"{name}.{i}", m) for i, m in enumerate(module)]
        else:
            out.append((name, module))
    return out


class DepthReader:
    """Reads each block of ``core`` as it runs, inside a ``with``. The two readings are apart: one that
    fails stays in ``error`` and leaves the other, and neither ever reaches the forward."""

    def __init__(self, core: nn.Module, head: nn.Linear | None, probabilities, n_images: int):
        self.error: Exception | None = None
        self._handles: list = []
        self._head, self._probabilities, self._n = head, probabilities, n_images
        self._backbone = backbone = getattr(core, "backbone", core)
        self._prefix = int(getattr(backbone, "num_prefix_tokens", 0) or 0)
        self._axis: int | None = None           # channels of the latest 4-D output
        self._classless: set[int] = set()       # blocks that only return the class token
        self._order: list[int] = []             # as they run, which is not always as they are listed
        try:
            self._blocks = _blocks(core)
        except Exception as exc:  # noqa: BLE001 — never stop the training
            self.error, self._blocks = exc, []
        n = len(self._blocks)
        self._mean: list[list[torch.Tensor]] = [[] for _ in range(n)]
        self._probs: list[list[torch.Tensor]] = [[] for _ in range(n)]
        self._near = n > 1 and n_images <= MAX_IMAGES
        self._early = (
            n > 1 and head is not None and head.out_features * n * n_images <= MAX_VALUES
            and all(hasattr(backbone, a) for a in ("blocks", "norm", "forward_head", "num_features"))
            and not any(getattr(backbone, a, None) for a in _CLASS_ATTENTION))

    def __enter__(self) -> DepthReader:
        if self._near or self._early:
            self._handles = [m.register_forward_hook(lambda _m, _a, out, i=i: self._block(i, out))
                             for i, (_, m) in enumerate(self._blocks)]
        return self

    def __exit__(self, *_exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _block(self, i: int, out) -> None:
        """A block has run. A pipelined model comes here once per micro-batch, in order."""
        x = out[0] if isinstance(out, tuple | list) else out
        if i not in self._order:
            self._order.append(i)
        if self._near:
            try:
                self._keep_mean(i, x)
            except Exception as exc:  # noqa: BLE001 — the forward goes on
                self._near, self.error = False, self.error or exc
        if self._early:
            try:
                # The head reads one width: where a block has another there is nothing to read.
                self._early = x.dim() == 3 and x.shape[-1] == self._backbone.num_features
                if self._early:
                    self._probs[i].append(self._read(x))
            except Exception as exc:  # noqa: BLE001
                self._early, self.error = False, self.error or exc

    def _keep_mean(self, i: int, x: torch.Tensor) -> None:
        if x.dim() == 3:
            if x.shape[1] <= self._prefix:
                self._classless.add(i)          # CaiT's last ones: no patches to average
                return
            mean = x[:, self._prefix:].float().mean(1)
        else:
            self._axis = _channel_axis(tuple(x.shape)) or self._axis
            if self._axis is None:
                self._near = False              # an image that is not square: the axis is unknown
                return
            mean = x.float().mean((1, 2) if self._axis == 3 else (2, 3))
        self._mean[i].append(mean.cpu())

    def _read(self, x: torch.Tensor) -> torch.Tensor:
        # ``forward`` and ``F.linear``, not the modules: their hooks (the monitor's own one keeps the
        # input of the head) must only see the real pass.
        norm = self._backbone.norm
        z = self._backbone.forward_head(norm.forward(x.to(_device(norm, x.device))))
        z = z.to(self._head.weight.device)
        return self._probabilities(F.linear(z, self._head.weight, self._head.bias).float()).cpu()

    def arrays(self, probs: np.ndarray, targets: np.ndarray,
               start: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        """The arrays for the epoch's file; empty if there was nothing to read. ``start``: the
        :meth:`means` of before the first step."""
        out: dict[str, np.ndarray] = {}
        try:
            if (early := self._early_answers(probs)) is not None:
                out[HEAVY] = early
            if means := self.means():
                out |= self._arrangement(means, targets, start)
        except Exception as exc:  # noqa: BLE001 — never stop the training
            self.error = self.error or exc
        if out:
            out["depth_blocks"] = np.array([self._blocks[i][0] for i in self._kept()], dtype=str)
        return out

    def _kept(self) -> list[int]:
        return [i for i in self._order if i not in self._classless]

    def _early_answers(self, probs: np.ndarray) -> np.ndarray | None:
        if not self._early or self._classless or not all(self._probs):
            return None
        read = torch.stack([torch.cat(self._probs[i]) for i in self._order]).numpy()
        real = read[-1].shape == probs.shape and np.abs(read[-1] - probs).max() <= SAME
        return read.astype(np.float16) if real else None

    def means(self) -> dict[str, np.ndarray]:
        """``{block: (M, D)}``, the mean of the patches of each image, in the order they ran. Empty if some
        block could not be read, if it diverged or if these are not the images that were expected."""
        kept = self._kept()
        if not self._near or len(self._order) < len(self._blocks) or not all(self._mean[i] for i in kept):
            return {}
        means = {self._blocks[i][0]: torch.cat(self._mean[i]).numpy() for i in kept}
        return means if all(len(m) == self._n and np.isfinite(m).all() for m in means.values()) else {}

    @staticmethod
    def _arrangement(means: dict[str, np.ndarray], targets: np.ndarray,
                     start: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
        like = likeness(targets)
        planes = [plane(m) for m in means.values()]
        out = {"depth_near": np.stack([neighbours(m, like, None).share for m in means.values()]).astype(np.float16),
               "depth_plane": np.stack([xy for xy, _ in planes]).astype(np.float16),
               "depth_kept": np.array([kept for _, kept in planes], dtype=np.float32)}
        if start and start.keys() == means.keys():
            out["depth_same"] = np.array([alike(m, start[name]) for name, m in means.items()], dtype=np.float32)
        return out
