"""Prediction and layer monitors — what the model decides, epoch by epoch.

Two :class:`~src.training.events.TrainingListener` observers that capture the raw
data the web's Inspector analyses (contract: ``docs/inspeccion.md``):

* :class:`PredictionMonitor` — a fixed, seeded subset of the validation split whose
  probabilities, per-sample loss, penultimate-layer embeddings (of some epochs, see
  :class:`SpacedEpochs`) and Grad-CAM maps are saved after every inspected epoch, plus the
  probabilities of the whole validation split (for curves and calibration). Written to ``inspect_<ts>/epoch_<EEE>.npz``.
* :class:`LayerStatsMonitor` — gradient norm, weight norm and update/weight ratio per
  group of layers every ``log_every`` batches, and per epoch the histograms of the weights
  and of the gradients of the epoch's last batch.

Neither changes the training: no global RNG is consumed (own ``torch.Generator``),
gradients are taken with ``torch.autograd.grad`` w.r.t. activations (parameter
``.grad`` is untouched), the model mode is restored, and the work happens after the
epoch has been timed. Rank 0 only; in DDP the unwrapped module is used so no
collective is ever issued.
"""
from __future__ import annotations

import contextlib
import math
import os
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.analysis.io import START_FILE
from src.training.depth import HEAVY as HEAVY_DEPTH, DepthReader
from src.training.events import TrainingListener

#: Defaults of the ``monitor:`` config section (docs/inspeccion.md).
MONITOR_DEFAULTS: dict = {
    "enabled": False, "samples": 512, "every": 1, "seed": 0, "thumbnail": 64,
    "embeddings": True, "embeddings_every": 5, "depth": True, "gradcam": 16, "full_val_max": 4_000_000,
    "layers": True, "architecture": True, "attention": True, "system_interval_s": 5,
}

SAME_THUMBNAIL = 2.0                    # mean difference, of 255 levels

#: Defaults of ``monitor.xray`` (docs/diseno_radiografia.md §3).
XRAY_DEFAULTS: dict = {
    "enabled": False, "samples": 4, "attention_rows": 1, "queries": 6, "key_grid": 16,
    "step": True, "step_batch": 10, "histogram_bins": 32,
    # The network in motion (docs/diseno_red3d.md): snapshots during the epoch and full matrices.
    "flow": True, "flow_every": 10, "flow_max": 120, "flow_share": 0.03,
    "tensors": True, "tensors_max_mb": 160, "weights_max_params": 30_000_000,
}


def monitor_config(cfg: dict) -> dict:
    """The ``monitor:`` section of a config with every default filled in (``xray`` is a nested
    section with its own defaults)."""
    section = cfg.get("monitor") or {}
    return {**MONITOR_DEFAULTS, **section, "xray": {**XRAY_DEFAULTS, **(section.get("xray") or {})}}


# ── Epochs that keep their embeddings ─────────────────────────────────────────

class SpacedEpochs:
    """Which inspected epochs keep their heavy arrays (embeddings and early answers): the first
    one, another every ``spacing`` epochs, the best so far and the latest. The last two change as
    the training goes on, so an epoch is only let go once another takes its place: a run that stops
    at any point (early stopping, a budget, a crash) still has its best and its last epoch."""

    def __init__(self, spacing: int):
        self._spacing = max(1, spacing)
        self._kept: list[int] = []               # epochs kept for good
        self._best: int | None = None
        self._latest: int | None = None

    def add(self, epoch: int, is_best: bool) -> list[int]:
        """Register an inspected epoch; the epochs that no longer need their heavy arrays."""
        candidates = {self._best, self._latest}
        if not self._kept or epoch - self._kept[-1] >= self._spacing:
            self._kept.append(epoch)
        self._best = epoch if is_best else self._best
        self._latest = epoch
        needed = {self._best, self._latest, *self._kept}
        return sorted(e for e in candidates if e is not None and e not in needed)


def drop_arrays(path: Path, *keys: str) -> None:
    """Rewrite an ``.npz`` without ``keys``, atomically: a reader sees the old file or the new one."""
    with np.load(path, allow_pickle=False) as z:
        if not set(keys) & set(z.files):
            return
        arrays = {k: z[k] for k in z.files if k not in keys}
    write_arrays(path, arrays)


def rewrite_arrays(path: Path, more: dict[str, np.ndarray]) -> None:
    """Rewrite an ``.npz`` with ``more`` arrays, atomically as well; the ones it had stay as they are."""
    with np.load(path, allow_pickle=False) as z:
        if clash := set(more) & set(z.files):
            raise ValueError(f"{path.name} already has {sorted(clash)}")
        arrays = {k: z[k] for k in z.files}
    write_arrays(path, {**arrays, **more})


def write_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """An ``.npz`` that appears whole or not at all, in place of the one there was."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())        # it takes the place of a finished file: on disk first
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# ── Model helpers ─────────────────────────────────────────────────────────────

def forward_module(model: nn.Module) -> nn.Module:
    """The callable to run inference with: DDP is unwrapped (a DDP forward on rank 0
    alone could issue collectives); a pipeline wrapper is kept (it places tensors)."""
    from src.training.checkpoints import unwrap_ddp
    return unwrap_ddp(model)


@contextlib.contextmanager
def whole_batch(model: nn.Module):
    """A pipelined model (GPipe) runs the forward once per micro-batch, and a hook would keep only
    the last one: inside, the forward takes the batch whole."""
    module = forward_module(model)
    micro = getattr(module, "micro_batches", None)
    if micro:
        module.micro_batches = 1
    try:
        yield
    finally:
        if micro:
            module.micro_batches = micro


def core_classifier(model: nn.Module) -> nn.Module:
    """The TimmClassifier inside DDP / ModelParallelViT wrappers (for hooks)."""
    from src.training.checkpoints import unwrap_model
    return unwrap_model(model)


def last_linear(model: nn.Module) -> nn.Linear | None:
    """The last ``nn.Linear`` — its input is the penultimate-layer embedding."""
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    return linears[-1] if linears else None


def cam_target(core: nn.Module):
    """(module, kind, n_prefix) for Grad-CAM, or None.

    ViT/DeiT: input of the last block's attention (``norm1``), tokens (B, N, D)
    without the prefix tokens.
    XCiT/CaiT: output of the last patch block. Their class token only joins later, in the
    class-attention layers, so these tokens are all patches and all of them reach the logits.
    Other backbones: hooked lazily as the last 4-D activation of the backbone's
    direct children (``kind == "map"``)."""
    backbone = getattr(core, "backbone", None)
    if backbone is None:
        return None
    blocks = getattr(backbone, "blocks", None)
    if isinstance(blocks, nn.Sequential | nn.ModuleList) and len(blocks) and \
            hasattr(backbone, "num_prefix_tokens"):
        if any(getattr(backbone, name, None) for name in ("cls_attn_blocks", "blocks_token_only")):
            return blocks[-1], "tokens", 0
        # The input of the last block's attention (its norm1), not the block output:
        # with a CLS-token head the last block's patch outputs never reach the logits,
        # so their gradient is zero (same choice as pytorch-grad-cam for ViT).
        last = blocks[-1]
        return getattr(last, "norm1", last), "tokens", int(backbone.num_prefix_tokens)
    children = [m for m in backbone.children()
                if not isinstance(m, nn.Identity | nn.Dropout)]
    return (children, "map", 0) if children else None


def _normalize_maps(cams: torch.Tensor) -> np.ndarray:
    """(P, h, w) float → uint8 0-255, each map scaled to its own maximum."""
    cams = cams.clamp(min=0)
    peak = cams.flatten(1).amax(dim=1).clamp(min=1e-12)
    return (cams / peak[:, None, None] * 255).round().to(torch.uint8).cpu().numpy()


def grad_cam(model: nn.Module, core: nn.Module, images: torch.Tensor,
             classes: torch.Tensor) -> np.ndarray | None:
    """Grad-CAM of ``classes`` for ``images`` (P, h, w) uint8, or None if the
    architecture has no usable layer. Gradients w.r.t. the activation only."""
    target = cam_target(core)
    if target is None:
        return None
    module, kind, n_prefix = target
    captured: list[torch.Tensor] = []

    frozen = not any(p.requires_grad for p in core.backbone.parameters())

    def keep(_m, _inp, out):
        if not isinstance(out, torch.Tensor):
            return None
        if not frozen or captured:
            captured.append(out)
            return None
        # Linear probe: nothing upstream needs grad, so the FIRST hooked activation becomes a
        # leaf that requires it (later ones then get a graph); the clone is what continues,
        # since in-place ReLUs may not touch a leaf.
        leaf = out.detach().requires_grad_()
        captured.append(leaf)
        return leaf.clone()

    modules = module if isinstance(module, list) else [module]
    handles = [m.register_forward_hook(keep) for m in modules]
    # A pipelined model (GPipe) would fire the hooks once per micro-batch and keep only the
    # last one's activations: the Grad-CAM forward runs on the whole batch.
    micro = getattr(forward_module(model), "micro_batches", None)
    if micro:
        forward_module(model).micro_batches = 1
    try:
        with torch.enable_grad():
            logits = model(images)
            if kind == "map":
                captured[:] = [a for a in captured if a.dim() == 4][-1:]
            if not captured:
                return None
            act = captured[-1]
            score = logits.gather(1, classes.to(logits.device)[:, None]).sum()
            (grads,) = torch.autograd.grad(score, act)
    finally:
        for h in handles:
            h.remove()
        if micro:
            forward_module(model).micro_batches = micro

    act, grads = act.detach().float(), grads.float()
    if kind == "tokens":
        act, grads = act[:, n_prefix:], grads[:, n_prefix:]
        side = math.isqrt(act.shape[1])
        if side * side != act.shape[1]:
            return None
        cams = (act * grads.mean(dim=1, keepdim=True)).sum(-1)
        cams = cams.reshape(-1, side, side)
    else:
        if getattr(core.backbone, "output_fmt", "NCHW") == "NHWC":   # e.g. Swin
            act, grads = act.permute(0, 3, 1, 2), grads.permute(0, 3, 1, 2)
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cams = (act * weights).sum(1)
    return _normalize_maps(F.relu(cams))


# ── Subset selection and thumbnails ───────────────────────────────────────────

def select_indices(n: int, m: int, seed: int,
                   labels: torch.Tensor | None = None) -> np.ndarray:
    """``m`` of ``n`` indices with an own generator (the global RNG is untouched).

    With one-hot/multi-hot ``labels`` (n, C), each class first gets up to ``m // C``
    of its samples, the rest is filled at random — rare classes stay represented."""
    g = torch.Generator().manual_seed(seed)
    m = min(m, n)
    perm = torch.randperm(n, generator=g)
    if labels is None or labels.dim() != 2:
        return np.sort(perm[:m].numpy())
    if labels.shape[1] == 1:
        # Binary targets are one column (the positive class): add the negative one,
        # or the "per class" quota would be the whole subset and fill it with positives.
        labels = torch.cat([1 - labels, labels], dim=1)
    chosen: list[int] = []
    taken = torch.zeros(n, dtype=torch.bool)
    per_class = max(1, m // labels.shape[1])
    for c in range(labels.shape[1]):
        members = perm[labels[perm, c] > 0.5][:per_class]
        members = members[~taken[members]]
        taken[members] = True
        chosen.extend(members.tolist())
    rest = perm[~taken[perm]][: max(0, m - len(chosen))]
    return np.sort(np.array((chosen + rest.tolist())[:m], dtype=np.int64))


def panel_positions(targets: np.ndarray, p: int) -> np.ndarray:
    """``p`` positions of the monitor set, cycling through the classes so every
    class (of the dominant label) appears in the Grad-CAM panel."""
    p = min(p, len(targets))
    if p == 0:
        return np.zeros(0, dtype=np.int64)
    primary = targets.argmax(axis=1)
    queues = [list(np.flatnonzero(primary == c)) for c in range(targets.shape[1])]
    out: list[int] = []
    while len(out) < p and any(queues):
        for q in queues:
            if q and len(out) < p:
                out.append(q.pop(0))
    return np.array(sorted(out), dtype=np.int64)


def thumbnails(images: torch.Tensor, side: int, true_colour: bool = False) -> np.ndarray:
    """(B, C, H, W) model inputs → (B, side, side, 3) uint8, each channel scaled to
    its own range (normalization constants are dataset-specific). ``true_colour``: the
    channels of an image share one range, which keeps its hue."""
    x = images[:, :3].float()
    over = (1, 2, 3) if true_colour else (2, 3)
    lo = x.amin(dim=over, keepdim=True)
    hi = x.amax(dim=over, keepdim=True)
    x = (x - lo) / (hi - lo).clamp(min=1e-6)
    x = F.interpolate(x, size=(side, side), mode="bilinear", antialias=True,
                      align_corners=False)
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def same_thumbnail(image: torch.Tensor, stored: np.ndarray) -> bool:
    """Whether ``image`` gives the stored thumbnail, but for the rounding of another version of torch."""
    now = thumbnails(image[None], stored.shape[0])[0].astype(np.int16)
    return float(np.abs(now - stored.astype(np.int16)).mean()) <= SAME_THUMBNAIL


def per_sample_loss(logits: torch.Tensor, targets: torch.Tensor,
                    sigmoid_outputs: bool) -> torch.Tensor:
    """Unweighted loss of each sample: mean BCE over classes, or cross-entropy."""
    if sigmoid_outputs:
        return F.binary_cross_entropy_with_logits(logits, targets,
                                                  reduction="none").mean(dim=1)
    return F.cross_entropy(logits, targets, reduction="none")


def dataset_groups(dataset) -> dict[str, np.ndarray] | None:
    """Per-sample grouping variables of a dataset (duck typing: a ``groups()`` method
    returning ``{name: (len(dataset),) array}``), looking through ``Subset`` wrappers.
    ``None`` if the dataset does not expose them."""
    if isinstance(dataset, Subset):
        inner = dataset_groups(dataset.dataset)
        if inner is None:
            return None
        idx = np.asarray(dataset.indices, dtype=np.int64)
        return {k: np.asarray(v)[idx] for k, v in inner.items()}
    fn = getattr(dataset, "groups", None)
    if not callable(fn):
        return None
    groups = {k: np.asarray(v) for k, v in fn().items()}
    for k, v in groups.items():
        if v.ndim != 1 or len(v) != len(dataset):
            raise ValueError(f"groups()[{k!r}] has shape {v.shape}; expected ({len(dataset)},)")
    return groups or None


# ── Prediction monitor ────────────────────────────────────────────────────────

class PredictionMonitor(TrainingListener):
    """Saves what the model predicts for a fixed validation subset, every epoch."""

    def __init__(self, trainer, val_dataset, task, classes, sink, log_dir: str | Path,
                 timestamp: str, config: dict, batch_size: int = 64, num_workers: int = 0,
                 selection: Callable[[dict], float] | None = None):
        self._trainer = trainer                  # base trainer: .model, .device
        self._task = task
        self._classes = list(classes)
        self._sink = sink
        self._cfg = {**MONITOR_DEFAULTS, **config}
        self._cfg["xray"] = {**XRAY_DEFAULTS, **(config.get("xray") or {})}
        self.xray_step = None                    # StepXRay, set by the builder (xray on)
        self._xray_ok = True
        self._log_dir = Path(log_dir)
        self.dir = self._log_dir / f"inspect_{timestamp}"
        self._val = val_dataset
        self._batch_size = max(1, min(int(batch_size), 64))
        self._num_workers = num_workers
        self._indices: np.ndarray | None = None
        self._targets: torch.Tensor | None = None
        self._panel = np.zeros(0, dtype=np.int64)
        self._cam_ok = True
        self._depth_warned = False
        self._start: dict[str, np.ndarray] = {}  # what each block said before the first step
        self._spaced = SpacedEpochs(int(self._cfg["embeddings_every"]))
        self._selection = selection              # value the best epoch is chosen by
        self._best_value = -math.inf
        self._thin_warned = False
        self._xray_pending = None
        self._warned = False

    # ── helpers ──────────────────────────────────────────────────────────────

    def _loader(self) -> DataLoader:
        # Own generator: a DataLoader iterator draws its base seed from the global
        # RNG otherwise, which would shift the training's random stream.
        return DataLoader(Subset(self._val, self._indices.tolist()),
                          batch_size=self._batch_size, shuffle=False,
                          num_workers=self._num_workers,
                          generator=torch.Generator().manual_seed(0))

    def _rel(self, path: Path) -> str:
        return str(path.relative_to(self._log_dir))

    def _warn(self, what: str, exc: Exception) -> None:
        if not self._warned:
            self._warned = True
            warnings.warn(f"prediction monitor: {what} failed ({exc!r}); the training "
                          f"continues", RuntimeWarning, stacklevel=3)

    # ── TrainingListener ─────────────────────────────────────────────────────

    def on_fit_start(self, epochs):
        try:
            self.prepare()
        except Exception as exc:  # noqa: BLE001 — never stop the training
            self._indices = None
            self._warn("set-up", exc)
            return
        try:
            self.keep_start()
        except Exception as exc:  # noqa: BLE001
            self._warn("the picture of before training", exc)
            self._warned = False                    # a lost epoch must still be said

    def prepare(self) -> None:
        """Choose the images to follow and write ``monitor_set.npz``. It raises: ``on_fit_start`` is
        what keeps a failure away from the training."""
        self.dir.mkdir(parents=True, exist_ok=True)
        labels = getattr(self._val, "targets", None)
        labels = torch.as_tensor(labels) if labels is not None else None
        self._indices = select_indices(len(self._val), int(self._cfg["samples"]),
                                       int(self._cfg["seed"]), labels)
        targets, thumbs = [], []
        side = int(self._cfg["thumbnail"])
        for images, y in self._loader():
            targets.append(self._task.hard_targets(y.float()).to(torch.uint8))
            thumbs.append(thumbnails(images, side))
        self._targets = torch.cat(targets)
        target_np = self._targets.numpy()
        self._panel = panel_positions(target_np, int(self._cfg["gradcam"]))
        model = core_classifier(self._trainer.model)
        head = last_linear(model)
        np.savez_compressed(
            self.dir / "monitor_set.npz", indices=self._indices, targets=target_np,
            thumbs=np.concatenate(thumbs), panel=self._panel,
            classes=np.array(self._classes, dtype=str), task=np.array(self._task.name))
        self._save_groups()
        self._sink.emit("monitor_start", dir=self._rel(self.dir),
                        samples=len(self._indices), panel=len(self._panel),
                        classes=self._classes,
                        full_val=len(self._val) * len(self._classes)
                        <= int(self._cfg["full_val_max"]),
                        embedding_dim=head.in_features if head is not None else None)

    def _save_groups(self) -> None:
        """``groups.npz``: the dataset's grouping variables at the monitored indices, so
        row i is sample i of ``monitor_set.npz`` (only if the dataset has ``groups()``)."""
        try:
            groups = dataset_groups(self._val)
            if groups is not None:
                np.savez_compressed(self.dir / "groups.npz",
                                    **{k: v[self._indices] for k, v in groups.items()})
        except Exception as exc:  # noqa: BLE001 — the monitor goes on without groups
            self._warn("groups.npz", exc)

    def on_epoch_end(self, epoch, epochs, train_m, val_m, best, is_best, epoch_time_s):
        if self._indices is None:
            return
        is_best = self._best_of_run(val_m, is_best)
        every = max(1, int(self._cfg["every"]))
        if epoch % every and epoch != epochs:
            return
        t0 = time.time()
        try:
            path = self._capture(epoch, val_m)
        except Exception as exc:  # noqa: BLE001
            self._warn(f"epoch {epoch} capture", exc)
            return
        if self._cfg["embeddings"] or self._cfg["depth"]:
            self._thin_epochs(epoch, is_best)
        self._sink.emit("inspection", epoch=epoch, file=self._rel(path),
                        seconds=round(time.time() - t0, 3))
        self._emit_xray(epoch)

    def _epoch_path(self, epoch: int) -> Path:
        return self.dir / f"epoch_{epoch:03d}.npz"

    def _best_of_run(self, val_m: dict, is_best: bool) -> bool:
        """Best epoch among those of this run, which is the one the web opens. With ``--resume``
        the loop's ``is_best`` also competes with the run it continues."""
        if self._selection is None:
            return is_best
        value = self._selection(val_m)
        if not value > self._best_value:        # NaN never is
            return False
        self._best_value = value
        return True

    def _thin_epochs(self, epoch: int, is_best: bool) -> None:
        """Take the embeddings and the early answers out of the epochs that no longer need them
        (``embeddings_every``)."""
        for old in self._spaced.add(epoch, is_best):
            try:
                drop_arrays(self._epoch_path(old), "embeddings", HEAVY_DEPTH)
            except Exception as exc:  # noqa: BLE001 — a larger file is no reason to stop
                if not self._thin_warned:       # its own flag: a lost capture must still be said
                    self._thin_warned = True
                    warnings.warn(f"prediction monitor: the embeddings and answers of epoch {old} could not be "
                                  f"removed ({exc!r}); the file stays whole", RuntimeWarning, stacklevel=2)

    def follow(self, indices: np.ndarray, targets: np.ndarray) -> None:
        """The images of a ``monitor_set.npz`` that already exists, without their Grad-CAM panel."""
        self._indices, self._targets = np.asarray(indices), torch.as_tensor(np.asarray(targets))

    def keep_start(self) -> None:
        """``start.npz``: the followed images as the network sees them before its first step. A run that
        goes on from a checkpoint has none: its weights are trained already."""
        resumed = getattr(self._trainer, "_epoch_offset", 0) > 0
        if not resumed and (self._cfg["embeddings"] or self._cfg["depth"]):
            write_arrays(self.dir / START_FILE, self.read_start(self._trainer))

    def read_start(self, trainer) -> dict[str, np.ndarray]:
        """The arrays of ``start.npz`` with the weights of ``trainer``, which every later epoch is compared
        with. The early answers are left out: a head that has learnt nothing gives none."""
        arrays, self._start = self._answers(trainer)
        arrays.pop(HEAVY_DEPTH, None)
        return arrays

    def _capture(self, epoch: int, val_m: dict) -> Path:
        arrays, xray, xray_s = self._read()
        arrays.update(self._full_val(val_m))
        path = self._epoch_path(epoch)
        np.savez_compressed(path, **arrays)
        self._xray_pending = (epoch, xray, xray_s) if xray is not None else None
        return path

    def capture(self, epoch: int, val_m: dict) -> Path:
        """Write ``epoch_<EEE>.npz`` with the weights as they are now, outside a training."""
        return self._capture(epoch, val_m)

    def read(self) -> dict[str, np.ndarray]:
        """What :meth:`capture` would write of the followed images, without writing it."""
        return self._read()[0]

    def _read(self) -> tuple[dict[str, np.ndarray], dict | None, float]:
        """The arrays of the followed images, those of the X-ray and the seconds this one took."""
        model = forward_module(self._trainer.model)
        core = core_classifier(self._trainer.model)
        device = self._trainer.device
        was_training = model.training
        arrays, _ = self._answers(self._trainer)
        model.eval()
        try:
            if len(self._panel) and self._cam_ok:
                arrays.update(self._cams(model, core, device, arrays["probs"]))
            t_xray = time.time()
            xray = self._xray_sample(model, core, device)
            xray_s = time.time() - t_xray
        finally:
            model.train(was_training)
        return arrays, xray, xray_s

    def _answers(self, trainer) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """One forward over the followed images: predictions, loss, embeddings and what was read after
        each block, and the means of the blocks (:meth:`DepthReader.means`)."""
        model = forward_module(trainer.model)
        core = core_classifier(trainer.model)
        device = trainer.device
        was_training = model.training
        head = last_linear(core) if self._cfg["embeddings"] else None
        feats: list[torch.Tensor] = []
        hook = (head.register_forward_hook(lambda _m, inp, _o: feats.append(inp[0].detach()))
                if head is not None else None)
        probs, losses = [], []
        depth = (DepthReader(core, last_linear(core), self._task.probabilities, len(self._indices))
                 if self._cfg["depth"] else None)
        model.eval()
        try:
            # Same autocast as eval_epoch, so the subset's probabilities match the
            # validation ones under amp/bf16.
            autocast = getattr(trainer, "_autocast", None)
            with torch.no_grad(), depth or contextlib.nullcontext():
                for images, y in self._loader():
                    with autocast() if autocast is not None else contextlib.nullcontext():
                        logits = model(images.to(device))
                    logits = logits.float()
                    y = y.float().to(logits.device)
                    probs.append(self._task.probabilities(logits).cpu())
                    losses.append(per_sample_loss(self._task.main_logits(logits),
                                                  self._task.main_targets(y),
                                                  self._task.sigmoid_outputs).cpu())
        finally:
            if hook is not None:
                hook.remove()
            model.train(was_training)
        arrays = {"probs": torch.cat(probs).numpy().astype(np.float16),
                  "loss": torch.cat(losses).numpy().astype(np.float32)}
        if feats:
            arrays["embeddings"] = torch.cat([f.float().cpu() for f in feats]).numpy().astype(np.float16)
        if depth is None:
            return arrays, {}
        arrays.update(self._depth_arrays(depth, torch.cat(probs)))
        return arrays, depth.means()

    def _depth_arrays(self, depth: DepthReader, probs: torch.Tensor) -> dict[str, np.ndarray]:
        """What was read after each block. A failure is said once, with its own flag: a capture lost
        later must still be said."""
        arrays = depth.arrays(probs.numpy(), self._targets.numpy(), self._start)
        if depth.error is not None and not self._depth_warned:
            self._depth_warned = True
            warnings.warn(f"prediction monitor: reading the blocks failed ({depth.error!r}); the "
                          "training continues", RuntimeWarning, stacklevel=2)
        return arrays

    def panel_images(self, n: int) -> tuple[torch.Tensor | None, np.ndarray]:
        """The first ``n`` images of the panel and their positions in ``monitor_set.npz``
        (``None`` without a panel)."""
        positions = self._panel[:n]
        if self._indices is None or not len(positions):
            return None, positions
        return (torch.stack([self._val[int(self._indices[p])][0] for p in positions]),
                positions)

    # ── X-ray (docs/diseno_radiografia.md) ───────────────────────────────────

    def _xray_sample(self, model, core, device) -> dict | None:
        """Arrays of ``xray_<EEE>.npz`` for the panel's first ``samples`` images, or ``None``
        (off, no panel, or failed: warned once and disabled, the capture goes on)."""
        cfg = self._cfg["xray"]
        n = min(int(cfg["samples"]), len(self._panel))
        if not (cfg["enabled"] and self._xray_ok and n):
            return None
        try:
            from src.training.xray import capture_sample
            images, positions = self.panel_images(n)
            return capture_sample(model, core, images.to(device), positions, cfg,
                                  getattr(self._trainer, "_autocast", None))
        except Exception as exc:  # noqa: BLE001 — never stop the training
            self._xray_ok = False
            self._warn("x-ray of the sample", exc)
            return None

    def _emit_xray(self, epoch: int) -> None:
        """Write ``xray_<EEE>.npz`` and emit the ``xray`` event with the files of the epoch (the
        sample and, if the step was captured, ``step_<EEE>.npz``)."""
        pending, self._xray_pending = self._xray_pending, None
        step = self.xray_step.results.pop(epoch, None) if self.xray_step is not None else None
        if pending is None and step is None:
            return
        files, seconds, extra = [], 0.0, {}
        try:
            if pending is not None and pending[0] == epoch:
                path = self.dir / f"xray_{epoch:03d}.npz"
                t0 = time.time()
                np.savez_compressed(path, **pending[1])
                files.append(self._rel(path))
                seconds += pending[2] + time.time() - t0
        except Exception as exc:  # noqa: BLE001
            self._xray_ok = False
            self._warn("x-ray file", exc)
        if step is not None:
            files.append(self._rel(step[0]))
            seconds += step[1]
            extra = {"units": step[2]}
        if files:
            self._sink.emit("xray", epoch=epoch, files=files, seconds=round(seconds, 3), **extra)

    def _cams(self, model, core, device, probs: np.ndarray) -> dict:
        images = torch.stack([self._val[int(self._indices[p])][0] for p in self._panel])
        classes = torch.as_tensor(probs[self._panel].astype(np.float32).argmax(axis=1))
        try:
            maps = grad_cam(model, core, images.to(device), classes)
        except Exception as exc:  # noqa: BLE001 — keep the rest of the capture
            self._cam_ok = False
            warnings.warn(f"prediction monitor: Grad-CAM failed ({exc!r}); maps "
                          f"disabled, predictions are still saved", RuntimeWarning,
                          stacklevel=2)
            return {}
        if maps is None:
            self._cam_ok = False
            warnings.warn("prediction monitor: Grad-CAM is not available for this "
                          "architecture; maps disabled", RuntimeWarning, stacklevel=2)
            return {}
        return {"cam": maps, "cam_class": classes.numpy().astype(np.int64)}

    def _full_val(self, val_m: dict) -> dict:
        out: dict = {}
        threshold = val_m.get("_optimal_threshold")
        out["threshold"] = np.float32(0.5 if threshold is None else threshold)
        probs, labels = val_m.get("_probs"), val_m.get("_labels")
        if probs is None or labels is None:
            return out
        if probs.numel() > int(self._cfg["full_val_max"]):
            return out
        out["val_probs"] = probs.float().cpu().numpy().astype(np.float16)
        out["val_targets"] = labels.cpu().numpy().astype(np.uint8)
        return out


# ── Layer statistics ──────────────────────────────────────────────────────────

def layer_group(name: str) -> str:
    """Group a parameter name into a readable layer group:
    ``backbone.blocks.3.attn.qkv.weight`` → ``backbone.blocks.3``."""
    parts = name.split(".")
    while parts and parts[0] in ("module", "base"):          # DDP / pipeline wrappers
        parts = parts[1:]
    for i, part in enumerate(parts[:-1]):
        if part.isdigit():
            return ".".join(parts[: i + 1])
    return ".".join(parts[:2])


class LayerStatsMonitor(TrainingListener):
    """Per-group gradient/weight norms and update ratio (batch hook) and weight and
    last-batch gradient histograms (epoch end). The update is the step AdamW just applied, rebuilt from
    its state; for other optimizers (Adam with coupled weight decay, AMSGrad, SGD…)
    ``lr × grad`` is used as an approximation."""

    BINS = 32

    def __init__(self, trainer, sink, log_every: int = 50):
        self._trainer = trainer
        self._sink = sink
        self._log_every = max(1, int(log_every))
        self._epoch = 0
        self._groups: OrderedDict[str, list] | None = None
        self._grad_hists: list[dict] | None = None   # last batch of the epoch
        self._warned = False

    def _param_groups(self) -> OrderedDict[str, list]:
        if self._groups is None:
            hyper = {}
            for group in self._trainer.optimizer.param_groups:
                for p in group["params"]:
                    hyper[id(p)] = group
            groups: OrderedDict[str, list] = OrderedDict()
            for name, p in self._trainer.model.named_parameters():
                if p.requires_grad:
                    groups.setdefault(layer_group(name), []).append((p, hyper.get(id(p))))
            self._groups = groups
        return self._groups

    def _update(self, p: torch.Tensor, hp: dict | None) -> torch.Tensor | None:
        if hp is None or p.grad is None:
            return None
        opt = self._trainer.optimizer
        # ZeRO-1 wraps the real optimizer (``.optim``): the Adam state is there, and only for this
        # rank's share of the parameters (None after a load for the others)
        sharded = hasattr(opt, "optim")
        real = getattr(opt, "optim", opt)
        state = real.state.get(p) or {}
        if sharded and not state:
            return None            # another rank owns this parameter: no data, not an estimate
        lr = hp.get("lr", 0.0)
        decoupled = (isinstance(real, torch.optim.AdamW)
                     or hp.get("decoupled_weight_decay", False))
        if decoupled and not hp.get("amsgrad", False) and \
                "exp_avg" in state and "exp_avg_sq" in state:
            beta1, beta2 = hp.get("betas", (0.9, 0.999))
            step = float(state.get("step", 1))
            m_hat = state["exp_avg"] / (1 - beta1 ** step)
            v_hat = state["exp_avg_sq"] / (1 - beta2 ** step)
            upd = m_hat / (v_hat.sqrt() + hp.get("eps", 1e-8))
            return lr * (upd + hp.get("weight_decay", 0.0) * p.detach())
        return lr * p.grad

    def on_epoch_start(self, epoch, epochs):
        self._epoch = epoch
        self._grad_hists = None

    def on_batch(self, epoch: int, batch_idx: int, n_batches: int, metrics: dict) -> None:
        if batch_idx % self._log_every and batch_idx != n_batches:
            return
        try:
            self._sink.emit("layers", epoch=self._epoch or epoch, batch=batch_idx,
                            groups=self._stats())
        except Exception as exc:  # noqa: BLE001 — never stop the training
            self._warn_once(f"layer monitor failed ({exc!r}); disabled warnings follow silently")
        if batch_idx == n_batches:          # the epoch's last batch: its gradients
            try:
                self._grad_hists = self._histograms(gradients=True)
            except Exception as exc:  # noqa: BLE001
                self._warn_once(f"gradient histograms failed ({exc!r})")

    def _warn_once(self, message: str) -> None:
        if not self._warned:
            self._warned = True
            warnings.warn(message, RuntimeWarning, stacklevel=3)

    @torch.no_grad()
    def _stats(self) -> list[dict]:
        # Squared norms are accumulated on each parameter's device and copied to the
        # CPU once per (group, device): a handful of syncs instead of one per tensor.
        per_group = []
        sharded = hasattr(self._trainer.optimizer, "optim")
        for name, params in self._param_groups().items():
            acc: dict[torch.device, torch.Tensor] = {}
            for p, hp in params:
                w = p.detach().float()
                zero = w.new_zeros(())
                grad = p.grad.detach().float().pow(2).sum() if p.grad is not None else zero
                upd = self._update(p, hp)
                w2 = w.pow(2).sum()
                # With ZeRO-1 only this rank's parameters have an update: the ratio is taken
                # over those (their update against their weights), not over the whole group
                own_w2 = w2 if (upd is not None or not sharded) else zero
                row = torch.stack([w2, grad, upd.float().pow(2).sum() if upd is not None else zero,
                                   own_w2])
                acc[w.device] = acc[w.device] + row if w.device in acc else row
            per_group.append((name, acc))
        rows = []
        for name, acc in per_group:
            w2, g2, u2, own_w2 = (sum(v.cpu() for v in acc.values()).tolist() if acc
                                  else (0.0, 0.0, 0.0, 0.0))
            wn, own_wn = math.sqrt(w2), math.sqrt(own_w2)
            rows.append({"name": name, "grad_norm": math.sqrt(g2), "weight_norm": wn,
                         "update_ratio": math.sqrt(u2) / own_wn if own_wn > 0 else None})
        return rows

    def on_epoch_end(self, epoch, epochs, train_m, val_m, best, is_best, epoch_time_s):
        try:
            self._sink.emit("histograms", epoch=epoch, kind="weights",
                            groups=self._histograms())
            if self._grad_hists is not None:
                self._sink.emit("histograms", epoch=epoch, kind="gradients",
                                groups=self._grad_hists)
        except Exception as exc:  # noqa: BLE001
            self._warn_once(f"layer histograms failed ({exc!r})")
        self._grad_hists = None

    @torch.no_grad()
    def _histograms(self, gradients: bool = False) -> list[dict]:
        """Histogram (``BINS`` bins between the group's min and max) of each group's
        weights, or of its current ``.grad``. Groups without gradients, or with NaN/inf
        values (``histc`` cannot bin them), are skipped.
        Computed on each tensor's device; only the min/max of each tensor are copied."""
        rows = []
        for name, params in self._param_groups().items():
            if gradients:
                tensors = [p.grad.detach().float() for p, _ in params if p.grad is not None]
            else:
                tensors = [p.detach().float() for p, _ in params]
            if not tensors:
                continue
            ends = torch.stack([torch.stack([t.min(), t.max()]).cpu() for t in tensors])
            lo, hi = ends[:, 0].min().item(), ends[:, 1].max().item()
            if not (math.isfinite(lo) and math.isfinite(hi)):
                continue                    # NaN/inf values: histc cannot bin them
            if hi <= lo:
                hi = lo + 1e-6
            counts = sum(torch.histc(t, bins=self.BINS, min=lo, max=hi).cpu()
                         for t in tensors)
            edges = torch.linspace(lo, hi, self.BINS + 1)
            rows.append({"name": name, "edges": edges.tolist(),
                         "counts": counts.long().tolist()})
        return rows
