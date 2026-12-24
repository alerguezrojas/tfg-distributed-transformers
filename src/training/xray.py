"""X-ray of a run — one sample and one step, layer by layer (docs/diseno_radiografia.md).

Two captures, both written next to the inspection data (``inspect_<ts>/``) and announced by
one ``xray`` event per inspected epoch:

* :func:`capture_sample` — ``xray_<EEE>.npz``, at the end of the epoch, in the same context as
  the prediction monitor's capture (eval, no grad, same autocast): a separate forward with the
  first ``samples`` images of the Grad-CAM panel. Per block, the norm of every token, how much
  the block rewrites it, and, in timm's standard ViT ``Attention``, where each head looks
  (recomputed from ``qkv``: fused attention never builds the matrix) plus the attention rollout
  of Abnar and Zuidema (2020).
* :class:`StepXRay` — ``step_<EEE>.npz``, one training step per inspected epoch: statistics,
  histogram, dead units, gradient and weight RMS of every leaf module, and measured times
  (module, block, step).

Neither changes the training: no random numbers, only reads of detached tensors, tensor hooks
that return nothing (the gradient is untouched), and any error disables the x-ray with one
warning. Only rank 0 (it hangs from the event sink, like the architecture monitor).
"""
from __future__ import annotations

import contextlib
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.training.architecture_monitor import (
    _CONTAINERS, _family, _first_tensor, _is_vit_attention, describe,
)
from src.training.events import TrainingListener
from src.training.monitor import core_classifier, whole_batch

_STEP_SAMPLES = 2     # images of the captured step the statistics are taken on
_TINY = 1e-12
_ACTIVATIONS = frozenset({
    "ReLU", "ReLU6", "GELU", "SiLU", "Hardswish", "LeakyReLU", "ELU", "Mish", "PReLU", "SELU",
    "Swish", "GELUTanh", "QuickGELU"})


# ── Blocks and token maps (pure: tensors in, tensors out) ─────────────────────

def block_modules(core: nn.Module, frozen: bool = False) -> list[tuple[str, nn.Module]]:
    """The blocks of the body in depth order, named as the architecture event: ViT
    ``backbone.blocks.N``, Swin ``backbone.layers.I.blocks.J``, ResNet ``backbone.layerI.J``
    (a stage that holds a ``blocks`` container is opened into its blocks). Those of a frozen
    backbone, only with ``frozen``."""
    out: list[tuple[str, nn.Module]] = []
    for node in describe(core, frozen=frozen)["nodes"]:
        if node["kind"] not in ("block", "stage"):
            continue
        module = core.get_submodule(node["id"])
        inner = getattr(module, "blocks", None)
        if node["kind"] == "stage" and isinstance(inner, _CONTAINERS):
            out += [(f"{node['id']}.blocks.{i}", b) for i, b in enumerate(inner)]
        else:
            out.append((node["id"], module))
    return out


def _layout(core: nn.Module) -> str:
    """``nhwc`` (Swin: channels last) or ``nchw`` for 4-D block outputs."""
    return "nhwc" if _family(core, {}) == "swin" else "nchw"


def _patch_grid(core: nn.Module) -> tuple[int, int] | None:
    grid = getattr(getattr(getattr(core, "backbone", core), "patch_embed", None),
                   "grid_size", None)
    return (int(grid[0]), int(grid[1])) if grid is not None and len(grid) == 2 else None


def token_view(x: torch.Tensor, n_prefix: int, layout: str,
               grid: tuple[int, int] | None) -> torch.Tensor:
    """A block's activation ``(S, ...)`` as a channels-last token grid ``(S, h, w, C)`` without
    prefix tokens: ViT ``(S, N, C)``, Swin ``(S, H, W, C)``, CNN ``(S, C, H, W)``."""
    if x.dim() == 3:
        tokens = x[:, n_prefix:]
        h, w = grid if grid is not None else (math.isqrt(tokens.shape[1]),) * 2
        if h * w != tokens.shape[1]:
            raise ValueError(f"{tokens.shape[1]} patch tokens do not fill a {h}x{w} grid")
        return tokens.reshape(x.shape[0], h, w, x.shape[-1])
    if x.dim() == 4:
        return x if layout == "nhwc" else x.permute(0, 2, 3, 1)
    raise ValueError(f"unsupported block output of shape {tuple(x.shape)}")


def token_maps(out: torch.Tensor, inp: torch.Tensor | None, n_prefix: int, layout: str,
               grid: tuple[int, int] | None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(norm, change)`` of every token, each ``(S, h, w)`` float32: the L2 norm of the block's
    output and ``‖out − in‖ / ‖in‖``. ``change`` is NaN where the block changes the shape of its
    input (the first block of a ResNet stage)."""
    o = token_view(out.detach().float(), n_prefix, layout, grid)
    norm = o.norm(dim=-1)
    if inp is None or inp.shape != out.shape:
        return norm, torch.full_like(norm, float("nan"))
    i = token_view(inp.detach().float(), n_prefix, layout, grid)
    return norm, (o - i).norm(dim=-1) / i.norm(dim=-1).clamp_min(_TINY)


def to_grid(maps: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """``(S, h', w')`` → ``(S, h, w)`` repeating each cell (nearest neighbour: no invented
    detail) when a stage has a coarser resolution than the first one."""
    if tuple(maps.shape[-2:]) == tuple(grid):
        return maps
    return F.interpolate(maps[:, None], size=tuple(grid), mode="nearest")[:, 0]


# ── Attention of one image (pure torch) ───────────────────────────────────────

def attention_probs(qkv: torch.Tensor, attn: nn.Module) -> torch.Tensor:
    """Softmax attention ``(H, N, N)`` of one image, recomputed from the output of the ``qkv``
    projection ``(N, 3C)`` with the module's own ``q_norm``/``k_norm`` and ``scale``."""
    n, c3 = qkv.shape
    h = int(attn.num_heads)
    # float32 and no autocast: under AMP the matmul would drop to fp16/bf16 (~2 % error).
    with torch.autocast(device_type=qkv.device.type, enabled=False):
        qkv = qkv.detach().float().reshape(n, 3, h, c3 // (3 * h)).permute(1, 2, 0, 3)
        q = getattr(attn, "q_norm", nn.Identity())(qkv[0])
        k = getattr(attn, "k_norm", nn.Identity())(qkv[1])
        return torch.softmax((q @ k.transpose(-1, -2)) * float(attn.scale), dim=-1)


def query_maps(probs: torch.Tensor, n_prefix: int, has_cls: bool,
               grid: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Where the query looks, per head: ``(H, h, w)`` over the patches, and the ``(H,)`` mass
    that goes to the prefix tokens. The query is the class token's row, or (no class token)
    the mean of the patch rows."""
    row = probs[:, 0, :] if has_cls else probs[:, n_prefix:, :].mean(dim=1)
    return row[:, n_prefix:].reshape(-1, *grid), row[:, :n_prefix].sum(-1)


def rollout_step(prev: torch.Tensor | None, probs: torch.Tensor) -> torch.Tensor:
    """One block of the attention rollout (Abnar and Zuidema, 2020): mean over heads, plus the
    identity of the residual connection, rows renormalised, multiplied onto the previous blocks'
    product. Prefix tokens stay in the product."""
    with torch.autocast(device_type=probs.device.type, enabled=False):
        a = probs.float().mean(dim=0)
        a = a + torch.eye(a.shape[0], device=a.device, dtype=a.dtype)
        a = a / a.sum(dim=-1, keepdim=True)
        return a if prev is None else a @ prev.to(a.device)     # blocks may be on two GPUs


def rollout_row(rollout: torch.Tensor, n_prefix: int, has_cls: bool) -> torch.Tensor:
    """The query's row of the rollout over all ``N`` tokens (sums to 1): the class token's, or
    the mean of the patch rows."""
    return rollout[0] if has_cls else rollout[n_prefix:].mean(dim=0)


def query_indices(h: int, w: int, queries: int) -> torch.Tensor:
    """Patch indices (in ``h × w``) of a ``queries × queries`` grid of queries spread evenly."""
    rows = torch.linspace(0, h - 1, min(queries, h)).round().long()
    cols = torch.linspace(0, w - 1, min(queries, w)).round().long()
    return (rows[:, None] * w + cols[None, :]).flatten()


def _pool_size(n: int, limit: int) -> int:
    """The largest divisor of ``n`` that does not exceed ``limit`` (``n`` itself if it fits), so
    every cell groups exactly ``n / size`` keys."""
    return next(d for d in range(min(n, limit), 0, -1) if n % d == 0)


def _pool_matrix(n: int, bins: int) -> torch.Tensor:
    m = torch.zeros(bins, n)
    m[torch.arange(n) * bins // n, torch.arange(n)] = 1.0
    return m


def aggregate_keys(rows: torch.Tensor, key_grid: int) -> torch.Tensor:
    """``(..., h, w)`` → ``(..., kh, kw)``, **summing** the mass of the keys in each cell (so the
    total mass is kept). ``kh`` is the largest divisor of ``h`` not above ``key_grid`` (likewise
    ``kw``): every cell groups exactly ``h/kh × w/kw`` keys, with no uneven stripes."""
    h, w = rows.shape[-2:]
    mh = _pool_matrix(h, _pool_size(h, key_grid)).to(rows)
    mw = _pool_matrix(w, _pool_size(w, key_grid)).to(rows)
    return torch.einsum("ah,...hw,bw->...ab", mh, rows, mw)


def attention_rows(probs: torch.Tensor, n_prefix: int, grid: tuple[int, int],
                   qidx: torch.Tensor, key_grid: int) -> torch.Tensor:
    """Where each query patch looks, per head: ``(H, G, kh, kw)`` over the patch keys."""
    rows = probs[:, n_prefix + qidx.to(probs.device), n_prefix:]
    return aggregate_keys(rows.reshape(*rows.shape[:2], *grid), key_grid)


# ── Sample capture (xray_<EEE>.npz) ───────────────────────────────────────────

def _f16(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float16)


class _SampleCapture:
    """Hooks of one x-ray forward: what every block writes and, in a standard ViT, what its
    attention does. ``result()`` assembles the arrays once the forward has run."""

    def __init__(self, core: nn.Module, blocks: list, n_imgs: int, cfg: dict):
        backbone = getattr(core, "backbone", core)
        self.blocks, self.n_imgs, self.cfg = blocks, n_imgs, cfg
        self.n_prefix = int(getattr(backbone, "num_prefix_tokens", 0) or 0)
        self.has_cls = getattr(backbone, "cls_token", None) is not None
        self.layout, self.patch_grid = _layout(core), _patch_grid(core)
        self.attns = [next((a for a in b.modules() if _is_vit_attention(a)), None)
                      for _, b in blocks]
        self.heads = {int(a.num_heads) for a in self.attns if a is not None}
        self.with_attn = all(a is not None for a in self.attns) and len(self.heads) == 1
        n = len(blocks)
        self.norm, self.change = [None] * n, [None] * n
        self.cls, self.prefix, self.rows = [None] * n, [None] * n, [None] * n
        self.roll: list = [None] * n_imgs
        self.qidx = self.grid = None

    def block_hook(self, _m, args, out, i):
        out = _first_tensor(out)
        self.norm[i], self.change[i] = token_maps(out, args[0] if args else None,
                                                  self.n_prefix, self.layout, self.patch_grid)
        if self.grid is None:                          # the first block's grid is the common one
            self.grid = tuple(self.norm[i].shape[-2:])

    def qkv_hook(self, _m, _inp, out, i):
        grid = self.grid or self.patch_grid
        if grid is None or out.shape[1] - self.n_prefix != grid[0] * grid[1]:
            raise ValueError("attention does not cover the patch grid")
        if self.qidx is None:
            self.qidx = query_indices(*grid, int(self.cfg["queries"]))
        cls_maps, prefix, rows = [], [], []
        for s in range(self.n_imgs):                   # one image at a time: H·N·N each
            probs = attention_probs(out[s], self.attns[i])
            maps, mass = query_maps(probs, self.n_prefix, self.has_cls, grid)
            cls_maps.append(maps)
            prefix.append(mass)
            self.roll[s] = rollout_step(self.roll[s], probs)
            if s < int(self.cfg["attention_rows"]):
                rows.append(attention_rows(probs, self.n_prefix, grid, self.qidx,
                                           int(self.cfg["key_grid"])))
        self.cls[i], self.prefix[i] = torch.stack(cls_maps), torch.stack(prefix)
        self.rows[i] = torch.stack(rows) if rows else None

    def register(self) -> list:
        handles = []
        for i, (_, block) in enumerate(self.blocks):
            handles.append(block.register_forward_hook(
                lambda m, a, o, i=i: self.block_hook(m, a, o, i)))
            if self.with_attn:
                handles.append(self.attns[i].qkv.register_forward_hook(
                    lambda m, a, o, i=i: self.qkv_hook(m, a, o, i)))
        return handles

    def result(self, positions) -> dict:
        if any(m is None for m in self.norm):
            raise RuntimeError("some blocks did not run in the x-ray forward")
        grid = self.grid
        out = {"positions": np.asarray(positions, dtype=np.int64),
               "blocks": np.array([n for n, _ in self.blocks], dtype=str),
               "grid": np.array(grid, dtype=np.int64),
               "token_norm": _f16(torch.stack([to_grid(m, grid).cpu() for m in self.norm], dim=1)),
               "token_change": _f16(torch.stack([to_grid(m, grid).cpu() for m in self.change], dim=1))}
        if self.with_attn:
            out.update(self._attention_arrays(grid))
        return out

    def _attention_arrays(self, grid) -> dict:
        out = {"attn_cls": _f16(torch.stack([c.cpu() for c in self.cls], dim=1)),
               "attn_query": np.array("cls" if self.has_cls else "mean"),
               "attn_prefix": _f16(torch.stack([p.cpu() for p in self.prefix], dim=1)),
               "rollout": _f16(torch.stack([
                   rollout_row(r, self.n_prefix, self.has_cls)[self.n_prefix:].reshape(*grid)
                   for r in self.roll])),
               "query_index": self.qidx.numpy().astype(np.int64),
               "heads": np.array(next(iter(self.heads)), dtype=np.int64)}
        if int(self.cfg["attention_rows"]) > 0:
            out["attn_rows"] = _f16(torch.stack([r.cpu() for r in self.rows], dim=1))
        return out


def capture_sample(model: nn.Module, core: nn.Module, images: torch.Tensor,
                   positions: np.ndarray, cfg: dict, autocast=None) -> dict | None:
    """The arrays of ``xray_<EEE>.npz`` for ``images`` (the panel's first ``S``), or ``None`` if
    the model has no blocks. ``model`` is the callable to run (DDP unwrapped), ``core`` the
    classifier whose blocks are hooked; the caller has put the model in eval mode. Attention is
    computed one image at a time (``N × N`` per head) so memory stays bounded."""
    blocks = block_modules(core)
    if not blocks:
        return None
    capture = _SampleCapture(core, blocks, int(images.shape[0]), cfg)
    handles = capture.register()
    try:
        with whole_batch(model), torch.no_grad(), \
                (autocast() if autocast is not None else contextlib.nullcontext()):
            model(images)
    finally:
        for h in handles:
            h.remove()
    return capture.result(positions)


# ── Step capture (step_<EEE>.npz) ─────────────────────────────────────────────

def activation_stats(x: torch.Tensor, bins: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(stats, hist)`` of an activation, all on its device and without a sync: ``stats`` is
    mean, std, RMS, min, max and the fraction with ``|x| < 1e-6``; ``hist`` the ``bins`` counts
    in ``[min, max]``. Same binning as ``torch.histc`` (which needs min and max as Python
    floats, i.e. a sync inside the measured step)."""
    x = x.detach().float().flatten(start_dim=0)
    mn, mx, mean = x.amin(), x.amax(), x.mean()
    # Population std written out (``std(unbiased=False)``/``std(correction=0)`` trip Sonar's stubs).
    std = (x - mean).pow(2).mean().sqrt()
    stats = torch.stack([mean, std, x.pow(2).mean().sqrt(), mn, mx,
                         (x.abs() < 1e-6).float().mean()])
    idx = torch.nan_to_num((x - mn) / (mx - mn).clamp_min(1e-30) * bins)
    return stats, torch.bincount(idx.clamp(0, bins - 1).long(), minlength=bins).int()


def units_off(x: torch.Tensor, channels_last: bool) -> torch.Tensor:
    """Fraction of channels whose output never exceeds 0 over all tokens of ``x``."""
    ch = -1 if x.dim() < 4 or channels_last else 1
    peak = x.detach().movedim(ch, -1).reshape(-1, x.shape[ch]).amax(dim=0)
    return (peak <= 0).float().mean()


class _Clock:
    """Marks of time that never sync: CUDA events on the GPU (the device of the tensor, so each
    part of a model-parallel model is timed on its own device) and ``perf_counter`` on CPU."""

    def __init__(self, cuda: bool, warn=None):
        self.cuda = cuda
        self.name = "cuda_event" if cuda else "cpu_wall"
        self._warn = warn                  # called (with a message) when a pair is unreadable

    def mark(self, device=None):
        if not self.cuda:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(device))
        return event

    def ms(self, a, b) -> float:
        if not self.cuda:
            return (b - a) * 1e3
        try:
            return float(a.elapsed_time(b))
        except Exception as exc:  # noqa: BLE001 — e.g. events of different devices
            if self._warn is not None:
                self._warn(f"x-ray: a time could not be read ({exc!r}); stored as NaN")
            return float("nan")


def _rms(tensors: list[torch.Tensor]) -> float:
    n = sum(t.numel() for t in tensors)
    if not n:
        return float("nan")
    return math.sqrt(float(sum(t.detach().float().pow(2).sum() for t in tensors)) / n)


class StepXRay(TrainingListener):
    """One training step per inspected epoch, module by module (``step_<EEE>.npz``).

    Hooks on every leaf module and on every block stay registered for the whole run but return
    at once unless the step is armed. On the armed batch they keep small reductions on the
    device; the copy to the CPU, the AMP loss-scale correction and the file are done in the batch
    hook, which the Trainer calls after the optimizer step and before the next ``zero_grad``, so
    ``.grad`` is still there to read. The time of the statistics computed inside a block is
    subtracted from that block's time (it is the cost of observing, not of the block)."""

    def __init__(self, trainer, directory: str | Path, cfg: dict, every: int = 1,
                 avoid_every: int | None = None):
        self._trainer = trainer
        self._dir = Path(directory)
        self._cfg = cfg
        self._every = max(1, int(every))
        self._avoid = int(avoid_every) if avoid_every else None   # ArchitectureMonitor log_every
        self._bins = max(2, int(cfg["histogram_bins"]))
        self._handles: list = []
        self._leaves: dict[str, nn.Module] = {}
        self._block_of: dict[str, int] = {}
        self._blocks: list[tuple[str, nn.Module]] = []
        self._clock = _Clock(False)
        self._channels_last = self._default_last = False
        self._active = False               # this epoch is inspected
        self._armed = False                # the next training batch is the captured one
        self._capturing = False            # inside the captured forward
        self._open = False                 # from the captured forward until it is written
        self._pending = False
        self._armed_scale = 1.0
        self._warned_time = False
        self._disabled = False
        self._warned = False
        self._epoch = 0
        self._reset()
        # epoch → (file, seconds, silent channels per activation module)
        self.results: dict[int, tuple[Path, float, list[dict]]] = {}

    def _reset(self) -> None:
        self._rec: dict[str, dict] = {}
        self._starts: dict[str, object] = {}
        self._bstart: dict[int, object] = {}
        self._bseen: set[int] = set()
        self._bfwd: dict[int, tuple] = {}
        self._bbwd: dict[int, list] = {}
        self._overhead: list[tuple[str, int, object, object]] = []   # (phase, block, a, b)
        self._t0 = None
        self._t_end = None

    # ── hooks ────────────────────────────────────────────────────────────────

    def _guarded(self, fn):
        def safe(*args):
            if self._disabled:
                return None
            try:
                return fn(*args)
            except Exception as exc:  # noqa: BLE001 — never stop the training
                self._disabled, self._capturing, self._armed = True, False, False
                self._warn_once(f"x-ray of the step disabled ({exc!r})")
                return None
        return safe

    def _register(self) -> None:
        core = core_classifier(self._trainer.model)
        first = next(core.parameters(), None)
        self._clock = _Clock(first is not None and first.device.type == "cuda", self._warn_time)
        self._default_last = self._channels_last = _family(core, {}) == "swin"
        self._blocks = block_modules(core)
        outer = self._trainer.model
        self._handles.append(outer.register_forward_pre_hook(self._guarded(self._start)))
        self._handles.append(outer.register_forward_hook(self._guarded(self._stop)))
        optimizer = getattr(self._trainer, "optimizer", None)
        if hasattr(optimizer, "register_step_post_hook"):
            self._handles.append(optimizer.register_step_post_hook(self._guarded(self._stepped)))
        for i, (name, block) in enumerate(self._blocks):
            self._handles.append(block.register_forward_pre_hook(
                self._guarded(lambda m, a, i=i: self._block_pre(i, a))))
            self._handles.append(block.register_forward_hook(
                self._guarded(lambda m, a, o, i=i: self._block_post(i, o))))
        for name, module in core.named_modules():
            if next(module.children(), None) is not None or isinstance(module, nn.Identity):
                continue
            self._leaves[name] = module
            self._block_of[name] = next((i for i, (b, _) in enumerate(self._blocks)
                                        if name.startswith(b + ".")), -1)
            self._handles.append(module.register_forward_pre_hook(
                self._guarded(lambda m, a, n=name: self._leaf_pre(n, a))))
            self._handles.append(module.register_forward_hook(
                self._guarded(lambda m, a, o, n=name: self._leaf_post(n, m, a, o))))

    def _device(self, args):
        x = _first_tensor(args)
        return x.device if x is not None else None

    def _start(self, module, args):
        if not (self._armed and module.training):
            return
        self._reset()
        self._channels_last = self._default_last
        self._capturing = self._open = True
        self._t0 = self._clock.mark(self._device(args))

    def _stop(self, _module, _args, _output):
        if self._capturing:
            self._capturing = self._armed = False
            self._pending = True

    def _stepped(self, *_args):
        # Optimizer.step() ran (also under GradScaler.step): the end of the step.
        if self._open and self._t_end is None and not self._capturing:
            self._t_end = self._clock.mark()

    @staticmethod
    def _slice(t: torch.Tensor) -> torch.Tensor:
        return t[:_STEP_SAMPLES]

    def _leaf_pre(self, name, args):
        # Only the first call of a module in the forward is measured (a pipelined model calls
        # every module once per micro-batch: the first micro-batch stands for the step).
        if self._capturing and name not in self._rec:
            self._starts[name] = self._clock.mark(self._device(args))

    def _leaf_post(self, name, module, args, output):
        if not self._capturing:
            return
        if name in self._rec:                          # not the first call: already measured
            return
        out = _first_tensor(output)
        dev = out.device if out is not None else None
        end = self._clock.mark(dev)                    # before the statistics (not timed)
        rec = self._rec[name] = {"fwd": [(self._starts.pop(name, end), end)], "act": None,
                                 "hist": None, "off": None, "vectors": 0, "grad2": None}
        block = self._block_of[name]
        self._track_layout(module)
        if out is not None and out.dim() > 0 and out.numel():
            s = self._slice(out.detach())
            rec["act"], rec["hist"] = activation_stats(s, self._bins)
            if type(module).__name__ in _ACTIVATIONS and s.dim() >= 2:
                rec["off"] = units_off(s, self._channels_last)
                rec["vectors"] = s.numel() // s.shape[-1 if s.dim() < 4 or self._channels_last else 1]
            if out.requires_grad:
                def grad_hook(g, rec=rec, dev=dev):
                    a = self._clock.mark(dev)
                    rec["grad2"] = self._slice(g.detach()).float().pow(2).mean()
                    self._overhead.append(("b", block, a, self._clock.mark(dev)))
                out.register_hook(self._guarded(grad_hook))
        self._overhead.append(("f", block, end, self._clock.mark(dev)))

    def _track_layout(self, module) -> None:
        """Where the channels of 4-D activations are, as the last leaf that knows says: a Linear
        or LayerNorm works on the last axis (Swin, ConvNeXt's MLP), a convolution or batch/group
        norm on axis 1. An activation takes the layout of the module before it."""
        if isinstance(module, nn.LayerNorm):
            self._channels_last = not type(module).__name__.endswith("2d")   # LayerNorm2d: NCHW
        elif hasattr(module, "out_features"):
            self._channels_last = True
        elif hasattr(module, "out_channels") or hasattr(module, "num_features") \
                or isinstance(module, nn.GroupNorm):
            self._channels_last = False

    def _block_pre(self, i, args):
        if not self._capturing or i in self._bseen:     # first call only (see _leaf_pre)
            return
        self._bseen.add(i)
        x = _first_tensor(args)
        self._bstart[i] = self._clock.mark(self._device(args))
        if x is not None and x.requires_grad:
            dev = x.device            # not ``x`` itself: a hook of ``x`` that holds ``x`` is a cycle
                                      # through autograd's C++ side and never freed (222 MB per epoch)
            def grad_in(_g):
                self._bbwd.setdefault(i, [None, None])[1] = self._clock.mark(dev)
            x.register_hook(self._guarded(grad_in))

    def _block_post(self, i, output):
        if not self._capturing:
            return
        start = self._bstart.pop(i, None)
        if start is None:                               # a later call of the block
            return
        out = _first_tensor(output)
        dev = out.device if out is not None else None
        self._bfwd[i] = (start, self._clock.mark(dev))
        if out is not None and out.requires_grad:
            def grad_out(_g):
                self._bbwd.setdefault(i, [None, None])[0] = self._clock.mark(dev)
            out.register_hook(self._guarded(grad_out))

    def _remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # ── TrainingListener ─────────────────────────────────────────────────────

    def on_fit_start(self, epochs):
        try:
            self._register()
        except Exception as exc:  # noqa: BLE001
            self._remove()
            self._disabled = True
            self._warn_once(f"x-ray of the step disabled ({exc!r})")

    def _leaf_columns(self, names: list, scale: float):
        """Per leaf module: ``act``, ``act_hist`` and the scalar columns, read back to the CPU."""
        nan = float("nan")
        act = np.full((len(names), 6), nan, dtype=np.float32)
        hist = np.zeros((len(names), self._bins), dtype=np.int32)
        cols = {k: np.full(len(names), nan, dtype=np.float32)
                for k in ("units_off", "grad_rms", "w_rms", "wgrad_rms", "fwd_ms")}
        for j, name in enumerate(names):
            rec, params = self._rec[name], list(self._leaves[name].parameters(recurse=False))
            if rec["act"] is not None:
                act[j], hist[j] = rec["act"].float().cpu().numpy(), rec["hist"].cpu().numpy()
            if rec["off"] is not None:
                cols["units_off"][j] = float(rec["off"])
            if rec["grad2"] is not None:
                cols["grad_rms"][j] = math.sqrt(float(rec["grad2"])) / scale
            cols["w_rms"][j] = _rms(params)
            cols["wgrad_rms"][j] = _rms([p.grad for p in params if p.grad is not None])
            cols["fwd_ms"][j] = sum(self._clock.ms(a, b) for a, b in rec["fwd"])
        return act, hist, cols

    def _block_times(self):
        """``(block_fwd_ms, block_bwd_ms, overhead_ms)``: each block's time without the cost of
        the statistics computed inside it (NaN where it could not be measured), and the total
        cost of those statistics, also outside the blocks (NaN-safe sum)."""
        n_blocks = len(self._blocks)
        fwd = np.full(n_blocks, float("nan"), np.float32)
        bwd = fwd.copy()
        spent = {"f": np.zeros(n_blocks), "b": np.zeros(n_blocks)}
        total = 0.0
        for phase, block, a, b in self._overhead:
            ms = self._clock.ms(a, b)
            total += 0.0 if math.isnan(ms) else ms
            if block >= 0:
                spent[phase][block] += ms
        for i in range(n_blocks):
            if i in self._bfwd and self._bfwd[i][0] is not None:
                fwd[i] = max(0.0, self._clock.ms(*self._bfwd[i]) - spent["f"][i])
            span = self._bbwd.get(i)
            if span is not None and None not in span:
                bwd[i] = max(0.0, self._clock.ms(*span) - spent["b"][i])
        return fwd, bwd, total

    def _architecture_batch(self, batch: int, n_batches: int) -> bool:
        """Is ``batch`` one the ArchitectureMonitor captures (the first of the epoch and the one
        after every ``log_every``-th)? Its SVDs and syncs would inflate this step's times."""
        if self._avoid is None:
            return False
        return batch == 1 or ((batch - 1) % self._avoid == 0 and batch - 1 < n_batches)

    def _target(self, n_batches: int) -> int | None:
        """The captured batch: ``step_batch``, moved to the next one that closes an
        accumulation group (the only one that runs the optimizer), kept inside the epoch and
        not captured by the architecture monitor. ``None`` if the epoch has no such batch."""
        k = max(1, int(getattr(self._trainer, "grad_accum_steps", 1) or 1))
        first = -(-max(1, int(self._cfg["step_batch"])) // k) * k
        b = min(first, n_batches)
        while self._architecture_batch(b, n_batches):
            if b >= n_batches:                           # the last group closes at the end
                return None
            b = min(b + k, n_batches)
        return b

    def _arm(self) -> None:
        # The loss scale is read here, outside the measured step (GradScaler only changes it in
        # update(), after the previous step): it is the one the armed backward will use.
        scaler = getattr(self._trainer, "_scaler", None)
        try:
            scale = float(scaler.get_scale()) if scaler is not None and scaler.is_enabled() else 1.0
        except Exception:  # noqa: BLE001
            scale = 1.0
        self._armed_scale = scale if scale > 0 else 1.0
        self._armed = True

    def on_epoch_start(self, epoch, epochs):
        self._epoch = epoch
        self._active = (bool(self._handles) and not self._disabled
                        and (epoch % self._every == 0 or epoch == epochs))
        if self._active and self._target(10**9) == 1:   # batch 1: nothing to count before it
            self._arm()

    def on_batch(self, epoch: int, batch_idx: int, n_batches: int, metrics: dict) -> None:
        if self._disabled:
            self._remove()
            self._pending = self._open = False
            return
        epoch = self._epoch or epoch      # the loop's epoch is absolute (--resume), ours the notified
        if self._pending:
            self._pending = False
            t0 = time.time()
            try:
                path, off = self._write(epoch, batch_idx)
                self.results[epoch] = (path, time.time() - t0, off)
            except Exception as exc:  # noqa: BLE001
                self._disabled = True
                self._warn_once(f"x-ray of the step failed ({exc!r})")
            self._open = False
            self._reset()
        elif self._active and not self._armed and batch_idx < n_batches:
            target = self._target(n_batches)
            if target is not None and target > 1 and batch_idx + 1 == target:
                self._arm()

    def on_fit_end(self, best, epochs_run, early_stopped):
        self._remove()

    def on_fit_error(self, error, epochs_run, best):
        self._remove()

    # ── file ─────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _write(self, epoch: int, batch: int) -> tuple[Path, list[dict]]:
        """Write the file; return it with the share of silent channels of each activation module
        and the token vectors it was judged on."""
        self._sync()
        t_end = self._t_end if self._t_end is not None else self._clock.mark()
        # Unscale only when that backward really went through the Trainer's GradScaler.
        scaled = getattr(self._trainer, "last_backward_scaled", False)
        scale = self._armed_scale if scaled else 1.0
        names = list(self._rec)
        act, hist, cols = self._leaf_columns(names, scale)
        fwd, bwd, overhead = self._block_times()
        arrays = {"modules": np.array(names, dtype=str),
                  "kinds": np.array([type(self._leaves[n]).__name__ for n in names], dtype=str),
                  "block": np.array([self._block_of[n] for n in names], dtype=np.int64),
                  "blocks": np.array([n for n, _ in self._blocks], dtype=str),
                  "act": act, "act_hist": hist, **cols,
                  "block_fwd_ms": fwd, "block_bwd_ms": bwd,
                  "step_ms": np.array(self._clock.ms(self._t0, t_end), dtype=np.float32),
                  "overhead_ms": np.array(overhead, dtype=np.float32),
                  "timer": np.array(self._clock.name), "epoch": np.array(epoch, dtype=np.int64),
                  "batch": np.array(batch, dtype=np.int64)}
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._dir / f"step_{epoch:03d}.npz"
        np.savez_compressed(path, **arrays)
        off = [{"id": n, "units_off": round(float(v), 4), "vectors": self._rec[n]["vectors"]}
               for n, v in zip(names, cols["units_off"]) if np.isfinite(v)]
        return path, off

    def _warn_time(self, message: str) -> None:
        if not self._warned_time:
            self._warned_time = True
            warnings.warn(message, RuntimeWarning, stacklevel=3)

    def _sync(self) -> None:
        """Wait for the GPUs once, outside the measured step, before reading the events."""
        if self._clock.cuda:
            for device in range(torch.cuda.device_count()):
                torch.cuda.synchronize(device)

    def _warn_once(self, message: str) -> None:
        if not self._warned:
            self._warned = True
            warnings.warn(message, RuntimeWarning, stacklevel=3)
