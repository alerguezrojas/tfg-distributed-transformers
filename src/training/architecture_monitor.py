"""Architecture monitor — what each part of the model does while it trains.

Feeds the live architecture diagram of the web (Inspector → "Architecture"). Two events
(docs/inspeccion.md):

* ``architecture`` — once, after the first captured batch: the model as a chain of nodes
  (the same layer groups as the ``layers`` events: ``backbone.blocks.3``…) with their kind
  (embed, block, stage, norm, head, token), class, parameters, output shape and their *parts*
  (a ViT block's ``attn`` and ``mlp``, a Swin stage's ``downsample`` and blocks, a ResNet
  block's convolutions), and ``spec``: the formal description of the network (patch size, depth,
  heads, channels per stage, kernels… read from the modules, shapes from the first batch;
  ``src/models/arch_spec.py``) that the web draws as the figure of the original paper.
* ``activations`` — every ``log_every`` batches, for one training batch: per node and part
  the RMS of the output, the RMS of the gradient that reaches it in the backward pass, and
  for blocks whose input and output have the same shape, the relative update
  ``‖out − in‖ / ‖in‖`` (how much the block changes the representation). For the ViT family
  (timm ``Attention``) and Swin (``WindowAttention``) also the entropy of each head's
  attention, normalised to [0, 1]. In those same residual nodes, the effective rank of the
  output representation (``eff_rank``, and its fraction of ``min(tokens, channels)``,
  ``eff_rank_frac``): a collapse towards rank 1 is the "rank collapse" of Dong et al. (2021).

How it measures, and why it does not change the training:

* Forward hooks stay registered for the whole run but return at once unless the batch is
  *armed*; the armed batch is the first of each epoch and the one after every ``layers``
  sample. They only read tensors (``detach``), and use no random numbers.
* On the armed batch the hooks keep small reductions (first ``_SAMPLES`` images) on the
  device and, for the activation gradients, register tensor hooks that fire during that
  batch's backward. The only exception is the effective rank, a small SVD per block or stage
  that is read back with ``float`` in the forward hook (one GPU sync per block on the armed
  batch, which only slows that batch); the rest of the copy, the loss-scale correction (AMP)
  and the attention entropies are done in the batch hook, outside the measured step.
* timm's ``Attention`` uses fused attention (the matrix is never built), so the entropy is
  recomputed from the ``qkv`` projection of one image and a fixed, evenly spaced subset of
  queries (``_QUERIES``), with the module's own ``q_norm``/``k_norm`` and ``scale``. Swin's
  window attention builds its softmax (with the relative position bias and the shift mask):
  its output is read as is, for the first ``_WINDOWS`` windows.
* Only rank 0 (it hangs from the event sink). Errors are warned once and never stop a run.
"""
from __future__ import annotations

import math
import re
import warnings

import torch
import torch.nn as nn

from src.training.events import TrainingListener
from src.training.monitor import core_classifier, layer_group

_SAMPLES = 2          # images of the armed batch the statistics are taken on
_QUERIES = 64         # query tokens per head for the attention entropy (ViT)
_WINDOWS = 16         # windows of the first image for the attention entropy (Swin)
_RANK_TOKENS = 1024   # tokens kept for the effective rank (evenly spaced subset above that)
_MAX_PARTS = 64       # parts listed per node (a stage keeps all its blocks; the web draws 12)
_NORM_TYPES = (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
_CONTAINERS = (nn.Sequential, nn.ModuleList)
_INDEXED = re.compile(r"\.\d+$")


# ── Description (pure: module tree only, no forward) ──────────────────────────

def _n_params(module_or_param) -> int:
    if isinstance(module_or_param, nn.Parameter):
        return module_or_param.numel()
    return sum(p.numel() for p in module_or_param.parameters())


def _is_norm(module: nn.Module) -> bool:
    return isinstance(module, _NORM_TYPES) or type(module).__name__.endswith(("Norm", "Norm2d"))


def node_parts(module: nn.Module) -> list[tuple[str, nn.Module]]:
    """The parts of a node worth drawing: children with parameters that are not
    normalisation layers, with containers (Sequential/ModuleList) opened one level
    (``blocks`` → ``blocks.0``, ``blocks.1``…). At most ``_MAX_PARTS``."""
    parts: list[tuple[str, nn.Module]] = []
    for name, child in module.named_children():
        if isinstance(child, _CONTAINERS):
            parts += [(f"{name}.{i}", c) for i, c in child.named_children() if _n_params(c)]
        elif _n_params(child) and not _is_norm(child):
            parts.append((name, child))
    return parts[:_MAX_PARTS]


def _is_repeated(name: str) -> bool:
    """An indexed group of the body (``blocks.3``, ``layers.0``, ``layer2.1``), not the
    stem (``stem.0``) or the classifier (``head.1``)."""
    last = name.split(".")[-2] if "." in name else ""
    return bool(_INDEXED.search(name)) and not name.startswith("head") and last != "stem"


def classify(names: list[str], core: nn.Module) -> dict[str, str]:
    """Kind of every node: ``token`` (a bare parameter: cls token, position embedding),
    ``embed`` (before the first repeated block), ``block`` / ``stage`` (repeated, indexed
    groups; a stage holds blocks), ``norm`` and ``head`` (after the last repeated group)."""
    indexed = [i for i, n in enumerate(names) if _is_repeated(n)]
    first, last = (indexed[0], indexed[-1]) if indexed else (len(names), -1)
    kinds = {}
    for i, name in enumerate(names):
        try:
            module = core.get_submodule(name)
        except AttributeError:
            kinds[name] = "token"
            continue
        if not isinstance(module, nn.Module):
            kinds[name] = "token"
        elif first <= i <= last and _is_repeated(name):
            # A stage holds a sequence of blocks (Swin, ConvNeXt); a ResNet block's
            # `downsample` Sequential (conv + norm) does not make it one.
            blocks = getattr(module, "blocks", None)
            kinds[name] = "stage" if ("stage" in type(module).__name__.lower() or (
                isinstance(blocks, _CONTAINERS) and len(blocks) > 1)) else "block"
        elif i < first:
            kinds[name] = "embed"
        elif _is_norm(module):
            kinds[name] = "norm"
        else:
            kinds[name] = "head"
    return kinds


def _family(core: nn.Module, kinds: dict[str, str]) -> str:
    classes = {type(m).__name__ for m in core.modules()}
    if any("Swin" in c for c in classes):
        return "swin"
    if "Attention" in classes:
        return "vit"
    if any(k in ("block", "stage") for k in kinds.values()):
        return "cnn"
    return "other"


def _group_names(core: nn.Module, frozen: bool = False) -> list[str]:
    """Layer groups of the trainable parameters (with ``frozen``, of all of them), in model order."""
    names: list[str] = []
    for pname, p in core.named_parameters():
        g = layer_group(pname)
        if (frozen or p.requires_grad) and g not in names:
            names.append(g)
    return names


def _token_node(core: nn.Module, name: str) -> dict:
    """A bare parameter (class token, position embedding) as a node."""
    obj = dict(core.named_parameters()).get(name + ".weight") or _param(core, name)
    return {"id": name, "kind": "token", "cls": "Parameter",
            "params": _n_params(obj) if obj is not None else 0, "parts": []}


def _module_node(module: nn.Module, name: str, kind: str, shapes: dict) -> dict:
    node = {"id": name, "kind": kind, "cls": type(module).__name__,
            "params": _n_params(module), "shape": shapes.get(name),
            "parts": [{"id": f"{name}.{pn}", "label": pn, "cls": type(pm).__name__,
                       "params": _n_params(pm), "shape": shapes.get(f"{name}.{pn}")}
                      for pn, pm in node_parts(module)]}
    attn = next((m for m in module.modules() if _is_vit_attention(m)), None)
    if attn is not None:
        node["heads"] = int(attn.num_heads)
    return node


def _formal_spec(core: nn.Module, body: dict, shapes: dict) -> dict | None:
    """The formal specification, or None (with a warning) if it cannot be built: the event must
    never be lost over the figure."""
    try:
        from src.models.arch_spec import arch_spec
        return arch_spec(core, body["img_size"], shapes=shapes, in_chans=body["in_chans"])
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"architecture spec skipped ({exc!r})", RuntimeWarning, stacklevel=3)
        return None


def describe(model: nn.Module, shapes: dict[str, list[int]] | None = None,
             spec: bool = False, frozen: bool = False) -> dict:
    """The ``architecture`` event body for ``model`` (DDP/pipeline wrappers unwrapped). With
    ``spec`` it adds the formal specification (``src/models/arch_spec.py``) built from the module
    configuration and the already measured ``shapes``: no forward pass is run. If building it
    fails the body goes without it (the web falls back to the table of nodes). ``frozen`` also lists
    the groups that are not trained."""
    core = core_classifier(model)
    names = _group_names(core, frozen)
    kinds = classify(names, core)
    shapes = shapes or {}
    nodes = []
    for name in names:
        try:
            module = core.get_submodule(name)
        except AttributeError:
            module = None
        if isinstance(module, nn.Module):
            nodes.append(_module_node(module, name, kinds[name], shapes))
        else:
            nodes.append(_token_node(core, name))
    body = {"family": _family(core, kinds), "model": getattr(core, "model_name", None),
            "img_size": getattr(core, "img_size", None),
            "in_chans": getattr(core, "in_chans", None), "nodes": nodes}
    formal = _formal_spec(core, body, shapes) if spec else None
    if formal is not None:
        body["spec"] = formal
    return body


def _param(core: nn.Module, name: str):
    try:
        return core.get_parameter(name)
    except AttributeError:
        return None


def _is_vit_attention(m: nn.Module) -> bool:
    """timm's ViT-family attention (``vision_transformer.Attention`` and look-alikes):
    a ``qkv`` Linear of width 3·C over ``(B, N, C)`` tokens and the plain scaled dot-product
    softmax. Other classes also called ``Attention`` (EfficientFormer, TinyViT) have other
    ``qkv`` widths or add learned attention biases: the recomputed entropy would be wrong,
    so they are left out."""
    qkv = getattr(m, "qkv", None)
    heads = getattr(m, "num_heads", None)
    return (type(m).__name__ == "Attention" and isinstance(qkv, nn.Linear)
            and isinstance(heads, int) and heads > 0 and hasattr(m, "scale")
            and qkv.out_features == 3 * qkv.in_features
            and qkv.out_features % (3 * heads) == 0
            and not hasattr(m, "attention_biases"))


# ── Attention entropy (pure torch) ────────────────────────────────────────────

def query_subset(n_tokens: int, k: int = _QUERIES) -> torch.Tensor:
    """``k`` evenly spaced token indices (the first, a class token, always included)."""
    if n_tokens <= k:
        return torch.arange(n_tokens)
    return torch.linspace(0, n_tokens - 1, k).round().long().unique()


def attention_entropy(q: torch.Tensor, k: torch.Tensor, scale: float) -> list[float]:
    """Mean entropy per head of ``softmax(q·kᵀ·scale)``, divided by ``log N`` (1 = uniform
    attention over the N keys, 0 = each query looks at one token). ``q``: (H, Q, D), ``k``:
    (H, N, D)."""
    n = k.shape[-2]
    if n < 2:
        return [0.0] * q.shape[0]
    logits = (q.float() @ k.float().transpose(-1, -2)) * scale
    logp = torch.log_softmax(logits, dim=-1)
    ent = -(logp.exp() * logp).sum(-1).mean(-1) / math.log(n)
    return [float(v) for v in ent.cpu()]


def probs_entropy(p: torch.Tensor) -> list[float]:
    """Mean entropy per head of attention probabilities ``(W, H, Q, N)`` already normalised
    (Swin's window softmax), divided by ``log N``."""
    n = p.shape[-1]
    if n < 2:
        return [0.0] * p.shape[1]
    p = p.float()
    ent = -(p * p.clamp_min(1e-30).log()).sum(-1).mean(dim=(0, 2)) / math.log(n)
    return [float(v) for v in ent.cpu()]


def effective_rank(x: torch.Tensor, center: bool = True) -> tuple[float, int]:
    """Effective rank (Roy & Vetterli, 2007) of a ``(tokens, channels)`` matrix and its
    ``min(tokens, channels)``: ``exp(H(p))`` with ``p_i = s_i / Σ s`` the normalised singular
    values. 1 = every token on one direction (rank collapse); ``min`` = fully spread. The
    channel mean is removed first (``center``) so a constant offset does not count as rank;
    float32, tokens subsampled above ``_RANK_TOKENS``. A matrix of zeros has rank 0."""
    x = x.detach().float()
    if x.shape[0] > _RANK_TOKENS:
        x = x[query_subset(x.shape[0], _RANK_TOKENS).to(x.device)]
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    total = s.sum()
    p = s / total.clamp_min(1e-30)
    ent = -(p * p.clamp_min(1e-30).log()).sum()
    return float(ent.exp()) if float(total) > 1e-20 else 0.0, min(x.shape)


def _is_window_attention(m: nn.Module) -> bool:
    """timm's Swin / Swin V2 window attention, whose softmax is a module (by default timm
    does not fuse it: ``TIMM_FUSED_ATTN=2`` would, and then this hook sees nothing)."""
    return (type(m).__name__ == "WindowAttention" and isinstance(getattr(m, "softmax", None),
                                                                 nn.Softmax))


# ── Monitor ───────────────────────────────────────────────────────────────────

def _first_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)):
        return next((t for t in x if isinstance(t, torch.Tensor)), None)
    return None


class ArchitectureMonitor(TrainingListener):
    """Emits ``architecture`` once and ``activations`` every ``log_every`` batches."""

    def __init__(self, trainer, sink, log_every: int = 50, attention: bool = True):
        self._trainer = trainer
        self._sink = sink
        self._log_every = max(1, int(log_every))
        self._attention = attention
        self._handles: list = []
        self._ids: list[str] = []          # node and part ids, in model order
        self._armed = False
        self._capturing = False
        self._pending = False
        self._batch_size = 0
        self._armed_scale: float = 1.0    # AMP loss scale of the next (armed) backward
        self._disabled = False            # a hook failed: stop capturing, remove the hooks
        self._stats: dict[str, dict] = {}
        self._qk: dict[str, tuple] = {}
        self._probs: dict[str, torch.Tensor] = {}
        self._shapes: dict[str, list[int]] = {}
        self._described = False
        self._channels_last = False       # Swin stages output NHWC; CNN blocks NCHW
        self._epoch = 0
        self._warned = False

    # ── hooks ────────────────────────────────────────────────────────────────

    def _guarded(self, fn):
        """A hook that can never stop the training: any error disables the monitor (warned
        once; the hooks are removed at the next batch hook, outside the forward)."""
        def safe(*args):
            if self._disabled:
                return None
            try:
                return fn(*args)
            except Exception as exc:  # noqa: BLE001
                self._disabled, self._capturing, self._armed = True, False, False
                self._warn_once(f"architecture monitor disabled ({exc!r})")
                return None
        return safe

    def _register(self) -> None:
        core = core_classifier(self._trainer.model)
        self._channels_last = _family(core, {}) == "swin"
        # Start/stop on the OUTER model (DDP, ModelParallelViT, pipeline): a model-parallel
        # forward never calls the wrapped classifier's own forward.
        outer = self._trainer.model
        self._handles.append(outer.register_forward_pre_hook(self._guarded(self._start)))
        self._handles.append(outer.register_forward_hook(self._guarded(self._stop)))
        for node in describe(self._trainer.model)["nodes"]:
            if node["kind"] == "token":
                continue
            module = core.get_submodule(node["id"])
            self._hook(node["id"], module, residual=node["kind"] in ("block", "stage"))
            for part in node["parts"]:
                self._hook(part["id"], core.get_submodule(part["id"]), residual=False)
            if self._attention:
                self._attention_hooks(node, module)

    def _attention_hooks(self, node: dict, module: nn.Module) -> None:
        """ViT family: one attention per block, recomputed from ``qkv`` (fused attention).
        Swin: the softmax output of every window attention, keyed by the block (part)
        that holds it, since a Swin node is a stage of several blocks."""
        parts = [p["id"] for p in node["parts"]]
        for sub_name, sub in module.named_modules():
            full = f"{node['id']}.{sub_name}" if sub_name else node["id"]
            if _is_vit_attention(sub):
                self._handles.append(sub.qkv.register_forward_hook(
                    self._guarded(self._qkv_hook(node["id"], sub))))
                return                              # one attention per node (a ViT block)
            if _is_window_attention(sub):
                key = next((p for p in parts if full.startswith(p + ".")), node["id"])
                self._handles.append(sub.softmax.register_forward_hook(
                    self._guarded(self._softmax_hook(key))))

    def _hook(self, key: str, module: nn.Module, residual: bool) -> None:
        self._ids.append(key)

        def hook(_m, inputs, output):
            if not self._capturing:
                return
            out = _first_tensor(output)
            if out is None or out.dim() == 0:
                return
            s = self._slice(out.detach())
            row = {"act2": s.float().pow(2).mean()}
            self._shapes.setdefault(key, list(out.shape[1:]))
            inp = _first_tensor(inputs)
            # Only blocks and stages: a norm or a stem layer also keeps the shape, but
            # ‖out − in‖/‖in‖ is a residual update only where there is a residual.
            if residual and inp is not None and inp.shape == out.shape:
                d = self._slice(inp.detach()).float()
                row["upd2"] = (s.float() - d).pow(2).sum()
                row["in2"] = d.pow(2).sum()
            if residual:
                rep = self._tokens(out[0].detach())
                if rep is not None:
                    row["eff_rank"], row["rank_dim"] = effective_rank(rep)
            if out.requires_grad:
                def grad_hook(g, row=row):
                    row["grad2"] = self._slice(g.detach()).float().pow(2).mean()
                out.register_hook(self._guarded(grad_hook))
            self._stats[key] = row

        self._handles.append(module.register_forward_hook(self._guarded(hook)))

    def _qkv_hook(self, key: str, attn: nn.Module):
        def hook(_m, _inputs, output):
            if not self._capturing or output.dim() != 3:
                return
            n, c3 = output.shape[1], output.shape[2]
            h = int(attn.num_heads)
            qkv = output[0].detach().reshape(n, 3, h, c3 // (3 * h)).permute(1, 2, 0, 3)
            q, k = qkv[0], qkv[1]
            with torch.no_grad():
                q = getattr(attn, "q_norm", nn.Identity())(q)
                k = getattr(attn, "k_norm", nn.Identity())(k)
            idx = query_subset(n).to(q.device)
            self._qk[key] = (q[:, idx].clone(), k.clone(), float(attn.scale))
        return hook

    def _softmax_hook(self, key: str):
        def hook(_m, _inputs, output):
            if self._capturing and output.dim() == 4:
                # (windows of the batch, heads, N, N): the first _WINDOWS windows of the batch
                # (of the first image in early stages; of several images in the last one,
                # which has one window per image).
                self._probs[key] = output[:_WINDOWS].detach().clone()
        return hook

    def _tokens(self, x: torch.Tensor) -> torch.Tensor | None:
        """One example as a ``(tokens, channels)`` matrix: ViT ``(N, D)``; Swin ``(H, W, C)``
        and CNN ``(C, H, W)`` with the space flattened to tokens."""
        if x.dim() == 2:
            return x
        if x.dim() == 3:
            return x.reshape(-1, x.shape[-1]) if self._channels_last \
                else x.flatten(1).transpose(0, 1)
        return None

    def _slice(self, t: torch.Tensor) -> torch.Tensor:
        return t[:_SAMPLES] if self._batch_size and t.shape[0] == self._batch_size else t

    def _start(self, module, args):
        if not (self._armed and module.training):
            return
        x = _first_tensor(args)
        self._batch_size = int(x.shape[0]) if x is not None and x.dim() else 0
        self._stats, self._qk, self._probs = {}, {}, {}
        self._capturing = True

    def _stop(self, _module, _args, _output):
        if self._capturing:
            self._capturing = False
            self._armed = False
            self._pending = True

    def _remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # ── TrainingListener ─────────────────────────────────────────────────────

    def on_fit_start(self, epochs):
        try:
            self._register()
        except Exception as exc:  # noqa: BLE001 — never stop the training
            self._remove()
            self._warn_once(f"architecture monitor disabled ({exc!r})")

    def _arm(self) -> None:
        """Arm the next training batch. The loss scale is read here, outside the measured
        step: GradScaler only changes it in ``update()``, after the previous step, so this
        is the scale the armed batch's backward will use."""
        if not self._handles or self._disabled:
            return
        self._armed_scale = self._loss_scale()
        self._armed = True

    def on_epoch_start(self, epoch, epochs):
        self._epoch = epoch
        self._arm()

    def on_batch(self, epoch: int, batch_idx: int, n_batches: int, metrics: dict) -> None:
        if self._disabled:
            self._remove()
            self._pending = False
            return
        if self._pending:
            self._pending = False
            try:
                self._emit(epoch, batch_idx)
            except Exception as exc:  # noqa: BLE001
                self._warn_once(f"architecture monitor failed ({exc!r})")
        if batch_idx % self._log_every == 0 and batch_idx < n_batches:
            self._arm()

    def on_fit_end(self, best, epochs_run, early_stopped):
        self._remove()

    def on_fit_error(self, error, epochs_run, best):
        self._remove()

    # ── emission ─────────────────────────────────────────────────────────────

    def _loss_scale(self) -> float:
        scaler = getattr(self._trainer, "_scaler", None)
        try:
            scale = float(scaler.get_scale()) if scaler is not None and scaler.is_enabled() \
                else 1.0
        except Exception:  # noqa: BLE001
            scale = 1.0
        return scale if scale > 0 else 1.0

    @torch.no_grad()
    def _emit(self, epoch: int, batch_idx: int) -> None:
        if not self._described:
            self._sink.emit("architecture", **describe(self._trainer.model, self._shapes,
                                                       spec=True))
            self._described = True
        # Unscale only when that backward really went through the Trainer's GradScaler: the
        # loops of --trace deep and of the heterogeneous trainer do not scale the loss.
        scaled = getattr(self._trainer, "last_backward_scaled", False)
        scale = self._armed_scale if scaled else 1.0
        modules = []
        for key in self._ids:
            row = self._stats.get(key)
            if row is None:
                continue
            vals = {k: float(v) for k, v in row.items()}
            rec = {"id": key, "act_rms": math.sqrt(vals["act2"])}
            if "grad2" in vals:
                rec["grad_rms"] = math.sqrt(vals["grad2"]) / scale
            if "upd2" in vals and vals.get("in2", 0) > 0:
                rec["rel_update"] = math.sqrt(vals["upd2"] / vals["in2"])
            if "eff_rank" in vals and vals.get("rank_dim", 0) > 0:
                rec["eff_rank"] = vals["eff_rank"]
                rec["eff_rank_frac"] = vals["eff_rank"] / vals["rank_dim"]
                rec["rank_dim"] = int(vals["rank_dim"])
            modules.append(rec)
        attention = [{"id": key, "entropy": attention_entropy(q, k, s)}
                     for key, (q, k, s) in self._qk.items()]
        attention += [{"id": key, "entropy": probs_entropy(p)} for key, p in self._probs.items()]
        self._stats, self._qk, self._probs = {}, {}, {}
        self._sink.emit("activations", epoch=self._epoch or epoch, batch=batch_idx,
                        modules=modules, attention=attention)

    def _warn_once(self, message: str) -> None:
        if not self._warned:
            self._warned = True
            warnings.warn(message, RuntimeWarning, stacklevel=3)
