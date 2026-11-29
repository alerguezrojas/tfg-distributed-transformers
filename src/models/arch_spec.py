"""Formal architecture specification, read from the instantiated model.

``arch_spec(model, img_size)`` describes a network with *its own* numbers: patch size, depth,
heads, channels per stage, kernels, expansion ratios… are read from the modules of the model
that was built (nothing is typed in per model), and the output shape of every stage is
measured (a CPU forward pass with hooks, or the shapes the architecture monitor already took
from the training batch). The result is a JSON-serialisable dict that the figure
(``src/web/arch_figure.py``), the web table and the ``paravit arch`` command draw.

Families with a formal description in the literature: ViT/DeiT/BEiT (Dosovitskiy et al.
2021), Swin and Swin V2 (Liu et al. 2021, 2022), ConvNeXt (Liu et al. 2022), ResNet (He et al.
2016) and EfficientNet (Tan and Le 2019). Anything else gets a plain table of its top-level
modules and nothing is drawn.

Every node lists the ids of the module groups it covers (``backbone.blocks.0``…, the same ids
as the ``architecture`` event of the monitor), so a metric measured per module can colour it.
Torch/timm are used for introspection only: no GPU, no gradients, no weights needed.
"""
from __future__ import annotations

import torch
import torch.nn as nn

SPEC_VERSION = 1

#: Reference of the original paper of each family (docs/inspeccion.md).
REFERENCES = {
    "vit": "Dosovitskiy et al. (2021), An Image is Worth 16x16 Words",
    "swin": "Liu et al. (2021), Swin Transformer",
    "swinv2": "Liu et al. (2022), Swin Transformer V2",
    "convnext": "Liu et al. (2022), A ConvNet for the 2020s",
    "resnet": "He et al. (2016), Deep Residual Learning for Image Recognition",
    "efficientnet": "Tan and Le (2019), EfficientNet",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def fmt_shape(shape: dict | None) -> str:
    """``{"h": 56, "w": 56, "c": 96}`` → ``56 × 56 × 96``; tokens ``{"n": 197, "c": 192}`` →
    ``197 × 192``."""
    if not shape:
        return "-"
    keys = [k for k in ("n", "h", "w", "c") if k in shape]
    return " × ".join(str(shape[k]) for k in keys)


def _pair(v) -> int:
    return int(v[0]) if isinstance(v, (tuple, list)) else int(v)


def _first_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)):
        return next((t for t in x if isinstance(t, torch.Tensor)), None)
    return None


def measure_shapes(model: nn.Module, img_size: int, in_chans: int = 3) -> dict[str, list[int]]:
    """Per-sample output shape of every module (by name), from one CPU forward of a zero image
    with hooks. ``model`` must live on the CPU (the caller decides); its modes are restored."""
    shapes: dict[str, list[int]] = {}
    handles = []

    def hook(name):
        def fn(_m, _i, out):
            t = _first_tensor(out)
            if t is not None and t.dim() > 1:
                shapes.setdefault(name, list(t.shape[1:]))
        return fn

    for name, m in model.named_modules():
        if name:
            handles.append(m.register_forward_hook(hook(name)))
    modes = {m: m.training for m in model.modules()}
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(1, in_chans, img_size, img_size))
    finally:
        for h in handles:
            h.remove()
        for m, mode in modes.items():
            m.training = mode
    return shapes


class _Ctx:
    """Where the backbone lives inside the model and the measured shapes."""

    def __init__(self, model, backbone, prefix, shapes, img_size, in_chans):
        self.model, self.backbone, self.prefix = model, backbone, prefix
        self.shapes = shapes or {}
        self.img_size, self.in_chans = img_size, in_chans

    def ids(self, module: nn.Module, rel: str) -> list[str]:
        """Monitor ids (layer groups) of the parameters of ``module`` at ``prefix + rel``."""
        return self.ids_abs(module, f"{self.prefix}{rel}")

    @staticmethod
    def ids_abs(module: nn.Module, path: str) -> list[str]:
        from src.training.monitor import layer_group
        out: list[str] = []
        for pn, _ in module.named_parameters():
            g = layer_group(f"{path}.{pn}")
            if g not in out:
                out.append(g)
        return out

    def shape(self, rel: str, layout: str) -> dict | None:
        """Measured per-sample output of ``prefix + rel`` as a dict: ``nhwc`` (Swin), ``nchw``
        (CNN) or ``nc`` (tokens). ``None`` when it was not measured."""
        s = self.shapes.get(f"{self.prefix}{rel}")
        if not s:
            return None
        if layout == "nc" and len(s) == 2:
            return {"n": int(s[0]), "c": int(s[1])}
        if layout == "nhwc" and len(s) == 3:
            return {"h": int(s[0]), "w": int(s[1]), "c": int(s[2])}
        if layout == "nchw" and len(s) == 3:
            return {"h": int(s[1]), "w": int(s[2]), "c": int(s[0])}
        return None


def _dims(m: nn.Module) -> tuple[int, int]:
    """(in, out) width of a Linear or Conv2d."""
    if isinstance(m, nn.Linear):
        return m.in_features, m.out_features
    return m.in_channels, m.out_channels


def _first_weighted(m: nn.Module) -> nn.Module:
    return next(x for x in m.modules() if isinstance(x, (nn.Linear, nn.Conv2d)))


def _is_identity(m) -> bool:
    return m is None or isinstance(m, nn.Identity)


def _cls(m) -> str:
    return type(m).__name__


def _conv_label(c: nn.Conv2d, ch: bool = True) -> str:
    k, s = _pair(c.kernel_size), _pair(c.stride)
    txt = f"{k}×{k} conv" + (f", {c.out_channels}" if ch else "")
    if c.groups > 1 and c.groups == c.in_channels == c.out_channels:
        txt += ", depthwise"
    elif c.groups > 1:
        txt += f", groups {c.groups}"
    return txt + (f", stride {s}" if s != 1 else "")


def _node(key, kind, title, lines, ctx, module=None, rel="", shape=None, ids=None, repeat=None,
          cells=None, **meta) -> dict:
    return {"key": key, "kind": kind, "title": title, "lines": [x for x in lines if x],
            "shape": shape, "params": n_params(module) if module is not None else 0,
            "repeat": repeat, "ids": ids if ids is not None else
            (ctx.ids(module, rel) if module is not None else []),
            "cells": cells or [], "meta": meta}


def _row(stage, operator, shape, blocks, params, ids) -> dict:
    return {"stage": stage, "operator": operator, "shape": fmt_shape(shape), "blocks": blocks,
            "params": int(params), "ids": ids}


def _head(ctx: _Ctx, pool: str | None) -> tuple[dict, dict]:
    """The classification head: global pooling + final Linear (the wrapper's, or timm's own)."""
    model, b = ctx.model, ctx.backbone
    if model is not b and isinstance(getattr(model, "head", None), nn.Module):
        mod = model.head
        lin = next((m for m in reversed(list(mod.modules())) if isinstance(m, nn.Linear)), None)
        ids, params = ctx.ids_abs(mod, "head"), n_params(mod)
    else:
        lin = b.get_classifier() if hasattr(b, "get_classifier") else None
        lin = lin if isinstance(lin, nn.Linear) else None
        ids, params = [], (n_params(lin) if lin is not None else 0)
    k = lin.out_features if lin is not None else None
    d = lin.in_features if lin is not None else getattr(b, "num_features", None)
    node = _node("head", "head", "Classification head", [pool, f"Linear {d} → {k}" if k else None],
                 ctx, ids=ids, num_classes=k, features=d)
    node["params"], node["shape"] = params, ({"c": k} if k else None)
    return node, {"num_classes": k}


# ── Families ──────────────────────────────────────────────────────────────────

def detect_family(b: nn.Module) -> str:
    cls = _cls(b)
    if cls.startswith("SwinTransformer") and hasattr(b, "layers"):
        return "swinv2" if "V2" in cls else "swin"
    if cls == "ConvNeXt" and hasattr(b, "stages"):
        return "convnext"
    if cls == "ResNet" and hasattr(b, "layer1"):
        return "resnet"
    if cls == "EfficientNet" and hasattr(b, "blocks") and hasattr(b, "conv_stem"):
        return "efficientnet"
    blocks = getattr(b, "blocks", None)
    if (isinstance(blocks, (nn.Sequential, nn.ModuleList)) and len(blocks) and hasattr(b, "patch_embed")
            and hasattr(blocks[0], "attn") and hasattr(blocks[0], "mlp")):
        return "vit"
    return "other"


def _block_ops(blk: nn.Module, pre: bool, attn_label: str, attn_sub: str, ids_attn, ids_mlp,
               mlp_act: str, mlp_dims: tuple[int, int], dim: int) -> tuple[list, list]:
    """Ops and skip connections of a transformer block (pre- or post-norm)."""
    norm_cls = _cls(getattr(blk, "norm1", None))
    mlp_sub = f"{dim} → {mlp_dims[1]} → {dim}" + (f", {mlp_act}" if mlp_act else "")
    attn = {"op": "attn", "label": attn_label, "sub": attn_sub, "ids": ids_attn}
    mlp = {"op": "mlp", "label": "MLP", "sub": mlp_sub, "ids": ids_mlp}
    norm = {"op": "norm", "label": "Norm", "sub": norm_cls, "ids": []}
    add = {"op": "add", "label": "+", "sub": "", "ids": []}
    if pre:
        ops = [norm, attn, add, norm, mlp, add]
        skips = [[-1, 2], [2, 5]]
    else:
        ops = [attn, norm, add, mlp, norm, add]
        skips = [[-1, 2], [2, 5]]
    return ops, skips


def _vit(ctx: _Ctx) -> dict:
    b, pre = ctx.backbone, ctx.prefix
    pe = b.patch_embed
    proj = pe.proj
    patch, dim = _pair(proj.kernel_size), proj.out_channels
    grid = getattr(pe, "grid_size", None)
    blocks = list(b.blocks)
    depth, blk = len(blocks), blocks[0]
    heads = int(blk.attn.num_heads)
    hidden = _dims(_first_weighted(blk.mlp))[1]
    act = _cls(getattr(blk.mlp, "act", None)) if hasattr(blk.mlp, "act") else ""
    prefix_tokens = int(getattr(b, "num_prefix_tokens", 0) or 0)
    special = []
    if getattr(b, "cls_token", None) is not None:
        special.append("class token")
    if getattr(b, "dist_token", None) is not None:
        special.append("distillation token")
    n_reg = int(getattr(b, "num_reg_tokens", 0) or 0)
    if n_reg:
        special.append(f"{n_reg} register tokens")
    pos = ("learned position embedding" if getattr(b, "pos_embed", None) is not None
           else "rotary position embedding" if getattr(b, "rope", None) is not None else None)
    postnorm = "Post" in _cls(blk)
    scale = not _is_identity(getattr(blk, "ls1", None)) or getattr(blk, "gamma_1", None) is not None
    block_ids = [f"{pre}blocks.{i}" for i in range(depth)]
    n_patches = int(grid[0] * grid[1]) if grid else None
    in_shape = {"c": ctx.in_chans, "h": ctx.img_size, "w": ctx.img_size}
    enc_shape = ctx.shape(f"blocks.{depth - 1}", "nc")
    nodes = [
        _node("input", "input", "Image", [], ctx, shape=in_shape),
        _node("patches", "embed", "Linear projection of flattened patches",
              [f"patch {patch}×{patch}, D = {dim}",
               f"{n_patches} patches" if n_patches else None],
              ctx, pe, "patch_embed", ctx.shape("patch_embed", "nc"), patch=patch, dim=dim,
              n_patches=n_patches),
        _node("tokens", "tokens", "Tokens and position", [", ".join(special) or None, pos], ctx,
              ids=[g for g in (f"{pre}cls_token", f"{pre}pos_embed")
                   if getattr(b, g.removeprefix(pre), None) is not None],
              special=special, pos=pos, prefix_tokens=prefix_tokens),
        _node("encoder", "stack", "Transformer Encoder",
              [f"{heads} heads, MLP {hidden}", ("post-norm" if postnorm else "pre-norm")],
              ctx, b.blocks, "blocks", enc_shape, ids=block_ids, repeat=depth, cells=block_ids,
              heads=heads, hidden=hidden, dim=dim),
    ]
    norm = getattr(b, "norm", None)
    pool = getattr(b, "global_pool", "token")
    pool_txt = {"token": "class token", "avg": "average of tokens"}.get(pool, str(pool))
    if not _is_identity(norm):
        nodes.append(_node("norm", "norm", "Final norm", [_cls(norm)], ctx, norm, "norm"))
    head, hmeta = _head(ctx, f"features: {pool_txt}")
    nodes.append(head)
    mlp_dims = (dim, hidden)
    ops, skips = _block_ops(blk, not postnorm, "Multi-Head Attention", f"{heads} heads, "
                            f"d_h = {dim // heads}", [f"{i}.attn" for i in block_ids],
                            [f"{i}.mlp" for i in block_ids], act, mlp_dims, dim)
    if scale:
        for op in ops:
            if op["op"] in ("attn", "mlp"):
                op["sub"] += ", layer scale"
    detail = {"title": "Encoder block", "columns": [{"title": "", "ops": ops, "skips": skips}]}
    rows = [
        _row("Patch embedding", f"Conv {patch}×{patch}, stride {patch}, {dim} channels",
             nodes[1]["shape"], None, nodes[1]["params"], nodes[1]["ids"]),
        _row("Tokens", ", ".join(x for x in (", ".join(special), pos) if x) or "-",
             {"n": enc_shape["n"], "c": dim} if enc_shape else None, None, 0, nodes[2]["ids"]),
        _row("Transformer encoder", f"{depth} × (MHA {heads} heads + MLP {hidden}, "
             f"{'post' if postnorm else 'pre'}-norm)", enc_shape, depth, nodes[3]["params"],
             block_ids),
        _row("Head", head["lines"][-1] if head["lines"] else "-", head["shape"], None, head["params"],
             head["ids"]),
    ]
    return {"nodes": nodes, "detail": detail, "table": rows,
            "extra": {"patch": patch, "dim": dim, "depth": depth, "heads": heads,
                      "mlp_hidden": hidden, "mlp_ratio": round(hidden / dim, 3),
                      "norm": "post" if postnorm else "pre", "n_patches": n_patches,
                      "prefix_tokens": prefix_tokens, "tokens": enc_shape["n"] if enc_shape
                      else (n_patches + prefix_tokens if n_patches else None),
                      "special_tokens": special, "position": pos, **hmeta}}


def _swin(ctx: _Ctx, fam: str) -> dict:
    b, pre = ctx.backbone, ctx.prefix
    v2 = fam == "swinv2"
    pe = b.patch_embed
    patch, dim0 = _pair(pe.proj.kernel_size), pe.proj.out_channels
    in_shape = {"c": ctx.in_chans, "h": ctx.img_size, "w": ctx.img_size}
    emb_shape = ctx.shape("patch_embed", "nhwc")
    nodes = [_node("input", "input", "Image", [], ctx, shape=in_shape),
             _node("embed", "embed", "Patch Partition + Linear Embedding",
                   [f"{patch}×{patch} patches, C = {dim0}"], ctx, pe, "patch_embed", emb_shape,
                   patch=patch, dim=dim0)]
    rows = [_row("Patch partition + linear embedding", f"Conv {patch}×{patch}, stride {patch}, "
                 f"{dim0} channels", emb_shape, None, n_params(pe), nodes[1]["ids"])]
    win = None
    first_blocks = []
    for i, stage in enumerate(b.layers):
        blocks = list(stage.blocks)
        blk = blocks[0]
        heads = int(blk.attn.num_heads)
        win = _pair(blk.window_size)
        shifts = [_pair(x.shift_size) for x in blocks]
        merge = stage.downsample if not _is_identity(stage.downsample) else None
        red = getattr(merge, "reduction", None) if merge is not None else None
        merge_txt = f"Patch Merging {red.in_features} → {red.out_features}" if red is not None \
            else ("Patch Merging" if merge is not None else None)
        out = ctx.shape(f"layers.{i}", "nhwc")
        cells = [f"{pre}layers.{i}.blocks.{j}" for j in range(len(blocks))]
        first_blocks.append(blocks)
        div = ctx.img_size // out["h"] if out and out["h"] and ctx.img_size % out["h"] == 0 \
            else None
        nodes.append(_node(
            f"stage{i + 1}", "stage", f"Stage {i + 1}",
            [merge_txt, f"Swin Block × {len(blocks)}", f"{heads} heads, window {win}×{win}"],
            ctx, stage, f"layers.{i}", out,
            repeat=len(blocks), cells=cells, heads=heads, window=win, shifts=shifts,
            merge=merge_txt, res_div=div, dim=out["c"] if out else None))
        rows.append(_row(f"Stage {i + 1}",
                         (merge_txt + " + " if merge_txt else "") + f"{len(blocks)} × Swin block "
                         f"({heads} heads, window {win}×{win})", out, len(blocks),
                         n_params(stage), nodes[-1]["ids"]))
    norm = getattr(b, "norm", None)
    if not _is_identity(norm):
        nodes.append(_node("norm", "norm", "Final norm", [_cls(norm)], ctx, norm, "norm"))
    head, hmeta = _head(ctx, "global average pooling")
    nodes.append(head)
    rows.append(_row("Head", head["lines"][-1] if head["lines"] else "-", head["shape"], None,
                     head["params"], head["ids"]))
    # Detail: two consecutive blocks, the first with regular windows and the next shifted.
    k = next((i for i, bl in enumerate(first_blocks) if len(bl) >= 2), 0)
    blocks, st = first_blocks[k], nodes[2 + k]["meta"]
    dim = st["dim"] or dim0
    hidden = _dims(_first_weighted(blocks[0].mlp))[1]
    act = _cls(getattr(blocks[0].mlp, "act", None)) if hasattr(blocks[0].mlp, "act") else ""
    heads0, win = st["heads"], st["window"]
    reg = next((x for x in blocks if _pair(x.shift_size) == 0), blocks[0])
    sh = next((x for x in blocks if _pair(x.shift_size) > 0), None)
    cols = []
    for x in (reg, sh):
        if x is None:
            continue
        shift = _pair(x.shift_size)
        sub = f"{heads0} heads, window {win}×{win}" + (f", shift {shift}" if shift else "")
        ops, skips = _block_ops(x, not v2, "SW-MSA" if shift else "W-MSA", sub, [], [], act,
                                (dim, hidden), dim)
        cols.append({"title": ("Swin V2 block" if v2 else "Swin block") + (
            " (shifted windows)" if shift else " (regular windows)"), "ops": ops, "skips": skips})
    detail = {"title": "Two consecutive blocks", "columns": cols,
              "note": ("Swin V2: scaled cosine attention and normalisation after each "
                       "sub-layer (post-norm).") if v2 else None}
    depths = [len(s.blocks) for s in b.layers]
    return {"nodes": nodes, "detail": detail, "table": rows,
            "extra": {"patch": patch, "embed_dim": dim0, "depths": depths,
                      "heads": [n["meta"]["heads"] for n in nodes if n["kind"] == "stage"],
                      "window": win, "mlp_ratio": round(hidden / dim, 3),
                      "norm": "post" if v2 else "pre", **hmeta}}


def _convnext(ctx: _Ctx) -> dict:
    b, pre = ctx.backbone, ctx.prefix
    convs = [m for m in b.stem.modules() if isinstance(m, nn.Conv2d)]
    stem_conv = convs[0]
    stem_shape = ctx.shape("stem", "nchw") or ctx.shape("stem.1", "nchw")
    in_shape = {"c": ctx.in_chans, "h": ctx.img_size, "w": ctx.img_size}
    nodes = [_node("input", "input", "Image", [], ctx, shape=in_shape),
             _node("stem", "embed", "Stem", [_conv_label(stem_conv), "LayerNorm"], ctx, b.stem,
                   "stem", stem_shape)]
    rows = [_row("Stem", f"{_conv_label(stem_conv)}, LayerNorm", stem_shape, None,
                 n_params(b.stem), nodes[1]["ids"])]
    for i, stage in enumerate(b.stages):
        blocks = list(stage.blocks)
        blk = blocks[0]
        ch = blk.conv_dw.out_channels
        down = next((m for m in stage.downsample.modules() if isinstance(m, nn.Conv2d)), None) \
            if not _is_identity(stage.downsample) else None
        out = ctx.shape(f"stages.{i}", "nchw")
        k = _pair(blk.conv_dw.kernel_size)
        cells = [f"{pre}stages.{i}.blocks.{j}" for j in range(len(blocks))]
        nodes.append(_node(f"stage{i + 1}", "stage", f"Stage {i + 1}",
                           [*(["LayerNorm", _conv_label(down, False)] if down else []),
                            f"ConvNeXt Block × {len(blocks)}", f"{ch} channels"], ctx, stage,
                           f"stages.{i}", out, repeat=len(blocks), cells=cells, dim=ch, kernel=k))
        rows.append(_row(f"Stage {i + 1}", (f"{_conv_label(down, False)} + " if down else "")
                         + f"{len(blocks)} × ConvNeXt block (depthwise {k}×{k}, {ch} channels)",
                         out, len(blocks), n_params(stage), nodes[-1]["ids"]))
    head_b = b.head
    pool = "global average pooling" + (f" + {_cls(head_b.norm)}" if hasattr(head_b, "norm")
                                       and not _is_identity(head_b.norm) else "")
    head, hmeta = _head(ctx, pool)
    nodes.append(head)
    rows.append(_row("Head", head["lines"][-1] if head["lines"] else "-", head["shape"], None,
                     head["params"], head["ids"]))
    blk = b.stages[0].blocks[0]
    ch = blk.conv_dw.out_channels
    fc1, fc2 = _first_weighted(blk.mlp), [m for m in blk.mlp.modules()
                                          if isinstance(m, (nn.Linear, nn.Conv2d))][-1]
    k = _pair(blk.conv_dw.kernel_size)
    expand = _dims(fc1)[1] // _dims(fc1)[0]
    ops = [{"op": "conv", "label": f"Depthwise conv {k}×{k}", "sub": f"{ch} channels", "ids": []},
           {"op": "norm", "label": "LayerNorm", "sub": "", "ids": []},
           {"op": "conv", "label": f"1×1 conv, {ch} → {_dims(fc1)[1]}", "sub": f"expansion ×{expand}",
            "ids": []},
           {"op": "act", "label": _cls(getattr(blk.mlp, "act", None)) or "GELU", "sub": "",
            "ids": []},
           {"op": "conv", "label": f"1×1 conv, {_dims(fc1)[1]} → {_dims(fc2)[1]}", "sub": "",
            "ids": []}]
    if getattr(blk, "gamma", None) is not None:
        ops.append({"op": "scale", "label": "Layer scale", "sub": "", "ids": []})
    ops.append({"op": "add", "label": "+", "sub": "", "ids": []})
    detail = {"title": "ConvNeXt block", "columns": [{"title": "", "ops": ops,
                                                      "skips": [[-1, len(ops) - 1]]}]}
    return {"nodes": nodes, "detail": detail, "table": rows,
            "extra": {"depths": [len(s.blocks) for s in b.stages],
                      "dims": [s.blocks[0].conv_dw.out_channels for s in b.stages],
                      "kernel": k, "expansion": expand,
                      "layer_scale": getattr(blk, "gamma", None) is not None, **hmeta}}


def _after_pool(shape: dict | None, pool: nn.Module) -> dict | None:
    """Shape after a pooling layer, from its own kernel/stride/padding (the monitor does not
    hook parameter-free modules, so the post-pool shape is derived from the conv's)."""
    if not shape or not isinstance(pool, nn.MaxPool2d):
        return shape
    k, s, p = _pair(pool.kernel_size), _pair(pool.stride), _pair(pool.padding)
    out = {key: (shape[key] + 2 * p - k) // s + 1 for key in ("h", "w")}
    return {**shape, **out}


def _resnet(ctx: _Ctx) -> dict:
    b, pre = ctx.backbone, ctx.prefix
    convs = [b.conv1] if isinstance(b.conv1, nn.Conv2d) else \
        [m for m in b.conv1.modules() if isinstance(m, nn.Conv2d)]
    pool = b.maxpool
    pool_txt = (f"{_pair(pool.kernel_size)}×{_pair(pool.kernel_size)} max pool, stride "
                f"{_pair(pool.stride)}" if isinstance(pool, nn.MaxPool2d) else _cls(pool))
    stem_shape = ctx.shape("maxpool", "nchw") or _after_pool(ctx.shape("conv1", "nchw"), pool)
    in_shape = {"c": ctx.in_chans, "h": ctx.img_size, "w": ctx.img_size}
    conv_txt = " → ".join(_conv_label(c) for c in convs)
    stem_ids = ctx.ids(b.conv1, "conv1") + ctx.ids(b.bn1, "bn1")
    stem = _node("stem", "embed", "Stem", [conv_txt, pool_txt], ctx, ids=stem_ids)
    stem["shape"] = stem_shape
    stem["params"] = n_params(b.conv1) + n_params(b.bn1)
    nodes = [_node("input", "input", "Image", [], ctx, shape=in_shape), stem]
    rows = [_row("conv1", f"{conv_txt}, {pool_txt}", stem_shape, None, stem["params"], stem_ids)]
    stages = [getattr(b, f"layer{i}") for i in range(1, 8) if hasattr(b, f"layer{i}")]
    block_kind = ""
    for i, stage in enumerate(stages):
        blocks = list(stage)
        blk = blocks[0]
        bottleneck = hasattr(blk, "conv3")
        block_kind = "Bottleneck" if bottleneck else "BasicBlock"
        names = ["conv1", "conv2", "conv3"] if bottleneck else ["conv1", "conv2"]
        cs = [getattr(blk, n) for n in names]
        conv_lines = [f"{_pair(c.kernel_size)}×{_pair(c.kernel_size)}, {c.out_channels}"
                      + (f", g={c.groups}" if c.groups > 1 else "") for c in cs]
        spec = ", ".join(f"[{ln}]" for ln in conv_lines)
        out = ctx.shape(f"layer{i + 1}.{len(blocks) - 1}", "nchw")
        ids = [f"{pre}layer{i + 1}.{j}" for j in range(len(blocks))]
        nodes.append(_node(f"stage{i + 1}", "stage", f"conv{i + 2}_x",
                           [f"{block_kind} × {len(blocks)}", *conv_lines], ctx, stage,
                           f"layer{i + 1}", out, ids=ids, repeat=len(blocks), cells=ids,
                           block=block_kind, out_channels=cs[-1].out_channels))
        rows.append(_row(f"conv{i + 2}_x", f"{spec} × {len(blocks)}  ({block_kind})", out,
                         len(blocks), n_params(stage), ids))
    pool_name = _cls(getattr(b, "global_pool", None))
    head, hmeta = _head(ctx, "global average pooling" if "Pool" in pool_name else None)
    nodes.append(head)
    rows.append(_row("Head", head["lines"][-1] if head["lines"] else "-", head["shape"], None,
                     head["params"], head["ids"]))
    blk = stages[0][-1]
    bott = hasattr(blk, "conv3")
    act = _cls(getattr(blk, "act1", None)) or "ReLU"
    c1, c2 = blk.conv1, blk.conv2
    ops = [{"op": "conv", "label": _conv_label(c1), "sub": f"BatchNorm, {act}", "ids": []},
           {"op": "conv", "label": _conv_label(c2), "sub": ("BatchNorm, " + act) if bott
            else "BatchNorm", "ids": []}]
    if bott:
        ops.append({"op": "conv", "label": _conv_label(blk.conv3), "sub": "BatchNorm", "ids": []})
    ops += [{"op": "add", "label": "+", "sub": "", "ids": []},
            {"op": "act", "label": act, "sub": "", "ids": []}]
    proj = next((s[0].downsample for s in stages if _is_identity(getattr(s[0], "downsample", None))
                 is False), None)
    note = None
    if proj is not None:
        pc = next((m for m in proj.modules() if isinstance(m, nn.Conv2d)), None)
        if pc is not None:
            note = (f"First block of a stage: shortcut = {_pair(pc.kernel_size)}×"
                    f"{_pair(pc.kernel_size)} conv + BatchNorm to match the shape")
    detail = {"title": f"{block_kind} (identity shortcut)",
              "columns": [{"title": "", "ops": ops, "skips": [[-1, len(ops) - 2]]}],
              "note": note}
    return {"nodes": nodes, "detail": detail, "table": rows,
            "extra": {"block": block_kind, "depths": [len(s) for s in stages],
                      "widths": [n["meta"]["out_channels"] for n in nodes
                                 if n["kind"] == "stage"], **hmeta}}


def _mbconv_info(blk: nn.Module) -> dict:
    """Expansion, kernel, stride and SE ratio of a timm MBConv-like block (read from modules)."""
    dw = blk.conv_dw
    pw = getattr(blk, "conv_pw", None)
    pwl = getattr(blk, "conv_pwl", None)
    in_ch = pw.in_channels if (pw is not None and pwl is not None) else dw.in_channels
    expand = (pw.out_channels / in_ch) if (pw is not None and pwl is not None) else 1.0
    se = getattr(blk, "se", None)
    se_ratio = None
    if not _is_identity(se) and hasattr(se, "conv_reduce"):
        se_ratio = se.conv_reduce.out_channels / in_ch
    out_ch = (pwl or pw).out_channels
    return {"expand": expand, "kernel": _pair(dw.kernel_size), "stride": _pair(dw.stride),
            "se": se_ratio, "in": in_ch, "out": out_ch, "skip": bool(getattr(blk, "has_skip",
                                                                            False))}


def _efficientnet(ctx: _Ctx) -> dict:
    b, pre = ctx.backbone, ctx.prefix
    stem = b.conv_stem
    in_shape = {"c": ctx.in_chans, "h": ctx.img_size, "w": ctx.img_size}
    stem_shape = ctx.shape("conv_stem", "nchw") or ctx.shape("bn1", "nchw")
    stem_ids = ctx.ids(stem, "conv_stem") + ctx.ids(b.bn1, "bn1")
    stem_node = _node("stem", "embed", "Stem", [_conv_label(stem)], ctx, ids=stem_ids)
    stem_node["shape"], stem_node["params"] = stem_shape, n_params(stem) + n_params(b.bn1)
    nodes = [_node("input", "input", "Image", [], ctx, shape=in_shape), stem_node]
    rows = [_row("1", f"Conv {_pair(stem.kernel_size)}×{_pair(stem.kernel_size)}, stride "
                 f"{_pair(stem.stride)}", stem_shape, 1, stem_node["params"], stem_ids)]
    rows[0]["in_shape"] = fmt_shape(in_shape)
    rows[0]["out_ch"] = stem.out_channels
    prev = stem_shape
    infos = []
    for i, stage in enumerate(b.blocks):
        blocks = list(stage)
        info = _mbconv_info(blocks[0])
        infos.append(info)
        name = "MBConv1" if info["expand"] == 1 else f"MBConv{info['expand']:g}"
        k = info["kernel"]
        se = f", SE {info['se']:g}" if info["se"] else ""
        out = ctx.shape(f"blocks.{i}", "nchw")
        ids = [f"{pre}blocks.{i}"]
        nodes.append(_node(f"stage{i + 2}", "stage", f"Stage {i + 2}",
                           [f"{name}, {k}×{k}{se}", f"{len(blocks)} layer(s)"], ctx, stage,
                           f"blocks.{i}", out, ids=ids, repeat=len(blocks), expand=info["expand"],
                           kernel=k, se=info["se"], out_channels=info["out"]))
        row = _row(str(i + 2), f"{name}, k{k}×{k}{se}", out, len(blocks), n_params(stage), ids)
        row["in_shape"] = fmt_shape(prev)
        row["out_ch"] = info["out"]
        rows.append(row)
        prev = out
    head_conv = b.conv_head
    last_shape = ctx.shape("bn2", "nchw") or ctx.shape("conv_head", "nchw")
    head_ids = ctx.ids(head_conv, "conv_head") + ctx.ids(b.bn2, "bn2")
    top = _node("top", "embed", "Conv 1×1", [_conv_label(head_conv)], ctx, ids=head_ids)
    top["shape"], top["params"] = last_shape, n_params(head_conv) + n_params(b.bn2)
    nodes.append(top)
    head, hmeta = _head(ctx, "global average pooling")
    nodes.append(head)
    row = _row(str(len(b.blocks) + 2), f"Conv 1×1, {head_conv.out_channels} & pooling & FC",
               last_shape, 1, top["params"] + head["params"], head_ids + head["ids"])
    row["in_shape"] = fmt_shape(prev)
    row["out_ch"] = head_conv.out_channels
    rows.append(row)
    # Detail: the first block with an expansion and a residual (else the first block).
    pick = next((blk for st in b.blocks for blk in st if getattr(blk, "has_skip", False)
                 and hasattr(blk, "conv_pw") and hasattr(blk, "conv_pwl")), b.blocks[1][0])
    inf = _mbconv_info(pick)
    act = _cls(getattr(getattr(pick, "bn1", None), "act", None)) or "SiLU"
    ops = []
    if inf["expand"] != 1:
        ops.append({"op": "conv", "label": f"1×1 conv, {inf['in']} → {pick.conv_pw.out_channels}",
                    "sub": f"expansion ×{inf['expand']:g}, BatchNorm, {act}", "ids": []})
    k = inf["kernel"]
    ops.append({"op": "conv", "label": f"Depthwise conv {k}×{k}",
                "sub": f"{pick.conv_dw.out_channels} channels, BatchNorm, {act}", "ids": []})
    if inf["se"]:
        red = pick.se.conv_reduce.out_channels
        ops.append({"op": "se", "label": "Squeeze-and-Excitation",
                    "sub": f"{pick.conv_dw.out_channels} → {red} → {pick.conv_dw.out_channels}",
                    "ids": []})
    ops.append({"op": "conv", "label": f"1×1 conv, {pick.conv_dw.out_channels} → {inf['out']}", "sub": "BatchNorm (linear)",
                "ids": []})
    skips = []
    if inf["skip"]:
        ops.append({"op": "add", "label": "+", "sub": "", "ids": []})
        skips = [[-1, len(ops) - 1]]
    detail = {"title": f"MBConv{inf['expand']:g} block" if inf["expand"] != 1 else "MBConv1 block",
              "columns": [{"title": "", "ops": ops, "skips": skips}]}
    return {"nodes": nodes, "detail": detail, "table": rows,
            "extra": {"stages": len(b.blocks), "depths": [len(s) for s in b.blocks],
                      "kernels": [i["kernel"] for i in infos],
                      "expansions": [i["expand"] for i in infos],
                      "head_channels": head_conv.out_channels, **hmeta}}


def _generic(ctx: _Ctx) -> dict:
    """A table of the top-level modules and nothing else (no drawing for an unknown model)."""
    rows = []
    for name, m in ctx.model.named_children():
        if m is ctx.backbone and ctx.prefix:
            kids = [(f"{ctx.prefix}{n}", c) for n, c in m.named_children()]
        else:
            kids = [(name, m)]
        for path, c in kids:
            shape = ctx.shapes.get(path)
            row = _row(path, _cls(c), None, None, n_params(c), ctx.ids_abs(c, path))
            row["shape"] = " × ".join(str(x) for x in shape) if shape else "-"
            rows.append(row)
    return {"nodes": [], "detail": None, "table": rows, "extra": {}}


# ── Entry point ───────────────────────────────────────────────────────────────

def arch_spec(model: nn.Module, img_size: int | None = None, shapes: dict | None = None,
              in_chans: int | None = None, name: str | None = None) -> dict:
    """The formal specification of ``model`` (a ``TimmClassifier`` or a bare timm model).

    ``shapes`` maps a module path (``backbone.blocks.3``) to its per-sample output shape; the
    architecture monitor passes the ones it measured on the training batch, so nothing runs
    here. Without them and with the model on the CPU, a forward of a zero image with hooks
    measures them (the model's modes are restored); on a GPU model nothing is run and the
    shapes are left out. JSON-serialisable.
    """
    backbone = getattr(model, "backbone", None)
    wrapped = isinstance(backbone, nn.Module)
    if not wrapped:
        backbone = model
    prefix = "backbone." if wrapped else ""
    img_size = int(img_size or getattr(model, "img_size", None) or 224)
    in_chans = int(in_chans or getattr(model, "in_chans", None) or 3)
    if shapes is None:
        on_cpu = all(p.device.type == "cpu" for p in model.parameters())
        try:
            shapes = measure_shapes(model, img_size, in_chans) if on_cpu else {}
        except Exception:  # noqa: BLE001 — an exotic forward: the spec just lacks shapes
            shapes = {}
    ctx = _Ctx(model, backbone, prefix, shapes, img_size, in_chans)
    family = detect_family(backbone)
    builders = {"vit": _vit, "swin": lambda c: _swin(c, "swin"),
                "swinv2": lambda c: _swin(c, "swinv2"), "convnext": _convnext,
                "resnet": _resnet, "efficientnet": _efficientnet}
    try:
        body = builders[family](ctx) if family in builders else _generic(ctx)
    except Exception:  # noqa: BLE001 — an unusual variant of a known family: plain table
        family, body = "other", _generic(ctx)
    return {"version": SPEC_VERSION, "family": family,
            "model": name or getattr(model, "model_name", None) or _cls(backbone),
            "reference": REFERENCES.get(family), "img_size": img_size, "in_chans": in_chans,
            "params": n_params(model), "measured": bool(shapes), **body}


def spec_for_model(model_name: str, img_size: int | None = None, num_classes: int = 1000) -> dict:
    """The spec of a timm model built without weights (``paravit arch``): the classifier the
    trainer would build, on the model's own input side unless ``img_size`` says otherwise."""
    import timm

    from src.models.vit import TimmClassifier
    if img_size is None:
        try:
            img_size = int(timm.get_pretrained_cfg(model_name).input_size[-1])
        except Exception:  # noqa: BLE001 — no pretrained config: the default side
            img_size = None
    model = TimmClassifier(model_name, num_classes=num_classes, pretrained=False,
                           img_size=img_size)
    return arch_spec(model, model.img_size)
