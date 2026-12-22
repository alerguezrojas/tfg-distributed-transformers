"""Mide las redes de la página Modelos y escribe ``src/models/sheets.json``.

Cada cifra sale de la red construida (sin pesos preentrenados, en CPU): parámetros, GFLOPs y
activaciones guardadas a la resolución de la ficha, las etapas con su rejilla y sus canales, y qué
parte de la imagen de entrada llega a la posición central tras cada bloque. Esto último se mide con
el gradiente de esa posición respecto a la entrada, posición a posición: las vías que solo pasan un
resumen de toda la imagen por los canales (la atención entre canales de XCiT y el squeeze-excite de
EfficientNet y MaxViT) se cortan para medirlo y se anotan aparte (``summary``).

La web no importa torch, así que lee el JSON versionado; se regenera al añadir una ficha a
``src/models/cards.py`` o al subir la versión de timm:

    python scripts/build_model_sheets.py                 # todas
    python scripts/build_model_sheets.py resnet50        # solo las que se nombran
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model_profile import fix_full_width, saved_activation_gb  # noqa: E402
from src.models.backbones import resolve_backbone  # noqa: E402
from src.models.cards import CARDS, SHEETS_PATH, ModelCard, card_for  # noqa: E402
from src.training.flow import shape_of, unsupported_reason  # noqa: E402

_STAGE_DIGITS = 5


#: I-JEPA is registered through ``transformers`` (an optional dependency); timm has the same network
#: (ViT-H/14 without class token, mean of the tokens), so its figures are measured on that one.
TWINS = {"ijepa_vith14_1k": "vit_huge_patch14_gap_224"}


def build(name: str, img_size: int) -> tuple[nn.Module, dict]:
    """The encoder without weights or classification head, and what its source says of its weights."""
    import timm
    spec = resolve_backbone(name)
    if name in TWINS:
        return (timm.create_model(TWINS[name], pretrained=False, num_classes=0),
                {"default_tag": "", "license": spec.license})
    if spec is not None:
        net = spec.build({"pretrained": False, "in_chans": 3, "img_size": img_size, "pooling": spec.pooling})
        return net, {"default_tag": "", "license": spec.license}
    cfg = timm.get_pretrained_cfg(name)
    kwargs = {"pretrained": False, "num_classes": 0}
    if img_size != cfg.input_size[-1] and not _any_size(name):
        kwargs["img_size"] = img_size
    return timm.create_model(name, **kwargs), {"default_tag": cfg.tag, "license": cfg.license}


def _any_size(name: str) -> bool:
    """Convolutional networks take any resolution and no ``img_size`` argument."""
    return name.startswith(("resnet", "convnext", "efficientnet", "tf_efficientnet"))


# ── The stages of each kind of network ─────────────────────────────────────────

def _blocks_of(module: nn.Module, path: str) -> list[tuple[str, nn.Module]]:
    return [(f"{path}.{i}", b) for i, b in enumerate(module)]


def stage_paths(net: nn.Module) -> list[tuple[str, list[str], list[tuple[str, nn.Module]]]]:
    """``(key, module paths it covers, its blocks)`` of every stage, input to output."""
    name = type(net).__name__
    if name == "HFEncoder":
        layers = net.model.encoder.layer if hasattr(net.model.encoder, "layer") else net.model.encoder.layers
        path = "model.encoder.layer" if hasattr(net.model.encoder, "layer") else "model.encoder.layers"
        return [("stem", ["model.embeddings"], []), ("blocks", [path], _blocks_of(layers, path))]
    if name in ("VisionTransformer", "Eva", "Xcit", "ElasticViT", "MatViT"):
        out = [("stem", ["patch_embed"], []), ("blocks", ["blocks"], _blocks_of(net.blocks, "blocks"))]
        if hasattr(net, "cls_attn_blocks"):
            out.append(("class", ["cls_attn_blocks"], _blocks_of(net.cls_attn_blocks, "cls_attn_blocks")))
        return out
    if name.startswith("SwinTransformer"):
        return [("stem", ["patch_embed"], [])] + [
            (f"stage{i + 1}", [f"layers.{i}"], _blocks_of(s.blocks, f"layers.{i}.blocks"))
            for i, s in enumerate(net.layers)]
    if name in ("ConvNeXt", "MaxxVit"):
        return [("stem", ["stem"], [])] + [
            (f"stage{i + 1}", [f"stages.{i}"], _blocks_of(s.blocks, f"stages.{i}.blocks"))
            for i, s in enumerate(net.stages)]
    if name == "ResNet":
        return [("stem", ["conv1", "bn1", "maxpool"], [])] + [
            (f"stage{i}", [f"layer{i}"], _blocks_of(getattr(net, f"layer{i}"), f"layer{i}")) for i in range(1, 5)]
    if name == "EfficientNet":
        return [("stem", ["conv_stem", "bn1"], [])] + [
            (f"stage{i + 1}", [f"blocks.{i}"], _blocks_of(s, f"blocks.{i}")) for i, s in enumerate(net.blocks)] + [
            ("top", ["conv_head", "bn2"], [])]
    raise ValueError(f"no stages defined for {name}")


def _first(module: nn.Module, *names: str) -> nn.Module | None:
    return next((m for m in module.modules() if type(m).__name__ in names), None)


def _side(v) -> int:
    return int(v[0] if isinstance(v, (tuple, list)) else v)


def mixer_of(block: nn.Module) -> dict:
    """How a block mixes positions, read from its modules."""
    kind = type(block).__name__
    if kind.startswith("SwinTransformer"):
        return {"kind": "window", "size": _side(block.window_size), "heads": block.attn.num_heads}
    if kind == "MaxxVitBlock":
        return {"kind": "multiaxis", "size": _side(block.attn_block.partition_size),
                "heads": block.attn_block.attn.num_heads}
    if kind == "XCABlock":
        return {"kind": "channels", "size": _side(block.local_mp.conv1.kernel_size), "heads": block.attn.num_heads}
    if kind == "ClassAttentionBlock":
        return {"kind": "class", "heads": block.attn.num_heads}
    if kind == "ConvNeXtBlock":
        return {"kind": "depthwise", "size": _side(block.conv_dw.kernel_size), "squeeze": False}
    if kind in ("Bottleneck", "BasicBlock"):
        return {"kind": "conv", "size": _side(block.conv2.kernel_size)}
    if kind in ("InvertedResidual", "DepthwiseSeparableConv"):
        return {"kind": "depthwise", "size": _side(block.conv_dw.kernel_size),
                "squeeze": not isinstance(block.se, nn.Identity)}
    if kind in ("EdgeResidual", "ConvBnAct"):
        conv = block.conv_exp if kind == "EdgeResidual" else block.conv
        return {"kind": "conv", "size": _side(conv.kernel_size)}
    attn = getattr(block, "attn", None) or block.attention
    heads = getattr(attn, "num_heads", None)
    if heads is None:
        heads = next(m.num_attention_heads for m in block.modules() if hasattr(m, "num_attention_heads"))
    return {"kind": "global", "heads": int(heads)}


# ── Shapes ─────────────────────────────────────────────────────────────────────

def _tensor(out):
    return out if isinstance(out, torch.Tensor) else next(o for o in out if isinstance(o, torch.Tensor))


def grid_of(out: torch.Tensor, channels: int | None = None) -> tuple[int, int]:
    """``(grid side, channels)`` of a (B, N, C), (B, H, W, C) or (B, C, H, W) output."""
    if out.dim() == 3:
        return math.isqrt(out.shape[1]), out.shape[2]        # a prefix token does not change it
    _, a, b, c = out.shape
    return (a, c) if a == b and (c != b or c == channels) else (b, a)


# ── What reaches the centre position ───────────────────────────────────────────

def _cut_summaries(net: nn.Module) -> bool:
    """Detach the paths that carry a summary of the whole image through the channels, smooth the
    layers whose gradient would hide an input (max pooling) and make masked attention exact.
    True if there was any summary path."""
    found = False
    for m in list(net.modules()):
        name = type(m).__name__
        if "Norm" in name and getattr(m, "weight", None) is not None and not m.weight.any():
            m.weight.data.fill_(1.0)         # zero-initialised residual branches (ResNet, SwinV2)
        if name in ("SEModule", "SqueezeExcite"):
            found = True

            def gated(self, x, _orig=type(m).forward):
                gate = _orig(self, x).detach() / torch.where(x == 0, torch.ones_like(x), x).detach()
                return x * gate
            m.forward = types.MethodType(gated, m)
        elif name == "XCA":
            found = True

            def xca(self, x):
                b, n, c = x.shape
                q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 4, 1)
                q, k = nn.functional.normalize(q, dim=-1), nn.functional.normalize(k, dim=-1)
                attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1).detach()
                return self.proj((attn @ v).permute(0, 3, 1, 2).reshape(b, n, c))
            m.forward = types.MethodType(xca, m)
        elif name == "ConvNeXtBlock" and m.gamma is not None:
            m.gamma.data.fill_(1.0)          # 1e-6 per block would underflow after a few
        mask = getattr(m, "attn_mask", None)
        if name.startswith("SwinTransformer") and mask is not None:
            m.attn_mask = torch.where(mask != 0, torch.full_like(mask, -math.inf), mask)
    for parent in list(net.modules()):
        for key, child in list(parent.named_children()):
            if isinstance(child, nn.MaxPool2d):
                setattr(parent, key, nn.AvgPool2d(child.kernel_size, child.stride, child.padding))
            elif isinstance(child, nn.ReLU):
                setattr(parent, key, nn.Softplus())
    return found


def seen_boxes(net: nn.Module, stages, img_size: int, in_chans: int = 3) -> tuple[list[list[int]], bool]:
    """For every block, the box ``[x0, y0, x1, y1]`` of input pixels (end excluded) that the centre
    position of its output depends on, and whether the network also has a channel summary."""
    summary = _cut_summaries(net)
    big = sum(p.numel() for p in net.parameters()) > 2e8
    net = net.eval().to(torch.float32 if big else torch.float64).requires_grad_(False)
    outs: dict[str, torch.Tensor] = {}
    handles = []
    for key, _, blocks in stages:
        for path, block in blocks:
            def keep(_m, _i, out, _p=path):
                outs[_p] = _tensor(out)
            handles.append(block.register_forward_hook(keep))
    torch.manual_seed(0)
    # Two images, the first one read: with a batch of 1, the CPU gradient of BatchNorm2d is wrong in
    # torch 2.15 when the next layer turns the map into tokens (XCiT). The GPU is right.
    x = torch.randn(1 if big else 2, in_chans, img_size, img_size, dtype=torch.float32 if big else torch.float64,
                    requires_grad=True)
    net(x)
    for h in handles:
        h.remove()
    boxes = []
    for key, _, blocks in stages:
        for path, _block in blocks:
            out = outs[path]
            side, _ = grid_of(out)
            c = side // 2
            if key == "class":
                picked = out[0, 0]                                  # the class token reads them all
            elif out.dim() == 3:
                prefix = out.shape[1] - side * side
                picked = out[0, prefix + c * side + c]
            elif out.shape[1] == side and out.shape[2] == side and out.shape[3] != side:
                picked = out[0, c, c]
            else:
                picked = out[0, :, c, c]
            weights = torch.randn(picked.shape, dtype=picked.dtype)
            grad, = torch.autograd.grad((picked * weights).sum(), x, retain_graph=True)
            hit = grad[0].abs().amax(dim=0) > 0
            ys, xs = torch.nonzero(hit.any(1)).flatten(), torch.nonzero(hit.any(0)).flatten()
            boxes.append([int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1])
    return boxes, summary


# ── One sheet ──────────────────────────────────────────────────────────────────

def _flops_by_path(net: nn.Module, x: torch.Tensor) -> tuple[dict[str, float], float]:
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as counter, torch.no_grad():
        net(x)
    counts = counter.get_flop_counts()
    total = sum(counts.get("Global", {}).values()) / 2e9
    return {k.split(".", 1)[-1]: sum(v.values()) / 2e9 for k, v in counts.items()}, total


def _modules(net: nn.Module, paths: list[str]) -> list[nn.Module]:
    return [net.get_submodule(p) for p in paths]


def sheet(card: ModelCard) -> dict:
    size = card.img_size
    net, meta = build(card.id, size)
    fix_full_width(net)
    net.eval()
    stages = stage_paths(net)
    shapes: dict[str, tuple[int, int]] = {}
    handles = []
    watched = [p for _, paths, blocks in stages for p in [paths[-1], *(b for b, _ in blocks)]]
    for path in watched:
        def note(_m, _i, out, _p=path):
            t = _tensor(out)
            shapes[_p] = grid_of(t)
        handles.append(net.get_submodule(path).register_forward_hook(note))
    flops, total = _flops_by_path(net, torch.zeros(1, 3, size, size))
    for h in handles:
        h.remove()
    n_params = sum(p.numel() for p in net.parameters())
    rows = []
    for key, paths, blocks in stages:
        params = sum(p.numel() for m in _modules(net, paths) for p in m.parameters())
        # The counter has no entry for a list of blocks that is looped over (XCiT, EVA): add them up.
        gflops = sum(flops.get(p) or sum(flops.get(b, 0.0) for b, _ in blocks) for p in paths)
        # Where the blocks work (a Swin or ResNet stage shrinks the grid before its first block).
        side, channels = shapes[blocks[-1][0] if blocks else paths[-1]]
        rows.append({"key": key, "blocks": len(blocks), "grid": side, "channels": channels,
                     "params": params, "gflops": round(gflops, _STAGE_DIGITS),
                     "mixer": mixer_of(blocks[0][1]) if blocks else None})
    feats = int(getattr(net, "num_features", rows[-1]["channels"]))
    saved = saved_activation_gb(TWINS.get(card.id, card.id), 3, 1000, size)
    try:        # None when the attention cannot run through the flash kernel (maxvit)
        saved_amp = round(saved_activation_gb(TWINS.get(card.id, card.id), 3, 1000, size, amp=True), 4)
    except ValueError:
        saved_amp = None
    boxes, summary = seen_boxes(net, stages, size)
    return {"img_size": size, "params": n_params, "features": feats, "gflops": round(total, 4),
            "saved_gb": round(saved, 4), "saved_amp_gb": saved_amp, "patch": card.patch, "convolutional": card.family in CONV_FAMILIES,
            "stages": rows, "seen": boxes, "summary": summary, "block": block_shape(net), **meta}


def block_shape(net: nn.Module) -> dict | None:
    """The sizes that the 3D figure of a block needs, only for ViTs with timm's standard block."""
    return None if unsupported_reason(net) else shape_of(net)


CONV_FAMILIES = {"convnext", "resnet", "efficientnet"}


#: Training speeds measured on clean steps with AMP (docs/performance_model.md §8).
SPEEDS = ("throughput_arquitecturas_amp.csv", "throughput_xcit_3060ti.csv")


def measured_speeds(card: ModelCard) -> list[dict]:
    """The measured training speeds of the architecture: GPU, resolution, batch and images per second."""
    out: dict[tuple, dict] = {}
    for name in SPEEDS:
        with open(Path(__file__).resolve().parents[1] / "docs/research/datos" / name, newline="") as fh:
            for r in csv.DictReader(fh):
                if card_for(r["model"]) is not card or r.get("precision", "amp") != "amp":
                    continue
                key = (r.get("gpu", "RTX 3060 Ti"), int(r["img_size"]), int(r["batch"]))
                out.setdefault(key, {"gpu": key[0], "img_size": key[1], "batch": key[2],
                                     "img_s": float(r["train_ips"])})
    return [out[k] for k in sorted(out)]


def write(data: dict[str, dict], path: Path) -> None:
    """The sheets in the order of the cards, with the short lists on one line (it is read in diffs)."""
    text = json.dumps({c.id: data[c.id] for c in CARDS if c.id in data}, ensure_ascii=False, indent=1)
    text = re.sub(r"\{\s+(\"(?:gpu|kind)\"[^{}]*?)\s+\}", lambda m: "{" + re.sub(r"\s+", " ", m.group(1)) + "}", text)
    text = re.sub(r"\[\s+((?:-?\d+,\s+)*-?\d+)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text)
    path.write_text(text + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    wanted = set(argv)
    unknown = wanted - {c.id for c in CARDS}
    if unknown:
        print("sin ficha en src/models/cards.py:", ", ".join(sorted(unknown)))
        return 2
    path = Path(SHEETS_PATH)
    data = json.loads(path.read_text()) if path.is_file() else {}
    for card in CARDS:
        if wanted and card.id not in wanted:
            continue
        data[card.id] = sheet(card) | {"measured": measured_speeds(card)}
        write(data, path)
        s = data[card.id]
        full = next((i + 1 for i, b in enumerate(s["seen"]) if b == [0, 0, s["img_size"], s["img_size"]]), None)
        print(f"{card.id:38s} {s['params'] / 1e6:7.2f} M {s['gflops']:7.2f} GFLOPs  {s['saved_gb']:.4f} GB  "
              f"{len(s['seen'])} bloques, toda la imagen desde el {full}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
