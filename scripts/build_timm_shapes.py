"""Mide la forma de cada red de timm del catálogo de Explorar y escribe ``src/explore/timm_shapes.json``.

De cada arquitectura, sus bloques en orden: sobre qué rejilla trabajan, con cuántos canales y si tienen
atención entre posiciones. Es lo que dibuja la silueta de *Modelos > Explorar*. Nada se escribe a mano: la red se
construye sin pesos ni memoria (dispositivo ``meta``), los bloques salen de los grupos de capas que declara timm
(``group_matcher``, los del *layer decay*) y las formas, de pasar una imagen de su tamaño.

    python scripts/build_timm_shapes.py              # todas (unos 2 min con 4 procesos)
    python scripts/build_timm_shapes.py swin_tiny_patch4_window7_224      # enseña solo esas, sin escribir

Si una red no declara grupos se buscan sus listas de bloques. Las que ni así se pueden medir se quedan sin dibujo.
"""
from __future__ import annotations

import json
import math
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from src.explore import catalog  # noqa: E402

WORKERS = 4
#: Two branches of different grids side by side: one outline cannot tell it.
NO_OUTLINE = {"crossvit"}
#: What is not a block: what comes before the first one and after the last.
EDGES = re.compile(r"(^|\.)(stem\w*|patch_embeds?|pos_embed\w*|pos_block|conv_?stem|conv0|conv1|conv1_1|conv2|norm0|bn1|bn2|head\w*|norm\w*|fc\w*|"
                   r"classifier|pre_\w+|in_conv|conv_?head|final_\w+|msfa|neck|base_layer|downsample\w*|downsamp_modules|incre_modules|"
                   r"transition\w*|last_linear|global_pool|Conv2d_\w+)(\.|$)")
#: The block of a network in stages, whatever is under it.
IN_STAGES = re.compile(r"^((?:stages|layers|levels)\.\d+\.(?:blocks\.|transformer_encoder\.)?\d+)(?:\.|$)")
LISTED = re.compile(r"(^|\.)(blocks|transformer_encoder|stages\.\d+)\.\d+$")
#: Attention between positions. Squeeze-excite and the like only weigh channels, and they are called attention too.
ATTENTION = re.compile(r"(Attention|Attn|MHSA|SHSA|SHMA|GPSA|LiteMLA|LambdaLayer)", re.I)
NOT_ATTENTION = re.compile(r"(Eca|Cbam|Split|SelectiveKernel|Pool|ChannelAttn|ChannelAttention|SpatialAttn|SpatialAttention|Gather|Context)", re.I)


def _tensor(out):
    """The tensor of an output; of several, the first one of the single image that went in."""
    if isinstance(out, torch.Tensor):
        return out
    items = list(out.values()) if isinstance(out, dict) else out if isinstance(out, (tuple, list)) else ()
    found = [t for t in map(_tensor, items) if t is not None and t.dim() >= 3]
    return next((t for t in found if t.shape[0] == 1), found[0] if found else None)


def grid_and_channels(shape: tuple[int, ...]) -> tuple[int, int]:
    """Of (B, N, C), (B, C, H, W), (B, H, W, C) or (B, windows, N, C)."""
    if len(shape) == 3:
        return math.isqrt(shape[1]), shape[2]
    _, a, b, c = shape
    if b == c:
        return b, a
    return (a, c) if a == b else (math.isqrt(a * b), c)


def _common(names: list[str]) -> str:
    out = []
    for parts in zip(*(n.split(".")[:-1] for n in names)):
        if len(set(parts)) > 1:
            break
        out.append(parts[0])
    return ".".join(out)


def _container(module: nn.Module) -> bool:
    return isinstance(module, (nn.Sequential, nn.ModuleList))


def _resolve(net: nn.Module, names: list[str]) -> set[str]:
    """The blocks a group of parameters belongs to. A group may be a block, a stage or several loose pieces."""
    path = _common(names)
    module = net.get_submodule(path)
    if not path or (_container(module) and len(names) > 1):
        depth = len(path.split(".")) if path else 0
        parts: dict[str, list[str]] = {}
        for n in names:
            parts.setdefault(".".join(n.split(".")[:depth + 1]), []).append(n)
        return {p for key, group in parts.items() if key not in group for p in _resolve(net, group)}
    if EDGES.search(path):
        return set()
    if found := IN_STAGES.match(path):
        return {found[1]}
    inner = getattr(module, "blocks", getattr(module, "transformer_encoder", None))
    if isinstance(inner, nn.Module) and _container(inner):
        name = "blocks" if hasattr(module, "blocks") else "transformer_encoder"
        return {f"{path}.{name}.{k}" for k, _ in inner.named_children()}
    while path and not re.search(r"(\d|Mixed_\w+)$", path):       # a piece of a block: the block
        path = path.rpartition(".")[0]
    return {path} if path else set()


def block_paths(net: nn.Module) -> set[str]:
    from timm.models._manipulate import group_with_matcher
    if hasattr(net, "group_matcher"):
        groups = group_with_matcher(net.named_parameters(), net.group_matcher(coarse=False), reverse=False)
        found = {p for names in groups.values() for p in _resolve(net, names)}
    else:
        found = {path for path, _ in net.named_modules() if LISTED.search(path) and not EDGES.search(path)}
    # One inside another: with several, the outer one is their list; alone, it is a piece of it.
    inside = {p: sum(q.startswith(p + ".") for q in found) for p in found}
    found -= {p for p, n in inside.items() if n > 1}
    return {p for p in found if not any(p.startswith(q + ".") for q in found)}


def has_attention(block: nn.Module) -> bool:
    names = {type(m).__name__ for m in block.modules()}
    if names & {"NextConvBlock"}:                        # what it calls attention is a grouped convolution
        return False
    if names & {"iRMB"}:                                 # EMO has it in the block itself, on in the last stages
        return any(getattr(m, "attn_s", False) for m in block.modules())
    return any(ATTENTION.search(n) and not NOT_ATTENTION.search(n) for n in names)


def shape_of(architecture: str, size: int) -> list[list[int]]:
    """``[blocks, grid, channels, attention]`` of every run of equal blocks, input to output."""
    import timm
    with torch.device("meta"):
        net = timm.create_model(architecture, pretrained=False, num_classes=0).eval()
    seen: list[tuple[int, int, int]] = []
    done: set[str] = set()

    def note(path: str, attention: int):
        def hook(_module, args, out):
            tensor = _tensor(out)
            if tensor is None or path in done:
                return
            done.add(path)
            grid, channels = grid_and_channels(tuple(tensor.shape))
            if "denselayer" in path:                     # its output is only what it adds to all the previous ones
                channels += sum(t.shape[1] for t in (args[0] if isinstance(args[0], (list, tuple)) else args))
            seen.append((grid, channels, attention))
        return hook

    paths = block_paths(net)
    for path in paths:
        block = net.get_submodule(path)
        block.register_forward_hook(note(path, int(has_attention(block))))
    with torch.no_grad():
        net(torch.zeros(1, 3, size, size, device="meta"))
    if not seen:
        raise ValueError(f"no blocks seen of {len(paths)}")
    return [[len(list(run)), *key] for key, run in groupby(seen)]


def measure(what: tuple[str, int]) -> tuple[str, list[list[int]] | None, str]:
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    try:
        return what[0], shape_of(*what), ""
    except Exception as err:                    # any family may refuse in its own way
        return what[0], None, f"{type(err).__name__}: {str(err)[:100]}"


def main(wanted: list[str]) -> int:
    sizes: dict[str, int] = {}
    for m in catalog.models().values():
        if m.family not in NO_OUTLINE:
            sizes.setdefault(m.architecture, m.input)
    todo = [(a, s) for a, s in sizes.items() if not wanted or a in wanted]
    with ProcessPoolExecutor(WORKERS) as pool:
        results = list(pool.map(measure, todo, chunksize=8))
    for name, shape, problem in results:
        if wanted or problem:
            print(f"  {name}: {problem or shape}")
    if not wanted:
        body = ",\n".join(f"{json.dumps(n)}:{json.dumps([sizes[n], s], separators=(',', ':'))}" for n, s, _ in sorted(results) if s)
        catalog.SHAPES_PATH.write_text(f"{{\n{body}\n}}\n", encoding="utf-8")
        print(f"{sum(s is not None for _, s, _ in results)} of {len(results)}; {catalog.SHAPES_PATH.stat().st_size / 1e3:.0f} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
