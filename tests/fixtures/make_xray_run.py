"""Synthetic run with radiograph files (``xray_<EEE>.npz`` and ``step_<EEE>.npz``) that follow
exactly the contract of docs/diseno_radiografia.md, sections 4.1 and 4.2. Nothing is trained and
there is no torch: the arrays come from NumPy.

    python -m tests.fixtures.make_xray_run ROOT [vit|swin|cnn]

``vit`` has attention (``attn_cls``, ``attn_prefix``, ``rollout``, ``query_index``, ``attn_rows``);
``swin`` and ``cnn`` have only the token maps, as the contract says. The radiographs of the sample
are in epochs ``XRAY_EPOCHS`` and those of the step in ``STEP_EPOCHS`` (they differ on purpose);
``epoch_<EEE>.npz`` of the prediction monitor exists in ``MONITOR_EPOCHS``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

STAMP = "08122026_100000"
KINDS = ("vit", "swin", "cnn")
CLASSES = ["benign", "low", "high"]
M, S, B, H, HW = 12, 3, 4, 3, 8            # monitored samples, radiograph samples, blocks, heads, grid side
G_SIDE, KEY_SIDE, BINS, R = 2, 4, 32, 1    # query grid, key grid, histogram bins, rows with attention
POSITIONS = (0, 5, 9)
XRAY_EPOCHS = (1, 3)
STEP_EPOCHS = (2, 3)
MONITOR_EPOCHS = (1, 2, 3)
FOLDER = ("logs", "local", "toydata", "single")


def _events() -> list[dict]:
    def ev(t, **f):
        return {"v": 1, "type": t, "time": 1_800_000_000.0, **f}
    out = [ev("run_start", run_id=STAMP, dataset="toydata", task="multiclass", ordinal=False,
              classes=CLASSES, model="vit_tiny_patch16_224", mode="single", world_size=1,
              select_metric="f1", epochs=3, config={"training": {"epochs": 3}})]
    for ep in range(1, 4):
        out += [ev("epoch_start", epoch=ep, epochs=3),
                ev("epoch_end", epoch=ep, epochs=3, epoch_time_s=1.0, train={"loss": 1.0},
                   val={"loss": 1.0, "f1": 0.2 * ep}, best=0.2 * ep, is_best=True)]
    return out + [ev("run_end", status="completed", total_time_s=2.0)]


def _thumb(k: int) -> np.ndarray:
    """A 64 x 64 picture with one bright disc whose place depends on the sample."""
    y, x = np.mgrid[0:64, 0:64]
    cy, cx = 16 + 12 * k, 40 - 10 * k
    disc = ((y - cy) ** 2 + (x - cx) ** 2) < 14 ** 2
    img = np.stack([x * 3, y * 3, np.full((64, 64), 90)], axis=-1).astype(np.uint8)
    img[disc] = (240, 200, 120)
    return img


def _blob(rng, k: int, strength: float, grid=(HW, HW)) -> np.ndarray:
    """A map of ``grid`` = (h, w) with a bump on the disc of the sample's picture, plus noise. The
    bump sits at the same fraction of the height and width whatever the grid, so a transposed
    reading of a non-square grid puts it in the wrong place."""
    gh, gw = grid
    y, x = np.mgrid[0:gh, 0:gw]
    cy, cx = (16 + 12 * k) / 64 * gh, (40 - 10 * k) / 64 * gw
    return strength * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 4.0) + 0.05 * rng.random((gh, gw))


def key_cells(n: int, key_grid: int = KEY_SIDE) -> int:
    """Cells the keys are added up on along a side of ``n`` patches: the largest divisor of ``n``
    that does not exceed ``key_grid`` (contract 4.1), so each cell groups ``n / cells`` patches."""
    return max(d for d in range(1, min(n, key_grid) + 1) if n % d == 0)


def block_names(kind: str) -> list[str]:
    """Block names as the ``architecture`` event gives them, with the classifier's prefix."""
    if kind == "cnn":
        return ["backbone.layer1.0", "backbone.layer1.1", "backbone.layer2.0", "backbone.layer2.1"]
    if kind == "swin":
        return ["backbone.layers.0.blocks.0", "backbone.layers.0.blocks.1",
                "backbone.layers.1.blocks.0", "backbone.layers.1.blocks.1"]
    return [f"backbone.blocks.{i}" for i in range(B)]


def make_xray_arrays(kind: str = "vit", epoch: int = 1, seed: int = 0,
                     grid: tuple[int, int] = (HW, HW)) -> dict[str, np.ndarray]:
    """The contents of one ``xray_<EEE>.npz`` (section 4.1)."""
    rng = np.random.default_rng(seed + epoch)
    names = block_names(kind)
    gh, gw = grid
    norm = np.zeros((S, B, gh, gw), np.float32)
    change = np.zeros((S, B, gh, gw), np.float32)
    for k in range(S):
        for b in range(B):
            norm[k, b] = _blob(rng, k, 1.0 + b, grid)
            change[k, b] = _blob(rng, k, 0.3 + 0.1 * b, grid)
    if kind == "cnn":
        change[:, 2] = np.nan            # the first block of a stage changes the shape of its input
    out: dict[str, np.ndarray] = {
        "positions": np.array(POSITIONS, np.int64), "blocks": np.array(names),
        "grid": np.array([gh, gw], np.int64),
        "token_norm": norm.astype(np.float16), "token_change": change.astype(np.float16),
    }
    if kind != "vit":
        return out
    attn = np.zeros((S, B, H, gh, gw), np.float32)
    for k in range(S):
        for b in range(B):
            for h in range(H):
                m = _blob(rng, k, 1.0 + h, grid) if h else rng.random((gh, gw))
                attn[k, b, h] = m / m.sum() * 0.9          # the other 10 % goes to the prefix
    roll = np.stack([_blob(rng, k, 2.0, grid) for k in range(S)])
    rs = np.linspace(gh // 4, gh - gh // 4 - 1, G_SIDE).round().astype(np.int64)
    cs = np.linspace(gw // 4, gw - gw // 4 - 1, G_SIDE).round().astype(np.int64)
    qi = np.array([r * gw + c for r in rs for c in cs], np.int64)
    rows = rng.random((R, B, H, len(qi), key_cells(gh), key_cells(gw))).astype(np.float32)
    rows /= rows.sum(axis=(-1, -2), keepdims=True)
    out.update({
        "attn_cls": attn.astype(np.float16), "attn_query": np.array("cls"),
        "attn_prefix": np.full((S, B, H), 0.1, np.float16),
        "rollout": (roll / roll.sum(axis=(-1, -2), keepdims=True)).astype(np.float16),
        "query_index": qi, "attn_rows": rows.astype(np.float16), "heads": np.array(H, np.int64),
    })
    return out


def make_step_arrays(kind: str = "vit", epoch: int = 2, seed: int = 0) -> dict[str, np.ndarray]:
    """The contents of one ``step_<EEE>.npz`` (section 4.2)."""
    rng = np.random.default_rng(seed + 100 + epoch)
    mods: list[tuple[str, str, int]] = [("patch_embed.proj" if kind == "vit" else "conv1",
                                         "Conv2d", -1)]
    for b in range(B):
        if kind == "vit":
            mods += [(f"blocks.{b}.norm1", "LayerNorm", b), (f"blocks.{b}.attn.qkv", "Linear", b),
                     (f"blocks.{b}.attn.proj", "Linear", b), (f"blocks.{b}.norm2", "LayerNorm", b),
                     (f"blocks.{b}.mlp.fc1", "Linear", b), (f"blocks.{b}.mlp.act", "GELU", b),
                     (f"blocks.{b}.mlp.fc2", "Linear", b)]
        else:
            mods += [(f"layer{b // 2 + 1}.{b % 2}.conv1", "Conv2d", b),
                     (f"layer{b // 2 + 1}.{b % 2}.bn1", "BatchNorm2d", b),
                     (f"layer{b // 2 + 1}.{b % 2}.relu", "ReLU", b)]
    mods.append(("head", "Linear", -1))
    n = len(mods)
    act = np.zeros((n, 6), np.float32)
    hist = np.zeros((n, BINS), np.int32)
    for i in range(n):
        x = rng.normal(0.1 * i, 1.0 + 0.1 * i, 4000)
        counts, _ = np.histogram(x, bins=BINS, range=(x.min(), x.max()))
        hist[i] = counts
        act[i] = (x.mean(), x.std(), np.sqrt((x ** 2).mean()), x.min(), x.max(), 0.01 * (i % 5))
    kinds = [k for _, k, _ in mods]
    has_w = np.array([k in ("Linear", "Conv2d", "LayerNorm", "BatchNorm2d") for k in kinds])
    fwd = rng.uniform(0.05, 1.5, n).astype(np.float32)
    block = np.array([b for _, _, b in mods], np.int64)
    # a block's forward is measured around the whole block: more than its leaf modules add up to
    bfwd = np.array([fwd[block == b].sum() * 1.3 for b in range(B)], np.float32)
    bbwd = (bfwd * 2.1).astype(np.float32)
    if kind == "cnn":
        bbwd[0] = np.nan                 # the backward of the first block could not be measured
    # The cost of the statistics (contract 4.2): inside step_ms; a step file of an older capture
    # (the "cnn" kind) does not carry it.
    overhead = 3.0 if kind == "vit" else 0.0
    arrays = {
        "modules": np.array([f"backbone.{m}" if m != "head" else m for m, _, _ in mods]),
        "blocks": np.array(block_names(kind)), "kinds": np.array(kinds), "block": block,
        "act": act, "act_hist": hist,
        "units_off": np.array([0.15 if k in ("GELU", "ReLU") else np.nan for k in kinds], np.float32),
        "grad_rms": rng.uniform(1e-4, 1e-2, n).astype(np.float32),
        "w_rms": np.where(has_w, rng.uniform(0.01, 0.1, n), np.nan).astype(np.float32),
        "wgrad_rms": np.where(has_w, rng.uniform(1e-5, 1e-3, n), np.nan).astype(np.float32),
        "fwd_ms": fwd, "block_fwd_ms": bfwd, "block_bwd_ms": bbwd,
        "step_ms": np.float32(bfwd.sum() + fwd[block < 0].sum() + np.nansum(bbwd) + 7.5 + overhead),
        "timer": np.array("cpu_wall" if kind == "cnn" else "cuda_event"),
        "epoch": np.array(epoch, np.int64), "batch": np.array(10, np.int64),
    }
    if kind == "vit":
        arrays["overhead_ms"] = np.float32(overhead)
    return arrays


def make_xray_run(root: Path, kind: str = "vit", *, grid: tuple[int, int] = (HW, HW), xray_epochs=XRAY_EPOCHS, step_epochs=STEP_EPOCHS,
                  monitor_epochs=MONITOR_EPOCHS) -> Path:
    """Write the run under ``root/logs/...`` and return its ``inspect_<STAMP>`` folder."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    folder = Path(root).joinpath(*FOLDER, "vit_tiny_patch16_224")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"train_{STAMP}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    (folder / f"events_{STAMP}.jsonl").write_text(
        "\n".join(json.dumps(e) for e in _events()) + "\n", encoding="utf-8")
    d = folder / f"inspect_{STAMP}"
    d.mkdir(exist_ok=True)
    rng = np.random.default_rng(5)
    labels = np.arange(M) % 3
    thumbs = np.stack([_thumb(k % 3) for k in range(M)])
    np.savez_compressed(d / "monitor_set.npz", indices=np.arange(M) * 2,
                        targets=np.eye(3, dtype=np.uint8)[labels], thumbs=thumbs,
                        classes=np.array(CLASSES), task=np.array("multiclass"),
                        panel=np.array(POSITIONS, np.int64))
    for ep in monitor_epochs:
        p = rng.random((M, 3)) + 3.0 * np.eye(3)[labels]       # mostly right, so it is not all noise
        np.savez_compressed(d / f"epoch_{ep:03d}.npz",
                            probs=(p / p.sum(axis=1, keepdims=True)).astype(np.float16),
                            loss=np.zeros(M, np.float32), threshold=np.float32(0.5))
    for ep in xray_epochs:
        np.savez_compressed(d / f"xray_{ep:03d}.npz", **make_xray_arrays(kind, ep, grid=grid))
    for ep in step_epochs:
        np.savez_compressed(d / f"step_{ep:03d}.npz", **make_step_arrays(kind, ep))
    return d


if __name__ == "__main__":
    out = make_xray_run(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "vit")
    print(out)
