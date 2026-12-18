"""Cost of the attention core (SDPA) alone, per backend and sequence length, on the local GPU.

Checks the hypothesis of docs/performance_model.md §8: the V100 (sm70) cannot use FlashAttention
in PyTorch, so global attention might cost more than its FLOPs say as the sequence grows. Two modes:

* sweep (default): fwd+bwd in fp16 of ``F.scaled_dot_product_attention`` with ViT-B's shape (12
  heads of 64) at several lengths, with every backend PyTorch has (flash, efficient, math) and the
  one it picks by default, next to a GEMM of the MLP with the same tokens as the reference rate;
* ``--points B:H:N[:d]``: one attention layer (default backend) per shape, the shapes of the
  calibration points of the three-term model (``throughput_arquitecturas_amp.csv``).

    uv run python scripts/attention_backend_study.py --out atencion_sdpa_3060ti.csv
    uv run python scripts/attention_backend_study.py --points 16:6:197 16:12:577 --out atencion_formas_3060ti.csv

``--out`` is a file name inside ``docs/research/datos/``, where the study's data live.

Needs a CUDA GPU. The results and what they mean are in docs/performance_model.md §8.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "math": SDPBackend.MATH,
}
DEFAULT_LENGTHS = [50, 197, 401, 577, 785, 1025]     # ViT/16 at 112, 224, 320, 384, 448, 512 px
HEAD_DIM = 64
DATA = Path(__file__).resolve().parent.parent / "docs" / "research" / "datos"


def output_path(name: str) -> Path:
    """``docs/research/datos/<name>``; any other folder, or a name that is not a CSV, is refused."""
    base = DATA.resolve()
    path = (base / name).resolve()
    if path.parent != base or path.suffix != ".csv":
        raise SystemExit(f"--out must be a CSV file name inside {base}, got {name!r}")
    return path


def time_ms(fn, warmup: int = 10, reps: int = 30) -> float:
    """Median of ``reps`` timings of ``fn`` with CUDA events, after ``warmup`` calls."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def attention_step(batch: int, heads: int, n: int, d: int, backend: str | None = None):
    """fwd+bwd of one SDPA call; ``backend=None`` lets PyTorch choose."""
    shape = (batch, heads, n, d)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.float16, requires_grad=True)
               for _ in range(3))
    grad = torch.randn(shape, device="cuda", dtype=torch.float16)

    def step():
        if backend is None:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            with sdpa_kernel(BACKENDS[backend]):
                out = F.scaled_dot_product_attention(q, k, v)
        out.backward(grad)
        q.grad = k.grad = v.grad = None

    return step


def gemm_step(tokens: int, dim: int, hidden: int):
    """fwd+bwd of the MLP's first linear layer (no bias) on ``tokens`` rows."""
    x = torch.randn(tokens, dim, device="cuda", dtype=torch.float16, requires_grad=True)
    w = torch.randn(hidden, dim, device="cuda", dtype=torch.float16, requires_grad=True)
    grad = torch.randn(tokens, hidden, device="cuda", dtype=torch.float16)

    def step():
        (x @ w.t()).backward(grad)
        x.grad = w.grad = None

    return step


def default_backend(batch: int, heads: int, n: int, d: int) -> str:
    """Backend PyTorch picks for this shape (fp16, no mask, no dropout)."""
    from torch.backends.cuda import (SDPAParams, can_use_efficient_attention,
                                     can_use_flash_attention)
    q = torch.empty(batch, heads, n, d, device="cuda", dtype=torch.float16)
    params = SDPAParams(q, q, q, None, 0.0, False, False)
    if can_use_flash_attention(params):
        return "flash"
    return "efficient" if can_use_efficient_attention(params) else "math"


def sweep(batch: int, heads: int, lengths: list[int]) -> list[dict]:
    """Every backend and a reference GEMM at each length; useful FLOPs: fwd ``4·B·H·N²·d``
    (QKᵀ and AV) and backward twice that."""
    name = torch.cuda.get_device_properties(0).name
    dim = heads * HEAD_DIM
    rows = []
    for n in lengths:
        attn_flops = 3 * 4 * batch * heads * n * n * HEAD_DIM
        gemm_flops = 3 * 2 * batch * n * dim * 4 * dim
        gemm_ms = time_ms(gemm_step(batch * n, dim, 4 * dim))
        row = {"gpu": name, "n": n, "batch": batch, "heads": heads,
               "default": default_backend(batch, heads, n, HEAD_DIM),
               "gemm_ms": round(gemm_ms, 3), "gemm_tflops": round(gemm_flops / gemm_ms / 1e9, 1)}
        for backend in BACKENDS:
            try:
                ms = time_ms(attention_step(batch, heads, n, HEAD_DIM, backend))
                row[f"{backend}_ms"] = round(ms, 3)
                row[f"{backend}_tflops"] = round(attn_flops / ms / 1e9, 1)
            except RuntimeError:            # backend not available on this GPU (flash on sm70)
                row[f"{backend}_ms"] = row[f"{backend}_tflops"] = ""
            torch.cuda.empty_cache()
        rows.append(row)
        print(row, flush=True)
    return rows


def measure_points(points: list[str]) -> list[dict]:
    """One attention layer, default backend, per ``B:H:N[:d]`` shape."""
    name = torch.cuda.get_device_properties(0).name
    rows = []
    for point in points:
        parts = [int(x) for x in point.split(":")]
        batch, heads, n = parts[:3]
        d = parts[3] if len(parts) > 3 else HEAD_DIM
        ms = time_ms(attention_step(batch, heads, n, d))
        rows.append({"gpu": name, "batch": batch, "heads": heads, "n": n, "head_dim": d,
                     "layer_ms": round(ms, 4)})
        print(rows[-1], flush=True)
        torch.cuda.empty_cache()
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS)
    p.add_argument("--points", nargs="+", default=None, help="B:H:N[:d] shapes (default backend)")
    p.add_argument("--out", default="", help="CSV file name, written in docs/research/datos/")
    args = p.parse_args(argv)
    out = output_path(args.out) if args.out else None
    if not torch.cuda.is_available():
        print("needs a CUDA GPU", file=sys.stderr)
        return 1
    props = torch.cuda.get_device_properties(0)
    print(f"# {props.name} sm{props.major}{props.minor} torch {torch.__version__}")
    rows = measure_points(args.points) if args.points else sweep(args.batch, args.heads, args.lengths)
    if out is not None:
        with out.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
