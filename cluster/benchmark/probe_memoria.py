"""Memory and step-time probe at high resolution (batch, AMP, with and without checkpointing).

Measured on the V100 of VERODE on 29/11/2026 (1536 px, batch 8, AdamW, 6 classes) to validate the
saved-bytes memory model out of sample (docs/performance_model.md, section 3.1; result in
docs/research/datos/sonda_memoria_1536_v100.csv).

    srun ... python cluster/benchmark/probe_memoria.py
    python cluster/benchmark/probe_memoria.py --models vit_small_patch16_224 --img-size 1024 --batch 4

Prints one line per (model, checkpointing): peak of ``torch.cuda.max_memory_allocated`` in GiB and
seconds per step (or OOM). It trains on random data: it needs a GPU, no dataset.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEFAULT_MODELS = ["convnext_tiny.fb_in22k", "efficientnet_b0", "swinv2_tiny_window8_256"]


def probe(name: str, ckpt: bool, batch: int, img_size: int, num_classes: int, steps: int, amp: bool):
    import torch

    from src.models.vit import TimmClassifier

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = TimmClassifier(name, num_classes=num_classes, pretrained=False, img_size=img_size).cuda().train()
    m.backbone.set_grad_checkpointing(ckpt)
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    sc = torch.amp.GradScaler(enabled=amp)
    x = torch.randn(batch, 3, img_size, img_size, device="cuda")
    y = torch.randint(0, num_classes, (batch,), device="cuda")
    t = time.time()
    try:
        for i in range(steps):
            if i == 2:                       # the first two steps are warm-up
                torch.cuda.synchronize()
                t = time.time()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = torch.nn.functional.cross_entropy(m(x), y)
            sc.scale(loss).backward()
            sc.step(opt)
            sc.update()
            opt.zero_grad()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"{name:28s} ckpt={ckpt!s:5s} pico {peak:5.1f} GiB  "
              f"{(time.time() - t) / max(1, steps - 2):.2f} s/paso", flush=True)
    except torch.OutOfMemoryError:
        print(f"{name:28s} ckpt={ckpt!s:5s} OOM", flush=True)
    finally:
        del m, opt, x
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=1536)
    ap.add_argument("--num-classes", type=int, default=6)
    ap.add_argument("--steps", type=int, default=6, help="steps per probe (the first 2 are warm-up)")
    ap.add_argument("--fp32", action="store_true", help="no autocast (default: AMP)")
    ap.add_argument("--ckpt", choices=("both", "off", "on"), default="both")
    a = ap.parse_args()
    for name in a.models:
        for ckpt in {"both": (False, True), "off": (False,), "on": (True,)}[a.ckpt]:
            probe(name, ckpt, a.batch, a.img_size, a.num_classes, a.steps, not a.fp32)


if __name__ == "__main__":
    main()
