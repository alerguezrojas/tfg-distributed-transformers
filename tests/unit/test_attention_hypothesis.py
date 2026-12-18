"""The FlashAttention hypothesis of docs/performance_model.md §8, checked against measurements.

On the V100 (sm70) PyTorch cannot use FlashAttention; the attention core goes through the
"efficient" kernel. scripts/attention_backend_study.py measured it alone on both GPUs (18/12/2026,
``docs/research/datos/atencion_*.csv``). These tests pin what those measurements say about the
three-term model: the attention is slow on the V100 and removes the resolution trend of the ViT
residuals, but taking it out of the fit does not lower the error, so the predictor keeps its form.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.performance_model import MODEL_TABLE  # noqa: E402
from test_three_term_throughput import FEATURES_512, FEATURES_V100_18122026  # noqa: E402

DATA = ROOT / "docs/research/datos"
GPUS = {"RTX 3060 Ti": "3060ti", "Tesla V100": "v100"}
# (forward GFLOPs, saved GB) per image of the two 224 px points no other table covers
# (src/model_profile.py on CPU, 18/12/2026).
FEATURES_224_EXTRA = {
    "convnext_tiny.fb_in22k": (4.455, 0.1092),
    "swin_tiny_patch4_window7_224": (4.490, 0.1072),
}
# Global-attention models of the calibration set: (heads, width, patch); all have 12 blocks,
# heads of 64 and one class token.
GLOBAL_ATTENTION = {"vit_tiny": (3, 192, 16), "vit_small": (6, 384, 16), "deit3_small": (6, 384, 16),
                    "eva02_small": (6, 384, 14), "vit_base": (12, 768, 16)}
DEPTH = 12


def _features(model: str, size: int) -> tuple[float, float]:
    if size == 512 and model in FEATURES_512:
        return FEATURES_512[model]
    if (model, size) in FEATURES_V100_18122026:
        return FEATURES_V100_18122026[(model, size)]
    if size == 224 and model in FEATURES_224_EXTRA:
        return FEATURES_224_EXTRA[model]
    spec = MODEL_TABLE[model]
    return spec.gflops_fwd, spec.saved_gb_per_img


def _attention_layers(gpu: str) -> dict[tuple[int, int, int], float]:
    with open(DATA / f"atencion_formas_{GPUS[gpu]}.csv", newline="") as f:
        return {(int(r["batch"]), int(r["heads"]), int(r["n"])): float(r["layer_ms"]) / 1e3
                for r in csv.DictReader(f)}


def _attention(model: str, size: int, batch: int, layers) -> tuple[float, float]:
    """(attention GFLOPs inside F, measured attention seconds) per image; zeros if not global."""
    cfg = next((v for k, v in GLOBAL_ATTENTION.items() if model.startswith(k)), None)
    if cfg is None:
        return 0.0, 0.0
    heads, width, patch = cfg
    n = (size // patch) ** 2 + 1
    return DEPTH * 2 * n * n * width / 1e9, DEPTH * layers[(batch, heads, n)] / batch


def _points(gpu: str):
    layers = _attention_layers(gpu)
    with open(DATA / "throughput_arquitecturas_amp.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["gpu"] == gpu]
    out = []
    for r in rows:
        size, batch = int(r["img_size"]), int(r["batch"])
        flops, saved = _features(r["model"], size)
        f_att, t_att = _attention(r["model"], size, batch, layers)
        out.append((r["model"], size, batch, float(r["train_ips"]), flops, saved, f_att, t_att))
    return out


def _fit(gpu: str, measured_attention: bool):
    """In-sample relative errors (pred/meas − 1) of ``a·F + b·A + d/B`` fitted by least squares
    on 1/ips; with ``measured_attention`` the attention is taken out of F and added as measured."""
    pts = _points(gpu)
    ips = np.array([p[3] for p in pts])
    flops, saved, batch = (np.array([p[i] for p in pts]) for i in (4, 5, 2))
    f_att, t_att = np.array([p[6] for p in pts]), np.array([p[7] for p in pts])
    y = 1 / ips
    if measured_attention:
        flops, y = flops - f_att, y - t_att
    X = np.c_[flops, saved, 1 / batch]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    t = X @ coef + (t_att if measured_attention else 0)
    return pts, (1 / t) / ips - 1


def _vit_median(pts, err, size):
    return float(np.median([e for p, e in zip(pts, err) if p[6] > 0 and p[1] == size]))


def test_v100_has_no_flash_attention_and_its_kernel_is_slow():
    with open(DATA / "atencion_sdpa_v100.csv", newline="") as f:
        v100 = list(csv.DictReader(f))
    with open(DATA / "atencion_sdpa_3060ti.csv", newline="") as f:
        ti = list(csv.DictReader(f))
    assert {r["default"] for r in v100} == {"efficient"}
    assert all(r["flash_ms"] == "" for r in v100)
    assert {r["default"] for r in ti} == {"flash"}
    # At ViT-B 384 px (577 tokens): attention vs GEMM efficiency, ~0.17 on the V100, ~0.58 on the 3060 Ti.
    ratio = lambda r: float(r[f'{r["default"]}_tflops']) / float(r["gemm_tflops"])  # noqa: E731
    at577 = lambda rows: next(r for r in rows if r["n"] == "577")                        # noqa: E731
    assert ratio(at577(v100)) < 0.2
    assert ratio(at577(ti)) > 0.5


def test_measured_attention_flattens_the_v100_resolution_trend():
    """Fitted as usual, the ViT residuals on the V100 go from pessimistic at 224 px to optimistic
    at 512 px; with the attention measured they keep one level at every size."""
    pts, before = _fit("Tesla V100", False)
    _, after = _fit("Tesla V100", True)
    assert _vit_median(pts, before, 224) < -0.10
    assert _vit_median(pts, before, 512) > 0.05
    assert all(-0.15 < _vit_median(pts, after, s) < -0.05 for s in (224, 384, 512))


@pytest.mark.parametrize("gpu, before, after", [("Tesla V100", 0.135, 0.133), ("RTX 3060 Ti", 0.090, 0.104)])
def test_measured_attention_does_not_lower_the_error(gpu, before, after):
    """Mean in-sample error: 13.5 % → 13.3 % on the V100, 9.0 % → 10.4 % on the 3060 Ti. Not
    worth a fourth term that would need its own measurement on every GPU."""
    assert np.mean(np.abs(_fit(gpu, False)[1])) == pytest.approx(before, abs=0.003)
    assert np.mean(np.abs(_fit(gpu, True)[1])) == pytest.approx(after, abs=0.003)
