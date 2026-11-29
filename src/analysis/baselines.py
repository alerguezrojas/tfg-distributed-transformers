"""Reference models for the throughput predictor, and the protocol that compares them.

A reviewer's question: does the three-term model (``src/analysis/throughput_model``) beat
what a simple model gives with the same inputs? Six models, all in seconds per training
image on one GPU, each with a fit and a prediction:

* ``flops``         t = a·F                        (the predictor's former form)
* ``roofline_peak`` t = max(k·F / P, A / BW)       (peaks of the GPU, nothing fitted)
* ``roofline_fit``  t = max(k·F / P, A / BW) / η   (one common efficiency η fitted)
* ``params``        t = c·params
* ``free_ols``      t = a·F + b·A + c0             (ordinary least squares, no physics)
* ``free_ols_spec`` t = a·F/P + b·A/BW + c0       (pooled OLS on the datasheet-normalised features)
* ``three_term``    t = a·F + b·A + d/B            (the predictor's model)

with ``F`` the forward GFLOPs, ``A`` the GB autograd saves per image and ``P``/``BW`` the
GPU's peak compute (GFLOP/s: datasheet FP32 TFLOPS × π, with π the tensor-core speedup measured
on each GPU under another workload) and datasheet DRAM bandwidth (GB/s). Calibration and
validation never share data (two protocols):

* leave one model out, per GPU: fit on the other models of that GPU;
* leave one GPU out: fit on the other GPUs and move the constants to the held-out one by the
  peaks alone (``a`` by the compute ratio, ``b`` and ``c`` by the bandwidth ratio, ``η``
  and ``d`` unchanged). ``free_ols`` has no physics to transfer with, so it is fitted on the
  pooled points of the other GPUs, blind to which GPU they came from; ``free_ols_spec`` pools
  them too but after dividing F by P and A by BW (the datasheet without the per-GPU transfer).

At a single batch size ``three_term`` and ``free_ols`` are the same regression (``d/B`` is the
intercept): they differ only in how they cross to another GPU.

Pure NumPy (no torch, no GPU): unit-testable.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from src.analysis.throughput_model import (
    fit_flops_only, fit_with_overhead, predict_ips, relative_errors, transfer,
)

TRAIN_FLOPS_FACTOR = 3.0      # forward + backward ≈ 3× forward (as in src/performance_model.py)
FLOP_PER_MADD = 2.0           # F counts a multiply-add once; the datasheet peak counts two FLOP
SWEEP_BATCH = 16              # batch of the 512 px sweeps: the same step cost for every point

# (forward GFLOPs, GB autograd saves, parameters in millions) per image at 512 px. F and A are
# the output of scripts/predictor_architecture_study.py (23/11/2026); the parameters are those
# of timm's classifier with 1000 classes.
ARCH_FEATURES_512: dict[str, tuple[float, float, float]] = {
    "vit_small_patch16_224": (31.7, 0.309, 22.1),
    "deit3_small_patch16_224.fb_in22k_ft_in1k": (31.7, 0.347, 22.1),
    "eva02_small_patch14_224.mim_in22k": (43.3, 0.522, 22.0),
    "swin_tiny_patch4_window7_224": (25.5, 0.591, 28.3),
    "convnext_tiny.fb_in22k": (23.3, 0.570, 28.6),
    "resnet50": (21.4, 0.449, 25.6),
    "efficientnet_b0": (2.0, 0.461, 5.3),
    "tf_efficientnetv2_s": (14.9, 0.805, 21.5),
    "vit_base_patch16_224.augreg2_in21k_ft_in1k": (107.0, 0.615, 86.6),
    "efficientnet_b3": (5.0, 0.890, 12.2),
    "convnext_small.fb_in22k": (45.4, 0.910, 50.2),
    "maxvit_tiny_tf_512.in1k": (33.2, 1.877, 31.0),
    "swinv2_tiny_window8_256": (23.7, 0.727, 28.3),
}


@dataclass(frozen=True)
class Point:
    """One measured throughput: a model on a GPU (512 px, AMP, batch ``SWEEP_BATCH``)."""
    gpu: str
    model: str
    flops: float       # forward GFLOPs per image
    saved_gb: float    # GB autograd saves per image
    params_m: float    # millions of parameters
    ips: float         # measured training images per second


@dataclass(frozen=True)
class Datasheet:
    """What the spec sheet says about a GPU."""
    peak_gflops: float   # dense FP32 TFLOPS × π (measured on each GPU, other workload) × 1000
    bw_gbs: float        # DRAM bandwidth


def load_sweep(csv_path: Path, features=ARCH_FEATURES_512, img_size: int = 512,
               batch: int = SWEEP_BATCH) -> list[Point]:
    """The measured points of the benchmark sweep (``train_ips`` of every model with known features)."""
    pts = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["img_size"]) == img_size and int(r["batch"]) == batch and r["model"] in features:
                fl, sv, pm = features[r["model"]]
                pts.append(Point(r["gpu"], r["model"], fl, sv, pm, float(r["train_ips"])))
    return pts


# ── The models ───────────────────────────────────────────────────────────────────────

def _arrays(points):
    return (np.array([p.flops for p in points]), np.array([p.saved_gb for p in points]),
            np.array([p.params_m for p in points]), np.array([p.ips for p in points]))


def roofline_seconds(flops, saved_gb, ds: Datasheet) -> np.ndarray:
    """Seconds per image at the peaks: ``max(compute time, memory time)``."""
    f, s = np.asarray(flops, float), np.asarray(saved_gb, float)
    t_c = TRAIN_FLOPS_FACTOR * FLOP_PER_MADD * f / ds.peak_gflops
    return np.maximum(t_c, s / ds.bw_gbs)


@dataclass(frozen=True)
class Baseline:
    name: str
    fit: Callable[[list[Point], Datasheet], tuple]
    predict: Callable[[tuple, list[Point], Datasheet], np.ndarray]    # images per second
    # constants on another GPU from the peaks alone; None = no physics: pool the points
    transfer: Callable[[tuple, Datasheet, Datasheet], tuple] | None = None
    normalize: bool = False    # features divided by the GPU's peaks (F/P, A/BW) before fitting


def _ratios(src: Datasheet, dst: Datasheet) -> tuple[float, float]:
    return src.peak_gflops / dst.peak_gflops, src.bw_gbs / dst.bw_gbs


def _features(pts):
    return [p.flops for p in pts], [p.saved_gb for p in pts]


# t = a·F
def _fit_flops(pts, ds):
    f, _, _, r = _arrays(pts)
    return (fit_flops_only(f, r),)


def _pred_flops(c, pts, ds):
    f, s = _features(pts)
    return predict_ips(c[0], 0.0, f, s)


def _tr_flops(c, src, dst):
    return (c[0] * _ratios(src, dst)[0],)


# roofline: peak, then with a common efficiency η
def _fit_none(pts, ds):
    return ()


def _pred_roof_peak(c, pts, ds):
    return 1.0 / roofline_seconds(*_features(pts), ds)


def _fit_eta(pts, ds):
    """η = geometric mean of (peak time / measured time): the factor all models miss alike."""
    f, s, _, r = _arrays(pts)
    return (float(np.exp(np.mean(np.log(roofline_seconds(f, s, ds) * r)))),)


def _pred_roof_fit(c, pts, ds):
    return c[0] / roofline_seconds(*_features(pts), ds)


def _tr_same(c, src, dst):
    return c


# t = c·params
def _fit_params(pts, ds):
    _, _, m, r = _arrays(pts)
    y = 1.0 / r
    return (float(m @ y / (m @ m)),)


def _pred_params(c, pts, ds):
    return 1.0 / (c[0] * np.array([p.params_m for p in pts]))


def _tr_params(c, src, dst):
    return (c[0] * _ratios(src, dst)[1],)        # weights and optimizer state: memory traffic


# t = a·F + b·A + c0 (c0 = d/B at the sweep's batch)
def _fit_three(pts, ds):
    f, s, _, r = _arrays(pts)
    return fit_with_overhead(f, s, r, np.full(len(r), SWEEP_BATCH))


def _pred_three(c, pts, ds):
    f, s = _features(pts)
    return predict_ips(c[0], c[1], f, s, c[2], SWEEP_BATCH)


def _tr_three(c, src, dst):
    kc, km = _ratios(src, dst)
    a, b = transfer(c[0], c[1], kc, km)
    return a, b, c[2]                           # d is host-side: kept


def _fit_free(pts, ds):
    f, s, _, r = _arrays(pts)
    (a, b, c0), *_ = np.linalg.lstsq(np.c_[f, s, np.ones(len(r))], 1.0 / r, rcond=None)
    return float(a), float(b), float(c0)


def _pred_free(c, pts, ds):
    f, s, _, _ = _arrays(pts)
    return 1.0 / (c[0] * f + c[1] * s + c[2])


BASELINES: tuple[Baseline, ...] = (
    Baseline("flops", _fit_flops, _pred_flops, _tr_flops),
    Baseline("roofline_peak", _fit_none, _pred_roof_peak, _tr_same),
    Baseline("roofline_fit", _fit_eta, _pred_roof_fit, _tr_same),
    Baseline("params", _fit_params, _pred_params, _tr_params),
    Baseline("free_ols", _fit_free, _pred_free, None),
    Baseline("free_ols_spec", _fit_free, _pred_free, None, normalize=True),
    Baseline("three_term", _fit_three, _pred_three, _tr_three),
)


def _normalised(points: list[Point], datasheets: dict[str, Datasheet]) -> list[Point]:
    """Points whose features are F/P and A/BW (×1000, for conditioning): time on any GPU is then
    ``a·F/P + b·A/BW + c0`` with GPU-independent constants."""
    return [Point(p.gpu, p.model, 1e3 * p.flops / datasheets[p.gpu].peak_gflops,
                  1e3 * p.saved_gb / datasheets[p.gpu].bw_gbs, p.params_m, p.ips) for p in points]


# ── Protocols ────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Err:
    gpu: str
    model: str
    rel: float      # predicted / measured − 1 (positive = predicted faster)


def leave_one_model_out(points: list[Point], datasheets: dict[str, Datasheet],
                        base: Baseline) -> list[Err]:
    """Each point predicted by a fit of the other models of its own GPU."""
    out = []
    points = _normalised(points, datasheets) if base.normalize else points
    for gpu in sorted({p.gpu for p in points}):
        own = [p for p in points if p.gpu == gpu]
        for i, held in enumerate(own):
            c = base.fit(own[:i] + own[i + 1:], datasheets[gpu])
            pred = base.predict(c, [held], datasheets[gpu])
            out.append(Err(gpu, held.model, float(relative_errors(pred, held.ips)[0])))
    return out


def leave_one_gpu_out(points: list[Point], datasheets: dict[str, Datasheet],
                      base: Baseline) -> list[Err]:
    """Each GPU predicted by constants calibrated on the others only. With physics, every
    calibration GPU's fit is moved to the target by the datasheets and the predictions are
    averaged geometrically; without it (``transfer is None``) the other GPUs' points are pooled."""
    out = []
    points = _normalised(points, datasheets) if base.normalize else points
    gpus = sorted({p.gpu for p in points})
    for gpu in gpus:
        target = [p for p in points if p.gpu == gpu]
        others = [g for g in gpus if g != gpu]
        if base.transfer is None:
            pooled = [p for p in points if p.gpu != gpu]
            pred = base.predict(base.fit(pooled, datasheets[others[0]]), target, datasheets[gpu])
        else:
            logs = []
            for g in others:
                c = base.fit([p for p in points if p.gpu == g], datasheets[g])
                c = base.transfer(c, datasheets[g], datasheets[gpu])
                logs.append(np.log(base.predict(c, target, datasheets[gpu])))
            pred = np.exp(np.mean(logs, axis=0))
        rel = relative_errors(pred, [p.ips for p in target])
        out += [Err(gpu, p.model, float(e)) for p, e in zip(target, rel)]
    return out


# ── Summary ──────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Summary:
    mae: float      # mean absolute relative error
    p90: float      # 90th percentile of the absolute relative error
    n: int


def summarize(errs: list[Err], gpu: str | None = None) -> Summary:
    a = np.abs([e.rel for e in errs if gpu is None or e.gpu == gpu])
    return Summary(float(a.mean()), float(np.percentile(a, 90)), len(a))
