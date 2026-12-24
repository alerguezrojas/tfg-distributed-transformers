r"""Analytic performance model — predict training time/speedup/memory/cost for
ANY (strategy, model, GPU, n_gpus, dataset, batch, precision) WITHOUT running a
benchmark, from curated hardware/model specs.

This generalizes the benchmark checker (which until now needed a real
benchmark on the target machine) into a closed-form predictor, as requested by
the tutor. The formulas are derived in docs/performance_model.md; the master
equation for a DDP train epoch is:

    T(N, n) = φ · [ max( N/(r_c·n) , N/r_io )  +  (2(n−1)/n · 4P/β)·⌈N/(b·n)⌉ ]
              \____ compute ∥ disk (the slower) ____/   \_____ gradient sync ______/

with parameters estimated from specs:
    r_c  = training throughput of one GPU at the precision: MFU · TFLOPS_fp32 / FLOPs_train
           × π (Tensor-core speedup) in fp32/bf16; three terms (compute + memory traffic +
           fixed cost per step) with AMP
    r_io = disk throughput (img/s), from a disk-type table or a real probe
    β    = all-reduce bus bandwidth (measured per GPU, else derated NVLink/PCIe nominal)
    φ    = NFS penalty (~1.3 on the cluster, 1.0 on local disk)

Pure module: no torch, no GPU, no I/O — fully unit-testable. If a real measured
r_c is available it can be passed in to CALIBRATE (overrides the estimate).
"""
from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

# Language of the notes (docs/web_idiomas.md): a ContextVar read, so the module stays pure.
from src.i18n import fmt_int, is_es, pct as pct_text, tr

# ── Calibration constants (fitted to the real Kaggle 2×T4 measurements) ──────────
# vit_base on a T4, fp32, gave r_c ≈ 26 img/s. With FLOPs_train = 3 × 17.6 GFLOP
# and the T4's 8.1 fp32 TFLOPS that pins MFU = 26·52.8e9/8.1e12 ≈ 0.17.
MFU: float = 0.17                 # model-FLOPs utilization (fraction of peak)
TRAIN_FLOPS_FACTOR: float = 3.0   # forward+backward ≈ 3× forward
BYTES_PER_PARAM_GRAD_OPT: int = 16  # fp32 Adam: 4 (w) + 4 (grad) + 8 (m,v)
# The part of the 16 B that ZeRO-1 (DDP + ZeroRedundancyOptimizer) splits among the GPUs: Adam's
# exp_avg and exp_avg_sq, 2 × 4 B fp32. First principles, no fitted constant. Validated
# out-of-sample (none of the points calibrated it) on 2 × T4 (Kaggle, AMP, DermaMNIST;
# docs/estrategias_t4.md §5, docs/research/datos/estrategias_t4_kaggle.csv): saving DDP → ZeRO-1
# measured 327 MiB with ViT-B (P = 85 804 039; predicted 327.3) and 1 156 / 1 163 / 1 151 MiB with
# ViT-L (P = 303 308 807; predicted 1 157.0) at global batch 32 / 48 / 64.
ADAM_STATE_BYTES_PER_PARAM: int = 8
CUDA_OVERHEAD_GB: float = 0.6     # context + cudnn workspaces
# Fraction of VRAM actually usable for training: PyTorch's caching allocator
# reserves context + workspaces + fragmentation, so you OOM before 100%.
USABLE_VRAM_FRACTION: float = 0.92
# Activation memory is per-model (GB per image), NOT a single per-parameter
# constant: it scales with tokens × hidden_dim × layers, which is not the
# parameter count (a vit_base "weighs" proportionally more in activations than a
# vit_large). The per-image figure (ModelSpec.act_gb_per_img) comes from two real points —
# vit_base = 4.95 GB @ batch 32 on an RTX 3060 Ti, and vit_large = 13.78 GB @ batch 32 on
# a T4 — extended by hidden_dim×layers. Since 29/11/2026 it is only the ANCHOR of the
# by-rule estimate for models without measured saved bytes; the memory of every model that
# has them comes from the saved-bytes fit below (estimate_vram_gb).

# ── Energy calibration ────────────────────────────────────────────────────────────
# Energy is just power × the time we already predict. The only missing term is the
# average power the GPU draws while training; instead of the nameplate TDP (a
# ceiling the GPU rarely reaches), we calibrate the EFFECTIVE average power from the
# project's own `--fn energy` runs (the "potencia media XX W" lines in the logs),
# exactly as MFU was calibrated from real throughput. Two measured facts shape the
# model:
#   1. Power is almost precision-independent (T4 fp32 ≈ 64 W ≈ AMP ≈ 63 W). AMP saves
#      energy by finishing ~4× faster — through TIME, which the model already predicts
#      — not by drawing less power. So power here does NOT vary with precision.
#   2. Eval draws slightly less power than train: see EVAL_POWER_FRACTION.
# Effective power lives on GpuSpec.train_power_w (W per GPU); GpuSpec.power_calibrated
# flags whether it comes from a real measurement (True) or a TDP fallback (False).
# The measured eval/train power ratio VARIES by GPU (T4 ≈ 0.98, V100 0.65, RTX 3060 Ti
# ≈ 0.67) and by model (on the V100, 0.58-0.69 for light models, 0.86-0.93 for Swin-T and
# ViT-B); 0.9 is the default for GPUs without their own GpuSpec.eval_power_fraction. Eval is
# a few % of per-epoch energy when it is compute-bound, but up to ~30 % when the eval time
# sits on the I/O floor (BigEarthNet on a V100).
EVAL_POWER_FRACTION: float = 0.9
# Fraction of nameplate TDP used as the effective-power fallback for GPUs we never
# measured here (datacenter cards on NFS run well below TDP; ~0.65 is a fair middle).
POWER_TDP_FALLBACK_FRACTION: float = 0.65
# Effective per-GPU power of the strategies that split the model, as a fraction of
# train_power_w: linear in the fraction of the step each GPU is busy, busy = m/(m+p−1) (naive
# model parallelism is m = 1). Least-squares fit to the 4 Kaggle 2×T4 runs of 24/11/2026 (ViT-B,
# 512 px, batch 16: model parallel 109.7 W, pipeline m = 2/4/8 118.8/125.0/129.2 W for the 2 GPUs;
# logs/kaggle/panda/{model_parallel,pipeline}/vit_base_patch16_224.augreg2_in21k_ft_in1k/), errors
# ≤0.5 %. Validated out of sample on the pipeline_micro1 runs (m = 16 at batch 16: +0.2 %; m = 8 at
# batch 8: −2.0 %). Above 1 when busy → 1: a half-loaded T4 stays under its 70 W cap and clocks
# higher than the single-GPU reference (64 W). Calibrated on the T4 only.
SPLIT_POWER_BASE: float = 0.664
SPLIT_POWER_SLOPE: float = 0.390
# Naive model parallelism on 2 GPUs (busy 1/2): 0.86 (an older 2×T4 run gave 0.83).
MODEL_PARALLEL_POWER_FRACTION: float = SPLIT_POWER_BASE + SPLIT_POWER_SLOPE / 2
# GPipe: cost of each extra micro-batch in a step (s), on top of the fixed cost per step d of
# the three-term model (which is paid once per step: optimizer, zero_grad, scaler). Least-squares
# fit to the epoch time (train + val) of the pipeline m = 2/4/8 runs above (+4.9/+1.5/−1.5 %);
# validated out of sample on pipeline_micro1 (1-image micro-batches: m = 16 at batch 16, −5.2 %;
# m = 8 at batch 8, −3.3 %), where charging d to every micro-batch erred +19 % and charging it
# once per step −10/−8 %. The VALUE of c is out of sample; the FORM (a cost per micro-batch) was
# chosen after seeing that m = 16 runs slower than m = 8 there. logs/kaggle/panda/pipeline/vit_base_patch16_224.augreg2_in21k_ft_in1k/.
# Calibrated on the T4.
PIPELINE_MICRO_BATCH_COST_S: float = 3.4e-3

# GPU names shared by the TDP and spec tables below.
_T4 = "Tesla T4"
_V100 = "Tesla V100"
_RTX_3060_TI = "RTX 3060 Ti"
_RTX_3090 = "RTX 3090"
_RTX_4090 = "RTX 4090"
_A100_40GB = "A100 40GB"
_A100_80GB = "A100 80GB"

# Nameplate TDP (W) for GPUs whose effective power we did NOT measure here; the
# fallback power is POWER_TDP_FALLBACK_FRACTION × this (so editing the fraction
# propagates instead of hardcoding each value).
_TDP_W: dict[str, float] = {
    _RTX_3090: 350.0, _RTX_4090: 450.0, _A100_40GB: 400.0, _A100_80GB: 400.0,
    "P100": 250.0, "H100": 700.0,
}


def _tdp_fallback_power(name: str) -> float:
    return round(_TDP_W[name] * POWER_TDP_FALLBACK_FRACTION)


# ── Hardware spec tables ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GpuSpec:
    name: str
    fp32_tflops: float       # dense FP32 peak
    tensor_speedup: float    # measured r_c(amp)/r_c(fp32) — Tensor-core gain
    vram_gb: float
    interconnect: str        # "nvlink" | "pcie" (datacenter GPUs prefer NVLink)
    train_power_w: float = 0.0     # effective avg power per GPU during train (W)
    power_calibrated: bool = False  # True = measured here; False = TDP fallback
    mem_bw_gbs: float = 0.0        # DRAM bandwidth from the datasheet (GB/s); 0 = unknown
    # MEASURED all-reduce bus bandwidth between the GPUs of one machine (GB/s, nccl-tests
    # convention, scripts/measure_allreduce.py); 0 = not measured: INTERCONNECT_BW is used.
    allreduce_busbw_gbs: float = 0.0
    # MEASURED eval/train power ratio of this GPU; 0 = not measured: EVAL_POWER_FRACTION is used.
    eval_power_fraction: float = 0.0


# fp32 TFLOPS, the measured/typical Tensor-core speedup π, and the effective average
# training power per GPU (W). The power of T4 / V100 / RTX 3060 Ti is CALIBRATED from
# the project's own `--fn energy` logs (potencia media); the rest are TDP-fallback
# estimates (≈0.65 × nameplate TDP) and flagged power_calibrated=False.
# mem_bw_gbs: DRAM bandwidth of the NVIDIA datasheets (GB/s); the SXM figure where the key
# covers both forms (A100 80GB, H100), consistent with the fp32_tflops of the same row.
GPU_TABLE: dict[str, GpuSpec] = {
    # T4 all-reduce: 2 × T4 on Kaggle, 4.05 GB/s with 64-512 MB messages and 4.01 GB/s with
    # 16 MB, close to DDP's 25 MB buckets (strategies_512 batch, 23/11/2026; docs/research/datos/
    # allreduce_t4_kaggle.csv) — a quarter of the PCIe nominal. Measured with 2 GPUs only.
    _T4:             GpuSpec(_T4, 8.1, 3.8, 16.0, "pcie", train_power_w=64.0, power_calibrated=True, mem_bw_gbs=320.0,
                             allreduce_busbw_gbs=4.05),    # Kaggle: 64 W fp32 ≈ 63 W amp
    # V100 power: median of the train-phase `potencia media` of 8 PANDA trainings at 512 px with AMP
    # on verode21 (26/11/2026, logs/verode/panda/single/*/train_26112026_*; 142-218 W by model).
    # The former 103 W came from sparse eval-phase readings (May 2026) and put the energy of every
    # V100 prediction ~45 % low. Checked out-of-sample on 12 runs of up to 15 epochs at 768-1024 px
    # (26-27/11/2026): 191 W measured (+5 %); those are Swin-family and ViT-B runs only, so they
    # validate the step to higher resolution, not the spread across models.
    # Eval/train 0.65 is the median of the same 8 runs and depends on the model: 0.58-0.69 for the
    # light ones (ViT-S, DeiT-S, ResNet-50, EfficientNets, ConvNeXt-T), 0.86-0.93 for Swin-T and
    # ViT-B (0.89 in the 12 long runs). A per-model fraction is not modelled.
    _V100:           GpuSpec(_V100, 14.0, 3.5, 32.0, "nvlink", train_power_w=181.0, power_calibrated=True, mem_bw_gbs=900.0, eval_power_fraction=0.65),
    "V100-PCIE":     GpuSpec("V100-PCIE", 14.0, 3.5, 32.0, "nvlink", train_power_w=181.0, power_calibrated=True, mem_bw_gbs=900.0, eval_power_fraction=0.65),
    _RTX_3060_TI:    GpuSpec(_RTX_3060_TI, 16.2, 2.54, 8.0, "pcie", train_power_w=180.0, power_calibrated=True, mem_bw_gbs=448.0),   # local: ~180 W (SSD, compute-bound)
    _RTX_3090:      GpuSpec(_RTX_3090, 35.6, 3.5, 24.0, "pcie", train_power_w=_tdp_fallback_power(_RTX_3090), mem_bw_gbs=936.0),
    _RTX_4090:      GpuSpec(_RTX_4090, 82.6, 4.0, 24.0, "pcie", train_power_w=_tdp_fallback_power(_RTX_4090), mem_bw_gbs=1008.0),
    _A100_40GB:     GpuSpec(_A100_40GB, 19.5, 4.0, 40.0, "nvlink", train_power_w=_tdp_fallback_power(_A100_40GB), mem_bw_gbs=1555.0),
    _A100_80GB:     GpuSpec(_A100_80GB, 19.5, 4.0, 80.0, "nvlink", train_power_w=_tdp_fallback_power(_A100_80GB), mem_bw_gbs=2039.0),
    "P100":          GpuSpec("P100", 9.3, 1.0, 16.0, "pcie", train_power_w=_tdp_fallback_power("P100"), mem_bw_gbs=732.0),  # no usable Tensor cores
    "H100":          GpuSpec("H100", 67.0, 5.0, 80.0, "nvlink", train_power_w=_tdp_fallback_power("H100"), mem_bw_gbs=3350.0),
}

# Disk throughput in IMAGES/second (includes TIFF decode + transform), calibrated
# from the real I/O probes: Kaggle SSD ≈ 130 img/s. Override with a real measure.
# "ram": a dataset loaded whole into memory (the MedMNIST .npz; DatasetCard.in_memory) reads no
# file per image, so there is no disk floor. Not fitted: checked out of sample on the 82 MedMNIST
# runs of logs/ (3060 Ti, V100 and T4, 20/12/2026), whose median |epoch-time error| was 366 % with the
# SSD floor and is 18.5 % without it (docs/performance_model.md, section 2, "Dataset en memoria").
DISK_RIO: dict[str, float] = {
    "nvme": 220.0, "ssd": 130.0, "hdd": 45.0, "nfs": 100.0, "ram": math.inf, "unknown": 130.0,
}

# Nominal interconnect bandwidth in bytes/s, used as the all-reduce bus bandwidth when a GPU
# has no measured one (GpuSpec.allreduce_busbw_gbs). Datasheet figures: the measured T4 pair on
# Kaggle sustained a quarter of the PCIe value, so these are optimistic.
INTERCONNECT_BW: dict[str, float] = {
    "nvlink": 300e9, "pcie": 16e9, "ethernet": 0.125e9,  # 1 GbE
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_m: float          # millions of parameters
    gflops_fwd: float        # forward GFLOPs per 224×224 image (multiply-add = 1, see below)
    act_gb_per_img: float    # training activation memory (GB) per image
    calibrated: bool = True  # False = profiled automatically (its time is not calibrated on its own runs)
    # GB that autograd saves for the backward pass of one image (fp32, parameters excluded;
    # src/model_profile.saved_activation_gb). Two uses: the memory-TRAFFIC feature of the
    # three-term throughput model and, times K, the activation term of the fp32 VRAM estimate
    # (estimate_vram_gb). None = not measured: the throughput falls back to the FLOPs-only MFU
    # estimate and the VRAM to ``act_gb_per_img``.
    saved_gb_per_img: float | None = None
    # The same bytes counted under CPU autocast (saved_activation_gb(..., amp=True)): what each
    # operation really keeps in 2 B and what stays in 4 B. The activation term of the AMP/bf16
    # VRAM estimate (K_SAVED_AUTOCAST); None = not measured: AMP falls back to
    # K_SAVED_AMP × saved_gb_per_img.
    saved_amp_gb_per_img: float | None = None


# Curated from timm / the literature (forward GFLOPs at 224²).
# Unit: these are what timm reports as "GMACs" (a multiply-add counts as ONE
# operation; vit_base = 17.6). torch's FlopCounterMode counts a multiply-add as TWO
# (vit_base = 35.1), so src/model_profile.py halves its count to stay in this unit.
# MFU was calibrated against these numbers, so it absorbs the factor 2.
# act_gb_per_img (anchor of the by-rule estimate; the VRAM of these models uses saved_gb_per_img
# since 29/11/2026): ViT family calibrated/scaled from the two measured points
# (base 0.093 from 4.95 GB @ b32 on 3060 Ti; large 0.260 from 13.78 GB @ b32 on
# T4), the others scaled by hidden_dim×layers; resnet/effnet are estimates.
# saved_gb_per_img: measured with src/model_profile.saved_activation_gb(name, 3, 19, 224)
# on 23/11/2026 (CPU, flash attention, parameters excluded).
# saved_amp_gb_per_img: the same with amp=True (CPU autocast, bf16), 19/12/2026.
MODEL_TABLE: dict[str, ModelSpec] = {
    "vit_tiny_patch16_224":  ModelSpec("vit_tiny_patch16_224", 5.7, 1.3, 0.024, saved_gb_per_img=0.0300,
                                    saved_amp_gb_per_img=0.0169),
    "vit_small_patch16_224": ModelSpec("vit_small_patch16_224", 22.0, 4.6, 0.047, saved_gb_per_img=0.0594,
                                    saved_amp_gb_per_img=0.0334),
    "vit_base_patch16_224":  ModelSpec("vit_base_patch16_224", 85.8, 17.6, 0.093, saved_gb_per_img=0.1182,
                                    saved_amp_gb_per_img=0.0664),
    "vit_large_patch16_224": ModelSpec("vit_large_patch16_224", 303.0, 61.6, 0.260, saved_gb_per_img=0.3124,
                                    saved_amp_gb_per_img=0.1758),
    "resnet50":              ModelSpec("resnet50", 25.6, 4.1, 0.100, saved_gb_per_img=0.0863,
                                    saved_amp_gb_per_img=0.0442),
    "efficientnet_b0":       ModelSpec("efficientnet_b0", 5.3, 0.4, 0.060, saved_gb_per_img=0.0885,
                                    saved_amp_gb_per_img=0.0444),
}

# Bytes per parameter when only storing the model (no optimizer), by precision.
_WEIGHT_BYTES = {"fp32": 4, "tf32": 4, "amp": 6, "bf16": 6}  # amp/bf16 keep an fp32 master + fp16 copy


# ── Spec lookup with fuzzy matching ──────────────────────────────────────────────

def _fuzzy(table: dict, name: str | None):
    if not name:
        return None
    n = name.replace("NVIDIA", "").replace("GeForce", "").strip()
    if n in table:
        return table[n]
    # longest-key substring match (so 'A100 80GB' beats 'A100')
    cands = [k for k in table if k.lower() in n.lower() or n.lower() in k.lower()]
    if cands:
        return table[max(cands, key=len)]
    return None


def _gpu_key(name: str) -> str:
    """Comparison key of a GPU name: no vendor words, case, spaces or punctuation."""
    n = name.lower().replace("nvidia", "").replace("geforce", "")
    return "".join(c for c in n if c.isalnum())


# Names the driver reports (torch.cuda.get_device_name) that are NOT the table key: one
# explicit entry per real variant. Anything not listed or equal to a key is unknown, so
# 'RTX 3060' (12 GB) is never taken for 'RTX 3060 Ti' (8 GB) nor 'A100' for a given A100.
_GPU_ALIASES: dict[str, str] = {
    "Tesla V100-PCIE-16GB": _V100, "Tesla V100-PCIE-32GB": _V100,
    "Tesla V100-SXM2-16GB": _V100, "Tesla V100-SXM2-32GB": _V100,
    "Tesla P100": "P100", "Tesla P100-PCIE-16GB": "P100",
    "A100-SXM4-40GB": _A100_40GB, "A100-PCIE-40GB": _A100_40GB,
    "A100-SXM4-80GB": _A100_80GB, "A100-PCIE-80GB": _A100_80GB, "A100 80GB PCIe": _A100_80GB,
    "H100 PCIe": "H100", "H100 80GB HBM3": "H100", "H100 SXM5 80GB": "H100",
}
_GPU_INDEX: dict[str, GpuSpec] = {
    **{_gpu_key(k): v for k, v in GPU_TABLE.items()},
    **{_gpu_key(a): GPU_TABLE[k] for a, k in _GPU_ALIASES.items()},
}


def gpu_spec(name: str | None) -> GpuSpec | None:
    """Spec of a GPU by its name (exact after normalizing, or an explicit alias); ``None`` if
    it is not in the table — the caller must say so instead of guessing a similar card."""
    return _GPU_INDEX.get(_gpu_key(name)) if name else None


def model_spec(name: str | None) -> ModelSpec | None:
    if name and name.lower().startswith("matvit_"):
        # An elastic model or one of its submodels ("matvit_small_patch16_224.ffn25") contains the
        # name of a table ViT, but its FFN is narrower: never take the table entry by substring.
        return None
    return _fuzzy(MODEL_TABLE, name)


# ── Models outside MODEL_TABLE: spec from an automatic profile ───────────────────
# src/model_profile.py measures params and forward FLOPs of any timm model with
# torch's FLOP counter; this pure part turns that profile into a ModelSpec. What a
# FLOP count cannot give is the activation memory per image, so it is ESTIMATED by
# a rule anchored to the two calibrated ViT points (MODEL_TABLE: vit_base 0.093 GB
# @ 17.6 GFLOPs, vit_large 0.260 GB @ 61.6 GFLOPs):
#   * above vit_base: the power law through both points (exponent ≈ 0.82);
#   * below vit_base: exponent 0.5 — at fixed depth a ViT's activations grow with
#     the width d while its FLOPs grow with d², which is the hidden_dim×layers
#     scaling the table uses for vit_tiny/vit_small (the rule reproduces them
#     within 3%). The flatter exponent errs on the side of MORE memory for small
#     models (a straight per-FLOP rule would give vit_tiny 0.007 instead of 0.024);
#   * convolutional backbones keep full-resolution feature maps (+ BatchNorm), so
#     they carry far more activation per FLOP: × the factor that maps the rule onto
#     the resnet50 entry (≈2.2). That entry over-predicts the measured resnet50
#     peaks (logs/*/benchmark, ×1.2–1.5), so the factor is on the safe side.
# Uncalibrated by construction: specs built here carry calibrated=False and
# predict() adds a note saying so.
_ACT_SMALL_MODEL_EXPONENT: float = 0.5
_VIT_BASE = MODEL_TABLE["vit_base_patch16_224"]
_VIT_LARGE = MODEL_TABLE["vit_large_patch16_224"]
_ACT_LARGE_MODEL_EXPONENT: float = (
    math.log(_VIT_LARGE.act_gb_per_img / _VIT_BASE.act_gb_per_img)
    / math.log(_VIT_LARGE.gflops_fwd / _VIT_BASE.gflops_fwd))


def _vit_act_rule(gflops_fwd: float) -> float:
    exp = _ACT_SMALL_MODEL_EXPONENT if gflops_fwd <= _VIT_BASE.gflops_fwd else _ACT_LARGE_MODEL_EXPONENT
    return _VIT_BASE.act_gb_per_img * (gflops_fwd / _VIT_BASE.gflops_fwd) ** exp


CONV_ACTIVATION_FACTOR: float = (MODEL_TABLE["resnet50"].act_gb_per_img
                                 / _vit_act_rule(MODEL_TABLE["resnet50"].gflops_fwd))


def estimate_act_gb_per_img(gflops_fwd: float, convolutional: bool = False) -> float:
    """Activation memory (GB/image) for a model NOT in MODEL_TABLE, by rule.

    See the comment above: power law through the calibrated ViT points, flatter
    (exponent 0.5) below vit_base, × CONV_ACTIVATION_FACTOR for CNN backbones."""
    act = _vit_act_rule(max(gflops_fwd, 1e-6))
    return act * (CONV_ACTIVATION_FACTOR if convolutional else 1.0)


def spec_from_profile(name: str, params_m: float, gflops_fwd: float,
                      convolutional: bool = False,
                      saved_gb_per_img: float | None = None,
                      saved_amp_gb_per_img: float | None = None) -> ModelSpec:
    """ModelSpec for a profiled model: measured params/FLOPs (and, when given, saved
    activation GB, in fp32 and under autocast) + estimated activation memory."""
    return ModelSpec(name, params_m, gflops_fwd,
                     estimate_act_gb_per_img(gflops_fwd, convolutional), calibrated=False,
                     saved_gb_per_img=saved_gb_per_img, saved_amp_gb_per_img=saved_amp_gb_per_img)


# ── Parameter estimators ─────────────────────────────────────────────────────────

def estimate_rc(model: ModelSpec, gpu: GpuSpec, precision: str = "fp32",
                mfu: float = MFU) -> float:
    """Compute throughput r_c (img/s) on ONE GPU, estimated from specs.

    r_c(fp32) = MFU · TFLOPS_fp32 / FLOPs_train ; Tensor precisions multiply by π.
    """
    flops_train = TRAIN_FLOPS_FACTOR * model.gflops_fwd * 1e9
    rc_fp32 = mfu * gpu.fp32_tflops * 1e12 / flops_train
    pi = 1.0 if precision == "fp32" else gpu.tensor_speedup
    return rc_fp32 * pi


def precision_factor(gpu: GpuSpec, precision: str) -> float:
    return 1.0 if precision == "fp32" else gpu.tensor_speedup


# ── Three-term throughput model (amp and fp32) ───────────────────────────────────
# Seconds per training image on ONE GPU (docs/performance_model.md, section 8):
#
#     t = a·F + b·A + d/B
#
# F = forward GFLOPs per image (the MODEL_TABLE unit), A = GB autograd saves per image
# (ModelSpec.saved_gb_per_img), B = images per step on that GPU. a is the inverse of an
# effective compute rate, b of an effective memory rate and d a fixed cost per step
# (kernel launches, optimizer step, Python). The FLOPs-only form (MFU) misses the memory
# term: 193 % mean error across 10 architectures against 10 % with it (leave-one-out).
#
# Fitted with src/analysis/throughput_model.fit_with_overhead on synthetic batches
# (`paravit benchmark`, no I/O), AMP, data in docs/research/datos/throughput_arquitecturas_amp.csv:
#   * RTX 3060 Ti — 10 architectures at 224/384/512 px with batch 16 plus 5 of them at 224 px with
#     batch 8/32/64 (45 points; logs/local/benchmark/benchmark_23112026_{10,16,223}*). The batch
#     sweep pins d: the per-step intercepts measured per model are 12-20 ms, the fit gives 18 ms;
#   * Tesla T4    — 13 architectures at 512 px with batch 16 plus 5 of them at 224 px with
#     batch 8/16/32/64 (33 points; logs/kaggle/benchmark/throughput_t4_{23,24}112026.csv). Per-model
#     intercepts 15-40 ms, the fit gives 20 ms. The former fit (512 px only, d = 24 ms) predicted
#     the 20 new points with 13 % mean error before they were added (out-of-sample);
#   * Tesla V100  — the T4's 33-point design on the V100-PCIE-32GB of VERODE (verode21, 26/11/2026;
#     logs/verode/benchmark/throughput_v100_26112026.csv) plus the 3060 Ti's missing ones: the 10
#     architectures at 384 px and 5 more at 224 px with batch 16, and ViT-Ti/ViT-B at 224 px with batch
#     32/64 (19 points, 18/12/2026; logs/verode/benchmark/throughput_v100_18122026.csv). 52 points:
#     13 % mean error in-sample, 15 % leaving each architecture out; d = 32 ms, almost twice the
#     others (hypothesis, not measured: d is host-side and the node's CPU is older). The former
#     33-point fit (d = 34 ms) predicted the 19 new points with 16.5 % mean error, all but four
#     pessimistic (out-of-sample); ViT-B at 224 px stays ~25 % pessimistic after the refit, a limit
#     of the form, not of the data. Before any V100 fit, the datasheet transfer of the 3060 Ti fit
#     predicted the first measurements with 19 % mean error at 512 px (median ×1.09 too optimistic
#     at batch 16; ×1.46 on the T4) and 36 % at 224 px with batch 8-64.
# These are the AMP (fp16 autocast) coefficients; fp32 has its own (THROUGHPUT_FITS_FP32). bf16 and
# tf32 were not measured (the T4 and V100 have no native bf16) and keep MFU × π.
MIXED_PRECISIONS: tuple[str, ...] = ("amp",)


@dataclass(frozen=True)
class ThroughputFit:
    a_s_per_gflop: float      # compute term
    b_s_per_gb: float         # memory-traffic term
    d_s_per_step: float       # fixed cost per optimizer step


THROUGHPUT_FITS: dict[str, ThroughputFit] = {
    _RTX_3060_TI: ThroughputFit(2.0453e-4, 1.2468e-2, 17.77e-3),
    _T4:          ThroughputFit(3.3620e-4, 3.1241e-2, 20.08e-3),
    _V100:        ThroughputFit(1.1596e-4, 8.9510e-3, 31.67e-3),
}
THROUGHPUT_FITS["V100-PCIE"] = THROUGHPUT_FITS[_V100]      # the same card, by its other table name
# Full precision, same form, fitted on the relative error (scripts/fp32_throughput_study.py report):
#   * RTX 3060 Ti — 8 architectures at 224/384/512 px with batch 4-64 (61 points, 24/12/2026;
#     docs/research/datos/throughput_fp32_determinista_3060ti.csv) with cuDNN in deterministic mode, as
#     a run with a seed trains: 10 % mean error, 12 % leaving each architecture out. That mode slows
#     ResNet-50, which comes out 28 % too fast on average and 74 % at 512 px with batch 4;
#   * Tesla T4    — the fp32 sweep of 24/11/2026 (26 points; logs/kaggle/benchmark/
#     throughput_t4_24112026.csv), not deterministic: 5 % and 7 %. Noisy: ViT-S does not speed up
#     with the batch, so d is not reliable on its own;
#   * Tesla V100  — the fp32 sweep of 26/11/2026 (27 points; logs/verode/benchmark/
#     throughput_v100_26112026.csv), not deterministic: 10 % and 14 %.
# ConvNeXt is in none of them: it is slower than the three fits, on the 3060 Ti mostly because of the
# deterministic kernels of its large depthwise convolutions, on the T4 and the V100 even without them
# (slow_in_fp32: a note in the prediction, and no range).
THROUGHPUT_FITS_FP32: dict[str, ThroughputFit] = {
    _RTX_3060_TI: ThroughputFit(7.4554e-4, 2.7075e-2, 12.58e-3),
    _T4:          ThroughputFit(1.8988e-3, 4.6031e-2, 6.83e-3),
    _V100:        ThroughputFit(4.8286e-4, 1.3264e-2, 18.65e-3),
}
THROUGHPUT_FITS_FP32["V100-PCIE"] = THROUGHPUT_FITS_FP32[_V100]
FITS_BY_PRECISION: dict[str, dict[str, ThroughputFit]] = {"amp": THROUGHPUT_FITS, "fp32": THROUGHPUT_FITS_FP32}
# GPUs without a fit get the reference fit scaled by the datasheets: a by TFLOPS·π, b by DRAM
# bandwidth (d is host-side and kept). On the T4 this transfer was ×1.5 too optimistic (median
# ratio of the 13 models, 1.46), mostly in the memory term, while the relative cost of the
# architectures held within 11 %; so transferred predictions are flagged as uncalibrated.
THROUGHPUT_REFERENCE_GPU: str = _RTX_3060_TI


def slow_in_fp32(model_name: str, precision: str) -> bool:
    """Whether a run in full precision will take clearly longer than predicted (see above)."""
    return precision == "fp32" and model_name.startswith("convnext")


def slow_in_fp32_note() -> str:
    return tr("ConvNeXt in fp32 is slower than this estimate: 1.5 to 2.9 times in trainings on an "
              "RTX 3060 Ti, and 1.1 to 2.9 times in benchmarks on a T4 and a V100. With AMP the "
              "estimate holds.",
              "ConvNeXt en fp32 va más lento que esta estimación: entre 1,5 y 2,9 veces en "
              "entrenamientos en una RTX 3060 Ti, y entre 1,1 y 2,9 en benchmarks en una T4 y una "
              "V100. Con AMP la estimación se cumple.")


def throughput_fit(gpu: GpuSpec, precision: str = "amp") -> tuple[ThroughputFit, bool] | None:
    """``(fit, calibrated)`` for a GPU: its own measured fit, or the reference one transferred by the
    datasheets (``calibrated=False``); ``None`` if it lacks a bandwidth or the precision has no fit."""
    fits = FITS_BY_PRECISION.get(precision)
    if fits is None:
        return None
    own = fits.get(gpu.name)
    if own is not None:
        return own, True
    ref_gpu = GPU_TABLE[THROUGHPUT_REFERENCE_GPU]
    if gpu.mem_bw_gbs <= 0 or gpu.fp32_tflops <= 0:
        return None
    ref = fits[THROUGHPUT_REFERENCE_GPU]
    k_c = (ref_gpu.fp32_tflops * precision_factor(ref_gpu, precision)) / (
        gpu.fp32_tflops * precision_factor(gpu, precision))
    k_m = ref_gpu.mem_bw_gbs / gpu.mem_bw_gbs
    return ThroughputFit(ref.a_s_per_gflop * k_c, ref.b_s_per_gb * k_m, ref.d_s_per_step), False


def three_term_ips(model: ModelSpec, gpu: GpuSpec, batch_per_gpu: int, precision: str = "amp"
                   ) -> tuple[float, bool] | None:
    """``(train img/s on one GPU, calibrated GPU)`` from the three-term model, or ``None``
    when it does not apply (no saved-activation figure for the model, no fit/bandwidth for the GPU,
    or a precision without a fit: bf16, tf32)."""
    if model.saved_gb_per_img is None or model.saved_gb_per_img <= 0:
        return None
    found = throughput_fit(gpu, precision)
    if found is None:
        return None
    fit, calibrated = found
    t = (fit.a_s_per_gflop * model.gflops_fwd + fit.b_s_per_gb * model.saved_gb_per_img
         + fit.d_s_per_step / max(1, batch_per_gpu))
    return 1.0 / t, calibrated


THROUGHPUT_MEASURED = "measured"
THROUGHPUT_THREE_TERM = "three-term"
THROUGHPUT_MFU = "mfu"


def train_throughput(model: ModelSpec, gpu: GpuSpec, precision: str, batch_per_gpu: int,
                     rc_measured: float | None = None) -> tuple[float, str, bool]:
    """Training throughput of ONE GPU at ``precision`` (img/s), with how it was obtained
    (``"measured"`` | ``"three-term"`` | ``"mfu"``) and whether that source is calibrated
    for this GPU. A measured r_c (fp32) wins; amp and fp32 use the three-term model when it
    applies; everything else is the FLOPs-only MFU estimate × π."""
    pi = precision_factor(gpu, precision)
    if rc_measured and rc_measured > 0:
        return pi * rc_measured, THROUGHPUT_MEASURED, True
    tt = three_term_ips(model, gpu, batch_per_gpu, precision)
    if tt is not None:
        return tt[0], THROUGHPUT_THREE_TERM, tt[1]
    return pi * estimate_rc(model, gpu, precision="fp32"), THROUGHPUT_MFU, model.calibrated


def estimate_rio(disk_type: str = "ssd", nfs: bool = False,
                 measured: float | None = None) -> float:
    """Disk throughput r_io (img/s). A measured probe wins; otherwise the table. A dataset held
    in memory ("ram") reads no file, wherever the files came from, so NFS does not apply to it."""
    if measured and measured > 0:
        return measured
    key = "nfs" if nfs and disk_type != "ram" else disk_type
    return DISK_RIO.get(key, DISK_RIO["unknown"])


def estimate_power(gpu: GpuSpec, phase: str = "train") -> float:
    """Effective average power (W) for ONE GPU in the given phase ("train"|"eval").

    Calibrated from the project's logged `potencia media` (GpuSpec.train_power_w);
    eval draws :func:`eval_power_fraction` of train. Power is precision-independent (the
    AMP saving is in TIME, not watts), so precision is not a parameter here."""
    base = gpu.train_power_w if gpu.train_power_w and gpu.train_power_w > 0 else 0.0
    return base * (eval_power_fraction(gpu) if phase == "eval" else 1.0)


def eval_power_fraction(gpu: GpuSpec) -> float:
    """Eval/train power ratio of a GPU: its measured one, or EVAL_POWER_FRACTION."""
    return gpu.eval_power_fraction if gpu.eval_power_fraction > 0 else EVAL_POWER_FRACTION


def eval_power_fraction_for(gpu_name: str | None) -> float:
    """:func:`eval_power_fraction` of a GPU by name; EVAL_POWER_FRACTION if it is unknown."""
    gs = gpu_spec(gpu_name)
    return eval_power_fraction(gs) if gs is not None else EVAL_POWER_FRACTION


def split_power_fraction(strategy: str, n_work: int, micro_batches: int = 1) -> float:
    """Average power per GPU, as a fraction of ``train_power_w``, for the strategies that split
    the model: linear in the fraction of the step each GPU is busy, m/(m+p−1), with naive model
    parallelism as m = 1 (calibrated on 2 × T4; see SPLIT_POWER_BASE)."""
    if strategy not in SPLIT_STRATEGIES or n_work <= 1:
        return 1.0
    m = max(1, micro_batches) if strategy == "pipeline" else 1
    busy = m / (m + n_work - 1)
    return SPLIT_POWER_BASE + SPLIT_POWER_SLOPE * busy


def power_working_gpus(strategy: str, n_gpus: int) -> int:
    """How many GPUs draw power for a strategy. ddp/model-parallel power all the GPUs
    in the run (naive model-parallel keeps both GPUs powered even though the stages
    serialize). single and heterogeneous draw on ONE GPU: in this project's
    heterogeneous strategy the second worker is a CPU, not a GPU, so the GPU-power
    calibration applies to a single GPU (the CPU's wall power is negligible)."""
    if strategy in ("ddp", *SPLIT_STRATEGIES):
        return max(1, n_gpus)
    return 1


def estimate_eval_time_s(model: ModelSpec, gpu: GpuSpec, n_val: int, strategy: str,
                         n_gpus: int, precision: str, disk_type: str = "ssd",
                         nfs: bool = False, rc_measured: float | None = None,
                         rio_measured: float | None = None,
                         rc_at_precision: float | None = None) -> float:
    """Eval-epoch time (s): a forward-only pass over the val split.

    Eval has no backward, so its compute throughput is ≈TRAIN_FLOPS_FACTOR× the train
    r_c (forward is ~1/3 of forward+backward). It still reads the val set from disk, so
    it is max(compute, I/O), and it shards across the GPUs for ddp/heterogeneous.
    ``rc_at_precision`` is the train throughput already at ``precision`` (see
    :func:`train_throughput`); without it, the fp32 r_c × π is used."""
    phi = 1.3 if nfs else 1.0
    if rc_at_precision and rc_at_precision > 0:
        rc_train_p = rc_at_precision
    else:
        rc_train = rc_measured if (rc_measured and rc_measured > 0) else estimate_rc(
            model, gpu, precision="fp32")
        rc_train_p = precision_factor(gpu, precision) * rc_train
    rc_fwd = rc_train_p * TRAIN_FLOPS_FACTOR   # forward-only is ~3× the train rate
    rio = estimate_rio(disk_type, nfs, rio_measured)
    # Only DDP sticks the eval set across the GPUs; for heterogeneous the GPU does the
    # eval (the CPU worker's contribution is negligible), so it does not divide.
    n_eff = n_gpus if strategy == "ddp" else 1
    t_compute = n_val / (rc_fwd * max(1, n_eff))
    t_io = n_val / rio
    return phi * max(t_compute, t_io)


# ── Memory model ─────────────────────────────────────────────────────────────────

# Memory from the bytes autograd saves (docs/performance_model.md, "Memoria con los bytes
# guardados"). Peak = weights+grad+optimizer + K · saved_gb_per_img · batch, where ``K`` is the
# share of the fp32 saved bytes that is really alive at the peak. Each K is the least-squares fit
# on the RELATIVE error over the points of its group (same rule for every precision), with no
# constant term (the free intercept came out at -0.02 GB). The points are PEAKS OF
# ``torch.cuda.max_memory_allocated`` (GB = 1e9 B), docs/research/datos/memoria_bytes_guardados.csv
# (from throughput_*.csv and the June-2026 logs/*/benchmark CSVs): 3060 Ti, T4 and V100 at
# 224/384/512 px, batches 8-128.
K_SAVED_FP32: float = 0.99      # 39 fp32 points, least squares on the relative error (0.9917)
K_SAVED_AMP: float = 0.52       # 93 AMP points of non-window models (mean |error| 5 %)
# Swin and SwinV2 keep ~23 % more under AMP (window partition/roll copies and the LayerNorm/
# softmax of the windows stay fp32); swin_tiny (16 points, 224-512 px) and swinv2_tiny (2 points,
# 512 px) give 0.642 and 0.642 independently (pooled fit of the 18 points: 0.6421). In fp32 they
# follow the common K. maxvit (measured K 0.44, 2 points) is not in this family: it takes the
# common AMP K and is over-predicted by ~23 %.
K_SAVED_AMP_WINDOWED: float = 0.64
# Calibrated on swin_tiny and swinv2_tiny only. swinv2_cr_* and swin_s3_* match the prefixes and
# get this K but were NOT measured; other windowed architectures take the common K.
# hiera_*_abswin_* (and maxvit) are excluded on purpose.
WINDOWED_PREFIXES: tuple[str, ...] = ("swin_", "swinv2")
# AMP/bf16 with the saved bytes counted under autocast (ModelSpec.saved_amp_gb_per_img, 19/12/2026;
# docs/performance_model.md §3.1, "Bajo autocast"; CPU autocast with CUDA's fp32 policy emulated):
# Peak = 16·P + K · saved_amp · batch, with the static term BYTES_PER_PARAM_GRAD_OPT and no fp16
# copy term (both free: 15.8 B/param, K 1.025). One K for every family, Swin included: least squares
# on the relative error over the 109 AMP points of docs/research/datos/memoria_bytes_guardados.csv
# without maxvit (fit 1.0231; mean |error| 1.2 %, max 5.0 %; with K fitted leaving out each family,
# 1.4 % / 5.2 %). Per family the slope is 1.00-1.05: what is saved plus the backward's transient
# buffers. Out-of-sample (docs/research/datos/memoria_autocast_validacion.csv, each configuration
# once): on one GPU (47: real runs of ViT-S, MatViT and XCiT-S, the elastic-cost study, the 1536 px
# V100 probe, ViT-B on a T4) the mean |error| drops from 12.1 % to 3.7 % (max 11.8 %), mostly short
# and more so for small networks (ViT-Ti -2.5 to -11.8 %, not in the calibration); with DDP on 2 × T4
# (8) it goes from 5.7 % to 7.3 %, short in both: what DDP adds is not modelled.
# scripts/memory_autocast_study.py. maxvit gets no autocast figure (saved_activation_gb refuses it:
# its masked attention would keep the N×N matrix in the CPU count, not on the GPU).
K_SAVED_AUTOCAST: float = 1.02


def saved_bytes_factor(model: ModelSpec, precision: str) -> float:
    """K of the memory model: fraction of ``saved_gb_per_img`` alive at the peak."""
    if precision not in ("amp", "bf16"):
        return K_SAVED_FP32
    windowed = model.name.lower().split(".", 1)[0].startswith(WINDOWED_PREFIXES)
    return K_SAVED_AMP_WINDOWED if windowed else K_SAVED_AMP


def uses_saved_memory_model(model: ModelSpec) -> bool:
    """True when :func:`estimate_vram_gb` takes the activations from the measured saved bytes."""
    return model.saved_gb_per_img is not None and model.saved_gb_per_img > 0


def uses_autocast_memory_model(model: ModelSpec, precision: str) -> bool:
    """True when the AMP/bf16 activations come from the bytes saved under autocast."""
    return (precision in ("amp", "bf16") and model.saved_amp_gb_per_img is not None
            and model.saved_amp_gb_per_img > 0)


@dataclass(frozen=True)
class VramTerms:
    """The terms of :func:`estimate_vram_gb` for ONE GPU before dividing by ``stages``."""
    weights_opt_gb: float     # weights + gradients + Adam (ZeRO-1 share), + fp16 copy if counted
    act_gb: float             # activations of the batch
    overhead_gb: float        # CUDA_OVERHEAD_GB on the by-rule path, 0 on the fitted ones
    source: str               # "autocast" | "saved" | "rule"
    k: float | None = None    # K of the saved-bytes paths
    saved_gb: float | None = None  # per-image saved GB those paths multiply
    fp16_copy: bool = False   # the extra 2 B/param fp16 copy is counted


def vram_terms(model: ModelSpec, batch: int, precision: str = "fp32",
               optimizer_shards: int = 1) -> VramTerms:
    """Breakdown of the VRAM estimate (see :func:`estimate_vram_gb`); the CLI and the web show it."""
    p = model.params_m * 1e6
    static_gb = BYTES_PER_PARAM_GRAD_OPT * p / 1e9
    if optimizer_shards > 1:
        static_gb -= (1 - 1 / optimizer_shards) * ADAM_STATE_BYTES_PER_PARAM * p / 1e9
    amp = precision in ("amp", "bf16")
    if uses_autocast_memory_model(model, precision):
        return VramTerms(static_gb, K_SAVED_AUTOCAST * model.saved_amp_gb_per_img * batch, 0.0,
                         "autocast", K_SAVED_AUTOCAST, model.saved_amp_gb_per_img)
    if amp:
        static_gb += 2 * p / 1e9               # extra fp16 copy of weights+grad
    if uses_saved_memory_model(model):
        k = saved_bytes_factor(model, precision)
        return VramTerms(static_gb, k * model.saved_gb_per_img * batch, 0.0, "saved", k,
                         model.saved_gb_per_img, fp16_copy=amp)
    act_gb = model.act_gb_per_img * batch * (0.6 if amp else 1.0)   # half-precision activations
    return VramTerms(static_gb, act_gb, CUDA_OVERHEAD_GB, "rule", fp16_copy=amp)


def estimate_vram_gb(model: ModelSpec, batch: int, precision: str = "fp32",
                     stages: int = 1, optimizer_shards: int = 1) -> float:
    """Peak VRAM (GB) for training: weights+grad+optimizer + activations (+ overhead).

    Under AMP/bf16 with a measured ``saved_amp_gb_per_img`` (the saved bytes counted under
    autocast) the peak is ``16 B · P + K_SAVED_AUTOCAST · saved_amp · batch``: the share of each
    tensor kept in 2 B is measured, not assumed, so one K holds for ViTs, CNNs and Swin. Otherwise,
    with a measured ``saved_gb_per_img`` the activations are ``K · saved · batch`` (see
    :func:`saved_bytes_factor`): that figure grows with the resolution and the architecture, so
    the estimate holds at 1536 px and for CNNs. Without either, the model's per-image figure
    (``act_gb_per_img``, by rule for unmeasured models) × 0.6 under AMP, plus CUDA_OVERHEAD_GB.
    The saved-bytes fits already are the ``max_memory_allocated`` peak, so they add no overhead
    (the CUDA context, 0.3-0.5 GB, is left to USABLE_VRAM_FRACTION).
    ``stages > 1`` (model parallel / pipeline): each GPU holds ~1/stages of the blocks,
    so of the weights, optimizer state and the activations of the batch (GPipe keeps those
    of every micro-batch until the backward); the CUDA overhead is per GPU.
    ``optimizer_shards = N > 1`` (ZeRO-1, DDP only): each GPU keeps 1/N of Adam's state, so the
    peak drops by ``(1 − 1/N) · 8 B · P`` (see ADAM_STATE_BYTES_PER_PARAM); weights and gradients
    stay whole. With 1 (default) the result is the plain one."""
    t = vram_terms(model, batch, precision, optimizer_shards)
    return (t.weights_opt_gb + t.act_gb) / max(1, stages) + t.overhead_gb


def fits_in_memory(model: ModelSpec, gpu: GpuSpec, batch: int,
                   precision: str = "fp32", stages: int = 1, optimizer_shards: int = 1) -> bool:
    """Fits if the estimate is within the *usable* VRAM (not 100% of it)."""
    return (estimate_vram_gb(model, batch, precision, stages, optimizer_shards)
            <= gpu.vram_gb * USABLE_VRAM_FRACTION)


def max_batch(model: ModelSpec, gpu: GpuSpec, precision: str = "fp32",
              cap: int = 512, stages: int = 1, optimizer_shards: int = 1) -> int:
    """Largest power-of-two-ish batch that fits in this GPU's VRAM (0 if none)."""
    b = 1
    best = 0
    while b <= cap:
        if fits_in_memory(model, gpu, b, precision, stages, optimizer_shards):
            best = b
        else:
            break
        b *= 2
    return best


# ── The master time formula, per strategy ────────────────────────────────────────

# DDP all-reduces the fp32 gradients (also under AMP: the parameters and their gradients stay
# fp32). A ring all-reduce over n GPUs moves 2(n−1)/n of those bytes through each link, which is
# what the bus bandwidth measures, so the time per step is 2(n−1)/n · 4P / busbw. The overlap of
# the all-reduce with the backward pass (DDP buckets) is not modelled: this is an upper bound.
GRAD_BYTES_PER_PARAM: int = 4


# Without a measurement the nominal bandwidth is derated by half, which keeps the sync term of
# unmeasured GPUs where it was before 24/11/2026 (8P/β equals a ring of 2 GPUs at β/2). It is
# still optimistic: the measured T4 pair on Kaggle sustains a quarter of the PCIe nominal; such
# predictions carry a note (see predict()).
NOMINAL_ALLREDUCE_DERATE: float = 0.5


def allreduce_bandwidth(gpu: GpuSpec) -> tuple[float, bool]:
    """``(bus bandwidth in bytes/s, measured)`` of an all-reduce between GPUs of this kind in
    one machine: the measured one if any, else the derated nominal one of its interconnect."""
    if gpu.allreduce_busbw_gbs > 0:
        return gpu.allreduce_busbw_gbs * 1e9, True
    nominal = INTERCONNECT_BW["nvlink" if gpu.interconnect == "nvlink" else "pcie"]
    return nominal * NOMINAL_ALLREDUCE_DERATE, False


# Strategies the predictor models (names of src/training/strategies.py) and those that split the
# model across GPUs (each GPU holds 1/n of it).
STRATEGIES: tuple[str, ...] = ("single", "ddp", "model_parallel", "pipeline", "heterogeneous")
SPLIT_STRATEGIES: tuple[str, ...] = ("model_parallel", "pipeline")
DEFAULT_MICRO_BATCHES: int = 4         # --micro-batches default of the pipeline strategy

# Strategies that exist but have no model yet: "no predecir lo que no se puede contrastar" (needs
# measured runs first). ``predict`` returns None for them; the CLI says why.
NOT_MODELLED: dict[str, str] = {
    "fsdp": ("FSDP todavía no está modelado: faltan medidas en GPU (memoria por rank y tiempo con "
             "all-gather y reduce-scatter) con las que contrastar un modelo; no se inventan cifras."),
}

# How each strategy's sync/transfer term is computed, for the CLI and the web to display.
SYNC_FORMULA: dict[str, str] = {
    "single": "— (one GPU)",
    "ddp": "2(n−1)/n · 4P / β · n_batches  (ring all-reduce)",
    "model_parallel": "0.25 · 8P / β · N/b  (activations between stages)",
    "pipeline": "0.25 · 8P / β · N/b  (activations between stages)",
    "heterogeneous": "8P / β_ethernet · n_batches",
}


def allreduce_time(params_m: float, n_gpus: int, busbw: float, n_batches: int) -> float:
    """Ring all-reduce time of the gradients over ``n_batches`` steps (0 with one GPU)."""
    if n_gpus <= 1:
        return 0.0
    grad_bytes = GRAD_BYTES_PER_PARAM * params_m * 1e6
    return 2 * (n_gpus - 1) / n_gpus * grad_bytes / busbw * n_batches


def _sync_time(params_m: float, beta: float, n_batches: int) -> float:
    """Coarse transfer term of the model-parallel and heterogeneous strategies: 8·P bytes per
    batch / bandwidth (their calibration was made with it; DDP uses :func:`allreduce_time`)."""
    p = params_m * 1e6
    return (8 * p / beta) * n_batches


@dataclass
class EpochPrediction:
    time_train_s: float
    speedup: float
    efficiency: float        # speedup / n_gpus
    bottleneck: str          # "compute" | "io" | "sync"
    t_compute_s: float
    t_io_s: float
    t_sync_s: float


def predict_epoch(strategy: str, model: ModelSpec, gpu: GpuSpec, n_gpus: int,
                  n_train: int, batch_per_gpu: int, precision: str,
                  disk_type: str = "ssd", nfs: bool = False,
                  rc_measured: float | None = None,
                  rio_measured: float | None = None,
                  rc_at_precision: float | None = None,
                  micro_batches: int = 1,
                  rc_single: float | None = None) -> EpochPrediction:
    """Train-epoch time + speedup for one strategy, from the master formula.

    ``rc_at_precision`` is one GPU's train throughput already at ``precision`` (see
    :func:`train_throughput`); without it, the fp32 r_c (measured or MFU) × π is used."""
    phi = 1.3 if nfs else 1.0
    if rc_at_precision and rc_at_precision > 0:
        rc_p = rc_at_precision
    else:
        rc = rc_measured if (rc_measured and rc_measured > 0) else estimate_rc(model, gpu, precision="fp32")
        rc_p = precision_factor(gpu, precision) * rc
    rio = estimate_rio(disk_type, nfs, rio_measured)
    beta = INTERCONNECT_BW["nvlink" if gpu.interconnect == "nvlink" else "pcie"]
    busbw, _ = allreduce_bandwidth(gpu)

    def single_epoch(n: int) -> tuple[float, float, float, float]:
        t_compute = n_train / (rc_p * n)
        t_io = n_train / rio
        n_batches = math.ceil(n_train / (batch_per_gpu * n))
        t_sync = allreduce_time(model.params_m, n, busbw, n_batches)
        return phi * (max(t_compute, t_io) + t_sync), t_compute, t_io, t_sync

    t1, *_ = single_epoch(1)
    if rc_single and rc_single > 0:            # the 1-GPU reference at the full batch (pipeline)
        t1 = phi * (max(n_train / rc_single, n_train / rio))

    if strategy == "single":
        t, tc, tio, tsync = single_epoch(1)
    elif strategy == "ddp":
        t, tc, tio, tsync = single_epoch(n_gpus)
    elif strategy == "model_parallel":
        # Naive pipeline: stages serialize, no data-parallel split. Compute is the
        # whole model on the full data (split across devices but sequential), plus
        # a small inter-stage activation transfer ≈ one extra all-reduce-ish term.
        t_compute = n_train / rc_p
        t_io = n_train / rio
        transfer = _sync_time(model.params_m, beta, math.ceil(n_train / batch_per_gpu)) * 0.25
        t = phi * (max(t_compute, t_io) + transfer)
        tc, tio, tsync = t_compute, t_io, transfer
    elif strategy == "pipeline":
        # GPipe with p = n_gpus balanced stages and m micro-batches: each GPU computes 1/p of
        # the model and idles a fraction (p−1)/(m+p−1) of the step (the bubble), so the
        # compute time is the single-GPU one × (m+p−1)/(m·p). rc_p already carries the cost
        # of the extra micro-batches (predict()). Same coarse activation-transfer term as above.
        p_st = max(1, n_gpus)
        m = max(1, micro_batches)
        t_compute = n_train / rc_p * (m + p_st - 1) / (m * p_st)
        t_io = n_train / rio
        transfer = _sync_time(model.params_m, beta, math.ceil(n_train / batch_per_gpu)) * 0.25
        t = phi * (max(t_compute, t_io) + transfer)
        tc, tio, tsync = t_compute, t_io, transfer
    elif strategy == "heterogeneous":
        # Synchronous DDP at the pace of the slowest rank (GPU + a ~50× slower CPU
        # worker). Throughput sum ≈ rc·(1 + 1/50); barrier dominates → ~no gain.
        rc_sum = rc_p * (1 + 1 / 50)
        t_compute = n_train / rc_sum
        t_io = n_train / rio
        n_batches = math.ceil(n_train / (batch_per_gpu * n_gpus))
        t_sync = _sync_time(model.params_m, INTERCONNECT_BW["ethernet"], n_batches)
        t = phi * (max(t_compute, t_io) + t_sync) * 2.0  # gloo/barrier overhead
        tc, tio, tsync = t_compute, t_io, t_sync
    else:
        raise ValueError(f"unknown strategy: {strategy}")

    speedup = t1 / t if t > 0 else 0.0
    eff = speedup / n_gpus if n_gpus else speedup
    # Bottleneck of the parallel part. tc is already wall-clock time in every branch (the
    # data-parallel ones divide by n inside), so it is compared as it is (until 24/11/2026 it was
    # divided by n again, which flagged I/O where compute set the pace).
    if tsync >= max(tc, tio) and strategy in ("ddp", "heterogeneous"):
        bottleneck = "sync"
    elif tio >= tc:
        bottleneck = "io"
    else:
        bottleneck = "compute"
    return EpochPrediction(t, speedup, eff, bottleneck, tc, tio, tsync)


# ── Unified prediction API (what the tutor asked for) ────────────────────────────

@dataclass
class Prediction:
    strategy: str
    model_name: str
    gpu_name: str
    n_gpus: int
    precision: str
    time_per_epoch_train_s: float
    time_total_train_s: float
    speedup: float
    efficiency: float
    bottleneck: str
    vram_per_gpu_gb: float
    fits_in_memory: bool
    recommended_batch: int
    calibrated: bool          # True if a measured r_c/r_io was used
    notes: list[str] = field(default_factory=list)
    # Per-epoch time breakdown (seconds), so callers can show the formula behind it:
    # time/epoch = max(compute, io) + sync. Bottleneck = the dominant term.
    t_compute_s: float = 0.0
    t_io_s: float = 0.0
    t_sync_s: float = 0.0
    batch_per_gpu: int = 0
    # Eval + total time (seconds). time_total covers train+eval, matching what a run
    # and the benchmark report per epoch.
    time_per_epoch_eval_s: float = 0.0
    time_per_epoch_total_s: float = 0.0
    time_total_s: float = 0.0          # total over all epochs (train+eval)
    # Energy = effective power × the time above. avg_power_w is per GPU; power_total_w
    # multiplies by the GPUs actually working. All energies in Wh.
    avg_power_w: float = 0.0           # effective power per GPU during train
    power_total_w: float = 0.0         # × n working GPUs
    energy_train_wh: float = 0.0       # per epoch
    energy_eval_wh: float = 0.0        # per epoch
    energy_per_epoch_wh: float = 0.0   # train + eval, per epoch
    energy_total_wh: float = 0.0       # × epochs (train + eval)
    power_calibrated: bool = False     # power from a real measurement vs TDP fallback
    # Training throughput of one GPU at this precision and where it comes from:
    # "measured" (rc_measured), "three-term" (amp and fp32, section 8) or "mfu".
    train_ips_per_gpu: float = 0.0
    throughput_model: str = THROUGHPUT_MFU
    optimizer_shards: int = 1          # N > 1: ZeRO-1 splits Adam's state among N GPUs (memory only)


def predict(strategy: str, model_name: str, gpu_name: str, n_gpus: int = 1,
            dataset_size: int = 5000, batch: int = 96, precision: str = "fp32",
            epochs: int = 15, disk_type: str = "ssd", nfs: bool = False,
            rc_measured: float | None = None,
            rio_measured: float | None = None,
            val_size: int | None = None,
            model: ModelSpec | None = None,
            micro_batches: int = DEFAULT_MICRO_BATCHES,
            zero1: bool = False) -> Prediction | None:
    """Closed-form prediction for any combination. Returns None for unknown specs.

    ``batch`` is the GLOBAL batch; it is split across the n GPUs for DDP.
    ``dataset_size`` is the train split; ``val_size`` is the val split used for the
    eval-epoch time/energy (defaults to ~0.51× the train split, the BigEarthNet ratio).
    Pass ``rc_measured`` / ``rio_measured`` to calibrate against a real benchmark.
    ``model`` overrides the MODEL_TABLE lookup by name — e.g. a spec built from an
    automatic profile (src/model_profile.py) for a model outside the table.
    ``zero1`` (``distributed.zero_optimizer``) lowers the memory only: Adam's state is split among
    the n GPUs. It is a DDP option: with another strategy it raises ``ValueError`` (a silent
    ignore would hide a misconfigured run). Its time cost (+6-9 % on one machine) is not modelled.
    """
    if zero1 and strategy != "ddp":
        raise ValueError(f"zero1 (ZeRO-1) only applies to the 'ddp' strategy, not '{strategy}'.")
    if model is None:
        model = model_spec(model_name)
    gpu = gpu_spec(gpu_name)
    if model is None or gpu is None:
        return None
    if strategy not in STRATEGIES:
        return None

    batch_per_gpu = max(1, batch // n_gpus) if strategy in ("ddp", "heterogeneous") else batch
    # GPipe runs the model on micro-batches: the throughput is that of the full batch (the fixed
    # cost per step d is paid once per step) plus a small cost per extra micro-batch.
    # ModelParallelViT never makes more micro-batches than images in the batch.
    micro = min(max(1, micro_batches), batch_per_gpu) if strategy == "pipeline" else 1
    rc_p, tp_model, tp_calibrated = train_throughput(model, gpu, precision, batch_per_gpu,
                                                     rc_measured)
    rc_full = None
    if micro > 1:
        rc_full = rc_p
        rc_p = 1 / (1 / rc_full + PIPELINE_MICRO_BATCH_COST_S * (micro - 1) / batch_per_gpu)
    ep = predict_epoch(strategy, model, gpu, n_gpus, dataset_size, batch_per_gpu,
                       precision, disk_type, nfs, rc_measured, rio_measured,
                       rc_at_precision=rc_p, micro_batches=micro, rc_single=rc_full)

    # Eval-epoch time (forward-only over the val split) → total epoch = train + eval.
    n_val = int(val_size) if val_size and val_size > 0 else round(dataset_size * 0.51)
    t_eval = estimate_eval_time_s(model, gpu, n_val, strategy, n_gpus, precision,
                                  disk_type, nfs, rc_measured, rio_measured,
                                  rc_at_precision=rc_p)
    t_total_epoch = ep.time_train_s + t_eval

    # Energy = effective power × time. Power per GPU is calibrated (or a TDP fallback);
    # the working-GPU count scales it for distributed strategies. Naive model parallelism
    # keeps every GPU powered but idling between stages, so each draws less (split_power_fraction).
    n_work = power_working_gpus(strategy, n_gpus)
    mp = split_power_fraction(strategy, n_work, micro)
    p_train = estimate_power(gpu, "train") * mp
    p_eval = estimate_power(gpu, "eval") * mp
    power_total = p_train * n_work
    e_train_wh = power_total * ep.time_train_s / 3600.0
    e_eval_wh = (p_eval * n_work) * t_eval / 3600.0
    e_epoch_wh = e_train_wh + e_eval_wh

    stages = n_gpus if strategy in SPLIT_STRATEGIES else 1
    shards = n_gpus if zero1 and n_gpus > 1 else 1
    vram = estimate_vram_gb(model, batch_per_gpu, precision, stages, shards)
    # Use the SAME usable-VRAM threshold (0.92) as max_batch/fits_in_memory, so the
    # `fits` flag, the OOM note and the recommended batch never contradict each other.
    fits = fits_in_memory(model, gpu, batch_per_gpu, precision, stages, shards)
    rec_b = max_batch(model, gpu, precision, stages=stages, optimizer_shards=shards)

    notes: list[str] = []
    if strategy == "model_parallel":
        notes.append(tr("Model parallelism does not accelerate (≈1×); it exists to fit "
                        "models too big for one GPU.",
                        "El paralelismo de modelo no acelera (≈1×); sirve para que quepan "
                        "modelos demasiado grandes para una GPU."))
    if strategy in SPLIT_STRATEGIES and n_gpus > 2:
        notes.append(tr("The implementation (ModelParallelViT) splits the model into 2 stages; "
                        "{n} stages is the formula only, not something it can run.",
                        "La implementación (ModelParallelViT) parte el modelo en 2 etapas; {n} "
                        "etapas es solo la fórmula, no algo que pueda ejecutar.", n=n_gpus))
    if strategy == "pipeline":
        notes.append(tr("GPipe with {n} stages and {m} micro-batches: each GPU idles {b} of the "
                        "step (bubble). Balanced stages assumed; time and power calibrated on "
                        "2 × T4 only.",
                        "GPipe con {n} etapas y {m} micro-batches: cada GPU está parada el {b} del "
                        "paso (burbuja). Se suponen etapas equilibradas; tiempo y potencia "
                        "calibrados solo en 2 × T4.", n=n_gpus, m=micro,
                        b=pct_text(f"{100 * ((n_gpus - 1) / (micro + n_gpus - 1)):.0f}")))
    if strategy in SPLIT_STRATEGIES and n_gpus > 1 and (gpu.name != _T4 or precision != "amp"):
        notes.append(tr("The split strategies' power (and the pipeline's cost per micro-batch) "
                        "are calibrated on 2 × Tesla T4 with AMP only; here they are extrapolated.",
                        "La potencia de las estrategias con el modelo partido (y el coste del "
                        "pipeline por micro-batch) está calibrada solo en 2 × Tesla T4 con AMP; "
                        "aquí se extrapola."))
    if shards > 1:
        saved = (1 - 1 / shards) * ADAM_STATE_BYTES_PER_PARAM * model.params_m * 1e6 / 1e9
        notes.append(tr("ZeRO-1: Adam's state is split among {n} GPUs, which saves {s:.2f} GB per "
                        "GPU (validated on 2 × T4, ±0.5 %). Its time cost (+6-9 % measured on one "
                        "machine) is not modelled.",
                        "ZeRO-1: el estado de Adam se reparte entre {n} GPU, lo que ahorra "
                        "{s:.2f} GB por GPU (validado en 2 × T4, ±0,5 %). Su coste en tiempo "
                        "(+6-9 % medido en una sola máquina) no se modela.", n=shards, s=saved))
    if strategy == "heterogeneous":
        notes.append(tr("Synchronous DDP runs at the pace of the slowest worker (the CPU); "
                        "imbalanced hardware penalizes.",
                        "El DDP síncrono avanza al ritmo del worker más lento (la CPU); el "
                        "hardware desequilibrado penaliza."))
    if not fits:
        usable = gpu.vram_gb * USABLE_VRAM_FRACTION
        notes.append(tr("OOM: needs ~{v:.1f} GB but only ~{u:.1f} GB of the {t:.0f} GB is usable "
                        "(PyTorch reserves ~8%). Largest batch that fits: {b}.",
                        "OOM: necesita ~{v:.1f} GB pero solo ~{u:.1f} GB de los {t:.0f} GB son "
                        "utilizables (PyTorch reserva ~8 %). Mayor batch que cabe: {b}.",
                        v=vram, u=usable, t=gpu.vram_gb, b=rec_b))
    if not model.calibrated:
        if uses_saved_memory_model(model):
            mem_src = tr("not calibrated on its own runs; activation memory from the measured "
                         "saved bytes (fitted on 3 GPUs, 224-512 px: error ≈ 5 % there, ≈ 10 % "
                         "at 1536 px)",
                         "no calibrado con runs propios; memoria de activaciones a partir de los "
                         "bytes guardados medidos (ajustada en 3 GPU, 224-512 px: error ≈ 5 % "
                         "ahí, ≈ 10 % a 1536 px)")
        else:
            mem_src = tr("activation memory estimated, not calibrated — treat VRAM/OOM as a rough "
                         "estimate",
                         "memoria de activaciones estimada, sin calibrar: tomar VRAM/OOM como una "
                         "estimación aproximada")
        notes.append(tr("Model profiled automatically ({p:.1f}M params, {f:.2f} GFLOPs measured); "
                        "{m}.",
                        "Modelo perfilado automáticamente ({p:.1f} M de parámetros, {f:.2f} "
                        "GFLOPs medidos); {m}.", p=model.params_m, f=model.gflops_fwd, m=mem_src))
    if tp_model == THROUGHPUT_MFU and (not model.calibrated or precision in FITS_BY_PRECISION):
        notes.append(tr("Compute throughput from FLOPs only (MFU {mfu}, calibrated on vit_base): "
                        "architectures that move much memory per FLOP (Swin, CNNs, EfficientNet) "
                        "run slower than this, so time and energy are rough.",
                        "Throughput de cómputo calculado solo a partir de los FLOPs (MFU {mfu}, "
                        "calibrado con vit_base): las arquitecturas que mueven mucha memoria por "
                        "FLOP (Swin, CNN, EfficientNet) van más lentas que esto, así que el "
                        "tiempo y la energía son aproximados.", mfu=MFU))
    if tp_model == THROUGHPUT_THREE_TERM and slow_in_fp32(model.name, precision):
        notes.append(slow_in_fp32_note())
    if tp_model == THROUGHPUT_THREE_TERM and not tp_calibrated:
        checked = (tr("the relative cost of architectures holds (~11 % on a T4), the absolute speed may "
                      "be optimistic (×1.5 on a T4)",
                      "el coste relativo de las arquitecturas se mantiene (~11 % en una T4), pero la "
                      "velocidad absoluta puede ser optimista (×1.5 en una T4)")
                   if precision == "amp" else
                   tr("the relative cost of architectures holds (6 % on a T4, 17 % on a V100), the "
                      "absolute speed may be off either way (×1.2 on a T4, ×0.76 on a V100)",
                      "el coste relativo de las arquitecturas se mantiene (6 % en una T4, 17 % en una "
                      "V100), pero la velocidad absoluta puede fallar en los dos sentidos (×1.2 en una "
                      "T4, ×0.76 en una V100)"))
        notes.append(tr("Throughput from the three-term model transferred to {g} by its datasheet "
                        "(TFLOPS, bandwidth), not measured on it: {c}.",
                        "Throughput del modelo de tres términos trasladado a {g} a partir de su ficha "
                        "técnica (TFLOPS, ancho de banda), sin medirlo en esa GPU: {c}.",
                        g=gpu.name, c=checked))
    if strategy == "ddp" and n_gpus > 1:
        _, bw_measured = allreduce_bandwidth(gpu)
        if not bw_measured:
            notes.append(tr("Gradient sync uses a nominal interconnect bandwidth for {g} (not "
                            "measured here, derated ×{d}); the measured T4 pair on Kaggle "
                            "sustained a quarter of its nominal, so the sync time may be "
                            "optimistic. Measure it with scripts/measure_allreduce.py.",
                            "La sincronización de gradientes usa un ancho de banda nominal de "
                            "interconexión para {g} (no medido aquí, reducido ×{d}); el par de T4 "
                            "medido en Kaggle sostuvo una cuarta parte del nominal, así que el "
                            "tiempo de sincronización puede ser optimista. Medirlo con "
                            "scripts/measure_allreduce.py.", g=gpu.name, d=NOMINAL_ALLREDUCE_DERATE))
    if not gpu.power_calibrated:
        notes.append(tr("Energy uses a TDP-fallback power for {g} (≈{w:.0f} W/GPU, not measured "
                        "here) — treat it as a rough estimate.",
                        "La energía usa una potencia de respaldo basada en el TDP para {g} "
                        "(≈{w:.0f} W/GPU, no medida aquí): tomarla como una estimación "
                        "aproximada.", g=gpu.name, w=gpu.train_power_w))
    # When a Tensor-core precision shrinks compute below the disk floor, the epoch goes
    # I/O-bound: time stops dropping and the per-GPU energy stays high. On a RAM-cached
    # dataset (e.g. the demo subset) the real run stays compute-bound and uses roughly
    # half this — flag it so the time/energy are read as a conservative upper bound.
    if precision != "fp32" and ep.bottleneck == "io":
        notes.append(tr("I/O floor active under this precision: if the dataset is RAM-cached "
                        "the real run stays compute-bound and uses ~half this time/energy — "
                        "pass a measured throughput (rc/rio) to calibrate, or disk 'ram' if the "
                        "dataset is loaded whole into memory.",
                        "Límite de E/S activo con esta precisión: si el dataset está en la caché "
                        "de RAM, el run real sigue limitado por cómputo y usa ~la mitad de este "
                        "tiempo y energía; pasar un throughput medido (rc/rio) para calibrar, o "
                        "el disco 'ram' si el dataset se carga entero en memoria."))

    return Prediction(
        strategy=strategy, model_name=model.name, gpu_name=gpu.name, n_gpus=n_gpus,
        precision=precision,
        time_per_epoch_train_s=ep.time_train_s,
        time_total_train_s=ep.time_train_s * epochs,
        speedup=ep.speedup, efficiency=ep.efficiency, bottleneck=ep.bottleneck,
        vram_per_gpu_gb=vram, fits_in_memory=fits, recommended_batch=rec_b,
        calibrated=bool(rc_measured or rio_measured), notes=notes,
        t_compute_s=ep.t_compute_s, t_io_s=ep.t_io_s, t_sync_s=ep.t_sync_s,
        batch_per_gpu=batch_per_gpu,
        time_per_epoch_eval_s=t_eval,
        time_per_epoch_total_s=t_total_epoch,
        time_total_s=t_total_epoch * epochs,
        avg_power_w=p_train, power_total_w=power_total,
        energy_train_wh=e_train_wh, energy_eval_wh=e_eval_wh,
        energy_per_epoch_wh=e_epoch_wh, energy_total_wh=e_epoch_wh * epochs,
        power_calibrated=gpu.power_calibrated,
        train_ips_per_gpu=rc_p, throughput_model=tp_model, optimizer_shards=shards,
    )


# Defaults of :func:`predict` (dataset size, GPUs…), for helpers that need them without repeating them.
_PREDICT_DEFAULTS: dict[str, object] = {name: par.default
                                        for name, par in inspect.signature(predict).parameters.items()
                                        if par.default is not inspect.Parameter.empty}


# ── Joint training of a nested (elastic) model ───────────────────────────────────
# Bytes of DRAM traffic per optimizer step for each parameter that the running width does NOT
# use: its neurons stay in the network, get a zero gradient and are still read and written by
# the GradScaler and AdamW (interpretation; the optimizer was not timed on its own). The cost is
# per step, not per image, and the predictor turns it into seconds with the GPU's bandwidth.
#   * Fitted on the RTX 3060 Ti (15/12/2026, docs/research/datos/costes_elasticos_3060ti.csv):
#     elastic with a fixed width minus the standalone network of that width = 0.242 ms per
#     million inactive parameters (ViT-S batch 32 and ViT-B batch 16, through the origin, largest
#     residual 0.23 ms) x 448 GB/s = 108 bytes.
#   * Validated out of sample on the V100 (18/12/2026, docs/research/datos/costes_elasticos_v100.csv):
#     108 B / 900 GB/s = 0.120 ms per million against 0.140 measured (126 bytes; ViT-B batch 32 and
#     64, ViT-S batch 64): 14 % short on the term, under 1 % of the step, and the same with both
#     batches. ViT-Ti and ViT-S with batch 32 sit on the node's fixed step floor (~42 ms) there.
INACTIVE_PARAM_BYTES: float = 108.0


def inactive_weights_step_s(full: ModelSpec, width: ModelSpec, gpu: GpuSpec) -> float | None:
    """Extra seconds per optimizer step of training ``width`` inside the ``full`` nested network
    instead of as a standalone network: the inactive parameters times ``INACTIVE_PARAM_BYTES``
    over the GPU's DRAM bandwidth. Zero for the full width; ``None`` if the GPU has no bandwidth
    in the table."""
    if gpu.mem_bw_gbs <= 0:
        return None
    inactive = max(full.params_m - width.params_m, 0.0) * 1e6
    return inactive * INACTIVE_PARAM_BYTES / (gpu.mem_bw_gbs * 1e9)


@dataclass(frozen=True)
class JointTrainingPrediction:
    """Expected cost of one epoch of joint training of a nested model (a list of widths)."""
    time_train_s: float                  # Σ p_i · T_i, T_i the epoch at width i inside the full net
    energy_train_wh: float               # Σ p_i · P_i · T_i, P_i the power of all the GPUs
    time_by_width_s: tuple[float, ...]   # T_i, one per spec (inactive weights included)
    inactive_by_width_s: tuple[float, ...]  # x_i: the inactive weights' compute time in T_i
    vram_per_gpu_gb: float               # that of the largest model
    full_model: str
    fits_in_memory: bool
    inactive_modelled: bool = True       # False: x_i = 0 because that case was not measured
    notes: tuple[str, ...] = ()


# The inactive-weights term was measured with one GPU and AMP; DDP runs the same optimizer step on
# every rank. Elsewhere it is left out and said so (pipeline/model parallel split the weights,
# ZeRO-1 splits Adam's state, fp32 has no GradScaler pass).
_INACTIVE_STRATEGIES: tuple[str, ...] = ("single", "ddp")


def _inactive_gap(strategy: str, precision: str, zero1: bool, gpu: GpuSpec) -> str | None:
    """Why the inactive-weights term does not apply to this case (``None``: it applies)."""
    if strategy not in _INACTIVE_STRATEGIES:
        return tr(f"inactive weights not modelled with '{strategy}' (measured with one GPU)",
                  f"pesos inactivos sin modelar con '{strategy}' (medido con una GPU)")
    if precision not in MIXED_PRECISIONS:
        return tr(f"inactive weights not modelled in {precision} (measured with AMP)",
                  f"pesos inactivos sin modelar en {precision} (medido con AMP)")
    if zero1:
        return tr("inactive weights not modelled with ZeRO-1 (Adam's state is split)",
                  "pesos inactivos sin modelar con ZeRO-1 (el estado de Adam está repartido)")
    if gpu.mem_bw_gbs <= 0:
        return tr("inactive weights not modelled: the GPU has no bandwidth in the table",
                  "pesos inactivos sin modelar: la GPU no tiene ancho de banda en la tabla")
    return None


def predict_joint_training(specs: Sequence[ModelSpec], probs: Sequence[float], gpu_name: str,
                           **predict_kwargs) -> JointTrainingPrediction | None:
    """Cost per training epoch of a nested model that draws one width per step with ``probs``.

    Every step runs ONE submodel, so an epoch of N steps spends ``N · p_i`` steps at each width
    and its time is the mean of the TIMES, ``Σ p_i · T_i`` (not the mean of the throughputs,
    which would be a harmonic mean in time and overstate the speed). ``T_i`` is the epoch of
    :func:`predict` for the width-i network with two changes, because it runs inside the full
    one: its compute time gains ``x_i``, what the weights it does not use cost per step
    (:func:`inactive_weights_step_s`) times the steps, inside ``max(compute, I/O)``; and its
    gradient sync is that of the full network (the sliced weights get a full-size gradient,
    zeros included, and DDP reduces all of it). Energy follows the same way. Memory is that of
    the LARGEST model: its weights, gradients and optimizer state are alive at every step.
    ``specs`` must include the full network: the inactive weights are counted against the
    largest spec given. Measured (docs/performance_model.md §10): the mean of the times holds to
    0.2 % on the RTX 3060 Ti and the V100, and ``x_i`` brings the joint step within 1 % from the
    measured standalone steps (the error of ``predict`` itself comes on top).

    ``predict_kwargs`` are those of :func:`predict` (``strategy``, ``n_gpus``, ``dataset_size``,
    ``batch``, ``precision``…). ``None`` if a spec or the GPU is unknown."""
    if len(specs) != len(probs) or not specs:
        raise ValueError("hace falta una probabilidad por cada ModelSpec")
    if any(p < 0 for p in probs) or not math.isclose(sum(probs), 1.0, abs_tol=1e-6):
        raise ValueError(f"las probabilidades deben sumar 1, suman {sum(probs)}")
    strategy = predict_kwargs.pop("strategy", "single")
    gpu = gpu_spec(gpu_name)
    largest = max(range(len(specs)), key=lambda i: specs[i].params_m)
    full = specs[largest]
    # Each width with the full network's parameter count: only the gradient sync and the memory
    # read it (the throughput comes from GFLOPs and saved bytes).
    preds = [predict(strategy, spec.name, gpu_name, model=replace(spec, params_m=full.params_m),
                     **predict_kwargs) for spec in specs]
    if gpu is None or any(p is None for p in preds):
        return None
    kw = {**_PREDICT_DEFAULTS, **predict_kwargs}
    gap = _inactive_gap(strategy, kw["precision"], kw["zero1"], gpu)
    phi = 1.3 if kw["nfs"] else 1.0
    times, extra = [], []
    for spec, q in zip(specs, preds):
        x = 0.0
        if gap is None:
            steps = math.ceil(kw["dataset_size"] / max(q.batch_per_gpu * kw["n_gpus"], 1))
            x = inactive_weights_step_s(full, spec, gpu) * steps
        extra.append(x)
        times.append(phi * (max(q.t_compute_s + x, q.t_io_s) + q.t_sync_s) if x
                     else q.time_per_epoch_train_s)
    return JointTrainingPrediction(
        time_train_s=sum(p * t for p, t in zip(probs, times)),
        energy_train_wh=sum(p * q.power_total_w * t / 3600.0 for p, q, t in zip(probs, preds, times)),
        time_by_width_s=tuple(times), inactive_by_width_s=tuple(extra),
        vram_per_gpu_gb=preds[largest].vram_per_gpu_gb, full_model=full.name,
        fits_in_memory=preds[largest].fits_in_memory, inactive_modelled=gap is None,
        notes=() if gap is None else (gap,))


# ── Quality model: expected best-F1 vs dataset size (empirical prior) ─────────────
# This is the honest counterpart to the time model. It does NOT pretend to predict
# an exact F1 from first principles — that would require training. Instead it is an
# EMPIRICAL PRIOR: anchored to our documented BigEarthNet-S2 runs and extended to
# any dataset fraction with the standard log-linear data-scaling law
#
#     F1_inf(N) = F1_full − k · log10(N_full / N)
#
# (more data → higher F1 with diminishing returns; the same shape used by the
# Hestness/Kaplan data-scaling studies). It is calibrated against TWO real points
# for vit_base — full dataset = 0.68, the 5 000-image subset = 0.55 — which pins
# k ≈ 0.078. Smaller families lose more F1 on little data (steeper k). For families
# we have not run to convergence the confidence is flagged low. The MEASURED
# alternative is the convergence study (LR range test + real mini-training); this
# prior is for planning a run before spending the GPU hours.

N_FULL_TRAIN: int = 237_871   # BigEarthNet-S2 train split (the anchor for N_full)
N_SUBSET_TRAIN: int = 5_000   # the demo subset used across the comparative study

# family → (F1_full, best_epoch, early_stop_epoch, data_sensitivity_k, confidence)
_QUALITY_ANCHORS: dict[str, tuple[float, int, int, float, str]] = {
    "vit_base":     (0.68, 7, 17, 0.078, "high"),    # v1–v4, full ↔ subset both measured
    "vit_small":    (0.64, 8, 18, 0.110, "medium"),
    "vit_tiny":     (0.59, 8, 18, 0.190, "medium"),  # subset 5k ≈ 0.27 measured (Kaggle)
    "vit_large":    (0.69, 7, 16, 0.070, "low"),     # not run to convergence
    "resnet50":     (0.60, 10, 22, 0.130, "low"),
    "efficientnet": (0.56, 9, 20, 0.140, "low"),
}
_CONF_BAND = {"high": 0.020, "medium": 0.035, "low": 0.050}  # ± F1 by confidence


def _quality_family(name: str) -> str:
    n = (name or "").lower()
    for fam in ("vit_base", "vit_small", "vit_tiny", "vit_large", "resnet", "efficientnet"):
        if fam in n:
            return "resnet50" if fam == "resnet" else fam
    if "deit" in n:
        return "vit_base"          # DeiT behaves like ViT
    return "vit_base"


@dataclass
class QualityPrediction:
    model_name: str
    dataset_size: int
    expected_best_f1: float
    best_epoch: int
    early_stop_epoch: int
    confidence: str               # "high" | "medium" | "low"
    band: float                   # ± F1 uncertainty (widens as confidence drops)
    method: str                   # always "empirical-prior" here (vs the study's "measured")
    curve_epochs: list[int] = field(default_factory=list)
    curve_val_f1: list[float] = field(default_factory=list)
    curve_train_f1: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def expected_best_f1(model_name: str, dataset_size: int = N_FULL_TRAIN,
                     calibrated: bool = True) -> tuple[float, str, float]:
    """Empirical-prior best Val F1 for a model on N training images.

    Returns ``(f1, confidence, band)``. Uses the log-linear data-scaling law
    anchored to the documented full-dataset plateau of the model family.
    ``calibrated=False`` (a model profiled automatically, outside MODEL_TABLE) forces
    confidence "low": the family prior (falling back to vit_base) was never run for
    that architecture."""
    fam = _quality_family(model_name)
    f_full, _, _, k, conf = _QUALITY_ANCHORS[fam]
    if not calibrated:
        conf = "low"
    n = max(1, int(dataset_size))
    drop = k * math.log10(max(1.0, N_FULL_TRAIN / n))
    f1 = max(0.0, min(f_full, f_full - drop))
    return round(f1, 3), conf, _CONF_BAND[conf]


def _learning_curve(f_inf: float, best_epoch: int, epochs: list[int]
                    ) -> tuple[list[float], list[float]]:
    """Standard saturating learning curve, normalised to peak f_inf at best_epoch.

    Val rises as f_inf·(1−e^(−t/τ)) (renormalised so val(best_epoch)=f_inf), then
    decays slightly from overfitting. Train rises higher and faster (the gap)."""
    tau = max(1.5, best_epoch / 2.2)
    denom = 1.0 - math.exp(-best_epoch / tau)
    ceil_train = min(0.97, f_inf + 0.22)
    tau_train = tau * 0.7
    val, train = [], []
    for e in epochs:
        if e <= best_epoch:
            v = f_inf * (1.0 - math.exp(-e / tau)) / denom
        else:
            v = max(f_inf * 0.96, f_inf - min(0.03, (e - best_epoch) * 0.0015))
        val.append(round(v, 3))
        train.append(round(ceil_train * (1.0 - math.exp(-e / tau_train)), 3))
    return val, train


_CONF_ES = {"low": "baja", "medium": "media", "high": "alta"}


def predict_quality(model_name: str, dataset_size: int = N_FULL_TRAIN,
                    epochs: int = 30, calibrated: bool = True) -> QualityPrediction | None:
    """Empirical-prior quality estimate (best Val F1 + a learning curve).

    The honest planning counterpart to ``predict``: anchored to documented runs,
    extended to any dataset size by the data-scaling law. Not a measurement — for
    that, run the convergence study. Returns ``None`` for an unknown family only
    in the sense that it always falls back to the ViT-Base prior (so never None
    here, but kept Optional for symmetry with ``predict``).

    Pass ``calibrated=model_spec.calibrated``: for a model profiled automatically the
    prior is that of its nearest family (vit_base when none matches) and the
    confidence is forced to "low" with a note saying so."""
    fam = _quality_family(model_name)
    f_full, best_ep, stop_ep, _k, _conf = _QUALITY_ANCHORS[fam]
    f1, conf, band = expected_best_f1(model_name, dataset_size, calibrated)

    n_show = max(best_ep + 2, min(int(epochs), 40))
    curve_epochs = list(range(1, n_show + 1))
    val, train = _learning_curve(f1, best_ep, curve_epochs)
    stop = min(stop_ep, n_show) if epochs >= stop_ep else min(epochs, n_show)

    frac = dataset_size / N_FULL_TRAIN
    notes = [
        tr("Empirical prior anchored to documented {fam} runs on BigEarthNet-S2; confidence "
           "{conf}.", "Prior empírico anclado a runs documentados de {fam} en BigEarthNet-S2; "
           "confianza {conf}.", fam=fam, conf=_CONF_ES.get(conf, conf) if is_es() else conf),
        tr("Dataset = {n} train images ({p}% of the full {t}).",
           "Dataset = {n} imágenes de entrenamiento ({p} % del total de {t}).",
           n=fmt_int(int(dataset_size)), p=f"{frac*100:.0f}", t=fmt_int(N_FULL_TRAIN)),
    ]
    if not calibrated:
        notes.append(tr("Model outside the curated table: the {fam} prior is the nearest family, "
                        "not a run of this architecture — confidence forced to low.",
                        "Modelo fuera de la tabla de referencia: el prior de {fam} es la familia más "
                        "cercana, no un run de esta arquitectura; confianza forzada a baja.",
                        fam=fam))
    if frac < 0.9:
        notes.append(tr("Smaller dataset lowers the expected F1 (full-set plateau ≈ {f:.2f}).",
                        "Un dataset más pequeño baja el F1 esperado (meseta con el conjunto "
                        "completo ≈ {f:.2f}).", f=f_full))
    notes.append(tr("This is a planning prior, not a measurement — run the convergence study for "
                    "a measured estimate.",
                    "Es un prior de planificación, no una medida: ejecutar el estudio de "
                    "convergencia para obtener una estimación medida."))

    return QualityPrediction(
        model_name=model_name, dataset_size=int(dataset_size),
        expected_best_f1=f1, best_epoch=best_ep,
        early_stop_epoch=stop, confidence=conf, band=band,
        method="empirical-prior",
        curve_epochs=curve_epochs, curve_val_f1=val, curve_train_f1=train,
        notes=notes,
    )
