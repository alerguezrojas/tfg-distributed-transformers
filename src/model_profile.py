"""Automatic model profile — params and forward FLOPs of ANY timm model.

The analytic predictor (src/performance_model.py) only knows the models in its
curated MODEL_TABLE. For any other timm model this module measures what the
predictor needs from the model itself, without training and without a GPU:

* parameter count (millions);
* forward FLOPs per image, counted by ``torch.utils.flop_counter.FlopCounterMode``.

The model is instantiated on the ``meta`` device (shapes only, no weights are
allocated), so even vit_large profiles in a fraction of a second. If a model cannot
be built or run on ``meta`` it falls back to a real CPU instance.

Unit convention: FlopCounterMode counts a multiply-add as 2 FLOPs (vit_base =
35.1 G), but MODEL_TABLE — and timm's own tables — count it as 1 (vit_base = 17.6,
i.e. GMACs). The MFU of the predictor was calibrated against MODEL_TABLE, so the
profile reports the count halved, in the table's unit.

Attention is forced through the "math" SDPA kernel: it decomposes into matmuls the
counter sees (the fused CPU kernel is not counted, which under-counts ViTs by ~4%).

This module imports torch and timm; the predictor itself stays pure and receives
the result as a ModelSpec (``resolve_model_spec``).
"""
from __future__ import annotations

import contextlib
import re
import warnings
from dataclasses import dataclass
from functools import lru_cache

from src.performance_model import MODEL_TABLE, ModelSpec, spec_from_profile

# FlopCounterMode counts a multiply-add as 2 FLOPs; MODEL_TABLE counts it as 1.
_FLOPS_PER_MAC: int = 2
_DEVICES: tuple[str, ...] = ("meta", "cpu")


@dataclass(frozen=True)
class ModelProfile:
    name: str
    params_m: float          # millions of parameters (with this in_chans/num_classes head)
    gflops_fwd: float        # forward GFLOPs per image, multiply-add = 1 (MODEL_TABLE unit)
    n_conv_layers: int       # Conv1d/2d/3d modules (a ViT has 1: the patch embedding)
    img_size: int
    in_chans: int
    num_classes: int
    device: str              # where it was measured: "meta" or "cpu"

    @property
    def convolutional(self) -> bool:
        """Convolutions beyond the patch-embedding stem → a CNN-like backbone."""
        return self.n_conv_layers > 1


def _registered(name: str) -> bool:
    """A timm-based backbone of the registry (``src/models/backbones.py``): HistoEncoder, MatViT…
    Not the ones that load a ``transformers`` model (I-JEPA, ``hf:``): their config and a ViT-H
    would come from the network and the CPU."""
    from src.models.backbones import available_backbones, resolve_backbone
    return name in available_backbones() and resolve_backbone(name).source == "timm"


def _is_known(name: str) -> bool:
    import timm
    return timm.is_model(name) or _registered(name)


def _build(name: str, device: str, in_chans: int, num_classes: int, img_size: int | None):
    """The model as the trainer builds it for a registered backbone (``TimmClassifier`` without
    weights, an elastic one at its full width), the bare timm model otherwise (unchanged)."""
    import timm
    import torch

    if _registered(name):
        from src.models.vit import TimmClassifier
        with torch.device(device):
            model = TimmClassifier(name, num_classes=num_classes, pretrained=False,
                                   in_chans=in_chans, img_size=img_size)
        fix_full_width(model)
        return model
    kwargs = {"pretrained": False, "in_chans": in_chans, "num_classes": num_classes}
    if img_size is not None:
        kwargs["img_size"] = img_size
    with torch.device(device):
        return timm.create_model(name, **kwargs)


def fix_full_width(model) -> None:
    """An elastic model draws a width per training forward: pin it to the full one so that a
    profile measures one model, not a random submodel."""
    set_width = getattr(getattr(model, "backbone", None), "set_width", None)
    if set_width is not None:
        set_width(1.0)


def _count_forward_flops(model, device: str, in_chans: int, img_size: int) -> int:
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode

    x = torch.zeros(1, in_chans, img_size, img_size, device=device)
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        model(x)
    return counter.get_total_flops()


def _measure(name: str, device: str, in_chans: int, num_classes: int,
             img_size: int) -> ModelProfile:
    import torch

    model = _build(name, device, in_chans, num_classes, None).eval()
    try:
        flops = _count_forward_flops(model, device, in_chans, img_size)
    except (AssertionError, RuntimeError, ValueError):
        # Fixed-resolution models (ViT/Swin at 384…) reject other input sizes:
        # rebuild them for the requested resolution.
        model = _build(name, device, in_chans, num_classes, img_size).eval()
        flops = _count_forward_flops(model, device, in_chans, img_size)
    params = sum(p.numel() for p in model.parameters())
    n_conv = sum(isinstance(m, torch.nn.modules.conv._ConvNd) for m in model.modules())
    return ModelProfile(name=name, params_m=params / 1e6,
                        gflops_fwd=flops / _FLOPS_PER_MAC / 1e9, n_conv_layers=n_conv,
                        img_size=img_size, in_chans=in_chans, num_classes=num_classes,
                        device=device)


@lru_cache(maxsize=64)
def profile_model(name: str, in_chans: int = 3, num_classes: int = 1000,
                  img_size: int = 224) -> ModelProfile:
    """Params and forward FLOPs (multiply-add = 1) of a timm model at ``img_size``².

    Tries the meta device first and falls back to CPU. Raises ``ValueError`` if timm
    does not know the model or it cannot be run on either device."""
    if not _is_known(name):
        raise ValueError(f"unknown timm model or registered backbone: {name}")
    errors = []
    for device in _DEVICES:
        try:
            return _measure(name, device, in_chans, num_classes, img_size)
        except Exception as exc:  # any build/forward failure → try the next device
            errors.append(f"{device}: {type(exc).__name__}: {exc}")
    raise ValueError(f"could not profile {name}: " + " | ".join(errors))


_TABLE_IN_CHANS: int = 3     # the curated entries are 3-channel, 224² models
_TABLE_IMG_SIZE: int = 224


# "matvit_small_patch16_224.ffn25" is a registered name whose dot is not a weights tag.
_SUBMODEL_NAME = re.compile(r"^matvit_\w+\.ffn\d+$")


def _base_name(name: str) -> str:
    """Architecture name without the pretrained-weights tag ("vit_base_patch16_224.augreg_in1k");
    the independent submodels of an elastic model (``matvit_*.ffn25``) keep their suffix."""
    name = name.strip()
    return name if _SUBMODEL_NAME.match(name) else name.split(".", 1)[0]


def _table_entry(name: str) -> ModelSpec | None:
    """EXACT MODEL_TABLE lookup (a trailing pretrained tag "name.tag" is dropped).

    Deliberately not ``model_spec()``: that one matches by substring (right for GPU
    names), so "wide_resnet50_2" would silently get resnet50's entry (26M params
    instead of ~69M) and be reported as calibrated."""
    return MODEL_TABLE.get(_base_name(name))


def resolve_model_spec(name: str, in_chans: int = 3, num_classes: int = 19,
                       img_size: int = 224) -> ModelSpec | None:
    """ModelSpec for the predictor: the curated MODEL_TABLE entry when ``name`` IS in
    the table at its 3-channel 224² setup (unchanged behaviour), otherwise a spec built
    from an automatic profile (``calibrated=False``). A table model asked for a
    different ``in_chans`` or ``img_size`` is profiled with them (its table numbers no
    longer apply). Returns None if the model cannot be profiled.

    ``num_classes`` defaults to the 19 BigEarthNet classes the predictor's dataset
    sizes assume; the head is a negligible part of params/FLOPs, so it alone never
    invalidates a table entry."""
    spec = _table_entry(name)
    if spec is not None and in_chans == _TABLE_IN_CHANS and img_size == _TABLE_IMG_SIZE:
        return spec
    try:
        prof = profile_model(_base_name(name), in_chans=in_chans, num_classes=num_classes,
                             img_size=img_size)
    except (ValueError, ImportError):
        return None
    saved = saved_amp = None
    try:        # feature of the three-term throughput model; optional (falls back to MFU)
        saved = round(_saved_gb_at(_base_name(name), in_chans, num_classes, img_size), 4)
        # activation term of the AMP memory estimate; optional (falls back to K_SAVED_AMP)
        saved_amp = round(_saved_gb_at(_base_name(name), in_chans, num_classes, img_size, amp=True), 4)
    except (ValueError, ImportError):
        pass
    return spec_from_profile(prof.name, round(prof.params_m, 2), round(prof.gflops_fwd, 3),
                             convolutional=prof.convolutional, saved_gb_per_img=saved,
                             saved_amp_gb_per_img=saved_amp)


# Above this resolution the saved activations are measured at it and scaled by the pixel
# count: profiling is a real CPU forward that keeps every activation (vit_large at 1024 px
# would hold ~6.5 GB inside the web process). The scaling is near exact for the architectures
# measured here (224 → 512 px: ×5.2 against (512/224)² = 5.22 for every MODEL_TABLE model),
# since flash attention keeps no N×N matrix and convolution maps grow with the pixels.
SAVED_MEASURE_MAX_PX: int = 512


def _saved_gb_at(name: str, in_chans: int, num_classes: int, img_size: int,
                 amp: bool = False) -> float:
    """``saved_activation_gb`` at ``img_size``, measured at ``SAVED_MEASURE_MAX_PX`` and scaled
    by the pixel ratio when the requested size is larger."""
    if img_size <= SAVED_MEASURE_MAX_PX:
        return saved_activation_gb(name, in_chans, num_classes, img_size, amp)
    base = saved_activation_gb(name, in_chans, num_classes, SAVED_MEASURE_MAX_PX, amp)
    return base * (img_size / SAVED_MEASURE_MAX_PX) ** 2


# ── Activation memory saved for the backward pass ────────────────────────────────
# FLOPs alone do not set the training time of every architecture: hierarchical
# transformers (Swin), CNNs and above all depthwise CNNs (EfficientNet) move far more
# memory per FLOP than a ViT. The bytes autograd keeps for the backward pass are a
# direct, GPU-free measure of that traffic. Measured on CPU (meta tensors have no
# storage to count) with one image, fp32. Under AMP part of it is stored in half
# precision (LayerNorm and softmax stay fp32), so "about half" is an ASSUMPTION, not a
# measurement. Attention runs through the flash SDPA kernel, which does not keep the
# N×N attention matrix, like the fused kernels used on the GPU (the "math" kernel
# would keep it and double a ViT's figure at 512 px).
# See docs/performance_model.md, "Arquitecturas distintas de ViT".


class NoFlashAttention(ValueError):
    """The autocast count needs the flash attention kernel (see :func:`_count_saved_bytes`)."""


# CUDA autocast's fp32 policies for the ops whose CPU autocast does nothing (torch 2.15:
# AT_FORALL_FP32 and AT_FORALL_FP32_SET_OPT_DTYPE of ATen/autocast_mode.h, keeping the ops that have
# a kernel on AutocastCUDA and fall through on AutocastCPU). Under CPU autocast a LayerNorm fed bf16
# would save its bf16 input, while on the GPU it saves an fp32 copy (Swin and ConvNeXt, whose norms
# take the output of a linear or a convolution: +12 % and +9 % of saved bytes). Left out on purpose:
# norm.Scalar/norm.ScalarOpt_dim (torch.norm and Tensor.norm go to linalg_vector_norm) and the ops
# that already have an AutocastCPU kernel (prod, cdist, the losses). The lists follow torch 2.15; an
# op missing in another version is skipped (warning), not fatal.
# FP32: the half-precision inputs are cast to fp32 (the op saves the fp32 copy).
_CUDA_FP32_OPS: tuple[str, ...] = (
    "acos", "asin", "cosh", "erfinv", "exp", "expm1", "log", "log10", "log2", "log1p", "reciprocal",
    "rsqrt", "sinh", "tan", "pow.Tensor_Scalar", "pow.Tensor_Tensor", "pow.Scalar", "softplus",
    "layer_norm", "native_layer_norm", "rms_norm", "group_norm", "frobenius_norm.dim",
    "nuclear_norm", "nuclear_norm.dim", "cosine_similarity", "dist", "pdist", "renorm", "logsumexp",
    "upsample_nearest1d", "_upsample_nearest_exact1d", "upsample_nearest2d",
    "_upsample_nearest_exact2d", "upsample_nearest3d", "_upsample_nearest_exact3d",
    "upsample_linear1d", "upsample_bilinear2d", "_upsample_bilinear2d_aa", "upsample_trilinear3d",
    "upsample_bicubic2d", "_upsample_bicubic2d_aa",
)
# FP32_SET_OPT_DTYPE: with a half-precision input and no dtype given, the op runs with dtype=fp32 and
# the input is not copied (a norm saves its input in 2 B and its result in 4 B).
_CUDA_FP32_DTYPE_OPS: tuple[str, ...] = (
    "softmax.int", "log_softmax.int", "cumprod", "cumsum", "linalg_vector_norm", "linalg_matrix_norm",
    "linalg_matrix_norm.str_ord", "sum", "sum.dim_IntList",
)


@contextlib.contextmanager
def _cuda_fp32_policy():
    """CUDA autocast's fp32 policies as AutocastCPU kernels, registered only inside the block. They
    act at the dispatcher, like CUDA's, so they reach the ops a composite function calls inside
    (the norm of ``F.normalize`` in XCiT and SwinV2)."""
    import torch

    low = (torch.bfloat16, torch.float16)
    no_autocast = torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCPU)

    def is_low(a) -> bool:
        return isinstance(a, torch.Tensor) and a.dtype in low

    def up(a):
        if is_low(a):
            return a.float()
        if isinstance(a, (list, tuple)):
            return type(a)(up(b) for b in a)
        return a

    def overload(name: str):
        base, _, over = name.partition(".")
        return getattr(getattr(torch.ops.aten, base), over or "default")

    def fp32_kernel(op):
        def kernel(*args, **kwargs):
            with torch._C._ExcludeDispatchKeyGuard(no_autocast):
                return op(*(up(a) for a in args), **{k: up(v) for k, v in kwargs.items()})
        return kernel

    def dtype_kernel(op):
        names = [a.name for a in op._schema.arguments]
        at = names.index("dtype")

        def kernel(*args, **kwargs):
            given = len(args) > at and args[at] is not None or kwargs.get("dtype") is not None
            if not given and any(is_low(a) for a in args):
                kwargs = {**kwargs, "dtype": torch.float32}
            with torch._C._ExcludeDispatchKeyGuard(no_autocast):
                return op(*args, **kwargs)
        return kernel

    with torch.library._scoped_library("aten", "IMPL") as lib:
        for names, make in ((_CUDA_FP32_OPS, fp32_kernel), (_CUDA_FP32_DTYPE_OPS, dtype_kernel)):
            for name in names:
                try:
                    op = overload(name)
                except AttributeError:
                    warnings.warn(f"aten.{name} does not exist in this torch: its CUDA fp32 policy "
                                  "is not emulated", stacklevel=2)
                    continue
                lib.impl(name, make(op), "AutocastCPU")
        yield


def _param_cast_tracker(params: set[int]):
    """Dispatch mode that records the storages of the low-precision copies autocast makes of the
    parameters (``aten._to_copy`` of a parameter). Those copies are made once per BATCH, like the
    parameters themselves, so the per-image count leaves them out. Each copy is kept alive until
    the count ends: one that autocast does not cache (a frozen parameter, an explicit ``.to()``)
    would be freed and its address reused by an activation, which would then be left out."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    class _CastTracker(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.casts: set[int] = set()
            self.alive: list = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if (func.overloadpacket is torch.ops.aten._to_copy and isinstance(args[0], torch.Tensor)
                    and args[0].untyped_storage().data_ptr() in params):
                self.casts.add(out.untyped_storage().data_ptr())
                self.alive.append(out)
            return out

        def clear(self) -> None:
            self.casts.clear()
            self.alive.clear()

    return _CastTracker()


def _count_saved_bytes(model, in_chans: int, img_size: int, amp: bool = False) -> int:
    """Bytes autograd saves for the backward of one image (see :func:`saved_activation_gb`).

    ``amp``: under CPU autocast in bf16 (2 B, like fp16: both gave identical counts on the
    calibration models) with CUDA's fp32 policy emulated (``_cuda_fp32_policy``), without the
    half-precision copies of the parameters. It raises :class:`NoFlashAttention` when the model
    runs only without the flash kernel: the default CPU kernel keeps the N×N attention matrix,
    which the GPU's masked kernel does not (maxvit would come out 44 % high)."""
    import torch

    # Parameters are excluded: they are read once per BATCH, not once per image. Under ``amp``
    # so are their half-precision copies (``_param_cast_tracker``).
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen: set[tuple[int, int]] = set()
    # The saved tensors stay alive here until the forward ends (so no address is reused and
    # the dedup by address holds), but the graph keeps only None: returning ``t`` itself
    # from the pack hook makes a tensor ↔ grad_fn cycle that autograd never frees, and
    # every model profiled leaked all its activations (~0.5-1 GB each at 512 px).
    keep: list = []
    total = 0
    tracker = _param_cast_tracker(params) if amp else None

    def pack(t):
        nonlocal total
        storage = t.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes())
        excluded = key[0] in params or (tracker is not None and key[0] in tracker.casts)
        if key not in seen and not excluded:   # views of one tensor: stored once
            seen.add(key)
            total += storage.nbytes()
        keep.append(t)

    def unpack(_):          # never called: the graph is not backpropagated
        raise RuntimeError("_count_saved_bytes graphs are not meant for backward")

    from torch.nn.attention import SDPBackend, sdpa_kernel

    def forward(flash: bool) -> None:
        with contextlib.ExitStack() as stack:
            if amp:
                stack.enter_context(torch.autocast("cpu", dtype=torch.bfloat16))
                stack.enter_context(tracker)
                stack.enter_context(_cuda_fp32_policy())
            if flash:
                stack.enter_context(sdpa_kernel(SDPBackend.FLASH_ATTENTION))
            stack.enter_context(torch.autograd.graph.saved_tensors_hooks(pack, unpack))
            model(x).float().sum()

    def reset() -> None:
        nonlocal total
        seen.clear()
        keep.clear()
        if tracker is not None:
            tracker.clear()
        total = 0

    x = torch.zeros(1, in_chans, img_size, img_size)
    try:
        forward(flash=True)
    except RuntimeError as exc:     # e.g. a learned attention bias, which flash cannot differentiate
        reset()
        forward(flash=False)        # another error (a wrong input size) propagates as it is
        if amp:
            raise NoFlashAttention("the autocast count needs the flash attention kernel") from exc
    keep.clear()
    if tracker is not None:
        tracker.clear()
    return total


@lru_cache(maxsize=64)
def saved_activation_gb(name: str, in_chans: int = 3, num_classes: int = 1000,
                        img_size: int = 224, amp: bool = False) -> float:
    """GB that autograd saves for the backward pass of ONE ``img_size``² image (fp32).

    Everything the graph keeps per image (activations, attention maps, masks), without the
    parameters it saves by reference (those are read once per batch, not per image).
    ``amp=True`` counts them under CPU autocast (bf16), without the half-precision copies of
    the parameters: what each operation really keeps in 2 B and what stays in 4 B (LayerNorm,
    softmax, with CUDA's fp32 policy emulated), the activation term of the AMP memory estimate
    (docs/performance_model.md §3.1). It raises :class:`NoFlashAttention` (a ``ValueError``) when
    the attention cannot run through the flash kernel.
    Raises ``ValueError`` if timm does not know the model or it cannot run on CPU."""
    if not _is_known(name):
        raise ValueError(f"unknown timm model or registered backbone: {name}")
    model = _build(name, "cpu", in_chans, num_classes, None).train()
    try:
        return _count_saved_bytes(model, in_chans, img_size, amp) / 1e9
    except NoFlashAttention:
        raise                       # rebuilding the model would not change the kernel
    except (AssertionError, RuntimeError, ValueError) as first:
        # Fixed-resolution models (ViT/Swin at 224) reject other sizes: rebuild them.
        try:
            model = _build(name, "cpu", in_chans, num_classes, img_size).train()
            return _count_saved_bytes(model, in_chans, img_size, amp) / 1e9
        except NoFlashAttention:
            raise
        except Exception as exc:  # timm raises TypeError for models without img_size
            raise ValueError(f"could not measure {name} at {img_size} px: {first} | {exc}") from exc


# ATen ops that never launch a GPU kernel besides the ones ``OpOverload.is_view`` flags:
# reshapes autograd emits, aliases and allocations.
_NO_KERNEL_OPS = frozenset({"_unsafe_view", "_reshape_alias", "alias", "detach", "lift_fresh"})


def _count_ops(model, in_chans: int, img_size: int) -> int:
    """ATen operations that do work (no views, aliases or allocations) in one forward and backward
    of a 2-image batch on CPU, as dispatched to the kernels."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    class _Counter(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func.overloadpacket.__name__
            if not (func.is_view or name in _NO_KERNEL_OPS or name.startswith(("empty", "new_empty"))):
                self.n += 1
            return func(*args, **(kwargs or {}))

    x = torch.zeros(2, in_chans, img_size, img_size)
    with _Counter() as counter:
        model(x).float().logsumexp(-1).mean().backward()
    return counter.n


@lru_cache(maxsize=64)
def op_count(name: str, in_chans: int = 3, num_classes: int = 1000, img_size: int = 224) -> int:
    """Operations that do work in one training forward and backward (no optimizer), counted on CPU.

    A rough proxy of the GPU kernels a step launches: on 19 architectures it follows the CUDA
    kernels measured with ``torch.profiler`` (AMP and AdamW included) with R² = 0.905, but misses
    some by half (PoolFormer, PVTv2; docs/performance_model.md §8, "Coste fijo por kernel").
    Raises ``ValueError`` if timm does not know the model or it cannot run on CPU."""
    if not _is_known(name):
        raise ValueError(f"unknown timm model or registered backbone: {name}")
    model = _build(name, "cpu", in_chans, num_classes, None).train()
    try:
        return _count_ops(model, in_chans, img_size)
    except (AssertionError, RuntimeError, ValueError) as first:
        try:
            model = _build(name, "cpu", in_chans, num_classes, img_size).train()
            return _count_ops(model, in_chans, img_size)
        except Exception as exc:  # timm raises TypeError for models without img_size
            raise ValueError(f"could not count the ops of {name} at {img_size} px: {first} | {exc}") from exc


@dataclass(frozen=True)
class BlockCost:
    """Forward cost of one block of the body for ONE image: GFLOPs (multiply-add = 1, the unit of
    ``MODEL_TABLE``) and GB that autograd saves for its backward (no parameters, fp32)."""
    name: str
    gflops: float
    saved_gb: float


def _saved_bytes_per_block(model, x, blocks: list) -> tuple[dict[str, int], int]:
    """Bytes autograd saves for the backward in one forward of ``model(x)``, charged to the
    innermost of ``blocks`` (``(name, module)``) running when each tensor is saved, and the bytes
    saved outside every block. Parameters do not count. Flash attention as in
    :func:`saved_activation_gb`, with the default kernel when flash rejects the input."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen: set[tuple[int, int]] = set()
    keep: list = []
    stack: list[str] = []
    names = [n for n, _ in blocks]
    saved = dict.fromkeys(names, 0)
    saved_out = 0
    handles = []
    def enter(block_name: str):
        def hook(_module, _args) -> None:
            stack.append(block_name)
        return hook

    def leave(_module, _args, _output) -> None:   # returning None keeps the block's output
        stack.pop()

    for block_name, module in blocks:
        handles.append(module.register_forward_pre_hook(enter(block_name)))
        handles.append(module.register_forward_hook(leave))

    def pack(t):
        nonlocal saved_out
        storage = t.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes())
        if key not in seen and key[0] not in params:
            seen.add(key)
            if stack:
                saved[stack[-1]] += storage.nbytes()
            else:
                saved_out += storage.nbytes()
        keep.append(t)

    def unpack(_):
        raise RuntimeError("block_costs graphs are not meant for backward")

    def run_saved(kernel_ctx) -> None:
        nonlocal saved_out
        seen.clear()
        keep.clear()
        saved_out = 0
        for n in names:
            saved[n] = 0
        with kernel_ctx, torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            model(x).sum()

    try:
        try:
            run_saved(sdpa_kernel(SDPBackend.FLASH_ATTENTION))
        except RuntimeError:         # e.g. an attention mask the flash kernel rejects
            stack.clear()
            run_saved(contextlib.nullcontext())
    finally:
        for h in handles:
            h.remove()
        keep.clear()
    return saved, saved_out


def block_costs(name: str, num_classes: int = 7, in_chans: int = 3,
                img_size: int = 224) -> tuple[list[BlockCost], BlockCost]:
    """Per-block costs of ``name`` wrapped as the trainer wraps it (``TimmClassifier``), so the
    block names are those of the x-ray (``backbone.blocks.N``), plus the rest of the model
    (patch embedding, downsampling, final norm, head) as one ``BlockCost`` named ``"outside"``.

    FLOPs from ``torch.utils.flop_counter`` (halved to multiply-add = 1) and saved bytes with
    the same hooks and flash attention as :func:`saved_activation_gb`, each saved tensor charged
    to the innermost block running when it was saved. CPU only; for the block-time study
    (``scripts/block_time_study.py``, docs/performance_model.md §9)."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from src.models.vit import TimmClassifier
    from src.training.xray import block_modules

    model = TimmClassifier(name, num_classes=num_classes, pretrained=False, in_chans=in_chans,
                           img_size=img_size)
    fix_full_width(model)
    model.train()
    blocks = block_modules(model)
    names = [n for n, _ in blocks]
    x = torch.zeros(1, in_chans, img_size, img_size)

    with FlopCounterMode(display=False) as counter:
        model(x)
    counts = counter.get_flop_counts()
    total_flops = sum(counts.get("Global", {}).values())

    def flops_of(block: str) -> float:
        # Keys are the module path prefixed by the root class ("TimmClassifier.backbone...").
        for key, ops in counts.items():
            if key.split(".", 1)[-1] == block:
                return float(sum(ops.values()))
        return 0.0

    saved, saved_out = _saved_bytes_per_block(model, x, blocks)

    per_block = [BlockCost(n, flops_of(n) / 2e9, saved[n] / 1e9) for n in names]
    inside = sum(c.gflops for c in per_block)
    missing = [c.name for c in per_block if c.gflops <= 0]
    if missing or inside > total_flops / 2e9 * 1.001:
        # A block name not found among the counter's modules would silently move its FLOPs
        # to "outside": refuse instead.
        raise ValueError(f"block FLOPs of {name} do not add up (no FLOPs found for {missing[:3]})")
    outside = BlockCost("outside", total_flops / 2e9 - inside, saved_out / 1e9)
    return per_block, outside
