"""Unit tests for src/model_profile.py — automatic params/FLOPs for any timm model.

All on CPU (the meta device, no weights) and without network (pretrained=False).
The profile must agree with the curated MODEL_TABLE, so that a model outside the
table is measured in the same units the predictor was calibrated with.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytest.importorskip("timm")

from src import model_profile
from src.model_profile import profile_model, resolve_model_spec
from src.performance_model import (
    MODEL_TABLE, CONV_ACTIVATION_FACTOR, _CONF_BAND, estimate_act_gb_per_img, expected_best_f1,
    predict, predict_quality, spec_from_profile,
)

# Profiled vs MODEL_TABLE, both with the 1000-class ImageNet head of timm's tables.
# Measured deviations: params ≤ 0.9 %, FLOPs ≤ 3.6 % (vit_tiny 1.25 vs 1.3 — the
# table rounds to one decimal).
_TOLERANCE = 0.05
_UNKNOWN_MODEL = "convnext_tiny"


@pytest.mark.parametrize("name", list(MODEL_TABLE))
def test_profile_matches_model_table(name):
    prof = profile_model(name, num_classes=1000)
    ref = MODEL_TABLE[name]
    assert prof.device == "meta"
    assert prof.params_m == pytest.approx(ref.params_m, rel=_TOLERANCE)
    assert prof.gflops_fwd == pytest.approx(ref.gflops_fwd, rel=_TOLERANCE)


def test_flops_unit_is_multiply_add_as_one():
    """FlopCounterMode gives vit_base ≈ 35.1 G; the table (and timm) say 17.6."""
    assert profile_model("vit_base_patch16_224").gflops_fwd == pytest.approx(17.6, rel=0.01)


def test_convolutional_flag():
    assert profile_model("resnet50").convolutional
    assert profile_model("efficientnet_b0").convolutional
    assert not profile_model("vit_base_patch16_224").convolutional   # only the patch embedding


def test_in_chans_one_works():
    rgb = profile_model("vit_tiny_patch16_224", in_chans=3)
    gray = profile_model("vit_tiny_patch16_224", in_chans=1)
    assert gray.in_chans == 1
    assert gray.params_m < rgb.params_m                       # smaller patch embedding
    assert gray.gflops_fwd == pytest.approx(rgb.gflops_fwd, rel=0.05)
    assert resolve_model_spec("resnet18", in_chans=1) is not None


def test_fixed_resolution_model_is_rebuilt_for_224():
    """A 384² ViT rejects 224² input as built; the profiler rebuilds it at 224."""
    prof = profile_model("vit_base_patch16_384", img_size=224)
    assert prof.gflops_fwd == pytest.approx(17.6, rel=0.02)


def test_cpu_fallback_when_meta_fails(monkeypatch):
    real_build = model_profile._build

    def build(name, device, *args):
        if device == "meta":
            raise NotImplementedError("no meta kernel")
        return real_build(name, device, *args)

    monkeypatch.setattr(model_profile, "_build", build)
    prof = model_profile.profile_model.__wrapped__("vit_tiny_patch16_224")
    assert prof.device == "cpu"
    # The forced math-attention kernel makes CPU count the same as meta.
    assert prof.gflops_fwd == pytest.approx(profile_model("vit_tiny_patch16_224").gflops_fwd, rel=1e-3)


def test_unknown_timm_model():
    with pytest.raises(ValueError):
        profile_model("definitely_not_a_timm_model")
    assert resolve_model_spec("definitely_not_a_timm_model") is None


# ── Resolver + predictor ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", list(MODEL_TABLE))
def test_table_models_resolve_to_table_entry(name):
    assert resolve_model_spec(name) is MODEL_TABLE[name]


# Pinned from develop's predictor (src/performance_model.py before model profiling), at
# dataset_size=5000, batch=96, epochs=15: (model, gpu, strategy, n_gpus, precision) →
# (time/epoch s, VRAM/GPU GB, energy/epoch Wh). The table path must not move. Deliberate
# changes since: the DDP sync term became the ring all-reduce with the measured T4 bandwidth
# on 24/11/2026 (was 40.7352 s and 2.0761 Wh with 8P at the 16 GB/s PCIe nominal); model
# parallelism splits the VRAM across its stages since 24/11/2026 (was 30.408 GB, the whole model
# on one GPU; at this batch of 96 it still does not fit — the batch-48 run that did is in
# tests/unit/test_performance_model.py); and its power per GPU went from 0.83× to 0.86× with the
# split-power calibration of 24/11/2026 (energy was 22.8917 Wh; 0.860× → 0.859× after fixing the slope in review);
# and the V100 power was measured on 26/11/2026: 181 W training (was 103 W) and 0.65 of that
# evaluating (was the default 0.9); the two V100 energies were 1.6055 and 3.7347 Wh.
# The VRAM column changed on 29/11/2026 (memory from the measured saved bytes, section "Memoria
# con los bytes guardados" of docs/performance_model.md): was 4.8228, 10.6096, 15.504, 2.9952
# and 3.5648 GB. Time and energy did not move. The new figures are closer to what was measured
# (resnet50 fp32 b96 on a T4: 8.64 GB measured, 10.61 before, 8.61 now).
# The AMP VRAM changed on 19/12/2026 (saved bytes counted under autocast, "Bajo autocast" in §3.1):
# vit_base on the T4 was 4.4947 GB.
# fp32 took the three-term throughput on 24/12/2026 (section 8): vit_large was 673.0313 s and
# 23.6915 Wh with the MFU. The others are limited by the disk or the CPU, so they did not move.
_PINNED = [
    (("vit_base_patch16_224", "Tesla T4", "ddp", 2, "amp"), (42.9528, 4.6237, 2.1549)),
    (("resnet50", "Tesla V100", "single", 1, "fp32"), (38.4615, 8.6116, 2.5748)),
    (("vit_large_patch16_224", "Tesla T4", "model_parallel", 2, "fp32"), (659.0939, 17.2692, 23.2007)),
    (("vit_tiny_patch16_224", "RTX 3060 Ti", "single", 1, "fp32"), (38.4615, 2.9424, 2.8058)),
    (("efficientnet_b0", "Tesla V100", "heterogeneous", 2, "fp32"), (112.8783, 4.2903, 6.3163)),
]


@pytest.mark.parametrize("combo,expected", _PINNED)
def test_table_predictions_unchanged(combo, expected):
    name, gpu, strategy, n, prec = combo
    kw = {"n_gpus": n, "dataset_size": 5000, "batch": 96, "precision": prec, "epochs": 15}
    for model in (None, resolve_model_spec(name)):            # by name, and via the resolver
        p = predict(strategy, name, gpu, model=model, **kw)
        assert (p.time_per_epoch_train_s, p.vram_per_gpu_gb, p.energy_per_epoch_wh) == \
            pytest.approx(expected, abs=1e-3)
        assert not any("profiled automatically" in note for note in p.notes)


# ── Exact lookup: names that merely CONTAIN a table key are not table models ──────

def test_lookalike_name_is_profiled_not_fuzzy_matched():
    spec = resolve_model_spec("wide_resnet50_2", num_classes=1000)
    assert spec is not None and not spec.calibrated
    assert spec.params_m == pytest.approx(68.9, rel=0.02)          # resnet50 would give 25.6
    assert spec.gflops_fwd == pytest.approx(11.4, rel=0.05)
    assert spec.name == "wide_resnet50_2"


def test_pretrained_tag_is_dropped_for_table_lookup():
    assert resolve_model_spec("resnet50.a1_in1k") is MODEL_TABLE["resnet50"]


# ── Overrides on a table model invalidate its table entry ─────────────────────────

def test_table_model_at_other_resolution_is_profiled():
    base = MODEL_TABLE["vit_base_patch16_224"]
    big = resolve_model_spec("vit_base_patch16_224", img_size=384)
    assert not big.calibrated
    assert big.gflops_fwd / base.gflops_fwd == pytest.approx(3.15, rel=0.05)   # timm quotes 55.5 GMACs at 384² vs 17.6


def test_table_model_with_other_channels_is_profiled():
    spec = resolve_model_spec("vit_base_patch16_224", in_chans=1)
    assert not spec.calibrated
    assert spec.params_m < MODEL_TABLE["vit_base_patch16_224"].params_m


def test_num_classes_alone_keeps_the_table_entry():
    assert resolve_model_spec("vit_base_patch16_224", num_classes=5) is MODEL_TABLE["vit_base_patch16_224"]


# ── Honesty: notes and quality confidence for uncalibrated specs ──────────────────

@pytest.mark.parametrize("precision,flops_only", [("bf16", True), ("fp32", False), ("amp", False)])
def test_uncalibrated_note_mentions_mfu_only_where_it_is_used(precision, flops_only):
    p = predict("single", _UNKNOWN_MODEL, "Tesla T4", precision=precision,
                model=resolve_model_spec(_UNKNOWN_MODEL))
    assert any("MFU" in n and "calibrated on vit_base" in n for n in p.notes) is flops_only


def test_quality_confidence_forced_low_for_uncalibrated():
    assert predict_quality("vit_base_patch16_224", 5000).confidence == "high"
    q = predict_quality("vit_base_patch16_224", 5000, calibrated=False)
    assert q.confidence == "low" and q.band == _CONF_BAND["low"]
    assert any("confidence forced to low" in n for n in q.notes)
    assert expected_best_f1("vit_base_patch16_224", 5000, calibrated=False)[1] == "low"


@pytest.mark.parametrize("name", [_UNKNOWN_MODEL, "deit_small_patch16_224"])
def test_unknown_model_gets_uncalibrated_prediction(name):
    assert predict("single", name, "Tesla T4") is None        # name alone: not in the table
    spec = resolve_model_spec(name)
    assert spec is not None and not spec.calibrated
    p = predict("single", name, "Tesla T4", model=spec)
    assert p is not None and p.time_per_epoch_train_s > 0 and p.vram_per_gpu_gb > 0
    assert any("profiled automatically" in n and "not calibrated" in n for n in p.notes)


def test_deit_small_profiles_like_vit_small():
    """Same architecture as vit_small → same FLOPs and (by rule) same activations."""
    deit = resolve_model_spec("deit_small_patch16_224")
    vit = MODEL_TABLE["vit_small_patch16_224"]
    assert deit.gflops_fwd == pytest.approx(vit.gflops_fwd, rel=0.02)
    assert deit.act_gb_per_img == pytest.approx(vit.act_gb_per_img, rel=0.05)


# ── Activation-memory rule (pure) ─────────────────────────────────────────────────

@pytest.mark.parametrize("name", ["vit_tiny_patch16_224", "vit_small_patch16_224",
                                  "vit_base_patch16_224", "vit_large_patch16_224"])
def test_act_rule_reproduces_vit_entries(name):
    """Fed with the PROFILED FLOPs (what it gets in practice), the rule lands within
    3 % of the table (vit_tiny +3 %, on the safe side; base/large are its anchors)."""
    ref = MODEL_TABLE[name]
    act = estimate_act_gb_per_img(profile_model(name).gflops_fwd)
    assert act == pytest.approx(ref.act_gb_per_img, rel=0.035)


def test_act_rule_conv_factor_anchored_to_resnet50():
    ref = MODEL_TABLE["resnet50"]
    assert estimate_act_gb_per_img(ref.gflops_fwd, convolutional=True) == pytest.approx(
        ref.act_gb_per_img, rel=1e-6)
    assert 2.0 < CONV_ACTIVATION_FACTOR < 2.5


def test_act_rule_monotonic_and_spec_uncalibrated():
    acts = [estimate_act_gb_per_img(g) for g in (0.5, 2, 8, 17.6, 40, 100)]
    assert acts == sorted(acts)
    spec = spec_from_profile("x", 10.0, 2.0, convolutional=True)
    assert not spec.calibrated
    assert spec.act_gb_per_img == pytest.approx(estimate_act_gb_per_img(2.0, True))


# ── CLI ───────────────────────────────────────────────────────────────────────────

def test_cli_estimate_any_timm_model():
    from typer.testing import CliRunner
    from src.cli import app

    res = CliRunner().invoke(app, ["estimate", "--model", _UNKNOWN_MODEL, "--gpu", "Tesla T4"],
                             env={"COLUMNS": "240"})
    assert res.exit_code == 0, res.output
    assert "Unknown model" not in res.output
    assert "profiled automatically" in res.output
    assert "saved bytes" in res.output          # memory from the measured saved bytes (29/11/2026)

    res = CliRunner().invoke(app, ["estimate", "--model", "definitely_not_a_timm_model"],
                             env={"COLUMNS": "240"})
    assert "Unknown model" in res.output


def test_saved_activation_gb_grows_with_resolution_and_matches_vit_scale():
    """Autograd's saved bytes: ~4× from 112 to 224 px for a conv net; a tiny ViT at 224
    saves tens of MB per image, not GBs."""
    from src.model_profile import saved_activation_gb
    small = saved_activation_gb("resnet18", 3, 10, 112)
    big = saved_activation_gb("resnet18", 3, 10, 224)
    assert 3.0 < big / small < 5.0
    vit = saved_activation_gb("vit_tiny_patch16_224", 3, 10, 224)
    assert 0.01 < vit < 0.2


def test_saved_activation_gb_unknown_model():
    import pytest
    from src.model_profile import saved_activation_gb
    with pytest.raises(ValueError):
        saved_activation_gb("no_such_model_xyz")


def test_count_saved_bytes_excludes_parameters_and_dedups_views():
    """A hand-made net: Linear saves its input (not its weight); ReLU saves its output;
    a view of an already-saved tensor is not counted twice."""
    import torch
    from src.model_profile import _count_saved_bytes

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(3 * 4 * 4, 8, bias=False)     # weight: 384 floats

        def forward(self, x):
            h = x.flatten(1)                    # view of the input
            y = torch.relu(self.fc(h))          # saves h (view of x) and relu's output
            return y * y.view(1, 8)             # mul saves y twice (same storage)

    total = _count_saved_bytes(Net(), in_chans=3, img_size=4)
    assert total == (48 + 8) * 4                # input (48 floats) + relu output (8), fp32


def test_count_saved_bytes_frees_the_graph_it_builds():
    """Regression: the pack hook used to return the tensor itself, which makes a tensor ↔
    grad_fn cycle autograd never frees, so every profiled model leaked its activations
    (~0.5-1 GB per model at 512 px; the architecture study peaked above 9 GB)."""
    import weakref

    import torch
    from src.model_profile import _count_saved_bytes

    outputs = []

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            y = torch.sigmoid(x * self.w)       # mul saves x; sigmoid saves its own output
            outputs.append(weakref.ref(y))
            return y * 2

    assert _count_saved_bytes(Net(), in_chans=3, img_size=4) == (48 + 48) * 4
    assert outputs and outputs[0]() is None     # the saved tensor was released


def test_saved_activations_above_512_px_are_measured_at_512_and_scaled(monkeypatch):
    """Profiling keeps every activation in RAM, so above 512 px it is measured at 512 and
    scaled by the pixel count (vit_large at 1024 px would hold ~6.5 GB in the web process)."""
    calls = []

    def fake(name, in_chans, num_classes, img_size, amp=False):
        calls.append(img_size)
        return 1.0

    monkeypatch.setattr(model_profile, "saved_activation_gb", fake)
    assert model_profile._saved_gb_at("m", 3, 6, 384) == 1.0 and calls == [384]
    assert model_profile._saved_gb_at("m", 3, 6, 1024) == pytest.approx(4.0)
    assert calls[-1] == model_profile.SAVED_MEASURE_MAX_PX


def test_block_costs_add_up_to_the_model_totals():
    from src.model_profile import block_costs, profile_model, saved_activation_gb

    blocks, outside = block_costs("vit_tiny_patch16_224", num_classes=7)
    assert [b.name for b in blocks] == [f"backbone.blocks.{i}" for i in range(12)]
    assert len({round(b.gflops, 9) for b in blocks}) == 1          # identical ViT blocks
    total_f = sum(b.gflops for b in blocks) + outside.gflops
    total_a = sum(b.saved_gb for b in blocks) + outside.saved_gb
    assert total_f == pytest.approx(profile_model("vit_tiny_patch16_224", num_classes=7).gflops_fwd, rel=0.02)
    assert total_a == pytest.approx(saved_activation_gb("vit_tiny_patch16_224", num_classes=7), rel=0.02)


def test_block_costs_falls_back_when_flash_attention_fails(monkeypatch):
    """A flash kernel that fails mid-forward (inside a block, after some tensors were saved)
    leaves no trace: the default-kernel retry gives the same costs."""
    import contextlib

    import torch.nn.attention as attention
    import torch.nn.functional as F

    from src.model_profile import block_costs

    reference = block_costs("vit_tiny_patch16_224", num_classes=7)
    flash = {"on": False, "failed": 0}
    real_sdpa = F.scaled_dot_product_attention

    @contextlib.contextmanager
    def fake_kernel(_backend):
        flash["on"] = True
        try:
            yield
        finally:
            flash["on"] = False

    def sdpa(*args, **kwargs):
        if flash["on"]:
            flash["failed"] += 1
            raise RuntimeError("no flash kernel for this input")
        return real_sdpa(*args, **kwargs)

    monkeypatch.setattr(attention, "sdpa_kernel", fake_kernel)
    monkeypatch.setattr(F, "scaled_dot_product_attention", sdpa)
    blocks, outside = block_costs("vit_tiny_patch16_224", num_classes=7)
    assert flash["failed"] == 1
    assert [b.saved_gb for b in blocks] == pytest.approx([b.saved_gb for b in reference[0]])
    assert outside.saved_gb == pytest.approx(reference[1].saved_gb)


def test_block_costs_refuses_a_block_without_flops(monkeypatch):
    import src.training.xray as xray
    from src.model_profile import block_costs

    real = xray.block_modules
    monkeypatch.setattr(xray, "block_modules",
                        lambda m: [*real(m), ("backbone.pos_drop", m.backbone.pos_drop)])
    with pytest.raises(ValueError, match="do not add up"):
        block_costs("vit_tiny_patch16_224", num_classes=7)


def test_op_count_of_a_vit_does_not_depend_on_the_image_size():
    from src.model_profile import op_count
    n = op_count("vit_tiny_patch16_224", 3, 6, 224)
    assert n == op_count("vit_tiny_patch16_224", 3, 6, 384) > 300
    with pytest.raises(ValueError):
        op_count("not_a_model_xyz")


# ── Saved bytes under autocast (AMP memory, 19/12/2026) ──────────────────────────────────

def test_autocast_count_keeps_the_half_precision_input_and_drops_the_weight_cast():
    """A linear layer saves its input and its weight. In fp32 the input counts (4 B) and the weight
    is a parameter; under autocast the input is saved in 2 B and the weight's bf16 copy, made once
    per batch, does not count."""
    import torch.nn as nn

    net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 4)).train()
    assert model_profile._count_saved_bytes(net, 3, 8) == 3 * 8 * 8 * 4
    assert model_profile._count_saved_bytes(net, 3, 8, amp=True) == 3 * 8 * 8 * 2


def test_autocast_count_refuses_attention_without_the_flash_kernel():
    """An attention with a learned bias (MaxViT's relative positions) cannot run through the flash
    kernel, which has no gradient for the mask; on CPU it goes through the kernel that keeps the N×N
    matrix, which the GPU's masked kernel does not keep: the autocast count refuses it (the fp32
    one falls back)."""
    import torch
    import torch.nn as nn

    class Masked(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8)
            self.bias = nn.Parameter(torch.zeros(9, 9))

        def forward(self, x):
            t = self.proj(x.flatten(2).transpose(1, 2))            # (1, 9, 8) tokens
            return nn.functional.scaled_dot_product_attention(t, t, t, attn_mask=self.bias)

    net = Masked().train()
    assert model_profile._count_saved_bytes(net, 8, 3) > 0
    with pytest.raises(ValueError, match="flash"):
        model_profile._count_saved_bytes(net, 8, 3, amp=True)


def test_saved_activation_gb_under_autocast_matches_the_table():
    from src.model_profile import saved_activation_gb

    amp = saved_activation_gb("vit_tiny_patch16_224", 3, 19, 224, amp=True)
    assert amp == pytest.approx(MODEL_TABLE["vit_tiny_patch16_224"].saved_amp_gb_per_img, abs=1e-4)
    assert 0.5 < amp / saved_activation_gb("vit_tiny_patch16_224", 3, 19, 224) < 0.6


def test_autocast_count_follows_the_cuda_fp32_policy():
    """CUDA autocast runs LayerNorm in fp32 and CPU autocast does not: the count casts its input to
    fp32 as on the GPU, so the LayerNorm after a linear saves 4 B per value (the linear, 2 B), plus
    the mean and the inverse deviation of its row (4 B each)."""
    import torch.nn as nn

    net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 16), nn.LayerNorm(16)).train()
    assert model_profile._count_saved_bytes(net, 3, 8, amp=True) == 3 * 8 * 8 * 2 + 16 * 4 + 2 * 4


def test_the_policy_reaches_ops_inside_composite_functions():
    """F.normalize calls linalg_vector_norm inside: on the GPU the norm runs with dtype=fp32, so it
    saves its bf16 input (2 B, shared with the division) and its fp32 result, and the clamped
    denominator is fp32 too (4 B each); the linear saves its input in 2 B."""
    import torch.nn as nn
    import torch.nn.functional as F

    class Normed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(3 * 8 * 8, 16)

        def forward(self, x):
            return F.normalize(self.linear(x.flatten(1)), dim=-1)

    count = model_profile._count_saved_bytes(Normed().train(), 3, 8, amp=True)
    assert count == 3 * 8 * 8 * 2 + 16 * 2 + 4 + 4


def test_the_policy_is_gone_after_the_block():
    import torch
    import torch.nn.functional as F

    x = torch.randn(4, 8).bfloat16()
    with torch.autocast("cpu", torch.bfloat16):
        with model_profile._cuda_fp32_policy():
            inside = F.layer_norm(x, (8,)).dtype
        after = F.layer_norm(x, (8,)).dtype
    assert (inside, after) == (torch.float32, torch.bfloat16)


def test_frozen_parameters_do_not_hide_activations():
    """A frozen bias is cast on every call and freed (autocast caches only leaves that need grad);
    its address must not be reused to leave an activation out."""
    import torch.nn as nn

    def mlp(frozen: bool) -> nn.Module:
        layers = [nn.Linear(48 if i == 0 else 16, 16) for i in range(6)]
        for layer in layers:
            layer.bias.requires_grad_(not frozen)
        return nn.Sequential(nn.Flatten(), *layers).train()

    trainable = model_profile._count_saved_bytes(mlp(False), 3, 4, amp=True)
    assert model_profile._count_saved_bytes(mlp(True), 3, 4, amp=True) == trainable
