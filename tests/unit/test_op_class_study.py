"""Time of a training step by class of operation against its roofline (scripts/op_class_study.py,
docs/performance_model.md §8). No GPU: the measurements are read from docs/research/datos/."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import op_class_study as study  # noqa: E402


@pytest.mark.parametrize("name, groups, cls", [
    ("aten::addmm", None, "gemm"),
    ("mm.default", None, "gemm"),
    ("aten::convolution", 1, "conv_dense"),
    ("aten::convolution", 32, "conv_grouped"),
    ("convolution_backward.default", 96, "conv_grouped"),
    ("aten::_scaled_dot_product_efficient_attention", None, "attention"),
    ("aten::native_layer_norm_backward", None, "norm"),
    ("aten::cudnn_batch_norm", None, "norm"),
    ("aten::_fused_adamw_", None, "step"),
    ("aten::_amp_foreach_non_finite_check_and_unscale_", None, "step"),
    ("aten::add", None, None),
    ("aten::linear", None, None),
])
def test_operation_classes(name, groups, cls):
    assert study.op_class(name, groups) == cls


def _event(name, parent=None, concrete=None):
    return SimpleNamespace(name=name, cpu_parent=parent, concrete_inputs=concrete or [])


def test_a_kernel_goes_to_the_outermost_classed_operation_above_it():
    conv = _event("aten::convolution", concrete=[None] * 8 + [64])
    inner = _event("aten::cudnn_convolution", _event("aten::_convolution", conv))
    assert study.class_of_event(inner) == "conv_grouped"
    bias = _event("aten::add", conv)             # a kernel launched inside the convolution
    assert study.class_of_event(bias) == "conv_grouped"


def test_kernels_without_a_classed_operation_are_other_or_step():
    assert study.class_of_event(_event("aten::gelu", _event("aten::linear"))) == "other"
    opt = _event("Optimizer.step#AdamW.step")
    assert study.class_of_event(_event("aten::mul_", opt)) == "step"


def test_roofline_takes_the_slower_of_compute_and_memory():
    gpu = SimpleNamespace(fp32_tflops=10.0, tensor_speedup=2.0, mem_bw_gbs=500.0)
    assert study.roofline_ms(20e12, 0, gpu) == pytest.approx(1000.0)          # 20 TFLOP at 20 TFLOPS
    assert study.roofline_ms(0, 1e9, gpu) == pytest.approx(2.0)               # 1 GB at 500 GB/s
    assert study.roofline_ms(20e9, 1e9, gpu) == pytest.approx(2.0)


def test_the_sets_do_not_overlap():
    """No architecture of VALIDATION_2 is in any earlier data of the predictor studies."""
    import fixed_cost_study as fcs
    assert not set(study.VALIDATION_2) & (set(fcs.VALIDATION) | fcs.FORM_SELECTION)
    seen = {fcs.base_name(p["model"]) for p in fcs.read_points(fcs.CALIBRATION)}
    seen |= {m for m, _ in fcs.read_features()}
    for gpu in fcs.GPUS:
        if fcs.out_of_sample_path(gpu).exists():
            seen |= {fcs.base_name(p["model"]) for p in fcs.read_points(fcs.out_of_sample_path(gpu))}
        if fcs.launches_path(gpu).exists():
            seen |= set(fcs.read_launches(fcs.launches_path(gpu)))
    assert not set(study.VALIDATION_2) & seen


@pytest.mark.parametrize("groups", [1, 4])
def test_convolution_flops_from_the_shapes(groups):
    """2·out·(Cin/g·kh·kw) forward; the backward, the same per gradient asked for."""
    import torch
    x, w = torch.randn(2, 8, 10, 10), torch.randn(16, 8 // groups, 3, 3)
    conv = torch.ops.aten.convolution.default
    args = (x, w, None, [1, 1], [1, 1], [1, 1], False, [0, 0], groups)
    out = conv(*args)
    assert study._op_flops(conv, args, {}, out) == 2 * out.numel() * (8 // groups) * 9
    bwd = torch.ops.aten.convolution_backward.default
    bargs = (torch.randn_like(out), x, w, None, [1, 1], [1, 1], [1, 1], False, [0, 0], groups, [True, True, False])
    assert study._op_flops(bwd, bargs, {}, bwd(*bargs)) == 2 * 2 * out.numel() * (8 // groups) * 9


@pytest.fixture(scope="module")
def rtx():
    return study.compare_forms(study.read_rows(study.data_path("RTX 3060 Ti")))


def test_every_point_has_every_class():
    rows = study.read_rows(study.data_path("RTX 3060 Ti"))
    points = study.points_of(rows)
    assert len(rows) == len(points) * len(study.CLASSES)
    assert {p["model"] for p in points} >= set(study.VALIDATION_2)


def test_the_frozen_form_beats_the_current_one_on_the_new_set_on_the_3060_ti(rtx):
    """Seven architectures fixed in the code before measuring them (19/12/2026)."""
    assert rtx["a·F + b·A + d/B"]["validación 2"] == pytest.approx(0.151, abs=0.003)
    assert rtx[study.FROZEN_FORM]["validación 2"] == pytest.approx(0.105, abs=0.003)
    assert rtx["4 grupos + d/B"]["validación 2"] == pytest.approx(0.092, abs=0.003)


def test_leaving_out_each_calibration_architecture_on_the_3060_ti(rtx):
    assert rtx["a·F + b·A + d/B"]["sin la arquitectura"] == pytest.approx(0.107, abs=0.003)
    assert rtx[study.FROZEN_FORM]["sin la arquitectura"] == pytest.approx(0.060, abs=0.003)


def test_the_frozen_form_also_beats_the_current_one_on_the_v100():
    """Same frozen form and set on the second GPU; on the 19/12 development set it does worse."""
    v100 = study.compare_forms(study.read_rows(study.data_path("Tesla V100")))
    assert v100["a·F + b·A + d/B"]["validación 2"] == pytest.approx(0.180, abs=0.003)
    assert v100[study.FROZEN_FORM]["validación 2"] == pytest.approx(0.134, abs=0.003)
    assert v100[study.FROZEN_FORM]["sin la arquitectura"] < v100["a·F + b·A + d/B"]["sin la arquitectura"]
    assert v100[study.FROZEN_FORM]["validación 19/12"] > v100["a·F + b·A + d/B"]["validación 19/12"]
