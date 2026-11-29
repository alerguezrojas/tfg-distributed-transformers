"""arch_spec: the formal description is read off the instantiated model (src/models/arch_spec.py).

The expected numbers are the ones given to timm when the model is built (depth, heads, widths,
kernels…) or the published table of the paper; never typed in from the printed result.
"""
import json

import pytest
import timm
import torch.nn as nn

from src.models.arch_spec import arch_spec, fmt_shape, measure_shapes, spec_for_model
from src.models.vit import TimmClassifier
from src.training.architecture_monitor import describe


def _timm(name, **kw):
    return timm.create_model(name, pretrained=False, num_classes=7, **kw)


def _stage_nodes(spec):
    return [n for n in spec["nodes"] if n["kind"] == "stage"]


def test_vit_reads_the_configuration_it_was_built_with():
    m = _timm("vit_tiny_patch16_224", img_size=64, depth=3, num_heads=6, embed_dim=96,
              mlp_ratio=2.0)
    s = arch_spec(m, 64)
    ex = s["extra"]
    assert s["family"] == "vit"
    assert s["img_size"] == 64
    assert (ex["patch"], ex["dim"], ex["depth"], ex["heads"]) == (16, 96, 3, 6)
    assert (ex["mlp_hidden"], ex["mlp_ratio"], ex["norm"]) == (192, 2.0, "pre")
    assert ex["n_patches"] == (64 // 16) ** 2
    assert ex["tokens"] == ex["n_patches"] + 1
    assert ex["special_tokens"] == ["class token"]
    assert ex["position"] == "learned position embedding"
    assert ex["num_classes"] == 7
    enc = next(n for n in s["nodes"] if n["key"] == "encoder")
    assert enc["repeat"] == 3
    assert enc["cells"] == ["blocks.0", "blocks.1", "blocks.2"]
    assert enc["shape"] == {"n": 17, "c": 96}                          # measured, not computed
    ops = s["detail"]["columns"][0]["ops"]
    assert [o["op"] for o in ops] == ["norm", "attn", "add", "norm", "mlp", "add"]
    assert s["detail"]["columns"][0]["skips"] == [[-1, 2], [2, 5]]
    assert "6 heads" in ops[1]["sub"]
    assert "96 → 192 → 96" in ops[4]["sub"]


def test_deit_distilled_lists_its_second_special_token():
    s = arch_spec(_timm("deit_tiny_distilled_patch16_224"), 224)
    assert s["family"] == "vit"
    assert s["extra"]["special_tokens"] == ["class token", "distillation token"]
    assert s["extra"]["tokens"] == 196 + 2
    assert s["extra"]["prefix_tokens"] == 2


def test_swin_reads_depths_heads_window_and_shift():
    m = _timm("swin_tiny_patch4_window7_224", embed_dim=32, depths=(1, 2, 1, 1),
              num_heads=(1, 2, 4, 8))
    s = arch_spec(m, 224)
    stages = _stage_nodes(s)
    assert s["family"] == "swin"
    assert s["extra"]["patch"] == 4
    assert s["extra"]["window"] == 7
    assert [n["repeat"] for n in stages] == [1, 2, 1, 1]
    assert [n["meta"]["heads"] for n in stages] == [1, 2, 4, 8]
    # Resolution H/4, H/8…; channels C, 2C, 4C, 8C: measured from the forward pass.
    assert [n["shape"] for n in stages] == [{"h": 56 // 2 ** i, "w": 56 // 2 ** i,
                                             "c": 32 * 2 ** i} for i in range(4)]
    assert [n["meta"]["res_div"] for n in stages] == [4, 8, 16, 32]
    # Regular windows in the first block, shifted by half a window in the next one.
    assert stages[1]["meta"]["shifts"] == [0, 7 // 2]
    cols = s["detail"]["columns"]
    assert [c["ops"][1]["label"] for c in cols] == ["W-MSA", "SW-MSA"]
    assert "shift 3" in cols[1]["ops"][1]["sub"]
    assert [n["meta"]["merge"] for n in stages][0] is None
    assert "Patch Merging" in stages[1]["lines"][0]


def test_swin_v2_is_post_norm_and_picks_the_window_from_the_model():
    s = arch_spec(_timm("swinv2_tiny_window8_256", embed_dim=24, depths=(1, 2, 1, 1),
                        num_heads=(1, 2, 3, 4)), 256)
    assert s["family"] == "swinv2"
    assert s["extra"]["window"] == 8
    assert s["extra"]["norm"] == "post"
    assert [o["op"] for o in s["detail"]["columns"][0]["ops"]] == \
        ["attn", "norm", "add", "mlp", "norm", "add"]
    assert _stage_nodes(s)[3]["shape"] == {"h": 8, "w": 8, "c": 24 * 8}


def test_convnext_reads_kernel_widths_and_expansion():
    m = _timm("convnext_atto", depths=(1, 2, 1, 1), dims=(8, 16, 32, 64), kernel_sizes=5)
    s = arch_spec(m, 64)
    stages = _stage_nodes(s)
    assert s["family"] == "convnext"
    assert s["extra"]["kernel"] == 5
    assert s["extra"]["expansion"] == 4
    assert [n["repeat"] for n in stages] == [1, 2, 1, 1]
    assert [n["shape"]["c"] for n in stages] == [8, 16, 32, 64]
    assert [n["shape"]["h"] for n in stages] == [16, 8, 4, 2]          # stem stride 4, then /2
    labels = [o["label"] for o in s["detail"]["columns"][0]["ops"]]
    assert labels[0] == "Depthwise conv 5×5"
    assert labels[2] == "1×1 conv, 8 → 32"
    assert labels[-1] == "+"
    assert "Layer scale" in labels
    assert s["detail"]["columns"][0]["skips"] == [[-1, len(labels) - 1]]


@pytest.mark.parametrize("name, kwargs, block, widths", [
    ("resnet18", {"layers": [1, 2, 1, 1]}, "BasicBlock", [64, 128, 256, 512]),
    ("resnet50", {"layers": [1, 1, 2, 1], "channels": (8, 16, 32, 64)}, "Bottleneck",
     [32, 64, 128, 256]),
])
def test_resnet_stages_follow_the_block_type(name, kwargs, block, widths):
    s = arch_spec(_timm(name, **kwargs), 64)
    stages = _stage_nodes(s)
    assert s["family"] == "resnet"
    assert s["extra"]["block"] == block
    assert [n["title"] for n in stages] == ["conv2_x", "conv3_x", "conv4_x", "conv5_x"]
    assert [n["repeat"] for n in stages] == kwargs["layers"]
    assert [n["shape"]["c"] for n in stages] == widths
    assert [n["shape"]["h"] for n in stages] == [16, 8, 4, 2]          # 64 / (conv 2, pool 2)
    stem = next(n for n in s["nodes"] if n["key"] == "stem")
    assert "7×7 conv" in stem["lines"][0]
    assert "max pool" in stem["lines"][1]
    convs = [o for o in s["detail"]["columns"][0]["ops"] if o["op"] == "conv"]
    assert len(convs) == (3 if block == "Bottleneck" else 2)
    if block == "Bottleneck":
        assert [o["label"][:3] for o in convs] == ["1×1", "3×3", "1×1"]
        assert s["detail"]["note"]
        assert "1×1 conv" in s["detail"]["note"]


def test_efficientnet_b0_matches_table_1_of_tan_and_le():
    s = arch_spec(_timm("efficientnet_b0"), 224)
    assert s["family"] == "efficientnet"
    # (operator expansion, kernel, resolution of the input, channels, layers): Table 1, 2019.
    paper = [(1, 3, 112, 16, 1), (6, 3, 112, 24, 2), (6, 5, 56, 40, 2), (6, 3, 28, 80, 3),
             (6, 5, 14, 112, 3), (6, 5, 14, 192, 4), (6, 3, 7, 320, 1)]
    stages = _stage_nodes(s)
    assert [(n["meta"]["expand"], n["meta"]["kernel"], r[2], n["meta"]["out_channels"], n["repeat"])
            for n, r in zip(stages, paper)] == paper
    rows = s["table"]
    assert rows[0]["in_shape"] == "224 × 224 × 3"
    assert rows[0]["out_ch"] == 32
    assert [r["in_shape"].split(" × ")[0] for r in rows[1:8]] == [str(p[2]) for p in paper]
    assert rows[-1]["out_ch"] == 1280                                              # Conv 1×1
    ops = s["detail"]["columns"][0]["ops"]
    assert [o["op"] for o in ops] == ["conv", "conv", "se", "conv", "add"]   # expand, dw, SE, proj


def test_unknown_family_is_only_a_table_of_modules():
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(3, 4, 3)
            self.mix = nn.Sequential(nn.Conv2d(4, 4, 1), nn.ReLU())
            self.fc = nn.Linear(4, 2)

        def forward(self, x):
            return self.fc(self.mix(self.stem(x)).mean((2, 3)))

    s = arch_spec(Toy(), 8)
    assert s["family"] == "other"
    assert s["nodes"] == []
    assert s["detail"] is None
    assert [r["stage"] for r in s["table"]] == ["stem", "mix", "fc"]
    assert [r["operator"] for r in s["table"]] == ["Conv2d", "Sequential", "Linear"]
    assert s["table"][0]["shape"] == "4 × 6 × 6"
    assert s["table"][0]["params"] == 3 * 4 * 9 + 4
    json.dumps(s)


def test_spec_is_json_serialisable_and_has_the_total_parameters():
    m = TimmClassifier("resnet18", num_classes=5, pretrained=False, img_size=64)
    s = arch_spec(m, 64)
    assert json.loads(json.dumps(s)) == s
    assert s["params"] == sum(p.numel() for p in m.parameters())
    assert s["model"] == "resnet18"
    assert s["reference"].startswith("He et al.")


def test_measured_shapes_leave_the_model_as_they_found_it():
    m = TimmClassifier("vit_tiny_patch16_224", num_classes=3, pretrained=False, img_size=32)
    m.train()
    m.backbone.blocks[1].eval()
    before = {x: x.training for x in m.modules()}
    shapes = measure_shapes(m, 32)
    assert shapes["backbone.blocks.0"] == [5, 192]
    assert {x: x.training for x in m.modules()} == before
    assert not any(h for x in m.modules() for h in x._forward_hooks.values())


def test_shapes_given_by_the_caller_mean_no_forward_pass():
    m = TimmClassifier("vit_tiny_patch16_224", num_classes=3, pretrained=False, img_size=32)
    calls = []
    m.register_forward_pre_hook(lambda *_: calls.append(1))
    given = {"backbone.patch_embed": [4, 192], "backbone.blocks.11": [5, 192]}
    s = arch_spec(m, 32, shapes=given)
    assert calls == []
    assert s["extra"]["tokens"] == 5
    assert next(n for n in s["nodes"] if n["key"] == "patches")["shape"] == {"n": 4, "c": 192}
    # And a model on a GPU would be left alone as well: no shapes, no forward.
    assert arch_spec(m, 32, shapes={})["measured"] is False


@pytest.mark.parametrize("name, size", [
    ("vit_tiny_patch16_224", 32), ("resnet18", 64), ("convnext_atto", 64),
    ("efficientnet_b0", 64), ("swin_tiny_patch4_window7_224", 224),
])
def test_ids_are_the_ones_of_the_monitor_event(name, size):
    """Colouring needs the ids of the spec to be ids of the ``architecture`` event."""
    m = TimmClassifier(name, num_classes=3, pretrained=False, img_size=size)
    s = arch_spec(m, size)
    arch = describe(m)
    known = set()
    for n in arch["nodes"]:
        known.add(n["id"])
        known.update(p["id"] for p in n["parts"])
    used = {i for n in s["nodes"] for i in n["ids"] + n["cells"]}
    used |= {i for r in s["table"] for i in r["ids"]}
    used |= {i for c in (s["detail"] or {"columns": []})["columns"] for o in c["ops"]
             for i in o["ids"]}
    assert used, sorted(used - known)
    assert used <= known, sorted(used - known)


def test_spec_for_model_uses_the_models_own_input_side():
    s = spec_for_model("swinv2_tiny_window8_256", num_classes=5)
    assert s["img_size"] == 256
    assert s["measured"]
    assert s["extra"]["num_classes"] == 5
    assert spec_for_model("vit_tiny_patch16_224", img_size=32)["extra"]["tokens"] == 5


def test_fmt_shape():
    assert fmt_shape({"h": 56, "w": 56, "c": 96}) == "56 × 56 × 96"
    assert fmt_shape({"n": 197, "c": 192}) == "197 × 192"
    assert fmt_shape(None) == "-"
