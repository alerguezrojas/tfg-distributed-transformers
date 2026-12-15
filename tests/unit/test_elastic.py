"""Modelos elásticos (MatViT): FFN anidado sobre el ViT de timm, submodelos independientes,
sorteo del ancho por paso y su encaje con el perfilador, el optimizador LLRD y la X-ray.
Todo en CPU con ViT-Tiny sin pesos y 32 px."""
import copy
import random

import numpy as np
import pytest
import torch

from src.models import backbones, elastic
from src.models.elastic import (ELASTIC_NAMES, FFN_TAGS, FFN_WIDTHS, ElasticViT, extract_submodel,
                                width_at)
from src.models.vit import TimmClassifier, build_llrd_optimizer

TINY = "matvit_tiny_patch16_224"
IMG = 32


def _model(name=TINY, **kw):
    torch.manual_seed(0)
    return TimmClassifier(name, num_classes=5, pretrained=False, img_size=IMG, **kw)


def _x(n=2):
    return torch.randn(n, 3, IMG, IMG)


class TestRegistry:
    def test_names_registered_with_defaults(self):
        names = backbones.available_backbones()
        for size in ("tiny", "small", "base"):
            base = f"matvit_{size}_patch16_224"
            assert base in names
            for w in FFN_WIDTHS[:-1]:
                assert elastic.submodel_name(base, w) in names
        spec = backbones.resolve_backbone(TINY)
        assert spec.source == "timm" and spec.llrd and spec.pooling == "cls"
        assert spec.patch_size == 16 and spec.default_img_size == 224

    def test_import_order_does_not_matter(self):
        import subprocess
        import sys
        for first in ("src.models.elastic", "src.models.backbones"):
            out = subprocess.run([sys.executable, "-c",
                                  f"import {first}; from src.models.backbones import "
                                  "available_backbones as a; print(len(a()))"],
                                 capture_output=True, text=True, check=True)
            assert int(out.stdout.split()[-1]) >= 12

    def test_tags(self):
        assert [FFN_TAGS[w] for w in FFN_WIDTHS] == ["ffn12", "ffn25", "ffn50", "ffn100"]
        assert elastic.submodel_name(TINY, 0.125) == f"{TINY}.ffn12"

    def test_match_width_rejects_others(self):
        assert elastic.match_width(0.5) == 0.5
        with pytest.raises(ValueError, match="no válido"):
            elastic.match_width(0.3)


class TestWidthSequence:
    def test_deterministic_uniform_and_seeded(self):
        a = [width_at(i) for i in range(2000)]
        assert a == [width_at(i) for i in range(2000)]
        assert a != [width_at(i, seed=1) for i in range(2000)]
        freq = {w: a.count(w) / len(a) for w in FFN_WIDTHS}
        assert all(abs(f - 0.25) < 0.04 for f in freq.values())

    def test_does_not_touch_the_global_rng(self):
        m = _model().train()
        x = _x()
        random.seed(5)
        np.random.seed(5)
        torch.manual_seed(5)
        before = (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state())
        [width_at(i) for i in range(50)]
        for _ in range(3):
            m.backbone(x)     # sin la cabeza: su Dropout sí consume aleatoriedad, el sorteo no
        # el sorteo del ancho no toca el estado global
        after = (random.getstate(), np.random.get_state()[1], torch.get_rng_state())
        assert before[0] == after[0]
        assert np.array_equal(before[1], after[1])
        assert torch.equal(before[2], after[2])

    def test_model_follows_the_sequence_one_width_per_train_forward(self):
        m = _model().train()
        seen = []
        for _ in range(12):
            m(_x())
            seen.append(m.backbone.last_width)
        assert seen == [width_at(i) for i in range(12)]
        assert int(m.backbone.elastic_step) == 12

    def test_same_width_in_every_block(self):
        m = _model().train()
        m(_x())
        h = {b.mlp.active for b in m.backbone.blocks}
        assert len(h) == 1

    def test_resumable_from_the_state_dict(self):
        a = _model().train()
        for _ in range(5):
            a(_x())
        b = _model()
        b.load_state_dict(a.state_dict())
        b.train()
        for i in range(5, 12):
            b(_x())
            assert b.backbone.last_width == width_at(i)

    def test_a_plain_vit_checkpoint_loads_and_starts_at_zero(self):
        plain = TimmClassifier("vit_tiny_patch16_224", num_classes=5, pretrained=False, img_size=IMG)
        m = _model()
        m.load_state_dict(plain.state_dict())            # strict: mismos nombres de parámetros
        assert int(m.backbone.elastic_step) == 0

    def test_eval_is_full_width_unless_fixed(self):
        m = _model().eval()
        full = m(_x())
        assert m.backbone.last_width == 1.0
        m.backbone.set_width(0.25)
        assert m.backbone.last_width == 1.0 and not torch.allclose(m(_x()), full)
        assert m.backbone.last_width == 0.25
        m.backbone.set_width(None)
        assert m.backbone.width == 1.0
        assert int(m.backbone.elastic_step) == 0     # evaluar no avanza el contador

    def test_frozen_backbone_stays_full(self):
        m = _model(freeze_backbone=True)
        m.train()
        m(_x())
        assert m.backbone.last_width == 1.0


class TestNestedFfn:
    def test_full_width_equals_the_plain_vit(self):
        plain = TimmClassifier("vit_tiny_patch16_224", num_classes=5, pretrained=False, img_size=IMG)
        m = _model()
        m.load_state_dict(plain.state_dict())
        x = _x()
        assert torch.allclose(m.eval()(x), plain.eval()(x), atol=1e-6)

    @pytest.mark.parametrize("width", FFN_WIDTHS)
    def test_extracted_submodel_matches_the_elastic_at_that_width(self, width):
        m = _model().eval()
        m.backbone.set_width(width)
        small = extract_submodel(m.backbone, width).eval()
        x = _x()
        assert small.blocks[0].mlp.fc1.out_features == int(width * 768)
        assert torch.allclose(small(x), m.backbone(x), atol=1e-5)

    def test_extracted_submodel_is_a_plain_timm_vit_with_fewer_params(self):
        m = _model()
        small = extract_submodel(m.backbone, 0.25)
        assert type(small).__name__ == "VisionTransformer"
        assert sum(p.numel() for p in small.parameters()) < sum(p.numel() for p in m.backbone.parameters())

    def test_unused_neurons_get_zero_gradient_not_none(self):
        m = _model().train()
        m.backbone.set_width(0.25)
        m(_x()).sum().backward()
        assert all(p.grad is not None for p in m.parameters())   # DDP needs a gradient everywhere
        mlp = m.backbone.blocks[0].mlp
        h = 192
        assert mlp.fc1.weight.grad[h:].abs().sum() == 0 and mlp.fc1.bias.grad[h:].abs().sum() == 0
        assert mlp.fc2.weight.grad[:, h:].abs().sum() == 0
        assert mlp.fc1.weight.grad[:h].abs().sum() > 0 and mlp.fc2.weight.grad[:, :h].abs().sum() > 0

    def test_other_models_cannot_be_made_elastic(self):
        import timm
        with pytest.raises(ValueError, match="VisionTransformer"):
            elastic.make_elastic(timm.create_model("resnet18", pretrained=False), "resnet18", {})
        with pytest.raises(ValueError, match="elástico"):
            extract_submodel(timm.create_model("vit_tiny_patch16_224", pretrained=False), 0.5)

    def test_works_with_grad_checkpointing(self):
        m = _model().train()
        m.set_grad_checkpointing(True)
        m(_x()).sum().backward()
        assert all(p.grad is not None for p in m.parameters())


class TestIndependentSubmodels:
    @pytest.mark.parametrize("width,tag", [(0.125, "ffn12"), (0.25, "ffn25"), (0.5, "ffn50")])
    def test_registered_names_build_the_small_network(self, width, tag):
        m = _model(f"{TINY}.{tag}")
        assert m.backbone.blocks[0].mlp.fc1.out_features == int(width * 768)
        assert type(m.backbone).__name__ == "VisionTransformer"
        m(_x()).sum().backward()

    def test_pretrained_path_copies_the_prefix_of_the_full_weights(self, monkeypatch):
        torch.manual_seed(3)
        full = elastic.timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0,
                                         img_size=IMG)
        real = elastic.timm.create_model
        monkeypatch.setattr(elastic.timm, "create_model",
                            lambda name, pretrained=False, **kw: copy.deepcopy(full) if pretrained
                            else real(name, pretrained=False, **kw))
        small = elastic.build_submodel("vit_tiny_patch16_224", 0.25,
                                       {"pretrained": True, "img_size": IMG})
        assert torch.equal(small.blocks[3].mlp.fc1.weight, full.blocks[3].mlp.fc1.weight[:192])
        assert torch.equal(small.blocks[3].mlp.fc2.weight, full.blocks[3].mlp.fc2.weight[:, :192])
        assert torch.equal(small.patch_embed.proj.weight, full.patch_embed.proj.weight)


class TestIntegration:
    def test_llrd_groups_cover_every_parameter(self):
        m = _model()
        opt = build_llrd_optimizer(m, lr_base=1e-3, weight_decay=0.05, llrd_decay=0.75)
        grouped = {id(p) for g in opt.param_groups for p in g["params"]}
        assert grouped == {id(p) for p in m.parameters() if p.requires_grad}

    def test_img_size_interpolates_the_position_embeddings(self):
        a = TimmClassifier(TINY, num_classes=3, pretrained=False, img_size=64)
        assert a.backbone.pos_embed.shape[1] == (64 // 16) ** 2 + 1
        assert a(torch.randn(1, 3, 64, 64)).shape == (1, 3)

    def test_pooling_mean_is_honoured(self):
        m = TimmClassifier(TINY, num_classes=3, pretrained=False, img_size=IMG, pooling="mean")
        assert m.backbone.global_pool == "avg"

    def test_xray_sees_the_blocks(self):
        from src.training.xray import block_modules
        names = [n for n, _ in block_modules(_model())]
        assert names == [f"backbone.blocks.{i}" for i in range(12)]

    def test_model_parallel_and_fsdp_are_rejected_clearly(self):
        from src.models.model_parallel import ModelParallelViT
        from src.training.fsdp_trainer import shard_model
        with pytest.raises(ValueError, match="FFN elástico"):
            ModelParallelViT(_model(), devices=["cpu", "cpu"])
        with pytest.raises(ValueError, match="elástico"):
            shard_model(_model())

    def test_name_helpers(self):
        assert all(elastic.is_elastic_name(n) for n in ELASTIC_NAMES)
        assert not elastic.is_elastic_name(f"{TINY}.ffn25")
        assert isinstance(_model().backbone, ElasticViT)
