"""La lectura de cada bloque durante el entrenamiento (src/training/depth.py), con redes de verdad."""
import warnings

import numpy as np
import pytest
import torch

from src.models.vit import TimmClassifier
from src.training import depth
from src.training.depth import DepthReader
from src.training.monitor import last_linear

N, CLASSES = 14, 3


def _read(model, probabilities=torch.sigmoid, size=32, batches=2):
    model.eval()
    images = torch.randn(N, 3, size, size, generator=torch.Generator().manual_seed(0))
    targets = np.eye(CLASSES, dtype=np.uint8)[np.arange(N) % CLASSES]
    reader = DepthReader(model, last_linear(model), probabilities, N)
    with torch.no_grad(), reader:
        probs = torch.cat([probabilities(model(b)) for b in images.chunk(batches)]).numpy()
    return reader, reader.arrays(probs, targets), probs, images


def _model(name, **kw):
    torch.manual_seed(0)
    return TimmClassifier(name, num_classes=CLASSES, pretrained=False, **kw)


@pytest.mark.parametrize("name", ["vit_tiny_patch16_224", "deit3_small_patch16_224", "eva02_tiny_patch14_224"])
def test_a_vit_is_read_after_every_block(name):
    size = 56
    _, out, probs, _ = _read(_model(name, img_size=size), size=size)
    assert out["depth_probs"].shape == (12, N, CLASSES) and out["depth_near"].shape == (12, N)
    assert out["depth_blocks"].tolist() == [f"backbone.blocks.{i}" for i in range(12)]
    np.testing.assert_allclose(out["depth_probs"][-1], probs, atol=1e-3)    # the last one is the real answer


def test_an_early_answer_is_the_one_of_the_network_cut_there():
    model = _model("vit_tiny_patch16_224", img_size=32)
    _, out, _, images = _read(model)
    model.backbone.blocks = model.backbone.blocks[:5]
    with torch.no_grad():
        cut = torch.sigmoid(model(images)).numpy()
    np.testing.assert_allclose(out["depth_probs"][4], cut, atol=1e-3)
    assert np.abs(out["depth_probs"][3] - cut).max() > 1e-3


@pytest.mark.parametrize("name,size", [("resnet18", 32), ("swin_tiny_patch4_window7_224", 224), ("convnext_atto", 32)])
def test_the_rest_only_say_how_ordered_the_images_are(name, size):
    _, out, _, _ = _read(_model(name), size=size, batches=1)
    assert "depth_probs" not in out
    assert out["depth_near"].shape == (len(out["depth_blocks"]), N)
    assert ((out["depth_near"] >= 0) & (out["depth_near"] <= 1)).all()


@pytest.mark.parametrize("name,first,last", [
    ("swin_tiny_patch4_window7_224", 96, 768),      # channels last
    ("mambaout_femto", 48, 288), ("gcvit_xxtiny", 64, 512),         # channels last too, and nothing says so
    ("tiny_vit_5m_224", 64, 320),       # it starts channels first and ends channels last
    ("resnet18", 64, 512),
])
def test_the_mean_of_a_block_is_over_its_patches_not_its_channels(name, first, last):
    model = _model(name).eval()
    reader = DepthReader(model, last_linear(model), torch.sigmoid, 2)
    with torch.no_grad(), reader:
        model(torch.randn(2, 3, 224, 224))
    assert reader._mean[0][0].shape == (2, first)
    assert reader._mean[-1][0].shape == (2, last)


def test_a_frozen_backbone_is_read_too():
    _, out, _, _ = _read(_model("vit_tiny_patch16_224", img_size=32, freeze_backbone=True))
    assert out["depth_probs"].shape == (12, N, CLASSES)


def test_the_blocks_that_only_return_the_class_token_are_left_out():
    _, out, _, _ = _read(_model("cait_xxs24_224"), size=224, batches=1)
    assert out["depth_near"].shape == (24, N)
    assert len(out["depth_blocks"]) == 24
    assert "depth_probs" not in out


def test_the_blocks_go_in_the_order_they_run():
    _, out, _, _ = _read(_model("twins_svt_small"), size=224, batches=1)
    names = out["depth_blocks"].tolist()
    assert names.index("backbone.patch_embeds.1") > names.index("backbone.blocks.0.0")
    assert names[-1].startswith("backbone.blocks.3")


def test_an_image_that_is_not_square_has_no_neighbours():
    assert depth._channel_axis((2, 7, 7, 320)) == 3
    assert depth._channel_axis((2, 64, 56, 56)) == 1
    assert depth._channel_axis((2, 56, 56, 56)) is None
    assert depth._channel_axis((2, 64, 28, 56)) is None


def test_a_head_read_in_another_way_is_left_without_the_early_answers():
    model = _model("vit_tiny_patch16_224", img_size=32)
    real = model.forward
    model.forward = lambda x: real(x) + 1.0         # something after the head that the reader cannot know
    _, out, _, _ = _read(model)
    assert "depth_probs" not in out and "depth_near" in out


def test_a_network_that_diverged_has_nothing_to_say():
    model = _model("vit_tiny_patch16_224", img_size=32)
    torch.nn.init.constant_(model.backbone.blocks[6].mlp.fc1.weight, float("nan"))
    assert _read(model)[1] == {}


def test_too_many_images_or_classes_are_not_read(monkeypatch):
    monkeypatch.setattr(depth, "MAX_IMAGES", N - 1)
    assert set(_read(_model("vit_tiny_patch16_224", img_size=32))[1]) == {"depth_blocks", "depth_probs"}
    monkeypatch.setattr(depth, "MAX_VALUES", 12 * N * CLASSES - 1)
    reader, out, _, _ = _read(_model("vit_tiny_patch16_224", img_size=32))
    assert out == {} and reader._handles == []


@pytest.mark.parametrize("name", ["vit_tiny_patch16_224", "resnet18"])
def test_how_the_images_are_arranged_and_how_much_that_changed(name):
    """A block that did not change is as it was; from the one that did, the later ones are not."""
    model = _model(name, **({"img_size": 32} if "vit" in name else {}))
    reader, out, probs, _ = _read(model)
    blocks, targets = len(out["depth_blocks"]), np.eye(CLASSES, dtype=np.uint8)[np.arange(N) % CLASSES]
    assert out["depth_plane"].shape == (blocks, N, 2) and "depth_same" not in out      # nothing to compare with
    np.testing.assert_allclose((out["depth_plane"].astype(np.float64) ** 2).sum(axis=2).mean(axis=1), 1, atol=1e-2)
    assert ((out["depth_kept"] > 0) & (out["depth_kept"] <= 1)).all()
    start = reader.means()
    changed = blocks // 2
    with torch.no_grad():
        for p in dict(model.named_modules())[out["depth_blocks"][changed]].parameters():
            p.add_(torch.randn_like(p))
    after, _, _, _ = _read(model)
    same = after.arrays(probs, targets, start)["depth_same"]
    np.testing.assert_allclose(same[:changed], 1, atol=1e-6)
    assert (same[changed:] < 0.999).all()
    assert "depth_same" not in after.arrays(probs, targets, {"another": start[out["depth_blocks"][0]]})


def test_a_failure_stops_its_reading_and_neither_the_other_nor_the_forward():
    model = _model("vit_tiny_patch16_224", img_size=32)
    model.backbone.forward_head = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("other signature"))
    model.backbone.forward = model.backbone.forward_features
    model.head = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LazyLinear(CLASSES))
    model(torch.zeros(1, 3, 32, 32))
    reader, out, probs, _ = _read(model)
    assert set(out) == {"depth_near", "depth_blocks", "depth_plane", "depth_kept"}
    assert probs.shape == (N, CLASSES)
    assert "other signature" in str(reader.error) and reader._handles == []


def test_the_hooks_of_the_network_only_see_the_real_pass():
    model = _model("vit_tiny_patch16_224", img_size=32).eval()
    seen = {"norm": 0, "head": 0}
    model.backbone.norm.register_forward_hook(lambda *_a: seen.__setitem__("norm", seen["norm"] + 1))
    last_linear(model).register_forward_hook(lambda *_a: seen.__setitem__("head", seen["head"] + 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _read(model, batches=1)
    assert seen == {"norm": 1, "head": 1}
