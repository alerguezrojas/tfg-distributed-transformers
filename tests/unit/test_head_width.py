"""The classification head takes the width the backbone really returns.

Regression test (18/12/2026): timm models with a pre-logits layer (MobileNetV3's ``conv_head``)
return ``head_hidden_size`` features once their classifier is dropped, not ``num_features``;
the head was built with ``num_features`` and the first forward failed (1280 vs 960).
"""
import pytest
import torch

from src.models.vit import TimmClassifier


@pytest.mark.parametrize("name", ["mobilenetv3_small_050", "resnet18", "vit_tiny_patch16_224"])
def test_head_matches_the_backbone_output(name):
    model = TimmClassifier(name, num_classes=5, pretrained=False).eval()
    with torch.no_grad():
        features = model.backbone(torch.zeros(1, 3, 224, 224))
    assert model.head[1].in_features == features.shape[1]
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 5)
