"""Fichas de modelos (src/models/cards.py) y sus medidas (src/models/sheets.json): cada ficha tiene
las suyas, coinciden con la red construida y cubren los backbones registrados."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from src.models.backbones import available_backbones, resolve_backbone
from src.models.cards import CARDS, FAMILIES, card_for, sheets, split_tag, training_sets
from src.performance_model import MODEL_TABLE

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def builder():
    spec = importlib.util.spec_from_file_location("build_model_sheets", ROOT / "scripts" / "build_model_sheets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_card_has_its_measures_and_a_family():
    assert set(sheets()) == {c.id for c in CARDS}
    assert all(c.family in FAMILIES and c.papers and all(c.headline) for c in CARDS)
    assert len({c.id for c in CARDS}) == len(CARDS)


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c.id)
def test_the_stages_add_up_to_the_network(card):
    s = sheets()[card.id]
    assert sum(t["gflops"] for t in s["stages"]) == pytest.approx(s["gflops"], rel=0.01)
    assert 0.98 * s["params"] < sum(t["params"] for t in s["stages"]) <= s["params"]
    assert len(s["seen"]) == sum(t["blocks"] for t in s["stages"])
    assert s["seen"][-1] == [0, 0, s["img_size"], s["img_size"]]
    areas = [(x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in s["seen"]]
    assert all(a > 0 for a in areas)


@pytest.mark.parametrize("card", CARDS, ids=lambda c: c.id)
def test_the_parameters_are_those_of_the_real_network(card, builder):
    """Built on the meta device: no memory, no weights."""
    with torch.device("meta"):
        net, meta = builder.build(card.id, card.img_size)
    s = sheets()[card.id]
    assert sum(p.numel() for p in net.parameters()) == s["params"]
    assert (meta["default_tag"], meta["license"]) == (s["default_tag"], s["license"])
    assert builder.block_shape(net) == s["block"]


def test_the_measures_of_a_network_come_out_again(builder):
    """The whole measurement, on the two lightest kinds: attention and convolution."""
    for name in ("vit_tiny_patch16_224", "efficientnet_b0"):
        again = builder.sheet(card_for(name))
        saved = {k: v for k, v in sheets()[name].items() if k != "measured"}
        assert again["stages"] == saved["stages"] and again["seen"] == saved["seen"]
        assert again["gflops"] == saved["gflops"]
        assert again["saved_gb"] == pytest.approx(saved["saved_gb"], rel=0.02)


def test_what_a_block_sees_is_the_known_receptive_field():
    """ResNet-50: 35 px after its first stage, 91 after the second; one 7 x 7 window of 4 px patches."""
    resnet = [b[2] - b[0] for b in sheets()["resnet50"]["seen"]]
    assert (resnet[2], resnet[6]) == (35, 91)
    assert sheets()["swin_tiny_patch4_window7_224"]["seen"][0][2] - sheets()["swin_tiny_patch4_window7_224"]["seen"][0][0] == 28
    assert sheets()["vit_base_patch16_224"]["seen"][0] == [0, 0, 224, 224]


def test_the_measures_agree_with_the_table_of_the_predictor():
    for card in CARDS:
        entry = MODEL_TABLE.get(card.id)
        if entry:
            assert sheets()[card.id]["gflops"] == pytest.approx(entry.gflops_fwd, rel=0.05)
            assert sheets()[card.id]["saved_gb"] == pytest.approx(entry.saved_gb_per_img, rel=0.02)


def test_every_registered_backbone_has_a_card_with_its_licence():
    for name in available_backbones():
        card = card_for(name)
        assert card is not None, name
        spec = resolve_backbone(name)
        assert card.non_commercial == spec.non_commercial and sheets()[card.id]["license"] == spec.license


def test_weights_tags_are_grouped_and_read():
    assert split_tag("vit_base_patch16_224.augreg2_in21k_ft_in1k") == ("vit_base_patch16_224", "augreg2_in21k_ft_in1k")
    assert card_for("convnext_tiny.fb_in22k") is card_for("convnext_tiny")
    assert card_for("ijepa_vith14_22k").id == "ijepa_vith14_1k"
    assert card_for("") is None and card_for("otra_red") is None
    assert training_sets("augreg_in21k_ft_in1k") == (False, ("ImageNet-21k", "ImageNet-1k"))
    assert training_sets("mim_in22k") == (True, ("ImageNet-22k",))
    assert training_sets("raro") == (False, ())
