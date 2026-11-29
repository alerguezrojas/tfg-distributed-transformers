"""arch_figure: spec -> SVG (src/web/arch_figure.py). Valid XML, the numbers of the spec, no emoji,
colour only when a metric is given."""
import re
import xml.etree.ElementTree as ET

import pytest
import timm

from src.models.arch_spec import arch_spec
from src.web.arch_figure import render_svg, viridis

_NS = "{http://www.w3.org/2000/svg}"
# Ranges of emoji and pictographs (the arrows and × of the figure are not among them).
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")


def _spec(name, size=224, **kw):
    return arch_spec(timm.create_model(name, pretrained=False, num_classes=7, **kw), size)


@pytest.fixture(scope="module")
def specs():
    return {
        "vit": _spec("vit_tiny_patch16_224", 64, img_size=64, depth=3, num_heads=6, embed_dim=96),
        "swin": _spec("swin_tiny_patch4_window7_224", embed_dim=32, depths=(1, 2, 1, 1),
                      num_heads=(1, 2, 4, 8)),
        "swinv2": _spec("swinv2_tiny_window8_256", 256, embed_dim=24, depths=(1, 2, 1, 1),
                        num_heads=(1, 2, 3, 4)),
        "convnext": _spec("convnext_atto", 64, depths=(1, 2, 1, 1), dims=(8, 16, 32, 64)),
        "resnet18": _spec("resnet18", 64, layers=[1, 2, 1, 1]),
        "resnet50": _spec("resnet50", 64, layers=[1, 1, 2, 1], channels=(8, 16, 32, 64)),
        "efficientnet": _spec("efficientnet_b0"),
        "other": _spec("regnetx_002", 64),
    }


def _texts(svg):
    """The text of the figure (the no-break spaces that keep ``stride 2`` together as spaces)."""
    return [(t.text or "").replace(chr(160), " ") for t in ET.fromstring(svg).iter(f"{_NS}text")]


def _values(spec):
    """One value per id the spec references (what the monitor would give)."""
    ids = {i for n in spec["nodes"] for i in n["ids"] + n["cells"]}
    ids |= {i for r in spec["table"] for i in r["ids"]}
    ids |= {i for c in (spec["detail"] or {"columns": []})["columns"] for o in c["ops"]
            for i in o["ids"]}
    return {i: 10 ** (-3 + 0.1 * k) for k, i in enumerate(sorted(ids))}


@pytest.mark.parametrize("theme", ["auto", "light", "dark", "inherit"])
def test_every_family_gives_valid_svg(specs, theme):
    for key, spec in specs.items():
        root = ET.fromstring(render_svg(spec, theme=theme))
        assert root.tag == f"{_NS}svg" and root.get("viewBox").startswith("0 0 1100 ")
        assert float(root.get("width")) <= 1100


def test_theme_sets_the_text_colour_only_when_asked(specs):
    s = specs["vit"]
    assert "color:#E5E7EB" in render_svg(s, theme="dark")
    assert "color:#1F2933" in render_svg(s, theme="light")
    assert "prefers-color-scheme:dark" in render_svg(s, theme="auto")
    inherit = render_svg(s, theme="inherit")
    assert "color:#" not in inherit and "prefers-color-scheme" not in inherit
    assert 'fill="currentColor"' in inherit                    # text takes the page's colour


def test_figure_shows_the_numbers_of_the_spec(specs):
    t = " | ".join(_texts(render_svg(specs["vit"])))
    for needle in ("Transformer Encoder × 3", "6 heads", "d_h = 16", "96 to 384 to 96", "pre-norm",
                   "17 × 96", "16 patches of 16×16", "class", "7 classes", "Dosovitskiy"):
        assert needle in t, needle
    t = " | ".join(_texts(render_svg(specs["swin"])))
    for needle in ("Stage 1", "Stage 4", "H/4", "H/32", "8C", "56 × 56 × 32", "7 × 7 × 256",
                   "W-MSA", "SW-MSA", "shift 3", "window 7×7", "Liu et al."):
        assert needle in t.replace(" ", " "), needle
    t = " | ".join(_texts(render_svg(specs["resnet50"]))).replace(" ", " ")
    for needle in ("conv2_x", "conv5_x", "Bottleneck × 2", "[1×1, 32], [3×3, 32], [1×1, 128]",
                   "1×1 conv, 32", "He et al."):
        assert needle in t, needle
    t = " | ".join(_texts(render_svg(specs["efficientnet"]))).replace(" ", " ")
    for needle in ("MBConv6, k5×5, SE 0.25", "112 × 112", "1280", "Tan and Le",
                   "Squeeze-and-Excitation"):
        assert needle in t, needle
    t = " | ".join(_texts(render_svg(specs["convnext"]))).replace(" ", " ")
    assert "Depthwise conv 7×7" in t and "ConvNeXt Block × 2" in t


def test_unknown_family_is_a_table_without_drawing(specs):
    svg = render_svg(specs["other"])
    t = _texts(svg)
    assert "Module" in t and "RegStage" in t and any("only the top-level modules" in x for x in t)
    assert "<rect" not in svg and "marker-end" not in svg            # no invented diagram


def test_no_emoji_anywhere(specs):
    for spec in specs.values():
        for values in (None, _values(spec)):
            assert not _EMOJI.search(render_svg(spec, values))


def test_colour_only_appears_with_values(specs):
    scale = {viridis(i / 9).upper() for i in range(10)}
    for key in ("vit", "swin", "convnext", "resnet18", "efficientnet"):
        spec = specs[key]
        plain = render_svg(spec).upper()
        assert not any(c in plain for c in scale) and "no data" not in plain
        live = render_svg(spec, _values(spec), log=True, label="Activation RMS")
        assert any(c in live.upper() for c in scale), key
        assert "Activation RMS" in _texts(live) and "no data" in _texts(live)


def test_stacks_get_one_cell_per_block_in_live_mode(specs):
    def cells(svg):
        return len([r for r in ET.fromstring(svg).iter(f"{_NS}rect") if r.get("class") == "av-cell"])
    vit = specs["vit"]
    assert cells(render_svg(vit)) == 0
    assert cells(render_svg(vit, _values(vit))) == 3                  # depth
    swin = specs["swin"]
    assert cells(render_svg(swin, _values(swin))) == 1 + 2 + 1 + 1    # blocks of the four stages
    r50 = specs["resnet50"]
    assert cells(render_svg(r50, _values(r50))) == 1 + 1 + 2 + 1


def test_cells_without_a_value_are_drawn_as_no_data(specs):
    vit = specs["vit"]
    ids = {i: v for i, v in _values(vit).items() if i != "blocks.1"}
    svg = render_svg(vit, ids)
    assert 'fill="#8A9099" fill-opacity="0.18"' in svg and "no data" in _texts(svg)


def test_log_scale_ignores_non_positive_values_and_fixed_range_is_honoured(specs):
    vit = specs["vit"]
    vals = {**_values(vit), "blocks.0": 0.0}
    render_svg(vit, vals, log=True)                                   # must not raise
    svg = render_svg(vit, _values(vit), vmin=0.0, vmax=1.0)
    t = _texts(svg)
    assert "0" in t and "1" in t


def test_viridis_endpoints_and_clamping():
    assert viridis(0.0) == "#440154" and viridis(1.0) == "#FDE725"
    assert viridis(-5) == viridis(0.0) and viridis(7) == viridis(1.0)
