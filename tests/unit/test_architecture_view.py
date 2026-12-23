"""Pure helpers of the Inspector's Architecture view (src/views/architecture_view.py)."""
import math

import numpy as np
import pytest

from src.views.architecture_view import (
    as_layer_events, color_range, diagnose, drawable_nodes, entropy_matrix, fmt_params,
    generic_rows, block_count, nearest_layers, samples, scaled, short, spec_of, stage_rows, values,
)

ARCH = {"family": "vit", "nodes": [
    {"id": "backbone.cls_token", "kind": "token", "params": 192, "parts": []},
    {"id": "backbone.patch_embed", "kind": "embed", "params": 9000, "parts": []},
    {"id": "backbone.blocks.0", "kind": "block", "params": 5, "heads": 3,
     "parts": [{"id": "backbone.blocks.0.attn", "label": "attn"}]},
    {"id": "backbone.blocks.1", "kind": "block", "params": 5, "heads": 3, "parts": []},
    {"id": "head.1", "kind": "head", "params": 10, "parts": []},
]}


def _act(grad0=1.0, grad1=1.0, upd=(0.5, 0.5), ent=((0.5, 0.6, 0.7), (0.4, 0.5, 0.6)),
         epoch=1, batch=1):
    return {"epoch": epoch, "batch": batch, "modules": [
        {"id": "backbone.blocks.0", "act_rms": 1.0, "grad_rms": grad0, "rel_update": upd[0]},
        {"id": "backbone.blocks.0.attn", "act_rms": 0.2, "grad_rms": 0.1},
        {"id": "backbone.blocks.1", "act_rms": 2.0, "grad_rms": grad1, "rel_update": upd[1]}],
        "attention": [{"id": "backbone.blocks.0", "entropy": list(ent[0])},
                      {"id": "backbone.blocks.1", "entropy": list(ent[1])}]}


def test_tokens_are_folded_into_the_embedding():
    nodes = drawable_nodes(ARCH)
    assert [n["id"] for n in nodes][0] == "backbone.patch_embed"
    assert nodes[0]["tokens"] == ["cls_token"]
    assert short("backbone.blocks.3") == "blocks.3" and short("head.1") == "head.1"


def test_spec_of_accepts_only_a_well_formed_spec():
    spec = {"family": "vit", "table": [{"stage": "Head", "operator": "Linear 192 → 5",
                                        "shape": "5", "blocks": None, "params": 965}]}
    assert spec_of({**ARCH, "spec": spec}) is spec
    assert spec_of(ARCH) is None                                 # run of an older version
    assert spec_of({"spec": {"family": "vit"}}) is None          # no table
    assert spec_of({"spec": "damaged"}) is None
    assert spec_of(None) is None


def test_stage_and_generic_tables():
    spec = {"family": "vit", "table": [{"stage": "Head", "operator": "Linear 192 → 5",
                                        "shape": "5", "blocks": None, "params": 965}, "junk"]}
    assert stage_rows(spec) == [{"Stage": "Head", "Operator": "Linear 192 → 5",
                                 "Output shape": "5", "Blocks": "", "Parameters": "965"}]
    rows = generic_rows({"nodes": [*ARCH["nodes"][:2], {**ARCH["nodes"][2], "shape": [197, 192]}]})
    assert [r["Module"] for r in rows] == ["patch_embed", "blocks.0"]
    assert rows[1]["Output shape"] == "197 × 192"
    assert rows[0]["Output shape"] == "-"
    assert generic_rows(None) == []
    assert fmt_params(9000) == "9.0 k"
    assert fmt_params(2.5e6) == "2.50 M"


def test_values_by_source():
    act = _act()
    assert values("act_rms", act, None)["backbone.blocks.0.attn"] == 0.2
    assert values("entropy", act, None)["backbone.blocks.0"] == pytest.approx(0.6)
    lay = {"groups": [{"name": "backbone.blocks.0", "update_ratio": 1e-3},
                      {"name": "x", "update_ratio": None}]}
    assert values("update_ratio", act, lay) == {"backbone.blocks.0": 1e-3}


def test_nearest_layers_is_the_latest_at_or_before():
    lay = [{"epoch": 1, "batch": 10}, {"epoch": 1, "batch": 20}, {"epoch": 2, "batch": 10}]
    assert nearest_layers(lay, 1, 21)["batch"] == 20
    assert nearest_layers(lay, 2, 5)["batch"] == 20
    assert nearest_layers(lay, 1, 5) is None


def test_colour_scale_log_and_flat():
    lo, hi = color_range([1e-3, 1e-1, 0.0, math.nan], log=True)
    assert (lo, hi) == pytest.approx((-3, -1))
    assert scaled(1e-2, True, lo, hi) == pytest.approx(0.5)
    assert scaled(0.0, True, lo, hi) is None
    assert color_range([2.0, 2.0], log=False) == (1.5, 2.5)


def test_samples_and_layer_event_shape():
    acts = [_act(batch=1), _act(batch=11, epoch=2)]
    assert samples(acts) == [(1, 1), (2, 11)]
    ev = as_layer_events(acts, "act_rms", nodes_only=["backbone.blocks.1"])
    assert ev[1]["groups"] == [{"name": "backbone.blocks.1", "act_rms": 2.0}]


def test_entropy_matrix_pads_ragged_heads():
    blocks, z = entropy_matrix({"attention": [{"id": "backbone.blocks.0", "entropy": [0.1]},
                                              {"id": "backbone.blocks.1",
                                               "entropy": [0.2, 0.3]}]})
    assert blocks == ["blocks.0", "blocks.1"]
    assert z.shape == (2, 2) and np.isnan(z[0, 1])


def test_diagnose_flags_vanishing_gradient_idle_blocks_and_collapse():
    found = diagnose(ARCH, _act(grad0=1e-5, grad1=1.0, upd=(1e-5, 0.3),
                                ent=((0.05, 0.05, 0.05), (0.5, 0.5, 0.5))))
    text = " ".join(m for _, m in found)
    assert "vanishing" in text and "barely change" in text and "collapse" in text
    assert all(level in ("ok", "info", "warn") for level, _ in found)


def test_diagnose_rank_collapse_rule():
    def act(f0, f1):
        a = _act()
        for m, f in zip((a["modules"][0], a["modules"][2]), (f0, f1)):
            m["eff_rank_frac"] = f
        return a
    bad = diagnose(ARCH, act(0.02, 0.6))
    assert any(lvl == "warn" and "Rank collapse in blocks.0" in m for lvl, m in bad)
    good = diagnose(ARCH, act(0.3, 0.6))
    assert any(lvl == "ok" and "No rank collapse" in m for lvl, m in good)
    assert not any("Rank collapse" in m for _, m in good)
    assert values("eff_rank_frac", act(0.3, 0.6), None)["backbone.blocks.1"] == 0.6


def test_diagnose_healthy_sample():
    found = diagnose(ARCH, _act(), {"groups": [{"name": "backbone.blocks.0",
                                                "update_ratio": 1e-3}]})
    assert [level for level, _ in found] == ["ok", "ok"]
    assert diagnose(None, _act()) == []


def test_malformed_events_never_raise():
    bad_arch = {"nodes": [{"id": 3}, "x", {"id": "backbone.blocks.0", "kind": "block",
                                            "parts": [{"label": "no id"}, 5]}]}
    nodes = drawable_nodes(bad_arch)
    assert [n["id"] for n in nodes] == ["backbone.blocks.0"] and nodes[0]["parts"] == []
    bad_act = {"modules": ["x", {"id": None}, {"id": "a", "act_rms": "?"}],
               "attention": [{"id": "a", "entropy": 0.5}, 7, {"id": "b", "entropy": []}]}
    for metric in ("act_rms", "entropy", "update_ratio"):
        assert values(metric, bad_act, {"groups": "nope"}) == {}
    assert entropy_matrix(bad_act)[0] == []
    assert diagnose(bad_arch, bad_act) == [] or isinstance(diagnose(bad_arch, bad_act), list)


def test_block_count_is_the_per_block_values_of_the_detail():
    spec = {"detail": {"columns": [{"ops": [{"ids": []}, {"ids": ["a.0", "a.1", "a.2"]}]}]}}
    assert block_count(spec) == 3
    assert block_count({"detail": None}) == 0
    assert block_count({}) == 0
