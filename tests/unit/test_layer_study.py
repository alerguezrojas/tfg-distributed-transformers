"""Per-layer study (src/analysis/layer_study.py) on synthetic events. CPU only, no torch."""
import math

import numpy as np
import pytest

from src.analysis import layer_study as ls

BLOCKS = 4


def _acts(epoch, batch, scale=1.0):
    mods = [{"id": "backbone.patch_embed", "act_rms": 1.0, "grad_rms": 1e-4}]
    for i in range(BLOCKS):
        mods.append({"id": f"backbone.blocks.{i}", "act_rms": scale * (i + 1),
                     "grad_rms": 1e-4 / scale, "rel_update": 0.5,
                     "eff_rank": 10.0, "eff_rank_frac": 0.1 * (i + 1) + 0.01 * epoch})
        mods.append({"id": f"backbone.blocks.{i}.attn", "act_rms": 1.0, "grad_rms": 1e-4})
    att = [{"id": f"backbone.blocks.{i}", "entropy": [0.5, 0.7]} for i in range(BLOCKS)]
    return {"type": "activations", "epoch": epoch, "batch": batch, "modules": mods,
            "attention": att}


def _layers(epoch, batch, decay=0.75):
    groups = [{"name": "backbone.patch_embed", "grad_norm": 1.0, "weight_norm": 2.0,
               "update_ratio": 1e-6}]
    for i in range(BLOCKS):   # step = update_ratio * weight_norm follows decay^(L-1-i)
        groups.append({"name": f"backbone.blocks.{i}", "grad_norm": 1.0, "weight_norm": 10.0,
                       "update_ratio": 1e-4 * decay ** (BLOCKS - 1 - i)})
    groups.append({"name": "head.1", "grad_norm": 1.0, "weight_norm": 1.0, "update_ratio": None})
    return {"type": "layers", "epoch": epoch, "batch": batch, "groups": groups}


def _events(epochs=3, per_epoch=2):
    ev = [{"type": "run_start"}]
    for e in range(1, epochs + 1):
        for b in range(per_epoch):
            ev += [_acts(e, 10 * (b + 1), scale=e), _layers(e, 10 * (b + 1))]
        ev.append({"type": "epoch_end", "epoch": e})
    return ev


def test_activation_series_keeps_only_blocks_in_depth_order():
    s = ls.activation_series(_events(), "eff_rank_frac")
    assert s.names == tuple(f"backbone.blocks.{i}" for i in range(BLOCKS))
    assert s.values.shape == (6, BLOCKS)
    assert list(s.epoch) == [1, 1, 2, 2, 3, 3]
    assert np.all(np.diff(s.t) > 0) and s.t[0] >= 0 and s.t[-1] < 3


def test_group_series_and_step_norm():
    ur = ls.group_series(_events(), "update_ratio")
    assert ur.names[0] == "backbone.patch_embed" and ur.names[-1] == "head.1"
    assert np.isnan(ur.values[:, -1]).all()                     # None -> NaN
    step = ls.group_series(_events(), ls.STEP)
    assert step.values[0, 1] == pytest.approx(1e-4 * 0.75 ** 3 * 10.0)


def test_entropy_is_the_mean_over_heads():
    s = ls.entropy_series(_events())
    assert s.names == tuple(f"backbone.blocks.{i}" for i in range(BLOCKS))
    assert np.allclose(s.values, 0.6)


def test_unknown_metrics_raise():
    with pytest.raises(ValueError):
        ls.activation_series([], "weight_norm")
    with pytest.raises(ValueError):
        ls.group_series([], "act_rms")


def test_epoch_matrix_uses_geometric_median_for_log_metrics():
    ev = [_acts(1, 10, scale=1.0), _acts(1, 20, scale=100.0)]
    epochs, m = ls.epoch_matrix(ls.activation_series(ev, "act_rms"))
    assert list(epochs) == [1]
    assert m[0, 0] == pytest.approx(10.0)                        # sqrt(1 * 100)
    epochs, m = ls.epoch_matrix(ls.activation_series(_events(), "eff_rank_frac"))
    assert list(epochs) == [1, 2, 3] and m[2, 0] == pytest.approx(0.13)


def test_depth_profile_and_change():
    s = ls.activation_series(_events(), "eff_rank_frac")
    assert ls.depth_profile(s, [1]) == pytest.approx([0.11, 0.21, 0.31, 0.41])
    assert ls.change(s) == pytest.approx([0.02] * BLOCKS)
    g = ls.activation_series(_events(), "act_rms")
    assert ls.change(g) == pytest.approx([math.log10(3)] * BLOCKS)   # log10 ratio


def test_llrd_check_recovers_the_schedule():
    chk = ls.llrd_check(_events(), decay=0.75)
    assert chk.blocks == BLOCKS
    assert chk.fraction == pytest.approx(1.0) and chk.r2 == pytest.approx(1.0)
    flat = ls.llrd_check([_layers(e, 10, decay=1.0) for e in (1, 2)], decay=0.75)
    assert flat.fraction == pytest.approx(0.0, abs=1e-9)
    assert ls.llrd_check(_events(), decay=0.0) is None
    assert ls.llrd_check([], decay=0.75) is None


def test_block_index_and_llrd_units():
    assert ls.block_index("backbone.blocks.7") == 7
    assert ls.block_index("backbone.layers.2") is None and ls.block_index("head.1") is None
    assert ls.is_llrd_unit("backbone.blocks.3") and ls.is_llrd_unit("backbone.layer2.1")
    assert not ls.is_llrd_unit("backbone.layers.2") and not ls.is_llrd_unit("backbone.norm")


def test_llrd_check_with_scale_for_resnet_names():
    def lay(epoch):
        groups = [{"name": "backbone.conv1", "weight_norm": 1.0, "update_ratio": 1e-6}]
        for k, name in enumerate(["layer1.0", "layer1.1", "layer2.0", "layer2.1"]):
            groups.append({"name": f"backbone.{name}", "weight_norm": 1.0,
                           "update_ratio": 1e-4 * (0.75 ** 0.5) ** (3 - k)})
        return {"type": "layers", "epoch": epoch, "batch": 10, "groups": groups}
    chk = ls.llrd_check([lay(1), lay(2)], decay=0.75, scale=0.5)
    assert chk.blocks == 4 and chk.fraction == pytest.approx(1.0)


def test_readings_flag_collapse_and_low_entropy():
    ev = _events()
    codes = {r.code: r for r in ls.readings(ev)}
    assert codes["min_rank"].level == "info" and codes["min_rank"].value == pytest.approx(0.13)
    assert codes["min_entropy"].level == "info"
    low = [_acts(1, 10)]
    for m in low[0]["modules"]:
        if "eff_rank_frac" in m:
            m["eff_rank_frac"] = 0.01
    low[0]["attention"] = [{"id": "backbone.blocks.0", "entropy": [0.05, 0.1]}]
    codes = {r.code: r for r in ls.readings(low)}
    assert codes["min_rank"].level == "warning" and codes["min_entropy"].level == "warning"
    assert ls.readings([]) == []


def test_summary_by_epoch_aligns_every_metric():
    out = ls.summary_by_epoch(_events())
    assert list(out["epoch"]) == [1, 2, 3]
    assert set(ls.ALL_METRICS) <= set(out)
    assert out["act_rms"][2] - out["act_rms"][0] == pytest.approx(math.log10(3), rel=1e-6)
    assert all(len(v) == 3 for v in out.values())


def test_llrd_check_sorts_blocks_by_number_not_by_log_order():
    ev = _events()
    for e in ev:
        if e["type"] == "layers":
            e["groups"] = e["groups"][:1] + e["groups"][1:-1][::-1] + e["groups"][-1:]
    assert ls.llrd_check(ev, decay=0.75).fraction == pytest.approx(1.0)


def test_llrd_profile_lists_blocks_in_order_with_their_step():
    names, steps = ls.llrd_profile(_events())
    assert names == sorted(names, key=lambda n: int(n.rsplit(".", 1)[1]))
    assert all(ls.is_llrd_unit(n) for n in names) and len(steps) == len(names)
    assert ls.llrd_profile([]) == ([], pytest.approx([]))


def test_is_valid_decay():
    assert ls.is_valid_decay(0.75) and ls.is_valid_decay("0.5")
    assert not any(ls.is_valid_decay(d) for d in (0, 1, 1.5, -0.1, None, "x", float("nan")))
