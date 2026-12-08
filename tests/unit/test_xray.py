"""X-ray (docs/diseno_radiografia.md): contract of the sample and step files, attention
recomputed like the materialised one, rollout, and that observing changes nothing."""
import numpy as np
import pytest
import torch

from src.models.vit import TimmClassifier
from src.training import xray
from src.training.monitor import XRAY_DEFAULTS, monitor_config
from src.training.xray import (
    StepXRay, activation_stats, aggregate_keys, attention_probs, attention_rows,
    block_modules, capture_sample, query_indices, rollout_row, rollout_step, units_off,
)

CFG = {**XRAY_DEFAULTS, "enabled": True, "step_batch": 2}
SWIN = "swin_tiny_patch4_window7_224"


def _vit(**kw):
    torch.manual_seed(0)
    return TimmClassifier("vit_tiny_patch16_224", num_classes=3, pretrained=False,
                          img_size=32, **kw)


def _images(n=2, size=32):
    return torch.randn(n, 3, size, size, generator=torch.Generator().manual_seed(1))


class Holder:
    def __init__(self, model, optimizer=None, scaler=None):
        self.model, self.optimizer, self._scaler = model, optimizer, scaler
        self.last_backward_scaled = scaler is not None


class FakeScaler:
    def __init__(self, scale):
        self.scale = scale

    def is_enabled(self):
        return True

    def get_scale(self):
        return self.scale


def _run(model, mon=None, n_batches=3, epochs=1, optimizer=None, size=32):
    """A minimal SGD loop that calls the listener like the Trainer does."""
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)                          # dropout draws from the global generator
    opt = optimizer or torch.optim.SGD(model.parameters(), lr=0.01)
    model.train()
    if mon:
        mon.on_fit_start(epochs)
    for epoch in range(1, epochs + 1):
        if mon:
            mon.on_epoch_start(epoch, epochs)
        for b in range(1, n_batches + 1):
            x = torch.randn(4, 3, size, size, generator=g)
            opt.zero_grad()
            model(x).pow(2).mean().backward()
            opt.step()
            if mon:
                mon.on_batch(epoch, b, n_batches, {})
    if mon:
        mon.on_fit_end(0.0, epochs, False)


def _step(model, tmp_path, step_batch=2, scaler=None, **kw):
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    mon = StepXRay(Holder(model, opt, scaler), tmp_path, {**CFG, "step_batch": step_batch})
    _run(model, mon, optimizer=opt, **kw)
    return mon


# ── Sample: shapes, dtypes, names ─────────────────────────────────────────────

def test_vit_sample_follows_the_contract():
    model = _vit().eval()
    out = capture_sample(model, model, _images(), np.array([3, 5]), CFG)
    s, b, h = 2, 12, 3
    assert out["positions"].dtype == np.int64 and out["positions"].tolist() == [3, 5]
    assert out["blocks"].tolist()[:2] == ["backbone.blocks.0", "backbone.blocks.1"]
    assert out["grid"].tolist() == [2, 2] and out["grid"].dtype == np.int64
    for key in ("token_norm", "token_change"):
        assert out[key].shape == (s, b, 2, 2) and out[key].dtype == np.float16
    assert out["attn_cls"].shape == (s, b, h, 2, 2) and out["attn_cls"].dtype == np.float16
    assert out["attn_prefix"].shape == (s, b, h)
    assert out["rollout"].shape == (s, 2, 2)
    assert str(out["attn_query"]) == "cls" and int(out["heads"]) == h
    g = len(out["query_index"])
    assert out["query_index"].dtype == np.int64 and g == 4         # 6x6 queries on a 2x2 grid
    assert out["attn_rows"].shape == (1, b, h, g, 2, 2)
    assert np.isfinite(out["token_norm"].astype(np.float32)).all()


def test_swin_and_resnet_write_no_attention_keys():
    for name, size, kw in (("resnet18", 64, {}), (SWIN, 224, {"img_size": 224})):
        model = TimmClassifier(name, num_classes=3, pretrained=False, **kw).eval()
        out = capture_sample(model, model, _images(1, size), np.array([0]), CFG)
        assert not [k for k in out if k.startswith("attn_")]
        assert "rollout" not in out and "query_index" not in out and "heads" not in out
        h, w = out["grid"]
        assert out["token_norm"].shape == (1, len(out["blocks"]), h, w)
        assert out["token_change"].dtype == np.float16
    # a Swin stage is opened into its blocks; ResNet blocks are layerI.J
    assert out["blocks"][0] == "backbone.layers.0.blocks.0"
    resnet = TimmClassifier("resnet18", num_classes=3, pretrained=False)
    names = [n for n, _ in block_modules(resnet)]
    assert names[0] == "backbone.layer1.0" and len(names) == 8


def test_coarser_stages_are_repeated_on_the_first_grid():
    model = TimmClassifier("resnet18", num_classes=3, pretrained=False).eval()
    out = capture_sample(model, model, _images(1, 64), np.array([0]), CFG)
    assert out["grid"].tolist() == [16, 16]                         # layer1 of a 64 px input
    last = out["token_norm"][0, -1].astype(np.float32)             # layer4: 2x2 cells
    assert len(np.unique(last)) <= 4 and last[0, 0] == last[7, 7]  # each cell repeated 8x8


# ── Attention: recomputed == materialised, rollout, masses ────────────────────

def test_recomputed_attention_matches_the_materialised_one():
    model = _vit().eval()
    attn = dict(block_modules(model))["backbone.blocks.3"].attn
    attn.fused_attn = False
    seen = {}
    h1 = attn.attn_drop.register_forward_hook(lambda m, i, o: seen.update(p=i[0].detach()))
    h2 = attn.qkv.register_forward_hook(lambda m, i, o: seen.update(qkv=o.detach()))
    with torch.no_grad():
        model(_images())
    h1.remove()
    h2.remove()
    for s in range(2):
        torch.testing.assert_close(attention_probs(seen["qkv"][s], attn), seen["p"][s],
                                   atol=1e-5, rtol=1e-4)


def test_rollout_is_a_distribution_and_cls_plus_prefix_is_one():
    model = _vit().eval()
    probs = []
    for _, block in block_modules(model):
        block.attn.qkv.register_forward_hook(
            lambda m, i, o, a=block.attn: probs.append(attention_probs(o[0], a)))
    with torch.no_grad():
        model(_images(1))
    roll = None
    for p in probs:
        assert p.shape == (3, 5, 5)
        torch.testing.assert_close(p.sum(-1), torch.ones(3, 5))
        roll = rollout_step(roll, p)
    # before the prefix is removed the rollout row is a distribution over prefix + patches
    torch.testing.assert_close(rollout_row(roll, 1, True).sum(), torch.tensor(1.0))
    torch.testing.assert_close(rollout_row(roll, 1, False).sum(), torch.tensor(1.0))
    out = capture_sample(model, model, _images(1), np.array([0]), CFG)
    cls, prefix = out["attn_cls"].astype(np.float32), out["attn_prefix"].astype(np.float32)
    np.testing.assert_allclose(cls.sum((-1, -2)) + prefix, 1.0, atol=2e-3)   # float16 maps
    assert out["rollout"].astype(np.float32).sum() <= 1.0 + 1e-3


def test_key_aggregation_keeps_the_mass_and_bounds_the_grid():
    rows = torch.rand(2, 3, 7, 9)
    agg = aggregate_keys(rows, 4)
    assert agg.shape == (2, 3, 4, 4)
    torch.testing.assert_close(agg.sum((-1, -2)), rows.sum((-1, -2)))
    assert aggregate_keys(rows, 16).shape == rows.shape          # nothing to aggregate
    probs = torch.softmax(torch.randn(2, 1 + 64, 1 + 64), -1)
    qidx = query_indices(8, 8, 3)
    assert len(qidx) == 9 and qidx.min() >= 0 and qidx.max() < 64
    rows = attention_rows(probs, 1, (8, 8), qidx, 4)
    assert rows.shape == (2, 9, 4, 4)
    torch.testing.assert_close(rows.sum((-1, -2)), probs[:, 1 + qidx, 1:].sum(-1))


def test_no_class_token_uses_the_mean_of_the_patch_rows(monkeypatch):
    import timm
    real = timm.create_model
    monkeypatch.setattr("src.models.vit.timm.create_model", lambda name, **kw: real(
        name, **{**kw, "class_token": False, "global_pool": "avg"}))
    model = _vit().eval()
    out = capture_sample(model, model, _images(), np.array([0, 1]), CFG)
    assert str(out["attn_query"]) == "mean" and out["attn_prefix"].shape == (2, 12, 3)
    np.testing.assert_allclose(out["attn_prefix"].astype(np.float32), 0.0)
    np.testing.assert_allclose(out["attn_cls"].astype(np.float32).sum((-1, -2)), 1.0, atol=2e-3)


# ── Step: contract, times, statistics ─────────────────────────────────────────

def test_step_file_follows_the_contract(tmp_path):
    mon = _step(_vit(), tmp_path)
    f = np.load(tmp_path / "step_001.npz")
    modules = f["modules"].tolist()
    n = len(modules)
    assert n > 40 and f["kinds"].shape == (n,) and f["block"].dtype == np.int64
    assert f["act"].shape == (n, 6) and f["act"].dtype == np.float32
    assert f["act_hist"].shape == (n, 32) and f["act_hist"].dtype == np.int32
    for key in ("units_off", "grad_rms", "w_rms", "wgrad_rms", "fwd_ms"):
        assert f[key].shape == (n,) and f[key].dtype == np.float32
    assert f["block_fwd_ms"].shape == (12,) and f["block_bwd_ms"].shape == (12,)
    assert f["blocks"].shape == (12,)
    assert str(f["timer"]) == "cpu_wall"
    assert int(f["epoch"]) == 1 and int(f["batch"]) == 2
    assert f["step_ms"].shape == () and f["step_ms"] > 0
    assert (f["block_bwd_ms"] > 0).all() and (f["block_fwd_ms"] > 0).all()
    assert "backbone.blocks.0.attn.qkv" in modules
    assert not [m for m in modules if m.endswith("q_norm")]            # Identity is left out
    assert mon.results[1][0] == tmp_path / "step_001.npz"
    assert f["block"].max() == 11 and f["block"].min() == -1
    j = modules.index("backbone.blocks.0.mlp.fc1")
    assert f["act_hist"][j].sum() == 2 * 5 * 768                        # 2 images of 5 tokens
    assert f["wgrad_rms"][j] > 0 and f["w_rms"][j] > 0 and f["grad_rms"][j] > 0
    k = modules.index("backbone.blocks.0.mlp.act")                      # activation: no weights
    assert np.isnan(f["w_rms"][k]) and 0.0 <= f["units_off"][k] <= 1.0
    assert np.isnan(f["units_off"][j])


def test_step_is_captured_once_per_inspected_epoch(tmp_path):
    model = _vit()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    mon = StepXRay(Holder(model, opt), tmp_path, {**CFG, "step_batch": 1}, every=2)
    _run(model, mon, epochs=3, optimizer=opt)
    # every=2 inspects epoch 2 and the last one (3); batch 1 is armed at the epoch start
    assert sorted(p.name for p in tmp_path.glob("step_*.npz")) == ["step_002.npz", "step_003.npz"]
    assert int(np.load(tmp_path / "step_002.npz")["batch"]) == 1


def test_amp_loss_scale_is_divided_out_of_the_gradient_rms(tmp_path):
    rms = {}
    for tag, scaler in (("plain", None), ("amp", FakeScaler(4.0))):
        _step(_vit(), tmp_path / tag, scaler=scaler)
        rms[tag] = np.load(tmp_path / tag / "step_001.npz")["grad_rms"]
    np.testing.assert_allclose(rms["amp"] * 4.0, rms["plain"], rtol=1e-5)


def test_activation_stats_and_histogram_match_torch():
    x = torch.randn(2, 7, 9, generator=torch.Generator().manual_seed(2))
    stats, hist = activation_stats(x, 16)
    flat = x.flatten()
    torch.testing.assert_close(stats[:5], torch.stack([
        flat.mean(), flat.std(unbiased=False), flat.pow(2).mean().sqrt(), flat.min(), flat.max()]))
    ref = torch.histc(flat, 16, float(flat.min()), float(flat.max())).int()
    assert hist.sum() == flat.numel() and (hist - ref).abs().max() <= 1
    const_stats, const_hist = activation_stats(torch.zeros(4, 3), 8)
    assert const_hist.sum() == 12 and float(const_stats[5]) == pytest.approx(1.0)


def test_units_off_counts_channels_that_never_fire():
    x = torch.randn(2, 5, 4).abs()
    x[..., 1] = -1.0
    x[..., 3] = 0.0
    assert float(units_off(x, channels_last=False)) == pytest.approx(0.5)
    nchw = torch.randn(2, 4, 3, 3).abs()
    nchw[:, 2] = -1.0
    assert float(units_off(nchw, channels_last=False)) == pytest.approx(0.25)
    assert float(units_off(nchw.permute(0, 2, 3, 1), channels_last=True)) == pytest.approx(0.25)


def test_resnet_step_works_with_inplace_relu(tmp_path):
    model = TimmClassifier("resnet18", num_classes=3, pretrained=False)
    _run(model, StepXRay(Holder(model), tmp_path, CFG), size=64)
    f = np.load(tmp_path / "step_001.npz")
    assert len(f["blocks"]) == 8 and (f["block_bwd_ms"] > 0).all()
    assert "backbone.layer1.0.act1" in f["modules"].tolist()


def test_swin_step_has_one_row_per_block(tmp_path):
    model = TimmClassifier(SWIN, num_classes=3, pretrained=False, img_size=224)
    _run(model, StepXRay(Holder(model), tmp_path, CFG), n_batches=2, size=224)
    f = np.load(tmp_path / "step_001.npz")
    assert len(f["blocks"]) == 12 and np.isfinite(f["block_fwd_ms"]).all()


# ── Invariants ────────────────────────────────────────────────────────────────

def test_weights_are_identical_with_and_without_the_step_xray(tmp_path):
    plain, watched = _vit(), _vit()
    _run(plain, None, n_batches=4)
    _step(watched, tmp_path, n_batches=4)
    assert (tmp_path / "step_001.npz").exists()
    for (n1, p1), (_, p2) in zip(plain.named_parameters(), watched.named_parameters()):
        assert torch.equal(p1, p2), f"{n1} differs with the x-ray on"


def test_sample_capture_draws_no_random_numbers_and_keeps_the_mode():
    model = _vit().eval()
    before = torch.get_rng_state()
    capture_sample(model, model, _images(), np.array([0, 1]), CFG)
    assert torch.equal(before, torch.get_rng_state()) and not model.training


def test_a_failing_hook_disables_the_step_with_one_warning(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("boom")
    monkeypatch.setattr(xray, "activation_stats", boom)
    model = _vit()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    mon = StepXRay(Holder(model, opt), tmp_path, CFG)
    with pytest.warns(RuntimeWarning, match="x-ray of the step disabled") as record:
        _run(model, mon, n_batches=4, optimizer=opt)             # the loop completes
    assert len([w for w in record if "x-ray" in str(w.message)]) == 1
    assert not list(tmp_path.glob("step_*.npz")) and not mon._handles


def test_accumulation_moves_the_step_to_a_batch_that_closes_the_group(tmp_path):
    holder = Holder(_vit(), None)
    holder.grad_accum_steps = 4
    mon = StepXRay(holder, tmp_path, {**CFG, "step_batch": 2})
    assert mon._target(10) == 4 and mon._target(3) == 3


# ── Configuration ─────────────────────────────────────────────────────────────

def test_xray_config_is_a_nested_section_with_defaults():
    cfg = monitor_config({"monitor": {"enabled": True, "xray": {"samples": 2}}})
    assert cfg["xray"]["samples"] == 2 and cfg["xray"]["key_grid"] == 16
    assert cfg["xray"]["enabled"] is False and cfg["enabled"] is True
    assert monitor_config({})["xray"] == XRAY_DEFAULTS
