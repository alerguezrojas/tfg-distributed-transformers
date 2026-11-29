"""ArchitectureMonitor: the description of the model, what it measures and that it changes nothing."""
import copy
import math

import pytest
import torch
import torch.nn as nn

from src.models.vit import TimmClassifier
from src.training.architecture_monitor import (
    ArchitectureMonitor, attention_entropy, describe, query_subset,
)


class Sink:
    def __init__(self):
        self.events = []

    def emit(self, event_type, **fields):
        self.events.append((event_type, fields))

    def of(self, kind):
        return [f for t, f in self.events if t == kind]


class Holder:
    def __init__(self, model, scaler=None, scaled_backward=None):
        self.model = model
        self._scaler = scaler
        # What Trainer.train_epoch sets before its (scaled) backward.
        self.last_backward_scaled = scaler is not None if scaled_backward is None \
            else scaled_backward


class FakeScaler:
    def __init__(self, scale):
        self.scale = scale

    def is_enabled(self):
        return True

    def get_scale(self):
        return self.scale


def _vit(**kw):
    torch.manual_seed(0)
    return TimmClassifier("vit_tiny_patch16_224", num_classes=3, pretrained=False,
                          img_size=32, **kw)


def _run(model, mon, n_batches=3, seed=0):
    """A minimal SGD loop calling the monitor like the Trainer does."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)                      # dropout draws from the global generator
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    model.train()
    if mon:
        mon.on_fit_start(1)
        mon.on_epoch_start(1, 1)
    for b in range(1, n_batches + 1):
        x = torch.randn(4, 3, 32, 32, generator=g)
        opt.zero_grad()
        model(x).pow(2).mean().backward()
        opt.step()
        if mon:
            mon.on_batch(1, b, n_batches, {})
    if mon:
        mon.on_fit_end(0.0, 1, False)


def test_describe_vit_nodes_kinds_parts_and_heads():
    arch = describe(_vit())
    kinds = [(n["id"], n["kind"]) for n in arch["nodes"]]
    assert arch["family"] == "vit"
    assert kinds[:4] == [("backbone.cls_token", "token"), ("backbone.pos_embed", "token"),
                         ("backbone.patch_embed", "embed"), ("backbone.blocks.0", "block")]
    assert kinds[-2:] == [("backbone.norm", "norm"), ("head.1", "head")]
    block = arch["nodes"][3]
    assert [p["label"] for p in block["parts"]] == ["attn", "mlp"]       # norms left out
    assert block["heads"] == 3
    assert sum(n["params"] for n in arch["nodes"]) == sum(
        p.numel() for p in _vit().parameters())


def test_describe_resnet_blocks_are_not_stages():
    torch.manual_seed(0)
    model = TimmClassifier("resnet18", num_classes=3, pretrained=False)
    kinds = {n["id"]: n["kind"] for n in describe(model)["nodes"]}
    assert kinds["backbone.conv1"] == "embed"
    assert kinds["backbone.layer2.0"] == "block"            # has a `downsample` Sequential
    assert kinds["head.1"] == "head"


def test_query_subset_keeps_first_and_last():
    idx = query_subset(4097, 64)
    assert idx[0] == 0 and idx[-1] == 4096 and len(idx) == 64
    assert torch.equal(query_subset(10, 64), torch.arange(10))


def test_attention_entropy_bounds():
    k = torch.randn(2, 50, 8)
    uniform = attention_entropy(torch.zeros(2, 5, 8), k, 1.0)
    assert uniform == pytest.approx([1.0, 1.0])
    peaked = attention_entropy(k[:, :5] * 100, k * 100, 1.0)  # each query matches its own key
    assert max(peaked) < 0.05


def test_entropy_matches_the_materialised_attention_matrix():
    model = _vit()
    attn = model.backbone.blocks[0].attn
    attn.fused_attn = False                      # timm then builds the softmax matrix
    seen = {}
    attn.attn_drop.register_forward_hook(lambda m, i, o: seen.setdefault("p", o.detach()))
    sink = Sink()
    mon = ArchitectureMonitor(Holder(model), sink, log_every=10)
    _run(model, mon, n_batches=1)
    p = seen["p"][0]                             # (H, N, N) of the first image
    idx = query_subset(p.shape[-1])
    ref = (-(p[:, idx] * p[:, idx].clamp_min(1e-30).log()).sum(-1).mean(-1)
           / math.log(p.shape[-1]))
    got = next(a["entropy"] for a in sink.of("activations")[0]["attention"]
               if a["id"] == "backbone.blocks.0")
    assert got == pytest.approx(ref.tolist(), abs=1e-5)


def test_captures_only_armed_batches_and_emits_architecture_once():
    model = _vit()
    sink = Sink()
    _run(model, ArchitectureMonitor(Holder(model), sink, log_every=2), n_batches=5)
    # Armed: batch 1 (epoch start), then after batches 2 and 4 → captured 3 and 5.
    assert [f["batch"] for f in sink.of("activations")] == [1, 3, 5]
    assert len(sink.of("architecture")) == 1
    arch = sink.of("architecture")[0]
    assert arch["nodes"][3]["shape"] == [5, 192]            # tokens × dim (4 patches + cls)
    mods = {m["id"]: m for m in sink.of("activations")[0]["modules"]}
    block = mods["backbone.blocks.0"]
    assert block["act_rms"] > 0 and block["grad_rms"] > 0 and block["rel_update"] > 0
    assert "rel_update" not in mods["backbone.blocks.0.mlp"]   # parts: no residual ratio


def test_eval_forward_does_not_consume_the_armed_batch():
    model = _vit()
    sink = Sink()
    mon = ArchitectureMonitor(Holder(model), sink, log_every=10)
    mon.on_fit_start(1)
    mon.on_epoch_start(1, 1)
    model.eval()
    with torch.no_grad():
        model(torch.randn(2, 3, 32, 32))
    assert mon._armed and not mon._pending
    mon.on_fit_end(0.0, 1, False)


def test_gradients_are_unscaled_by_the_amp_loss_scale():
    rms = {}
    for scale in (1.0, 1024.0):
        model = _vit()
        sink = Sink()
        holder = Holder(model, FakeScaler(scale))
        mon = ArchitectureMonitor(holder, sink, log_every=10)
        mon.on_fit_start(1)
        mon.on_epoch_start(1, 1)
        model.train()
        loss = model(torch.randn(4, 3, 32, 32, generator=torch.Generator().manual_seed(1)))
        (loss.pow(2).mean() * scale).backward()          # what GradScaler.scale() does
        mon.on_batch(1, 1, 2, {})
        rms[scale] = {m["id"]: m.get("grad_rms") for m in sink.of("activations")[0]["modules"]}
        mon.on_fit_end(0.0, 1, False)
    for key, value in rms[1.0].items():
        assert rms[1024.0][key] == pytest.approx(value, rel=1e-4)


def test_monitor_does_not_change_the_training():
    base = _vit()
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    _run(a, None, n_batches=4)
    _run(b, ArchitectureMonitor(Holder(b), Sink(), log_every=1), n_batches=4)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
    assert not any(m._forward_hooks for m in b.modules())        # hooks removed at the end


def test_a_broken_model_disables_the_monitor_without_raising():
    class Odd(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(2, 2)

        def forward(self, x):
            return self.lin(x)

    sink = Sink()
    mon = ArchitectureMonitor(Holder(Odd()), sink, log_every=1)
    mon.on_fit_start(1)
    mon.on_epoch_start(1, 1)
    mon.model = None
    mon.on_batch(1, 1, 1, {})
    mon.on_fit_end(0.0, 1, False)


def test_swin_entropy_per_block_from_the_window_softmax():
    torch.manual_seed(0)
    model = TimmClassifier("swin_tiny_patch4_window7_224", num_classes=3, pretrained=False)
    sink = Sink()
    mon = ArchitectureMonitor(Holder(model), sink, log_every=10)
    mon.on_fit_start(1)
    mon.on_epoch_start(1, 1)
    model.train()
    model(torch.randn(2, 3, 224, 224)).sum().backward()
    mon.on_batch(1, 1, 2, {})
    mon.on_fit_end(0.0, 1, False)
    att = {a["id"]: a["entropy"] for a in sink.of("activations")[0]["attention"]}
    assert len(att) == 12                                    # 2 + 2 + 6 + 2 blocks
    assert len(att["backbone.layers.0.blocks.0"]) == 3       # heads of the first stage
    assert len(att["backbone.layers.3.blocks.1"]) == 24
    assert all(0.0 <= v <= 1.0 + 1e-6 for e in att.values() for v in e)


def test_unscaled_loops_are_not_divided_by_the_loss_scale():
    """--trace deep and the heterogeneous trainer do their own (unscaled) backward."""
    rms = {}
    for scaled in (False, None):
        model = _vit()
        sink = Sink()
        holder = Holder(model, FakeScaler(65536.0), scaled_backward=scaled) if scaled is False \
            else Holder(model)
        mon = ArchitectureMonitor(holder, sink, log_every=10)
        mon.on_fit_start(1)
        mon.on_epoch_start(1, 1)
        model.train()
        model(torch.randn(4, 3, 32, 32, generator=torch.Generator().manual_seed(1))
              ).pow(2).mean().backward()
        mon.on_batch(1, 1, 2, {})
        rms[scaled] = [m.get("grad_rms") for m in sink.of("activations")[0]["modules"]]
        mon.on_fit_end(0.0, 1, False)
    assert rms[False] == pytest.approx(rms[None], rel=1e-6)


@pytest.mark.parametrize("name", ["tiny_vit_5m_224", "efficientformer_l1"])
def test_other_attention_classes_are_skipped_and_never_break_training(name):
    torch.manual_seed(0)
    model = TimmClassifier(name, num_classes=3, pretrained=False)
    sink = Sink()
    with __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("error")        # no "monitor disabled" either
        mon = ArchitectureMonitor(Holder(model), sink, log_every=10)
        mon.on_fit_start(1)
        mon.on_epoch_start(1, 1)
        model.train()
        model(torch.randn(2, 3, 224, 224)).sum().backward()
        mon.on_batch(1, 1, 2, {})
        mon.on_fit_end(0.0, 1, False)
    act = sink.of("activations")[0]
    assert act["attention"] == [] and act["modules"]


def test_a_failing_hook_disables_the_monitor_without_stopping_the_forward():
    model = _vit()
    sink = Sink()
    mon = ArchitectureMonitor(Holder(model), sink, log_every=1)
    mon.on_fit_start(1)
    mon.on_epoch_start(1, 1)
    def boom(_t):
        raise RuntimeError("boom")
    mon._slice = boom                   # every node hook of the armed batch will raise
    model.train()
    with pytest.warns(RuntimeWarning, match="disabled"):
        model(torch.randn(2, 3, 32, 32)).sum().backward()      # must not raise
    mon.on_batch(1, 1, 2, {})
    assert not any(m._forward_hooks for m in model.modules())
    mon.on_fit_end(0.0, 1, False)


def test_model_parallel_wrapper_is_captured():
    from src.models.model_parallel import build_model_parallel_vit
    torch.manual_seed(0)
    model = build_model_parallel_vit("vit_tiny_patch16_224", num_classes=3, pretrained=False,
                                     devices=["cpu", "cpu"], img_size=32)
    sink = Sink()
    mon = ArchitectureMonitor(Holder(model), sink, log_every=10)
    mon.on_fit_start(1)
    mon.on_epoch_start(1, 1)
    model.train()
    model(torch.randn(2, 3, 32, 32)).sum().backward()
    mon.on_batch(1, 1, 2, {})
    mon.on_fit_end(0.0, 1, False)
    assert sink.of("architecture") and sink.of("activations")[0]["modules"]


def test_relative_update_only_on_blocks():
    model = _vit()
    sink = Sink()
    _run(model, ArchitectureMonitor(Holder(model), sink, log_every=10), n_batches=1)
    mods = {m["id"]: m for m in sink.of("activations")[0]["modules"]}
    assert "rel_update" in mods["backbone.blocks.0"]
    assert "rel_update" not in mods["backbone.norm"]


def test_effective_rank_known_matrices():
    from src.training.architecture_monitor import effective_rank
    u, v = torch.randn(20, 1), torch.randn(1, 8)
    assert effective_rank(u @ v)[0] == pytest.approx(1.0, abs=1e-4)        # rank 1
    assert effective_rank(torch.eye(5), center=False) == (pytest.approx(5.0), 5)
    # A constant offset is not rank: the centred matrix of equal tokens is empty.
    assert effective_rank(torch.ones(10, 4) * 3)[0] == 0.0
    big = torch.randn(3000, 6)                                              # subsampled tokens
    assert 1.0 < effective_rank(big)[0] <= 6.0


def test_effective_rank_is_emitted_on_blocks_only():
    model = _vit()
    sink = Sink()
    _run(model, ArchitectureMonitor(Holder(model), sink, log_every=10), n_batches=1)
    mods = {m["id"]: m for m in sink.of("activations")[0]["modules"]}
    blk = mods["backbone.blocks.0"]
    assert 1.0 <= blk["eff_rank"] <= 5.0 and 0.0 < blk["eff_rank_frac"] <= 1.0
    assert blk["eff_rank_frac"] == pytest.approx(blk["eff_rank"] / 5.0)  # 4 patches + cls
    assert "eff_rank" not in mods["backbone.norm"]
    assert "eff_rank" not in mods["backbone.blocks.0.attn"]


def test_effective_rank_on_a_small_resnet_and_a_swin():
    for name, kw in (("resnet18", {}), ("swin_tiny_patch4_window7_224", {"img_size": 224})):
        torch.manual_seed(0)
        model = TimmClassifier(name, num_classes=3, pretrained=False, **kw)
        sink = Sink()
        mon = ArchitectureMonitor(Holder(model), sink, log_every=10)
        mon.on_fit_start(1)
        mon.on_epoch_start(1, 1)
        model(torch.randn(2, 3, 224, 224)).sum().backward()
        mon.on_batch(1, 1, 2, {})
        mon.on_fit_end(0.0, 1, False)
        ranked = [m for m in sink.of("activations")[0]["modules"] if "eff_rank_frac" in m]
        assert ranked and all(0.0 < m["eff_rank_frac"] <= 1.0 for m in ranked)


def test_architecture_event_carries_the_formal_spec_without_a_forward_of_its_own():
    from src.models.arch_spec import arch_spec
    model = _vit()
    sink = Sink()
    _run(model, ArchitectureMonitor(Holder(model), sink, log_every=2), n_batches=3)
    spec = sink.of("architecture")[0]["spec"]
    assert spec["family"] == "vit"
    assert spec["extra"]["tokens"] == 5
    # The shapes the monitor measured on the batch equal those of a CPU forward of a zero image.
    assert spec["table"] == arch_spec(model, 32)["table"]
    calls = []
    model.register_forward_pre_hook(lambda *_: calls.append(1))
    describe(model, {"backbone.patch_embed": [4, 192]}, spec=True)
    assert calls == []


def _failing_spec(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("unusual model")
    monkeypatch.setattr("src.models.arch_spec.arch_spec", boom)


def test_a_failing_spec_is_warned_and_left_out(monkeypatch):
    _failing_spec(monkeypatch)
    with pytest.warns(RuntimeWarning, match="architecture spec skipped"):
        body = describe(_vit(), {}, spec=True)
    assert "spec" not in body
    assert body["nodes"]


@pytest.mark.filterwarnings("ignore:architecture spec skipped")
def test_a_failing_spec_keeps_the_event(monkeypatch):
    _failing_spec(monkeypatch)
    model = _vit()
    sink = Sink()
    _run(model, ArchitectureMonitor(Holder(model), sink, log_every=2), n_batches=3)
    arch = sink.of("architecture")[0]
    assert "spec" not in arch
    assert arch["nodes"]
