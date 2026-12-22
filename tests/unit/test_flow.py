"""The network in motion (docs/diseno_red3d.md): what is stored is what the network computed."""
import numpy as np
import pytest
import timm
import torch
import torch.nn as nn

from src.training.flow import (
    EARLY_STEPS, FlowMonitor, evaluating, observe, tensor_values, unsupported_reason, write_norms,
)
from src.training.monitor import XRAY_DEFAULTS


class _Core(nn.Module):
    """Same shape as ``TimmClassifier``: a backbone and a head."""

    def __init__(self, name="vit_tiny_patch16_224", **kw):
        super().__init__()
        torch.manual_seed(0)
        self.backbone = timm.create_model(name, pretrained=False, num_classes=0, **kw)
        self.head = nn.Linear(self.backbone.num_features, 3)

    def forward(self, x):
        return self.head(self.backbone(x))


def _vit(**kw):
    return _Core(img_size=32, depth=2, **kw)


def _seen(core, n=2, **kw):
    x = torch.randn(n, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    return observe(core, core, x, lambda z: z.softmax(-1), full=True, **kw)


def test_the_matrices_obey_the_equations_of_the_block():
    core = _vit(init_values=0.1)                     # with layer scale, the case easy to get wrong
    _, t = _seen(core)
    heads, dim = 3, 192
    for i, block in enumerate(core.backbone.blocks):
        m = {k.split(".")[1]: torch.from_numpy(v.astype(np.float32))
             for k, v in t.items() if k.startswith(f"b{i:02d}.")}
        close = lambda a, b: torch.testing.assert_close(a, b, atol=6e-3, rtol=6e-3)  # noqa: E731
        close(m["ln1"], block.norm1(m["x"]).detach())
        qkv = (m["ln1"] @ block.attn.qkv.weight.T + block.attn.qkv.bias).detach()
        close(torch.cat([m["q"], m["k"], m["v"]], dim=-1), qkv)
        split = lambda a: a.reshape(-1, heads, dim // heads).transpose(0, 1)          # noqa: E731
        att = (split(m["q"]) @ split(m["k"]).transpose(1, 2) / (dim // heads) ** 0.5).softmax(-1)
        close(m["attn"], att)
        mixed = (m["attn"] @ split(m["v"])).transpose(0, 1).reshape(-1, dim)
        close(m["attn_out"], block.ls1(block.attn.proj(mixed)).detach())
        close(m["mid"], m["x"] + m["attn_out"])
        close(m["hidden"], block.mlp.act(block.mlp.fc1(m["ln2"])).detach())
        close(m["mlp_out"], block.ls2(block.mlp.fc2(m["hidden"])).detach())
        after = t["b01.x"] if i == 0 else t["out"]
        close(torch.from_numpy(after.astype(np.float32)), m["mid"] + m["mlp_out"])


def test_the_snapshot_is_the_class_token_row_of_those_matrices():
    core = _vit()
    light, t = _seen(core)
    assert light["attn"].shape == (2, 2, 3, 5) and light["units"].shape == (2, 2, 768)
    np.testing.assert_allclose(light["attn"][0, 1], t["b01.attn"][:, 0], atol=1e-3)
    np.testing.assert_allclose(light["units"][0, 1], t["b01.hidden"][0], atol=1e-3)
    np.testing.assert_allclose(light["probs"].sum(1), 1, atol=1e-5)
    np.testing.assert_allclose(light["attn"].sum(-1), 1, atol=5e-3)


def test_write_is_the_size_of_what_a_neuron_adds():
    core = _vit(init_values=0.1)
    block = core.backbone.blocks[0]
    one = torch.zeros(1, 1, 768)
    one[..., 7] = 1.0
    with torch.no_grad():
        added = block.ls2(block.mlp.fc2(one)) - block.ls2(block.mlp.fc2(torch.zeros_like(one)))
    assert write_norms(list(core.backbone.blocks))[0, 7] == pytest.approx(added.norm().item(), rel=1e-4)


def test_without_class_token_the_query_is_the_mean_of_the_patches():
    core = _vit(class_token=False, global_pool="avg")
    light, t = _seen(core)
    np.testing.assert_allclose(light["units"][0, 0], t["b00.hidden"].astype(np.float32).mean(0), atol=2e-3)


def test_tensor_values_counts_what_is_stored():
    core = _vit()
    _, t = _seen(core)
    assert tensor_values(core) == sum(v.size for k, v in t.items() if k[0] == "b")


@pytest.mark.parametrize("name", ["resnet18", "swin_tiny_patch4_window7_224", "beit_base_patch16_224"])
def test_other_families_say_why_they_are_left_out(name):
    assert unsupported_reason(_Core(name))
    assert unsupported_reason(_vit()) is None


def test_observing_restores_every_mode_and_draws_no_random_numbers():
    core = _vit(proj_drop_rate=0.3).train()
    core.backbone.blocks[0].eval()                   # a frozen part stays in eval
    modes = [m.training for m in core.modules()]
    before = torch.get_rng_state()
    _seen(core)
    assert [m.training for m in core.modules()] == modes
    assert torch.equal(torch.get_rng_state(), before)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in core.modules())
    with pytest.raises(RuntimeError), evaluating(core):
        raise RuntimeError
    assert [m.training for m in core.modules()] == modes


class _Fakes:
    """Trainer, prediction monitor, task and sink in one."""
    device = torch.device("cpu")

    def __init__(self, tmp_path, core):
        self.dir, self.model, self.events = tmp_path / "inspect_t", core, []

    def probabilities(self, logits):
        return logits.softmax(-1)

    def panel_images(self, n):
        return torch.zeros(n, 3, 32, 32), np.arange(n)

    def emit(self, kind, **fields):
        self.events.append((kind, fields))


def _monitor(tmp_path, core=None, **cfg):
    f = _Fakes(tmp_path, core or _vit())
    return f, FlowMonitor(f, f, f, f, {**XRAY_DEFAULTS, "samples": 1, "flow_share": 1e9, **cfg})


def _steps(f, prefix="flow"):
    return sorted(int(p.stem.split("_")[1]) for p in f.dir.glob(f"{prefix}_*.npz"))


def _run(mon, steps, epoch=1):
    mon.on_epoch_start(epoch, epoch)
    for b in range(steps):
        mon.on_batch(epoch, b + 1, steps, {})
    mon.on_epoch_end(epoch, epoch, {}, {}, 0.0, True, 1.0)


def test_cadence_and_only_the_first_and_latest_matrices(tmp_path):
    f, mon = _monitor(tmp_path, flow_every=10)
    mon.on_fit_start(2)
    for epoch in (1, 2, 3):
        _run(mon, 12, epoch)
    assert _steps(f) == sorted({*EARLY_STEPS, 10, 20, 30, 12, 24, 36})
    assert _steps(f, "tensors") == [0, 36]
    assert [k for k, _ in f.events] == ["flow"] * 3
    z = np.load(f.dir / "tensors_000036.npz")
    assert int(z["epoch"]) == 3 and z["b00.w_fc1"].shape == (768, 192)
    assert not list(f.dir.glob("*.tmp"))


def test_a_long_run_keeps_a_bounded_and_even_sampling(tmp_path):
    f, mon = _monitor(tmp_path, flow_every=1, flow_max=8, tensors=False)
    mon.on_fit_start(1)
    _run(mon, 50)
    steps = _steps(f)
    assert len(steps) <= 8 and steps[0] == 0 and steps[-1] == 50
    assert all(s % 8 == 0 for s in steps[:-1])


def test_the_time_share_stops_the_regular_snapshots(tmp_path):
    f, mon = _monitor(tmp_path, flow_every=5, flow_share=0.0, tensors=False)
    mon.on_fit_start(1)
    _run(mon, 40)
    assert _steps(f) == [*EARLY_STEPS, 40]           # the early ones and the end of the epoch


def test_matrices_and_weights_respect_their_limits(tmp_path):
    f, mon = _monitor(tmp_path, tensors_max_mb=0.001)
    with pytest.warns(RuntimeWarning, match="only the snapshots"):
        mon.on_fit_start(1)
    assert _steps(f) == [0] and not _steps(f, "tensors")
    f, mon = _monitor(tmp_path / "b", weights_max_params=10)
    mon.on_fit_start(1)
    assert not [k for k in np.load(f.dir / "tensors_000000.npz").files if ".w_" in k]


def test_a_failure_warns_once_and_leaves_the_training_alone(tmp_path, monkeypatch):
    f, mon = _monitor(tmp_path)

    def boom(*_a, **_k):
        raise RuntimeError("boom")
    monkeypatch.setattr("src.training.flow.observe", boom)
    with pytest.warns(RuntimeWarning, match="boom") as seen:
        mon.on_fit_start(1)
        _run(mon, 5)
    assert len(seen) == 1 and not f.events


def test_the_last_batch_of_the_epoch_is_taken_once_and_before_the_validation(tmp_path):
    f, mon = _monitor(tmp_path, flow_every=6)
    mon.on_fit_start(1)
    _run(mon, 6)                                     # step 6 is also a regular one
    taken = (f.dir / "flow_000006.npz").stat().st_mtime_ns
    with torch.no_grad():                            # what the EMA decorator does for the validation
        f.model.head.weight.add_(1.0)
    mon.on_epoch_end(1, 1, {}, {}, 0.0, True, 1.0)
    assert (f.dir / "flow_000006.npz").stat().st_mtime_ns == taken
    assert f.events[0][1]["snapshots"] == 4          # 1, 2, 4 and 6
    assert int(np.load(f.dir / "tensors_000006.npz")["batch"]) == 6


def test_thinning_keeps_the_snapshots_that_have_matrices(tmp_path):
    f, mon = _monitor(tmp_path, flow_every=1, flow_max=8)
    mon.on_fit_start(9)
    _run(mon, 13)
    mon.on_epoch_start(2, 9)
    for b in range(20):                              # the second epoch is still running
        mon.on_batch(2, b + 1, 99, {})
    assert set(_steps(f, "tensors")) == {0, 13} <= set(_steps(f))


def test_a_pipelined_model_is_observed_with_the_whole_batch():
    core = _vit()

    class Piped(nn.Module):
        micro_batches = 2

        def __init__(self):
            super().__init__()
            self.core = core

        def forward(self, x):
            return torch.cat([self.core(part) for part in x.chunk(self.micro_batches)])

    piped = Piped()
    x = torch.randn(4, 3, 32, 32)
    light, _ = observe(piped, core, x, lambda z: z.softmax(-1))
    assert light["attn"].shape[0] == light["probs"].shape[0] == 4 and piped.micro_batches == 2
