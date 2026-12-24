"""X-ray end to end (docs/diseno_radiografia.md): the builder trains with ``--xray`` and leaves
``xray_<EEE>.npz``, ``step_<EEE>.npz`` and the ``xray`` event; and observing changes nothing."""
import json
import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data import registry
from src.data.registry import register_dataset
from src.data.spec import DatasetSpec
from src.training.builder import TrainingSessionBuilder

MODEL = "vit_tiny_patch16_224"


class _Labelled(TensorDataset):
    @property
    def targets(self):
        return self.tensors[1]


def _build(data_cfg, split, transform):
    g = torch.Generator().manual_seed(0 if split == "train" else 1)
    x = torch.randn(24, 3, 32, 32, generator=g)
    y = torch.eye(3)[torch.randint(0, 3, (24,), generator=g)]
    return _Labelled(x, y)


@pytest.fixture
def toy():
    spec = register_dataset(DatasetSpec(
        name="toy_xray", description="synthetic", classes=("a", "b", "c"), task="multiclass",
        in_channels=3, required_keys=(), build=_build, transforms=lambda split: None))
    yield spec
    registry._REGISTRY.pop("toy_xray", None)


def _train(tmp_path, monkeypatch, spec, monitor=None, xray=False, epochs=2, seed=7):
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = {
        "data": {"name": spec.name, "num_workers": 0},
        "model": {"name": MODEL, "pretrained": False, "img_size": 32},
        "training": {"epochs": epochs, "batch_size": 8, "lr": 0.001, "log_batch_every": 2},
        "checkpoint": {"dir": str(tmp_path / "ckpt")},
        "output": {"env": "test"},
    }
    if monitor is not None:
        cfg["monitor"] = monitor
    builder = TrainingSessionBuilder(cfg, torch.device("cpu"), timestamp="t").with_layers("confusion")
    trainer = (builder.with_xray() if xray else builder).build()
    dl_train = DataLoader(spec.dataset(cfg["data"], "train"), batch_size=8, shuffle=True,
                          generator=torch.Generator().manual_seed(seed))
    trainer.fit(dl_train, DataLoader(spec.dataset(cfg["data"], "val"), batch_size=8), epochs=epochs)
    return trainer, tmp_path / "logs" / "test" / spec.name / "single" / MODEL


def test_xray_flag_leaves_both_files_and_the_event(tmp_path, monkeypatch, toy):
    _, log_dir = _train(tmp_path, monkeypatch, toy, monitor={"samples": 12, "gradcam": 4,
                                                             "xray": {"step_batch": 2}},
                        xray=True)                          # --xray alone implies the monitor
    inspect = log_dir / "inspect_t"
    events = [json.loads(x) for x in (log_dir / "events_t.jsonl").read_text().splitlines()]
    xrays = [e for e in events if e["type"] == "xray"]
    assert [e["epoch"] for e in xrays] == [1, 2]
    for e in xrays:
        assert e["files"] == [f"inspect_t/xray_{e['epoch']:03d}.npz", f"inspect_t/step_{e['epoch']:03d}.npz"]
        assert e["seconds"] > 0
        assert [u["id"] for u in e["units"]] == [f"backbone.blocks.{i}.mlp.act" for i in range(12)]
        assert all(0 <= u["units_off"] <= 1 and u["vectors"] == 10 for u in e["units"])   # 2 x (4 + cls)
    sample, step = np.load(inspect / "xray_001.npz"), np.load(inspect / "step_001.npz")
    assert sample["token_norm"].shape == (4, 12, 2, 2)            # 4 samples, 12 blocks
    assert sample["attn_cls"].shape == (4, 12, 3, 2, 2)
    assert sample["rollout"].shape == (4, 2, 2)
    assert sample["positions"].tolist() == np.load(inspect / "monitor_set.npz")["panel"][:4].tolist()
    assert str(step["timer"]) == "cpu_wall"
    assert int(step["batch"]) == 2
    assert (step["block_bwd_ms"] > 0).all()
    assert step["step_ms"] > 0
    sizes = {p.name: p.stat().st_size for p in inspect.glob("*_00[12].npz")}
    print("x-ray file sizes (bytes):", sizes)                    # reported in the PR
    assert {"xray_001.npz", "step_001.npz", "epoch_001.npz"} <= set(sizes)


def test_xray_off_by_default_and_with_the_step_disabled(tmp_path, monkeypatch, toy):
    _, log_dir = _train(tmp_path / "off", monkeypatch, toy, monitor={"enabled": True, "gradcam": 2},
                        epochs=1)
    assert not list((log_dir / "inspect_t").glob("xray_*"))
    assert not list((log_dir / "inspect_t").glob("step_*"))
    _, log_dir = _train(tmp_path / "nostep", monkeypatch, toy, epochs=1, xray=True,
                        monitor={"gradcam": 2, "xray": {"step": False}})
    assert (log_dir / "inspect_t" / "xray_001.npz").exists()
    assert not list((log_dir / "inspect_t").glob("step_*"))


def test_xray_does_not_change_the_training(tmp_path, monkeypatch, toy):
    monitor = {"enabled": True, "samples": 10, "gradcam": 3}
    plain, _ = _train(tmp_path / "plain", monkeypatch, toy, monitor=monitor)
    rng_plain, py_plain = torch.get_rng_state(), random.getstate()
    watched, _ = _train(tmp_path / "xray", monkeypatch, toy,
                        monitor={**monitor, "xray": {"enabled": True, "step_batch": 2}})
    for (n1, p1), (_, p2) in zip(plain.model.named_parameters(), watched.model.named_parameters()):
        assert torch.equal(p1, p2), f"{n1} differs with the x-ray on"
    assert torch.equal(rng_plain, torch.get_rng_state())
    assert py_plain == random.getstate()


def test_a_failing_sample_capture_does_not_stop_the_training(tmp_path, monkeypatch, toy):
    def boom(*_a, **_k):
        raise RuntimeError("boom")
    monkeypatch.setattr("src.training.xray.capture_sample", boom)
    with pytest.warns(RuntimeWarning, match="x-ray of the sample failed"):
        _, log_dir = _train(tmp_path, monkeypatch, toy, xray=True,
                            monitor={"gradcam": 2, "xray": {"step_batch": 2}})
    inspect = log_dir / "inspect_t"
    assert (inspect / "epoch_002.npz").exists()
    assert not list(inspect.glob("xray_*"))
    assert (inspect / "step_002.npz").exists()                    # the step still works


def test_xray_alone_keeps_the_per_batch_alert_checks(tmp_path, monkeypatch, toy):
    from src.training.alerts import AlertMonitor
    calls = []
    real = AlertMonitor.on_batch
    monkeypatch.setattr(AlertMonitor, "on_batch",
                        lambda self, *a: (calls.append(a[1]), real(self, *a))[1])
    _, log_dir = _train(tmp_path, monkeypatch, toy, xray=True, epochs=1)    # no monitor section
    assert calls == [1, 2, 3]
    events = [json.loads(x) for x in (log_dir / "events_t.jsonl").read_text().splitlines()]
    assert events[0]["config"]["monitor"]["enabled"] is True      # the effective config
