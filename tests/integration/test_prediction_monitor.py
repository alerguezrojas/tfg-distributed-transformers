"""Prediction and layer monitors (docs/inspeccion.md): contract of the saved data,
Grad-CAM, and — most important — that monitoring never changes the training."""
import json
import random
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data import registry
from src.data.registry import register_dataset
from src.data.spec import DatasetSpec
from src.training.builder import TrainingSessionBuilder
from src.training.monitor import (
    PredictionMonitor, SpacedEpochs, drop_arrays, grad_cam, layer_group, panel_positions, select_indices, thumbnails,
)


class _Labelled(TensorDataset):
    @property
    def targets(self):
        return self.tensors[1]


def _build(n_classes, channels, task, size=32):
    def build(data_cfg, split, transform):
        g = torch.Generator().manual_seed(0 if split == "train" else 1)
        n = 24
        x = torch.randn(n, channels, size, size, generator=g)
        if task == "multiclass":
            y = torch.eye(n_classes)[torch.randint(0, n_classes, (n,), generator=g)]
        else:
            y = (torch.rand(n, n_classes, generator=g) < 0.4).float()
        return _Labelled(x, y)
    return build


@pytest.fixture
def toy(request):
    names = []

    def _make(name, classes, task, channels=3, size=32):
        spec = DatasetSpec(name=name, description="synthetic", classes=classes, task=task,
                           in_channels=channels, required_keys=(),
                           build=_build(len(classes), channels, task, size),
                           transforms=lambda split: None)
        names.append(name)
        return register_dataset(spec)

    yield _make
    for name in names:
        registry._REGISTRY.pop(name, None)


def _cfg(tmp_path, spec, model="resnet18", monitor=None, epochs=2):
    cfg = {
        "data": {"name": spec.name, "num_workers": 0},
        "model": {"name": model, "pretrained": False},
        "training": {"epochs": epochs, "batch_size": 8, "lr": 0.001, "log_batch_every": 2,
                     "mixup_alpha": 0.2, "label_smoothing": 0.1},
        "checkpoint": {"dir": str(tmp_path / "ckpt")},
        "output": {"env": "test"},
    }
    if monitor is not None:
        cfg["monitor"] = monitor
    return cfg


def _train(tmp_path, monkeypatch, spec, monitor=None, model="resnet18", epochs=2, seed=7):
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    random.seed(seed)                       # mixup decides with Python's random
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = _cfg(tmp_path, spec, model=model, monitor=monitor, epochs=epochs)
    trainer = (TrainingSessionBuilder(cfg, torch.device("cpu"), timestamp="t")
               .with_layers("confusion").build())
    dl_train = DataLoader(spec.dataset(cfg["data"], "train"), batch_size=8, shuffle=True,
                          generator=torch.Generator().manual_seed(seed))
    dl_val = DataLoader(spec.dataset(cfg["data"], "val"), batch_size=8)
    trainer.fit(dl_train, dl_val, epochs=epochs)
    log_dir = tmp_path / "logs" / "test" / spec.name / "single" / model
    return trainer, log_dir


def _events(log_dir):
    return [json.loads(x) for x in (log_dir / "events_t.jsonl").read_text().splitlines()]


# ── The invariant ─────────────────────────────────────────────────────────────

@pytest.fixture
def one_thread():
    """With several CPU threads two equal trainings can differ in the last digits (3 of 15 without any
    monitor, about 1e-6): the comparison below is exact, so it needs one."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_monitoring_does_not_change_the_training(tmp_path, monkeypatch, toy, one_thread):
    spec = toy("toy_inv", ("a", "b", "c"), "multiclass")
    plain, _ = _train(tmp_path / "plain", monkeypatch, spec)
    rng_after_plain = torch.get_rng_state()
    random_after_plain = random.getstate()
    watched, _ = _train(tmp_path / "watched", monkeypatch, spec,
                        monitor={"enabled": True, "samples": 10, "gradcam": 3})
    rng_after_watched = torch.get_rng_state()

    for (n1, p1), (n2, p2) in zip(plain.model.named_parameters(),
                                  watched.model.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2), f"{n1} differs with the monitor on"
    assert torch.equal(rng_after_plain, rng_after_watched)    # no global draws
    assert random.getstate() == random_after_plain


# ── Saved data follows the contract ───────────────────────────────────────────

def test_monitor_writes_the_inspection_contract(tmp_path, monkeypatch, toy):
    spec = toy("toy_contract", ("a", "b", "c", "d"), "multiclass")
    _, log_dir = _train(tmp_path, monkeypatch, spec,
                        monitor={"enabled": True, "samples": 12, "gradcam": 4,
                                 "thumbnail": 16})
    inspect = log_dir / "inspect_t"
    ms = np.load(inspect / "monitor_set.npz")
    assert ms["indices"].shape == (12,) and ms["targets"].shape == (12, 4)
    assert ms["thumbs"].shape == (12, 16, 16, 3) and ms["thumbs"].dtype == np.uint8
    assert list(ms["classes"]) == ["a", "b", "c", "d"] and str(ms["task"]) == "multiclass"
    assert len(ms["panel"]) == 4 and ms["targets"].sum(axis=1).tolist() == [1] * 12

    for epoch in (1, 2):
        ep = np.load(inspect / f"epoch_{epoch:03d}.npz")
        assert ep["probs"].shape == (12, 4) and ep["probs"].dtype == np.float16
        np.testing.assert_allclose(ep["probs"].astype(np.float32).sum(1), 1, atol=1e-2)
        assert ep["loss"].shape == (12,) and (ep["loss"] >= 0).all()
        assert ep["embeddings"].shape == (12, 512)              # resnet18 features
        assert ep["depth_near"].shape == (8, 12) and len(ep["depth_blocks"]) == 8
        assert "depth_probs" not in ep.files                    # its blocks differ in width
        assert ep["depth_plane"].shape == (8, 12, 2) and ep["depth_same"].shape == ep["depth_kept"].shape == (8,)
        assert ep["cam"].shape[0] == 4 and ep["cam"].dtype == np.uint8
        assert ep["cam_class"].shape == (4,)
        assert ep["val_probs"].shape == (24, 4) and ep["val_targets"].shape == (24, 4)
        assert float(ep["threshold"]) == pytest.approx(0.5)

    before = np.load(inspect / "start.npz")
    assert set(before.files) == {"probs", "loss", "embeddings", "depth_blocks", "depth_near", "depth_plane", "depth_kept"}
    assert before["embeddings"].shape == (12, 512) and before["depth_plane"].shape == (8, 12, 2)

    events = _events(log_dir)
    kinds = [e["type"] for e in events]
    start = next(e for e in events if e["type"] == "monitor_start")
    assert start["dir"] == "inspect_t" and start["samples"] == 12 and start["panel"] == 4
    assert start["embedding_dim"] == 512
    inspections = [e for e in events if e["type"] == "inspection"]
    assert [e["epoch"] for e in inspections] == [1, 2]
    assert inspections[0]["file"] == "inspect_t/epoch_001.npz"
    assert kinds.index("monitor_start") > kinds.index("run_start")
    layers = [e for e in events if e["type"] == "layers"]
    assert layers and {"name", "grad_norm", "weight_norm", "update_ratio"} <= set(
        layers[0]["groups"][0])
    hists = [e for e in events if e["type"] == "histograms" and e["kind"] == "weights"]
    assert [h["epoch"] for h in hists] == [1, 2]
    g = hists[0]["groups"][0]
    assert len(g["edges"]) == 33 and len(g["counts"]) == 32


def test_multilabel_vit_with_gradcam_and_threshold(tmp_path, monkeypatch, toy):
    spec = toy("toy_vit", ("x", "y", "z"), "multilabel", size=32)
    model = "vit_tiny_patch16_224"
    monkeypatch.setattr("src.models.vit.timm.create_model",
                        _small_vit(monkeypatch), raising=True)
    _, log_dir = _train(tmp_path, monkeypatch, spec, model=model, epochs=1,
                        monitor={"enabled": True, "samples": 8, "gradcam": 3,
                                 "layers": False, "embeddings": False})
    ep = np.load(log_dir / "inspect_t" / "epoch_001.npz")
    assert ep["cam"].shape == (3, 4, 4)                       # 32 px / patch 8 → 4×4
    assert ep["cam"].max() == 255                              # non-trivial maps
    assert "embeddings" not in ep.files
    assert 0 < float(ep["threshold"]) < 1
    assert not [e for e in _events(log_dir) if e["type"] in ("layers", "histograms")]


class _Grouped(_Labelled):
    """A val set that exposes per-sample metadata (duck-typed ``groups()``)."""

    def groups(self):
        n = len(self)
        return {"centre": np.array(["x" if i % 3 else "y" for i in range(n)]),
                "age": np.arange(n) * 2}


def test_monitor_writes_groups_aligned_with_monitor_set(tmp_path, monkeypatch, toy):
    base = _build(3, 3, "multiclass")
    spec = register_dataset(DatasetSpec(
        name="toy_groups", description="synthetic", classes=("a", "b", "c"),
        task="multiclass", in_channels=3, required_keys=(), transforms=lambda split: None,
        build=lambda cfg, split, t: _Grouped(*base(cfg, split, t).tensors)))
    try:
        _, log_dir = _train(tmp_path, monkeypatch, spec,
                            monitor={"enabled": True, "samples": 10})
    finally:
        registry._REGISTRY.pop("toy_groups", None)
    inspect = log_dir / "inspect_t"
    idx = np.load(inspect / "monitor_set.npz")["indices"]
    g = np.load(inspect / "groups.npz")
    assert g["centre"].shape == (10,) and g["age"].shape == (10,)
    assert g["age"].tolist() == (idx * 2).tolist()                # row i = sample idx[i]
    assert g["centre"].tolist() == ["x" if i % 3 else "y" for i in idx]


def test_no_groups_file_without_groups_method(tmp_path, monkeypatch, toy):
    spec = toy("toy_nogroups", ("a", "b", "c"), "multiclass")
    _, log_dir = _train(tmp_path, monkeypatch, spec, monitor={"enabled": True, "samples": 10})
    assert not (log_dir / "inspect_t" / "groups.npz").exists()


def test_dataset_groups_looks_through_subset():
    from torch.utils.data import Subset

    from src.training.monitor import dataset_groups
    ds = _Grouped(torch.zeros(6, 1), torch.zeros(6, 2))
    assert dataset_groups(Subset(ds, [4, 1, 2]))["age"].tolist() == [8, 2, 4]
    assert dataset_groups(Subset(Subset(ds, [5, 3, 0]), [2, 0]))["age"].tolist() == [0, 10]
    assert dataset_groups(Subset(TensorDataset(torch.zeros(3, 1)), [0])) is None


def test_dataset_groups_rejects_misaligned_variable():
    from src.training.monitor import dataset_groups

    class Bad(_Labelled):
        def groups(self):
            return {"centre": np.array(["x"])}
    with pytest.raises(ValueError, match="expected"):
        dataset_groups(Bad(torch.zeros(4, 1), torch.zeros(4, 2)))


def _small_vit(monkeypatch):
    import timm
    real = timm.create_model

    def create(name, **kw):
        if name.startswith("vit_"):
            kw.update(img_size=32, patch_size=8, depth=2, num_heads=2, embed_dim=32)
        return real(name, **kw)
    return create


def test_monitor_off_by_default(tmp_path, monkeypatch, toy):
    spec = toy("toy_off", ("a", "b"), "multiclass")
    _, log_dir = _train(tmp_path, monkeypatch, spec)
    assert not (log_dir / "inspect_t").exists()
    assert not [e for e in _events(log_dir) if e["type"] == "monitor_start"]


def test_monitor_every_n_epochs_keeps_the_last(tmp_path, monkeypatch, toy):
    spec = toy("toy_every", ("a", "b"), "multiclass")
    _, log_dir = _train(tmp_path, monkeypatch, spec, epochs=3,
                        monitor={"enabled": True, "samples": 6, "every": 2, "gradcam": 0,
                                 "layers": False})
    files = sorted(p.name for p in (log_dir / "inspect_t").glob("epoch_*.npz"))
    assert files == ["epoch_002.npz", "epoch_003.npz"]


def _kept(epochs, best, spacing=5):
    """Epochs that end up with embeddings, inspecting ``epochs`` with new bests at ``best``."""
    spaced, have = SpacedEpochs(spacing), set()
    for e in epochs:
        have.add(e)
        have -= set(spaced.add(e, e in best))
    return sorted(have)


@pytest.mark.parametrize("epochs, best, spacing, kept", [
    (range(1, 13), {1, 2, 4}, 5, [1, 4, 6, 11, 12]),       # first, spaced, best and last
    (range(1, 9), {1, 2, 3, 8}, 5, [1, 6, 8]),             # an old best is let go
    (range(1, 4), {1}, 1, [1, 2, 3]),                      # 1 = every epoch
    (range(2, 21, 2), {2, 4}, 5, [2, 4, 8, 14, 20]),       # with monitor.every: 2
    ([1], {1}, 5, [1]),
    (range(1, 5), set(), 5, [1, 4]),                       # the metric never improves
])
def test_which_epochs_keep_their_embeddings(epochs, best, spacing, kept):
    assert _kept(epochs, best, spacing) == kept


def test_the_heavy_arrays_are_spaced_and_nothing_else_is_lost(tmp_path, monkeypatch, toy):
    spec = toy("toy_spaced", ("a", "b", "c"), "multiclass")
    base = {"enabled": True, "samples": 6, "gradcam": 2}
    _, every = _train(tmp_path / "every", monkeypatch, spec, epochs=5,
                      monitor={**base, "embeddings_every": 1})
    _, spaced = _train(tmp_path / "spaced", monkeypatch, spec, epochs=5, monitor=base)
    best = {e["epoch"] for e in _events(spaced) if e["type"] == "epoch_end" and e["is_best"]}
    have, heavy = [], {"embeddings"}
    for e in range(1, 6):
        name = f"inspect_t/epoch_{e:03d}.npz"
        with np.load(every / name) as a, np.load(spaced / name) as b:
            assert heavy <= set(a.files)
            assert set(a.files) - set(b.files) in (set(), heavy)        # they go together
            for k in b.files:
                assert a[k].dtype == b[k].dtype
                np.testing.assert_array_equal(a[k], b[k])
            if "embeddings" in b.files:
                have.append(e)
    assert have == sorted({1, max(best), 5})
    assert not list((spaced / "inspect_t").glob(".*"))      # no temporaries left


def _monitor(tmp_path, selection=None):
    sink = SimpleNamespace(emit=lambda *_a, **_k: None)
    monitor = PredictionMonitor(None, None, None, ("a",), sink, tmp_path, "t", {}, selection=selection)
    monitor.dir.mkdir()
    monitor._indices = np.arange(2)

    def capture(epoch, _val_m):
        np.savez_compressed(monitor._epoch_path(epoch), probs=np.ones(2), embeddings=np.ones((2, 3)))
        return monitor._epoch_path(epoch)
    monitor._capture = capture
    return monitor


def _has_embeddings(monitor):
    found = []
    for path in sorted(monitor.dir.glob("epoch_*.npz")):
        with np.load(path) as z:
            assert "probs" in z.files
            if "embeddings" in z.files:
                found.append(int(path.stem[6:]))
    return found


def test_a_resumed_run_keeps_its_own_best_epoch(tmp_path):
    """With ``--resume`` no epoch may beat the inherited best; the web still opens the run's own."""
    monitor = _monitor(tmp_path, selection=lambda m: m["f1"])
    for epoch, f1 in enumerate([float("nan"), 0.5, 0.8, 0.7, 0.65], start=1):
        monitor.on_epoch_end(epoch, 9, {}, {"f1": f1}, 0.9, False, 1.0)
    assert _has_embeddings(monitor) == [1, 3, 5]


@pytest.mark.parametrize("offset", [0, 3])
def test_a_resumed_run_has_no_picture_of_before_training(tmp_path, offset):
    monitor = _monitor(tmp_path)
    monitor._trainer = SimpleNamespace(_epoch_offset=offset)
    monitor.prepare = lambda: None
    monitor.read_start = lambda _t: {"probs": np.ones(2)}
    monitor.on_fit_start(2)
    assert (monitor.dir / "start.npz").exists() == (offset == 0)


def test_a_failed_first_picture_does_not_hide_a_failed_capture(tmp_path):
    monitor = _monitor(tmp_path)
    def broken(*_a):
        raise OSError("disk full")
    monitor.prepare, monitor.keep_start, monitor._capture = lambda: None, broken, broken
    with pytest.warns(RuntimeWarning, match="before training"):
        monitor.on_fit_start(2)
    with pytest.warns(RuntimeWarning, match="disk full") as said:
        for epoch in (1, 2):
            monitor.on_epoch_end(epoch, 9, {}, {}, 0.0, False, 1.0)
    assert len(said) == 1


def test_a_failed_thinning_does_not_hide_a_failed_capture(tmp_path, monkeypatch):
    monitor = _monitor(tmp_path)
    monkeypatch.setattr("src.training.monitor.drop_arrays", lambda *_a: (_ for _ in ()).throw(OSError("busy")))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for epoch in (1, 2, 3, 4):
            monitor.on_epoch_end(epoch, 9, {}, {}, 0.0, False, 1.0)
        monitor._capture = lambda *_a: (_ for _ in ()).throw(OSError("disk full"))
        monitor.on_epoch_end(5, 9, {}, {}, 0.0, False, 1.0)
    said = [str(w.message) for w in caught]
    assert len(said) == 2 and "busy" in said[0] and "disk full" in said[1]


def test_a_failed_rewrite_keeps_the_file(tmp_path, monkeypatch):
    path = tmp_path / "epoch_001.npz"
    np.savez_compressed(path, probs=np.ones(3), embeddings=np.ones((3, 2)))
    before = path.read_bytes()

    def full(*_a, **_k):
        raise OSError("No space left on device")
    monkeypatch.setattr("src.training.monitor.np.savez_compressed", full)
    with pytest.raises(OSError):
        drop_arrays(path, "embeddings")
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


def test_a_broken_dataset_only_warns(tmp_path, monkeypatch, toy):
    spec = toy("toy_broken", ("a", "b"), "multiclass")
    monkeypatch.setattr("src.training.monitor.thumbnails",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("unreadable")))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, log_dir = _train(tmp_path, monkeypatch, spec,
                            monitor={"enabled": True, "samples": 6})
    assert any("unreadable" in str(w.message) for w in caught)
    assert _events(log_dir)[-1]["status"] == "completed"


# ── Helpers ───────────────────────────────────────────────────────────────────

def test_select_indices_is_seeded_and_covers_rare_classes():
    labels = torch.zeros(100, 3)
    labels[:95, 0] = 1
    labels[95:98, 1] = 1
    labels[98:, 2] = 1
    state = torch.get_rng_state()
    idx = select_indices(100, 12, seed=3, labels=labels)
    assert torch.equal(state, torch.get_rng_state())
    assert len(idx) == 12 and len(set(idx)) == 12
    assert set(range(95, 100)) <= set(idx.tolist())            # rare classes kept
    assert (idx == select_indices(100, 12, seed=3, labels=labels)).all()
    assert len(select_indices(5, 12, seed=0)) == 5


def test_panel_cycles_through_classes():
    targets = np.eye(3, dtype=np.uint8)[[0, 0, 0, 1, 1, 2]]
    assert sorted(targets[panel_positions(targets, 3)].argmax(1).tolist()) == [0, 1, 2]
    assert len(panel_positions(targets, 0)) == 0


def test_thumbnails_scale_each_image_and_replicate_gray():
    x = torch.linspace(-4, 9, 400).reshape(1, 1, 20, 20).repeat(2, 1, 1, 1)
    t = thumbnails(x, 8)
    assert t.shape == (2, 8, 8, 3) and t.dtype == np.uint8
    assert t.max() > 230 and t.min() < 25                     # stretched to its own range
    assert (t[..., 0] == t[..., 2]).all()


def test_thumbnails_with_true_colour_keep_the_hue():
    x = torch.zeros(1, 3, 8, 8)
    x[0, 0], x[0, 1, :4] = 1.0, 0.5                            # red, with half of green in the upper half
    assert thumbnails(x, 8, true_colour=True)[0, 0, 0].tolist() == [255, 128, 0]
    assert thumbnails(x, 8)[0, 0, 0].tolist() == [0, 255, 0]    # each channel by itself: another colour


def test_layer_groups():
    assert layer_group("module.backbone.blocks.3.attn.qkv.weight") == "backbone.blocks.3"
    assert layer_group("base.head.1.bias") == "head.1"
    assert layer_group("backbone.cls_token") == "backbone.cls_token"
    assert layer_group("backbone.layer4.1.conv2.weight") == "backbone.layer4.1"


def test_gradcam_never_touches_parameter_gradients():
    from src.models.vit import TimmClassifier
    model = TimmClassifier("resnet18", num_classes=3, pretrained=False).eval()
    images = torch.randn(2, 3, 64, 64)
    maps = grad_cam(model, model, images, torch.tensor([0, 2]))
    assert maps.shape == (2, 2, 2) and maps.dtype == np.uint8
    assert maps.max() == 255
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("name", ["xcit_nano_12_p16_224", "cait_xxs24_224"])
def test_gradcam_of_networks_with_class_attention_covers_every_patch(name):
    from src.models.vit import TimmClassifier
    torch.manual_seed(0)
    model = TimmClassifier(name, num_classes=3, pretrained=False).eval()
    maps = grad_cam(model, model, torch.randn(2, 3, 224, 224), torch.tensor([0, 2]))
    assert maps is not None and maps.shape == (2, 14, 14) and maps.max() == 255


def test_binary_subset_keeps_negatives():
    labels = torch.zeros(2000, 1)
    labels[:500] = 1                                            # 25 % positives
    idx = select_indices(2000, 200, seed=0, labels=labels)
    frac = labels[idx].mean().item()
    assert 0.4 < frac < 0.6                                     # balanced, not ~100 %


def test_a_failing_gradcam_keeps_the_predictions(tmp_path, monkeypatch, toy):
    spec = toy("toy_camfail", ("a", "b"), "multiclass")
    monkeypatch.setattr("src.training.monitor.grad_cam",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA OOM")))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, log_dir = _train(tmp_path, monkeypatch, spec,
                            monitor={"enabled": True, "samples": 6, "gradcam": 2})
    assert any("Grad-CAM failed" in str(w.message) for w in caught)
    for epoch in (1, 2):
        ep = np.load(log_dir / "inspect_t" / f"epoch_{epoch:03d}.npz")
        assert "probs" in ep.files and "cam" not in ep.files


def test_monitor_with_trace_off_warns(tmp_path, monkeypatch, toy):
    spec = toy("toy_traceoff", ("a", "b"), "multiclass")
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(tmp_path, spec, monitor={"enabled": True})
    with pytest.warns(RuntimeWarning, match="trace off"):
        TrainingSessionBuilder(cfg, torch.device("cpu"), timestamp="t").with_trace("off").build()


def test_gradcam_of_a_pipelined_model_covers_every_image():
    """GPipe fires the hooks once per micro-batch: Grad-CAM must still give one map per image
    (it runs its forward on the whole batch) and leave the micro-batches as they were."""
    from src.models.model_parallel import ModelParallelViT
    from src.models.vit import build_model
    base = build_model("vit_tiny_patch16_224", num_classes=3, pretrained=False).eval()
    piped = ModelParallelViT(base, devices=["cpu", "cpu"], micro_batches=4)
    maps = grad_cam(piped, base, torch.randn(8, 3, 224, 224), torch.zeros(8, dtype=torch.long))
    assert maps.shape == (8, 14, 14)
    assert piped.micro_batches == 4


def test_a_vit_saves_what_it_would_answer_after_each_block(tmp_path, monkeypatch, toy):
    spec = toy("toy_depth", ("a", "b"), "multilabel", size=224)
    _, log_dir = _train(tmp_path, monkeypatch, spec, model="vit_tiny_patch16_224", epochs=1,
                        monitor={"enabled": True, "samples": 6, "gradcam": 0, "layers": False, "architecture": False})
    ep = np.load(log_dir / "inspect_t" / "epoch_001.npz")
    assert ep["depth_probs"].shape == (12, 6, 2) and ep["depth_near"].shape == (12, 6)
    np.testing.assert_allclose(ep["depth_probs"][-1], ep["probs"], atol=2e-3)
    assert "depth_probs" not in np.load(log_dir / "inspect_t" / "start.npz").files      # its head knew nothing
    assert ep["embeddings"].shape == (6, 192)       # the head's own hook only saw the real pass


def test_the_blocks_can_be_turned_off_and_a_failure_does_not_stop_the_training(tmp_path, monkeypatch, toy):
    spec = toy("toy_nodepth", ("a", "b", "c"), "multiclass")
    base = {"enabled": True, "samples": 6, "gradcam": 0}
    _, off = _train(tmp_path / "off", monkeypatch, spec, epochs=1, monitor={**base, "depth": False})
    assert not [k for k in np.load(off / "inspect_t/epoch_001.npz").files if k.startswith("depth")]
    monkeypatch.setattr("src.training.depth.likeness", lambda *_a: (_ for _ in ()).throw(MemoryError("full")))
    with pytest.warns(RuntimeWarning, match="reading the blocks") as said:
        _, bad = _train(tmp_path / "bad", monkeypatch, spec, epochs=2, monitor=base)
    assert len([w for w in said if "reading the blocks" in str(w.message)]) == 1
    files = np.load(bad / "inspect_t/epoch_002.npz").files
    assert "probs" in files and not [k for k in files if k.startswith("depth")]
