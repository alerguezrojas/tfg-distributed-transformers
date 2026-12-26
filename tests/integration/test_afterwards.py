"""``paravit inspect``: what a finished run did not save, read from its weights. It must give what the monitor
would have saved, and write nothing when the weights or the validation set are not those of the run."""
import copy
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from huggingface_hub import constants
from torch.utils.data import DataLoader

from src.analysis.io import AFTER_FILE, START_FILE, list_epochs, load_epoch, load_monitor_set
from src.training import afterwards
from src.training.afterwards import Loaded, Refused, add_blocks, capture
from src.training.builder import TrainingSessionBuilder
from src.training.monitor import drop_arrays
from tests.integration.test_prediction_monitor import _cfg, _small_vit, toy  # noqa: F401

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
import inspect_run  # noqa: E402

STAMP = "25122026_120000"
MODEL = "vit_tiny_patch16_224"
CPU = torch.device("cpu")
BLOCKS = ("depth_blocks", "depth_near", "depth_probs", "depth_plane", "depth_kept", "depth_same")


class Run:
    """A tiny run of one epoch, as the training leaves it on disk."""

    def __init__(self, root, spec, monitored):
        self.root, self.spec, self.task = root, spec, spec.make_task({})
        random.seed(1)
        torch.manual_seed(1)
        cfg = _cfg(root, spec, model=MODEL, epochs=1, monitor={"enabled": True, "samples": 10} if monitored else None)
        cfg["checkpoint"]["dir"] = "checkpoints/test"
        trainer = TrainingSessionBuilder(cfg, CPU, timestamp=STAMP).build()
        self.val = spec.dataset(cfg["data"], "val")
        self.first = copy.deepcopy(trainer.model)
        trainer.fit(DataLoader(spec.dataset(cfg["data"], "train"), batch_size=8), DataLoader(self.val, batch_size=8), epochs=1)
        self.logs = root / "logs" / "test" / spec.name / "single" / MODEL
        self.folder = self.logs / f"inspect_{STAMP}"
        (self.logs / f"train_{STAMP}.log").touch()
        manifest = {"v": 1, "type": "run_manifest", "run_id": STAMP, "dataset": spec.name, "model": MODEL, "mode": "single", "config": cfg}
        (self.logs / f"run_{STAMP}.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.weights = next((root / "checkpoints").rglob("best.pt"))
        self.ckpt = torch.load(self.weights, weights_only=True)
        self.model = trainer.model

    def loaded(self):
        return Loaded(self.model, CPU, None)

    def spoil(self):
        with torch.no_grad():
            for p in self.model.parameters():
                p.add_(torch.randn_like(p))

    def blocks(self, start=None):
        return add_blocks(self.folder, 1, self.loaded(), self.val, self.task, 8, 0, start)

    def capture(self, **metrics):
        capture(self.folder, 1, self.loaded(), self.val, self.task, self.spec.classes, {**self.ckpt["metrics"], **metrics},
                8, 0, say=lambda _: None)


@pytest.fixture
def make(tmp_path, monkeypatch, toy):  # noqa: F811
    monkeypatch.setattr("src.models.vit.timm.create_model", _small_vit(monkeypatch))
    monkeypatch.chdir(tmp_path)
    return lambda monitored, task="multiclass": Run(tmp_path, toy(f"toy_after_{task}", ("a", "b", "c"), task), monitored)


def _files(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()} if folder.is_dir() else {}


def _arrays(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


@pytest.mark.parametrize("lost, start", [(BLOCKS, True), (BLOCKS, False), (("depth_plane", "depth_kept", "depth_same"), True)])
def test_what_is_added_is_what_the_monitor_saves(make, lost, start):
    """Also to a run that had its blocks from before the sheets, whose other arrays stay as they were."""
    run = make(True)
    epoch, first = run.folder / "epoch_001.npz", run.folder / START_FILE
    whole, before = _arrays(epoch), _arrays(first)
    first.unlink()
    drop_arrays(epoch, *lost)
    assert run.blocks(Loaded(run.first, CPU, None) if start else None) == (lost == BLOCKS or "depth_plane" in lost, start)
    now = _arrays(epoch)
    assert set(whole) - set(now) == (set() if start else {"depth_same"})        # nothing to compare with
    for k in now:
        if k in lost and k != "depth_blocks":
            np.testing.assert_allclose(np.abs(now[k].astype(np.float64)), np.abs(whole[k].astype(np.float64)), atol=2e-2)
        else:
            np.testing.assert_array_equal(now[k], whole[k])
    assert first.exists() == start and (not start or set(_arrays(first)) == set(before))
    signed = json.loads((run.folder / AFTER_FILE).read_text())
    assert signed["epoch"] == 1 and set(signed["added"]) <= set(BLOCKS)
    with pytest.raises(Refused, match="ya tiene"):
        run.blocks()


def test_how_it_was_before_training_can_be_added_later(make):
    """The blocks were added when the weights it started from were not on the machine."""
    run = make(True)
    epoch, first = run.folder / "epoch_001.npz", run.folder / START_FILE
    whole, before = _arrays(epoch), _arrays(first)
    first.unlink()
    drop_arrays(epoch, *BLOCKS)
    run.blocks()
    with pytest.raises(Refused, match="no están en esta máquina"):
        run.blocks()
    kept = _arrays(epoch)
    run.blocks(Loaded(run.first, CPU, None))
    now, start = _arrays(epoch), _arrays(first)
    np.testing.assert_allclose(now.pop("depth_same"), whole["depth_same"], atol=2e-2)
    assert set(start) == set(before) and set(now) == set(kept)
    for k in kept:
        np.testing.assert_array_equal(now[k], kept[k])
    assert set(json.loads((run.folder / AFTER_FILE).read_text())["added"]) == set(BLOCKS)       # both times
    with pytest.raises(Refused, match="ya tiene la lectura de los bloques$"):
        run.blocks(Loaded(run.first, CPU, None))


def test_what_was_all_added_later_stays_signed_so(make):
    run = make(False)
    run.capture()
    drop_arrays(run.folder / "epoch_001.npz", "depth_plane", "depth_kept")
    run.blocks()
    assert json.loads((run.folder / AFTER_FILE).read_text())["added"] == ["all"]


@pytest.mark.parametrize("change, here, read", [
    ({}, True, True), ({}, False, False), ({"pretrained": False}, True, False), ({"name": "matvit_small_patch16_224"}, True, False),
])
def test_the_weights_it_started_from_are_only_read_if_they_are_here(make, monkeypatch, change, here, read):
    run = make(False)
    cfg = {"model": {"name": MODEL, **change}, "data": {}}
    monkeypatch.setattr(inspect_run, "downloaded_models", lambda: {f"{MODEL}.augreg_in21k_ft_in1k"} if here else set())
    asked = []
    online = constants.HF_HUB_OFFLINE
    monkeypatch.setattr(inspect_run, "build_eval_model", lambda *_a, pretrained: asked.append((pretrained, constants.is_offline_mode())) or "model")
    info = SimpleNamespace(manifest_path=run.logs / f"run_{STAMP}.json")
    assert inspect_run.starting_model(info, cfg, cfg["model"]["name"], run.spec) == ("model" if read else None)
    assert asked == ([(True, True)] if read else [])            # what is here is not looked for on the internet
    assert constants.HF_HUB_OFFLINE == online
    manifest = json.loads(info.manifest_path.read_text())
    info.manifest_path.write_text(json.dumps({**manifest, "command": "train_single_gpu.py --resume x"}))
    assert inspect_run.starting_model(info, cfg, cfg["model"]["name"], run.spec) is None


def test_other_weights_add_nothing(make):
    run = make(True)
    drop_arrays(run.folder / "epoch_001.npz", *BLOCKS)
    before = _files(run.folder)
    run.spoil()
    with pytest.raises(Refused, match="no dan las respuestas"):
        run.blocks()
    assert _files(run.folder) == before


def test_another_validation_set_adds_nothing(make):
    run = make(True)
    drop_arrays(run.folder / "epoch_001.npz", *BLOCKS)
    before = _files(run.folder)
    x, y = run.val.tensors
    for tensors in ((x.flip(0), y), (x, y.roll(1, 1)), (x[:3], y[:3])):
        run.val.tensors = tensors
        with pytest.raises(Refused, match="no es la del entrenamiento"):
            run.blocks()
    assert _files(run.folder) == before


def test_an_epoch_that_the_monitor_did_not_save(make):
    run = make(True)
    with pytest.raises(Refused, match="no guardó la época 7"):
        add_blocks(run.folder, 7, run.loaded(), run.val, run.task, 8, 0)


@pytest.mark.parametrize("task", ["multiclass", "multilabel"])
def test_a_run_without_monitor_gets_the_whole_capture(make, task):
    run = make(False, task)
    assert not run.folder.exists()
    run.capture()
    assert list_epochs(run.folder) == [1] and [p.name for p in run.logs.iterdir() if p.is_dir()] == [run.folder.name]
    followed, ep = load_monitor_set(run.folder), load_epoch(run.folder, 1)
    assert followed.classes == ["a", "b", "c"] and len(followed.indices) == len(run.val)
    assert ep.embeddings is not None and ep.depth_blocks and ep.val_probs.shape == (len(run.val), 3)
    with torch.no_grad():
        expected = run.task.probabilities(run.model.eval()(run.val.tensors[0])).numpy()
    np.testing.assert_allclose(ep.val_probs, expected, atol=1e-3)
    if task == "multilabel":
        assert ep.threshold == pytest.approx(run.ckpt["metrics"]["optimal_threshold"])
    assert json.loads((run.folder / AFTER_FILE).read_text())["added"] == ["all"]


@pytest.mark.parametrize("metrics, why", [({"f1": 2.0}, "la del entrenamiento fue 2.0000"), ({"auc": float("nan")}, "nan")])
def test_metrics_that_are_not_the_ones_of_the_run_leave_no_trace(make, metrics, why):
    run = make(False)
    with pytest.raises(Refused, match=why):
        run.capture(**metrics)
    assert not run.folder.exists() and not [p for p in run.logs.iterdir() if p.is_dir()]


def test_a_checkpoint_without_metrics_cannot_be_checked(make):
    run = make(False)
    with pytest.raises(Refused, match="ninguna métrica"):
        run.capture(**dict.fromkeys(afterwards.CHECKED))


def test_what_a_monitor_left_half_done_is_not_overwritten(make):
    run = make(False)
    run.folder.mkdir()
    (run.folder / "monitor_set.npz").write_bytes(b"x")
    with pytest.raises(Refused, match="sin ninguna época"):
        run.capture()
    assert _files(run.folder) == {"monitor_set.npz": b"x"}


def test_a_failure_half_way_leaves_no_trace(make, monkeypatch):
    run = make(False)
    monkeypatch.setattr(afterwards, "_sign", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run.capture()
    assert not [p for p in run.logs.iterdir() if p.is_dir()]


def ended(run):
    """A log just written is a run in progress."""
    for path in run.logs.glob(f"*_{STAMP}.*"):
        os.utime(path, (time.time() - 86_400,) * 2)


def test_the_script_from_the_id_of_the_run(make, capsys, monkeypatch):
    monkeypatch.setenv("PARAVIT_MACHINE", "local")
    run = make(False)
    ended(run)
    call = [STAMP, "--root", str(run.root), "--device", "cpu"]
    inspect_run.main(call)
    out = capsys.readouterr().out
    assert "Validación 1/3" in out and "Guardada la inspección de la época 1" in out
    assert list_epochs(run.folder) == [1]
    with pytest.raises(SystemExit, match="ya tiene la lectura.*No se ha guardado nada"):
        inspect_run.main(call)
    with pytest.raises(SystemExit, match="no hay ningún run"):
        inspect_run.main(["01012020_000000", "--root", str(run.root)])
    run.weights.unlink()
    for other in run.weights.parent.glob("*.pt"):
        other.unlink()
    with pytest.raises(SystemExit, match="no hay pesos"):
        inspect_run.main(call)


@pytest.mark.parametrize("monitored", [True, False])
def test_a_resumed_run_keeps_its_own_count_of_epochs(make, monkeypatch, monitored):
    """``--resume``: the checkpoint goes on counting from the run before, unlike the table and the monitor."""
    monkeypatch.setenv("PARAVIT_MACHINE", "local")
    run = make(monitored)
    ended(run)
    torch.save({**run.ckpt, "epoch": 4}, run.weights)
    if monitored:
        drop_arrays(run.folder / "epoch_001.npz", *BLOCKS)
    call = [STAMP, "--root", str(run.root), "--device", "cpu"]
    inspect_run.main(call)
    assert list_epochs(run.folder) == [1] and load_epoch(run.folder, 1).depth_blocks


def test_weights_of_no_epoch_of_the_run(make, monkeypatch):
    monkeypatch.setenv("PARAVIT_MACHINE", "local")
    run = make(False)
    ended(run)
    torch.save({**run.ckpt, "metrics": {**run.ckpt["metrics"], "loss": 9.0}}, run.weights)
    with pytest.raises(SystemExit, match="de qué época"):
        inspect_run.main([STAMP, "--root", str(run.root), "--device", "cpu"])
    assert not run.folder.exists()


def test_a_run_in_progress_is_not_completed(make, monkeypatch):
    monkeypatch.setenv("PARAVIT_MACHINE", "local")
    run = make(False)
    events = run.logs / f"events_{STAMP}.jsonl"
    events.write_text("".join(x for x in events.read_text().splitlines(True) if json.loads(x)["type"] != "run_end"))
    with pytest.raises(SystemExit, match="no ha terminado"):
        inspect_run.main([STAMP, "--root", str(run.root), "--device", "cpu"])
    assert not run.folder.exists()


def test_a_signature_that_cannot_be_written_adds_no_blocks(make, monkeypatch):
    run = make(True)
    drop_arrays(run.folder / "epoch_001.npz", *BLOCKS)
    before = _files(run.folder)
    with monkeypatch.context() as m:
        m.setattr(afterwards, "_sign", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            run.blocks()
    assert _files(run.folder) == before
    run.blocks()
    assert load_epoch(run.folder, 1).depth_blocks


def test_the_metrics_that_are_not_defined_do_not_count(make):
    run = make(False)
    now = run.ckpt["metrics"]
    real = afterwards.Trainer.metrics_of
    try:
        afterwards.Trainer.metrics_of = staticmethod(lambda *a: {**real(*a), "auc": float("nan")})
        with pytest.raises(Refused, match="da auc nan"):
            run.capture()
        run.capture(auc=float("nan"))
    finally:
        afterwards.Trainer.metrics_of = staticmethod(real)
    assert now["f1"] is not None and list_epochs(run.folder) == [1]


def test_what_a_killed_try_left_is_swept(make):
    run = make(False)
    dead, alive = (run.logs / f"{run.folder.name}.{pid}.tmp" for pid in (2**22 + 7, os.getppid()))
    dead.mkdir()
    alive.mkdir()
    run.capture()
    assert not dead.exists() and alive.exists() and run.folder.exists()


def test_a_large_validation_does_not_keep_a_file_open_per_batch(make):
    """The labels come from the workers in shared memory: kept as they are, 1024 batches exhaust the usual limit."""
    run = make(False)
    opened = []
    afterwards._validate(run.loaded(), run.val, run.task, 1, 1, say=lambda _: opened.append(len(os.listdir("/proc/self/fd"))))
    assert len(opened) == 2 and opened[-1] - opened[0] < len(run.val) // 2
