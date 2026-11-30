"""PANDA con la cabeza auxiliar de Gleason, de punta a punta en CPU: el builder crea un
modelo con 6 + 8 salidas, la época entrena y valida, y lo guardado/evaluado es solo ISUP."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data import panda
from src.data.registry import get_dataset_spec
from src.training.builder import TrainingSessionBuilder

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
import eval as eval_script  # noqa: E402

SCORES = {0: "0+0", 1: "3+3", 2: "3+4", 3: "4+3", 4: "4+4", 5: "4+5"}


@pytest.fixture
def root(tmp_path):
    rows = [(f"s{g}_{i}", "radboud", g, SCORES[g], split)
            for g in range(6) for i, split in enumerate(["train"] * 3 + ["val"] * 2)]
    meta = pd.DataFrame(rows, columns=["image_id", "data_provider", "isup_grade",
                                       "gleason_score", "split"])
    meta.drop(columns="split").to_csv(tmp_path / "train.csv", index=False)
    meta[["image_id", "split"]].to_csv(tmp_path / "splits.csv", index=False)
    mosaics = tmp_path / panda.DEFAULT_MOSAIC_DIR
    mosaics.mkdir()
    rng = np.random.default_rng(0)
    for i in meta["image_id"]:
        Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(
            mosaics / f"{i}.jpg")
    return tmp_path


def _cfg(root, tmp_path, aux):
    return {
        "data": {"name": "panda", "root": str(root), "image_size": 32, "num_workers": 0,
                 "aux_gleason": aux},
        "model": {"name": "resnet18", "pretrained": False},
        "training": {"epochs": 1, "batch_size": 6, "lr": 0.001, "aux_weight": 0.5,
                     "label_smoothing": 0.1, "mixup_alpha": 0.2, "select_by": "qwk"},
        "checkpoint": {"dir": str(tmp_path / "ckpt")},
        "output": {"env": "test"},
    }


def _fit(cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trainer = (TrainingSessionBuilder(cfg, torch.device("cpu"), timestamp="t")
               .with_trace("simple").with_layers("confusion").build())
    spec = get_dataset_spec("panda")
    train = DataLoader(spec.dataset(cfg["data"], "train"), batch_size=6)
    val = DataLoader(spec.dataset(cfg["data"], "val"), batch_size=6)
    trainer.fit(train, val, epochs=1)
    return trainer, val, spec


def test_trains_with_the_aux_head_and_reports_isup_only(root, tmp_path, monkeypatch):
    cfg = _cfg(root, tmp_path, aux=True)
    trainer, val, spec = _fit(cfg, tmp_path, monkeypatch)
    assert trainer.task.aux_columns == 8
    head = [p for p in trainer.model.parameters() if p.dim() == 2][-1]
    assert head.shape[0] == 14                         # 6 ISUP + 4 + 4

    out = trainer.eval_epoch(val)
    assert out["_probs"].shape == (12, 6) and out["_labels"].shape == (12, 6)
    assert 0.0 <= out["accuracy"] <= 1.0 and "qwk" in out

    # `eval` returns only the ISUP columns (so --save-predictions stores only those).
    probs, labels, loss = eval_script.evaluate(trainer.model, val, torch.device("cpu"),
                                               task=trainer.task, tta=2)
    assert probs.shape == (12, 6) and labels.shape == (12, 6) and np.isfinite(loss)
    assert torch.allclose(probs.sum(1), torch.ones(12), atol=1e-5)
    model = eval_script.build_eval_model(cfg, "resnet18", spec)
    assert model.state_dict().keys() == trainer.model.state_dict().keys()
    assert model.state_dict()[next(k for k in model.state_dict() if k.endswith("weight")
                                   and model.state_dict()[k].dim() == 2)].shape[0] == 14


def test_off_keeps_the_plain_six_class_model(root, tmp_path, monkeypatch):
    trainer, val, _ = _fit(_cfg(root, tmp_path, aux=False), tmp_path, monkeypatch)
    assert trainer.task.aux_columns == 0
    assert [p for p in trainer.model.parameters() if p.dim() == 2][-1].shape[0] == 6
    assert isinstance(trainer.criterion, torch.nn.CrossEntropyLoss)


def test_eval_script_full_path_with_aux(root, tmp_path, monkeypatch):
    """evaluate -> hard_targets -> metrics -> threshold -> per-class -> save: `evaluate`
    returns labels already cut to ISUP and every later step must accept them."""
    from src.analysis.io import save_predictions
    cfg = _cfg(root, tmp_path, aux=True)
    trainer, val, spec = _fit(cfg, tmp_path, monkeypatch)
    task = trainer.task
    probs, labels, _ = eval_script.evaluate(trainer.model, val, torch.device("cpu"), task=task)
    hard = task.hard_targets(labels)
    assert hard.shape == (12, 6)
    assert "qwk" in task.metrics(task.predict(probs), hard)
    t, _ = eval_script.threshold_search(probs, labels, task)
    per = eval_script.per_class_metrics(probs, labels, t, spec.classes, task)
    assert len(per) == 6
    target = save_predictions(tmp_path / "preds.npz", probs.numpy(), hard.numpy(), t,
                              spec.classes, task.name, True)
    assert np.load(target)["probs"].shape == (12, 6)


def test_ddp_eval_epoch_with_aux(root, tmp_path, monkeypatch):
    """DDPTrainer gathers the ISUP-only labels and re-runs `_evaluate` on them."""
    import os
    import torch.distributed as dist
    from src.training.ddp_trainer import DDPTrainer
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29497")
    dist.init_process_group(backend="gloo", rank=0, world_size=1)
    try:
        cfg = _cfg(root, tmp_path, aux=True)
        monkeypatch.chdir(tmp_path)
        trainer = TrainingSessionBuilder(cfg, torch.device("cpu"), timestamp="t",
                                         distributed=True).with_trace("off").build()
        while hasattr(trainer, "_trainer"):
            trainer = trainer._trainer
        assert isinstance(trainer, DDPTrainer)
        val = DataLoader(get_dataset_spec("panda").dataset(cfg["data"], "val"), batch_size=6)
        out = trainer.eval_epoch(val)
        assert out["_probs"].shape == (12, 6) and "qwk" in out
    finally:
        dist.destroy_process_group()
