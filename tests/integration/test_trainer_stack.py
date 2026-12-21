"""Integration tests for the Trainer + decorator stack.

These tests use a tiny synthetic dataset and a minimal model to verify
that the decorator stack assembles correctly and runs without errors.
They do NOT require a real GPU — everything runs on CPU.
"""
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ── Helpers ───────────────────────────────────────────────────────────────────

def _tiny_loader(n_samples=16, batch_size=4, n_classes=19):
    x = torch.randn(n_samples, 3, 224, 224)
    y = torch.randint(0, 2, (n_samples, n_classes)).float()
    return DataLoader(TensorDataset(x, y), batch_size=batch_size)


def _tiny_model(n_classes=19):
    return nn.Sequential(
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(3, n_classes),
    )


# ── Trainer unit ──────────────────────────────────────────────────────────────

class TestTrainer:
    def test_train_epoch_returns_expected_keys(self, tmp_path):
        from src.training.trainer import Trainer
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        trainer = Trainer(model, opt, None, torch.device("cpu"),
                          checkpoint_dir=str(tmp_path))
        loader = _tiny_loader()
        result = trainer.train_epoch(loader)
        assert "loss" in result
        assert "f1" in result
        assert "accuracy" in result
        assert result["loss"] > 0

    def test_eval_epoch_returns_preds_labels(self, tmp_path):
        from src.training.trainer import Trainer
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        trainer = Trainer(model, opt, None, torch.device("cpu"),
                          checkpoint_dir=str(tmp_path))
        loader = _tiny_loader()
        result = trainer.eval_epoch(loader)
        assert "_preds" in result
        assert "_labels" in result
        assert result["_preds"].shape[1] == 19

    def test_save_and_load_checkpoint(self, tmp_path):
        from src.training.trainer import Trainer
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        trainer = Trainer(model, opt, None, torch.device("cpu"),
                          checkpoint_dir=str(tmp_path))
        trainer.save_checkpoint(1, {"f1": 0.5, "loss": 0.3})
        ckpt_path = tmp_path / "best.pt"
        assert ckpt_path.exists()
        if not hasattr(trainer, "load_checkpoint"):
            pytest.skip("load_checkpoint not in this branch")
        ckpt = trainer.load_checkpoint(ckpt_path)
        assert ckpt["epoch"] == 1

    def test_batch_hook_fires(self, tmp_path):
        from src.training.trainer import Trainer
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        trainer = Trainer(model, opt, None, torch.device("cpu"),
                          checkpoint_dir=str(tmp_path))
        if not hasattr(trainer, "register_batch_hook"):
            pytest.skip("register_batch_hook not in this branch")
        calls = []
        # Firma actual: (epoch, batch_idx, n_batches, metrics: dict)
        trainer.register_batch_hook(
            lambda ep, bi, nb, met: calls.append((ep, bi, met))
        )
        trainer.train_epoch(_tiny_loader(batch_size=4))
        assert len(calls) == 4
        assert calls[0][0] == 1   # epoch
        assert calls[0][1] == 1   # batch_idx
        met0 = calls[0][2]
        assert isinstance(met0, dict)
        assert isinstance(met0["batch_loss"], float)
        assert met0["lr"] > 0
        assert "batch_f1" in met0 and "batch_acc" in met0

    def test_current_epoch_increments(self, tmp_path):
        from src.training.trainer import Trainer
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        trainer = Trainer(model, opt, None, torch.device("cpu"),
                          checkpoint_dir=str(tmp_path))
        if not hasattr(trainer, "_current_epoch"):
            pytest.skip("_current_epoch not in this branch")
        assert trainer._current_epoch == 0
        trainer.train_epoch(_tiny_loader())
        assert trainer._current_epoch == 1
        trainer.train_epoch(_tiny_loader())
        assert trainer._current_epoch == 2

    def test_label_smoothing(self, tmp_path):
        from src.training.trainer import Trainer
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        trainer = Trainer(model, opt, None, torch.device("cpu"),
                          checkpoint_dir=str(tmp_path),
                          label_smoothing=0.1)
        result = trainer.train_epoch(_tiny_loader())
        assert result["loss"] > 0

    def test_grad_clip(self, tmp_path):
        from src.training.trainer import Trainer
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        trainer = Trainer(model, opt, None, torch.device("cpu"),
                          checkpoint_dir=str(tmp_path), grad_clip=1.0)
        result = trainer.train_epoch(_tiny_loader())
        assert not torch.isnan(torch.tensor(result["loss"]))


# ── BatchMonitorDecorator ─────────────────────────────────────────────────────

class TestBatchMonitorDecorator:
    def test_csv_created(self, tmp_path):
        from src.training.trainer import Trainer
        from src.training.decorators.batch_monitor import BatchMonitorDecorator
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        base = Trainer(model, opt, None, torch.device("cpu"),
                       checkpoint_dir=str(tmp_path))
        monitor = BatchMonitorDecorator(base, log_every=1,
                                        output_dir=str(tmp_path), timestamp="test")
        monitor.train_epoch(_tiny_loader(batch_size=4))
        csv_path = tmp_path / "batch_metrics_test.csv"
        assert csv_path.exists()
        lines = csv_path.read_text().strip().split("\n")
        assert len(lines) >= 2  # header + at least one data row

    def test_no_loop_duplication(self, tmp_path):
        """BatchMonitorDecorator must not reimplement train_epoch (uses hooks instead)."""
        from src.training.decorators.batch_monitor import BatchMonitorDecorator
        # It must not override train_epoch: it observes batches through the
        # Trainer's batch hooks and inherits the plain delegation.
        assert "train_epoch" not in vars(BatchMonitorDecorator)

    def test_csv_row_format(self, tmp_path):
        from src.training.trainer import Trainer
        from src.training.decorators.batch_monitor import BatchMonitorDecorator
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        base = Trainer(model, opt, None, torch.device("cpu"),
                       checkpoint_dir=str(tmp_path))
        monitor = BatchMonitorDecorator(base, log_every=1,
                                        output_dir=str(tmp_path), timestamp="fmt")
        monitor.train_epoch(_tiny_loader(batch_size=4))
        csv_path = tmp_path / "batch_metrics_fmt.csv"
        lines = csv_path.read_text().strip().split("\n")
        header = lines[0].split(",")
        assert "epoch" in header
        assert "batch" in header
        assert "running_loss" in header


# ── Decorator stack integration ───────────────────────────────────────────────

class TestDecoratorStack:
    def test_tracing_decorator_wraps_trainer(self, tmp_path):
        from src.training.trainer import Trainer
        from src.training.decorators.base import TrainerDecorator
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        base = Trainer(model, opt, None, torch.device("cpu"),
                       checkpoint_dir=str(tmp_path))
        # Wrap in a basic decorator
        wrapped = TrainerDecorator(base)
        result = wrapped.train_epoch(_tiny_loader())
        assert "loss" in result

    def test_multiple_decorators_compose(self, tmp_path):
        from src.training.trainer import Trainer
        from src.training.decorators.base import TrainerDecorator
        from src.training.decorators.batch_monitor import BatchMonitorDecorator
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        base = Trainer(model, opt, None, torch.device("cpu"),
                       checkpoint_dir=str(tmp_path))
        # Stack two decorators
        layer1 = BatchMonitorDecorator(base, log_every=2,
                                       output_dir=str(tmp_path), timestamp="stack")
        layer2 = TrainerDecorator(layer1)
        result = layer2.train_epoch(_tiny_loader())
        assert "loss" in result

    def test_getattr_delegation(self, tmp_path):
        from src.training.trainer import Trainer
        from src.training.decorators.base import TrainerDecorator
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        base = Trainer(model, opt, None, torch.device("cpu"),
                       checkpoint_dir=str(tmp_path))
        wrapped = TrainerDecorator(base)
        # Attributes should delegate to the inner trainer
        assert wrapped.device == base.device
        assert wrapped.model is base.model
        assert wrapped.optimizer is base.optimizer


# ── EpochController fit loop ──────────────────────────────────────────────────

class TestEpochController:
    def test_fit_runs_n_epochs(self, tmp_path):
        from src.training.trainer import Trainer
        from src.training.decorators.base import EpochController

        epochs_seen = []

        class RecordingController(EpochController):
            def _on_epoch_end(self, epoch, epochs, train_m, val_m, best_f1, epoch_times):
                epochs_seen.append(epoch)

        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        base = Trainer(model, opt, None, torch.device("cpu"),
                       checkpoint_dir=str(tmp_path))
        ctrl = RecordingController(base, patience=None)
        ctrl.fit(_tiny_loader(), _tiny_loader(), epochs=3)
        assert epochs_seen == [1, 2, 3]

    def test_early_stopping(self, tmp_path):
        from src.training.trainer import Trainer
        from src.training.decorators.base import EpochController

        epochs_seen = []

        class RecordingController(EpochController):
            def _on_epoch_end(self, epoch, epochs, train_m, val_m, best_f1, epoch_times):
                epochs_seen.append(epoch)

        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        base = Trainer(model, opt, None, torch.device("cpu"),
                       checkpoint_dir=str(tmp_path))
        # With patience=1, if F1 doesn't improve after 1 epoch, stop
        ctrl = RecordingController(base, patience=1)
        ctrl.fit(_tiny_loader(), _tiny_loader(), epochs=10)
        # Should stop well before epoch 10
        assert len(epochs_seen) < 10

    def test_saves_checkpoint_on_best(self, tmp_path):
        from src.training.trainer import Trainer
        from src.training.decorators.base import EpochController

        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        base = Trainer(model, opt, None, torch.device("cpu"),
                       checkpoint_dir=str(tmp_path))
        ctrl = EpochController(base)
        ctrl.fit(_tiny_loader(), _tiny_loader(), epochs=2)
        checkpoints = list(tmp_path.glob("best.pt"))
        assert len(checkpoints) >= 1


def test_checkpoint_stores_the_validation_tuned_threshold(tmp_path):
    """eval.py applies this threshold to test instead of tuning on test."""
    from src.training.trainer import Trainer
    from src.training.decorators import TracingDecorator
    model = _tiny_model()
    trainer = Trainer(model, torch.optim.AdamW(model.parameters(), lr=1e-3), None,
                      torch.device("cpu"), checkpoint_dir=str(tmp_path))
    TracingDecorator(trainer).fit(_tiny_loader(), _tiny_loader(), epochs=1)
    ckpt = torch.load(tmp_path / "best.pt", weights_only=True)
    assert 0.0 < ckpt["metrics"]["optimal_threshold"] < 1.0


class _ScriptedTrainer:
    """Stub trainer whose validation metrics follow a script, epoch by epoch."""

    def __init__(self, val_script):
        self._val = iter(val_script)
        self.saved_epochs = []

    def train_epoch(self, loader):
        return {"loss": 0.1, "f1": 0.5, "accuracy": 0.5, "time": 0.0}

    def eval_epoch(self, loader):
        return {"loss": 0.1, "accuracy": 0.9, "precision": 0.5, "recall": 0.5,
                **next(self._val)}

    def stop_request(self):
        return None

    def save_checkpoint(self, epoch, metrics):
        self.saved_epochs.append(epoch)

    def save_last_checkpoint(self, epoch, metrics, extra=None):
        pass


@pytest.mark.parametrize("select_by, best_epochs", [("f1", [1, 2, 3]), ("auc", [1])])
def test_select_by_picks_the_checkpoint(tmp_path, select_by, best_epochs):
    from src.training.decorators import TracingDecorator
    # F1 keeps rising while AUC keeps falling: the two criteria disagree.
    script = [{"f1": 0.1, "auc": 0.9}, {"f1": 0.2, "auc": 0.8}, {"f1": 0.3, "auc": 0.7}]
    stub = _ScriptedTrainer(script)
    csv_path = tmp_path / "epochs.csv"
    TracingDecorator(stub, select_metric=select_by, epoch_csv=csv_path).fit(None, None, epochs=3)
    assert stub.saved_epochs == best_epochs
    import pandas as pd
    assert pd.read_csv(csv_path)["val_auc"].tolist() == [0.9, 0.8, 0.7]


def test_select_by_qwk_and_undefined_first_epoch(tmp_path):
    from src.training.decorators import TracingDecorator
    nan = float("nan")
    # Epoch 1 has an undefined QWK (NaN) but is saved anyway; it never blocks later ones.
    script = [{"f1": 0.1, "auc": 0.5, "qwk": nan}, {"f1": 0.2, "auc": 0.6, "qwk": -0.05},
              {"f1": 0.3, "auc": 0.7, "qwk": 0.4}, {"f1": 0.4, "auc": 0.8, "qwk": 0.3}]
    stub = _ScriptedTrainer(script)
    csv_path = tmp_path / "epochs.csv"
    TracingDecorator(stub, select_metric="qwk", epoch_csv=csv_path).fit(None, None, epochs=4)
    assert stub.saved_epochs == [1, 2, 3]
    import pandas as pd
    assert pd.read_csv(csv_path)["val_qwk"].tolist()[1:] == [-0.05, 0.4, 0.3]
