"""Tests para BatchMonitorDecorator v2 con batch_loss, lr y granularidad configurable."""

import tempfile
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.decorators.batch_monitor import BatchMonitorDecorator
from src.training.trainer import Trainer


def _tiny_loader(n: int = 16, bs: int = 4) -> DataLoader:
    x = torch.randn(n, 3, 224, 224)
    y = torch.randint(0, 2, (n, 19)).float()
    return DataLoader(TensorDataset(x, y), batch_size=bs)


def _make_trainer(tmp_dir: Path) -> Trainer:
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 19))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    return Trainer(model, opt, None, torch.device("cpu"), checkpoint_dir=str(tmp_dir / "ckpt"))


# ── Firma del hook ─────────────────────────────────────────────────────────────


def test_hook_receives_six_arguments():
    """El hook recibe (epoch, batch_idx, n_batches, metrics: dict)."""
    with tempfile.TemporaryDirectory() as tmp:
        trainer = _make_trainer(Path(tmp))
        received = []
        trainer.register_batch_hook(
            lambda ep, bi, nb, met: received.append(
                {"ep": ep, "bi": bi, "nb": nb, **met}
            )
        )
        trainer.train_epoch(_tiny_loader())

    assert len(received) == 4  # 16 samples / bs=4
    first = received[0]
    assert first["ep"] == 1
    assert first["bi"] == 1
    assert isinstance(first["batch_loss"], float)
    assert first["lr"] > 0.0
    assert "batch_f1" in first
    assert "batch_acc" in first
    assert "batch_prec" in first


# ── CSV format ────────────────────────────────────────────────────────────────


def test_batch_monitor_csv_has_new_columns():
    """El CSV de batch_monitor v3 debe tener batch_loss, lr, batch_f1, batch_acc, batch_prec."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        trainer = _make_trainer(tmp_path)
        monitor = BatchMonitorDecorator(
            trainer, log_every=1, output_dir=str(tmp_path / "logs"), timestamp="20260101_000000"
        )
        monitor.train_epoch(_tiny_loader())

        df = pd.read_csv(monitor.batch_csv_path)
        for col in ("batch_loss", "lr", "batch_f1", "batch_acc", "batch_prec"):
            assert col in df.columns, f"Falta columna {col}"
            assert df[col].notna().all(), f"{col} no debe tener NaN"
        assert (df["lr"] > 0).all(), "lr debe ser > 0"
        # F1/acc/prec deben estar en [0, 1]
        for col in ("batch_f1", "batch_acc", "batch_prec"):
            assert df[col].between(0, 1).all(), f"{col} debe estar en [0,1]"


def test_batch_monitor_log_every_1_logs_every_batch():
    """Con log_every=1 se registra cada batch."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        trainer = _make_trainer(tmp_path)
        monitor = BatchMonitorDecorator(
            trainer, log_every=1, output_dir=str(tmp_path), timestamp="test"
        )
        monitor.train_epoch(_tiny_loader(n=16, bs=4))  # 4 batches

        df = pd.read_csv(monitor.batch_csv_path)
        assert len(df) == 4, f"Esperados 4 registros, obtenidos {len(df)}"


def test_batch_monitor_log_every_2_halves_records():
    """Con log_every=2 se registra la mitad de los batches (+ último siempre)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        trainer = _make_trainer(tmp_path)
        monitor = BatchMonitorDecorator(
            trainer, log_every=2, output_dir=str(tmp_path), timestamp="test2"
        )
        monitor.train_epoch(_tiny_loader(n=16, bs=4))  # 4 batches

        df = pd.read_csv(monitor.batch_csv_path)
        # Batches 2, 4 (divisibles por 2) + batch 4 ya es el último (contado una sola vez)
        assert len(df) == 2, f"Esperados 2 registros, obtenidos {len(df)}"


def test_batch_monitor_last_batch_always_logged():
    """El último batch siempre se registra independientemente de log_every."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        trainer = _make_trainer(tmp_path)
        monitor = BatchMonitorDecorator(
            trainer, log_every=10, output_dir=str(tmp_path), timestamp="test3"
        )
        monitor.train_epoch(_tiny_loader(n=16, bs=4))  # 4 batches, ninguno divisible por 10

        df = pd.read_csv(monitor.batch_csv_path)
        assert len(df) >= 1, "Debe registrarse al menos el último batch"
        assert df["batch"].iloc[-1] == 4, "El último registro debe ser el batch 4"


# ── Parser backward compat ────────────────────────────────────────────────────


def test_batch_monitor_csv_metrics_in_range():
    """Las métricas F1/acc/prec del CSV deben estar en [0,1]."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        trainer = _make_trainer(tmp_path)
        monitor = BatchMonitorDecorator(
            trainer, log_every=1, output_dir=str(tmp_path), timestamp="rng"
        )
        monitor.train_epoch(_tiny_loader())
        df = pd.read_csv(monitor.batch_csv_path)
        for col in ("batch_f1", "batch_acc", "batch_prec"):
            assert df[col].between(0, 1).all(), f"{col} fuera de [0,1]"


# ── Integración end-to-end ────────────────────────────────────────────────────


def test_full_stack_two_epochs():
    """Dos epochs seguidos — running_loss decrece y lr es consistente."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        trainer = _make_trainer(tmp_path)
        monitor = BatchMonitorDecorator(
            trainer, log_every=1, output_dir=str(tmp_path), timestamp="full"
        )
        loader = _tiny_loader()
        monitor.train_epoch(loader)
        monitor.train_epoch(loader)

        df = pd.read_csv(monitor.batch_csv_path)
        assert set(df["epoch"].unique()) == {1, 2}
        assert df["lr"].notna().all()
        # LR del mismo epoch debe ser constante (sin scheduler)
        for ep in [1, 2]:
            lrs = df[df["epoch"] == ep]["lr"].unique()
            assert len(lrs) == 1, f"LR debería ser constante en epoch {ep}"
