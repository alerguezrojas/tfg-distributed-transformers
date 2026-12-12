"""Memoria máxima de GPU por época (``StepTimer.epoch_stats``): formato y ausencia sin CUDA."""
import pytest
import torch

from src.training.events import public_metrics
from src.training.throughput import StepTimer, peak_memory_stats

MB = 1024 ** 2


def test_sin_dispositivos_no_hay_campos():
    assert peak_memory_stats([]) == {}


def test_un_dispositivo_da_maximo_en_mb_sin_lista():
    out = peak_memory_stats(["cuda:0"], max_allocated=lambda d: 100 * MB,
                            max_reserved=lambda d: 150 * MB)
    assert out == {"gpu_peak_alloc_mb": 100.0, "gpu_peak_reserved_mb": 150.0}


def test_dos_dispositivos_maximo_y_lista_por_dispositivo():
    alloc = {"cuda:0": 100 * MB, "cuda:1": 300 * MB}
    out = peak_memory_stats(["cuda:0", "cuda:1"], max_allocated=alloc.get,
                            max_reserved=lambda d: alloc[d] * 2)
    assert out["gpu_peak_alloc_mb"] == 300.0
    assert out["gpu_peak_alloc_mb_per_device"] == [100.0, 300.0]
    assert out["gpu_peak_reserved_mb"] == 600.0
    assert out["gpu_peak_reserved_mb_per_device"] == [200.0, 600.0]


def test_cpu_no_anade_campos_a_epoch_stats():
    timer = StepTimer([torch.device("cpu")])
    timer.start()
    timer.batch_ready()
    timer.step_done(4)
    assert set(timer.epoch_stats()) == {"samples_per_s", "data_wait_frac"}


def test_cuda_simulado_resetea_al_empezar_y_lee_al_acabar(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats",
                        lambda d: calls.append(("reset", d.index)))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 64 * MB)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d: 96 * MB)
    timer = StepTimer([torch.device("cuda:0"), torch.device("cuda:0")])   # repetido: se deduplica
    timer.start()
    stats = timer.epoch_stats()
    assert calls == [("reset", 0)]
    assert stats["gpu_peak_alloc_mb"] == pytest.approx(64.0)
    assert stats["gpu_peak_reserved_mb"] == pytest.approx(96.0)
    assert "gpu_peak_alloc_mb_per_device" not in stats
    assert public_metrics(stats)["gpu_peak_alloc_mb"] == 64.0
