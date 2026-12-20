"""StepTimer con un reloj simulado: reparto exacto entre espera de datos y paso."""
from types import SimpleNamespace

import pytest

from src.training import throughput
from src.training.throughput import StepTimer


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(throughput, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    return now


def _iteration(timer, clock, wait, step, hooks, n=8):
    clock[0] += wait
    timer.batch_ready()
    clock[0] += step
    out = timer.step_done(n)
    clock[0] += hooks
    timer.iteration_end()
    return out


def test_a_batch_splits_wait_and_step(clock):
    t = StepTimer()
    t.start()
    out = _iteration(t, clock, wait=0.25, step=0.75, hooks=0.0)
    assert out["data_time_s"] == pytest.approx(0.25)
    assert out["step_time_s"] == pytest.approx(0.75)
    assert out["samples_per_s"] == pytest.approx(8.0)          # 8 muestras en 1 s


def test_hooks_between_iterations_are_not_data_wait(clock):
    t = StepTimer()
    t.start()
    _iteration(t, clock, 0.1, 0.4, hooks=10.0)                 # un hook muy lento
    out = _iteration(t, clock, 0.1, 0.4, hooks=0.0)
    assert out["data_time_s"] == pytest.approx(0.1)


def test_epoch_stats_aggregate_all_batches(clock):
    t = StepTimer()
    t.start()
    _iteration(t, clock, 1.0, 3.0, 0.0, n=10)
    _iteration(t, clock, 1.0, 3.0, 0.0, n=6)
    stats = t.epoch_stats()
    assert stats["data_wait_frac"] == pytest.approx(0.25)
    assert stats["samples_per_s"] == pytest.approx(16 / 8.0)


def test_first_wait_counts_from_start(clock):
    t = StepTimer()
    clock[0] += 50.0                                           # tiempo antes de empezar: no cuenta
    t.start()
    out = _iteration(t, clock, 0.5, 0.5, 0.0)
    assert out["data_time_s"] == pytest.approx(0.5)


def test_empty_epoch_has_defined_stats(clock):
    assert StepTimer().epoch_stats() == {"samples_per_s": 0.0, "data_wait_frac": 0.0}


def test_zero_time_batch_does_not_divide_by_zero(clock):
    t = StepTimer()
    t.start()
    out = _iteration(t, clock, 0.0, 0.0, 0.0)
    assert out["samples_per_s"] == 0.0


# ── Fases del paso (reloj simulado) ───────────────────────────────────────────

PHASE_KEYS = {"prep_time_s", "fwd_time_s", "bwd_time_s", "opt_time_s", "other_time_s"}


def _phased(timer, clock, durations, tail=0.0, mark=("prep", "fwd", "bwd", "opt")):
    timer.batch_ready()
    for name in mark:
        clock[0] += durations[name]
        timer.mark(name)
    clock[0] += tail
    return timer.step_done(8)


def test_phases_add_up_to_the_step(clock):
    t = StepTimer(phases=True)
    t.start()
    clock[0] += 0.1
    d = {"prep": 0.05, "fwd": 0.2, "bwd": 0.4, "opt": 0.1}
    out = _phased(t, clock, d, tail=0.15)
    assert out["prep_time_s"] == pytest.approx(0.05) and out["fwd_time_s"] == pytest.approx(0.2)
    assert out["bwd_time_s"] == pytest.approx(0.4) and out["opt_time_s"] == pytest.approx(0.1)
    assert out["other_time_s"] == pytest.approx(0.15)
    total = sum(out[k] for k in PHASE_KEYS)
    assert total == pytest.approx(out["step_time_s"]) and out["step_time_s"] == pytest.approx(0.9)


def test_opt_is_zero_in_a_micro_batch_that_does_not_close_the_group(clock):
    t = StepTimer(phases=True)
    t.start()
    out = _phased(t, clock, {"prep": 0.1, "fwd": 0.2, "bwd": 0.3}, tail=0.1,
                  mark=("prep", "fwd", "bwd"))
    assert out["opt_time_s"] == 0.0
    assert out["other_time_s"] == pytest.approx(0.1)


def test_other_is_never_negative(clock):
    t = StepTimer(phases=True)
    t.start()
    t.batch_ready()
    clock[0] += 0.5
    t.mark("prep")
    t._ready += 0.6                       # el paso resulta más corto que sus fases
    out = t.step_done(8)
    assert out["other_time_s"] == 0.0


def test_without_phases_nothing_is_measured(clock):
    t = StepTimer()
    t.start()
    out = _phased(t, clock, {"prep": 0.1, "fwd": 0.1, "bwd": 0.1, "opt": 0.1})
    assert not PHASE_KEYS & set(out) and t._marks == []


def test_phases_are_recomputed_on_every_batch(clock):
    t = StepTimer(phases=True)
    t.start()
    _phased(t, clock, {"prep": 1.0, "fwd": 1.0, "bwd": 1.0, "opt": 1.0})
    out = _phased(t, clock, {"prep": 0.1, "fwd": 0.1, "bwd": 0.1, "opt": 0.1})
    assert out["prep_time_s"] == pytest.approx(0.1) and out["other_time_s"] == pytest.approx(0.0)


def test_several_cuda_devices_disable_the_phases(clock, monkeypatch):
    monkeypatch.setattr(throughput, "_cuda_devices", lambda devices: ["cuda:0", "cuda:1"])
    t = StepTimer(["cuda:0", "cuda:1"], phases=True)
    out = _phased(t, clock, {"prep": 0.1, "fwd": 0.1, "bwd": 0.1, "opt": 0.1})
    assert not PHASE_KEYS & set(out) and t._marks == []
