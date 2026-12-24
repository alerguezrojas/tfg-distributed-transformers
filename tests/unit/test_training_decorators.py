"""EMADecorator, BudgetDecorator and the ``retry`` function decorator."""
import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.training import fn_decorators
from src.training.base_trainer import BaseTrainer
from src.training.config_validator import ConfigError, validate_config
from src.training.decorators import BudgetDecorator, EMADecorator, TracingDecorator
from src.training.decorators.base import EpochController
from src.training.events import TrainingListener
from src.training.fn_decorators import retry
from src.training.losses import ema_budget_log_fields
from src.training.trainer import Trainer

N_CLASSES = 4


def _loader(n=32):
    g = torch.Generator().manual_seed(1)
    return DataLoader(TensorDataset(torch.randn(n, 3, 4, 4, generator=g),
                                    (torch.rand(n, N_CLASSES, generator=g) > 0.5).float()),
                      batch_size=8)


def _trainer(path, **kw):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 6, 3), nn.BatchNorm2d(6), nn.Flatten(),
                          nn.Linear(24, N_CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)
    return Trainer(model, opt, None, torch.device("cpu"), checkpoint_dir=str(path), **kw)


def _state(trainer):
    return copy.deepcopy(trainer.model.state_dict())


def _equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ── EMA ───────────────────────────────────────────────────────────────────────

def test_ema_does_not_change_the_training(tmp_path):
    plain, ema = _trainer(tmp_path / "a"), EMADecorator(_trainer(tmp_path / "b"), decay=0.9)
    for _ in range(3):
        a, b = plain.train_epoch(_loader()), ema.train_epoch(_loader())
        assert a["loss"] == pytest.approx(b["loss"], rel=0, abs=0)
        assert _equal(_state(plain), _state(ema))      # same weights bit by bit after training
        plain.eval_epoch(_loader()), ema.eval_epoch(_loader())
        assert not _equal(_state(plain), _state(ema))  # …but the evaluated ones are the average


def test_ema_is_the_average_of_the_weights_after_each_step(tmp_path):
    tr = _trainer(tmp_path)
    ema = EMADecorator(tr, decay=0.5)
    expected, seen = tr.model[3].weight.detach().clone(), []
    tr.optimizer.register_step_post_hook(lambda *_: seen.append(tr.model[3].weight.detach().clone()))
    ema.train_epoch(_loader())
    for n, w in enumerate(seen, 1):
        d = min(0.5, (1 + n) / (10 + n))
        expected = d * expected + (1 - d) * w
    ema.eval_epoch(_loader())
    assert len(seen) == ema.ema_updates == 4
    assert torch.allclose(tr.model[3].weight, expected, atol=1e-6)


def test_ema_updates_once_per_optimizer_step_with_accumulation(tmp_path):
    ema = EMADecorator(_trainer(tmp_path, grad_accum_steps=2))
    ema.train_epoch(_loader())
    assert ema.ema_updates == 2


def test_ema_best_checkpoint_holds_the_evaluated_weights(tmp_path):
    ema = EMADecorator(_trainer(tmp_path), decay=0.9)
    ema.train_epoch(_loader())
    trained = _state(ema)
    ema.eval_epoch(_loader())
    evaluated = _state(ema)
    ema.save_checkpoint(1, {"f1": 0.1})
    ema.save_last_checkpoint(1, {"f1": 0.1}, {"best_metric": 0.1, "epochs_no_improve": 0})
    best = torch.load(tmp_path / "best.pt", weights_only=True)
    last = torch.load(tmp_path / "last.pt", weights_only=True)
    assert _equal(best["model_state_dict"], evaluated) and "train_model_state_dict" not in best
    assert _equal(last["model_state_dict"], evaluated)
    assert _equal(last["train_model_state_dict"], trained) and last["best_metric"] == 0.1


def test_ema_resume_matches_the_uninterrupted_run(tmp_path):
    first = EMADecorator(_trainer(tmp_path), decay=0.9)
    first.train_epoch(_loader())
    first.eval_epoch(_loader())
    first.save_last_checkpoint(1, {})
    second = EMADecorator(_trainer(tmp_path / "other"), decay=0.9)
    TracingDecorator(second).load_checkpoint(tmp_path / "last.pt")    # as the launcher: from the top
    for tr in (first, second):
        tr.train_epoch(_loader())
    assert second.ema_updates == first.ema_updates and _equal(_state(first), _state(second))
    a, b = first.eval_epoch(_loader()), second.eval_epoch(_loader())
    assert _equal(_state(first), _state(second)) and a["loss"] == pytest.approx(b["loss"], abs=0)


def test_an_ema_checkpoint_resumes_without_ema_from_the_training_weights(tmp_path):
    ema = EMADecorator(_trainer(tmp_path), decay=0.9)
    ema.train_epoch(_loader())
    trained = _state(ema)
    ema.eval_epoch(_loader())
    ema.save_last_checkpoint(1, {})
    plain = _trainer(tmp_path / "other")
    plain.load_checkpoint(tmp_path / "last.pt")
    assert _equal(_state(plain), trained)


def test_ema_starts_from_a_checkpoint_without_ema(tmp_path, capsys):
    plain = _trainer(tmp_path)
    plain.train_epoch(_loader())
    plain.save_last_checkpoint(1, {})
    ema = EMADecorator(_trainer(tmp_path / "other"), decay=0.9)
    ema.load_checkpoint(tmp_path / "last.pt")
    assert "la media empieza de nuevo" in capsys.readouterr().out
    ema.eval_epoch(_loader())
    assert ema.ema_updates == 0 and _equal(_state(ema), _state(plain))


@pytest.mark.parametrize("decay", [0.0, 1.0, -1])
def test_ema_rejects_a_bad_decay(tmp_path, decay):
    with pytest.raises(ValueError, match="decay"):
        EMADecorator(_trainer(tmp_path), decay=decay)


# ── Budget ────────────────────────────────────────────────────────────────────

class _Timed(BaseTrainer):
    """Each epoch takes the scripted hours (and spends that many Wh times 100)."""

    def __init__(self, hours):
        self.hours, self.now, self.epoch, self.saved = hours, 0.0, 0, []

    def clock(self):
        return self.now * 3600

    def energy(self):
        return self.now * 100

    def train_epoch(self, loader):
        self.now += self.hours[self.epoch]
        self.epoch += 1
        return {"loss": 1.0, "f1": 0.1, "time": 0.0}

    def eval_epoch(self, loader):
        return {"loss": 0.5, "f1": self.epoch / 100}

    def save_checkpoint(self, epoch, metrics):
        self.saved.append(epoch)

    def fit(self, *a):
        raise NotImplementedError


class _Stops(TrainingListener):
    def __init__(self):
        self.stops, self.ends = [], []

    def on_early_stop(self, epoch, best, reason=None):
        self.stops.append((epoch, reason))

    def on_fit_end(self, best, epochs_run, early_stopped):
        self.ends.append((epochs_run, early_stopped))


def _run(hours, epochs=None, controller=EpochController, **limits):
    base, seen = _Timed(hours), _Stops()
    ctrl = controller(BudgetDecorator(base, energy=base.energy, clock=base.clock, **limits))
    ctrl.add_listener(seen)
    ctrl.fit(None, None, epochs or len(hours))
    return base, seen


def test_budget_stops_before_the_epoch_that_does_not_fit():
    base, seen = _run([1.0] * 10, max_hours=3.5)
    assert base.epoch == 3 and base.saved == [1, 2, 3]
    assert seen.stops == [(3, "time_budget")] and seen.ends == [(3, True)]


def test_budget_reckons_with_the_longest_epoch():
    base, _ = _run([2.0, 1.0, 1.0, 1.0, 1.0], max_hours=5.5)
    assert base.epoch == 3          # 4 h spent + 2 h of the longest > 5.5, although 1 h would fit


def test_energy_budget():
    base, seen = _run([1.0] * 10, max_energy_wh=250)
    assert base.epoch == 2 and seen.stops == [(2, "energy_budget")]


def test_a_budget_that_is_enough_changes_nothing():
    base, seen = _run([1.0] * 3, max_hours=100, max_energy_wh=1e6)
    assert base.epoch == 3 and not seen.stops and seen.ends == [(3, False)]


def test_the_last_epoch_is_not_an_early_stop():
    _, seen = _run([1.0] * 3, max_hours=3)
    assert seen.ends == [(3, False)] and not seen.stops


def test_budget_line_is_read_as_an_early_stop_by_the_web(tmp_path, capsys):
    _run([1.0] * 10, controller=TracingDecorator, max_hours=3.5)
    out = capsys.readouterr().out
    assert "[Early stopping] Presupuesto de tiempo de 3.5 h: van 3.00 h" in out
    from src.runs.run_meta import read_log_markers
    log = tmp_path / "train_01012026_000000.log"
    log.write_text(out, encoding="utf-8")
    assert read_log_markers(log) == (10, 3)
    from src.runs.run_meta import resolve_meta
    meta = resolve_meta(manifest=None, run_start=None, log_path=log, dataset="panda")
    assert meta.budget_stop and meta.log_finished       # it ended well, but not its training


@pytest.mark.parametrize("reason,said", [("time_budget", "stopped by its budget at epoch 1"),
                                         (None, "early stopped at epoch 1")])
def test_verdict_tells_the_budget_from_the_patience(reason, said):
    from src.analysis.verdict import verdict
    from src.runs.events_reader import RunState
    from src.runs.verdict_adapters import snapshot_from_state
    state = RunState()
    for ev in ({"type": "run_start", "epochs": 5}, {"type": "epoch_end", "epoch": 1, "val": {"f1": 0.5}},
               {"type": "early_stop", "epoch": 1, **({"reason": reason} if reason else {})},
               {"type": "run_end", "status": "early_stopped", "total_time_s": 60.0}):
        state.apply({"v": 1, "time": 1.0, **ev})
    assert said in verdict(snapshot_from_state(state), 2.0).headline


def test_energy_budget_needs_a_counter():
    with pytest.raises(ValueError, match="energy counter"):
        BudgetDecorator(_Timed([1.0]), max_energy_wh=10)


def test_gpu_energy_counter_adds_the_cards(monkeypatch):
    import sys
    from src.training.decorators import budget
    reads = {"a": 3.6e6, "b": 7.2e6}                    # mJ since the driver was loaded
    monkeypatch.setitem(sys.modules, "pynvml", SimpleNamespace(
        nvmlDeviceGetTotalEnergyConsumption=lambda h: reads[h]))
    monkeypatch.setattr(budget, "nvml_handles", lambda idx: ["a", "b"])
    counter = budget.GpuEnergyCounter([0, 1])
    reads["a"] += 3.6e6
    reads["b"] += 7.2e6
    assert counter() == pytest.approx(3.0)              # 1 Wh + 2 Wh


# ── Config ────────────────────────────────────────────────────────────────────

def _cfg(**train):
    return {"data": {"name": "medmnist_derma", "root": "x"},
            "model": {"name": "vit_tiny_patch16_224"},
            "training": {"epochs": 1, "batch_size": 2, "lr": 0.001, **train}}


@pytest.mark.parametrize("train,match", [
    ({"ema_decay": 1.0}, "ema_decay"), ({"ema_decay": "0,9"}, "ema_decay"),
    ({"ema_decay": True}, "ema_decay"), ({"max_hours": 0}, "max_hours"),
    ({"max_energy_wh": -3}, "max_energy_wh"), ({"max_hours": float("nan")}, "max_hours")])
def test_validator_rejects(train, match):
    with pytest.raises(ConfigError, match=match):
        validate_config(_cfg(**train))


def test_validator_accepts_and_rejects_fsdp():
    on = _cfg(ema_decay=0.999, max_hours=8.5, max_energy_wh=None)
    validate_config(on, strategy="ddp")
    with pytest.raises(ConfigError, match="fsdp"):
        validate_config(on, strategy="fsdp")


def test_config_line_only_says_what_is_on():
    assert ema_budget_log_fields({"ema_decay": None}) == ""
    assert ema_budget_log_fields({"ema_decay": 0.999, "max_hours": 8.5}) == " | ema=0.999 | max_h=8.5"


# ── retry ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def waits(monkeypatch):
    seen = []
    monkeypatch.setattr(fn_decorators.time, "sleep", seen.append)
    return seen


def test_retry_recovers_and_waits_longer_each_time(waits):
    calls = []

    @retry(OSError, attempts=3, wait_s=1, backoff=3)
    def flaky(x):
        calls.append(x)
        if len(calls) < 3:
            raise OSError("network")
        return x * 2

    assert flaky(4) == 8 and calls == [4, 4, 4] and waits == [1, 3]


def test_retry_gives_up_with_the_last_error_and_ignores_others(waits):
    @retry(OSError, attempts=2)
    def always():
        raise OSError("down")

    @retry(OSError)
    def other():
        raise ValueError("bug")

    with pytest.raises(OSError, match="down"):
        always()
    assert len(waits) == 1
    with pytest.raises(ValueError):
        other()
    assert len(waits) == 1
