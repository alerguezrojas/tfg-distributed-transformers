"""BudgetDecorator — ends the run cleanly before it exceeds a time or energy budget.

Meant for sessions with a limit (Kaggle's hours, a Slurm ``--time``) and for experiments with a
fixed energy budget: the run stops between epochs, with its checkpoint, metrics and log complete,
instead of being killed halfway. ``--resume`` continues it later.
"""
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from src.training.base_trainer import BaseTrainer, StopRequest
from src.training.decorators.base import TrainerDecorator
from src.training.fn_decorators import nvml_handles


class GpuEnergyCounter:
    """Energy (Wh) drawn by the given GPUs since the object was created, from the counter that the
    GPU itself keeps (NVML, Volta or newer). It is the whole card's: other processes count too."""

    def __init__(self, device_indices):
        self._handles = nvml_handles(device_indices)
        self._start = self._read()

    def _read(self) -> float:
        import pynvml
        return sum(pynvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self._handles) / 3.6e6

    def __call__(self) -> float:
        return self._read() - self._start


class BudgetDecorator(TrainerDecorator):
    """Asks the controller to stop when the next epoch would not fit in the budget.

    After each epoch it adds what has been spent and what the most expensive epoch so far cost; if
    the sum exceeds the limit, there is no next epoch. The time counts from the construction of the
    decorator (just before training) and the cost of an epoch includes validation, checkpoints and
    monitors. The first epoch always runs: there is nothing to estimate it with.

    ``energy`` is a callable that returns the Wh spent by this process's GPUs so far. In
    distributed runs the energies of all ranks are added and rank 0 decides for everyone.
    """

    def __init__(self, trainer: BaseTrainer, max_hours: float | None = None,
                 max_energy_wh: float | None = None, energy=None, clock=time.monotonic):
        super().__init__(trainer)
        if max_energy_wh is not None and energy is None:
            raise ValueError("max_energy_wh needs an energy counter")
        self._limits = {"time": max_hours, "energy": max_energy_wh}
        self._energy = energy
        self._clock = clock
        self._start = clock()
        self._mark: tuple[float, float] | None = None   # spent when the current epoch began
        self._worst = {"time": 0.0, "energy": 0.0}      # most expensive epoch so far

    def _spent(self) -> tuple[float, float]:
        """Hours and Wh spent by this process since the start."""
        return ((self._clock() - self._start) / 3600.0,
                self._energy() if self._limits["energy"] is not None else 0.0)

    def _sum_ranks(self, *values: float) -> list[float]:
        if not (dist.is_available() and dist.is_initialized()):
            return list(values)
        total = torch.tensor(values, device=self._trainer.device, dtype=torch.float32)
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        return total.tolist()

    def train_epoch(self, loader: DataLoader) -> dict:
        # No collectives here: with --trace deep (batch-table) rank 0 trains in its own loop and
        # never comes through, while the other ranks do. They belong in stop_request.
        if self._mark is None:
            self._mark = self._spent()
        return self._trainer.train_epoch(loader)

    def stop_request(self) -> StopRequest | None:
        inner = self._trainer.stop_request()
        hours, wh = now = self._spent()
        mark_hours, mark_wh = self._mark or (0.0, 0.0)
        self._mark = now
        epoch_wh = wh - mark_wh
        if self._limits["energy"] is not None:
            wh, epoch_wh = self._sum_ranks(wh, epoch_wh)
        spent = {"time": hours, "energy": wh}
        for key, cost in (("time", hours - mark_hours), ("energy", epoch_wh)):
            self._worst[key] = max(self._worst[key], cost)
        request = [inner or self._exceeded(spent)]
        if dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(request, src=0)
        return request[0]

    def _exceeded(self, spent: dict[str, float]) -> StopRequest | None:
        for key, what, unit in (("time", "tiempo", "h"), ("energy", "energía", "Wh")):
            limit = self._limits[key]
            if limit is not None and spent[key] + self._worst[key] > limit:
                return StopRequest(f"{key}_budget", (
                    f"Presupuesto de {what} de {limit:g} {unit}: van {spent[key]:.2f} {unit} y "
                    f"otra época puede necesitar {self._worst[key]:.2f} {unit}"))
        return None
