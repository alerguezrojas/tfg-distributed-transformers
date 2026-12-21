from abc import ABC, abstractmethod
from typing import NamedTuple

from torch.utils.data import DataLoader


class StopRequest(NamedTuple):
    """Why a layer of the stack asks to end the run after the current epoch."""
    reason: str          # stable code for the event stream: "time_budget" | "energy_budget"
    text: str            # the explanation that goes to the log


class BaseTrainer(ABC):
    """Abstract interface for all trainers.

    Defines the contract that every trainer must fulfill,
    regardless of whether it runs on a single GPU, multiple GPUs,
    or is wrapped by a decorator.
    """

    @abstractmethod
    def train_epoch(self, loader: DataLoader) -> dict:
        """Run one training epoch and return a dict with metrics."""

    @abstractmethod
    def eval_epoch(self, loader: DataLoader) -> dict:
        """Run one evaluation epoch and return a dict with metrics."""

    @abstractmethod
    def save_checkpoint(self, epoch: int, metrics: dict):
        """Save a model checkpoint."""

    def save_last_checkpoint(self, epoch: int, metrics: dict, extra: dict | None = None):
        """Save the end-of-epoch checkpoint used to resume (no-op unless overridden)."""

    def stop_request(self) -> StopRequest | None:
        """Asked by the loop after each epoch but the last: a reason to stop, or ``None``.
        In distributed runs every rank must return the same."""
        return None

    @abstractmethod
    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int):
        """Full training loop for N epochs."""
