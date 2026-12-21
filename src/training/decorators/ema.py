"""EMADecorator — trains as usual, but evaluates and saves an average of the weights.

The exponential moving average (EMA) smooths the noise of the last steps: the averaged weights
usually validate a little better and more steadily than the ones of any single step. The training
itself does not change (same losses, same gradients, same steps): only what is evaluated and saved.
"""
import torch
from torch.utils.data import DataLoader

from src.training.base_trainer import BaseTrainer
from src.training.checkpoints import unwrap_model
from src.training.decorators.base import TrainerDecorator

# Extra keys of last.pt in a run with EMA: `model_state_dict` always holds the evaluated weights,
# so the ones that training needs to go on travel apart (read by Trainer.load_checkpoint).
TRAIN_WEIGHTS_KEY = "train_model_state_dict"
UPDATES_KEY = "ema_updates"


class EMADecorator(TrainerDecorator):
    """Keeps ``average = d * average + (1 - d) * weights`` after every optimizer step.

    The average lives in a second copy of the trainable weights (and of the floating-point
    buffers, e.g. BatchNorm statistics) on the same device. From ``eval_epoch`` until the next
    ``train_epoch`` the model *holds* the average: metrics, checkpoints and the monitors that look
    at the model at the end of the epoch all see the same weights. ``train_epoch`` puts the
    training weights back, bit by bit.

    ``d`` grows with the number of updates, ``min(decay, (1 + n) / (10 + n))``, so that short runs
    are not dominated by the initial weights. The update hangs from the optimizer's step hook, so
    gradient accumulation and the steps that AMP skips are respected. In DDP every rank applies it:
    the weights are identical, so the averages are too.
    """

    def __init__(self, trainer: BaseTrainer, decay: float = 0.999):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"the EMA decay must be between 0 and 1 (both excluded), got {decay!r}")
        super().__init__(trainer)
        self.ema_decay = float(decay)
        self.ema_updates = 0
        self._holds_average = False
        model = trainer.model
        self._live = [p for p in model.parameters() if p.requires_grad]
        self._live += [b for b in model.buffers() if b.is_floating_point()]
        # The other set of weights: the average while training, the training weights while the
        # model holds the average.
        self._other = [t.detach().clone() for t in self._live]
        trainer.optimizer.register_step_post_hook(self._after_step)

    @torch.no_grad()
    def _after_step(self, *_):
        self.ema_updates += 1
        n = self.ema_updates
        decay = min(self.ema_decay, (1 + n) / (10 + n))
        torch._foreach_lerp_(self._other, [t.detach() for t in self._live], 1.0 - decay)

    @torch.no_grad()
    def _hold_average(self, on: bool) -> None:
        """Put the average (``on``) or the training weights in the model, by swapping both sets."""
        if on == self._holds_average:
            return
        for live, other in zip(self._live, self._other):
            kept = live.detach().clone()
            live.copy_(other)
            other.copy_(kept)
        self._holds_average = on

    def train_epoch(self, loader: DataLoader) -> dict:
        self._hold_average(False)
        return self._trainer.train_epoch(loader)

    def eval_epoch(self, loader: DataLoader) -> dict:
        self._hold_average(True)
        return self._trainer.eval_epoch(loader)

    def save_checkpoint(self, epoch: int, metrics: dict):
        self._hold_average(True)
        return self._trainer.save_checkpoint(epoch, metrics)

    def _state_tensors(self) -> dict[str, torch.Tensor]:
        """The model's live tensors by checkpoint key (tied weights appear under each name)."""
        return unwrap_model(self._trainer.model).state_dict(keep_vars=True)

    def save_last_checkpoint(self, epoch: int, metrics: dict, extra: dict | None = None):
        self._hold_average(True)
        training = {id(live): other for live, other in zip(self._live, self._other)}
        weights = {k: training.get(id(t), t).detach() for k, t in self._state_tensors().items()}
        return self._trainer.save_last_checkpoint(
            epoch, metrics, {**(extra or {}), TRAIN_WEIGHTS_KEY: weights,
                             UPDATES_KEY: self.ema_updates})

    @torch.no_grad()
    def load_checkpoint(self, path) -> dict:
        """Resume both sets of weights. A checkpoint without the training weights (``best.pt``, or
        a run without EMA) starts a new average from the weights it brings."""
        self._hold_average(False)
        ckpt = self._trainer.load_checkpoint(path)      # leaves the training weights in the model
        for live, other in zip(self._live, self._other):
            other.copy_(live)
        self.ema_updates = 0
        if TRAIN_WEIGHTS_KEY in ckpt:
            average = {id(live): other for live, other in zip(self._live, self._other)}
            for key, live in self._state_tensors().items():
                if id(live) in average:
                    average[id(live)].copy_(ckpt["model_state_dict"][key])
            self.ema_updates = int(ckpt.get(UPDATES_KEY, 0))
        elif getattr(self, "rank", 0) == 0:
            print("[EMA] El checkpoint no trae los pesos de entrenamiento aparte (solo last.pt de un "
                  "run con EMA los lleva): se sigue desde sus pesos y la media empieza de nuevo")
        return ckpt
