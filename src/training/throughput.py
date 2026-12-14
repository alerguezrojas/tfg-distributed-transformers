"""Per-batch throughput — how long a training loop waits for data vs. computes.

:class:`StepTimer` splits the wall-clock time of each training iteration in two:

* ``data_time_s`` — waiting for the DataLoader: from the end of the previous
  iteration until the next batch is in hand.
* ``step_time_s`` — the rest of the step (transfer, forward, backward, optimizer and
  the metric reads that sync the GPU).

It only calls ``time.perf_counter()`` and never synchronises CUDA: the loops already
read ``loss.item()``/``.cpu()`` inside the step, so the host clock is the real time.
Batch hooks (event stream, CSV) run after ``step_done`` and are excluded from both
figures. Every loop that owns a training epoch (``Trainer``, the heterogeneous
trainer and the deep-tracing loop) uses this one helper.

When the timer is given CUDA devices it also records the peak GPU memory of the epoch
(``gpu_peak_alloc_mb`` / ``gpu_peak_reserved_mb``, MB): the peak counters are reset in ``start()``
and read in ``epoch_stats()``. Without CUDA the fields do not appear.

In DDP the figures are per rank (the event stream is written by rank 0): the global
throughput is about ``samples_per_s × world_size``.
"""
import time
from collections.abc import Iterable

_MB = 1024 ** 2


def _cuda_devices(devices: Iterable | None) -> list:
    """The distinct CUDA devices of ``devices`` (empty on CPU or when CUDA is unavailable)."""
    import torch
    if not devices or not torch.cuda.is_available():
        return []
    unique = {}
    for dev in devices:
        dev = torch.device(dev)
        if dev.type == "cuda":
            unique[dev.index if dev.index is not None else torch.cuda.current_device()] = dev
    return [unique[i] for i in sorted(unique)]


def peak_memory_stats(devices: list, max_allocated=None, max_reserved=None) -> dict:
    """Peak GPU memory in MB: the maximum over ``devices`` and, with several, the list per device.

    ``max_allocated`` / ``max_reserved`` (device -> bytes) default to ``torch.cuda``'s; they are
    parameters so the formatting can be tested without a GPU. ``{}`` for no devices."""
    if not devices:
        return {}
    import torch
    alloc_fn = max_allocated or torch.cuda.max_memory_allocated
    reserved_fn = max_reserved or torch.cuda.max_memory_reserved
    alloc = [alloc_fn(d) / _MB for d in devices]
    reserved = [reserved_fn(d) / _MB for d in devices]
    out = {"gpu_peak_alloc_mb": max(alloc), "gpu_peak_reserved_mb": max(reserved)}
    if len(devices) > 1:
        out["gpu_peak_alloc_mb_per_device"] = alloc
        out["gpu_peak_reserved_mb_per_device"] = reserved
    return out


class StepTimer:
    """Usage inside a loop::

        timer = StepTimer()
        timer.start()
        for images, labels in loader:
            timer.batch_ready()
            ...step...
            batch_timing = timer.step_done(labels.shape[0])   # data_time_s, step_time_s, samples_per_s
            ...hooks...
            timer.iteration_end()
        result.update(timer.epoch_stats())                    # samples_per_s, data_wait_frac
    """

    def __init__(self, devices: Iterable | None = None):
        self._cuda = _cuda_devices(devices)
        self.data_s = 0.0
        self.step_s = 0.0
        self.samples = 0
        self._mark = time.perf_counter()
        self._ready = self._mark
        self._data_batch = 0.0

    def start(self) -> None:
        """Before iterating the loader (the first wait starts here)."""
        self._mark = time.perf_counter()
        if self._cuda:
            import torch
            for dev in self._cuda:
                torch.cuda.reset_peak_memory_stats(dev)

    def batch_ready(self) -> None:
        """The loader has handed over the next batch."""
        self._ready = time.perf_counter()
        self._data_batch = self._ready - self._mark

    def step_done(self, n_samples: int) -> dict:
        """The step finished (after the GPU sync); returns this batch's figures."""
        step = time.perf_counter() - self._ready
        self.data_s += self._data_batch
        self.step_s += step
        self.samples += int(n_samples)
        total = self._data_batch + step
        return {
            "data_time_s": self._data_batch,
            "step_time_s": step,
            "samples_per_s": n_samples / total if total > 0 else 0.0,
        }

    def iteration_end(self) -> None:
        """After the batch hooks: the next data wait is counted from here."""
        self._mark = time.perf_counter()

    def epoch_stats(self) -> dict:
        """``samples_per_s`` and ``data_wait_frac`` (share of the time waiting for data), plus the
        epoch's peak GPU memory on CUDA."""
        total = self.data_s + self.step_s
        return {
            "samples_per_s": self.samples / total if total > 0 else 0.0,
            "data_wait_frac": self.data_s / total if total > 0 else 0.0,
            **peak_memory_stats(self._cuda),
        }
