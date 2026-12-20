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

With ``phases=True`` the step is also split in ``prep`` / ``fwd`` / ``bwd`` / ``opt`` / ``other``
(``prep_time_s`` … ``other_time_s``, see :meth:`StepTimer.mark`); the loop marks the end of each
phase. On CUDA the marks are ``torch.cuda.Event`` s recorded in the current stream (no
synchronisation: the ``loss.item()`` that closes the step already waits for them), reused between
batches; on CPU they are ``perf_counter`` readings. ``other`` is ``step_time_s`` minus the four
phases (floored at 0 if rounding made it negative), so the five add up to ``step_time_s``.
With more than one CUDA device (model/pipeline parallel) the phases are not measured: the marks
live in one device's stream and the split would be wrong.

In DDP the figures are per rank (the event stream is written by rank 0): the global
throughput is about ``samples_per_s × world_size``.
"""
import time
from collections.abc import Iterable

_MB = 1024 ** 2

# Phases of a step in loop order; ``other`` is the remainder up to ``step_time_s``.
PHASES = ("prep", "fwd", "bwd", "opt")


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

    def __init__(self, devices: Iterable | None = None, phases: bool = False):
        self._cuda = _cuda_devices(devices)
        self._phases = phases and len(self._cuda) <= 1
        self._marks: list[tuple[str, object]] = []   # (phase, event | perf_counter) of this batch
        self._events: list = []                      # pool of CUDA events, reused across batches
        self._n_events = 0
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
        if self._phases:
            self._marks = []
            self._n_events = 0
            self._stamp("")                          # origin of the first phase

    def _stamp(self, name: str) -> None:
        if not self._cuda:
            self._marks.append((name, time.perf_counter()))
            return
        import torch
        if self._n_events == len(self._events):
            self._events.append(torch.cuda.Event(enable_timing=True))
        event = self._events[self._n_events]
        self._n_events += 1
        event.record(torch.cuda.current_stream(self._cuda[0]))
        self._marks.append((name, event))

    def mark(self, phase: str) -> None:
        """The loop finished ``phase`` (one of :data:`PHASES`). No-op without ``phases=True``.

        A phase that is never marked (``opt`` in a micro-batch that does not close the
        accumulation group) lasts 0."""
        if self._phases:
            self._stamp(phase)

    def _phase_times(self, step: float) -> dict:
        """``{phase}_time_s`` for the four phases and ``other_time_s`` = rest of ``step``."""
        marks = self._marks
        if self._cuda and marks:
            marks[-1][1].synchronize()               # already done after the loop's sync; cheap
        times = dict.fromkeys(PHASES, 0.0)
        for (_, before), (name, after) in zip(marks, marks[1:]):
            times[name] = (before.elapsed_time(after) / 1000.0 if self._cuda
                           else after - before)
        out = {f"{k}_time_s": v for k, v in times.items()}
        out["other_time_s"] = max(0.0, step - sum(times.values()))
        return out

    def step_done(self, n_samples: int) -> dict:
        """The step finished (after the GPU sync); returns this batch's figures."""
        step = time.perf_counter() - self._ready
        self.data_s += self._data_batch
        self.step_s += step
        self.samples += int(n_samples)
        total = self._data_batch + step
        out = {
            "data_time_s": self._data_batch,
            "step_time_s": step,
            "samples_per_s": n_samples / total if total > 0 else 0.0,
        }
        if self._phases and self._marks:
            out.update(self._phase_times(step))
        return out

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
