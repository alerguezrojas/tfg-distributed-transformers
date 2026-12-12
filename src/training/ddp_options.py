"""Options of the ``ddp`` strategy that change how it communicates or stores state.

``distributed.zero_optimizer`` (ZeRO-1: the AdamW state is split among the ranks) and
``distributed.comm_hook`` (gradient compression in the all-reduce). Both are plain
``distributed:`` keys of the config, valid only with ``ddp`` (``config_validator``); this module
parses them once and applies them. Torch is imported lazily so the validator and the launcher
stay cheap.
"""
from __future__ import annotations

from dataclasses import dataclass

COMM_HOOKS = ("none", "fp16", "powersgd")
DEFAULT_POWERSGD_RANK = 2
# PowerSGD runs plain all-reduce first: its error feedback and warm start need > 1 steps, and
# PyTorch's docs advise starting around 10 % of the steps (its own default, 1000, would never
# compress a short run). 100 is a middle ground; --set distributed.powersgd_warmup_steps=N.
DEFAULT_POWERSGD_WARMUP = 100
MIN_POWERSGD_WARMUP = 2

# The keys only ``ddp`` honours, with their defaults (for the validator and the config line)
DDP_ONLY_DEFAULTS = {"zero_optimizer": False, "comm_hook": "none",
                     "powersgd_rank": DEFAULT_POWERSGD_RANK,
                     "powersgd_warmup_steps": DEFAULT_POWERSGD_WARMUP}


@dataclass(frozen=True)
class DDPOptions:
    zero_optimizer: bool = False
    comm_hook: str = "none"
    powersgd_rank: int = DEFAULT_POWERSGD_RANK
    powersgd_warmup_steps: int = DEFAULT_POWERSGD_WARMUP

    @classmethod
    def from_config(cls, cfg: dict) -> "DDPOptions":
        dist_cfg = cfg.get("distributed") or {}
        return cls(**{k: dist_cfg.get(k, d) for k, d in DDP_ONLY_DEFAULTS.items()})


def log_fields(cfg: dict) -> str:
    """`` | zero=1 | comm_hook=fp16`` for the ``Configuración:`` line, only what is not default
    (a default run keeps its line unchanged)."""
    opts = DDPOptions.from_config(cfg)
    out = " | zero=1" if opts.zero_optimizer else ""
    if opts.comm_hook != "none":
        out += f" | comm_hook={opts.comm_hook}"
    if opts.comm_hook == "powersgd":
        out += f" | powersgd_rank={opts.powersgd_rank}"
        out += f" | powersgd_warmup={opts.powersgd_warmup_steps}"
    return out


def config_line_variant(fields) -> str:
    """``zero=1, comm_hook=fp16`` from the parsed ``Configuración:`` line of a run ("" for plain
    DDP). Such runs are saved under ``ddp`` but are not the DDP the predictor models, so the
    predicted-vs-measured validations leave them out."""
    parts = []
    if str(fields.get("zero", "")).strip() == "1":
        parts.append("zero=1")
    hook = str(fields.get("comm_hook", "none")).strip()
    if hook not in ("", "none"):
        parts.append(f"comm_hook={hook}")
    return ", ".join(parts)


def wrap_zero_optimizer(optimizer):
    """ZeRO-1: the same optimizer class, hyper-parameters and parameter groups (LLRD included),
    but each rank keeps the state of only its share of the parameters. Build it BEFORE the
    scheduler: the scheduler must drive this object's ``param_groups``."""
    import inspect

    from torch.distributed.optim import ZeroRedundancyOptimizer
    # ``defaults`` can hold keys the constructor does not take (e.g. AdamW's internals)
    accepted = inspect.signature(type(optimizer).__init__).parameters
    kwargs = {k: v for k, v in optimizer.defaults.items() if k in accepted}
    return ZeroRedundancyOptimizer(optimizer.param_groups, optimizer_class=type(optimizer),
                                   **kwargs)


def finite_guarded_powersgd_hook(state, bucket):
    """``powerSGD_hook`` that survives AMP's loss scaling. The gradients arrive scaled by the
    ``GradScaler``; on an overflow they hold inf/NaN, and PowerSGD would store it in its error
    feedback and warm-start memories for good (every later step would overflow and be skipped).
    So, once compressing, the ranks agree (one flag all-reduce) whether any bucket is non-finite
    and, if so, drop that state and do a plain all-reduce: the scaler skips the step as usual and
    PowerSGD restarts clean. Every rank takes the same branch, so the collectives stay matched."""
    import torch
    import torch.distributed as dist
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks, powerSGD_hook
    if state.iter >= state.start_powerSGD_iter:
        bad = (~torch.isfinite(bucket.buffer()).all()).to(torch.float32).reshape(1)
        dist.all_reduce(bad, group=state.process_group)
        if bad.item() > 0:
            state.error_dict.clear()
            state.p_memory_dict.clear()
            state.q_memory_dict.clear()
            state.maybe_increase_iter(bucket)
            return default_hooks.allreduce_hook(state.process_group, bucket)
    return powerSGD_hook.powerSGD_hook(state, bucket)


def register_comm_hook(ddp_model, opts: DDPOptions) -> None:
    """Install the gradient-compression hook of ``opts`` on a DDP-wrapped model (no-op for none)."""
    if opts.comm_hook == "none":
        return
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks, powerSGD_hook
    if opts.comm_hook == "fp16":
        ddp_model.register_comm_hook(None, default_hooks.fp16_compress_hook)
    elif opts.comm_hook == "powersgd":
        state = powerSGD_hook.PowerSGDState(
            process_group=None, matrix_approximation_rank=opts.powersgd_rank,
            start_powerSGD_iter=opts.powersgd_warmup_steps)
        ddp_model.register_comm_hook(state, finite_guarded_powersgd_hook)
    else:
        raise ValueError(f"distributed.comm_hook {opts.comm_hook!r} not in {COMM_HOOKS}")
