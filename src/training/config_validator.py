"""Config validation for training YAML files.

Validates the config dict loaded from YAML before any training starts,
providing clear error messages instead of cryptic crashes deep in the code.

Usage (called automatically by TrainingSessionBuilder.build()):
    from src.training.config_validator import validate_config
    validate_config(cfg)   # raises ConfigError on invalid config
"""

from __future__ import annotations

import math

from src.data import hf_store
from src.data.registry import available_datasets, dataset_name_from_config, dataset_spec_from_config
from src.data.spec import DatasetSpec
from src.models.backbones import POOLINGS, resolve_backbone
from src.training.checkpoints import KEEP_MODES
from src.training.ddp_options import COMM_HOOKS, DDP_ONLY_DEFAULTS, MIN_POWERSGD_WARMUP


class ConfigError(ValueError):
    """Raised when a training config is invalid."""


# ── Field descriptors ─────────────────────────────────────────────────────────

_REQUIRED_SECTIONS = ["data", "model", "training"]

# data.* required keys depend on the dataset (DatasetSpec.required_keys); the
# number of classes comes from the dataset too (model.num_classes is optional).
_MODEL_REQUIRED  = ["name"]
_TRAIN_REQUIRED  = ["epochs", "batch_size", "lr"]

_TRAIN_POSITIVE_INT  = ["epochs", "batch_size"]
_TRAIN_POSITIVE_FLOAT = ["lr", "weight_decay", "grad_clip", "warmup_epochs",
                          "lr_min", "llrd_decay", "label_smoothing", "mixup_alpha"]
_TRAIN_NON_NEGATIVE  = ["label_smoothing", "mixup_alpha", "warmup_epochs",
                         "llrd_decay", "weight_decay"]


def validate_config(cfg: dict, model_parallel: bool = False, strategy: str | None = None) -> None:
    """Validate a training config dict.  Raises ConfigError with a human-readable message.

    ``model_parallel``: the run splits the model across devices (timm ViTs only).
    ``strategy``: the strategy being built (``ddp``, ``single``…), to reject the options only
    one strategy honours; ``None`` checks just the values."""
    errors: list[str] = []

    # Top-level sections
    for section in _REQUIRED_SECTIONS:
        if section not in cfg:
            errors.append(f"Missing required section: '{section}'")

    if errors:
        _raise(errors)

    spec = _check_data(cfg, errors)
    _check_model(cfg["model"], spec, errors, model_parallel)
    _check_training(cfg["training"], spec, errors, model_parallel)
    _check_distributed(cfg.get("distributed", {}), errors, strategy)
    _check_fsdp(cfg.get("fsdp"), errors, strategy)
    _check_ema_and_budget(cfg["training"], errors, strategy)
    _check_monitor(cfg.get("monitor") or {}, errors)
    _check_checkpoint(cfg.get("checkpoint") or {}, errors)

    if errors:
        _raise(errors)


def _check_data(cfg: dict, errors: list) -> DatasetSpec | None:
    """Check the data section against its dataset spec; return the spec if known."""
    data = cfg["data"]
    name = dataset_name_from_config(cfg)
    try:
        spec = dataset_spec_from_config(cfg)
    except ValueError as err:
        errors.append(str(err) if hf_store.is_hub(name) else
                      f"data.name {name!r} is not a registered dataset; "
                      f"available: {available_datasets()}")
        spec = None
    else:
        for key in spec.required_keys:
            if key not in data:
                errors.append(f"data.{key} is required for dataset {name!r}")
    if "num_workers" in data:
        nw = data["num_workers"]
        if not isinstance(nw, int) or nw < 0:
            errors.append(f"data.num_workers must be a non-negative integer, got {nw!r}")
    return spec


def _check_model(model: dict, spec: DatasetSpec | None, errors: list,
                 model_parallel: bool = False) -> None:
    for key in _MODEL_REQUIRED:
        if key not in model:
            errors.append(f"model.{key} is required")
    if "num_classes" in model:
        nc = model["num_classes"]
        if not isinstance(nc, int) or nc <= 0:
            errors.append(f"model.num_classes must be a positive integer, got {nc!r}")
        elif spec is not None and nc != spec.num_classes:
            errors.append(f"model.num_classes={nc} does not match dataset {spec.name!r} "
                          f"({spec.num_classes} classes); omit it to use the dataset's")
    if model.get("img_size") is not None:
        size = model["img_size"]
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            errors.append(f"model.img_size must be a positive integer, got {size!r}")
    if "dropout" in model:
        d = model["dropout"]
        if not isinstance(d, (int, float)) or not (0.0 <= float(d) < 1.0):
            errors.append(f"model.dropout must be in [0, 1), got {d!r}")
    _check_backbone(model, spec, errors, model_parallel)


def _check_backbone(model: dict, spec: DatasetSpec | None, errors: list,
                    model_parallel: bool) -> None:
    """model.name (timm / registered / hf:), model.pooling and model.freeze_backbone."""
    if "pooling" in model and model["pooling"] not in POOLINGS:
        errors.append(f"model.pooling must be one of {list(POOLINGS)}, got {model['pooling']!r}")
    freeze = model.get("freeze_backbone", False)
    if not isinstance(freeze, bool):
        errors.append(f"model.freeze_backbone must be true or false, got {freeze!r}")
    name = model.get("name")
    if not isinstance(name, str):
        return
    try:
        backbone = resolve_backbone(name)
    except ValueError as exc:
        errors.append(f"model.name: {exc}")
        return
    if backbone is None:
        if "pooling" in model:
            errors.append("model.pooling only applies to registered or 'hf:' backbones; "
                          "timm models pool as they were defined")
        if model_parallel and freeze is True:
            errors.append("model.freeze_backbone is not supported with model parallelism")
        return
    if model_parallel:
        errors.append(f"model.name {name!r} is not a timm ViT: model parallelism only splits "
                      f"timm ViT/DeiT/Swin backbones")
    if spec is not None and spec.in_channels != 3:
        errors.append(f"model.name {name!r} expects 3-channel images but dataset {spec.name!r} "
                      f"has {spec.in_channels}")


def _check_training(train: dict, spec: DatasetSpec | None, errors: list,
                    model_parallel: bool = False) -> None:
    for key in _TRAIN_REQUIRED:
        if key not in train:
            errors.append(f"training.{key} is required")
    _check_numeric_fields(train, errors)
    _check_ranges(train, errors)
    _check_model_selection(train, spec, errors)
    _check_loss(train, spec, errors)
    _check_memory_options(train, errors, model_parallel)


def _check_numeric_fields(train: dict, errors: list) -> None:
    for key in _TRAIN_POSITIVE_INT:
        v = train.get(key)
        if key in train and (not isinstance(v, int) or v <= 0):
            errors.append(
                f"training.{key} must be a positive integer, got {v!r}. "
                f"(Hint: YAML parses '1e-4' as a string — use '0.0001' instead)"
            )
    for key in _TRAIN_POSITIVE_FLOAT:
        if key in train:
            _check_float(key, train[key], errors)


def _check_float(key: str, v, errors: list) -> None:
    if isinstance(v, str):
        errors.append(
            f"training.{key}={v!r} is a string, not a number. "
            f"YAML parses scientific notation as strings — write '0.0001' not '1e-4'"
        )
        return
    if not isinstance(v, (int, float)):
        errors.append(f"training.{key} must be numeric, got {type(v).__name__}: {v!r}")
        return
    fv = float(v)
    if key in _TRAIN_NON_NEGATIVE:
        if fv < 0:
            errors.append(f"training.{key} must be >= 0, got {fv}")
    elif fv <= 0:
        errors.append(f"training.{key} must be positive, got {fv}")


def _check_ranges(train: dict, errors: list) -> None:
    ls = train.get("label_smoothing")
    if isinstance(ls, (int, float)) and not (0.0 <= float(ls) <= 0.5):
        errors.append(f"training.label_smoothing should be in [0, 0.5], got {ls}")

    s = train.get("seed")
    if s is not None and (not isinstance(s, int) or s < 0):
        errors.append(f"training.seed must be a non-negative integer or null, got {s!r}")

    if "focal_gamma" in train:
        g = train["focal_gamma"]
        if not isinstance(g, (int, float)) or float(g) < 0:
            errors.append(f"training.focal_gamma must be a number >= 0, got {g!r}")

    p = train.get("early_stopping_patience")
    if p is not None and (not isinstance(p, int) or p <= 0):
        errors.append(f"training.early_stopping_patience must be a positive int or null, got {p!r}")

    we, ep = train.get("warmup_epochs"), train.get("epochs")
    if isinstance(we, int) and isinstance(ep, int) and we >= ep:
        errors.append(
            f"training.warmup_epochs ({we}) >= training.epochs ({ep}). "
            "The cosine phase would have 0 epochs. Reduce warmup_epochs or increase epochs."
        )


def _check_model_selection(train: dict, spec: DatasetSpec | None, errors: list) -> None:
    if "select_by" not in train:
        return
    sb = str(train["select_by"]).lower()
    if sb not in ("f1", "f1_optimal", "auc", "qwk"):
        errors.append(f"training.select_by must be 'f1', 'f1_optimal', 'auc' or 'qwk', "
                      f"got {train['select_by']!r}")
    elif sb == "qwk" and spec is not None and not spec.ordinal:
        errors.append(f"training.select_by: qwk needs ordered (graded) classes, which "
                      f"dataset {spec.name!r} does not declare; use 'f1' or 'auc'")
    elif sb == "f1_optimal" and spec is not None and not spec.make_task().searches_threshold:
        errors.append(f"training.select_by: f1_optimal needs a tunable threshold, which "
                      f"the {spec.task} task of {spec.name!r} does not have; use 'f1'")


def _check_memory_options(train: dict, errors: list, model_parallel: bool) -> None:
    """``grad_accum_steps`` (entero >= 1) y ``grad_checkpointing`` (booleano)."""
    if "grad_accum_steps" in train:
        k = train["grad_accum_steps"]
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            errors.append(f"training.grad_accum_steps must be an integer >= 1, got {k!r}")
    if "grad_checkpointing" in train:
        c = train["grad_checkpointing"]
        if not isinstance(c, bool):
            errors.append(f"training.grad_checkpointing must be true or false, got {c!r}")
        elif c and model_parallel:
            errors.append("training.grad_checkpointing is not supported with model parallelism "
                          "(its forward walks the blocks by hand, so timm's checkpointing "
                          "would not apply)")


def _check_loss(train: dict, spec: DatasetSpec | None, errors: list) -> None:
    if spec is not None and train.get("loss") is not None:
        try:   # the task is the single source of truth for which losses are valid
            spec.make_task().build_criterion(str(train["loss"]))
        except ValueError as exc:
            errors.append(f"training.loss: {exc}")

    if "emd_weight" in train:
        w = train["emd_weight"]
        if (isinstance(w, bool) or not isinstance(w, (int, float))
                or not math.isfinite(w) or w < 0):
            errors.append(f"training.emd_weight must be a finite number >= 0, got {w!r}")
        elif str(train.get("loss") or "").lower() != "ce_emd":
            errors.append("training.emd_weight only applies to loss: ce_emd")

    if "ousm_k" in train:
        k = train["ousm_k"]
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            errors.append(f"training.ousm_k must be an integer >= 0, got {k!r}")
        elif isinstance(train.get("batch_size"), int) and k >= train["batch_size"]:
            errors.append(f"training.ousm_k ({k}) must be smaller than "
                          f"training.batch_size ({train['batch_size']})")

    if "aux_weight" in train:
        w = train["aux_weight"]
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
            errors.append(f"training.aux_weight must be a finite number >= 0, got {w!r}")

    if "pos_weight" not in train:
        return
    pw = train["pos_weight"]
    ok = (isinstance(pw, str) and pw.lower() == "auto") or (
        isinstance(pw, (list, tuple))
        and all(isinstance(x, (int, float)) and x > 0 for x in pw)
    )
    if not ok:
        errors.append(
            "training.pos_weight must be 'auto' or a list of positive numbers, "
            f"got {pw!r}"
        )
    elif spec is not None:
        _check_pos_weight_against(spec, pw, errors)


def _check_pos_weight_against(spec: DatasetSpec, pw, errors: list) -> None:
    if not spec.make_task().sigmoid_outputs:
        errors.append(f"training.pos_weight only applies to multi-label/binary tasks; "
                      f"dataset {spec.name!r} is {spec.task}")
    elif isinstance(pw, str) and spec.class_counts is None:
        errors.append(f"training.pos_weight: auto is not available for dataset "
                      f"{spec.name!r} (it exposes no class counts)")
    elif isinstance(pw, (list, tuple)) and len(pw) != spec.num_classes:
        errors.append(f"training.pos_weight has {len(pw)} values but dataset "
                      f"{spec.name!r} has {spec.num_classes} classes")


def _check_checkpoint(ckpt: dict, errors: list) -> None:
    if not isinstance(ckpt, dict):
        errors.append(f"checkpoint must be a mapping, got {type(ckpt).__name__}")
        return
    if ckpt.get("keep") is not None and ckpt["keep"] not in KEEP_MODES:
        errors.append(f"checkpoint.keep must be one of {list(KEEP_MODES)}, got {ckpt['keep']!r}")


def _check_distributed(dist: dict, errors: list, strategy: str | None = None) -> None:
    if not dist:
        return
    _check_ddp_options(dist, errors, strategy)
    backend = dist.get("backend", "nccl")
    if backend not in ("nccl", "gloo", "mpi"):
        errors.append(f"distributed.backend must be 'nccl', 'gloo', or 'mpi', got {backend!r}")

    for i, rank in enumerate(dist.get("ranks", [])):
        _check_rank(i, rank, errors)


def _check_rank(i: int, rank: dict, errors: list) -> None:
    """One entry of ``distributed.ranks`` (heterogeneous DDP)."""
    if "device" not in rank:
        errors.append(f"distributed.ranks[{i}].device is required")
    elif rank["device"] not in ("cuda", "cpu"):
        errors.append(f"distributed.ranks[{i}].device must be 'cuda' or 'cpu'")
    if "batch_size" in rank:
        bs = rank["batch_size"]
        if not isinstance(bs, int) or bs <= 0:
            errors.append(f"distributed.ranks[{i}].batch_size must be positive int, got {bs!r}")
    if "compute_weight" in rank:
        w = rank["compute_weight"]
        if not isinstance(w, (int, float)) or float(w) <= 0:
            errors.append(f"distributed.ranks[{i}].compute_weight must be positive, got {w!r}")


def _check_fsdp(section, errors: list, strategy: str | None) -> None:
    """``fsdp.reshard_after_forward`` (true = ZeRO-3, false = ZeRO-2); only with ``fsdp``."""
    if section is None:
        return
    if not isinstance(section, dict):
        errors.append(f"fsdp must be a mapping, got {type(section).__name__}")
        return
    for key, value in section.items():
        if key != "reshard_after_forward":
            errors.append(f"fsdp.{key} is not a known key; available: ['reshard_after_forward']")
        elif not isinstance(value, bool):
            errors.append(f"fsdp.reshard_after_forward must be true or false, got {value!r}")
    if section and strategy not in (None, "fsdp"):
        errors.append(f"the fsdp section only applies to the 'fsdp' strategy, not to '{strategy}'")


def _check_ema_and_budget(train: dict, errors: list, strategy: str | None) -> None:
    """``ema_decay`` (EMADecorator) and ``max_hours`` / ``max_energy_wh`` (BudgetDecorator);
    ``null`` leaves each one off."""
    def number(key: str) -> float | None:
        v = train.get(key)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            errors.append(f"training.{key} must be a number or null, got {v!r}")
            return None
        return float(v)

    decay = number("ema_decay")
    if decay is not None and not 0.0 < decay < 1.0:
        errors.append(f"training.ema_decay must be between 0 and 1 (both excluded; typical: "
                      f"0.999), got {train['ema_decay']!r}")
    if decay is not None and strategy == "fsdp":
        errors.append("training.ema_decay is not supported with the 'fsdp' strategy (its weights "
                      "are sharded across the GPUs); use 'single' or 'ddp'")
    for key in ("max_hours", "max_energy_wh"):
        limit = number(key)
        if limit is not None and limit <= 0:
            errors.append(f"training.{key} must be positive or null, got {train[key]!r}")


def _check_ddp_options(dist: dict, errors: list, strategy: str | None) -> None:
    """``distributed.zero_optimizer`` / ``comm_hook`` / ``powersgd_*``: values, and only ``ddp``."""
    zero = dist.get("zero_optimizer", False)
    if not isinstance(zero, bool):
        errors.append(f"distributed.zero_optimizer must be true or false, got {zero!r}")
    hook = dist.get("comm_hook", "none")
    if hook not in COMM_HOOKS:
        hint = " (bf16 is not supported: the T4 has no fast bf16 in NCCL)" if hook == "bf16" else ""
        errors.append(f"distributed.comm_hook must be one of {list(COMM_HOOKS)}, "
                      f"got {hook!r}{hint}")
    for key, minimum in (("powersgd_rank", 1), ("powersgd_warmup_steps", MIN_POWERSGD_WARMUP)):
        value = dist.get(key, minimum)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            errors.append(f"distributed.{key} must be an integer >= {minimum}, got {value!r}")
    if strategy not in (None, "ddp"):
        used = [k for k, default in DDP_ONLY_DEFAULTS.items()
                if k in dist and dist[k] != default]
        if used:
            errors.append(f"distributed.{', distributed.'.join(used)} only apply to the 'ddp' "
                          f"strategy, not to '{strategy}'")


def _raise(errors: list) -> None:
    msg = "\n".join(f"  • {e}" for e in errors)
    raise ConfigError(f"Config validation failed with {len(errors)} error(s):\n{msg}")


# monitor.* (docs/inspeccion.md): key → (type, minimum)
_MONITOR_KEYS: dict[str, tuple[type, float | None]] = {
    "enabled": (bool, None), "embeddings": (bool, None), "embeddings_every": (int, 1), "depth": (bool, None), "layers": (bool, None),
    "architecture": (bool, None), "attention": (bool, None), "samples": (int, 1), "every": (int, 1), "seed": (int, 0), "thumbnail": (int, 8),
    "gradcam": (int, 0), "full_val_max": (int, 0), "system_interval_s": (float, 0),
}


# monitor.xray.* (docs/diseno_radiografia.md): key → (type, minimum)
_XRAY_KEYS: dict[str, tuple[type, float | None]] = {
    "enabled": (bool, None), "step": (bool, None), "samples": (int, 1),
    "attention_rows": (int, 0), "queries": (int, 1), "key_grid": (int, 1),
    "step_batch": (int, 1), "histogram_bins": (int, 2),
    "flow": (bool, None), "flow_every": (int, 1), "flow_max": (int, 8), "flow_share": (float, 0),
    "tensors": (bool, None), "tensors_max_mb": (float, 0), "weights_max_params": (int, 0),
}


# monitor.alerts.* (docs/inspeccion.md): key → (type, minimum)
_ALERT_KEYS: dict[str, tuple[type, float | None]] = {
    "enabled": (bool, None), "loss_divergence_factor": (float, 1), "overfit_epochs": (int, 1),
    "grad_explosion_factor": (float, 1), "grad_history": (int, 5),
    "update_ratio_min": (float, 0), "update_ratio_max": (float, 0),
    "update_ratio_patience": (int, 1), "data_wait_frac": (float, 0),
    "gpu_mem_pct": (float, 0), "gpu_temp_c": (float, 0), "throughput_drop_factor": (float, 0),
    "attention_uniform_min": (float, 0), "rank_collapse_max": (float, 0),
    "collapse_patience": (int, 1), "units_off_max": (float, 0),
}


def _check_typed(section: str, values: dict, table: dict, errors: list,
                 extra_keys: tuple = ()) -> None:
    """Check ``values`` against ``table`` (key → (type, minimum)); ``extra_keys`` are known
    keys checked elsewhere (listed in the "available" hint only)."""
    for key, value in values.items():
        if key in extra_keys:
            continue
        if key not in table:
            errors.append(f"{section}.{key} is not a known key; "
                          f"available: {sorted([*table, *extra_keys])}")
            continue
        kind, minimum = table[key]
        ok = (isinstance(value, bool) if kind is bool
              else isinstance(value, (int, float)) and not isinstance(value, bool)
              and (kind is float or isinstance(value, int)))
        if not ok:
            errors.append(f"{section}.{key} must be {kind.__name__}, got {value!r}")
        elif minimum is not None and value < minimum:
            errors.append(f"{section}.{key} must be >= {minimum}, got {value!r}")


def _check_xray(xray, errors: list) -> None:
    """``monitor.xray`` (docs/diseno_radiografia.md): a mapping of typed keys."""
    if xray is None:
        return
    if not isinstance(xray, dict):
        errors.append(f"monitor.xray must be a mapping, got {type(xray).__name__}")
        return
    _check_typed("monitor.xray", xray, _XRAY_KEYS, errors)
    rows, samples = xray.get("attention_rows"), xray.get("samples")
    if isinstance(rows, int) and isinstance(samples, int) and rows > samples:
        errors.append(f"monitor.xray.attention_rows must be <= samples, got {rows!r} > {samples!r}")


def _check_monitor(monitor: dict, errors: list) -> None:
    if not isinstance(monitor, dict):
        errors.append(f"monitor must be a mapping, got {type(monitor).__name__}")
        return
    alerts = monitor.get("alerts")
    if alerts is not None:
        if isinstance(alerts, dict):
            n_before = len(errors)
            _check_typed("monitor.alerts", alerts, _ALERT_KEYS, errors)
            lo, hi = alerts.get("update_ratio_min", 1e-7), alerts.get("update_ratio_max", 1e-1)
            if len(errors) == n_before and lo >= hi:
                errors.append("monitor.alerts.update_ratio_min must be < update_ratio_max, "
                              f"got {lo!r} >= {hi!r}")
            errors += [f"monitor.alerts.{k} is a fraction, must be <= 1, got {alerts[k]!r}"
                       for k in ("attention_uniform_min", "units_off_max")
                       if len(errors) == n_before and alerts.get(k, 0) > 1]
        else:
            errors.append(f"monitor.alerts must be a mapping, got {type(alerts).__name__}")
    _check_xray(monitor.get("xray"), errors)
    _check_typed("monitor", monitor, _MONITOR_KEYS, errors, extra_keys=("alerts", "xray"))
