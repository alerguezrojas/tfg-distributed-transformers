"""``JobSpec``: what to launch, with a whitelist validation per field.

The web will build these from form widgets, so nothing here trusts its input: every field is
checked against a closed set, a range or a regex, and the command is an argv list (never a shell
string). ``src.cli`` is imported lazily (it imports this package from ``--detach``).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from src.training.strategies import available_strategies, get_strategy

ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = ROOT / "configs"

PRECISIONS = ("fp32", "tf32", "amp", "bf16")
TRACES = ("off", "simple", "deep")
LAYERS = ("plot", "confusion", "batch-monitor", "hooks")
FNS = ("timing", "energy")
INSPECTS = ("model-summary", "grad-monitor", "batch-table", "anomalies")
OVERRIDE_KEYS = ("data.num_workers", "training.lr", "training.grad_accum_steps",
                 "training.grad_checkpointing", "training.warmup_epochs",
                 "training.early_stopping_patience", "training.ema_decay",
                 "training.max_hours", "training.max_energy_wh", "data.image_size", "model.img_size")
RANGES = {"epochs": (1, 1000), "batch_size": (1, 4096), "seed": (0, 2 ** 31),
          "n_gpus": (1, 16), "micro_batches": (1, 256)}

_MODEL_RE = re.compile(r"^(hf:)?[A-Za-z0-9_.\-/]+$")
_MACHINE_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*$")
_DDP = "ddp"
_DATA_PARALLEL = (_DDP, "fsdp")        # one process per GPU: the GPU list must match n_gpus
_PIPELINE = "pipeline"

PRESETS = {
    "basic": {},
    "full": {"monitor": True, "trace": "simple", "layers": ("confusion", "batch-monitor"),
             "fn": ("energy", "timing"),
             "inspect": ("model-summary", "grad-monitor", "anomalies")},
}


def gpu_env(gpus) -> dict[str, str]:
    """Environment that pins a process to ``gpus`` (nvidia-smi indices). CUDA orders devices
    fastest first by default, nvidia-smi by PCI bus: both must agree (see system_sampler.py)."""
    if not gpus:
        return {}
    return {"CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in gpus),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}


def check_gpus(strategy: str, n_gpus: int | None, ids) -> list[str]:
    """Problems of a GPU selection for a strategy (shared with ``paravit train --gpus``)."""
    ids = tuple(ids)
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids):
        return [f"gpus {list(ids)} must be non-negative integers"]
    problems = []
    try:
        name = get_strategy(strategy).name
    except ValueError:
        name = ""
    if len(set(ids)) != len(ids):
        problems.append(f"gpus {list(ids)} has repeated indices (NCCL cannot put two ranks "
                        "on one GPU)")
    if ids and name in _DATA_PARALLEL and len(ids) != n_gpus:
        problems.append(f"{name} needs as many gpus as n_gpus ({n_gpus}), got {len(ids)}")
    if ids and name == "single" and len(ids) != 1:
        problems.append(f"strategy single uses exactly one GPU, got {len(ids)}")
    return problems


def _tuple(value) -> tuple:
    return tuple(value) if value else ()


@dataclass(frozen=True)
class JobSpec:
    strategy: str = "single"
    config: str = "configs/train.yaml"
    model: str | None = None
    epochs: int | None = None
    seed: int | None = None
    batch_size: int | None = None
    precision: str | None = None
    trace: str = "simple"
    layers: tuple[str, ...] = ()
    fn: tuple[str, ...] = ()
    monitor: bool = False
    xray: bool = False
    inspect: tuple[str, ...] = ()
    n_gpus: int = 2                    # as in the CLI; only ddp uses it
    micro_batches: int | None = None
    gpus: tuple[int, ...] = ()
    machine: str | None = None
    overrides: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        for name in ("layers", "fn", "inspect", "gpus", "overrides"):
            object.__setattr__(self, name, _tuple(getattr(self, name)))

    # -- construction / serialisation ------------------------------------------------------
    @classmethod
    def preset(cls, name: str, **kwargs) -> "JobSpec":
        """A spec with the options of the registry preset ``name`` ("basic" | "full")."""
        if name not in PRESETS:
            raise ValueError(f"unknown preset '{name}' (one of {', '.join(PRESETS)})")
        return cls(**{**PRESETS[name], **kwargs})

    def to_dict(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict) -> "JobSpec":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    # -- validation -------------------------------------------------------------------------
    def config_path(self) -> Path | None:
        """The config resolved inside ``configs/`` (``None`` if it is not a valid one)."""
        raw = Path(self.config)
        if ".." in raw.parts or raw.suffix.lower() != ".yaml":
            return None
        path = raw if raw.is_absolute() else ROOT / raw
        try:
            resolved = path.resolve()
            resolved.relative_to(CONFIGS_DIR.resolve())
        except (ValueError, OSError):
            return None
        return resolved if resolved.is_file() else None

    def validate(self) -> list[str]:
        """Every problem found (empty list = valid); it does not stop at the first one."""
        problems = (self._check_strategy() + self._check_config() + self._check_text()
                    + self._check_ranges() + self._check_choices() + self._check_overrides()
                    + self._check_gpus())
        if not problems:
            try:
                self._build()
            except ValueError as err:                 # an option the strategy cannot honour
                problems.append(str(err))
        return problems

    def _check_strategy(self) -> list[str]:
        try:
            get_strategy(self.strategy)
        except ValueError:
            return [f"strategy '{self.strategy}' is not one of {', '.join(available_strategies())}"]
        return []

    def _check_config(self) -> list[str]:
        if self.config_path() is None:
            return [f"config '{self.config}' must be an existing .yaml inside configs/ "
                    "(no '..')"]
        return []

    def _check_text(self) -> list[str]:
        problems = []
        if self.model is not None and (self.model.startswith("-")
                                       or not _MODEL_RE.match(self.model)):
            problems.append(f"model '{self.model}' has characters that are not allowed")
        if self.machine is not None and not _MACHINE_RE.match(self.machine):
            problems.append(f"machine '{self.machine}' is not a valid profile name")
        return problems

    def _check_ranges(self) -> list[str]:
        problems = []
        for name, (low, high) in RANGES.items():
            value = getattr(self, name)
            if value is None and name != "n_gpus":     # optional ones; n_gpus must be a number
                continue
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                problems.append(f"{name} must be an integer in [{low}, {high}], not {value!r}")
        return problems

    def _check_choices(self) -> list[str]:
        problems = []
        if self.precision is not None and self.precision not in PRECISIONS:
            problems.append(f"precision '{self.precision}' is not one of {', '.join(PRECISIONS)}")
        if self.trace == "off":
            problems.append("trace 'off' leaves no run manifest: a detached job needs --trace "
                            "simple or deep to be followed")
        elif self.trace not in TRACES:
            problems.append(f"trace '{self.trace}' is not one of {', '.join(TRACES)}")
        for name, allowed in (("layers", LAYERS), ("fn", FNS), ("inspect", INSPECTS)):
            bad = [v for v in getattr(self, name) if v not in allowed]
            if bad:
                problems.append(f"{name} {bad} not in {', '.join(allowed)}")
        return problems

    def _check_overrides(self) -> list[str]:
        problems = []
        for item in self.overrides:
            key, sep, value = str(item).partition("=")
            if not sep or key not in OVERRIDE_KEYS:
                problems.append(f"override '{item}': the key must be one of "
                                f"{', '.join(OVERRIDE_KEYS)} (form key=value)")
            elif not value or value.startswith("-") or any(c in value for c in "\n\r\0"):
                problems.append(f"override '{item}': the value is empty or not allowed")
        return problems

    def _check_gpus(self) -> list[str]:
        return check_gpus(self.strategy, self.n_gpus, self.gpus)

    def _canonical(self) -> str:
        try:
            return get_strategy(self.strategy).name
        except ValueError:
            return ""

    # -- command ----------------------------------------------------------------------------
    def _build(self) -> list[str]:
        from src import cli                            # lazy: cli imports this package
        path = self.config_path()
        config = str(path.relative_to(ROOT)) if path and ROOT in path.parents else self.config
        return cli.build_train_cmd(
            self.strategy, config, model=self.model, epochs=self.epochs, trace=self.trace,
            precision=self.precision, layers=list(self.layers) or None,
            fn=list(self.fn) or None, n_gpus=self.n_gpus, monitor=self.monitor, xray=self.xray,
            seed=self.seed,
            machine=self.machine, overrides=list(self.overrides) or None,
            batch_size=self.batch_size, inspect=list(self.inspect) or None,
            micro_batches=self.micro_batches)

    def command(self) -> list[str]:
        """The argv (no shell). Raises ``ValueError`` listing the problems if it is not valid."""
        problems = self.validate()
        if problems:
            raise ValueError("; ".join(problems))
        return self._build()
