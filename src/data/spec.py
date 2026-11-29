"""DatasetSpec — everything the framework needs to know about one dataset.

Each supported dataset is described once by a :class:`DatasetSpec` and registered
in :mod:`src.data.registry`. The trainers, the builder, the evaluation script and
the benchmark ask the spec (class names, input channels, task type, how to read a
split) instead of assuming BigEarthNet, so adding a dataset means writing a spec
and a reader — not touching the training code (open/closed principle).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch.utils.data import Dataset

from src.training.tasks import TASKS, Task, get_task

#: (data_cfg, split, transform) → torch Dataset yielding (image, float target (C,)).
DatasetFactory = Callable[[dict, str, Callable | None], Dataset]
#: split → transform for that split ("train" augments, the others evaluate).
TransformFactory = Callable[[str], Callable]
#: (data_cfg, split) → (positives per class (C,), number of samples).
ClassCounter = Callable[[dict, str], "tuple[torch.Tensor, int]"]
#: data_cfg → function that reads one image file as the array the dataset hands to its
#: transform (uint8 HWC/HW). Enables ``paravit predict``; None = single files make no sense.
ImageReaderFactory = Callable[[dict], Callable]
#: data_cfg → classes of each auxiliary softmax head the dataset appends to its target
#: (empty tuple when the option is off). The task adds their loss; see ``MultiClassTask``.
AuxHeadsFactory = Callable[[dict], "tuple[int, ...]"]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    description: str
    classes: tuple[str, ...]
    task: str                       # 'multilabel' | 'binary' | 'multiclass'
    in_channels: int
    required_keys: tuple[str, ...]  # data.* keys the config must provide
    build: DatasetFactory
    transforms: TransformFactory
    class_counts: ClassCounter | None = None   # enables training.pos_weight: auto
    ordinal: bool = False   # ordered classes (a grade): adds the QWK metric (multiclass)
    image_reader: ImageReaderFactory | None = None   # enables `paravit predict` on loose files
    aux_heads: AuxHeadsFactory | None = None   # optional auxiliary targets (opt-in by data_cfg)

    def __post_init__(self):
        if not self.name or self.name != self.name.lower():
            raise ValueError(f"dataset name {self.name!r} must be lowercase "
                             f"(configs are matched case-insensitively)")
        if self.task not in TASKS:
            raise ValueError(f"{self.name}: unknown task {self.task!r}; "
                             f"available: {sorted(TASKS)}")
        if self.task == "binary" and len(self.classes) != 1:
            raise ValueError(f"{self.name}: a binary task has exactly one (positive) "
                             f"class, got {len(self.classes)}")
        if self.task == "multiclass" and len(self.classes) < 2:
            raise ValueError(f"{self.name}: a multiclass task needs at least 2 classes")
        if self.in_channels < 1:
            raise ValueError(f"{self.name}: in_channels must be >= 1")
        if self.ordinal and self.task != "multiclass":
            raise ValueError(f"{self.name}: ordinal classes need a multiclass task, "
                             f"got {self.task!r}")

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def aux_sizes(self, data_cfg: dict | None = None) -> tuple[int, ...]:
        """Classes of each auxiliary head requested by ``data_cfg`` (``()`` if none)."""
        if self.aux_heads is None or data_cfg is None:
            return ()
        return tuple(self.aux_heads(data_cfg))

    def head_outputs(self, data_cfg: dict | None = None) -> int:
        """Outputs of the model's head: the classes plus the auxiliary ones."""
        return self.num_classes + sum(self.aux_sizes(data_cfg))

    def make_task(self, cfg: dict | None = None) -> Task:
        """The task of this dataset. With the full config (``cfg``) it also includes the
        auxiliary heads the data section asks for, weighted by ``training.aux_weight``."""
        aux = self.aux_sizes((cfg or {}).get("data"))
        weight = float(((cfg or {}).get("training") or {}).get("aux_weight", 0.5))
        return get_task(self.task, ordinal=self.ordinal, aux_sizes=aux, aux_weight=weight,
                        num_main=self.num_classes)

    def dataset(self, data_cfg: dict, split: str) -> Dataset:
        """The ``split`` ('train' | 'val' | 'test') with its default transforms."""
        return self.build(data_cfg, split, self.transforms(split))
