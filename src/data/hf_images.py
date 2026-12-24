"""Ficha (``DatasetSpec``) y lector de los datasets traídos de Hugging Face (``src/data/hf_store.py``).

La ficha sale de su ``meta.json``, no de este fichero: vale para cualquiera de ellos. Claves de ``data`` en la config:

* ``root``: la carpeta de todos ellos (``data_roots.huggingface`` del perfil de máquina).
* ``image_size`` (224): lado de la imagen que recibe la red. La imagen se ajusta entera a un cuadrado, sin recortar.
* ``crop`` (1.0): en entrenamiento, parte mínima de la imagen que se toma, al azar (0.7: entre el 70 % y toda).
* ``hflip`` (false): en entrenamiento, voltear la mitad en horizontal. No vale si izquierda y derecha significan algo.
"""
from __future__ import annotations

import io
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from src.data import hf_store
from src.data.image_io import convert_8bit
from src.data.spec import DatasetSpec

DEFAULT_IMAGE_SIZE = 224
_TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def _square(image: Image.Image, side: int, box: tuple[float, float, float, float] | None = None) -> np.ndarray:
    return np.array(image.resize((side, side), Image.Resampling.BICUBIC, box=box))


def _random_box(width: int, height: int, smallest: float) -> tuple[float, float, float, float]:
    """A window with between ``smallest`` and all of the area, of the shape of the image or up to a third longer."""
    area, stretch, x, y = torch.rand(4).tolist()
    share = smallest + (1 - smallest) * area
    ratio = math.exp((2 * stretch - 1) * math.log(4 / 3) / 2)
    w = min(width, width * math.sqrt(share) * ratio)
    h = min(height, height * math.sqrt(share) / ratio)
    left, top = (width - w) * x, (height - h) * y
    return left, top, min(left + w, width), min(top + h, height)


class HubImages(Dataset):
    """One split of a dataset brought from Hugging Face."""

    def __init__(self, folder: Path, split: str, n_classes: int, transform=None, *, image_size: int = DEFAULT_IMAGE_SIZE,
                 crop: float = 1.0, hflip: bool = False):
        index = hf_store.read_index(folder)
        self.path, self.transform, self.image_size = folder / hf_store.IMAGES, transform, image_size
        self.crop, self.hflip = crop, hflip
        self.rows, self.offsets = index.rows(split), index.offsets
        labels = torch.as_tensor(index.labels[self.rows])
        self.targets = labels.float() if labels.ndim == 2 else torch.nn.functional.one_hot(labels.long(), n_classes).float()
        self._file: tuple[int, int] | None = None               # (process, descriptor)

    def __getstate__(self):
        return {**self.__dict__, "_file": None}                 # a descriptor does not travel to another process

    def __len__(self) -> int:
        return len(self.rows)

    def _bytes(self, row: int) -> bytes:
        if self._file is None or self._file[0] != os.getpid():
            self._file = (os.getpid(), os.open(self.path, os.O_RDONLY))
        start, end = int(self.offsets[row]), int(self.offsets[row + 1])
        return os.pread(self._file[1], end - start, start)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(io.BytesIO(self._bytes(int(self.rows[idx])))) as img:
            image = img.convert("RGB")
        array = _square(image, self.image_size, _random_box(*image.size, self.crop) if self.crop < 1 else None)
        if self.hflip and torch.rand(()).item() < 0.5:
            array = array[:, ::-1]
        array = np.ascontiguousarray(array)
        return (self.transform(array) if self.transform is not None else torch.from_numpy(array)), self.targets[idx]


def _number(data_cfg: dict, key: str, default: float, low: float, high: float) -> float:
    value = data_cfg.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"data.{key} must be a number from {low} to {high}, got {value!r}")
    return value


def _image_size(data_cfg: dict) -> int:
    return int(_number(data_cfg, "image_size", DEFAULT_IMAGE_SIZE, 16, 2048))


def _loose_image(path: str | Path, side: int) -> np.ndarray:
    with Image.open(path) as img:
        return _square(hf_store.reduced(convert_8bit(ImageOps.exif_transpose(img), "RGB")), side)     # as those it learnt from


def spec_of(name: str, root: str | Path | None = None) -> DatasetSpec:
    """The spec of a dataset that is on this machine. ``ValueError`` if it is not."""
    meta = hf_store.read_meta(name, root)
    if meta is None:
        raise ValueError(f"dataset {name!r} is not on this machine: download it from the web (Datasets > Explore) "
                         f"or with `paravit download hub <owner/name>`")
    n = len(meta.classes)

    def folder(data_cfg: dict) -> Path:
        return Path(data_cfg["root"]).expanduser() / name

    def build(data_cfg: dict, split: str, transform) -> HubImages:
        hflip = data_cfg.get("hflip", False)
        if not isinstance(hflip, bool):
            raise ValueError(f"data.hflip must be true or false, got {hflip!r}")
        train = split == "train"
        crop = _number(data_cfg, "crop", 1.0, 0.05, 1.0)
        return HubImages(folder(data_cfg), split, n, transform, image_size=_image_size(data_cfg),
                         crop=crop if train else 1.0, hflip=hflip and train)

    def class_counts(data_cfg: dict, split: str = "train") -> tuple[torch.Tensor, int]:
        index = hf_store.read_index(folder(data_cfg))
        return torch.as_tensor(hf_store.class_counts(index, split, n), dtype=torch.float32), len(index.rows(split))

    return DatasetSpec(
        name=name, description=f"{meta.id} (Hugging Face)", classes=meta.classes, task=meta.task, in_channels=3,
        required_keys=("root",), build=build, transforms=lambda split: _TRANSFORM, class_counts=class_counts,
        image_reader=lambda data_cfg: (lambda path: _loose_image(path, _image_size(data_cfg))))
