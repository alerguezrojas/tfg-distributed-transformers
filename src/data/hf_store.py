"""Datasets traídos de Hugging Face: dónde están y qué dice su ficha, sin torch.

``src/explore/hub_fetch.py`` convierte cada uno en una carpeta de ``data_roots.huggingface``::

    hf_<autor>_<nombre>/
        meta.json      de dónde viene (id, revisión, licencia), clases, particiones y avisos
        images.bin     las imágenes seguidas (JPEG o PNG, lado corto de 256 px como mucho)
        index.npz      offsets (N+1), labels (N, o N x C si hay varias por imagen) y split (0 train, 1 val, 2 test, 3 fuera)

Un solo fichero de imágenes en vez de uno por imagen: se lee por posición, no gasta inodos y se copia deprisa.
No hay lista de estos datasets en el código: los que existen son las carpetas de esta máquina.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.data.cards import DatasetCard

PREFIX = "hf_"
FAMILY_KEY = "huggingface"            # one data_roots entry serves them all
META, IMAGES, INDEX = "meta.json", "images.bin", "index.npz"
VERSION = 1
SPLITS = ("train", "val", "test")
LEFT_OUT = 3                          # a repeated image, when the splits were made again
STORED_SIDE = 256                     # short side, at most, of the images kept
_NAME = re.compile(r"hf_[a-z0-9_]{1,110}")


@dataclass(frozen=True)
class Meta:
    name: str
    id: str                                      # owner/name on Hugging Face
    revision: str
    config: str
    column: str                                  # the column that is the class
    task: str                                    # multiclass | multilabel
    classes: tuple[str, ...]
    license: str
    splits: dict[str, int]
    made: tuple[str, ...] = ()                   # splits its author does not publish, taken from train
    remade: dict[str, list[int]] = field(default_factory=dict)   # its author's splits set aside: [images also in train, images]
    grouped_by: str = ""                         # column whose images stay together in the splits made here
    ungrouped: str = ""                          # column that should have been that one, but has too few groups
    absent: dict[str, list[str]] = field(default_factory=dict)   # classes without images in a split
    copies: dict[str, int] = field(default_factory=dict)   # images of val/test whose very same file is in train
    shared: dict[str, int] = field(default_factory=dict)   # images of val/test of a group that is also in train
    skipped: dict[str, int] = field(default_factory=dict)  # unlabelled | unreadable | repeated
    partial: bool = False                        # Hugging Face only prepares the first part of it
    downloaded: str = ""

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.id}"


def reduced(image):
    """A Pillow image as it is kept: a short side of 256 px at most."""
    scale = STORED_SIDE / min(image.size)
    if scale >= 1:
        return image
    return image.resize(tuple(max(STORED_SIDE, round(x * scale)) for x in image.size), 1)      # 1: Lanczos


def is_hub(name: str) -> bool:
    return _NAME.fullmatch(name) is not None


def slug(dataset: str, column: str = "") -> str:
    """``marmal88/skin_cancer`` -> ``hf_marmal88_skin_cancer``; ``column`` only when it is not its usual class."""
    def plain(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")

    return (PREFIX + plain(dataset))[:80] + (f"__{plain(column)[:28]}" if column else "")


def root_folder() -> Path | None:
    """``data_roots.huggingface`` of the active profile, whether it exists or not."""
    from src.explore.data_paths import active_dataset_folder
    return active_dataset_folder(FAMILY_KEY)


@lru_cache(maxsize=64)
def _read(path: Path, _mtime: int) -> Meta | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.pop("version") != VERSION:
            return None
        for key in ("classes", "made"):
            raw[key] = tuple(raw[key])
        return Meta(**raw)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def read_meta(name: str, root: Path | str | None = None) -> Meta | None:
    """The card of a dataset that is on this machine; ``None`` if it is not (or cannot be read)."""
    folder = Path(root).expanduser() if root else root_folder()
    if folder is None or not is_hub(name):
        return None
    try:
        # Looked up among the folders there are: no path is ever built from a name that comes from outside.
        path = next((f / META for f in folder.iterdir() if f.name == name), None)
        return _read(path, path.stat().st_mtime_ns) if path else None
    except OSError:
        return None


def names(root: Path | str | None = None) -> list[str]:
    """The ones on this machine."""
    folder = Path(root).expanduser() if root else root_folder()
    if folder is None or not folder.is_dir():
        return []
    return sorted(f.parent.name for f in folder.glob(f"{PREFIX}*/{META}") if read_meta(f.parent.name, folder))


def card(name: str) -> DatasetCard | None:
    meta = read_meta(name)
    if meta is None:
        return None
    return DatasetCard(name, "image", tuple((s, meta.splits[s]) for s in SPLITS if meta.splits.get(s)),
                       license=meta.license or None, source=f"Hugging Face, {meta.id}", url=meta.url, primary_metric="f1",
                       in_memory=True)            # one packed file of small images: 1300 to 1900 img/s with 4 workers (16 cores, 24/12/2026)


@dataclass(frozen=True)
class Index:
    offsets: np.ndarray
    labels: np.ndarray
    split: np.ndarray

    def rows(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split == SPLITS.index(split))


def read_index(folder: Path) -> Index:
    with np.load(folder / INDEX) as data:
        return Index(data["offsets"], data["labels"], data["split"])


def class_counts(index: Index, split: str, n_classes: int) -> np.ndarray:
    """Images of each class in a split (positives, if an image can have several)."""
    labels = index.labels[index.rows(split)]
    if labels.ndim == 2:
        return labels.sum(axis=0, dtype=np.int64)
    return np.bincount(labels.astype(np.int64), minlength=n_classes)


def read_image(folder: Path, index: Index, row: int) -> bytes:
    """The file of one image, as it was kept."""
    start, end = int(index.offsets[row]), int(index.offsets[row + 1])
    with open(folder / IMAGES, "rb") as f:
        f.seek(start)
        return f.read(end - start)
