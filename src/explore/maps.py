"""El mapa de un dataset visto por una red preentrenada (docs/diseno_mapa.md): qué se guarda y dónde. Sin torch.

Un fichero por dataset, ``jobs/maps/saved/<dataset>.npz``, con el último que se hizo: se puede borrar y volver a hacer.
Lleva también las miniaturas, para poder verlo en un equipo sin las imágenes."""
from __future__ import annotations

import io
import json
import os
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.explore.dataset_local import SPLIT_ORDER

VERSION = 1
FOLDER = "saved"
THUMB_SIDE = 96
_QUALITY = 78
_ARRAYS = ("split", "index", "labels", "xyz", "near", "share", "guess", "agree", "far")


@dataclass(frozen=True)
class About:
    dataset: str
    network: str
    made: float                     # time.time()
    task: str
    ordinal: bool
    classes: tuple[str, ...]
    totals: dict[str, int]          # images of each split in the dataset, not only the ones looked at
    kept: float                     # share of the differences that the three axes keep
    stamp: tuple[int, int] | None   # size and date of the file that says what the dataset has


@dataclass(frozen=True)
class SavedMap:
    about: About
    split: np.ndarray               # (N,) position in SPLIT_ORDER
    index: np.ndarray               # (N,) position of the image in its split
    labels: np.ndarray              # (N, C) 0/1
    xyz: np.ndarray                 # (N, 3)
    near: np.ndarray                # (N, K), and the rest of src/analysis/dataset_map.Seen
    share: np.ndarray
    guess: np.ndarray
    agree: np.ndarray
    far: np.ndarray
    jpegs: np.ndarray               # the thumbnails, one after another
    ends: np.ndarray                # (N,) where each one ends

    def of(self, split: str) -> np.ndarray:
        """Positions of the images of a split."""
        return np.flatnonzero(self.split == SPLIT_ORDER.index(split))

    def thumbnail(self, i: int) -> bytes:
        return self.jpegs[int(self.ends[i - 1]) if i else 0:int(self.ends[i])].tobytes()


def path_of(dataset: str, folder: Path) -> Path:
    """``dataset`` has been found in the registry; only its bare name is joined to the folder."""
    return Path(folder) / FOLDER / f"{Path(dataset).name}.npz"


def stamp_of(key_file: Path | None) -> tuple[int, int] | None:
    try:
        st = key_file.stat() if key_file else None
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns) if st else None


def jpeg(thumb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(thumb).save(buf, format="JPEG", quality=_QUALITY)
    return buf.getvalue()


def save(path: Path, found: SavedMap) -> None:
    """Whole or not at all: the previous one stays until this one is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    about = np.frombuffer(json.dumps({**asdict(found.about), "version": VERSION}).encode(), dtype=np.uint8)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, about=about, jpegs=found.jpegs, ends=found.ends, **{k: getattr(found, k) for k in _ARRAYS})
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load(path: Path) -> SavedMap | None:
    """``None`` if there is none, it is damaged or it is of another version."""
    try:
        with np.load(path, allow_pickle=False) as data:
            about = json.loads(data["about"].tobytes())
            if about.pop("version", None) != VERSION:
                return None
            about["classes"] = tuple(about["classes"])
            about["stamp"] = tuple(about["stamp"]) if about["stamp"] else None
            return SavedMap(About(**about), jpegs=data["jpegs"], ends=data["ends"], **{k: data[k] for k in _ARRAYS})
    except (OSError, EOFError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return None
