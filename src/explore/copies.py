"""Copias entre particiones de los datasets de esta máquina, y el informe que enseña la web (sin torch).

``scan`` lee las imágenes y las compara (``src/analysis/copies.py``); ``report`` devuelve lo guardado en
``copies.json``, que va en el repositorio para que la página del dataset lo tenga aunque los datos no estén.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.analysis.copies import FRAMED, SLIDES, find_copies, summarise
from src.explore.dataset_local import SPLIT_ORDER, medmnist_flag

REPORT = Path(__file__).with_name("copies.json")
SLIDE_SIDE = 64
_BACKGROUND = 215        # por encima de este gris no hay tejido


class NotSupported(ValueError):
    """Un dataset cuyas copias no se saben buscar, o sin sus imágenes en esta máquina."""


def slide_thumbnail(path: Path) -> np.ndarray:
    """La biopsia entera recortada al tejido y llevada a 64 × 64 (sin conservar la proporción)."""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        a = tif.series[0].levels[-1].asarray()
    a = np.where(a.max(axis=2, keepdims=True) < 5, 255, a).astype(np.uint8)     # relleno negro
    tissue = a.min(axis=2) < _BACKGROUND
    rows, cols = np.flatnonzero(tissue.mean(axis=1) > 0.01), np.flatnonzero(tissue.mean(axis=0) > 0.01)
    if len(rows) and len(cols):
        a = a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return np.asarray(Image.fromarray(a).resize((SLIDE_SIDE, SLIDE_SIDE), Image.Resampling.BOX))


def _medmnist(npz: Path):
    with np.load(npz) as data:
        parts = [s for s in SPLIT_ORDER if f"{s}_images" in data.files]
        images = [data[f"{s}_images"] for s in parts]
        labels = [data[f"{s}_labels"] for s in parts]
    split = np.concatenate([[s] * len(x) for s, x in zip(parts, images)])
    ids = [i for x in images for i in range(len(x))]            # la posición dentro de su partición
    return np.concatenate(images), split, np.concatenate(labels), ids


def _panda(root: Path):
    meta = pd.read_csv(root / "splits.csv").merge(pd.read_csv(root / "train.csv"), on="image_id")
    paths = [root / "train_images" / f"{Path(str(i)).name}.tiff" for i in meta["image_id"]]
    with ThreadPoolExecutor(6) as pool:
        images = np.stack(list(pool.map(slide_thumbnail, paths)))
    return images, meta["split"].to_numpy(str), meta["isup_grade"].to_numpy(), meta["image_id"].tolist()


def scan(name: str, root: Path) -> dict:
    """Busca las copias de ``name`` en ``root`` y las resume como se guardan en ``copies.json``."""
    if name.startswith("medmnist_") and (npz := root / f"{medmnist_flag(name)}.npz").is_file():
        (images, split, labels, ids), rule = _medmnist(npz), FRAMED
    elif name == "panda" and (root / "train_images").is_dir():
        (images, split, labels, ids), rule = _panda(root), SLIDES
    else:
        raise NotSupported(f"{name}: copies can only be searched in MedMNIST and PANDA, with their images here")
    found = summarise(find_copies(images, rule), split, labels)
    return {"groups": found.groups, "different_label": found.different_label,
            "splits": {s: {"n": c.n, "copies": c.copies, "in_train": [ids[i] for i in c.in_train]}
                       for s, c in found.splits.items()}}


def report(name: str, path: Path = REPORT) -> dict | None:
    """Lo guardado de ``name``, o None si no se ha buscado."""
    try:
        return json.loads(path.read_text(encoding="utf-8")).get(name)
    except FileNotFoundError:
        return None


def save(name: str, found: dict, path: Path = REPORT) -> None:
    saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    saved[name] = found
    rows = [f" {json.dumps(k)}: {json.dumps(saved[k])}" for k in sorted(saved)]      # un dataset por línea
    path.write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf-8")
