"""Qué hay ya descargado en esta máquina, sin torch."""
from __future__ import annotations

import os
from pathlib import Path

from src.data.cards import CARDS
from src.explore import dataset_local
from src.explore.data_paths import active_dataset_folder

WEIGHTS = "model.safetensors"        # the file timm looks for first
_PREFIX = "models--timm--"
FAMILY = "medmnist_"
#: Size of each file at 28 px (Zenodo, record 10519652).
DATASET_BYTES = {
    "medmnist_breast": 559_580, "medmnist_derma": 19_725_078, "medmnist_path": 205_615_438,
    "medmnist_chest": 82_802_576, "medmnist_pneumonia": 4_170_669, "medmnist_retina": 3_291_041,
    "medmnist_blood": 35_461_855, "medmnist_oct": 54_938_180, "medmnist_tissue": 124_962_739,
    "medmnist_organa": 38_247_708, "medmnist_organc": 15_526_411, "medmnist_organs": 16_528_359,
}


def hub_cache() -> Path:
    """The folder where Hugging Face (and so timm) keeps the weights."""
    from huggingface_hub import constants
    return Path(constants.HF_HUB_CACHE)


def downloaded_models(cache: Path | None = None) -> set[str]:
    """Names (with their tag) of the timm weights already here."""
    base = cache or hub_cache()
    if not base.is_dir():
        return set()
    return {d.name.removeprefix(_PREFIX) for d in base.glob(f"{_PREFIX}*") if any(f.is_file() for f in d.glob(f"snapshots/*/{WEIGHTS}"))}


def downloadable_datasets() -> list[str]:
    return [name for name in CARDS if name in DATASET_BYTES]


def dataset_folder(name: str, environ=None, machines_dir: Path | None = None) -> Path | None:
    """The folder where this machine reads ``name`` from when it trains, whether it exists or not;
    ``None`` if its profile does not say. It is the only place a download may write to: another
    profile's folder may exist here and still not be the one the training opens."""
    return active_dataset_folder(name, environ, machines_dir)


def dataset_here(name: str, environ=None, machines_dir: Path | None = None) -> bool:
    folder = dataset_folder(name, environ, machines_dir)
    return dataset_local.available(name, dataset_local.Layout(root=folder))


def free_bytes(folder: Path) -> int:
    """Free space where ``folder`` is (or will be)."""
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    stat = os.statvfs(folder)
    return stat.f_bavail * stat.f_frsize
