"""Which biopsy each sample of the Grad-CAM panel is, and where its original image lives (PANDA).

The monitor stores the position of each sample inside the *validation partition*
(``monitor_set.npz``: ``indices``), not its id. This module rebuilds that partition's order the
way ``PandaDataset`` does (``src/data/panda.py``: ``train.csv`` joined with the splits CSV, only
the ``val`` split, the centres of ``data.providers.val`` if any, sorted by ``image_id``) so a
position gives a biopsy, and finds its mosaic on this machine through the machine profiles.
Pure: no torch (the web never imports it), so the constants of ``src.data.panda`` are repeated
here and a test checks that they and the order still match the Dataset's.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.explore.data_paths import dataset_root

DATASET = "panda"
DEFAULT_MOSAIC_DIR = "mosaics_l1_16x256"      # DEFAULT_MOSAIC_DIR of src/data/panda.py
MOSAIC_EXT = ".jpg"                           # MOSAIC_EXT of src/data/panda.py
DEFAULT_SPLITS = "splits.csv"


@dataclass(frozen=True)
class Biopsy:
    image_id: str
    grade: int | None
    gleason: str | None
    provider: str | None


def _under(root: Path, name: Any, default: str) -> Path:
    """``name`` as ``PandaDataset`` reads it: relative to ``root``, or absolute; ``default`` if empty."""
    if not name:
        return root / default
    path = Path(str(name)).expanduser()
    return path if path.is_absolute() else root / path


def _text(value: Any) -> str | None:
    return None if value is None or pd.isna(value) else str(value)


def _providers(data_cfg: dict, split: str) -> list[str] | None:
    cfg = data_cfg.get("providers")
    centres = cfg.get(split) if isinstance(cfg, dict) else None
    if isinstance(centres, str):
        centres = [centres]
    return [str(c) for c in centres] if isinstance(centres, (list, tuple)) and centres else None


def splits_file(root: Path, data_cfg: dict) -> Path:
    """The splits CSV of the run (``data.splits``, ``splits.csv`` by default). A path of another
    machine, or anonymised in the manifest (``<data_root:panda>/x.csv``, ``<abs>/x.csv``), is
    taken as its file name under ``root``."""
    name = data_cfg.get("splits")
    if not name:
        return root / DEFAULT_SPLITS
    path = _under(root, name, DEFAULT_SPLITS)
    if str(name).startswith("<") or (Path(str(name)).is_absolute() and not path.is_file()):
        return root / Path(str(name)).name
    return path


def val_partition(root: Path, data_cfg: dict) -> list[Biopsy] | None:
    """The biopsies of the validation split in the order of ``PandaDataset``, or None if the
    CSVs are not readable. ``data_cfg`` is the run's ``data`` section (may be empty)."""
    try:
        labels = pd.read_csv(root / "train.csv")
        splits = pd.read_csv(splits_file(root, data_cfg))
        meta = labels.merge(splits, on="image_id")
        meta = meta[meta["split"] == "val"]
        providers = _providers(data_cfg, "val")
        if providers is not None:
            meta = meta[meta["data_provider"].isin(providers)]
        meta = meta.sort_values("image_id", ignore_index=True)
    except (OSError, KeyError, ValueError, pd.errors.ParserError):
        return None
    gleason = meta["gleason_score"] if "gleason_score" in meta else [None] * len(meta)
    provider = meta["data_provider"] if "data_provider" in meta else [None] * len(meta)
    grade = meta["isup_grade"] if "isup_grade" in meta else [None] * len(meta)
    return [Biopsy(str(i), None if pd.isna(u) else int(u), _text(g), _text(p))
            for i, u, g, p in zip(meta["image_id"], grade, gleason, provider)]


def mosaic_path(root: Path, data_cfg: dict, image_id: str) -> Path | None:
    """The mosaic of ``image_id`` if it exists here. The id comes from the dataset CSV, but a
    value with a separator is refused anyway: only a file name is ever joined to the folder."""
    if not image_id or Path(image_id).name != image_id:
        return None
    name = str(data_cfg.get("mosaics") or "")
    folder = _under(root, None if name.startswith("<") else name, DEFAULT_MOSAIC_DIR)
    if not folder.is_dir():             # an absolute path of another machine: the profile's root
        folder = root / (Path(str(data_cfg.get("mosaics") or DEFAULT_MOSAIC_DIR)).name)
    path = folder / f"{image_id}{MOSAIC_EXT}"
    return path if path.is_file() else None


def panda_root() -> Path | None:
    return dataset_root(DATASET)
