"""BigEarthNet-S2 dataset statistics for the Dataset Explorer tab.

Computes class distributions, co-occurrence, and split sizes from the
metadata.parquet file when available. Falls back to hardcoded constants
derived from the official BigEarthNet-S2 v2.0 release when the file is
not reachable (e.g. running the dashboard away from the cluster).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.bigearthnet_classes import CLASSES

# ── Official BigEarthNet-S2 v2.0 class labels ────────────────────────────────
_AGRICULTURE = "Land principally occupied by agriculture"

CLASS_NAMES = list(CLASSES)   # single source of truth: the dataset definition

# Approximate sample counts per class in BigEarthNet-S2 v2.0 (train split)
# Source: official BigEarthNet statistics
_APPROX_TRAIN_COUNTS = {
    "Urban fabric": 12_200,
    "Industrial or commercial units": 4_800,
    "Arable land": 57_000,
    "Permanent crops": 14_500,
    "Pastures": 23_500,
    "Complex cultivation patterns": 33_000,
    _AGRICULTURE: 3_800,
    "Agro-forestry areas": 11_200,
    "Broad-leaved forest": 40_000,
    "Coniferous forest": 48_000,
    "Mixed forest": 28_000,
    "Natural grassland and sparsely vegetated areas": 20_000,
    "Moors, heathland and sclerophyllous vegetation": 15_500,
    "Transitional woodland, shrub": 23_000,
    "Beaches, dunes, sands": 3_200,
    "Inland wetlands": 5_600,
    "Coastal wetlands": 2_100,
    "Inland waters": 13_500,
    "Marine waters": 8_400,
}

SPLIT_SIZES = {"train": 237_871, "val": 122_342, "test": 119_825}


# The metadata stores one class under its full CORINE name; CLASS_NAMES abbreviates
# it. Without this alias that class counts as 0 (name mismatch) in every parquet
# count — the per-class support and the Overview treemap.
_LABEL_ALIASES = {
    "Land principally occupied by agriculture, with significant areas of natural vegetation":
        _AGRICULTURE,
}


def _canon_label(lbl: str) -> str:
    return _LABEL_ALIASES.get(lbl, lbl)


def class_distribution_approximate() -> pd.DataFrame:
    """Return approximate class distribution (hardcoded from official stats)."""
    return pd.DataFrame([
        {"class": cls, "train_count": _APPROX_TRAIN_COUNTS.get(cls, 0)}
        for cls in CLASS_NAMES
    ])


def patch_folder(root: Path, patch_id: str) -> Path:
    """``root/scene_id/patch_id``, where the scene is the patch without its row and column."""
    return Path(root) / "_".join(patch_id.rsplit("_", 2)[:-2]) / patch_id


def load_rgb_image(root: Path, patch_id: str) -> "np.ndarray | None":
    """Load a patch's RGB proxy (B04, B03, B02) as an (H, W, 3) uint8 array.

    Applies a percentile stretch for display (Sentinel-2 reflectance is dark
    by default). Returns None if the TIF files are not reachable.
    """
    patch_dir = patch_folder(root, patch_id)
    if not patch_dir.exists():
        return None

    bands = []
    for band in ("B04", "B03", "B02"):
        tif = patch_dir / f"{patch_id}_{band}.tif"
        if not tif.exists():
            return None
        try:                                     # one band per file, not compressed: Pillow reads it
            with Image.open(tif) as src:
                bands.append(np.asarray(src).astype(np.float32))
        except (OSError, ValueError):
            return None

    img = np.stack(bands, axis=-1)
    # Percentile stretch per image for visibility (2nd–98th percentile)
    lo, hi = np.percentile(img, 2), np.percentile(img, 98)
    if hi <= lo:
        hi = lo + 1.0
    img = np.clip((img - lo) / (hi - lo), 0, 1)
    return (img * 255).astype(np.uint8)


def class_gallery_index(parquet_path: Path | str) -> tuple[float, list[tuple[str, int, float, str, list[str]]]]:
    """One example patch per class and the class statistics, in a SINGLE pass over the parquet
    (``find_example_patches`` re-reads it per class: too slow for 19).

    Returns ``(avg_labels_per_patch, items)``; each item is ``(class_name, count, pct_of_train_patches,
    patch_id, all_labels_of_the_patch)`` for the classes that have a patch. The task is multi-label,
    so each example patch carries several classes. No image is read: ``load_rgb_image`` does that.
    """
    try:
        df = pd.read_parquet(str(parquet_path), columns=["patch_id", "labels", "split"])
    except Exception:
        return 0.0, []
    df = df[df["split"] == "train"]
    n_train = max(len(df), 1)
    first_pid: dict[str, str] = {}
    first_labels: dict[str, list[str]] = {}
    counts: dict[str, int] = {c: 0 for c in CLASS_NAMES}
    total_label_occurrences = 0
    for pid, arr in zip(df["patch_id"], df["labels"]):
        if arr is None:
            continue
        # Canonicalise so abbreviated CLASS_NAMES match the metadata's full CORINE
        # names; otherwise that class never gets an example and the gallery is 18/19.
        labs = [_canon_label(x) for x in arr]
        total_label_occurrences += len(labs)
        for c in labs:
            if c in counts:
                counts[c] += 1
        # Assign this patch as the example for at most ONE class that still needs
        # one, so each class shows a DISTINCT image (patches are multi-label, so
        # reusing a patch would make different classes look like duplicates).
        for c in labs:
            if c in counts and c not in first_pid:
                first_pid[c] = pid
                first_labels[c] = labs
                break
    items = [(c, counts[c], counts[c] / n_train * 100, first_pid[c], first_labels[c])
             for c in CLASS_NAMES if first_pid.get(c)]
    return total_label_occurrences / n_train, items
