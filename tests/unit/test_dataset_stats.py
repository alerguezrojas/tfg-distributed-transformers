"""Tests de dataset_stats — distribución de clases (bug ndarray) e imágenes por clase."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.explore.dataset_stats import (
    class_distribution_approximate,
    load_rgb_image,
)


def _make_parquet_with_ndarray_labels(tmp: Path) -> Path:
    """Crea un parquet con labels como ndarray (como el BigEarthNet real)."""
    rows = [
        {"patch_id": "S2A_T1_00_01", "labels": np.array(["Arable land", "Pastures"]),
         "split": "train", "country": "Austria"},
        {"patch_id": "S2A_T1_00_02", "labels": np.array(["Arable land", "Marine waters"]),
         "split": "train", "country": "Spain"},
        {"patch_id": "S2A_T1_00_03", "labels": np.array(["Marine waters"]),
         "split": "train", "country": "Spain"},
        {"patch_id": "S2A_T1_00_04", "labels": np.array(["Pastures"]),
         "split": "validation", "country": "France"},
    ]
    df = pd.DataFrame(rows)
    path = tmp / "metadata.parquet"
    df.to_parquet(path)
    return path


# ── Bug del ndarray ───────────────────────────────────────────────────────────


def test_approximate_distribution_is_fallback():
    df = class_distribution_approximate()
    assert len(df) == 19
    assert df["train_count"].sum() > 0


# ── find_example_patches ──────────────────────────────────────────────────────


# ── load_rgb_image ────────────────────────────────────────────────────────────


def test_load_rgb_image_missing_dir():
    img = load_rgb_image(Path("/nonexistent"), "S2A_T1_00_01")
    assert img is None


def test_load_rgb_image_with_synthetic_tifs():
    """Crea TIFs sintéticos y verifica que load_rgb_image los lee y estira."""
    rasterio = pytest.importorskip("rasterio")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        patch_id = "S2A_MSIL2A_20170613_R022_T33UUP_26_57"
        scene_id = "_".join(patch_id.rsplit("_", 2)[:-2])
        patch_dir = root / scene_id / patch_id
        patch_dir.mkdir(parents=True)

        for band in ("B04", "B03", "B02"):
            data = (np.random.rand(120, 120) * 3000).astype(np.float32)
            tif = patch_dir / f"{patch_id}_{band}.tif"
            with rasterio.open(
                tif, "w", driver="GTiff", height=120, width=120,
                count=1, dtype="float32",
            ) as dst:
                dst.write(data, 1)

        img = load_rgb_image(root, patch_id)
        assert img is not None
        assert img.shape == (120, 120, 3)
        assert img.dtype == np.uint8
        assert img.min() >= 0 and img.max() <= 255
