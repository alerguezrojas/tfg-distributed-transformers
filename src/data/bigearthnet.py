"""BigEarthNet-S2 v2.0 — Sentinel-2 patches, 19 CORINE classes, multi-label.

Reads the RGB proxy bands (B04/B03/B02) of each patch and the labels/splits from
``metadata.parquet``. Registered in the dataset registry as ``bigearthnet`` (the
default when a config has no ``data.name``). Details: docs/datasets/bigearthnet.md.
"""
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from src.data.registry import register_dataset
from src.data.spec import DatasetSpec

from src.data.bigearthnet_classes import CLASS_TO_IDX, CLASSES, RGB_BANDS, SPLIT_MAP


class BigEarthNetDataset(Dataset):
    """PyTorch Dataset for BigEarthNet-S2 v2.0.

    Loads RGB patches (B04, B03, B02 bands) and multi-label targets.
    Labels and splits are read from the metadata.parquet file.
    Directory structure: root/scene_id/patch_id/*.tif
    """

    def __init__(
        self,
        root: str,
        metadata_path: str,
        split: str = "train",
        transform=None,
    ):
        """
        Args:
            root: Path to the BigEarthNet-S2 root directory.
            metadata_path: Path to the metadata.parquet file.
            split: One of 'train', 'val', 'test'.
            transform: Optional torchvision transforms to apply to each image.
        """
        self.root = Path(root)
        self.transform = transform

        parquet_split = SPLIT_MAP[split]
        df = pd.read_parquet(metadata_path)
        df = df[df["split"] == parquet_split].reset_index(drop=True)

        self.patch_ids = df["patch_id"].tolist()
        self.labels_list = df["labels"].tolist()

    def _get_patch_dir(self, patch_id: str) -> Path:
        """Resolve patch directory from patch_id (two-level structure).

        patch_id format: S2X_MSIL2A_<date>_<orbit>_<tile>_<row>_<col>
        scene_id is patch_id without the last two parts (_row_col).
        """
        scene_id = "_".join(patch_id.rsplit("_", 2)[:-2])
        return self.root / scene_id / patch_id

    def _load_image(self, patch_dir: Path) -> np.ndarray:
        """Load and stack RGB bands from TIF files into a (H, W, 3) array."""
        bands = []
        for band in RGB_BANDS:
            tif_path = patch_dir / f"{patch_dir.name}_{band}.tif"
            with rasterio.open(tif_path) as src:
                bands.append(src.read(1).astype(np.float32))
        image = np.stack(bands, axis=-1)
        image = image / 10000.0  # Sentinel-2 reflectance scale
        image = np.clip(image, 0, 1)
        return image

    def _load_labels(self, idx: int) -> torch.Tensor:
        """Convert label list to multi-hot tensor."""
        labels = torch.zeros(len(CLASSES), dtype=torch.float32)
        for label in self.labels_list[idx]:
            if label in CLASS_TO_IDX:
                labels[CLASS_TO_IDX[label]] = 1.0
        return labels

    def __len__(self) -> int:
        return len(self.patch_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        patch_id = self.patch_ids[idx]
        patch_dir = self._get_patch_dir(patch_id)

        image = self._load_image(patch_dir)
        labels = self._load_labels(idx)

        if self.transform:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image).permute(2, 0, 1)

        return image, labels


def get_transforms(split: str) -> transforms.Compose:
    """Return appropriate transforms for each split."""
    if split == "train":
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            # Discrete 90° rotation: Sentinel-2 has no preferred orbital orientation
            # Python's RNG is right here: data augmentation, not security (Sonar S2245).
            transforms.Lambda(
                lambda img: transforms.functional.rotate(
                    img, angle=random.choice([0, 90, 180, 270])  # NOSONAR
                )
            ),
            # Scale invariance: randomly crop then resize back to 224
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((224, 224)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])


def _metadata_file(data_cfg: dict) -> str:
    """``data.metadata`` if it is a file; otherwise an explicit error (a bare name such as
    ``metadata.parquet`` is resolved against ``data.root`` by ``prepare_config``, so reaching
    here with it means it was not found next to the dataset)."""
    meta = os.path.expanduser(data_cfg["metadata"])     # ``--set data.metadata=~/x`` arrives raw
    if not os.path.isfile(meta):
        raise FileNotFoundError(
            f"data.metadata={meta!r} no existe (data.root={data_cfg.get('root')!r}): dé la ruta "
            "completa del parquet (--set data.metadata=...) o déjelo junto a data.root o en su "
            "carpeta padre")
    return meta


def class_counts(data_cfg: dict, split: str = "train") -> tuple[torch.Tensor, int]:
    """Positives per class (in ``CLASSES`` order) and number of patches of a split.

    Reads only ``metadata.parquet`` — no image is opened.
    """
    df = pd.read_parquet(_metadata_file(data_cfg))
    df = df[df["split"] == SPLIT_MAP.get(split, split)]
    pos = torch.zeros(len(CLASSES))
    for labels in df["labels"]:
        for lab in labels:
            idx = CLASS_TO_IDX.get(lab)
            if idx is not None:
                pos[idx] += 1
    return pos, len(df)


def _build(data_cfg: dict, split: str, transform) -> BigEarthNetDataset:
    return BigEarthNetDataset(data_cfg["root"], _metadata_file(data_cfg), split=split,
                              transform=transform)


BIGEARTHNET = register_dataset(DatasetSpec(
    name="bigearthnet",
    description="BigEarthNet-S2 v2.0 — Sentinel-2 RGB proxy, 19 CORINE classes",
    classes=tuple(CLASSES),
    task="multilabel",
    in_channels=len(RGB_BANDS),
    required_keys=("root", "metadata"),
    build=_build,
    transforms=get_transforms,
    class_counts=class_counts,
))
