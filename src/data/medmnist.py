"""MedMNIST — standardized biomedical image classification datasets.

Yang et al., "MedMNIST v2", Scientific Data 10:41 (2023); https://medmnist.com.
The official ``.npz`` files (Zenodo record 10519652) are read directly with NumPy,
so the ``medmnist`` package is not needed. Each file holds
``{train,val,test}_{images,labels}``; images are uint8, (N, H, W) for grayscale
or (N, H, W, 3) for RGB, at 28 px (``<flag>.npz``) or 64/128/224 px
(``<flag>_<size>.npz``).

Registered subsets (one dataset each, ``data.name``):

=====================  ==========  =====  =======  ===========================
name                   task        ch.    classes  content
=====================  ==========  =====  =======  ===========================
``medmnist_breast``    binary      1      1        breast ultrasound, malignant
``medmnist_derma``     multiclass  3      7        dermatoscopy (incl. melanoma)
``medmnist_path``      multiclass  3      9        colorectal cancer histology
``medmnist_chest``     multilabel  1      14       chest X-ray (NIH ChestX-ray14)
``medmnist_pneumonia`` binary      1      1        paediatric chest X-ray
``medmnist_retina``    multiclass  3      5        retina fundus (ordered grades)
``medmnist_blood``     multiclass  3      8        blood cells under the microscope
``medmnist_oct``       multiclass  1      4        optical coherence tomography
``medmnist_tissue``    multiclass  1      8        kidney cortex cells
``medmnist_organa``    multiclass  1      11       abdominal CT, axial plane
``medmnist_organc``    multiclass  1      11       abdominal CT, coronal plane
``medmnist_organs``    multiclass  1      11       abdominal CT, sagittal plane
=====================  ==========  =====  =======  ===========================

Config keys: ``data.root`` (folder with the ``.npz`` files) and optional
``data.size`` (28 by default). No augmentation is applied, as in the MedMNIST
benchmark protocol, so results are comparable with the published baselines.
Details and licences: docs/datasets/medmnist.md.
"""
from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.image_io import open_image
from torchvision import transforms

from src.data.registry import register_dataset
from src.data.spec import DatasetSpec
from src.training.fn_decorators import retry

_MEDMNIST_LICENSE = "CC BY 4.0"

ZENODO_FILES = "https://zenodo.org/records/10519652/files"
SIZES = (28, 64, 128, 224)
DEFAULT_SIZE = 28

_IMAGENET_MEAN, _IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class Subset:
    """One MedMNIST subset as published (labels, MD5 per image size, licence)."""

    flag: str
    description: str
    task: str
    channels: int
    labels: tuple[str, ...]          # original MedMNIST class names, by label id
    md5: dict[int, str]              # image size → MD5 of its .npz
    license: str
    positive_label: int | None = None  # binary: original label id of the positive class
    ordinal: bool = False              # the classes are a grade

    @property
    def classes(self) -> tuple[str, ...]:
        """Model outputs: one column per class (just the positive one if binary)."""
        if self.task == "binary":
            return (self.labels[self.positive_label],)
        return self.labels


# Source: medmnist 3.0.2 (medmnist/info.py).
SUBSETS: dict[str, Subset] = {
    "medmnist_breast": Subset(
        flag="breastmnist", description="BreastMNIST — breast ultrasound, malignant vs. not",
        task="binary", channels=1, labels=("malignant", "normal, benign"), positive_label=0,
        md5={28: "750601b1f35ba3300ea97c75c52ff8f6", 64: "742edef2a1fd1524b2efff4bd7ba9364",
             128: "363e4b3f8d712e9b5de15470a2aaadf1", 224: "b56378a6eefa9fed602bb16d192d4c8b"},
        license=_MEDMNIST_LICENSE,
    ),
    "medmnist_derma": Subset(
        flag="dermamnist", description="DermaMNIST — dermatoscopic skin lesions (HAM10000)",
        task="multiclass", channels=3,
        labels=("actinic keratoses and intraepithelial carcinoma", "basal cell carcinoma",
                "benign keratosis-like lesions", "dermatofibroma", "melanoma",
                "melanocytic nevi", "vascular lesions"),
        md5={28: "0744692d530f8e62ec473284d019b0c7", 64: "b70a2f5635c6199aeaa28c31d7202e1f",
             128: "2defd784463fa5243564e855ed717de1", 224: "8974907d8e169bef5f5b96bc506ae45d"},
        license="CC BY-NC 4.0",
    ),
    "medmnist_path": Subset(
        flag="pathmnist", description="PathMNIST — colorectal cancer histology",
        task="multiclass", channels=3,
        labels=("adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle",
                "normal colon mucosa", "cancer-associated stroma",
                "colorectal adenocarcinoma epithelium"),
        md5={28: "a8b06965200029087d5bd730944a56c1", 64: "55aa9c1e0525abe5a6b9d8343a507616",
             128: "ac42d08fb904d92c244187169d1fd1d9", 224: "2c51a510bcdc9cf8ddb2af93af1eadec"},
        license=_MEDMNIST_LICENSE,
    ),
    "medmnist_chest": Subset(
        flag="chestmnist", description="ChestMNIST — chest X-ray, 14 findings (ChestX-ray14)",
        task="multilabel", channels=1,
        labels=("atelectasis", "cardiomegaly", "effusion", "infiltration", "mass", "nodule",
                "pneumonia", "pneumothorax", "consolidation", "edema", "emphysema",
                "fibrosis", "pleural", "hernia"),
        md5={28: "02c8a6516a18b556561a56cbdd36c4a8", 64: "9de6cd0b934ebb5b7426cfba5efbae16",
             128: "db107e5590b27930b62dbaf558aebee3", 224: "45bd33e6f06c3e8cdb481c74a89152aa"},
        license=_MEDMNIST_LICENSE,
    ),
    "medmnist_pneumonia": Subset(
        flag="pneumoniamnist", description="PneumoniaMNIST — paediatric chest X-ray, pneumonia vs. normal",
        task="binary", channels=1, positive_label=1,
        labels=("normal", "pneumonia"),
        md5={28: "28209eda62fecd6e6a2d98b1501bb15f", 64: "8f4eceb4ccffa70c672198ea285246c6",
             128: "05b46931834c231683c68f40c47b2971", 224: "d6a3c71de1b945ea11211b03746c1fe1"},
        license=_MEDMNIST_LICENSE,
    ),
    "medmnist_retina": Subset(
        flag="retinamnist", description="RetinaMNIST — retina fundus, severity of diabetic retinopathy (DeepDRiD)",
        task="multiclass", channels=3, ordinal=True,
        labels=("grade 0", "grade 1", "grade 2", "grade 3", "grade 4"),
        md5={28: "bd4c0672f1bba3e3a89f0e4e876791e4", 64: "afda852cc34dcda56f86ad2b2457dbcc",
             128: "e48e916a24454daf90583d4e6efb1a18", 224: "eae7e3b6f3fcbda4ae613ebdcbe35348"},
        license=_MEDMNIST_LICENSE,
    ),
    "medmnist_blood": Subset(
        flag="bloodmnist", description="BloodMNIST — blood cells under the microscope",
        task="multiclass", channels=3,
        labels=("basophil", "eosinophil", "erythroblast", "immature granulocytes",
                "lymphocyte", "monocyte", "neutrophil", "platelet"),
        md5={28: "7053d0359d879ad8a5505303e11de1dc", 64: "2b94928a2ae4916078ca51e05b6b800b",
             128: "adace1e0ed228fccda1f39692059dd4c", 224: "b718ff6835fcbdb22ba9eacccd7b2601"},
        license=_MEDMNIST_LICENSE,
    ),
    "medmnist_oct": Subset(
        flag="octmnist", description="OCTMNIST — optical coherence tomography of the retina",
        task="multiclass", channels=1,
        labels=("choroidal neovascularization", "diabetic macular edema", "drusen",
                "normal"),
        md5={28: "c68d92d5b585d8d81f7112f81e2d0842", 64: "e229e9440236b774d9f0dfef9d07bdaf",
             128: "0a97e76651ace45c5d943ee3f65b63ae", 224: "abc493b6d529d5de7569faaef2773ba3"},
        license=_MEDMNIST_LICENSE,
    ),
    "medmnist_tissue": Subset(
        flag="tissuemnist", description="TissueMNIST — human kidney cortex cells (BBBC051)",
        task="multiclass", channels=1,
        labels=("collecting duct, connecting tubule", "distal convoluted tubule",
                "glomerular endothelial cells", "interstitial endothelial cells",
                "leukocytes", "podocytes", "proximal tubule segments",
                "thick ascending limb"),
        md5={28: "ebe78ee8b05294063de985d821c1c34b", 64: "123ece2eba09d0aa5d698fda57103344",
             128: "61b955355d7425a89687b06cca3ce0c2", 224: "b077128c4a949f0a4eb01517f9037b9c"},
        license=_MEDMNIST_LICENSE,
    ),
    "medmnist_organa": Subset(
        flag="organamnist", description="OrganAMNIST — abdominal CT, axial plane (LiTS)",
        task="multiclass", channels=1,
        labels=("bladder", "left femur", "right femur", "heart", "left kidney",
                "right kidney", "liver", "left lung", "right lung", "pancreas", "spleen"),
        md5={28: "68e3f8846a6bd62f0c9bf841c0d9eacc", 64: "2dcccc29b88e6da5a01161ef20cda288",
             128: "eeae80d0a227a8d099027e1b3cfd3b60", 224: "50747347e05c87dd3aaf92c49f9f3170"},
        license=_MEDMNIST_LICENSE,
    ),
    "medmnist_organc": Subset(
        flag="organcmnist", description="OrganCMNIST — abdominal CT, coronal plane (LiTS)",
        task="multiclass", channels=1,
        labels=("bladder", "left femur", "right femur", "heart", "left kidney",
                "right kidney", "liver", "left lung", "right lung", "pancreas", "spleen"),
        md5={28: "b9ceb9546e10131b32923c5bbeaea2b1", 64: "3ce34a8724ea6f548e6db4744d03b6a9",
             128: "773c1f009daa3fe5d9a2a201b2a7ed94", 224: "050f5e875dc056f6768abf94ec9995d1"},
        license=_MEDMNIST_LICENSE,
    ),
    "medmnist_organs": Subset(
        flag="organsmnist", description="OrganSMNIST — abdominal CT, sagittal plane (LiTS)",
        task="multiclass", channels=1,
        labels=("bladder", "left femur", "right femur", "heart", "left kidney",
                "right kidney", "liver", "left lung", "right lung", "pancreas", "spleen"),
        md5={28: "9ab87b696fb54e2a387ebe992d6ed5f1", 64: "53a6d115339d874c25e309a994ff46d3",
             128: "ded0c5fa01a95dc4978b956f613e9b8e", 224: "b354719e553fbbb2513d5533f52a4cb1"},
        license=_MEDMNIST_LICENSE,
    ),
}


# ── Files ─────────────────────────────────────────────────────────────────────

def npz_filename(subset: Subset, size: int = DEFAULT_SIZE) -> str:
    if size not in SIZES:
        raise ValueError(f"MedMNIST size must be one of {SIZES}, got {size!r}")
    return f"{subset.flag}.npz" if size == DEFAULT_SIZE else f"{subset.flag}_{size}.npz"


def download_url(subset: Subset, size: int = DEFAULT_SIZE) -> str:
    return f"{ZENODO_FILES}/{npz_filename(subset, size)}?download=1"


def _md5(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)      # integrity check of a published file
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@retry(OSError)          # network errors are OSError (URLError); so is the MD5 mismatch below
def download(subset: Subset, root: str | Path, size: int = DEFAULT_SIZE,
             progress: Callable[[int, int], None] | None = None) -> Path:
    """Download the subset's .npz into ``root`` (skipped if already valid) and
    check its MD5 against the published one. ``progress`` gets (bytes so far, total bytes)."""
    root = Path(root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    path = root / npz_filename(subset, size)
    expected = subset.md5[size]
    if path.exists() and _md5(path) == expected:
        return path
    tmp = path.with_suffix(".part")
    hook = None if progress is None else (
        lambda blocks, block, total: progress(min(blocks * block, total), total))
    try:
        urllib.request.urlretrieve(download_url(subset, size), tmp, hook)
    except BaseException:                       # stopped half way: leave nothing behind
        tmp.unlink(missing_ok=True)
        raise
    got = _md5(tmp)
    if got != expected:
        tmp.unlink(missing_ok=True)
        raise IOError(f"MD5 mismatch for {path.name}: got {got}, expected {expected}")
    tmp.replace(path)
    return path


# ── Dataset ───────────────────────────────────────────────────────────────────

def encode_targets(raw: np.ndarray, subset: Subset) -> torch.Tensor:
    """MedMNIST labels → float targets (N, C) in the task's format."""
    raw = np.asarray(raw)
    if subset.task == "multilabel":                 # already multi-hot (N, C)
        return torch.as_tensor(raw, dtype=torch.float32)
    ids = torch.as_tensor(raw.reshape(-1), dtype=torch.long)
    if subset.task == "binary":                     # (N, 1): is it the positive class?
        return (ids == subset.positive_label).float().unsqueeze(1)
    return torch.nn.functional.one_hot(ids, len(subset.labels)).float()


class MedMNISTDataset(Dataset):
    """One split of a MedMNIST subset, held in memory (uint8 images)."""

    _SPLIT_KEYS = {"train": "train", "val": "val", "test": "test"}

    def __init__(self, npz_path: str | Path, subset: Subset, split: str = "train",
                 transform=None):
        key = self._SPLIT_KEYS[split]
        with np.load(npz_path) as data:
            self.images = data[f"{key}_images"]
            self.targets = encode_targets(data[f"{key}_labels"], subset)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[idx]                    # (H, W) or (H, W, 3), uint8
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(np.ascontiguousarray(image))
        return image, self.targets[idx]


def make_transforms(channels: int, image_size: int = 224):
    """Same transform for every split (no augmentation, as the MedMNIST benchmark):
    to [0, 1], resize to the model's input size and normalize — ImageNet statistics
    for RGB (pretrained backbones), mean/std 0.5 for grayscale."""
    mean, std = (_IMAGENET_MEAN, _IMAGENET_STD) if channels == 3 else ([0.5], [0.5])
    tfm = transforms.Compose([
        transforms.ToTensor(),                      # HWC/HW uint8 → CHW float in [0, 1]
        transforms.Resize((image_size, image_size), antialias=True),
        transforms.Normalize(mean=mean, std=std),
    ])
    return lambda split: tfm


def read_image(path: str | Path, channels: int, size: int | None = None) -> np.ndarray:
    """An image file as the array a MedMNIST sample has: (H, W) grayscale or (H, W, 3) RGB,
    uint8, at the ``size`` the model was trained on (``data.size``: 28 px images are not the
    same input as a 512 px photo upscaled by the transform)."""
    return open_image(path, "L" if channels == 1 else "RGB", size)


def _npz_path(subset: Subset, data_cfg: dict) -> Path:
    size = int(data_cfg.get("size", DEFAULT_SIZE))
    return Path(data_cfg["root"]).expanduser() / npz_filename(subset, size)


def _spec(name: str, subset: Subset) -> DatasetSpec:
    def build(data_cfg: dict, split: str, transform) -> MedMNISTDataset:
        return MedMNISTDataset(_npz_path(subset, data_cfg), subset, split, transform)

    def class_counts(data_cfg: dict, split: str = "train") -> tuple[torch.Tensor, int]:
        with np.load(_npz_path(subset, data_cfg)) as data:
            targets = encode_targets(data[f"{split}_labels"], subset)
        return targets.sum(dim=0), len(targets)

    return DatasetSpec(
        name=name,
        description=subset.description,
        classes=subset.classes,
        task=subset.task,
        in_channels=subset.channels,
        ordinal=subset.ordinal,
        required_keys=("root",),
        build=build,
        transforms=make_transforms(subset.channels),
        class_counts=class_counts,
        image_reader=lambda data_cfg: (lambda path: read_image(
            path, subset.channels, int(data_cfg.get("size", DEFAULT_SIZE)))),
    )


SPECS: dict[str, DatasetSpec] = {
    name: register_dataset(_spec(name, subset)) for name, subset in SUBSETS.items()
}
