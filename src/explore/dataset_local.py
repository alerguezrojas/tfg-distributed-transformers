"""What the web can count and show of a dataset that IS on this machine (puro: sin torch).

Four layouts cover every registered dataset:

* BigEarthNet: ``metadata.parquet`` (labels and split of each patch) and the GeoTIFFs of the bands,
* the PANDA family (PANDA, SICAPv2, Arvaniti): ``train.csv`` + ``splits.csv`` and one JPEG mosaic
  per sample,
* MedMNIST: one ``<flag>.npz`` per subset with the images and labels of the three splits,
* the ones brought from Hugging Face: a folder each (``src/data/hf_store.py``).

``counts`` reads only labels and splits (no image); ``examples`` picks one sample per class and
``render`` makes its JPEG. Every path is built from the dataset's root and a name that comes from
the dataset's own files, never from the request. Nothing is invented: a file that is not there
gives ``None`` and the caller says so.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data import hf_store
from src.data.cards import card_of
from src.explore.dataset_stats import CLASS_NAMES, _canon_label, class_gallery_index, load_rgb_image, patch_folder  # noqa: F401

SPLIT_ORDER = ("train", "val", "test")
_PARQUET_SPLITS = {"train": "train", "validation": "val", "test": "test"}
PANDA_FAMILY = ("panda", "sicapv2", "arvaniti_tma")
_MOSAICS = {"panda": "mosaics_l1_16x256", "sicapv2": "mosaics_36x256", "arvaniti_tma": "mosaics_36x256"}
_PROVIDER_DATASETS = ("panda",)       # the others have no hospital to split by
PROVIDER_NOTE = ("radboud", "karolinska")
JPEG_QUALITY = 85
SMALL_SIDE, LARGE_SIDE = 192, 384     # a tiny sample is shown at 192 px, a mosaic is cut to 384 px


@dataclass(frozen=True)
class SplitCounts:
    split: str
    n: int                                     # samples of the split
    counts: tuple[int, ...]                    # samples per class (positives, if multi-label)
    labels_per_sample: float | None = None     # multi-label only
    providers: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Counts:
    classes: tuple[str, ...]                   # names of ``counts`` (binary: positive and negative)
    splits: tuple[SplitCounts, ...]


@dataclass(frozen=True)
class Example:
    ref: str | int                             # patch id, image id or array index
    note: str | None = None                    # what to say next to the picture
    labels: tuple[str, ...] = ()               # all the labels of a multi-label sample
    jpeg: bytes | None = None                  # already rendered (MedMNIST: one pass over the .npz)


@dataclass
class Layout:
    """Where the files of a dataset are: ``root`` and, for BigEarthNet, its metadata file."""
    root: Path | None = None
    metadata: Path | None = None
    extra: dict = field(default_factory=dict)


def medmnist_flag(name: str) -> str:
    """``medmnist_derma`` -> ``dermamnist`` (the name of the subset's ``.npz``)."""
    return f"{name.removeprefix('medmnist_')}mnist"


def key_file(name: str, layout: Layout) -> Path | None:
    """The file whose count and date say whether the cached counts are still valid."""
    if name == "bigearthnet":
        return layout.metadata
    if name in PANDA_FAMILY:
        return layout.root / "splits.csv" if layout.root else None
    if name.startswith("medmnist_"):
        return layout.root / f"{medmnist_flag(name)}.npz" if layout.root else None
    if hf_store.is_hub(name):
        return layout.root / name / hf_store.META if layout.root else None
    return None


def available(name: str, layout: Layout) -> bool:
    """True when the labels of ``name`` can be counted here."""
    f = key_file(name, layout)
    if f is None or not f.is_file():
        return False
    return name not in PANDA_FAMILY or (layout.root / "train.csv").is_file()


def split_sizes(name: str, layout: Layout) -> dict[str, int] | None:
    """Samples per split read from the files of this machine, cheaply (only the split column, the
    CSVs or the label arrays; no counting per class). None when they cannot be read."""
    if not available(name, layout):
        return None
    try:
        if name == "bigearthnet":
            col = pd.read_parquet(layout.metadata, columns=["split"])["split"].value_counts()
            found = {_PARQUET_SPLITS[k]: int(v) for k, v in col.items() if k in _PARQUET_SPLITS}
        elif name in PANDA_FAMILY:
            col = pd.read_csv(layout.root / "splits.csv")["split"].value_counts()
            found = {str(k): int(v) for k, v in col.items()}
        elif hf_store.is_hub(name):
            meta = hf_store.read_meta(name, layout.root)
            found = dict(meta.splits) if meta else {}
        else:
            with np.load(key_file(name, layout)) as data:
                found = {s: int(len(data[f"{s}_labels"])) for s in SPLIT_ORDER if f"{s}_labels" in data.files}
    except (OSError, ValueError, KeyError):
        return None
    return {s: found[s] for s in SPLIT_ORDER if s in found} or None


# ── Counts ─────────────────────────────────────────────────────────────────────

def _bigearthnet(parquet: Path) -> Counts | None:
    try:
        df = pd.read_parquet(parquet, columns=["labels", "split"])
    except Exception:
        return None
    index = {c: i for i, c in enumerate(CLASS_NAMES)}
    out = []
    for parquet_split, split in _PARQUET_SPLITS.items():
        labels = df.loc[df["split"] == parquet_split, "labels"]
        if labels.empty:
            continue
        counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
        total = 0
        for arr in labels:
            if arr is None:
                continue
            total += len(arr)
            for lab in arr:
                k = index.get(_canon_label(lab))
                if k is not None:
                    counts[k] += 1
        out.append(SplitCounts(split, int(len(labels)), tuple(int(c) for c in counts), total / len(labels)))
    return Counts(tuple(CLASS_NAMES), tuple(out)) if out else None


def _panda_table(root: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(root / "train.csv").merge(pd.read_csv(root / "splits.csv"), on="image_id")
    except (OSError, ValueError):
        return None


def _panda(name: str, root: Path, n_classes: int) -> Counts | None:
    meta = _panda_table(root)
    if meta is None or "isup_grade" not in meta:
        return None
    out = []
    for split in SPLIT_ORDER:
        part = meta[meta["split"] == split]
        if part.empty:
            continue
        grades = part["isup_grade"].to_numpy().astype(int)
        counts = np.bincount(grades, minlength=n_classes)[:n_classes]
        providers = ()
        if name in _PROVIDER_DATASETS and "data_provider" in part:
            providers = tuple(sorted((str(k), int(v)) for k, v in part["data_provider"].value_counts().items()))
        out.append(SplitCounts(split, int(len(part)), tuple(int(c) for c in counts), None, providers))
    return Counts(tuple(f"ISUP {g}" for g in range(n_classes)), tuple(out)) if out else None


def _medmnist(name: str, npz: Path, classes: tuple[str, ...], task: str,
              negative: str | None, positive: int = 0) -> Counts | None:
    try:
        data = np.load(npz)
    except (OSError, ValueError):
        return None
    out = []
    with data:
        for split in SPLIT_ORDER:
            key = f"{split}_labels"
            if key not in data.files:
                continue
            labels = np.asarray(data[key])
            n = int(len(labels))
            if task == "multilabel":
                counts = labels.sum(axis=0).astype(int)
                out.append(SplitCounts(split, n, tuple(int(c) for c in counts), float(labels.sum() / n)))
            elif task == "binary":
                pos = int((labels.reshape(n, -1)[:, 0] == positive).sum())
                out.append(SplitCounts(split, n, (pos, n - pos)))
            else:
                counts = np.bincount(labels.reshape(-1).astype(int), minlength=len(classes))[:len(classes)]
                out.append(SplitCounts(split, n, tuple(int(c) for c in counts)))
    names = classes + ((negative,) if task == "binary" and negative else ())
    return Counts(names, tuple(out)) if out else None


def _hub(folder: Path, classes: tuple[str, ...], task: str) -> Counts | None:
    try:
        index = hf_store.read_index(folder)
    except (OSError, ValueError, KeyError):
        return None
    out = []
    for split in SPLIT_ORDER:
        n = len(index.rows(split))
        if n:
            found = tuple(int(c) for c in hf_store.class_counts(index, split, len(classes)))
            out.append(SplitCounts(split, n, found, sum(found) / n if task == "multilabel" else None))
    return Counts(classes, tuple(out)) if out else None


def counts(name: str, layout: Layout, classes: tuple[str, ...], task: str,
           negative: str | None = None) -> Counts | None:
    """Samples per class and split, read from the metadata of this machine (None: not readable).

    ``classes`` are the dataset's own class names; a binary dataset gets a second entry for the
    samples that are not the positive class."""
    if not available(name, layout):
        return None
    if name == "bigearthnet":
        return _bigearthnet(layout.metadata)
    if name in PANDA_FAMILY:
        return _panda(name, layout.root, len(classes))
    if name.startswith("medmnist_"):
        return _medmnist(name, key_file(name, layout), classes, task, negative,
                         card_of(name).positive_label)
    if hf_store.is_hub(name):
        return _hub(layout.root / name, classes, task)
    return None


# ── One example per class ──────────────────────────────────────────────────────

def _gleason_note(row) -> str | None:
    """Centre and Gleason score of a biopsy ('radboud, Gleason 4+3'); the external sets have no centre."""
    bits = []
    if name_of := row.get("data_provider"):
        if name_of in PROVIDER_NOTE:
            bits.append(str(name_of))
    if pd.notna(row.get("gleason_score")):
        bits.append(f"Gleason {row['gleason_score']}")
    return ", ".join(bits) or None


def _panda_examples(name: str, root: Path, n_classes: int) -> list[Example | None]:
    """Per grade, the first mosaic by file name of the first split that has the grade and its image
    (train, then val, then test; the external sets only have test)."""
    meta = _panda_table(root)
    if meta is None:
        return [None] * n_classes
    mosaics = root / _MOSAICS[name]
    meta = meta.assign(order=meta["split"].map({s: i for i, s in enumerate(SPLIT_ORDER)})).sort_values(
        ["order", "image_id"])
    out: list[Example | None] = []
    for g in range(n_classes):
        pick = None
        for _, row in meta[meta["isup_grade"].astype(int) == g].iterrows():
            if _mosaic(mosaics, str(row["image_id"])).is_file():
                pick = Example(str(row["image_id"]), _gleason_note(row))
                break
        out.append(pick)
    return out


def _medmnist_examples(npz: Path, classes: tuple[str, ...], task: str,
                       positive: int = 0) -> list[Example | None]:
    """The first train sample of each class, already rendered: the ``.npz`` is read once (a
    compressed array is read whole), so the pictures never need it again."""
    try:
        data = np.load(npz)
    except (OSError, ValueError):
        return [None] * len(classes)
    with data:
        labels = np.asarray(data["train_labels"])
        n = len(labels)
        labels = labels.reshape(n, -1)
        if task == "multilabel":
            picks = [np.flatnonzero(labels[:, k] == 1) for k in range(len(classes))]
        elif task == "binary":
            picks = [np.flatnonzero(labels[:, 0] == positive), np.flatnonzero(labels[:, 0] != positive)]
        else:
            picks = [np.flatnonzero(labels[:, 0] == k) for k in range(len(classes))]
        images = np.asarray(data["train_images"])
    return [Example(int(p[0]), jpeg=_jpeg(images[int(p[0])])) if len(p) else None for p in picks]


def _hub_examples(folder: Path, n_classes: int) -> list[Example | None]:
    """The first train image of each class."""
    try:
        index = hf_store.read_index(folder)
    except (OSError, ValueError, KeyError):
        return [None] * n_classes
    rows = index.rows("train")
    labels = index.labels[rows]
    picks = [np.flatnonzero(labels[:, k] if labels.ndim == 2 else labels == k) for k in range(n_classes)]
    return [Example(int(rows[p[0]])) if len(p) else None for p in picks]


def _bigearthnet_examples(parquet: Path) -> list[Example | None]:
    _, items = class_gallery_index(parquet)
    by_class = {c: Example(pid, None, tuple(labs)) for c, _, _, pid, labs in items}
    return [by_class.get(c) for c in CLASS_NAMES]


def examples(name: str, layout: Layout, classes: tuple[str, ...], task: str,
             n_entries: int) -> list[Example | None]:
    """One example per entry of the distribution (``None`` where the class has none here)."""
    if not available(name, layout):
        return [None] * n_entries
    if name == "bigearthnet":
        if layout.root is None:
            return [None] * n_entries
        return _bigearthnet_examples(layout.metadata)
    if name in PANDA_FAMILY:
        return _panda_examples(name, layout.root, len(classes))
    if name.startswith("medmnist_"):
        return _medmnist_examples(key_file(name, layout), classes, task, card_of(name).positive_label)
    if hf_store.is_hub(name):
        return _hub_examples(layout.root / name, n_entries)
    return [None] * n_entries


# ── The JPEG of an example ─────────────────────────────────────────────────────

def _mosaic(folder: Path, image_id: str) -> Path:
    """Path of a mosaic; ``image_id`` comes from the dataset's CSV, but only a bare file name is
    ever joined to the folder."""
    return folder / f"{Path(image_id).name}.jpg"


def example_mosaic(name: str, root: Path, image_id: str) -> Path:
    """The mosaic that :func:`render` opens for an example of the PANDA family."""
    return _mosaic(root / _MOSAICS[name], image_id)


def _jpeg(array: np.ndarray) -> bytes:
    img = Image.fromarray(array)
    side = max(img.size)
    if side < SMALL_SIDE:
        factor = SMALL_SIDE / side
        img = img.resize((round(img.width * factor), round(img.height * factor)), Image.Resampling.BICUBIC)
    elif side > LARGE_SIDE:
        factor = LARGE_SIDE / side
        img = img.resize((round(img.width * factor), round(img.height * factor)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def render(name: str, layout: Layout, example: Example) -> bytes | None:
    """The JPEG of ``example`` (None if its file cannot be read now)."""
    if example.jpeg is not None:
        return example.jpeg
    try:
        if name == "bigearthnet":
            arr = load_rgb_image(layout.root, str(example.ref)) if layout.root else None
        elif name in PANDA_FAMILY:
            path = example_mosaic(name, layout.root, str(example.ref))
            arr = np.asarray(Image.open(path).convert("RGB")) if path.is_file() else None
        elif hf_store.is_hub(name) and layout.root:
            folder = layout.root / name
            with Image.open(io.BytesIO(hf_store.read_image(folder, hf_store.read_index(folder), int(example.ref)))) as img:
                arr = np.asarray(img.convert("RGB"))
        else:
            arr = None
        return None if arr is None else _jpeg(arr)
    except (OSError, ValueError):
        return None
