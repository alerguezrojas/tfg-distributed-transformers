"""Map — a dataset as a pretrained network sees it, before training on it.

A network of timm that is already on this machine, as it comes, reads a sample of each split. The
nearest images of train to each one tell which classes will be hard to tell apart, which images are
worth a look and whether test is like train (src/analysis/dataset_map.py). Nothing is trained or
downloaded, and the dataset is only read. The result replaces the previous map of the dataset
(jobs/maps/saved/), which the page of the dataset draws in 3D.

Usage:
    uv run python scripts/map_dataset.py medmnist_derma
    uv run python scripts/map_dataset.py panda --network convnext_tiny.fb_in22k --device cpu
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analysis import dataset_map as dm  # noqa: E402
from src.data.registry import get_dataset_spec  # noqa: E402
from src.data.spec import DatasetSpec  # noqa: E402
from src.explore import maps  # noqa: E402
from src.explore.dataset_local import SPLIT_ORDER, Layout, key_file  # noqa: E402
from src.explore.local import downloaded_models  # noqa: E402
from src.jobs import runner  # noqa: E402
from src.jobs.maps import FOLDER, choose_network  # noqa: E402
from src.training.config_overrides import (add_machine_options, apply_set_overrides,  # noqa: E402
                                           resolve_machine, resolve_metadata)
from src.training.monitor import thumbnails  # noqa: E402

#: Images looked at of each split, spread evenly. The neighbours are looked for among those of train.
MOST = {"train": 4000, "val": 1000, "test": 1000}


class Refused(Exception):
    """There is no map to make; the message says why."""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Look at a dataset with a pretrained network before training")
    parser.add_argument("dataset", help="Name of the dataset, as in `data.name`")
    parser.add_argument("--network", default=None, help="Network of timm, with its tag, already on this machine "
                                                        "(default: a small ViT, or the first there is)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None,
                        help="Device (default: cuda if available, else cpu)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, default=None, help="Folder of the maps (default: jobs/maps)")
    add_machine_options(parser)
    return parser.parse_args(argv)


def data_config(name: str, args) -> dict:
    """The ``data`` section that a training of this dataset would have on this machine."""
    cfg = {"data": {"name": name}}
    if name == "bigearthnet":
        cfg["data"]["metadata"] = "metadata.parquet"
    resolve_machine(args, cfg)
    apply_set_overrides(cfg, args.set_)
    resolve_metadata(cfg)
    if not cfg["data"].get("root"):
        raise Refused(f"el perfil de esta máquina no dice dónde está {name}")
    return cfg["data"]


def splits_of(spec: DatasetSpec, data: dict) -> dict:
    """Each split there is, without the changes that training makes to its images."""
    found, why = {}, ""
    for split in SPLIT_ORDER:
        try:
            one = spec.build(data, split, spec.transforms("val"))
        except (ValueError, KeyError, FileNotFoundError) as err:
            why = why or str(err)
            continue
        if len(one):
            found[split] = one
    if len(found.get("train", ())) < dm.MIN_TRAIN:
        raise Refused(why or f"hacen falta al menos {dm.MIN_TRAIN} imágenes de entrenamiento")
    return found


class Reader:
    """The network, as it comes, and what it gives of a batch."""

    def __init__(self, name: str, channels: int, device: torch.device):
        import timm
        from huggingface_hub import constants
        constants.HF_HUB_OFFLINE = True             # what is here is what there is: nothing is asked for
        self.model = timm.create_model(name, pretrained=True, num_classes=0, in_chans=channels).eval().to(device)
        self.side, self.device = self.model.pretrained_cfg["input_size"][-1], device

    @torch.inference_mode()
    def __call__(self, images: torch.Tensor) -> np.ndarray:
        x = images.to(self.device, non_blocking=True)
        if x.shape[-1] != self.side:
            x = F.interpolate(x, size=(self.side, self.side), mode="bicubic", antialias=True)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            return self.model(x).float().cpu().numpy()


def colours(transform) -> tuple[torch.Tensor, torch.Tensor]:
    """``(std, mean)`` of the last normalization of a transform, to undo it: the labels are judged by the photo, and
    each channel is normalized by its own. Ones and zeros if there is none."""
    steps = [t for t in getattr(transform, "transforms", [transform]) if hasattr(t, "mean") and hasattr(t, "std")]
    std, mean = (steps[-1].std, steps[-1].mean) if steps else ([1.0], [0.0])
    return tuple(torch.tensor(v, dtype=torch.float32).reshape(-1, 1, 1) for v in (std, mean))


def read(splits: dict, reader: Reader, classes: int, batch: int, workers: int, transform=None) -> dict:
    picks = {s: np.unique(np.linspace(0, len(d) - 1, min(MOST[s], len(d))).round().astype(int)) for s, d in splits.items()}
    total, done, last = sum(map(len, picks.values())), 0, 0.0
    vectors, labels, jpegs = [], [], []
    std, mean = colours(transform)
    for split, pick in picks.items():
        for images, y in DataLoader(Subset(splits[split], pick.tolist()), batch, num_workers=workers):
            vectors.append(reader(images))
            labels.append(y[:, :classes].numpy() > 0)
            jpegs += [maps.jpeg(t) for t in thumbnails(images * std + mean, maps.THUMB_SIDE, true_colour=True)]
            done += len(images)
            if time.monotonic() - last > 0.5 or done == total:
                last = time.monotonic()
                print(f"Imágenes {done}/{total}", flush=True)
    return {"x": np.concatenate(vectors), "labels": np.concatenate(labels).astype(np.uint8), "jpegs": jpegs,
            "split": np.concatenate([np.full(len(p), SPLIT_ORDER.index(s), dtype=np.uint8) for s, p in picks.items()]),
            "index": np.concatenate(list(picks.values())).astype(np.int32)}


def make(name: str, args) -> maps.SavedMap:
    data = data_config(name, args)
    spec = get_dataset_spec(name, data["root"])
    network = choose_network(downloaded_models(), args.network)
    if network is None:
        raise Refused(f"los pesos de {args.network} no están en esta máquina" if args.network
                      else "no hay ninguna red de timm en esta máquina: se descargan en Modelos")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Dataset: {name}   Red: {network}   Dispositivo: {device}", flush=True)
    splits = splits_of(spec, data)
    got = read(splits, Reader(network, spec.in_channels, device), spec.num_classes, args.batch_size,
               min(int(data.get("num_workers", 4)), 4), spec.transforms("val"))
    if not np.isfinite(got["x"]).all():
        raise Refused("la red da valores que no son números")
    x, train = dm.unit(got["x"]), np.flatnonzero(got["split"] == 0)
    classes = None if spec.task == "multilabel" else one_class(got["labels"])
    seen = dm.look(x, train, got["labels"], classes)
    xyz, kept = dm.positions(x, train)
    where = Layout(root=Path(data["root"]), metadata=Path(data["metadata"]) if data.get("metadata") else None)
    about = maps.About(name, network, time.time(), spec.task, spec.ordinal, spec.classes, {s: len(d) for s, d in splits.items()},
                       round(kept, 4), maps.stamp_of(key_file(name, where)))
    return maps.SavedMap(about, got["split"], got["index"], got["labels"], xyz, seen.near.astype(np.int32), seen.share,
                         seen.guess.astype(np.int32), seen.agree, seen.far,
                         np.frombuffer(b"".join(got["jpegs"]), dtype=np.uint8), np.cumsum([len(j) for j in got["jpegs"]]))


def one_class(labels: np.ndarray) -> np.ndarray:
    """The class of each image; of a dataset of one class, 0 has it and 1 does not."""
    return labels.argmax(axis=1) if labels.shape[1] > 1 else 1 - labels[:, 0].astype(int)


def main(argv=None) -> None:
    args = parse_args(argv)
    try:
        found = make(args.dataset.lower(), args)
    except (Refused, ValueError) as err:
        sys.exit(f"ERROR: {err}")
    path = maps.path_of(found.about.dataset, args.out or runner.JOBS_DIR / FOLDER)
    maps.save(path, found)
    print(f"Guardado en {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
