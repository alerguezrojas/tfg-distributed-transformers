"""Which files of the datasets of this machine the web needs to look the same on another one (no torch).

Only what a page opens: the labels it counts, one example per class and the original image of the biopsies
that the monitor followed. A small dataset (MedMNIST, the ones of Hugging Face) travels whole.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import yaml

from src.api.cases import originals
from src.api.datasets import DatasetCatalog
from src.api.service import RunStore
from src.data import hf_store
from src.explore import dataset_local as local

#: BigEarthNet repeats the name of the scene three times in each path: short folders in front, for Windows (260 characters).
_BIGEARTHNET, _PATCHES = "ben", "S2"
#: A dataset that travels whole and weighs more than this stays: its page says so.
MAX_WHOLE_BYTES = 600 * 2**20


def _size(files: list[Path]) -> int:
    return sum(f.stat().st_size for f in files)


def _tables(root: Path) -> list[Path]:
    """The CSV files of a dataset of mosaics: labels and splits, also the other splits a run used."""
    return sorted(root.glob("*.csv"))


def _of_dataset(name: str, layout: local.Layout, examples: list[local.Example]) -> Iterator[tuple[str, Path]]:
    """``(name inside the package, file)`` of what the page of ``name`` opens."""
    if name == "bigearthnet":
        yield f"{_BIGEARTHNET}/{layout.metadata.name}", layout.metadata
        for e in examples:
            patch = local.patch_folder(layout.root, str(e.ref))
            for f in sorted(patch.glob("*_B0[234].tif")):
                yield f"{_BIGEARTHNET}/{_PATCHES}/{f.relative_to(layout.root).as_posix()}", f
    elif name in local.PANDA_FAMILY:
        for f in _tables(layout.root):
            yield f"{name}/{f.name}", f
        for e in examples:
            f = local.example_mosaic(name, layout.root, str(e.ref))
            yield f"{name}/{f.relative_to(layout.root).as_posix()}", f
    elif hf_store.is_hub(name):
        files = [layout.root / name / f for f in (hf_store.META, hf_store.INDEX, hf_store.IMAGES)]
        if _size(files) <= MAX_WHOLE_BYTES:
            yield from ((f"{hf_store.FAMILY_KEY}/{name}/{f.name}", f) for f in files)
    else:
        f = local.key_file(name, layout)
        if _size([f]) <= MAX_WHOLE_BYTES:
            yield f"medmnist/{f.name}", f


def collect(store: RunStore, catalog: DatasetCatalog) -> dict[str, Path]:
    """Every file to take, by its name inside the folder of the photos."""
    out: dict[str, Path] = {}
    for name in catalog.infos():
        layout, examples = catalog.examples_here(name)
        if local.available(name, layout):
            out.update(_of_dataset(name, layout, examples))
    panda = catalog.locate("panda").layout.root
    if panda is not None:
        for run in store.runs():
            if run.dataset == "panda":
                out.update((f"panda/{f.relative_to(panda).as_posix()}", f)
                           for f in originals(run, store.state(run)) if f.is_relative_to(panda))
    return out


def profile(names: Iterable[str], folder: Path) -> str:
    """The machine profile that places those files, once they are in ``folder``."""
    roots: dict[str, object] = {}
    for key in sorted({n.split("/", 1)[0] for n in names}):
        here = folder / key
        if key == _BIGEARTHNET:
            roots["bigearthnet"] = {"root": str(here / _PATCHES), "metadata_dir": str(here)}
        else:
            roots[key] = str(here)
    return yaml.safe_dump({"env": "local", "data_roots": roots}, sort_keys=False)
