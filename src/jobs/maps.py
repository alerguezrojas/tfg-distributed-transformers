"""El mapa de un dataset antes de entrenar (docs/diseno_mapa.md): ``scripts/map_dataset.py`` pedido desde la web,
como proceso aparte (``aside``), en ``jobs/maps/<id>/``. El mapa queda en ``jobs/maps/saved/`` (src/explore/maps.py)."""
from __future__ import annotations

import sys
from collections.abc import Collection
from pathlib import Path

from src.jobs import aside, preflight, runner

Busy = aside.Busy
FOLDER = preflight.MAPS
_KIND = aside.Kind(FOLDER, "dataset", "Imágenes")
#: The one that looks if nobody says which: small, quick and trained with many kinds of images.
USUAL = ("vit_small_patch16_224.augreg_in21k_ft_in1k", "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
         "vit_base_patch16_224.augreg2_in21k_ft_in1k", "convnext_tiny.fb_in22k", "resnet50.a1_in1k")


def choose_network(here: Collection[str], asked: str | None = None) -> str | None:
    """The one asked for, if it is on this machine; without one, the usual or the first there is."""
    if asked:
        return asked if asked in here else None
    return next((n for n in USUAL if n in here), None) or min(here, default=None)


def folder(jobs_dir: Path | None = None) -> Path:
    return _KIND.base(jobs_dir)


def latest(dataset: str, jobs_dir: Path | None = None) -> aside.Attempt | None:
    return _KIND.latest(dataset, jobs_dir)


def command(dataset: str, network: str, out: Path, device: str) -> list[str]:
    return [sys.executable, "-u", str(runner.ROOT / "scripts" / "map_dataset.py"), dataset, "--network", network,
            "--out", str(out.resolve()), "--device", device]


def start(dataset: str, network: str, jobs_dir: Path | None = None) -> str:
    """The caller has found both names, in the registry and among the networks of this machine."""
    return _KIND.start(dataset, lambda device: command(dataset, network, folder(jobs_dir), device), jobs_dir)
