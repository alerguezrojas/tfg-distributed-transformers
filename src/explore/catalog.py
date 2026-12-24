"""Qué se puede probar que el proyecto aún no tiene: redes de timm y datasets de MedMNIST.

Puro y sin torch (lo importa la API). Las redes salen de ``timm_catalog.json``, que prepara
``scripts/build_explore_catalog.py`` con datos de timm y de Hugging Face; los estantes de
recomendaciones se calculan aquí con reglas fijas sobre esos datos, así que cada recomendación tiene un
motivo que se puede comprobar. Solo recomiendan redes ``checked`` (construidas y probadas con una
imagen de 224 px) y con licencia declarada.
"""
from __future__ import annotations

import json
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CATALOG_PATH = Path(__file__).with_name("timm_catalog.json")
SHAPES_PATH = Path(__file__).with_name("timm_shapes.json")
TRAIN_SIDE = 224
SHELF = 6                            # how many networks each shelf shows
REFERENCE = "vit_base_patch16_224.augreg2_in21k_ft_in1k"      # the weights the project trains most
COMPARABLE_PX = 256
SMALL_M = 10.0
MEDIUM_M = 30.0
_NO_LICENSE = {"", "unknown"}


@dataclass(frozen=True)
class TimmModel:
    name: str                        # as ``model.name`` in a config, weights tag included
    family: str                      # module of timm that defines it
    params_m: float
    bytes: int
    input: int
    fixed: bool                      # it only takes its input size unless it is built for another
    top1: float | None               # ImageNet-1k accuracy published by timm, at ``top1_px``
    top1_px: int | None
    license: str
    created: str                     # date its weights were published on Hugging Face
    checked: bool
    downloads: int = 0               # of the month before the catalogue was built

    @property
    def architecture(self) -> str:
        return self.name.partition(".")[0]

    @property
    def tag(self) -> str:
        return self.name.partition(".")[2]

    @property
    def repo(self) -> str:
        return f"timm/{self.name}"

    @property
    def resize_to(self) -> int | None:
        """The ``model.img_size`` a config needs to train it on the usual 224 px images."""
        return TRAIN_SIDE if self.fixed and self.input != TRAIN_SIDE else None


@lru_cache(maxsize=1)
def _load() -> tuple[str, dict[str, TimmModel]]:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return raw["built"], {m["name"]: TimmModel(**m) for m in raw["models"]}


def built() -> str:
    return _load()[0]


def models() -> dict[str, TimmModel]:
    return _load()[1]


@dataclass(frozen=True)
class Shape:
    """The outline of a network, measured by ``scripts/build_timm_shapes.py``."""

    img_size: int
    runs: tuple[tuple[int, int, int, bool], ...]    # equal blocks in a row: how many, grid, channels, attention

    @property
    def depth(self) -> int:
        return sum(r[0] for r in self.runs)

    @property
    def attending(self) -> int:
        """Blocks with attention between positions."""
        return sum(r[0] for r in self.runs if r[3])


@lru_cache(maxsize=1)
def shapes() -> dict[tuple[str, int], Shape]:
    """By architecture and size of its images. A few networks cannot be told by one outline and are not here."""
    raw = json.loads(SHAPES_PATH.read_text(encoding="utf-8"))
    keys = {key: (key.rpartition("@")[0], int(key.rpartition("@")[2])) for key in raw}
    return {keys[key]: Shape(keys[key][1], tuple((n, g, c, bool(a)) for n, g, c, a in runs)) for key, runs in raw.items()}


def shape_of(m: TimmModel) -> Shape | None:
    return shapes().get((m.architecture, m.input))


@dataclass(frozen=True)
class Family:
    key: str
    models: tuple[TimmModel, ...]

    @property
    def downloads(self) -> int:
        return sum(m.downloads for m in self.models)

    @property
    def face(self) -> TimmModel:
        """The network that is drawn for the family: the most downloaded one with an outline."""
        return max(self.models, key=lambda m: (shape_of(m) is not None, m.downloads, m.name))

    @property
    def best(self) -> TimmModel | None:
        scored = [m for m in self.models if m.top1 is not None]
        return max(scored, key=lambda m: (m.top1, -m.params_m), default=None)


@lru_cache(maxsize=1)
def by_family() -> tuple[Family, ...]:
    """Every family of the catalogue, the most downloaded first."""
    found: dict[str, list[TimmModel]] = {}
    for m in models().values():
        found.setdefault(m.family, []).append(m)
    return tuple(sorted((Family(k, tuple(v)) for k, v in found.items()), key=lambda f: (-f.downloads, f.key)))


def unlabelled(model: TimmModel) -> str | None:
    """How its weights were learnt without labels (a key), from the tag timm gives them."""
    tag = model.tag
    if "lvd142m" in tag:
        return "dinov2"
    if "lvd1689m" in tag:
        return "dinov3"
    if tag in ("mae", "fcmae") or tag == "mim_in22k":
        return "masked"
    if tag == "dino":
        return "dino"
    return None


def _best_of_each_family(pool: Iterable[TimmModel], limit: int) -> list[TimmModel]:
    best: dict[str, TimmModel] = {}
    for m in sorted(pool, key=lambda m: (-(m.top1 or 0), m.params_m)):
        best.setdefault(m.family, m)
    return list(best.values())[:limit]


def shelves(tried: Collection[str] = (), tried_families: Collection[str] = ()) -> dict[str, list[TimmModel]]:
    """The recommendations, by shelf. ``tried``: architectures that some run already trained, which are
    left out; ``tried_families``: their families. A network is on the first shelf it fits."""
    pool = [m for m in models().values()
            if m.checked and m.license not in _NO_LICENSE and m.architecture not in tried]
    # An accuracy measured on bigger images is not comparable with the ViT-B's, at 224 px.
    scored = [m for m in pool if m.top1 is not None and m.top1_px <= COMPARABLE_PX]
    base = models()[REFERENCE]
    used: set[str] = set()

    def take(chosen: list[TimmModel]) -> list[TimmModel]:
        used.update(m.architecture for m in chosen)
        return chosen

    def free(candidates: Iterable[TimmModel]) -> list[TimmModel]:
        return [m for m in candidates if m.architecture not in used]

    out = {}
    out["better"] = take(_best_of_each_family(
        (m for m in scored if m.params_m <= base.params_m and round(m.top1, 1) > round(base.top1, 1)), SHELF))
    seen = {m.family for m in out["better"]} | set(tried_families)
    out["families"] = take(_best_of_each_family(
        free(m for m in scored if m.params_m <= MEDIUM_M and m.family not in seen), SHELF))
    out["small"] = take(_best_of_each_family(free(m for m in scored if m.params_m <= SMALL_M), SHELF))
    lessons: dict[tuple, TimmModel] = {}
    for m in sorted(free(m for m in pool if unlabelled(m)), key=lambda m: m.params_m):
        if m.params_m >= SMALL_M:                # the smallest of each kind that is not tiny
            lessons.setdefault((unlabelled(m), m.family), m)
    out["unlabelled"] = take(list(lessons.values())[:SHELF])
    recent: dict[str, TimmModel] = {}
    for m in sorted(free(pool), key=lambda m: (m.created, -m.params_m), reverse=True):
        recent.setdefault(m.family, m)
    out["recent"] = take(list(recent.values())[:SHELF])
    return {k: v for k, v in out.items() if v}


def search(text: str = "", limit: int = 24, offset: int = 0, family: str = "") -> tuple[int, list[TimmModel]]:
    """The networks whose name, family or license hold every word; the most accurate first. ``family``: only its own."""
    words = text.lower().split()
    found = [m for m in models().values()
             if (not family or m.family == family) and all(w in f"{m.name} {m.family} {m.license}".lower() for w in words)]
    found.sort(key=lambda m: (-(m.top1 or 0), m.params_m, m.name))
    return len(found), found[offset:offset + limit]
