"""El mapa de un dataset antes de entrenar: qué hay hecho, qué hace falta para hacerlo y sus puntos en JSON
(docs/diseno_mapa.md). Lo calcula ``scripts/map_dataset.py``; aquí solo se lee lo guardado. Sin torch."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.analysis import dataset_map as dm
from src.analysis.cloud import MIN_CLASS, mean_share
from src.api import cases, map_schemas as ms
from src.api.datasets import DatasetCatalog
from src.api.flow import _blob
from src.data.cards import card_of
from src.explore import maps
from src.explore import dataset_local as local
from src.explore.local import downloaded_models
from src.i18n import tr
from src.jobs import maps as jobs
from src.jobs.hardware import has_torch, no_torch

MAX_DOUBTFUL = 60           # sent, of the ones there are

_SAVED = cases._ImageCache(2)
_VIEWS = cases._ImageCache(4)


class NoMap(LookupError):
    pass


def _saved(name: str, jobs_dir: Path | None) -> maps.SavedMap | None:
    path = maps.path_of(name, jobs.folder(jobs_dir))
    stamp = maps.stamp_of(path)
    return _SAVED.get((str(path), stamp), lambda: maps.load(path)) if stamp else None


def _why_not(catalog: DatasetCatalog, name: str, networks: set[str]) -> str:
    info, found = catalog.info(name), catalog.locate(name)
    if card_of(name).external:
        return tr("It has no training images: it is only for external validation.",
                  "No tiene imágenes de entrenamiento: solo sirve para validación externa.")
    if not local.available(name, found.layout) or (name == "bigearthnet" and found.layout.root is None):
        return catalog.missing_hint(info)
    if not has_torch():
        return no_torch()
    if not networks:
        return tr("There is no network of timm on this machine. One can be downloaded in Models.",
                  "No hay ninguna red de timm en esta máquina. Se puede descargar una en Modelos.")
    return ""


def state(catalog: DatasetCatalog, name: str, jobs_dir: Path | None) -> ms.MapState:
    info = catalog.info(name)
    name = info.name                            # from here on, the one of the registry and not the one asked for
    networks = downloaded_models()
    last, saved = jobs.latest(name, jobs_dir), _saved(name, jobs_dir)
    status = last.status if last else "none"
    if status == "failed" and saved and saved.about.made > last.started:
        status = "none"                         # it was made afterwards, from the command line
    now = maps.stamp_of(local.key_file(name, catalog.locate(name).layout))
    return ms.MapState(
        task=info.task, reason=_why_not(catalog, name, networks), networks=sorted(networks), network=jobs.choose_network(networks) or "",
        state=status if status in ("running", "failed") else "none", share=last.share if last else None,
        error=(last.error or tr("the process was cut short.", "el proceso se cortó sin terminar.")) if status == "failed" else "",
        made=saved.about.made if saved else None, made_with=saved.about.network if saved else "",
        stale=bool(saved and now and saved.about.stamp and now != saved.about.stamp))


def view(name: str, jobs_dir: Path | None) -> ms.DatasetMap:
    saved = _saved(name, jobs_dir)
    if saved is None:
        raise NoMap(name)
    return _VIEWS.get((name, saved.about.made), lambda: _view(saved))


def thumbnail(name: str, i: int, jobs_dir: Path | None) -> bytes:
    saved = _saved(name, jobs_dir)
    if saved is None or not 0 <= i < len(saved.ends):
        raise NoMap(name)
    return saved.thumbnail(i)


def _one_class(saved: maps.SavedMap) -> np.ndarray | None:
    """The class of each image, or ``None`` if it can have several; of a dataset of one class, 1 does not have it."""
    if saved.about.task == "multilabel":
        return None
    return saved.labels.argmax(axis=1) if len(saved.about.classes) > 1 else 1 - saved.labels[:, 0].astype(int)


def _one_label(saved: maps.SavedMap, one: np.ndarray, hard_in: str) -> dict:
    """What can only be told when each image has one label."""
    n_classes = len(saved.about.classes)

    def group(g: int) -> int:                   # of a dataset of one class, "not that one" is the last group
        return int(g) if n_classes > 1 or g == 0 else n_classes + 1

    val = saved.of("val")
    odd = dm.doubtful(dm.Seen(saved.near, saved.share, saved.guess, saved.agree, saved.far), one)
    return {
        "guess": [group(g) for g in saved.guess],
        "copying": round(float((saved.guess[val] == one[val]).mean()), 4) if len(val) else None,
        "largest": round(float(np.bincount(one[val]).max() / len(val)), 4) if len(val) else None,
        "classes": [ms.MapClass(group=group(c.group), n=c.n, share=round(c.share, 4), other=None if c.other < 0 else group(c.other),
                                other_share=round(c.other_share, 4)) for c in dm.by_class(saved.near, one, saved.of(hard_in))],
        "doubtful": odd[:MAX_DOUBTFUL].tolist(), "n_doubtful": len(odd)}


def _view(saved: maps.SavedMap) -> ms.DatasetMap:
    about, one = saved.about, _one_class(saved)
    shown = [s for s in maps.SPLIT_ORDER if len(saved.of(s))]
    number = np.array([shown.index(s) if s in shown else -1 for s in maps.SPLIT_ORDER])
    train, val, test = (saved.of(s) for s in maps.SPLIT_ORDER)
    held = np.concatenate([val, test]) if len(val) + len(test) else train
    if one is None:                             # two images without any label have none in common
        held = held[saved.labels[held].any(axis=1)]
    hard_in = next((s for s in ("val", "test") if s in shown), "train")
    out = dm.beyond(saved.far, val, test)
    return ms.DatasetMap(
        network=about.network, task=about.task, ordered=about.ordinal, groups=[*about.classes, "multiple", "none"],
        k=saved.near.shape[1], usual=dm.USUAL,
        splits=[ms.MapSplit(split=s, n=len(saved.of(s)), total=about.totals[s], beyond=_round(out) if s == "test" else None,
                            differs=s == "test" and dm.differs(out, len(val), len(test))) for s in shown],
        split=number[saved.split].tolist(), index=saved.index.tolist(),
        labels=[np.flatnonzero(row).tolist() for row in saved.labels], xyz=_blob(saved.xyz), kept=about.kept,
        near=_blob(saved.near.astype(np.float32)), share=_blob(saved.share),
        **_score(saved, one, train, held), hard_in=hard_in, least=MIN_CLASS, **(_one_label(saved, one, hard_in) if one is not None else {}))


def _score(saved: maps.SavedMap, one: np.ndarray | None, train: np.ndarray, held: np.ndarray) -> dict[str, float]:
    if not len(held):
        return {"score": 0.0, "chance": 0.0}
    classes = None if one is None else one[held]
    return {"score": round(mean_share(saved.share[held], classes), 4), "chance": round(_chance(saved.labels, one, train, held), 4)}


def _round(v: float | None) -> float | None:
    return None if v is None else round(v, 4)


def _chance(labels: np.ndarray, one: np.ndarray | None, train: np.ndarray, held: np.ndarray) -> float:
    """The score with neighbours of train taken at random."""
    if one is not None:
        usual = np.bincount(one[train], minlength=int(one.max()) + 1) / len(train)
        return mean_share(usual[one[held]], one[held])
    a, b = (labels[held] > 0).astype(np.float32), (labels[train] > 0).astype(np.float32)
    both = a @ b.T
    either = a.sum(axis=1)[:, None] + b.sum(axis=1)[None] - both
    return float(np.where(either > 0, both / np.maximum(either, 1), 1.0).mean())
