"""Páginas de dataset de la web v2 (``/api/datasets``): la ficha, la distribución de clases, los
ejemplos y los mejores runs de cada dataset registrado.

Solo lectura y sin torch. Qué es cada dataset sale de tres sitios: el registro (clases, tarea,
canales; lo lee ``profiles.ProfileStore.catalog`` en un proceso aparte), ``src/data/cards.py``
(tamaños de referencia, licencia, fuente) y los ficheros de esta máquina (``src/explore/dataset_local``),
que mandan cuando están. Los runs salen de las mismas filas que la tabla de Runs. El nombre del
dataset solo se busca en el registro y el índice de clase solo se compara con su número de
clases: nada del cliente forma parte de una ruta.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.analysis import worth
from src.api import dataset_schemas as ds
from src.api import run_schemas
from src.api.best import best_by_dataset, primary_name, top_runs
from src.api.profiles import ProfileStore
from src.api.service import RunStore, state_label
from src.data import hf_store
from src.data.cards import DatasetCard, card_of
from src.explore.local import DATASET_BYTES
from src.i18n import fmt_int, pct, tr
from src.explore import copies
from src.explore import dataset_local as local
from src.explore.data_paths import FAMILY_KEY, bigearthnet_paths, dataset_location, root_key
from src.explore.dataset_stats import class_distribution_approximate
from src.explore.dataset_view import inspect_dir_of, val_class_counts
from src.runs.run_meta import RunMeta, long_name_text, metric_info
from src.runs.run_registry import RunInfo

MAX_BEST = 8
MIN_WORTH = 3               # with fewer runs on a machine there is nothing to choose
ENDED = ("completed", "early_stopped")
_IMAGE_CACHE = 64


class UnknownDataset(LookupError):
    """The name is not in the dataset registry (404)."""


class UnknownClass(LookupError):
    """The class has no example picture (404)."""


class RegistryUnavailable(RuntimeError):
    """The dataset registry could not be read (503)."""


# ── Words ──────────────────────────────────────────────────────────────────────

_UNITS = {
    "patch": ("patches", "parches"), "biopsy": ("biopsies", "biopsias"), "slide": ("slides", "portaobjetos"),
    "core": ("tissue cores", "cilindros de tejido"), "image": ("images", "imágenes"),
}

_HEADLINES = {
    "bigearthnet": ("{n} Sentinel-2 patches labelled with {k} CORINE land-cover classes",
                    "{n} parches Sentinel-2 etiquetados con {k} clases de cobertura del suelo CORINE"),
    "panda": ("{n} prostate biopsies graded in {k} ISUP grades",
              "{n} biopsias de próstata graduadas en {k} grados ISUP"),
    "sicapv2": ("{n} prostate slides graded in {k} ISUP grades, for external validation",
                "{n} portaobjetos de próstata graduados en {k} grados ISUP, para validación externa"),
    "arvaniti_tma": ("{n} prostate tissue cores graded in {k} ISUP grades, for external validation",
                     "{n} cilindros de tejido de próstata graduados en {k} grados ISUP, para validación externa"),
    "medmnist_breast": ("{n} breast ultrasound images, malignant or not",
                        "{n} ecografías de mama, malignas o no"),
    "medmnist_derma": ("{n} dermatoscopic images of {k} types of skin lesion",
                       "{n} imágenes dermatoscópicas de {k} tipos de lesión de piel"),
    "medmnist_path": ("{n} colorectal histology patches of {k} tissue types",
                      "{n} parches de histología colorrectal de {k} tipos de tejido"),
    "medmnist_chest": ("{n} chest X-rays with {k} findings, several per image",
                       "{n} radiografías de tórax con {k} hallazgos, varios por imagen"),
    "medmnist_pneumonia": ("{n} chest X-rays of children, with pneumonia or not",
                           "{n} radiografías de tórax infantil, con neumonía o sin ella"),
    "medmnist_retina": ("{n} photographs of the retina in {k} grades of diabetic retinopathy",
                        "{n} fotografías de la retina en {k} grados de retinopatía diabética"),
    "medmnist_blood": ("{n} blood cells of {k} types under the microscope",
                       "{n} células de la sangre de {k} tipos al microscopio"),
    "medmnist_oct": ("{n} slices of the retina (OCT) with {k} diagnoses",
                     "{n} cortes de la retina (OCT) con {k} diagnósticos"),
    "medmnist_tissue": ("{n} kidney cells of {k} types", "{n} células de riñón de {k} tipos"),
    "medmnist_organa": ("{n} axial CT slices of {k} organs", "{n} cortes axiales de TC de {k} órganos"),
    "medmnist_organc": ("{n} coronal CT slices of {k} organs", "{n} cortes coronales de TC de {k} órganos"),
    "medmnist_organs": ("{n} sagittal CT slices of {k} organs", "{n} cortes sagitales de TC de {k} órganos"),
}

_SAMPLES = {
    "bigearthnet": ("A Sentinel-2 patch of 120 x 120 px, shown as RGB (bands B04, B03, B02)",
                    "Un parche Sentinel-2 de 120 x 120 px, en RGB (bandas B04, B03, B02)"),
    "panda": ("A mosaic of the 16 tissue tiles of 256 px with most tissue of a biopsy (1024 x 1024 px)",
              "Un mosaico de las 16 teselas de 256 px con más tejido de una biopsia (1024 x 1024 px)"),
    "sicapv2": ("A mosaic of 36 tiles of 256 px of a slide (1536 x 1536 px)",
                "Un mosaico de 36 teselas de 256 px de un portaobjetos (1536 x 1536 px)"),
    "arvaniti_tma": ("A mosaic of 36 tiles of 256 px of a tissue core (1536 x 1536 px)",
                     "Un mosaico de 36 teselas de 256 px de un cilindro de tejido (1536 x 1536 px)"),
}
_GRAY = ("An image of 28 x 28 px by default (up to 224 px), grayscale",
         "Una imagen de 28 x 28 px por omisión (hasta 224 px), en escala de grises")
_RGB = ("An image of 28 x 28 px by default (up to 224 px), RGB",
        "Una imagen de 28 x 28 px por omisión (hasta 224 px), en RGB")

_HUB = ("An image reduced to 256 px on its short side at most, RGB",
        "Una imagen reducida a 256 px en su lado corto como mucho, en RGB")

_LOSS_NOTE = {
    "multilabel": ("; focal loss is optional", "; la pérdida focal es opcional"),
    "binary": ("; focal loss is optional", "; la pérdida focal es opcional"),
    "multiclass": ("", ""),
}

_PROVIDER_NAMES = {"radboud": "Radboud", "karolinska": "Karolinska"}


def _units(card: DatasetCard) -> str:
    return tr(*_UNITS.get(card.unit, _UNITS["image"]))


def task_label(task: str, ordinal: bool) -> str:
    if task == "multilabel":
        return tr("Multi-label", "Multietiqueta")
    if task == "binary":
        return tr("Binary", "Binaria")
    return tr("Multiclass, ordered classes", "Multiclase, clases ordenadas") if ordinal else tr("Multiclass", "Multiclase")


def headline(name: str, card: DatasetCard, total: int | None, n_classes: int) -> str:
    """The one-line summary of the dataset ("10 616 prostate biopsies graded in 6 ISUP grades")."""
    n = fmt_int(total) if total else tr("An unknown number of", "Un número desconocido de")
    pair = _HEADLINES.get(name)
    if pair is None:
        return tr("{n} {unit} in {k} classes", "{n} {unit} en {k} clases", n=n, unit=_units(card), k=n_classes)
    return tr(*pair, n=n, k=n_classes)


# ── The registry's side and the machine's ──────────────────────────────────────

@dataclass(frozen=True)
class Info:
    """What the registry says of a dataset."""

    name: str
    classes: tuple[str, ...]
    task: str
    in_channels: int
    ordinal: bool

    @property
    def meta(self) -> RunMeta:
        return RunMeta(dataset=self.name, task=self.task, ordinal=self.ordinal)


def _entries(info: Info, card: DatasetCard) -> tuple[str, ...]:
    """The bars of a distribution: the classes, plus the negative one of a binary dataset."""
    if info.task == "binary" and card.negative_class:
        return (*info.classes, card.negative_class)
    return info.classes


@dataclass(frozen=True)
class Found:
    """A dataset's files on this machine."""

    layout: local.Layout
    profile: str | None


def _imbalance(entries: tuple[str, ...], counts: list[int], multilabel: bool,
               labels_per_sample: float | None) -> tuple[float | None, str, str, str]:
    """(largest / smallest, largest, smallest, the sentence that reads it)."""
    hi, lo = int(np.argmax(counts)), int(np.argmin(counts))
    big, small = entries[hi], entries[lo]
    if counts[lo] == 0:
        text = tr("{small} has no samples in this split.", "{small} no tiene muestras en esta partición.", small=small)
        ratio = None
    else:
        ratio = counts[hi] / counts[lo]
        shown = fmt_int(ratio, 1)
        if ratio < 1.1:
            text = tr("The classes are almost balanced: the largest, {big}, has {r} times the samples of the smallest, {small}.",
                      "Las clases están casi equilibradas: la mayor, {big}, tiene {r} veces las muestras de la menor, {small}.",
                      big=big, small=small, r=shown)
        else:
            text = tr("The largest class, {big} ({nb}), has {r} times the samples of the smallest, {small} ({ns}).",
                      "La clase mayor, {big} ({nb}), tiene {r} veces las muestras de la menor, {small} ({ns}).",
                      big=big, small=small, r=shown, nb=fmt_int(counts[hi]), ns=fmt_int(counts[lo]))
    if multilabel and labels_per_sample is not None:
        text += " " + tr("A sample can have several labels: {x} on average.",
                         "Una muestra puede tener varias etiquetas: {x} de media.", x=fmt_int(labels_per_sample, 1))
    return ratio, big, small, text


def _split_view(split: str, n: int | None, counts: list[int], entries: tuple[str, ...], multilabel: bool,
                labels_per_sample: float | None = None,
                providers: tuple[tuple[str, int], ...] = ()) -> ds.SplitDistribution:
    ratio, big, small, text = _imbalance(entries, counts, multilabel, labels_per_sample)
    return ds.SplitDistribution(
        split=split, n=n, counts=counts, labels_per_sample=labels_per_sample,
        ratio=ratio, largest=big, smallest=small, providers=dict(providers), reading=text)


class DatasetCatalog:
    """The datasets of the registry with what this machine and the logs add to each."""

    def __init__(self, store: RunStore, profiles: ProfileStore, *, environ=None,
                 machines_dir: Path | None = None) -> None:
        self._store = store
        self._profiles = profiles
        self._environ = environ
        self._machines_dir = machines_dir
        self._lock = threading.Lock()
        self._memo: dict[tuple, Any] = {}
        self._images: OrderedDict[tuple, bytes] = OrderedDict()

    # ── registry ───────────────────────────────────────────────────────────────

    def infos(self) -> dict[str, Info]:
        raw = self._profiles.catalog()
        if raw is None:
            raise RegistryUnavailable(tr("The dataset registry could not be read.",
                                         "No se ha podido leer el registro de datasets."))
        return {n: Info(n, tuple(v["classes"]), v["task"], int(v["in_channels"]), bool(v["ordinal"]))
                for n, v in sorted(raw.items())}

    def info(self, name: str) -> Info:
        found = self.infos().get(name)
        if found is None:
            raise UnknownDataset(tr("Dataset not found", "Dataset no encontrado"))
        return found

    # ── this machine ───────────────────────────────────────────────────────────

    def locate(self, name: str) -> Found:
        """Where the files of ``name`` are on this machine (the layout is empty if nowhere)."""
        kwargs = {"environ": self._environ, "machines_dir": self._machines_dir}
        where = dataset_location(name, **kwargs)
        layout = local.Layout(root=where[1] if where else None)
        if name == "bigearthnet":
            paths = bigearthnet_paths(**kwargs)
            layout = local.Layout(root=Path(paths.root) if paths.root else None,
                                  metadata=Path(paths.metadata) if paths.metadata else None)
        return Found(layout, where[0] if where else None)

    def _memoised(self, kind: str, name: str, layout: local.Layout, compute):
        """``compute()`` once per version of the dataset's key file (its size and date)."""
        key_file = local.key_file(name, layout)
        try:
            st = key_file.stat() if key_file else None
        except OSError:
            st = None
        key = (kind, name, str(key_file), st.st_mtime_ns if st else 0, st.st_size if st else 0)
        with self._lock:
            if key not in self._memo:
                self._memo[key] = compute()
            return self._memo[key]

    def sizes(self, info: Info, found: Found) -> tuple[ds.DatasetSizes, str]:
        """(samples per split, where they come from): counted here if the files are here."""
        measured = (self._memoised("sizes", info.name, found.layout,
                                   lambda: local.split_sizes(info.name, found.layout))
                    if local.available(info.name, found.layout) else None)
        if measured:
            return ds.DatasetSizes(**measured), "metadata"
        card = card_of(info.name)
        if card.sizes:
            return ds.DatasetSizes(**dict(card.sizes)), "reference"
        return ds.DatasetSizes(), "unknown"

    def _counts(self, info: Info, found: Found) -> local.Counts | None:
        card = card_of(info.name)
        return self._memoised("counts", info.name, found.layout, lambda: local.counts(
            info.name, found.layout, info.classes, info.task, card.negative_class))

    def _examples(self, info: Info, found: Found) -> list[local.Example | None]:
        entries = _entries(info, card_of(info.name))
        return self._memoised("examples", info.name, found.layout, lambda: local.examples(
            info.name, found.layout, info.classes, info.task, len(entries)))

    def examples_here(self, name: str) -> tuple[local.Layout, list[local.Example]]:
        """Where ``name`` is on this machine and the examples of its classes that its page shows."""
        info, found = self.info(name), self.locate(name)
        return found.layout, [e for e in self._examples(info, found) if e is not None]

    # ── runs ───────────────────────────────────────────────────────────────────

    def _runs_of(self, name: str) -> list[RunInfo]:
        return [r for r in self._store.runs() if r.dataset == name]

    def missing_hint(self, info: Info) -> str:
        key = root_key(info.name)
        extra = tr(" (it serves every medmnist_* subset)", " (sirve para todos los subconjuntos medmnist_*)") \
            if key == FAMILY_KEY else ""
        what = {
            "bigearthnet": tr("the BigEarthNet-S2 folder and metadata.parquet (`root` and `metadata_dir`)",
                              "la carpeta BigEarthNet-S2 y metadata.parquet (`root` y `metadata_dir`)"),
        }.get(info.name, tr("the folder of the dataset", "la carpeta del dataset"))
        return tr("The data is not on this machine. Set `data_roots.{key}` in a machine profile "
                  "(`configs/machines/`, see `example.yaml`){extra} to {what}, and select it with PARAVIT_MACHINE.",
                  "Los datos no están en esta máquina. Hay que fijar `data_roots.{key}` en un perfil de máquina "
                  "(`configs/machines/`, ver `example.yaml`){extra} apuntando a {what}, y seleccionarlo con PARAVIT_MACHINE.",
                  key=key, extra=extra, what=what)

    # ── index ──────────────────────────────────────────────────────────────────

    def index(self) -> list[ds.DatasetRow]:
        rows = self._store.ranking_rows()
        best = {b.dataset: b for b in best_by_dataset(rows)}
        out = []
        for info in self.infos().values():
            card = card_of(info.name)
            found = self.locate(info.name)
            sizes, source = self.sizes(info, found)
            total = sum(v for v in sizes.model_dump().values() if v) or None
            top = best.get(info.name)
            out.append(ds.DatasetRow(
                name=info.name, headline=headline(info.name, card, total, len(info.classes)), task=info.task,
                ordinal=info.ordinal, n_classes=len(info.classes), in_channels=info.in_channels, sizes=sizes,
                total=total, size_source=source, unit=_units(card),
                metric_name=top.metric_name if top else (primary_name(info.name) or info.meta.metric.name), external=card.external,
                present=local.available(info.name, found.layout), downloadable=info.name in DATASET_BYTES,
                n_runs=sum(1 for r in rows if r.dataset == info.name),
                best=None if top is None else ds.DatasetBest(
                    run_id=top.run_id, title=top.title, model=top.model, metric_name=top.metric_name,
                    primary=top.primary, missing_metric=top.missing_metric, best_val=top.best_val, test=top.test, n_runs=top.n_runs,
                    n_without_metric=top.n_without_metric)))
        return out

    # ── one dataset ────────────────────────────────────────────────────────────

    def view(self, name: str) -> ds.DatasetView:
        info = self.info(name)
        card = card_of(name)
        found = self.locate(name)
        sizes, size_source = self.sizes(info, found)
        total = sum(v for v in sizes.model_dump().values() if v) or None
        present = local.available(name, found.layout)
        images = present and (name != "bigearthnet" or found.layout.root is not None)
        data = ds.DatasetData(
            present=present, images=images, key=root_key(name), profile=found.profile,
            path=str(found.layout.root) if found.layout.root else None,
            hint="" if present else self.missing_hint(info))
        rows = self._store.ranking_rows()
        return ds.DatasetView(
            name=name, headline=headline(name, card, total, len(info.classes)), task=info.task,
            ordinal=info.ordinal, classes=list(info.classes), in_channels=info.in_channels, unit=_units(card),
            sizes=sizes, size_source=size_source, external=card.external,
            facts=self._facts(info, card, data), links=_links(card), data=data,
            distribution=self._distribution(info, card, found),
            examples=self._example_list(info, card, found, images),
            copies=_copies(name), origin=_origin(hf_store.read_meta(name, found.layout.root)),
            runs=self._runs(info, rows))

    def _facts(self, info: Info, card: DatasetCard, data: ds.DatasetData) -> list[ds.DatasetFact]:
        meta = info.meta
        out = [
            ds.DatasetFact(key="task", label=tr("Task", "Tarea"), value=task_label(info.task, info.ordinal)),
            ds.DatasetFact(key="metric", label=tr("Main metric", "Métrica principal"),
                           value=long_name_text(metric_info(card.primary_metric) if card.primary_metric else meta.metric)),
            ds.DatasetFact(key="loss", label=tr("Loss", "Pérdida"), value=self._loss(info)),
        ]
        if card.providers:
            names = ", ".join(_PROVIDER_NAMES.get(p, p) for p in card.providers)
            out.append(ds.DatasetFact(key="providers", label=tr("Hospitals", "Hospitales"), value=names))
        plain = _RGB if info.in_channels == 3 else _GRAY
        sample = _HUB if hf_store.is_hub(info.name) else _SAMPLES.get(info.name, plain)
        out.append(ds.DatasetFact(key="sample", label=tr("A sample", "Una muestra"), value=tr(*sample)))
        out.append(ds.DatasetFact(
            key="input", label=tr("Model input", "Entrada del modelo"),
            value=tr("{s} x {s} px by default, {c} {w}", "{s} x {s} px por omisión, {c} {w}",
                     s=card.input_size, c=info.in_channels,
                     w=tr("channel", "canal") if info.in_channels < 2 else tr("channels", "canales"))))
        if card.license:
            out.append(ds.DatasetFact(key="license", label=tr("License", "Licencia"), value=card.license))
        if card.source:
            out.append(ds.DatasetFact(key="source", label=tr("Source", "Fuente"), value=card.source))
        if card.external:
            out.append(ds.DatasetFact(
                key="use", label=tr("Use", "Uso"),
                value=tr("External validation of models trained on PANDA; it is not trained on",
                         "Validación externa de modelos entrenados en PANDA; no se entrena con él")))
        where = (tr("Yes, in profile {p}", "Sí, en el perfil {p}", p=data.profile) if data.profile
                 else tr("Yes", "Sí")) if data.present else tr("No", "No")
        out.append(ds.DatasetFact(key="machine", label=tr("On this machine", "En esta máquina"), value=where))
        return out

    @staticmethod
    def _loss(info: Info) -> str:
        base = info.meta.loss_label
        if info.ordinal:
            return tr("{b}, or CE + EMD for ordered classes", "{b}, o CE + EMD para clases ordenadas", b=base)
        return base + tr(*_LOSS_NOTE.get(info.task, ("", "")))

    # distribution

    def _distribution(self, info: Info, card: DatasetCard, found: Found) -> ds.DatasetDistribution:
        entries = _entries(info, card)
        multilabel = info.task == "multilabel"
        counted = self._counts(info, found) if local.available(info.name, found.layout) else None
        if counted is not None:
            splits = [_split_view(s.split, s.n, list(s.counts), counted.classes, multilabel, s.labels_per_sample,
                                  s.providers) for s in counted.splits]
            return ds.DatasetDistribution(
                source="metadata", source_text=self._counted_text(info), classes=list(counted.classes),
                splits=splits)
        from_run = self._from_run(info, card)
        if from_run is not None:
            return from_run
        if info.name == "bigearthnet":
            table = class_distribution_approximate()
            counts = [int(c) for c in table["train_count"]]
            entries = tuple(table["class"])
            return ds.DatasetDistribution(
                source="reference", approximate=True,
                source_text=tr("Approximate figures included with the project (the official statistics of "
                               "the release, not counted here): the data is not on this machine. Patches "
                               "carry several labels, so the counts do not add up to the number of patches.",
                               "Cifras aproximadas incluidas en el proyecto (las estadísticas oficiales de la "
                               "versión, no contadas aquí): los datos no están en esta máquina. Los parches "
                               "llevan varias etiquetas, así que las cuentas no suman el número de parches."),
                classes=list(entries),
                splits=[_split_view("train", None, counts, entries, True)])
        return ds.DatasetDistribution(
            source="none", classes=list(entries), splits=[],
            source_text=tr("No figures: the data is not on this machine and no run of this dataset left its class counts.",
                           "Sin cifras: los datos no están en esta máquina y ningún run de este dataset dejó sus cuentas por clase."))

    @staticmethod
    def _counted_text(info: Info) -> str:
        what = {
            "bigearthnet": "metadata.parquet",
            **{n: "train.csv, splits.csv" for n in local.PANDA_FAMILY},
        }.get(info.name) or (hf_store.INDEX if hf_store.is_hub(info.name) else f"{local.medmnist_flag(info.name)}.npz")
        return tr("Counted on the files of this machine ({what}).",
                  "Contado sobre los ficheros de esta máquina ({what}).", what=what)

    def _from_run(self, info: Info, card: DatasetCard) -> ds.DatasetDistribution | None:
        """The validation counts of the newest run of the dataset whose monitor saved them."""
        for run in sorted(self._runs_of(info.name), key=lambda r: r.sort_key, reverse=True):
            found = val_class_counts(inspect_dir_of(run))
            if found is None:
                continue
            classes, counts = found
            entries = tuple(classes)
            vals = [int(c) for c in counts]
            n_val = run.meta.n_val if run.meta and run.meta.n_val else None
            if info.task == "binary" and card.negative_class and n_val:
                entries = (*entries, card.negative_class)
                vals.append(max(n_val - vals[0], 0))
            multilabel = info.task == "multilabel"
            return ds.DatasetDistribution(
                source="run", run_id=run.run_id, classes=list(entries),
                source_text=tr("Measured on the validation set from the monitor of run {run}: the data is not on "
                               "this machine.", "Medido sobre el conjunto de validación a partir del monitor del "
                               "run {run}: los datos no están en esta máquina.", run=run.run_id),
                splits=[_split_view("val", n_val if n_val else (None if multilabel else sum(vals)),
                                    vals, entries, multilabel)])
        return None

    # examples

    def _example_list(self, info: Info, card: DatasetCard, found: Found, images: bool) -> ds.DatasetExamples:
        if not images:
            return ds.DatasetExamples(available=False, items=[], hint=self.missing_hint(info))
        entries = _entries(info, card)
        picks = self._examples(info, found)
        items = [ds.DatasetExample(index=k, label=entries[k], note=p.note, labels=list(p.labels))
                 for k, p in enumerate(picks) if p is not None]
        if info.name == "bigearthnet":
            how = tr("One patch per class, each one different; the caption lists all its labels.",
                     "Un parche por clase, todos distintos; el pie enumera todas sus etiquetas.")
        elif info.name in local.PANDA_FAMILY:
            how = tr("One mosaic per grade: the first one by file name in the first split that has the grade "
                     "(train, then val, then test), as the model receives it before resizing.",
                     "Un mosaico por grado: el primero por nombre de fichero de la primera partición que tiene el grado "
                     "(train, luego val, luego test), tal como lo recibe el modelo antes de reescalarlo.")
        elif hf_store.is_hub(info.name):
            how = tr("The first training image of each class.", "La primera imagen de entrenamiento de cada clase.")
        else:
            how = tr("The first training image of each class, enlarged from its original size.",
                     "La primera imagen de entrenamiento de cada clase, ampliada desde su tamaño original.")
        return ds.DatasetExamples(available=bool(items), items=items, hint=how if items else
                                  tr("This dataset has no example pictures here.", "Este dataset no tiene imágenes de ejemplo aquí."))

    def image(self, name: str, k: int) -> bytes:
        """The JPEG of the example of entry ``k``; ``UnknownClass`` if there is none."""
        info = self.info(name)
        card = card_of(name)
        found = self.locate(name)
        entries = _entries(info, card)
        if not 0 <= k < len(entries) or not local.available(name, found.layout):
            raise UnknownClass(tr("No example for that class", "No hay ejemplo para esa clase"))
        pick = self._examples(info, found)[k]
        if pick is None:
            raise UnknownClass(tr("No example for that class", "No hay ejemplo para esa clase"))
        key = (name, k, str(local.key_file(name, found.layout)), str(found.layout.root))
        with self._lock:
            cached = self._images.get(key)
            if cached is not None:
                self._images.move_to_end(key)
                return cached
        data = local.render(name, found.layout, pick)
        if data is None:
            raise UnknownClass(tr("No example for that class", "No hay ejemplo para esa clase"))
        with self._lock:
            self._images[key] = data
            while len(self._images) > _IMAGE_CACHE:
                self._images.popitem(last=False)
        return data

    # runs

    def _runs(self, info: Info, rows: list[run_schemas.RunRow]) -> ds.DatasetRuns:
        mine = [r for r in rows if r.dataset == info.name]
        ranked = top_runs(rows, info.name, MAX_BEST)
        if ranked is None:
            return ds.DatasetRuns(metric_name=primary_name(info.name), primary=primary_name(info.name) is not None,
                                  n_runs=len(mine), n_scored=0, best=[], near=worth.NEAR)
        pool, top = ranked
        near = worth.near_of(pool.metric)
        return ds.DatasetRuns(
            metric_name=pool.metric, primary=pool.primary, missing_metric=pool.missing, n_runs=len(mine), n_scored=len(pool.runs),
            n_without_metric=pool.n_without_metric,
            best=[ds.DatasetRunRow(run_id=r.id, title=r.title, model=r.model, started_at=r.started_at,
                                   best_val=r.best_val, test=r.test, state=r.state, state_label=state_label(r.state))
                  for r in top],
            near=near, worth=_worth(pool.runs, near))


def _worth(rows: list[run_schemas.RunRow], near: float) -> list[ds.WorthMachine]:
    """What each run reached against its time, machine by machine: only the runs that ended on their own."""
    by_env: dict[str, list[run_schemas.RunRow]] = {}
    for r in rows:
        if r.state in ENDED and r.duration_s and r.best_val is not None:
            by_env.setdefault(r.env, []).append(r)
    out = []
    for env, mine in sorted(by_env.items(), key=lambda e: (-len(e[1]), e[0])):
        if len(mine) < MIN_WORTH:
            continue
        mine.sort(key=lambda r: (r.duration_s, r.started_at))
        seconds, values = [r.duration_s for r in mine], [r.best_val for r in mine]
        edge, enough = worth.frontier(seconds, values), worth.enough(seconds, values, near)
        out.append(ds.WorthMachine(
            env=env, best=mine[edge[-1]].id, enough=None if enough is None else mine[enough].id,
            runs=[ds.WorthRun(run_id=r.id, title=r.title, model=r.model, seconds=r.duration_s, value=r.best_val, edge=i in edge)
                  for i, r in enumerate(mine)]))
    return out


#: What is published about a dataset and the search cannot see (docs/datasets/copias.md).
_KNOWN_LEAKS = {"medmnist_derma": (
    "By lesion there are many more: 886 images of lesions that are both in train and in test "
    "(Abhishek et al., 2025).",
    "Por lesión son muchas más: 886 imágenes de lesiones que están a la vez en train y en test "
    "(Abhishek et al., 2025).")}


def _copies_reading(splits: list[ds.SplitCopies]) -> str:
    """What the copies in train mean for the metrics of validation (it ranks the runs) and test."""
    held = [s for s in splits if s.in_train is not None]
    if not any(s.in_train for s in held):
        return tr("No copy of a test or validation sample was found in train.",
                  "No se ha encontrado en train ninguna copia de las muestras de test o validación.")
    if all(s.in_train * 100 < s.n for s in held):
        return tr("Copies found in train: {n}, less than 1% of test and of validation. They are unlikely to "
                  "change the metrics.",
                  "Copias encontradas en train: {n}, menos del 1 % de test y de validación. Es poco probable que "
                  "cambien las métricas.", n=fmt_int(sum(s.in_train for s in held)))
    shares = {s.split: pct(fmt_int(100 * s.in_train / s.n, 0 if s.in_train * 10 >= s.n else 1)) for s in held}
    names = {"test": tr("{p} of test", "el {p} de test"), "val": tr("{p} of validation", "el {p} de validación")}
    parts = tr(" and ", " y ").join(names[k].format(p=shares[k]) for k in ("test", "val") if k in shares)
    return tr("At least {parts} has a copy in train: getting those right is partly memory, so the metrics may be "
              "better than they should.",
              "Al menos {parts} tiene una copia en train: acertar esas muestras es en parte memoria, así que las "
              "métricas pueden salir mejor de lo debido.", parts=parts)


def _copies(name: str) -> ds.DatasetCopies | None:
    found = copies.report(name)
    if found is None:
        return None
    splits = [ds.SplitCopies(split=s, n=c["n"], copies=c["copies"],
                             in_train=None if s == "train" else len(c["in_train"]))
              for s, c in found["splits"].items()]
    note = _KNOWN_LEAKS.get(name)
    return ds.DatasetCopies(reading=" ".join([_copies_reading(splits), *([tr(*note)] if note else [])]),
                            groups=found["groups"], different_label=found["different_label"],
                            splits=splits)


def _split_notes(meta: hf_store.Meta, names: dict[str, str]) -> list[str]:
    """Where its splits come from."""
    out = []
    if meta.remade:
        shares = tr(" and ", " y ").join(tr("{n} of the {t} images of {s}", "{n} de las {t} imágenes de {s}", n=fmt_int(n), t=fmt_int(t), s=names[s])
                                         for s, (n, t) in sorted(meta.remade.items(), reverse=True))
        out.append(tr("The splits of its author could not measure anything: {x} were also in train, the very same file. "
                      "Repeated images were left out ({r}) and the splits made again, a tenth for each of the two.",
                      "Las particiones de su autor no servían para medir: {x} estaban también en train, el mismo fichero. "
                      "Se han quitado las repetidas ({r}) y se han rehecho las particiones, con una décima parte para cada una de las dos.", x=shares, r=fmt_int(meta.skipped.get("repeated", 0))))
    if meta.made:
        which = (tr(" or ", " ni ") if len(meta.made) > 1 else "").join(names[s] for s in meta.made)
        if not meta.remade:
            out.append(tr("Its author does not publish {w}: a tenth of train is set aside, always the same images.",
                          "Su autor no publica {w}: se aparta una décima parte de train, siempre las mismas imágenes.", w=which)
                       if len(meta.made) == 1 else
                       tr("Its author does not publish {w}: a tenth of train is set aside for each, always the same images.",
                          "Su autor no publica {w}: se aparta de train una décima parte para cada una, siempre las mismas imágenes.", w=which))
        out.append(tr("What is taken from train keeps together the images with the same “{c}”.",
                      "Lo que se aparta de train mantiene juntas las imágenes con el mismo «{c}».", c=meta.grouped_by) if meta.grouped_by else
                   tr("It does not say which images are of the same subject: if there are several, they may be split between train and the rest.",
                      "No dice qué imágenes son del mismo sujeto: si hay varias, pueden estar repartidas entre train y las demás."))
    return out


def _hub_notes(meta: hf_store.Meta) -> list[str]:
    """What has to be known before believing its metrics."""
    names = {"val": tr("validation", "validación"), "test": "test"}
    out = _split_notes(meta, names)
    for found, one in ((meta.copies, tr("Images of {s} that are also in train, the very same file: {n} of {t}. Getting them right is partly memory.",
                                        "Imágenes de {s} que están también en train, el mismo fichero: {n} de {t}. Acertarlas es en parte memoria.")),
                       (meta.shared, tr("Images of {s} whose “{c}” is also in train: {n} of {t}. The metrics may be better than they should.",
                                        "Imágenes de {s} cuyo «{c}» está también en train: {n} de {t}. Las métricas pueden salir mejor de lo debido."))):
        out += [one.format(n=fmt_int(n), t=fmt_int(meta.splits[s]), s=names[s], c=meta.grouped_by) for s, n in sorted(found.items(), reverse=True)]
    if meta.ungrouped:
        out.append(tr("Its column “{c}” has too few groups to keep each one in a single split: if it is the subject, the metrics may be "
                      "better than they should.", "Su columna «{c}» tiene muy pocos grupos para dejar cada uno en una sola partición: si es el "
                      "sujeto, las métricas pueden salir mejor de lo debido.", c=meta.ungrouped))
    out += [tr("Classes without images in {s}: {c}. They count as zero in the macro F1.",
               "Clases sin imágenes en {s}: {c}. En el F1 macro cuentan como cero.", s=names.get(s, s),
               c=", ".join(missing[:5]) + (tr(" and {n} more", " y {n} más", n=len(missing) - 5) if len(missing) > 5 else ""))
            for s, missing in meta.absent.items()]
    if meta.partial:
        out.append(tr("Hugging Face only prepares the first part of this dataset: it is not complete.",
                      "Hugging Face solo prepara la primera parte de este dataset: no está completo."))
    if n := meta.skipped.get("unlabelled"):
        out.append(tr("Images without a class, left out: {n}.", "Imágenes sin clase, que se han dejado fuera: {n}.", n=fmt_int(n)))
    if n := meta.skipped.get("unreadable"):
        out.append(tr("Images that cannot be read, left out: {n}.", "Imágenes que no se pueden leer, que se han dejado fuera: {n}.", n=fmt_int(n)))
    if not meta.license:
        out.append(tr("It does not declare a licence: ask its author before using it.",
                      "No declara licencia: antes de usarlo hay que preguntar a su autor."))
    return out


def _origin(meta: hf_store.Meta | None) -> ds.DatasetOrigin | None:
    if meta is None:
        return None
    return ds.DatasetOrigin(id=meta.id, url=meta.url, revision=meta.revision, column=meta.column, downloaded=meta.downloaded,
                            config=f"configs/{meta.name}.local.yaml", notes=_hub_notes(meta))


def _links(card: DatasetCard) -> list[ds.DatasetLink]:
    out = []
    if card.url:
        out.append(ds.DatasetLink(label=tr("Original source", "Fuente original"), url=card.url))
    if card.doc:
        out.append(ds.DatasetLink(
            label=tr("Project notes on the dataset", "Notas del proyecto sobre el dataset"),
            url=f"https://github.com/alerguezrojas/tfg-distributed-transformers/blob/develop/docs/datasets/{card.doc}"))
    return out
