"""Explorar: lo que se puede descargar y probar, con el motivo de cada recomendación.

Sin torch. Las redes y sus estantes los da ``src/explore/catalog.py``; aquí se ponen las frases, lo que los
runs ya han probado y el estado de cada descarga.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from src.api import explore_schemas as es
from src.api.datasets import DatasetCatalog, headline
from src.api.service import RunStore
from src.data import hf_store
from src.data.cards import card_of
from src.explore import catalog, families, fetch, hub_fetch, local
from src.i18n import fmt_int, pct, tr
from src.jobs import downloads, runner
from src.models.cards import split_tag

PICTURES = Path(__file__).resolve().parents[2] / "frontend" / "public" / "explore"

_SHELVES = {
    "better": (("More accurate than ViT-B/16, at its size or below", "Aciertan más que ViT-B/16, con su tamaño o menos"),
               ("The best of each family. ViT-B/16, the network this project trains most, gets {top1} with {size} million parameters.",
                "La mejor de cada familia. ViT-B/16, la que más entrena el proyecto, llega a {top1} con {size} millones de parámetros.")),
    "families": (("Families this project has not tried", "Familias que este proyecto no ha probado"),
                 ("Up to 30 million parameters: they train at ease on a GPU of 8 GB.",
                  "Hasta 30 millones de parámetros: se entrenan con holgura en una GPU de 8 GB.")),
    "small": (("Small and good", "Pequeñas y buenas"),
              ("Under 10 million parameters, for quick trials.", "Menos de 10 millones de parámetros, para probar rápido.")),
    "unlabelled": (("They learnt without labels", "Aprendieron sin etiquetas"),
                   ("Useful when the images look nothing like ImageNet, as in medicine or satellite.",
                    "Útiles cuando las imágenes no se parecen a ImageNet, como en medicina o satélite.")),
    "recent": (("New in timm", "Lo último en llegar a timm"),
               ("The latest weights published, one per family.", "Los últimos pesos publicados, uno por familia.")),
}

_LESSON = {
    "dinov2": ("Learnt from 142 million images with no labels (DINOv2)", "Aprendió con 142 millones de imágenes sin etiquetas (DINOv2)"),
    "dinov3": ("Learnt from 1,689 million images with no labels (DINOv3)", "Aprendió con 1689 millones de imágenes sin etiquetas (DINOv3)"),
    "masked": ("Learnt by filling in the hidden parts of images", "Aprendió completando las partes ocultas de las imágenes"),
    "dino": ("Learnt from ImageNet without looking at the labels (DINO)", "Aprendió con ImageNet sin mirar las etiquetas (DINO)"),
}

#: Shelves of datasets: key, title, note and what each one brings.
_DATASETS = (
    ("quick", ("Quick to train", "Rápidos de entrenar"),
     ("Few images: an epoch takes seconds.", "Pocas imágenes: una época dura segundos."), {
         "medmnist_retina": ("Few images and ordered grades, like PANDA: it tests what a network does with little data",
                             "Pocas imágenes y grados ordenados, como PANDA: prueba qué hace una red con pocos datos"),
         "medmnist_pneumonia": ("One yes or no question on a chest X-ray", "Una sola pregunta de sí o no sobre una radiografía de tórax"),
         "medmnist_blood": ("Eight kinds of cell that differ in shape and colour", "Ocho tipos de célula que se distinguen por la forma y el color")}),
    ("large", ("With many images", "Con muchas imágenes"),
     ("To see how a training scales, or to compare strategies.", "Para ver cómo escala un entrenamiento o comparar estrategias."), {
         "medmnist_oct": ("Four diagnoses on a slice of the retina, with very uneven classes",
                          "Cuatro diagnósticos sobre un corte de la retina, con clases muy desiguales"),
         "medmnist_tissue": ("The largest of the collection: kidney cells under fluorescence",
                             "El mayor de la colección: células de riñón por fluorescencia")}),
    ("planes", ("One problem seen from three sides", "Un mismo problema visto desde tres lados"),
     ("The same eleven organs in CT, cut in three directions: train on one and compare.",
      "Los mismos once órganos en TC, cortados en tres direcciones: entrenar con uno y comparar."), {
         "medmnist_organa": ("Seen from above (axial)", "Vistos desde arriba (axial)"),
         "medmnist_organc": ("Seen from the front (coronal)", "Vistos de frente (coronal)"),
         "medmnist_organs": ("Seen from the side (sagittal)", "Vistos de lado (sagital)")}),
)


def _pct(value: float) -> str:
    return pct(fmt_int(value, 1))


def _outline(m: catalog.TimmModel) -> list[es.OutlineRun]:
    shape = catalog.shapes().get(m.architecture)
    return [es.OutlineRun(blocks=n, grid=g, channels=c, attention=a) for n, g, c, a in shape.runs] if shape else []


class Explorer:
    """The catalogue of what can be downloaded, with what this machine already has."""

    def __init__(self, store: RunStore, datasets: DatasetCatalog, jobs_dir: Path) -> None:
        self._store, self._datasets, self._jobs_dir = store, datasets, jobs_dir

    # ── downloads ──────────────────────────────────────────────────────────────

    @staticmethod
    def _state(here: bool, total: int, last: downloads.Download | None) -> es.DownloadState:
        if last is not None and last.status == runner.RUNNING:
            return es.DownloadState(state="running", job_id=last.id, done=last.done, total=last.total or total)
        if here:
            return es.DownloadState(state="here", done=total, total=total)
        if last is not None and not last.stopped and last.status != runner.FINISHED:
            return es.DownloadState(state="failed", job_id=last.id, total=total, error=last.error or tr(
                "The download was cut.", "La descarga se cortó."))
        return es.DownloadState(state="absent", total=total)

    def hub_training(self, target: str) -> es.HubTraining:
        """Whether ``owner/name[:column]`` can be brought to train with it, and how that goes."""
        try:
            p = hub_fetch.plan(target)
        except hub_fetch.CannotTrain as err:
            return es.HubTraining(target=target, name="", config="", why_not=str(err), download=es.DownloadState(state="absent", total=0))
        meta = hf_store.read_meta(p.name)
        here = meta is not None and (meta.id, meta.column) == (p.id, p.label.column)
        return es.HubTraining(
            target=p.target, name=p.name, config=f"configs/{hub_fetch.config_path(p.name).name}", made=list(p.made), grouped_by=p.group,
            partial=p.partial, download=self._state(here, p.bytes, downloads.latest(self._jobs_dir).get(("hub", p.target))),
            why_not="" if hf_store.root_folder() else tr(
                "this machine has no folder for them: set data_roots.huggingface in its profile (configs/machines/)",
                "esta máquina no tiene carpeta para ellos: hay que indicar data_roots.huggingface en su perfil (configs/machines/)"))

    def download_state(self, kind: str, name: str) -> es.DownloadState:
        if kind == "hub":
            return self.hub_training(name).download
        here = name in local.downloaded_models() if kind == "model" else local.dataset_here(name)
        return self._state(here, fetch.size_of(kind, name), downloads.latest(self._jobs_dir).get((kind, name)))

    # ── networks ───────────────────────────────────────────────────────────────

    @staticmethod
    def _reason(shelf: str, m: catalog.TimmModel) -> str:
        """What its figures do not say; '' when they are the reason."""
        lesson = catalog.unlabelled(m)
        return tr(*_LESSON[lesson]) if lesson and shelf in ("unlabelled", "search") else ""

    @staticmethod
    def _note(shelf: str) -> str:
        base = catalog.models()[catalog.REFERENCE]
        return tr(*_SHELVES[shelf][1], top1=_pct(base.top1), size=fmt_int(base.params_m, 1))

    def _model(self, m: catalog.TimmModel, shelf: str, here: set[str], last: dict) -> es.ExploreModel:
        return es.ExploreModel(
            name=m.name, family=m.family, family_label=families.label(m.family), idea=tr(*families.idea(m.family)),
            reason=self._reason(shelf, m), params_m=m.params_m, top1=m.top1, top1_px=m.top1_px, img_size=m.input,
            resize_to=m.resize_to, license=m.license, non_commercial="-nc" in m.license, created=m.created,
            checked=m.checked, url=f"https://huggingface.co/{m.repo}", downloads=m.downloads, outline=_outline(m),
            download=self._state(m.name in here, m.bytes, last.get(("model", m.name))))

    def models(self) -> es.ExploreModels:
        tried = {split_tag(r.model)[0] for r in self._store.runs() if r.model}
        tried_families = {m.family for m in catalog.models().values() if m.architecture in tried}
        here, last = local.downloaded_models(), downloads.latest(self._jobs_dir)
        shelves = [es.ModelShelf(key=key, title=tr(*_SHELVES[key][0]), note=self._note(key),
                                 models=[self._model(m, key, here, last) for m in found])
                   for key, found in catalog.shelves(tried, tried_families).items()]
        base = catalog.models()[catalog.REFERENCE]
        points = [es.ModelPointXY(name=m.name, params_m=m.params_m, top1=m.top1) for m in catalog.models().values()
                  if m.checked and m.top1 is not None and m.top1_px <= catalog.COMPARABLE_PX]
        return es.ExploreModels(built=catalog.built(), total=len(catalog.models()), shelves=shelves, points=points,
                                reference=es.ModelPointXY(name=base.name, params_m=base.params_m, top1=base.top1))

    def families(self) -> es.ExploreFamilies:
        architectures = {m.architecture: m.family for m in catalog.models().values()}
        runs = Counter(architectures.get(split_tag(r.model)[0]) for r in self._store.runs() if r.model)
        out = []
        for f in catalog.by_family():
            sizes, best = [m.params_m for m in f.models], f.best
            out.append(es.ExploreFamily(
                key=f.key, label=families.label(f.key), idea=tr(*families.idea(f.key)), n_models=len(f.models), n_runs=runs[f.key],
                downloads=f.downloads, params_m=(min(sizes), max(sizes)), top1=best.top1 if best else None,
                face=f.face.name, outline=_outline(f.face)))
        return es.ExploreFamilies(built=catalog.built(), total=len(catalog.models()), families=out)

    def search_models(self, text: str, limit: int, offset: int, family: str = "") -> es.ModelSearch:
        total, found = catalog.search(text, limit, offset, family)
        here, last = local.downloaded_models(), downloads.latest(self._jobs_dir)
        return es.ModelSearch(total=total, models=[self._model(m, "search", here, last) for m in found])

    # ── datasets ───────────────────────────────────────────────────────────────

    def datasets(self) -> es.ExploreDatasets:
        infos, last = self._datasets.infos(), downloads.latest(self._jobs_dir)
        shelves = []
        for key, title, note, members in _DATASETS:
            found = []
            for name, reason in members.items():
                info, card = infos[name], card_of(name)
                found.append(es.ExploreDataset(
                    name=name, headline=headline(name, card, card.total, len(info.classes)), reason=tr(*reason),
                    task=info.task, ordinal=info.ordinal, n_classes=len(info.classes), n_images=card.total,
                    license=card.license or "", source=card.source or "", url=card.url or "",
                    config=f"configs/{name}_local.yaml", pictures=len(list(PICTURES.glob(f"{name}_*.png"))),
                    download=self._state(local.dataset_here(name), local.DATASET_BYTES[name], last.get(("dataset", name)))))
            shelves.append(es.DatasetShelf(key=key, title=tr(*title), note=tr(*note), datasets=found))
        return es.ExploreDatasets(shelves=shelves, folder=local.dataset_folder("medmnist_blood") is not None)
