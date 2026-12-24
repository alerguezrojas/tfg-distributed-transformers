"""Explorar en Hugging Face (``/api/explore/hub``): buscar datasets de imágenes y mirarlos por dentro.

La búsqueda sale del equipo: solo se hace cuando se pide (nunca al escribir) y la web lo avisa. El cliente está en
``src/explore/hub.py``.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from starlette.responses import Response

from src.api import explore_schemas as es
from src.explore import hub
from src.i18n import tr

router = APIRouter(prefix="/api/explore/hub", tags=["explore"])

_ID = Query(max_length=200, description="``owner/name``")

_NOTES = {
    "labelled": ("Each image comes with its class: a network can learn from it.",
                 "Cada imagen trae su clase: una red puede aprender de él."),
    "choose": ("It has images, but does not say which column is the class. These could be.",
               "Tiene imágenes, pero no dice qué columna es la clase. Estas podrían serlo."),
    "unlabelled": ("It has images but no column of classes that can be recognised.",
                   "Tiene imágenes, pero ninguna columna de clases que se reconozca."),
    "no_images": ("The viewer of Hugging Face finds no images in it.",
                  "El visor de Hugging Face no encuentra imágenes en él."),
    "gated": ("Its author asks for an account and for accepting some terms: it can only be seen on its own page.",
              "Su autor pide una cuenta y aceptar unas condiciones: solo se puede ver en su página."),
    "no_viewer": ("The viewer of Hugging Face cannot open it, so its images and classes are not shown here.",
                  "El visor de Hugging Face no puede abrirlo, así que aquí no se ven sus imágenes ni sus clases."),
}


def _failure(err: hub.HubError) -> HTTPException:
    return HTTPException(status_code=err.status, detail=str(err))


def _dataset(d: hub.Found) -> es.HubDataset:
    return es.HubDataset(
        id=d.id, description=d.description, downloads=d.downloads, likes=d.likes,
        license="" if d.license == "unknown" else d.license, non_commercial="-nc" in d.license,
        at_least=d.size[0], at_most=d.size[1], gated=d.gated, classification=d.classification, updated=d.updated,
        url=f"{hub.HUB}/datasets/{d.id}")


def _label(x: hub.Label) -> es.HubLabel:
    counts = x.counts or (None,) * len(x.classes)
    return es.HubLabel(column=x.column, multi=x.multi, declared=x.declared,
                       classes=[es.HubClass(name=n, count=c) for n, c in zip(x.classes, counts, strict=True)])


def _fit(data: hub.Inside) -> str:
    if not data.image:
        return "no_images"
    if not data.labels:
        return "unlabelled"
    return "labelled" if sum(x.declared for x in data.labels) == 1 else "choose"


def detail(dataset: str) -> es.HubDetail:
    found = hub.about(dataset)
    data = None
    if not found.gated:
        try:
            data = hub.inside(dataset)
        except hub.HubError as err:
            if err.status == 503:            # the connection, not the dataset
                raise
    if data is None:
        fit = "gated" if found.gated else "no_viewer"
        return es.HubDetail(dataset=_dataset(found), fit=fit, note=tr(*_NOTES[fit]))
    fit = _fit(data)
    return es.HubDetail(
        dataset=_dataset(found), fit=fit, note=tr(*_NOTES[fit]), config=data.config, configs=data.configs, split=data.split,
        splits=[es.HubSplit(name=n, images=c) for n, c in data.splits], bytes=data.bytes or None, width=data.width,
        partial=data.partial, labels=[_label(x) for x in data.labels])


@router.get("/search", response_model=es.HubSearch, summary="Search datasets on Hugging Face")
def search(q: str = Query(min_length=2, max_length=80)) -> es.HubSearch:
    """Sends the text to Hugging Face. Datasets of image classification first, then others with images."""
    try:
        return es.HubSearch(text=q, datasets=[_dataset(d) for d in hub.search(q)])
    except hub.HubError as err:
        raise _failure(err) from err


@router.get("/dataset", response_model=es.HubDetail, summary="A dataset of Hugging Face from the inside")
def get_dataset(dataset: str = _ID) -> es.HubDetail:
    """Its size, classes and whether a network could learn from it. Nothing is downloaded."""
    try:
        return detail(dataset)
    except hub.HubError as err:
        raise _failure(err) from err


@router.get("/samples", response_model=es.HubSamples, summary="Pictures from all along a dataset")
def get_samples(dataset: str = _ID) -> es.HubSamples:
    try:
        return es.HubSamples(samples=[es.HubSample(k=k, labels=s.labels) for k, s in enumerate(hub.spread_samples(dataset))])
    except hub.HubError as err:
        raise _failure(err) from err


@router.get("/picture", summary="One picture of a dataset, small", response_class=Response)
def get_picture(dataset: str = _ID, k: int = Query(0, ge=0, lt=hub.SAMPLES), spread: bool = False) -> Response:
    """A JPEG of up to 320 px, encoded again here: the browser never talks to Hugging Face."""
    try:
        data = hub.picture(dataset, k, spread)
    except hub.HubError as err:
        raise _failure(err) from err
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})
