"""Modelos de Explorar (``/api/explore``, ``/api/downloads``): qué se puede probar y su descarga."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["model", "dataset", "hub"]


class DownloadState(BaseModel):
    """Where a download stands."""

    state: Literal["here", "absent", "running", "failed"] = Field(
        description="here: on this machine; absent: it can be downloaded; running: on its way; failed: the last try did not end well.")
    job_id: str | None = Field(None, description="The download running or failed.")
    done: int = Field(0, description="Bytes received.")
    total: int = Field(description="Bytes of the whole file.")
    error: str = Field("", description="Why it failed.")


class OutlineRun(BaseModel):
    """Equal blocks in a row."""

    blocks: int
    grid: int = Field(description="Positions per side of what they work on.")
    channels: int
    attention: bool = Field(description="They have attention between positions.")


class ExploreModel(BaseModel):
    """A network of timm the project can train."""

    name: str = Field(description="`model.name` for a config, weights tag included.")
    family: str
    family_label: str
    idea: str = Field(description="What sets its family apart, in the language of the request ('' if not described).")
    reason: str = Field(description="What its figures do not say (how it learnt); '' when there is nothing to add.")
    params_m: float
    top1: float | None = Field(description="ImageNet-1k accuracy (%) published by timm.")
    top1_px: int | None
    img_size: int = Field(description="Side (px) of the images it was prepared for.")
    resize_to: int | None = Field(description="`model.img_size` to train it on 224 px images, when it needs it.")
    license: str
    non_commercial: bool
    created: str = Field(description="Date its weights were published (ISO).")
    checked: bool = Field(description="Built with the project's classifier and tried with a 224 px image.")
    url: str
    downloads: int = Field(description="Downloads of its weights in the month before the catalogue was built.")
    outline: list[OutlineRun] = Field(description="Its blocks, measured at its own image size; empty if it could not be.")
    download: DownloadState


class ExploreFamily(BaseModel):
    """A family of networks of timm."""

    key: str
    label: str
    idea: str = Field(description="What sets it apart, in the language of the request ('' if not described).")
    n_models: int
    n_runs: int = Field(description="Runs of this project with one of its networks.")
    downloads: int = Field(description="Downloads of all its weights in a month.")
    params_m: tuple[float, float] = Field(description="Smallest and largest, in millions of parameters.")
    top1: float | None = Field(description="Best ImageNet-1k accuracy (%) published by timm in the family.")
    face: str = Field(description="The network that is drawn: its most downloaded one.")
    outline: list[OutlineRun]


class ExploreFamilies(BaseModel):
    built: str
    total: int = Field(description="Networks in all of them.")
    families: list[ExploreFamily] = Field(description="The most downloaded first.")


class ModelShelf(BaseModel):
    key: str
    title: str
    note: str
    models: list[ExploreModel]


class ModelPointXY(BaseModel):
    """A network on the map of accuracy against size."""

    name: str
    params_m: float
    top1: float


class ExploreModels(BaseModel):
    built: str = Field(description="Date of the catalogue.")
    total: int
    shelves: list[ModelShelf]
    points: list[ModelPointXY] = Field(description="Every checked network with an accuracy at 224 to 256 px.")
    reference: ModelPointXY = Field(description="The ViT-B/16 the project trains most.")


class ModelSearch(BaseModel):
    total: int
    models: list[ExploreModel]


class ExploreDataset(BaseModel):
    name: str
    headline: str
    reason: str = Field(description="What makes it worth a try.")
    task: str
    ordinal: bool
    n_classes: int
    n_images: int
    license: str
    source: str
    url: str
    config: str = Field(description="Config that trains on it.")
    pictures: int = Field(description="Example pictures in /explore/<name>_<k>.png.")
    download: DownloadState


class DatasetShelf(BaseModel):
    key: str
    title: str
    note: str
    datasets: list[ExploreDataset]


class ExploreDatasets(BaseModel):
    shelves: list[DatasetShelf]
    folder: bool = Field(description="This machine's profile has a folder for them.")


class DownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Kind
    name: str = Field(max_length=300, description="For hub, `owner/name:column`.")


class DownloadStop(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HubDataset(BaseModel):
    """A dataset of Hugging Face as its author describes it."""

    id: str
    description: str = Field(description="The start of its card, as written by its author ('' if it has none).")
    downloads: int = Field(description="Downloads of the last month.")
    likes: int
    license: str = Field(description="Identifier of the licence; '' if it does not declare one.")
    non_commercial: bool
    at_least: int | None = Field(description="Declared number of images, from; null if it does not say.")
    at_most: int | None = Field(description="Declared number of images, up to; null if it does not say.")
    gated: bool = Field(description="It asks for an account and for accepting its terms.")
    classification: bool = Field(description="Its author files it under image classification.")
    updated: str
    url: str


class HubSearch(BaseModel):
    text: str
    datasets: list[HubDataset]


class HubClass(BaseModel):
    name: str
    count: int | None = Field(description="Images of the class in the split looked at; null if not published.")


class HubLabel(BaseModel):
    """A column that could be what the network learns."""

    column: str
    multi: bool = Field(description="An image can have several.")
    declared: bool = Field(description="The dataset itself says it is a class; if not, it is a column of text or numbers with few values.")
    n_classes: int
    classes: list[HubClass] = Field(description="The first thousand, if there are more.")


class HubSplit(BaseModel):
    name: str
    images: int


class HubSample(BaseModel):
    k: int = Field(description="Its picture: /api/explore/hub/picture?dataset=...&k=k&spread=true.")
    labels: dict[str, str] = Field(description="What each label column says of it.")


class HubDetail(BaseModel):
    dataset: HubDataset
    fit: Literal["labelled", "choose", "unlabelled", "no_images", "several", "gated", "no_viewer"] = Field(
        description="labelled: an image and its class; choose: several columns could be the class; unlabelled: no column of "
                    "classes; no_images: no column of images; several: several images per row; gated: it asks for an account; no_viewer: it cannot be looked at.")
    note: str = Field(description="What that means, in the language of the request.")
    config: str = Field("", description="Part of the dataset looked at.")
    configs: int = Field(0, description="How many parts it has.")
    split: str = Field("", description="Split the counts and the pictures come from.")
    splits: list[HubSplit] = []
    bytes: int | None = Field(None, description="Size of its download; null if not published.")
    width: tuple[int, int] | None = Field(None, description="Narrowest and widest image, in px.")
    partial: bool = Field(False, description="The counts come from the first part of the split.")
    labels: list[HubLabel] = []


class HubTraining(BaseModel):
    """Whether a dataset of Hugging Face can be brought to train with it, and how it goes."""

    target: str = Field(description="`name` of the download (kind hub).")
    name: str = Field(description="Its name here; '' if it cannot be brought.")
    config: str = Field(description="Config that trains on it.")
    why_not: str = Field("", description="Why it cannot be brought, in the language of the request; '' if it can.")
    made: list[Literal["val", "test"]] = Field([], description="Splits its author does not publish: a tenth of train each.")
    grouped_by: str = Field("", description="Column whose images stay together in those splits.")
    partial: bool = Field(False, description="Hugging Face only prepares the first part of it.")
    download: DownloadState


class HubSamples(BaseModel):
    spread: bool = Field(description="Taken at equal steps along the split; if not, its first rows.")
    samples: list[HubSample]
