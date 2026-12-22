"""Modelos de Explorar (``/api/explore``, ``/api/downloads``): qué se puede probar y su descarga."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["model", "dataset"]


class DownloadState(BaseModel):
    """Where a download stands."""

    state: Literal["here", "absent", "running", "failed"] = Field(
        description="here: on this machine; absent: it can be downloaded; running: on its way; failed: the last try did not end well.")
    job_id: str | None = Field(None, description="The download running or failed.")
    done: int = Field(0, description="Bytes received.")
    total: int = Field(description="Bytes of the whole file.")
    error: str = Field("", description="Why it failed.")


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
    download: DownloadState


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
    name: str = Field(max_length=120)


class DownloadStop(BaseModel):
    model_config = ConfigDict(extra="forbid")
