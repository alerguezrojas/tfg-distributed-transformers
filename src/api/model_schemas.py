"""Modelos de las rutas de la página Modelos (``/api/models``): todo de solo lectura."""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.api.xray_schemas import FlowShape


class ModelStage(BaseModel):
    """A stretch of the network that works on one grid with the same number of channels."""

    key: str = Field(description="stem | blocks | class | stageN | top")
    name: str = Field(description="Name of the stage, in the language of the request.")
    mixing: str = Field(description="How its blocks mix positions, in the language of the request ('' for the stem).")
    blocks: int = Field(description="Blocks of the stage (0: the stem and the final projection).")
    grid: int = Field(description="Positions per side of its feature map.")
    channels: int
    params_m: float
    gflops: float


class ModelRow(BaseModel):
    """One network of the catalogue."""

    id: str = Field(description="`model.name` without the weights tag, safe in a URL.")
    family: str
    family_label: str
    headline: str = Field(description="One sentence with the essentials, in the language of the request.")
    year: int = Field(description="Year of the paper that introduced it.")
    img_size: int = Field(description="Resolution (px) of every figure of the sheet.")
    params_m: float = Field(description="Millions of parameters, without the classification head.")
    gflops: float = Field(description="Forward GFLOPs of one image (multiply-add = 1).")
    saved_gb: float = Field(description="GB that autograd saves for the backward of one image (fp32).")
    stages: list[ModelStage]
    full_view: int | None = Field(description="First block (from 1) after which the centre position has received the whole image, position by position.")
    n_runs: int = Field(description="Runs of this network found in logs/.")


class ModelFamily(BaseModel):
    key: str
    label: str
    idea: str = Field(description="How this kind of network looks at an image, in the language of the request.")


class ModelCatalogView(BaseModel):
    models: list[ModelRow]
    families: list[ModelFamily]
    other_runs: int = Field(description="Runs of networks that have no sheet (any timm model can be trained).")
    unnamed_runs: int = Field(description="Runs whose log did not record the network (the oldest ones).")


class ModelFact(BaseModel):
    key: str
    label: str
    value: str


class ModelPaper(BaseModel):
    title: str
    authors: str
    year: int
    url: str


class ModelWeights(BaseModel):
    """One set of pretrained weights: the default one and those that a run used."""

    tag: str = Field(description="timm tag ('' when the weights have none).")
    label: str = Field(description="What it was pretrained on, in the language of the request.")
    default: bool
    n_runs: int


class ModelGpuCost(BaseModel):
    """What the predictor gives for one GPU (AMP, batch of the view, resolution of the sheet)."""

    gpu: str
    vram_gb: float
    img_s: float = Field(description="Predicted training speed.")
    measured_img_s: float | None = Field(default=None, description="The same setup, measured (None: not measured).")
    memory_gb: float
    fits: bool
    max_batch: int = Field(description="Largest power-of-two batch that fits (up to 512; 0: none).")


class ModelSpeed(BaseModel):
    """A measured training speed (one GPU, AMP, clean steps)."""

    gpu: str
    img_size: int
    batch: int
    img_s: float


class ModelPoint(BaseModel):
    """One network in a comparison."""

    id: str
    value: float
    run_id: str | None = None


class ModelComparison(BaseModel):
    """This network among the others on one scale, from best to worst."""

    key: str = Field(description="GPU name, or dataset name.")
    metric_name: str = Field(default="", description="Metric of the dataset ('' for a speed).")
    points: list[ModelPoint]


class ModelResult(ModelComparison):
    run_id: str = Field(description="Best run of this network on the dataset.")
    title: str
    best_val: float
    test: float | None = None
    rank: int = Field(description="Place of the network among those with a scored run on the dataset.")
    n_runs: int = Field(description="Scored runs of this network on the dataset.")


class ModelView(ModelRow):
    idea: str = Field(description="How this kind of network looks at an image, in the language of the request.")
    seen: list[list[int]] = Field(description="For every block, the box [x0, y0, x1, y1] (px, end excluded) of the input that reaches the centre position.")
    block: FlowShape | None = Field(default=None, description="Sizes of its blocks, for the 3D figure; null "
                                    "if they are not timm's standard ViT block.")
    summary: str = Field(description="What else reaches every position through the channels ('' if nothing).")
    weights_note: str
    weights: list[ModelWeights]
    batch: int = Field(description="Batch of the predicted costs.")
    costs: list[ModelGpuCost]
    measured: list[ModelSpeed]
    speeds: list[ModelComparison] = Field(description="Measured speeds of every network at 512 px, batch 16, one entry per GPU.")
    results: list[ModelResult]
    facts: list[ModelFact]
    papers: list[ModelPaper]
    doc_url: str | None = None
