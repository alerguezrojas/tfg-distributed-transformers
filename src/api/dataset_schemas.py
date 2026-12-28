"""Modelos de las rutas de la página Dataset (``/api/datasets``): todo de solo lectura."""
from __future__ import annotations

from pydantic import BaseModel, Field



class DatasetSizes(BaseModel):
    train: int | None = None
    val: int | None = None
    test: int | None = None


class DatasetBest(BaseModel):
    """The best finished run of a dataset: the figure of ``/api/runs/best``."""

    run_id: str
    title: str
    model: str
    metric_name: str
    primary: bool = Field(default=False, description="The metric is the fixed one of the dataset's card.")
    best_val: float
    test: float | None = None
    n_runs: int = Field(description="Runs scored with that metric (the ones that competed).")
    missing_metric: str | None = Field(default=None, description="The card's main metric when no run recorded it (the most used one is used instead).")
    n_without_metric: int = Field(default=0, description="Finished runs left out because they did not record the metric.")


class DatasetRow(BaseModel):
    """One panel of the index: what a dataset is and how its runs went."""

    name: str = Field(description="Registry name (`data.name`), safe in a URL.")
    headline: str = Field(description="One sentence with the essentials, in the language of the request.")
    task: str = Field(description="multilabel | multiclass | binary")
    ordinal: bool
    n_classes: int
    in_channels: int
    sizes: DatasetSizes
    total: int | None = Field(default=None, description="Samples of all the splits.")
    size_source: str = Field(description="metadata (counted on this machine) | reference (the documented figures) | unknown")
    unit: str = Field(description="What a sample is, in the language of the request (patches, biopsies...).")
    metric_name: str = Field(description="Main metric: the fixed one of the dataset's card, else the one most of its runs report, else the usual one.")
    external: bool = Field(description="Validation only: models are tested on it, not trained.")
    present: bool = Field(description="The data is on this machine.")
    downloadable: bool = Field(description="Explore can download it.")
    n_runs: int = Field(description="Runs of this dataset found in logs/.")
    best: DatasetBest | None = None


class DatasetFact(BaseModel):
    """One line of the fact sheet: a label and its value, both already in the request's language."""

    key: str
    label: str
    value: str


class DatasetLink(BaseModel):
    label: str
    url: str


class DatasetData(BaseModel):
    """Whether the dataset is on this machine, and what to do when it is not."""

    present: bool = Field(description="The labels can be counted here.")
    images: bool = Field(description="Example images can be made here.")
    key: str = Field(description="The `data_roots` key of the machine profiles that places it.")
    profile: str | None = Field(default=None, description="Machine profile that found it.")
    path: str | None = None
    hint: str = Field(description="What is needed (empty when present): the phrase for the missing data.")


class SplitDistribution(BaseModel):
    split: str = Field(description="train | val | test (validation of a run's monitor: val)")
    n: int | None = Field(default=None, description="Samples of the split (None if not known).")
    counts: list[int] = Field(description="Samples per class (positives, when a sample can have several).")
    labels_per_sample: float | None = Field(default=None, description="Multi-label only: mean labels per sample.")
    ratio: float | None = Field(default=None, description="Largest class over smallest (None if a class is empty).")
    largest: str
    smallest: str
    providers: dict[str, int] = Field(default_factory=dict, description="Samples per hospital, where there are several.")
    reading: str = Field(description="How to read the imbalance, in the language of the request.")


class DatasetDistribution(BaseModel):
    source: str = Field(description="metadata (counted on this machine) | run (a run's monitor) | reference (figures included) | none")
    source_text: str = Field(description="Where the figures come from, in a sentence.")
    run_id: str | None = Field(default=None, description="The run whose monitor gave them (source run).")
    approximate: bool = False
    classes: list[str]
    splits: list[SplitDistribution]


class DatasetExample(BaseModel):
    index: int = Field(description="Position in `distribution.classes`: the key of the image route.")
    label: str
    note: str | None = None
    labels: list[str] = Field(default_factory=list, description="All labels of a multi-label example.")


class DatasetExamples(BaseModel):
    available: bool
    hint: str = Field(description="Why there are no pictures, or how they were chosen.")
    items: list[DatasetExample]


class DatasetRunRow(BaseModel):
    run_id: str
    title: str
    model: str
    started_at: str
    best_val: float
    test: float | None = None
    state: str
    state_label: str


class WorthRun(BaseModel):
    run_id: str
    title: str
    model: str
    seconds: float = Field(description="How long the run took.")
    value: float = Field(description="Best validation value of the metric.")
    edge: bool = Field(description="No other run of the machine gets as far in the same time or less.")


class WorthMachine(BaseModel):
    """The finished runs of the dataset on one machine, by what they reached and how long they took."""

    env: str
    runs: list[WorthRun] = Field(description="The quickest first.")
    best: str = Field(description="Run id of the one that got furthest.")
    enough: str | None = Field(description="Run id of the quickest one within `near` of the best; null if none of them takes clearly less time.")


class DatasetRuns(BaseModel):
    metric_name: str | None = None
    primary: bool = Field(default=False, description="The metric is the fixed one of the dataset's card.")
    n_runs: int = Field(description="Runs of this dataset (all of them).")
    n_scored: int = Field(description="The ones that competed for the ranking.")
    missing_metric: str | None = Field(default=None, description="The card's main metric when no run recorded it (the most used one is used instead).")
    n_without_metric: int = Field(default=0, description="Finished runs left out because they did not record the metric.")
    best: list[DatasetRunRow]
    worth: list[WorthMachine] = Field(default=[], description="Machines with at least three runs, the one with most runs first.")
    near: float = Field(description="How much below the best one still counts as nearly as good, in the metric.")


class SplitCopies(BaseModel):
    split: str
    n: int
    copies: int = Field(description="Samples with a copy anywhere in the dataset.")
    in_train: int | None = Field(description="Samples with a copy in train (null for train itself).")


class DatasetCopies(BaseModel):
    """Samples repeated, or nearly, in the dataset (``paravit copies``, docs/datasets/copias.md)."""

    reading: str = Field(description="What it means for the test metric, in the language of the request.")
    groups: int
    different_label: int = Field(description="Groups of copies whose samples do not all have the same label.")
    splits: list[SplitCopies]


class DatasetOrigin(BaseModel):
    """Where a dataset brought from Hugging Face comes from."""

    id: str
    url: str
    revision: str = Field(description="Commit of the files that were downloaded.")
    column: str = Field(description="Column that is the class.")
    downloaded: str
    config: str = Field(description="Config that trains on it.")
    notes: list[str] = Field(description="What has to be known before believing its metrics.")


class DatasetView(BaseModel):
    """The page of one dataset."""

    name: str
    headline: str
    task: str
    ordinal: bool
    classes: list[str]
    in_channels: int
    unit: str
    sizes: DatasetSizes
    size_source: str
    external: bool
    facts: list[DatasetFact]
    links: list[DatasetLink]
    data: DatasetData
    distribution: DatasetDistribution
    examples: DatasetExamples
    copies: DatasetCopies | None = Field(description="Null when they have not been searched in this dataset.")
    origin: DatasetOrigin | None = Field(description="Null when it does not come from Hugging Face.")
    runs: DatasetRuns
