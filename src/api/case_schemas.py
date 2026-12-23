"""Clases, casos, repetición, *embeddings* y dinámica de un run con monitor."""
from __future__ import annotations

from pydantic import BaseModel, Field


class FirstEpochScores(BaseModel):
    epoch: int
    exact: float
    within_one: float | None = None


class ClassReport(BaseModel):
    """Confusion matrix and per-class recall of the full validation set at one epoch."""

    available: bool
    reason: str | None = Field(default=None, description="Why it is not available (when it is not).")
    epoch: int | None = Field(default=None, description="Epoch the numbers are from.")
    epochs: list[int] = Field(default=[], description="Epochs with full-validation data.")
    classes: list[str] = []
    ordinal: bool = Field(default=False, description="The classes are ordered (e.g. ISUP grades).")
    confusion: list[list[int]] = Field(default=[], description="Row = true class, column = predicted.")
    support: list[int] = Field(default=[], description="Samples of each true class.")
    recall: list[float | None] = Field(default=[], description="Recall of each class; null without samples.")
    exact: float | None = Field(default=None, description="Share of exact matches.")
    within_one: float | None = Field(
        default=None, description="Share within one class of the truth; only for ordinal tasks.")
    first: FirstEpochScores | None = Field(
        default=None, description="Scores of the first epoch with data, for the deltas.")


class Case(BaseModel):
    index: int = Field(description="Position k in the Grad-CAM panel.")
    sample_id: str | None = Field(default=None, description="Id of the sample in its dataset, if known.")
    label: int = Field(description="True class (index in `classes`).")
    pred: int = Field(description="Predicted class at the chosen epoch.")
    probs: list[float] = Field(description="Class probabilities at the chosen epoch.")
    detail: str | None = Field(default=None, description="Extra description of the sample, e.g. 'Gleason 4+3'.")
    provider: str | None = Field(default=None, description="Centre that provided the sample.")
    has_cam: bool = Field(description="The epoch stored a Grad-CAM map for this case.")


class CaseSet(BaseModel):
    """The samples of the Grad-CAM panel with their prediction at one epoch."""

    available: bool
    reason: str | None = None
    epoch: int | None = None
    epochs: list[int] = Field(default=[], description="Epochs with stored predictions.")
    classes: list[str] = []
    ordinal: bool = False
    image_source: str = Field(default="thumbnail", description="dataset (original images on this "
                              "machine) | thumbnail (64 px thumbnails from the monitor).")
    cases: list[Case] = []


class CamEpoch(BaseModel):
    epoch: int
    cam_class: int | None = Field(default=None, description="Class the map explains (index in `classes`), if stored.")


class CamEvolution(BaseModel):
    """The Grad-CAM maps of one panel case across epochs (at most `max_epochs`, evenly spaced)."""

    index: int = Field(description="Position k in the Grad-CAM panel.")
    pos: int = Field(description="Position of the sample in the monitor set.")
    label: int = Field(description="True class (index in `classes`).")
    classes: list[str] = []
    total: int = Field(description="Epochs that stored Grad-CAM maps (the rows are a selection).")
    epochs: list[CamEpoch] = Field(default=[], description="Epochs with a map, ascending; image at "
                                   "`/cases/{index}/image?layer=cam&epoch=`.")


class ReplaySamples(BaseModel):
    """What the model answered for every monitored sample at every epoch with stored predictions."""

    available: bool
    reason: str | None = Field(default=None, description="Why it is not available (when it is not).")
    classes: list[str] = []
    ordinal: bool = Field(default=False, description="The classes are ordered (e.g. ISUP grades).")
    epochs: list[int] = Field(default=[], description="Epochs with stored predictions, ascending.")
    labels: list[int] = Field(default=[], description="True class of each monitored sample.")
    preds: list[list[int]] = Field(default=[], description="Per epoch, the predicted class of each sample.")
    true_prob: list[list[int]] = Field(
        default=[], description="Per epoch, the probability of the true class of each sample, in percent.")
    panel: list[int] = Field(
        default=[], description="Position of each case of `/cases` among the monitored samples.")


class ReplayView(BaseModel):
    """What the replay of a training needs beyond the curves, the layer study and the cases."""

    epochs: list[int] = Field(default=[], description="Finished epochs.")
    elapsed_s: list[float | None] = Field(
        default=[], description="Seconds of training and validation when each epoch finished, added "
                                "up from the first; null from the first epoch without a recorded time. Runs "
                                "with only a text log count the clock between epochs, checkpoint included.")
    samples: ReplaySamples


class EmbeddingPoint(BaseModel):
    pos: int = Field(description="Position of the sample in the monitor set.")
    x: float
    y: float
    true: str = Field(description="True class(es) as text.")
    pred: str = Field(description="Predicted class(es) as text.")
    true_group: str = Field(description="Colour key by true class: the class, 'multiple' or 'none'.")
    pred_group: str = Field(description="Colour key by predicted class: the top-1 class.")
    correct: bool


class EmbeddingView(BaseModel):
    """2-D projection of the penultimate-layer vectors of the monitored samples at one epoch."""

    available: bool
    reason: str | None = None
    epoch: int | None = None
    epochs: list[int] = Field(default=[], description="Epochs with stored embeddings.")
    classes: list[str] = []
    task: str | None = None
    method: str | None = Field(default=None, description="Projection used: pca | umap (pca when "
                               "umap was asked for but is not installed).")
    umap_available: bool = False
    note: str | None = Field(default=None, description="Why the method differs from the one asked for.")
    points: list[EmbeddingPoint] = []


class DynamicsSample(BaseModel):
    pos: int = Field(description="Position of the sample in the monitor set.")
    true: str
    pred: str = Field(description="Prediction at the last epoch.")
    correct: bool = Field(description="Right at the last epoch.")
    confidence: float = Field(description="Mean probability of the true label across epochs.")
    variability: float = Field(description="Standard deviation of that probability.")
    correctness: float = Field(description="Fraction of epochs in which the sample was right.")
    region: str = Field(description="easy | ambiguous | hard")


class FlipCount(BaseModel):
    epoch: int = Field(description="The epoch the change is measured at (against the previous inspected one).")
    to_wrong: int
    to_right: int


class DynamicsView(BaseModel):
    """Data cartography (Swayamdipta et al., 2020) and right/wrong flips between epochs."""

    available: bool
    reason: str | None = None
    epochs: list[int] = Field(default=[], description="Inspected epochs the numbers use.")
    classes: list[str] = []
    task: str | None = None
    threshold: float | None = Field(default=None, description="Decision threshold of the last epoch.")
    variability_cut: float | None = Field(default=None, description="Variability above which a sample is ambiguous.")
    confidence_cut: float | None = Field(default=None, description="Confidence separating easy from hard.")
    counts: dict[str, int] = {}
    samples: list[DynamicsSample] = []
    flips: list[FlipCount] = []
    has_thumbs: bool = Field(default=False, description="The monitor stored thumbnails (sample image route).")
