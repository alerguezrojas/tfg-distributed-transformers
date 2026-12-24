"""Predictor, benchmarks y cada run frente a su predicción."""
from __future__ import annotations

from pydantic import BaseModel, Field


class PredictorGpu(BaseModel):
    name: str
    vram_gb: float
    fp32_tflops: float
    power_calibrated: bool = Field(description="The power per GPU was measured here; otherwise a TDP fallback.")
    throughput_fit: str = Field(description="measured | transferred | none: whether the AMP throughput "
                                "fit was measured on this GPU or moved from another by the datasheets.")


class PredictorModelOption(BaseModel):
    name: str
    params_m: float
    gflops_fwd: float


class DatasetPreset(BaseModel):
    id: str
    label: str
    train: int = Field(description="Train images per epoch.")
    val: int | None = Field(default=None, description="Validation images; None = about 0.51 x train.")
    in_chans: int
    num_classes: int


class PredictorParams(BaseModel):
    """The configuration the predictor answers for (every field is a query parameter)."""

    model: str
    gpu: str
    strategy: str
    n_gpus: int
    micro_batches: int
    precision: str
    disk: str
    dataset: str = Field(description="Preset id, or 'custom'.")
    train: int
    val: int | None = None
    batch: int = Field(description="Global batch size (split across the GPUs of a data-parallel run).")
    epochs: int
    img_size: int
    in_chans: int
    num_classes: int
    rc: float | None = Field(default=None, description="Measured single-GPU fp32 img/s to calibrate with.")


class PredictorLimits(BaseModel):
    n_gpus: tuple[int, int]
    batch: tuple[int, int]
    epochs: tuple[int, int]
    train: tuple[int, int]
    micro_batches: tuple[int, int]
    rc: tuple[float, float]


class PredictorOptions(BaseModel):
    models: list[PredictorModelOption] = Field(description="The curated, calibrated models. Any other "
                                               "timm name is profiled in a child process.")
    seen_models: list[str] = Field(description="Models of the runs in logs/ outside the curated table.")
    gpus: list[PredictorGpu]
    strategies: list[str]
    precisions: list[str]
    disks: list[str]
    img_sizes: list[int]
    datasets: list[DatasetPreset]
    defaults: PredictorParams
    limits: PredictorLimits


class FormulaRow(BaseModel):
    term: str
    value: str
    formula: str


class PredictorProfile(BaseModel):
    name: str
    params_m: float
    gflops_fwd: float
    calibrated: bool = Field(description="A curated table entry (False = profiled automatically).")
    saved_gb_per_img: float | None = None


class TimeRange(BaseModel):
    """Where the time will probably fall, from what the predictor got wrong on the runs already
    trained (``src/prediction_range.py``). Deep inspection, ``color_jitter`` and
    ``grad_checkpointing`` are not counted."""

    epoch_low_s: float
    epoch_high_s: float
    total_low_s: float
    total_high_s: float
    setups: int = Field(description="Different setups already trained that the range comes from.")
    coverage: float = Field(description="Share of them that it is made to hold.")
    new_dataset_coverage: float = Field(description="Share held of a dataset left out when making it.")


class PredictorAnswer(BaseModel):
    """The numbers of one configuration. An epoch is training plus validation; the inspection
    of a run (monitor, Grad-CAM) is not part of it."""

    sentence: str = Field(description="The one-line answer that opens the page.")
    epoch_s: float = Field(description="Time of one epoch, training plus validation.")
    train_epoch_s: float
    eval_epoch_s: float
    total_s: float = Field(description="`epochs` epochs, training plus validation.")
    train_total_s: float
    range: TimeRange | None = Field(None, description="None where the runs do not back one.")
    epochs: int
    batch_per_gpu: int
    vram_gb: float
    gpu_vram_gb: float | None = None
    fits: bool
    recommended_batch: int
    energy_epoch_wh: float
    energy_total_wh: float
    bottleneck: str
    speedup: float
    efficiency: float
    train_ips_per_gpu: float
    throughput_source: str


class PredictorTrust(BaseModel):
    """How far the predictor can be trusted on the chosen GPU, from the real runs of logs/."""

    gpu: str
    n_runs: int = Field(description="Runs on this GPU with both a prediction and a measured epoch time.")
    median_abs_pct: float | None = None
    sentence: str
    done: int = Field(description="Runs already checked.")
    total: int
    running: bool = Field(description="The first pass over the logs is still going.")


class PredictionView(BaseModel):
    params: PredictorParams
    profile: PredictorProfile
    answer: PredictorAnswer
    time_rows: list[FormulaRow]
    memory_rows: list[FormulaRow]
    energy_rows: list[FormulaRow]
    assumptions: str
    energy_note: str
    energy_caption: str
    notes: list[str]
    calibrated_with_rc: bool
    trust: PredictorTrust


class QualityPoint(BaseModel):
    epoch: int
    val_f1: float
    train_f1: float


class ErrorGroupRow(BaseModel):
    gpu: str
    kind: str = Field(description="calibration (in-sample) | validation (out-of-sample)")
    n: int
    median_abs_pct: float
    mean_signed_pct: float
    within_pct: float = Field(description="Share (0 to 1) of the runs within 20 % of the measured epoch time.")


class QualityView(BaseModel):
    """The F1 prior of the configuration and the predictor's record against measured epoch times."""

    prior_applies: bool = Field(description="The prior is anchored to BigEarthNet runs.")
    prior_note: str
    expected_best_f1: float
    band: float
    confidence: str
    best_epoch: int
    early_stop_epoch: int
    curve: list[QualityPoint]
    notes: list[str]
    groups: list[ErrorGroupRow]
    done: int
    total: int
    running: bool


class PredictorScalingPoint(BaseModel):
    n_gpus: int
    epoch_s: float
    train_epoch_s: float
    speedup: float
    efficiency: float
    bottleneck: str
    vram_gb: float
    fits: bool
    energy_total_wh: float


class CostRow(BaseModel):
    provider: str
    gpu: str
    usd_per_hour: float
    cost_usd: float
    scaled: bool


class PredictorScalingView(BaseModel):
    strategy_used: str = Field(description="The strategy the points are for (data-parallel when the chosen one is not).")
    note: str
    points: list[PredictorScalingPoint]
    gpu_hours: float = Field(description="GPU-hours the chosen configuration bills: total time x GPUs of a data-parallel run.")
    cost: list[CostRow]


class RecommendedBatch(BaseModel):
    batch_per_gpu: int
    batch: int = Field(description="Global batch: the one per GPU by the GPUs that share the data.")
    epoch_s: float
    vram_gb: float
    energy_epoch_wh: float
    epochs_fit: int | None = Field(None, description="Whole epochs that fit in the hours asked for.")
    chosen: bool


class RecommendView(BaseModel):
    params: PredictorParams | None = Field(description="The recommended configuration, ready for the "
                                           "other endpoints; null when the network fits in no way.")
    n_gpus_available: int
    batch_per_gpu: int | None = None
    epoch_s: float | None = None
    vram_gb: float | None = None
    gpu_vram_gb: float
    bottleneck: str | None = None
    reason: str | None = Field(None, description="Why this batch: 'saturated' (a larger one is at most 5 % "
                               "faster), 'fastest' (the largest one compared; the others are slower), 'largest' (a larger one does "
                               "not fit), 'few_steps' (a larger one leaves under 20 steps per epoch), 'blind' (no throughput by "
                               "batch for this GPU: the largest compared) or 'given' (the measured speed that was given is "
                               "the same for every batch: the smallest from 16 up).")
    hours: float | None = None
    epochs_fit: int | None = Field(None, description="Whole epochs in the hours asked for.")
    epochs_safe: int | None = Field(None, description="The same if the prediction fell short by "
                                    "the predictor's median error on this GPU.")
    options: list[RecommendedBatch] = Field(default_factory=list, description="Every batch that fits, up to the largest one measured.")
    notes: list[str] = Field(default_factory=list)
    trust: PredictorTrust


class BenchmarkItem(BaseModel):
    id: str
    label: str
    env: str
    model: str
    gpu: str


class BenchmarkRow(BaseModel):
    batch: int
    trace: str
    img_s_train: float | None = None
    img_s_eval: float | None = None
    peak_vram_gb: float | None = None
    oom: bool
    epoch_min: float | None = None


class BenchmarkDdpRow(BaseModel):
    n_gpus: int
    global_batch: int | None = None
    speedup: float | None = None
    efficiency_pct: float | None = None
    bottleneck: str = ""
    train_epoch_min: float | None = None
    total_h: float | None = None


class BenchmarkPrecision(BaseModel):
    fp32_img_s: float
    tc_img_s: float
    tc_precision: str
    speedup: float


class StudyPoint(BaseModel):
    x: float = Field(description="Learning rate, or training step.")
    loss: float


class BenchmarkStudy(BaseModel):
    """The short training of ``paravit benchmark --convergence-study``: only what it measured. The report also
    has a final F1 worked out from these few steps; it is not given (docs/web_v2.md)."""

    pretrained: bool = Field(description="Weights the network started from. Always random before 24/12/2026.")
    suggested_lr: float | None = Field(description="Where the loss fell fastest; null if that was the start of the "
                                                   "sweep, which only says that it did not fall.")
    min_loss_lr: float | None
    diverged_lr: float | None
    suggested_batch: int | None = Field(description="Batch past which a larger one saves few steps, right after "
                                                    "the short training; null if above ``noise_images``.")
    noise_images: int | None = Field(description="Images it was measured with. Null when it was not measured and in "
                                                 "the reports before 24/12/2026, whose batch was wrong.")
    lr_curve: list[StudyPoint]
    steps: list[StudyPoint]


class BenchmarkView(BaseModel):
    id: str
    model: str
    gpu: str
    vram_gb: float | None = None
    free_vram_gb: float | None = None
    params_m: float | None = None
    sentence: str
    best_img_s: float | None = None
    fastest_epoch_min: float | None = None
    max_batch: int | None = None
    bound: str = Field(default="", description="io | compute | '' (not measured).")
    rows: list[BenchmarkRow]
    precision: BenchmarkPrecision | None = None
    ddp: list[BenchmarkDdpRow]
    study: BenchmarkStudy | None = None
    details: list[str] = Field(description="System, memory and disk lines of the report.")
    epochs: int
    gpu_hours: float | None = None
    cost: list[CostRow]


class RunPredictionRow(BaseModel):
    """What the predictor said for one run's own setup, and what the run measured."""

    run_id: str
    gpu: str | None = None
    gpu_known: bool
    n_gpus: int | None = None
    batch_per_gpu: int | None = None
    img_size: int
    n_train: int | None = None
    predicted_s: float | None = None
    measured_s: float | None = None
    error_pct: float | None = None
    predicted_wh: float | None = None
    measured_wh: float | None = None
    kind: str = Field(description="calibration (in-sample) | validation (out-of-sample)")
    throughput: str
    skipped: str = ""
    notes: list[str] = []
    benchmark_s: float | None = Field(
        default=None, description="The same epoch by a benchmark of the same network, GPU, image "
                                  "size, batch and precision (null without one).")
    benchmark_error_pct: float | None = None


class RunCheckRow(BaseModel):
    """One quantity: what was predicted, what a benchmark says and what the run measured."""

    key: str = Field(description="epoch | train | eval (s) | img_s (one process) | vram (GB per GPU) "
                                 "| energy (Wh per epoch) | f1 (BigEarthNet only)")
    predicted: float | None = None
    benchmark: float | None = None
    measured: float
    predicted_error_pct: float | None = Field(default=None, description="(predicted - measured) / measured.")
    benchmark_error_pct: float | None = None


class RunCheckView(BaseModel):
    """A run against its prediction and a benchmark of the same setup."""

    available: bool = Field(description="False when there is nothing to compare; ``reason`` says why.")
    reason: str = ""
    rows: list[RunCheckRow] = []
    setup: str = Field(default="", description="The setup both were asked about, in one line.")
    no_prediction: str = Field(default="", description="Why there is no prediction.")
    prediction_notes: list[str] = []
    kind: str = Field(default="", description="calibration (in-sample) | validation (out-of-sample)")
    benchmark_id: str | None = None
    no_benchmark: str = Field(default="", description="Why no benchmark report can be compared.")
    benchmark_notes: list[str] = []
    run_notes: list[str] = Field(default=[], description="What the run measured and cannot be compared.")
    gpu: str | None = Field(default=None, description="GPU a benchmark has to run on to be comparable.")
    can_measure: bool = Field(default=False, description="Whether a benchmark of this setup could be "
                                                         "compared (one GPU or DDP).")


class RunPredictions(BaseModel):
    rows: list[RunPredictionRow]
    done: int
    total: int
    running: bool


class PredictionSetup(BaseModel):
    """The Predictor form filled in from a run (the link "Predict this configuration")."""

    available: bool
    reason: str = ""
    params: PredictorParams | None = None
    notes: list[str] = []


class RunLiveEstimate(BaseModel):
    """What the predictor says for a run's own setup, without its measurements: the live console
    sets it next to what the run measures while it trains."""

    available: bool
    reason: str = Field(default="", description="Why there is no estimate (what the run did not record).")
    gpu: str | None = None
    n_gpus: int | None = None
    batch_per_gpu: int | None = None
    img_size: int | None = None
    precision: str | None = None
    epoch_s: float | None = Field(default=None, description="Training and validation of one epoch, seconds.")
    train_epoch_s: float | None = None
    eval_epoch_s: float | None = None
    train_samples_per_s: float | None = Field(
        default=None, description="Training images per second of one process with the disk out of "
                                  "the way (its share of the epoch over compute + sync, bubble and "
                                  "transfers included): what `epoch_end.train.samples_per_s` "
                                  "measures on rank 0. Per GPU in data parallel; the one process "
                                  "of a split model.")
    compute_samples_per_s: float | None = Field(
        default=None, description="One GPU's compute capacity with the whole model (r_c at the "
                                  "precision), without sync or bubble.")
    bottleneck: str = Field(default="", description="What sets the predicted epoch time: compute | io | sync.")
    vram_gb: float | None = Field(
        default=None, description="Peak memory per GPU in decimal GB, as `torch.cuda.max_memory_allocated` "
                                  "(compare with `epoch_end.train.gpu_peak_alloc_mb`, MiB).")
    energy_epoch_wh: float | None = None
    throughput: str = Field(default="", description="Where the predicted throughput comes from, in words.")
    kind: str = Field(default="", description="calibration (in-sample) | validation (out-of-sample)")
    notes: list[str] = []
