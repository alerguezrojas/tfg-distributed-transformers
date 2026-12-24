"""Radiografía de un run y red en 3D (``docs/diseno_radiografia.md``)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class XraySampleInfo(BaseModel):
    """One image the radiograph follows."""

    index: int = Field(description="Position s in the radiograph (the `sample` of the other routes).")
    pos: int = Field(description="Position in `monitor_set.npz`.")
    label: list[int] = Field(description="True classes (indices in `classes`).")
    thumbnail: str | None = Field(default=None, description="The monitor's thumbnail as a PNG data URI.")


class FlowShape(BaseModel):
    """Sizes of the network, as the capture found them."""

    grid: list[int] = Field(description="(h, w) of the patches.")
    n_prefix: int = Field(description="Tokens before the patches (class token, registers).")
    has_cls: bool
    dim: int = Field(description="Numbers per token.")
    heads: int
    units: int = Field(description="Neurons in the MLP of each block.")
    blocks: int
    params: int


class FlowSnapshot(BaseModel):
    step: int = Field(description="Training batches done when it was taken (0: before training). With gradient "
                      "accumulation the weights change every few of them.")
    epoch: int
    batch: int = Field(description="Batch of the epoch; 0 before the training.")
    probs: list[list[float | None]] = Field(description="`[sample][class]`: the answer at that step.")


class FlowIndex(BaseModel):
    """What was recorded of the network in motion (docs/diseno_red3d.md)."""

    available: bool
    reason: str | None = None
    model: str | None = None
    classes: list[str] = []
    task: str | None = None
    shape: FlowShape | None = None
    samples: list[XraySampleInfo] = []
    snapshots: list[FlowSnapshot] = []
    tensor_steps: list[int] = Field(default=[], description="Steps with every matrix of the first sample.")
    attn_scale: list[float] = Field(default=[], description="Per block, the value drawn at full "
                                    "brightness (99.7th percentile over the whole run).")
    units_scale: list[float] = []
    contrib_scale: list[float] = Field(default=[], description="Same for |activation| x write.")
    notes: list[str] = []


class FlowArray(BaseModel):
    """An array as it was stored: little-endian floats in base64, C order."""

    shape: list[int]
    dtype: Literal["f2", "f4"] = Field(description="float16 | float32.")
    data: str


class FlowFrame(BaseModel):
    """One sample at one step."""

    step: int
    sample: int
    attn: FlowArray = Field(description="`[block][head][token]`: where the class token looks.")
    units: FlowArray = Field(description="`[block][neuron]`: activation at the class token.")
    write: FlowArray = Field(description="`[block][neuron]`: size of what the neuron adds to the "
                             "token per unit of activation.")


class FlowNeuron(BaseModel):
    """One neuron through the training, for one image."""

    sample: int
    block: int
    neuron: int
    steps: list[int]
    values: list[float | None] = Field(description="Its activation at each step.")


class FlowTensors(BaseModel):
    """Every matrix of the first sample inside one block, and the block's weights if stored."""

    step: int
    epoch: int
    block: int
    arrays: dict[str, FlowArray] = Field(description="x, ln1, q, k, v, attn, attn_out, mid, ln2, hidden, "
                                         "mlp_out, out and, if stored, w_qkv, w_proj, w_fc1, w_fc2.")


class XrayIndex(BaseModel):
    """What the radiograph of a run holds and how it was measured."""

    available: bool
    reason: str | None = None
    classes: list[str] = []
    task: str | None = None
    sample_epochs: list[int] = Field(default=[], description="Epochs with a sample radiograph.")
    step_epochs: list[int] = Field(default=[], description="Epochs with a step radiograph.")
    samples: list[XraySampleInfo] = []
    blocks: list[str] = Field(default=[], description="Block names in depth order.")
    grid: list[int] = Field(default=[], description="Common (h, w) grid of the maps.")
    heads: int | None = Field(default=None, description="Heads per block; null without attention.")
    has_attention: bool = False
    attn_query: str | None = Field(default=None, description="cls (the class token's row) | mean "
                                   "(mean of the patch rows).")
    attention_rows: int = Field(default=0, description="Samples that also store where each query looks.")
    query_index: list[int] = Field(default=[], description="Query patches (flat index in the grid).")
    key_grid: list[int] = Field(default=[], description="The (kh, kw) grid the keys of `attn_rows` are "
                                "added up on: each cell groups h/kh by w/kw patches.")
    notes: list[str] = Field(default=[], description="Epochs left out because their file could not be read.")
    timer: str | None = Field(default=None, description="cuda_event (GPU time) | cpu_wall, of the "
                              "latest step radiograph.")


class XraySample(BaseModel):
    """The maps of one sample at one epoch: ``[block][row][col]`` (``attn_cls``: ``[block][head]...``).
    Floats are rounded to three significant digits."""

    epoch: int
    sample: int
    pos: int
    classes: list[str] = []
    label: list[int] = []
    pred: list[int] = Field(default=[], description="Predicted classes at this epoch (empty if the "
                            "epoch has no predictions).")
    probs: list[float] = Field(default=[], description="Class probabilities at this epoch.")
    blocks: list[str]
    grid: list[int]
    token_norm: list[list[list[float]]]
    token_change: list[list[list[float | None]]] = Field(description="null where the block changes the shape of its input (not comparable).")
    attn_cls: list[list[list[list[float]]]] | None = None
    attn_prefix: list[list[float]] | None = None
    rollout: list[list[float]] | None = None
    attn_query: str | None = None


class XrayAttention(BaseModel):
    """Where each stored query patch of one block and head looks: ``maps[q][row][col]`` on the
    ``keys`` grid (sums of attention mass)."""

    epoch: int
    sample: int
    block: int
    head: int
    grid: list[int]
    keys: list[int] = Field(description="The (kh, kw) grid of the keys.")
    query_index: list[int]
    maps: list[list[list[float]]]


class XrayStat(BaseModel):
    """Activation statistics of one module on the first images of the step."""

    mean: float | None
    std: float | None
    rms: float | None
    min: float | None
    max: float | None
    zero_frac: float | None = Field(description="Share of outputs with |x| < 1e-6.")


class XrayModule(BaseModel):
    name: str
    kind: str
    block: int = Field(description="Index in `blocks`, or -1 outside the blocks.")
    act: XrayStat
    hist: list[int] = Field(description="Histogram of the output between `act.min` and `act.max`.")
    units_off: float | None = Field(default=None, description="Share of channels that never fire "
                                    "(activation modules only).")
    grad_rms: float | None = None
    w_rms: float | None = None
    wgrad_rms: float | None = None
    fwd_ms: float | None = None


class XrayBlockTime(BaseModel):
    name: str
    fwd_ms: float | None = Field(description="Forward of the whole block.")
    bwd_ms: float | None
    leaf_fwd_ms: float | None = Field(default=None, description="Sum of the forward of the leaf modules "
                                      "inside the block; the rest of `fwd_ms` is what runs between them.")


class XrayStep(BaseModel):
    """The modules and times of one training step."""

    epoch: int
    batch: int
    timer: str = Field(description="cuda_event (GPU time) | cpu_wall.")
    step_ms: float | None
    measured_ms: float | None = Field(description="Forward of every block plus forward of the leaf modules "
                                      "outside the blocks plus backward of every block.")
    overhead_ms: float | None = Field(description="Cost of the measurement itself (the statistics, "
                                      "histograms and gradient hooks computed inside the step); "
                                      "null in files of an older capture, which do not carry it.")
    outside_ms: float | None = Field(description="`step_ms - measured_ms - overhead_ms`: optimizer, loss, "
                                     "the backward outside the blocks and the scaler. Without "
                                     "`overhead_ms` (older files) it still includes the hooks' own cost.")
    bins: int
    blocks: list[XrayBlockTime]
    modules: list[XrayModule]
