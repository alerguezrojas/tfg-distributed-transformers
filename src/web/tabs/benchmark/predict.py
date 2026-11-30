"""Predictor: the analytic estimate (no GPU, just formulas).

Mirrors `paravit estimate`: pick a configuration and get the full estimate. ``read_setup`` draws
the inputs and returns what was chosen; ``compute`` runs the predictor; the views behind the
page's segmented control (``render_formulas``, ``render_quality``, ``render_scaling_cost``) draw
the detail. Powered by src/performance_model.py (no benchmark run)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.performance_model import (
    GPU_TABLE, MODEL_TABLE, ModelSpec, predict, predict_quality, gpu_spec,
    DEFAULT_MICRO_BATCHES, MFU, STRATEGIES, SYNC_FORMULA, THROUGHPUT_MEASURED, THROUGHPUT_THREE_TERM, estimate_rio, precision_factor,
    BYTES_PER_PARAM_GRAD_OPT, CUDA_OVERHEAD_GB, N_FULL_TRAIN, N_SUBSET_TRAIN,
    EVAL_POWER_FRACTION, saved_bytes_factor, uses_saved_memory_model,
)
from src.web.predictor_summary import Plan
from src.web.run_estimate import DEFAULT_IMG_SIZE
from src.web.ui import theme
from src.web.ui.charts import COLORS, _show, _base_layout, _dl_csv


_COST_COL = "Cost ($)"
_OTHER_MODEL = "Other timm model"
_DISTRIBUTED = ("ddp", "heterogeneous")
_WH_PER_KWH = 1000.0


@st.cache_data(show_spinner="Profiling the model (params and FLOPs)…")
def _profiled_spec(name: str, in_chans: int, num_classes: int, img_size: int) -> ModelSpec | None:
    """Spec for any timm model: the curated table entry, or an automatic profile
    (FLOP counter on the meta device — no weights, no GPU, no training)."""
    from src.model_profile import resolve_model_spec
    return resolve_model_spec(name, in_chans=in_chans, num_classes=num_classes, img_size=img_size)


def _fmt_secs(s: float) -> str:
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.1f} h"


@dataclass
class Setup:
    """The configuration chosen on the page."""
    model_name: str
    gpu_name: str
    strategy: str
    n_gpus: int
    micro_batches: int
    precision: str
    disk_type: str
    dataset_size: int
    batch: int
    epochs: int
    ms: ModelSpec | None
    rc_measured: float | None

    @property
    def nfs(self) -> bool:
        return self.disk_type == "nfs"

    def run(self, n_gpus: int | None = None, epochs: int | None = None):
        """``predict`` for this setup (another GPU count or epoch count if asked)."""
        return predict(
            self.strategy, self.model_name, self.gpu_name, n_gpus=n_gpus or self.n_gpus,
            dataset_size=self.dataset_size, batch=self.batch, precision=self.precision,
            epochs=epochs or self.epochs, disk_type=self.disk_type, nfs=self.nfs,
            rc_measured=self.rc_measured if n_gpus is None else None, model=self.ms,
            micro_batches=self.micro_batches)


def _pick_hardware() -> tuple[str, str, str, int, int, str, str]:
    """Model, GPU, strategy, GPU count, micro-batches, precision and disk."""
    c1, c2, c3 = st.columns(3)
    with c1:
        models = [*MODEL_TABLE.keys(), _OTHER_MODEL]
        model_name = st.selectbox("Model", models, index=models.index("vit_base_patch16_224"),
                                  help="Curated calibrated models, or any other timm model "
                                       "profiled automatically.")
        gpu_name = st.selectbox("GPU", list(GPU_TABLE.keys()),
                                index=list(GPU_TABLE.keys()).index("Tesla T4"))
    with c2:
        strategy = st.selectbox("Strategy", list(STRATEGIES), key="predict_strategy")
        n_gpus = st.number_input("Number of GPUs", 1, 8, 2 if strategy != "single" else 1)
        micro_batches = (st.number_input("Micro-batches (GPipe)", 1, 64, DEFAULT_MICRO_BATCHES)
                         if strategy == "pipeline" else DEFAULT_MICRO_BATCHES)
    with c3:
        precision = st.selectbox("Precision", ["fp32", "amp", "tf32", "bf16"])
        disk_type = st.selectbox("Disk", ["ssd", "nvme", "hdd", "nfs"])
    return (model_name, gpu_name, strategy, 1 if strategy == "single" else int(n_gpus),
            int(micro_batches), precision, disk_type)


def _pick_workload() -> tuple[int, int, int]:
    """Train images per epoch, global batch size and epochs."""
    c4, c5, c6 = st.columns(3)
    with c4:
        choice = st.selectbox(
            "Dataset", [f"Subset ({N_SUBSET_TRAIN:,})", f"Full ({N_FULL_TRAIN:,})", "Custom"],
            help="Full BigEarthNet-S2 train split, the demo subset or a custom count.")
        if choice.startswith("Full"):
            size = N_FULL_TRAIN
        elif choice.startswith("Subset"):
            size = N_SUBSET_TRAIN
        else:
            size = st.number_input("Train images per epoch", 100, 300000, 5000, step=500)
    with c5:
        batch = st.number_input("Global batch size", 1, 1024, 96, step=8)
    with c6:
        epochs = st.number_input("Epochs", 1, 200, 15)
    return int(size), int(batch), int(epochs)


def _curated_spec(model_name: str) -> ModelSpec:
    """Table entry of a curated model, at another resolution if asked (profiled then)."""
    ms = MODEL_TABLE[model_name]
    # The table is calibrated at 3 × 224²; another resolution is profiled (FLOPs, memory).
    size = int(st.number_input("Image size (px)", 32, 1024, DEFAULT_IMG_SIZE, step=16,
                               key="predict_table_img_size",
                               help=f"The curated table is at {DEFAULT_IMG_SIZE} px. Another "
                                    "size is profiled automatically (3 channels)."))
    if size != DEFAULT_IMG_SIZE:
        ms = _profiled_spec(model_name, 3, 19, size) or ms
        if not ms.calibrated:
            st.caption(f"Profiled at {size} px: {ms.params_m:.1f}M params, "
                       f"{ms.gflops_fwd:.2f} GFLOPs per image. VRAM is a rough estimate.")
    return ms


def _other_spec() -> tuple[str, ModelSpec] | None:
    """Name and profile of a timm model outside the table (None if timm cannot build it)."""
    o1, o2, o3, o4 = st.columns([3, 1, 1, 1])
    name = o1.text_input("timm model name", "convnext_tiny").strip()
    in_chans = o2.number_input("Input channels", 1, 64, 3)
    num_classes = o3.number_input("Classes", 1, 10000, 19)
    img_size = o4.number_input("Image size", 32, 1024, 224, step=16)
    ms = _profiled_spec(name, int(in_chans), int(num_classes), int(img_size))
    if ms is None:
        st.error(f"Unknown model `{name}`. timm cannot build it.")
        return None
    if not ms.calibrated:
        st.caption(f"Profiled automatically: {ms.params_m:.1f}M params, "
                   f"{ms.gflops_fwd:.2f} GFLOPs per image (multiply-add counted once). "
                   "VRAM is a rough estimate and the quality prior has low confidence.")
    return name, ms


def read_setup() -> Setup | None:
    """Draw the inputs and return the chosen setup (None if the model cannot be built)."""
    model_name, gpu_name, strategy, n_gpus, micro_batches, precision, disk = _pick_hardware()
    size, batch, epochs = _pick_workload()
    ms = _curated_spec(model_name) if model_name in MODEL_TABLE else None
    if model_name == _OTHER_MODEL:
        other = _other_spec()
        if other is None:
            return None
        model_name, ms = other
    with st.expander("Calibrate with a measured throughput"):
        measured = st.number_input("Measured throughput (img/s)", 0.0, 5000.0, 0.0,
                                   step=5.0, key="predict_rc_meas",
                                   help="Single-GPU fp32 throughput from a benchmark. The formulas "
                                        "assume a typical utilization. 0 means none.")
    return Setup(model_name, gpu_name, strategy, n_gpus, micro_batches, precision, disk, size,
                 batch, epochs, ms, measured if measured and measured > 0 else None)


def plan_of(s: Setup, p) -> Plan:
    """The numbers the page's first sentence quotes."""
    gs = gpu_spec(s.gpu_name)
    return Plan(model=s.model_name, gpu=s.gpu_name, n_gpus=s.n_gpus, strategy=s.strategy,
                epoch_s=p.time_per_epoch_train_s, epochs=s.epochs, total_s=p.time_total_train_s,
                vram_gb=p.vram_per_gpu_gb, gpu_vram_gb=gs.vram_gb if gs else None,
                fits=p.fits_in_memory, energy_kwh=p.energy_total_wh / _WH_PER_KWH)


def _time_table(s: Setup, p) -> None:
    st.markdown("##### Time per epoch = max(compute, I/O) + sync")
    st.dataframe(pd.DataFrame([
        {"Term": "Compute", "Value": f"{p.t_compute_s:.0f} s", "Formula": "N / (r_c(precision) x n_gpus)"},
        {"Term": "Data I/O", "Value": f"{p.t_io_s:.0f} s", "Formula": "N / r_io  (fixed, shared disk)"},
        {"Term": "Grad sync", "Value": f"{p.t_sync_s:.1f} s", "Formula": SYNC_FORMULA.get(s.strategy, "").replace("—", "-")},
        {"Term": "Time per epoch", "Value": _fmt_secs(p.time_per_epoch_train_s),
         "Formula": f"max({p.t_compute_s:.0f}, {p.t_io_s:.0f}) + {p.t_sync_s:.1f}, {p.bottleneck}-bound"},
    ]), hide_index=True, width="stretch")


def _memory_table(s: Setup, p, gs) -> None:
    ms = s.ms
    if not (ms and gs):
        return
    amp = s.precision in ("amp", "bf16")
    wo = BYTES_PER_PARAM_GRAD_OPT * ms.params_m * 1e6 / 1e9 + (2 * ms.params_m * 1e6 / 1e9 if amp else 0)
    if uses_saved_memory_model(ms):
        k = saved_bytes_factor(ms, s.precision)
        act = k * ms.saved_gb_per_img * p.batch_per_gpu
        act_formula = f"{p.batch_per_gpu} × {k:.2f} × {ms.saved_gb_per_img:.3f} GB/img (saved bytes)"
        overhead = {"Term": "CUDA overhead", "Value": "-", "Formula": "none, fitted on the allocator peak"}
    else:
        act = ms.act_gb_per_img * p.batch_per_gpu * (0.6 if amp else 1.0)
        act_formula = (f"{p.batch_per_gpu} × {ms.act_gb_per_img:.3f} GB/img" + (" × 0.6" if amp else "")
                       + ("" if ms.calibrated else " (estimated by rule)"))
        overhead = {"Term": "CUDA overhead", "Value": f"{CUDA_OVERHEAD_GB:.2f} GB", "Formula": "context + cudnn"}
    st.markdown("##### VRAM per GPU = weights, gradients and optimizer + activations + overhead")
    st.dataframe(pd.DataFrame([
        {"Term": "Weights+grad+Adam", "Value": f"{wo:.2f} GB",
         "Formula": f"16 B × {ms.params_m:.0f}M" + (" + fp16 copy" if amp else "")},
        {"Term": "Activations", "Value": f"{act:.2f} GB", "Formula": act_formula},
        overhead,
        {"Term": "Total", "Value": f"{p.vram_per_gpu_gb:.1f} GB",
         "Formula": f"{gs.vram_gb:.0f} GB available, {'fits' if p.fits_in_memory else 'OOM'}, "
                    f"max batch {p.recommended_batch}"},
    ]), hide_index=True, width="stretch")
    if not p.fits_in_memory:
        st.error(f"Out of memory: needs about {p.vram_per_gpu_gb:.1f} GB and the GPU has "
                 f"{gs.vram_gb:.0f} GB. Largest batch that fits: {p.recommended_batch}.")


def _energy_note(s: Setup, p) -> str:
    """What the strategy does to the energy, in a sentence (empty when nothing to add)."""
    if s.strategy == "ddp" and s.n_gpus > 1:
        if p.efficiency >= 0.85:
            return (" DDP scales well here (compute-bound): time drops about n times "
                    "and total energy stays close to the single-GPU value.")
        return (f" DDP is {p.bottleneck}-bound here: time barely drops while "
                f"{s.n_gpus} GPUs draw full power, so total energy rises toward "
                f"{s.n_gpus} times the single-GPU value.")
    if s.strategy == "heterogeneous":
        return (" Heterogeneous runs at the pace of the slow CPU worker and the GPU idles "
                "while it waits, so this energy is a conservative (high) estimate.")
    if s.strategy == "model_parallel" and s.n_gpus > 1:
        return (" Naive model parallelism keeps every GPU powered but idle between "
                "stages (counted at about 0.86 each) and does not save energy.")
    if s.strategy == "pipeline" and s.n_gpus > 1:
        return (" GPipe keeps every GPU busy except during the pipeline bubble. Power "
                "grows with the fraction of the step each GPU works (calibrated on "
                "2 T4).")
    return ""


def _energy_table(s: Setup, p) -> None:
    n_work = round(p.power_total_w / p.avg_power_w) if p.avg_power_w else s.n_gpus
    source = "measured calibration" if p.power_calibrated else "TDP fallback (not measured)"
    st.markdown("##### Energy per epoch = power x time")
    st.dataframe(pd.DataFrame([
        {"Term": "Power / GPU", "Value": f"{p.avg_power_w:.0f} W", "Formula": source},
        {"Term": "Total power", "Value": f"{p.power_total_w:.0f} W",
         "Formula": f"{p.avg_power_w:.0f} W x {n_work} working GPUs"},
        {"Term": "Energy train", "Value": f"{p.energy_train_wh:.2f} Wh",
         "Formula": f"{p.power_total_w:.0f} W x {p.time_per_epoch_train_s:.0f} s / 3600"},
        {"Term": "Energy eval", "Value": f"{p.energy_eval_wh:.2f} Wh",
         "Formula": f"{EVAL_POWER_FRACTION:g} x {p.power_total_w:.0f} W x {p.time_per_epoch_eval_s:.0f} s / 3600"},
        {"Term": "Energy per epoch", "Value": f"{p.energy_per_epoch_wh:.2f} Wh",
         "Formula": "train + eval"},
        {"Term": f"Energy total ({s.epochs} ep)", "Value": f"{p.energy_total_wh:.1f} Wh",
         "Formula": "energy per epoch x epochs"},
    ]), hide_index=True, width="stretch")
    st.caption("Power does not depend on precision (AMP saves energy through time). It is "
               "calibrated per GPU from measured `--fn energy` runs, with a TDP fallback for "
               "unmeasured GPUs." + _energy_note(s, p))


def _assumptions(s: Setup, p, gs) -> None:
    if not (s.ms and gs):
        return
    rio = estimate_rio(s.disk_type, s.nfs)
    source = {THROUGHPUT_THREE_TERM: "compute + memory traffic + fixed cost per step",
              THROUGHPUT_MEASURED: "measured"}.get(
        p.throughput_model,
        f"FLOPs only, MFU {MFU} x precision {precision_factor(gs, s.precision):.2f}")
    st.caption(f"Assumptions: r_c = {p.train_ips_per_gpu:.0f} img/s per GPU at {s.precision} "
               f"({source}), r_io = {rio:.0f} img/s "
               f"({s.disk_type}{' with NFS' if s.nfs else ''}), {s.ms.params_m:.0f}M params.")


def render_formulas(s: Setup, p) -> None:
    """The estimate with the formulas plugged in: time, memory and energy."""
    gs = gpu_spec(s.gpu_name)
    if p.calibrated:
        st.caption("Calibrated with the measured throughput entered above.")
    fit = "fits" if p.fits_in_memory else "OOM"
    kpis = [("Time per epoch", _fmt_secs(p.time_per_epoch_train_s))]
    if s.strategy != "single":
        kpis.append(("Speedup", f"{p.speedup:.2f}x ({p.efficiency * 100:.0f}%)"))
    kpis += [("VRAM per GPU", f"{p.vram_per_gpu_gb:.1f} GB ({fit})"),
             (f"Total time ({s.epochs} epochs)", _fmt_secs(p.time_total_train_s)),
             ("Energy per epoch", f"{p.energy_per_epoch_wh:.1f} Wh"),
             ("Total energy", f"{p.energy_total_wh:.0f} Wh"),
             ("Bottleneck", str(p.bottleneck))]
    theme.kpi_strip(kpis)
    _time_table(s, p)
    _memory_table(s, p, gs)
    _energy_table(s, p)
    _assumptions(s, p, gs)
    for note in p.notes:
        st.info(note)


def render_quality(s: Setup) -> None:
    """Expected quality (an empirical prior, not a measurement) and its curve."""
    q = predict_quality(s.model_name, dataset_size=s.dataset_size, epochs=s.epochs,
                        calibrated=s.ms.calibrated if s.ms else True)
    if q is None:
        st.info("There is no quality prior for this model.")
        return
    st.markdown("##### Expected quality (empirical prior, not a measurement)")
    qc1, qc2, qc3 = st.columns(3)
    qc1.metric("Expected best Val F1", f"{q.expected_best_f1:.3f}",
               delta=f"±{q.band:.3f}", delta_color="off")
    qc2.metric("Best epoch (approx.)", q.best_epoch)
    qc3.metric("Early stop (approx.)", q.early_stop_epoch, help="Patience of 10 epochs.")
    if s.ms is not None and not s.ms.calibrated:
        st.caption("Low confidence: the architecture is outside the curated table, so the F1 "
                   "prior is that of the nearest model family.")
    ep = q.curve_epochs
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ep + ep[::-1],
        y=[v + q.band for v in q.curve_val_f1] + [v - q.band for v in q.curve_val_f1[::-1]],
        fill="toself", fillcolor="rgba(34,114,180,0.10)",
        line={"color": "rgba(255,255,255,0)"}, name=f"±{q.band:.3f}", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ep, y=q.curve_val_f1, name="Expected Val F1",
                             mode="lines", line={"color": COLORS[0], "width": 3}))
    fig.add_trace(go.Scatter(x=ep, y=q.curve_train_f1, name="Expected Train F1",
                             mode="lines", line={"color": COLORS[0], "width": 1.6, "dash": "dot"},
                             opacity=0.6))
    fig.update_layout(**_base_layout(300, "Expected validation F1"),
                      xaxis_title="Epoch", yaxis_title="Val F1 (macro)")
    fig.update_yaxes(range=[0.0, 1.0])
    _show(fig, "predictor_quality")


def _scaling(s: Setup) -> None:
    st.markdown("##### Scaling from 1 to 8 GPUs")
    ns = [1, 2, 4, 8]
    speedups = []
    for n in ns:
        pn = s.run(n_gpus=n, epochs=1)
        speedups.append(pn.speedup if pn else 0.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=ns, name="Ideal (linear)",
                             line={"color": "#94a3b8", "dash": "dash"}))
    fig.add_trace(go.Scatter(x=ns, y=speedups, name="Predicted", mode="lines+markers",
                             line={"color": COLORS[0], "width": 2}, marker={"size": 8}))
    fig.update_layout(**_base_layout(300, "Speedup vs number of GPUs"),
                      xaxis_title="GPUs", yaxis_title="Speedup")
    fig.update_xaxes(tickvals=ns)
    _show(fig, "predictor_scaling")
    st.caption("The curve flattens when I/O or gradient sync overtakes per-GPU compute.")


def _cloud_cost(s: Setup, p) -> None:
    from src.cloud_cost import estimate_costs
    total_h = p.time_total_train_s / 3600 * (s.n_gpus if s.strategy in _DISTRIBUTED else 1)
    rows = [r for r in estimate_costs(total_h, s.gpu_name) if r["usd_per_hour"] > 0][:6]
    if not rows:
        return
    st.markdown(f"##### Cloud cost for {total_h:.1f} GPU-hours")
    cdf = pd.DataFrame([{"Provider": r["provider"], "GPU": r["gpu"],
                         "$/h": r["usd_per_hour"], _COST_COL: r["cost_usd"]} for r in rows])
    st.dataframe(cdf, hide_index=True, width="stretch", column_config={
        "$/h": st.column_config.NumberColumn("Price ($/h)", format="%.2f"),
        _COST_COL: st.column_config.NumberColumn(_COST_COL, format="%.2f")})
    _dl_csv(cdf, "predicted_cost.csv", "Download cost table")


def render_scaling_cost(s: Setup, p) -> None:
    """Distributed scaling (data-parallel strategies) and the price in the cloud."""
    if s.strategy in _DISTRIBUTED:
        _scaling(s)
    _cloud_cost(s, p)
