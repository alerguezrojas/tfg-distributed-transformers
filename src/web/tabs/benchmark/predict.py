"""Benchmark — the analytic Predict tab (no GPU, just formulas).

Mirrors `paravit estimate`: pick a config and get the full estimate — time and memory
with the formulas plugged in, expected quality, distributed scaling and cloud cost.
Powered by src/performance_model.py (no benchmark run)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.performance_model import (
    GPU_TABLE, MODEL_TABLE, ModelSpec, predict, predict_quality, gpu_spec,
    DEFAULT_MICRO_BATCHES, MFU, STRATEGIES, SYNC_FORMULA, THROUGHPUT_MEASURED, THROUGHPUT_THREE_TERM, estimate_rio, precision_factor,
    BYTES_PER_PARAM_GRAD_OPT, CUDA_OVERHEAD_GB, N_FULL_TRAIN, N_SUBSET_TRAIN,
    EVAL_POWER_FRACTION, saved_bytes_factor, uses_saved_memory_model,
)
from src.web.run_estimate import DEFAULT_IMG_SIZE
from src.web.ui.charts import COLORS, _show, _base_layout, _dl_csv


_OTHER_MODEL = "Other timm model…"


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


def _analytic_predictor() -> None:
    """Closed-form predictor for ANY (strategy, model, GPU, n_gpus, dataset, batch,
    precision) — no benchmark. Shows the time/memory formulas with the values."""
    st.markdown("### Estimate a training before running it")
    st.caption(
        "Pick the parameters and get the full estimate — **with the formulas behind "
        "it** — from analytic models calibrated on real data, **without running "
        "anything**. Same engine as `paravit estimate`. How far it can be trusted — what is "
        "calibrated and what is validated against runs it has not seen, per hardware and "
        "regime — is documented in `docs/performance_model.md` (§4 and §8)."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        _models = [*MODEL_TABLE.keys(), _OTHER_MODEL]
        model_name = st.selectbox("Model", _models, index=_models.index("vit_base_patch16_224"),
                                  help="The curated, calibrated models — or any other timm "
                                       "model, profiled automatically.")
        gpu_name = st.selectbox("GPU", list(GPU_TABLE.keys()),
                                index=list(GPU_TABLE.keys()).index("Tesla T4"))
    with c2:
        strategy = st.selectbox("Strategy", list(STRATEGIES))
        n_gpus = st.number_input("Number of GPUs", 1, 8, 2 if strategy != "single" else 1)
        micro_batches = (st.number_input("Micro-batches (GPipe)", 1, 64, DEFAULT_MICRO_BATCHES)
                         if strategy == "pipeline" else DEFAULT_MICRO_BATCHES)
    with c3:
        precision = st.selectbox("Precision", ["fp32", "amp", "tf32", "bf16"])
        disk_type = st.selectbox("Disk", ["ssd", "nvme", "hdd", "nfs"])

    c4, c5, c6 = st.columns(3)
    with c4:
        _ds_choice = st.selectbox(
            "Dataset", [f"Subset ({N_SUBSET_TRAIN:,})", f"Full ({N_FULL_TRAIN:,})", "Custom"],
            help="Full BigEarthNet-S2 train split, the demo subset, or a custom count.")
        if _ds_choice.startswith("Full"):
            dataset_size = N_FULL_TRAIN
        elif _ds_choice.startswith("Subset"):
            dataset_size = N_SUBSET_TRAIN
        else:
            dataset_size = st.number_input("Custom train images / epoch", 100, 300000, 5000, step=500)
    with c5:
        batch = st.number_input("Global batch size", 1, 1024, 96, step=8)
    with c6:
        epochs = st.number_input("Epochs", 1, 200, 15)

    if strategy == "single":
        n_gpus = 1
    nfs = disk_type == "nfs"

    ms = MODEL_TABLE[model_name] if model_name in MODEL_TABLE else None
    if ms is not None:
        # The table is calibrated at 3 × 224²; another resolution is profiled (FLOPs, memory).
        t_img = st.number_input("Image size (px)", 32, 1024, DEFAULT_IMG_SIZE, step=16,
                                key="predict_table_img_size",
                                help=f"The curated table is at {DEFAULT_IMG_SIZE} px; another "
                                     "size is profiled automatically (3 channels).")
        if int(t_img) != DEFAULT_IMG_SIZE:
            ms = _profiled_spec(model_name, 3, 19, int(t_img)) or ms
            if not ms.calibrated:
                st.caption(f"Profiled at {int(t_img)} px: {ms.params_m:.1f}M params, "
                           f"{ms.gflops_fwd:.2f} GFLOPs/image. Activation memory is estimated by "
                           "rule, so VRAM is rough.")
    if model_name == _OTHER_MODEL:
        o1, o2, o3, o4 = st.columns([3, 1, 1, 1])
        model_name = o1.text_input("timm model name", "convnext_tiny").strip()
        in_chans = o2.number_input("Input channels", 1, 64, 3)
        num_classes = o3.number_input("Classes", 1, 10000, 19)
        img_size = o4.number_input("Image size", 32, 1024, 224, step=16)
        ms = _profiled_spec(model_name, int(in_chans), int(num_classes), int(img_size))
        if ms is None:
            st.error(f"Unknown model `{model_name}`: timm cannot build it.")
            return
        if not ms.calibrated:
            st.caption(f"Profiled automatically: {ms.params_m:.1f}M params, "
                       f"{ms.gflops_fwd:.2f} GFLOPs/image (multiply-add = 1, as in the "
                       f"curated table). Activation memory is estimated by rule, so VRAM is rough; "
                       f"in mixed precision the throughput comes from the three-term model "
                       f"(compute + memory traffic), in fp32 from FLOPs only (MFU calibrated on "
                       f"vit_base) — quality is low-confidence.")

    with st.expander("Calibrate with a measured throughput (optional)"):
        st.caption("Pure formulas assume a typical model-FLOPs utilization. Enter a real "
                   "single-GPU throughput (fp32, img/s, from a Measure-tab benchmark) to "
                   "ground the estimate on this exact hardware — it is then flagged *calibrated*.")
        rc_meas = st.number_input("Measured throughput (img/s, 0 = none)", 0.0, 5000.0, 0.0,
                                  step=5.0, key="predict_rc_meas")
    rc_measured = rc_meas if rc_meas and rc_meas > 0 else None

    p = predict(strategy, model_name, gpu_name, n_gpus=int(n_gpus),
                dataset_size=int(dataset_size), batch=int(batch), precision=precision,
                epochs=int(epochs), disk_type=disk_type, nfs=nfs, rc_measured=rc_measured,
                model=ms, micro_batches=int(micro_batches))
    if p is None:
        st.error("Unknown model or GPU spec.")
        return
    gs = gpu_spec(gpu_name)

    # ── Headline strip ──────────────────────────────────────────────────────────
    if p.calibrated:
        st.success("Calibrated with the measured throughput you entered.")
    fit = "fits" if p.fits_in_memory else "**OOM**"
    sp = f" · {p.speedup:.2f}× ({p.efficiency*100:.0f}% eff)" if strategy != "single" else ""
    st.markdown(f"**{model_name.replace('_patch16_224','')} · {gpu_name} · {strategy} · "
                f"{precision}** → ~{_fmt_secs(p.time_per_epoch_train_s)}/epoch{sp} · "
                f"{p.vram_per_gpu_gb:.1f} GB/GPU ({fit}) · total "
                f"{_fmt_secs(p.time_total_train_s)} for {int(epochs)} ep · "
                f"~{p.energy_per_epoch_wh:.1f} Wh/epoch ({p.energy_total_wh:.0f} Wh total) · "
                f"bottleneck **{p.bottleneck}**")

    # ── Time / epoch formula ──────────────────────────────────────────────────────
    st.markdown("#### Time / epoch = max(compute, I/O) + sync")
    time_tbl = pd.DataFrame([
        {"Term": "Compute", "Value": f"{p.t_compute_s:.0f} s", "Formula": "N / (r_c(precision) · n_gpus)"},
        {"Term": "Data I/O", "Value": f"{p.t_io_s:.0f} s", "Formula": "N / r_io  (fixed, shared disk)"},
        {"Term": "Grad sync", "Value": f"{p.t_sync_s:.1f} s", "Formula": SYNC_FORMULA.get(strategy, "")},
        {"Term": "Time / epoch", "Value": _fmt_secs(p.time_per_epoch_train_s),
         "Formula": f"max({p.t_compute_s:.0f}, {p.t_io_s:.0f}) + {p.t_sync_s:.1f} → {p.bottleneck}-bound"},
    ])
    st.dataframe(time_tbl, hide_index=True, width="stretch")

    # ── VRAM formula ──────────────────────────────────────────────────────────────
    if ms and gs:
        amp = precision in ("amp", "bf16")
        wo = BYTES_PER_PARAM_GRAD_OPT * ms.params_m * 1e6 / 1e9 + (2 * ms.params_m * 1e6 / 1e9 if amp else 0)
        saved = uses_saved_memory_model(ms)
        if saved:
            k = saved_bytes_factor(ms, precision)
            act = k * ms.saved_gb_per_img * p.batch_per_gpu
            act_formula = f"{p.batch_per_gpu} × {k:.2f} × {ms.saved_gb_per_img:.3f} GB/img (saved bytes)"
            overhead = {"Term": "CUDA overhead", "Value": "—", "Formula": "none: fitted on the allocator peak"}
        else:
            act = ms.act_gb_per_img * p.batch_per_gpu * (0.6 if amp else 1.0)
            act_formula = (f"{p.batch_per_gpu} × {ms.act_gb_per_img:.3f} GB/img" + (" × 0.6" if amp else "")
                           + ("" if ms.calibrated else " (estimated by rule)"))
            overhead = {"Term": "CUDA overhead", "Value": f"{CUDA_OVERHEAD_GB:.2f} GB", "Formula": "context + cudnn"}
        st.markdown("#### VRAM / GPU = weights+grad+optimizer + activations + overhead")
        mem_tbl = pd.DataFrame([
            {"Term": "Weights+grad+Adam", "Value": f"{wo:.2f} GB",
             "Formula": f"16 B × {ms.params_m:.0f}M" + (" + fp16 copy" if amp else "")},
            {"Term": "Activations", "Value": f"{act:.2f} GB", "Formula": act_formula},
            overhead,
            {"Term": "Total", "Value": f"{p.vram_per_gpu_gb:.1f} GB",
             "Formula": f"vs {gs.vram_gb:.0f} GB → {'fits' if p.fits_in_memory else 'OOM'} · "
                        f"max batch {p.recommended_batch}"},
        ])
        st.dataframe(mem_tbl, hide_index=True, width="stretch")
        if not p.fits_in_memory:
            st.error(f"Out of memory: needs ~{p.vram_per_gpu_gb:.1f} GB, GPU has "
                     f"{gs.vram_gb:.0f} GB. Largest batch that fits: **{p.recommended_batch}**.")

    # ── Energy / epoch formula ────────────────────────────────────────────────────
    _n_work = round(p.power_total_w / p.avg_power_w) if p.avg_power_w else int(n_gpus)
    _p_src = "measured calibration" if p.power_calibrated else "TDP fallback (not measured)"
    st.markdown("#### Energy / epoch = power × time")
    energy_tbl = pd.DataFrame([
        {"Term": "Power / GPU", "Value": f"{p.avg_power_w:.0f} W", "Formula": _p_src},
        {"Term": "Total power", "Value": f"{p.power_total_w:.0f} W",
         "Formula": f"{p.avg_power_w:.0f} W × {_n_work} working GPU(s)"},
        {"Term": "Energy train", "Value": f"{p.energy_train_wh:.2f} Wh",
         "Formula": f"{p.power_total_w:.0f} W × {p.time_per_epoch_train_s:.0f} s / 3600"},
        {"Term": "Energy eval", "Value": f"{p.energy_eval_wh:.2f} Wh",
         "Formula": f"{EVAL_POWER_FRACTION:g} × {p.power_total_w:.0f} W × {p.time_per_epoch_eval_s:.0f} s / 3600"},
        {"Term": "Energy / epoch", "Value": f"{p.energy_per_epoch_wh:.2f} Wh",
         "Formula": "train + eval"},
        {"Term": f"Energy total ({int(epochs)} ep)", "Value": f"{p.energy_total_wh:.1f} Wh",
         "Formula": "energy/epoch × epochs"},
    ])
    st.dataframe(energy_tbl, hide_index=True, width="stretch")
    _energy_note = ""
    if strategy == "ddp" and int(n_gpus) > 1:
        if p.efficiency >= 0.85:
            _energy_note = (" DDP scales well here (compute-bound), so wall-clock drops ~n× "
                            "and total energy stays ≈ single-GPU.")
        else:
            _energy_note = (f" DDP is {p.bottleneck}-bound here: wall-clock barely drops while "
                            f"{int(n_gpus)} GPUs draw full power, so total energy rises toward "
                            f"~{int(n_gpus)}× — energy is only conserved with near-linear speedup.")
    elif strategy == "heterogeneous":
        _energy_note = (" Heterogeneous runs at the pace of the slow CPU worker; only the GPU "
                        "draws meaningful power, and it idles below its compute-bound figure "
                        "while it waits — so this energy is a conservative (high) estimate.")
    elif strategy == "model_parallel" and int(n_gpus) > 1:
        _energy_note = (" Naive model parallelism keeps every GPU powered but idling between "
                        "pipeline stages (counted at ~0.86× each); it does not save energy.")
    elif strategy == "pipeline" and int(n_gpus) > 1:
        _energy_note = (" GPipe keeps every GPU busy except during the pipeline bubble; its power "
                        "grows with the fraction of the step each GPU works (calibrated on "
                        "2 × T4).")
    st.caption("Power is precision-independent (AMP saves energy through *time*, not watts) "
               "and calibrated per GPU from the project's measured `--fn energy` runs; "
               "unmeasured GPUs use a TDP fallback (flagged)." + _energy_note)

    # ── Expected quality (empirical prior) + curve ───────────────────────────────
    q = predict_quality(model_name, dataset_size=int(dataset_size), epochs=int(epochs),
                        calibrated=ms.calibrated if ms else True)
    if q is not None:
        st.markdown("#### Expected quality (empirical prior — not a measurement)")
        qc1, qc2, qc3 = st.columns(3)
        qc1.metric("Expected best Val F1", f"{q.expected_best_f1:.3f}",
                   delta=f"±{q.band:.3f}", delta_color="off")
        qc2.metric("Best epoch ≈", q.best_epoch)
        qc3.metric("Early stop ≈", q.early_stop_epoch, help="patience=10")
        if ms is not None and not ms.calibrated:
            st.caption("Low confidence: this architecture is outside the curated table, so "
                       "the F1 prior is that of the nearest model family, not a run of it.")
        ep = q.curve_epochs
        fig_q = go.Figure()
        fig_q.add_trace(go.Scatter(
            x=ep + ep[::-1],
            y=[v + q.band for v in q.curve_val_f1] + [v - q.band for v in q.curve_val_f1[::-1]],
            fill="toself", fillcolor="rgba(34,114,180,0.10)",
            line={"color": "rgba(255,255,255,0)"}, name=f"±{q.band:.3f}", hoverinfo="skip"))
        fig_q.add_trace(go.Scatter(x=ep, y=q.curve_val_f1, name="Expected Val F1",
                                   mode="lines", line={"color": COLORS[0], "width": 3}))
        fig_q.add_trace(go.Scatter(x=ep, y=q.curve_train_f1, name="Expected Train F1",
                                   mode="lines", line={"color": COLORS[0], "width": 1.6, "dash": "dot"},
                                   opacity=0.6))
        fig_q.update_layout(**_base_layout(300, "Expected Val F1 curve (empirical prior)"),
                            xaxis_title="Epoch", yaxis_title="Val F1 (macro)")
        fig_q.update_yaxes(range=[0.0, 1.0])
        _show(fig_q, "predictor_quality")

    # ── Distributed scaling 1→8 GPUs ─────────────────────────────────────────────
    if strategy in ("ddp", "heterogeneous"):
        st.markdown("#### Scaling 1 → 8 GPUs (predicted)")
        ns = [1, 2, 4, 8]
        sp_vals = []
        for n in ns:
            pn = predict(strategy, model_name, gpu_name, n_gpus=n, dataset_size=int(dataset_size),
                         batch=int(batch), precision=precision, epochs=1, disk_type=disk_type, nfs=nfs,
                         model=ms, micro_batches=int(micro_batches))
            sp_vals.append(pn.speedup if pn else 0.0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ns, y=ns, name="Ideal (linear)",
                                 line={"color": "#94a3b8", "dash": "dash"}))
        fig.add_trace(go.Scatter(x=ns, y=sp_vals, name="Predicted", mode="lines+markers",
                                 line={"color": COLORS[0], "width": 2}, marker={"size": 8}))
        fig.update_layout(**_base_layout(300, "Speedup vs number of GPUs"),
                          xaxis_title="GPUs", yaxis_title="Speedup ×")
        fig.update_xaxes(tickvals=ns)
        _show(fig, "predictor_scaling")
        st.caption("The curve flattens when the fixed I/O total or the gradient-sync term "
                   "overtakes the per-GPU compute.")

    # ── Cloud cost ───────────────────────────────────────────────────────────────
    from src.cloud_cost import estimate_costs
    total_h = p.time_total_train_s / 3600 * (n_gpus if strategy in ("ddp", "heterogeneous") else 1)
    rows = [r for r in estimate_costs(total_h, gpu_name) if r["usd_per_hour"] > 0][:6]
    if rows:
        st.markdown(f"#### Cloud cost · {total_h:.1f} GPU-hours")
        cdf = pd.DataFrame([{"Provider": r["provider"], "GPU": r["gpu"],
                             "$/h": r["usd_per_hour"], "Cost ($)": r["cost_usd"]} for r in rows])
        st.dataframe(cdf, hide_index=True, width="stretch")
        _dl_csv(cdf, "predicted_cost.csv", "Download cost table")

    # ── Assumptions ──────────────────────────────────────────────────────────────
    if ms and gs:
        rio = estimate_rio(disk_type, nfs)
        source = {THROUGHPUT_THREE_TERM: "compute + memory traffic + fixed cost per step",
                  THROUGHPUT_MEASURED: "measured"}.get(
            p.throughput_model,
            f"FLOPs only, MFU {MFU} × precision {precision_factor(gs, precision):.2f}")
        st.caption(f"Assumptions: r_c ≈ {p.train_ips_per_gpu:.0f} img/s/GPU at {precision} "
                   f"({source}) · r_io ≈ {rio:.0f} img/s "
                   f"({disk_type}{'+NFS' if nfs else ''}) · {ms.params_m:.0f}M params.")
    for note in p.notes:
        st.info(note)
