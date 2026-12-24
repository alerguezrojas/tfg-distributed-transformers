"""What ``paravit estimate`` prints: the analytic prediction with its formulas."""
from __future__ import annotations

import math

import typer
from rich.panel import Panel
from rich.table import Table

from src.cli_common import console, fmt_secs
from src.training.strategies import get_strategy


def show_prediction(model: str, gpu: str, strategy: str, n_gpus: int, batch: int,
                     precision: str, dataset_size: int, epochs: int, disk: str,
                     in_chans: int = 3, num_classes: int = 19, img_size: int = 224,
                     zero1: bool = False) -> None:
    """Render the analytic prediction in full: a headline, the time and memory
    formulas with the values plugged in, expected quality, scaling and cloud cost.
    Shared by `predict` and `menu`."""
    from src.model_profile import resolve_model_spec
    from src.performance_model import (
        CUDA_OVERHEAD_GB,
        NOT_MODELLED,
        SYNC_FORMULA,
        estimate_rio,
        eval_power_fraction,
        gpu_spec,
        predict_quality,
        vram_terms,
    )
    from src.prediction_range import time_range
    from src.performance_model import predict as _predict
    nfs = disk == "nfs"
    try:
        strat = get_strategy(strategy).name
    except ValueError as err:
        raise typer.BadParameter(str(err)) from None
    if zero1 and strat != "ddp":
        raise typer.BadParameter("--zero1 only applies to --strategy ddp.")
    if strat in NOT_MODELLED:
        console.print(f"[yellow]{NOT_MODELLED[strat]}[/]")
        return
    ms, gs = resolve_model_spec(model, in_chans, num_classes, img_size), gpu_spec(gpu)
    if ms is None:
        console.print(f"[red]Unknown model '{model}': not in the table and timm cannot build it.[/]")
        return
    if gs is None:
        console.print(f"[red]Unknown GPU '{gpu}': not in the table (see GPU_TABLE in "
                      "src/performance_model.py); a similar card is never assumed.[/]")
        return
    p = _predict(strat, model, gpu, n_gpus=n_gpus, dataset_size=dataset_size,
                 batch=batch, precision=precision, epochs=epochs, disk_type=disk, nfs=nfs,
                 model=ms, zero1=zero1)
    if p is None:
        console.print("[red]Unknown model or GPU spec.[/]")
        return
    q = predict_quality(model, dataset_size=dataset_size, epochs=epochs,
                        calibrated=ms.calibrated)

    # ── Headline ────────────────────────────────────────────────────────────────
    fit = "[green]fits[/]" if p.fits_in_memory else "[red]OOM[/]"
    sp = f" · {p.speedup:.2f}× ({p.efficiency*100:.0f}% eff)" if strat != "single" else ""
    console.print(Panel(
        f"[bold]{model}[/] · {gpu} · {strategy} ×{n_gpus} · {precision} · "
        f"{dataset_size:,} imgs/epoch\n"
        f"[bold]{fmt_secs(p.time_per_epoch_total_s)}[/]/epoch "
        f"({fmt_secs(p.time_per_epoch_train_s)} train + "
        f"{fmt_secs(p.time_per_epoch_eval_s)} val){sp}  ·  "
        f"{p.vram_per_gpu_gb:.1f} GB/GPU {fit}  ·  "
        f"total [bold]{fmt_secs(p.time_total_s)}[/] for {epochs} ep  ·  "
        f"~{p.energy_per_epoch_wh:.1f} Wh/epoch ([bold]{p.energy_total_wh:.0f} Wh[/] total)  ·  "
        f"bottleneck [bold]{p.bottleneck}[/]",
        title="Prediction", border_style="cyan", expand=False))
    around = time_range(p, dataset_size)
    if around:
        console.print(f"Likely range: {fmt_secs(p.time_per_epoch_total_s * around.low)} to "
                      f"{fmt_secs(p.time_per_epoch_total_s * around.high)} per epoch, "
                      f"{fmt_secs(p.time_total_s * around.low)} to {fmt_secs(p.time_total_s * around.high)} in total "
                      f"[dim](8 in 10 of {around.setups} similar setups already trained; "
                      f"{around.new_dataset:.0%} with a new dataset; without grad-monitor, color_jitter or grad_checkpointing)[/]")
    else:
        console.print("[dim]No likely range: no runs already trained are close enough to this setup "
                      "(GPUs, precision, disk or dataset size).[/]")

    # ── Time / epoch: the master formula with the values plugged in ──────────────
    tt = Table(title="Train time / epoch = max(compute, I/O) + sync", border_style="cyan")
    tt.add_column("Term", style="bold"); tt.add_column("Value", justify="right")
    tt.add_column("Formula", style="dim")
    tt.add_row("Compute", f"{p.t_compute_s:.0f} s", "N / (r_c(precision) · n_gpus)")
    tt.add_row("Data I/O", f"{p.t_io_s:.0f} s", "N / r_io  (fixed, shared disk)")
    tt.add_row("Grad sync", f"{p.t_sync_s:.1f} s", SYNC_FORMULA.get(strat, ""))
    tt.add_row("Time/epoch", fmt_secs(p.time_per_epoch_train_s),
               f"max({p.t_compute_s:.0f}, {p.t_io_s:.0f}) + {p.t_sync_s:.1f} → "
               f"[bold]{p.bottleneck}[/]-bound")
    console.print(tt)

    # ── VRAM: the memory formula with the values plugged in ──────────────────────
    if ms and gs:
        amp = precision in ("amp", "bf16")
        vt = vram_terms(ms, p.batch_per_gpu, precision, p.optimizer_shards)
        mt = Table(title="VRAM / GPU = weights+grad+optimizer + activations + overhead",
                   border_style="cyan")
        mt.add_column("Term", style="bold"); mt.add_column("Value", justify="right")
        mt.add_column("Formula", style="dim")
        mt.add_row("Weights+grad+Adam", f"{vt.weights_opt_gb:.2f} GB",
                   f"16 B × {ms.params_m:.0f}M" + (" + fp16 copy" if vt.fp16_copy else "")
                   + (f" − (1 − 1/{p.optimizer_shards}) × 8 B × {ms.params_m:.0f}M (ZeRO-1)"
                      if p.optimizer_shards > 1 else ""))
        if vt.source == "rule":
            mt.add_row("Activations", f"{vt.act_gb:.2f} GB",
                       f"{p.batch_per_gpu} × {ms.act_gb_per_img:.3f} GB/img" + (" × 0.6" if amp else "")
                       + ("" if ms.calibrated else " (estimated by rule)"))
            mt.add_row("CUDA overhead", f"{CUDA_OVERHEAD_GB:.2f} GB", "context + cudnn")
        else:
            label = "saved bytes under autocast" if vt.source == "autocast" else "saved bytes"
            mt.add_row("Activations", f"{vt.act_gb:.2f} GB",
                       f"{p.batch_per_gpu} × {vt.k:.2f} × {vt.saved_gb:.3f} GB/img ({label})")
            mt.add_row("CUDA overhead", "—", "none: fitted on the allocator peak")
        mt.add_row("Total", f"{p.vram_per_gpu_gb:.1f} GB",
                   f"vs {gs.vram_gb:.0f} GB → {'fits' if p.fits_in_memory else 'OOM'} · "
                   f"max batch {p.recommended_batch}")
        console.print(mt)

    # ── Energy: power × time, with calibrated effective power ──────────────────────
    _n_work = round(p.power_total_w / p.avg_power_w) if p.avg_power_w else n_gpus
    _p_src = "measured calibration" if p.power_calibrated else "TDP fallback (not measured)"
    et = Table(title="Energy / epoch = power × time", border_style="cyan")
    et.add_column("Term", style="bold"); et.add_column("Value", justify="right")
    et.add_column("Formula", style="dim")
    et.add_row("Power / GPU", f"{p.avg_power_w:.0f} W", _p_src)
    et.add_row("Total power", f"{p.power_total_w:.0f} W",
               f"{p.avg_power_w:.0f} W × {_n_work} working GPU(s)")
    et.add_row("Energy train", f"{p.energy_train_wh:.2f} Wh",
               f"{p.power_total_w:.0f} W × {p.time_per_epoch_train_s:.0f} s / 3600")
    et.add_row("Energy eval", f"{p.energy_eval_wh:.2f} Wh",
               f"{eval_power_fraction(gs):g} × {p.power_total_w:.0f} W × {p.time_per_epoch_eval_s:.0f} s / 3600")
    et.add_row("Energy/epoch", f"{p.energy_per_epoch_wh:.2f} Wh", "train + eval")
    et.add_row(f"Energy total ({epochs} ep)", f"{p.energy_total_wh:.1f} Wh", "energy/epoch × epochs")
    console.print(et)

    # ── Expected quality ─────────────────────────────────────────────────────────
    if q is not None:
        qt = Table(title="Expected quality (empirical prior — not a measurement)",
                   border_style="cyan", show_header=False)
        qt.add_column("k", style="bold"); qt.add_column("v")
        qt.add_row("Expected Val F1", f"{q.expected_best_f1:.3f} ± {q.band:.3f}")
        qt.add_row("Best epoch ≈", str(q.best_epoch))
        qt.add_row("Early stop ≈", str(q.early_stop_epoch))
        qt.add_row("Confidence", str(q.confidence)
                   + ("" if ms.calibrated else " (architecture outside the curated table)"))
        console.print(qt)

    # ── Scaling 1→8 GPUs (data-parallel) ─────────────────────────────────────────
    if strat in ("ddp", "heterogeneous"):
        sct = Table(title="Scaling (predicted)", border_style="cyan")
        sct.add_column("GPUs", justify="right"); sct.add_column("Speedup", justify="right")
        sct.add_column("Efficiency", justify="right"); sct.add_column("Time/epoch", justify="right")
        for ng in (1, 2, 4, 8):
            pn = _predict(strat, model, gpu, n_gpus=ng, dataset_size=dataset_size, batch=batch,
                          precision=precision, epochs=1, disk_type=disk, nfs=nfs, model=ms,
                          zero1=zero1 and strat == "ddp")
            if pn:
                sct.add_row(str(ng), f"{pn.speedup:.2f}×", f"{pn.efficiency*100:.0f}%",
                            fmt_secs(pn.time_per_epoch_train_s))
        console.print(sct)

    # ── Cloud cost ───────────────────────────────────────────────────────────────
    try:
        from src.cloud_cost import estimate_costs
        total_h = p.time_total_train_s / 3600 * (n_gpus if strat in ("ddp", "heterogeneous") else 1)
        rows = [r for r in estimate_costs(total_h, gpu) if r["usd_per_hour"] > 0][:5]
        if rows:
            ct = Table(title=f"Cloud cost · {total_h:.1f} GPU-hours", border_style="cyan")
            ct.add_column("Provider"); ct.add_column("GPU")
            ct.add_column("$/h", justify="right"); ct.add_column("Cost", justify="right")
            for r in rows:
                ct.add_row(r["provider"], r["gpu"], f"${r['usd_per_hour']:.2f}", f"${r['cost_usd']:.2f}")
            console.print(ct)
    except Exception:
        pass

    # ── Assumptions behind the formulas ──────────────────────────────────────────
    if ms and gs:
        rio = estimate_rio(disk, nfs)
        console.print(
            f"[dim]Assumptions: r_c ≈ {p.train_ips_per_gpu:.0f} img/s/GPU at {precision} "
            f"({_throughput_source(p.throughput_model, gs, precision)}) · "
            + ("dataset in memory, no disk floor" if math.isinf(rio)
               else f"r_io ≈ {rio:.0f} img/s ({disk}{'+NFS' if nfs else ''})")
            + f" · {ms.params_m:.0f}M params. "
            f"Calibrate with a measured throughput in the Benchmark CLI.[/]")
    if p.calibrated:
        console.print("[green]Calibrated with a measured throughput.[/]")
    for note in p.notes:
        console.print(f"[yellow]•[/] {note}")


def _throughput_source(model: str, gpu, precision: str) -> str:
    """One line on where the predicted throughput comes from (see performance_model)."""
    from src.performance_model import (
        MFU,
        THROUGHPUT_MEASURED,
        THROUGHPUT_THREE_TERM,
        precision_factor,
    )
    if model == THROUGHPUT_THREE_TERM:
        return "compute + memory traffic + fixed cost per step"
    if model == THROUGHPUT_MEASURED:
        return "measured"
    return f"FLOPs only, MFU {MFU} × precision {precision_factor(gpu, precision):.2f}"
