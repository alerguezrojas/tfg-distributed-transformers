"""Per-layer study of the runs with the architecture monitor (docs/estudio_capas.md).

Reads the event streams of the given runs (``logs/**/events_*.jsonl`` with ``activations`` and
``layers`` events), writes one row per run to a CSV and the study figures.

    uv run python scripts/layer_study.py                     # the eight PANDA runs of 29-30/11
    uv run python scripts/layer_study.py logs/x/events_a.jsonl logs/y/events_b.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import layer_study as ls  # noqa: E402
from src.log_storage import open_events  # noqa: E402

#: The eight PANDA runs with the monitor: same recipe (15 epochs, lr 1e-4, LLRD 0.75, AMP,
#: 512 px, 16 tiles, seed 42) on the V100 of VERODE, 29-30/11/2026.
DEFAULT_RUNS = [
    "logs/verode/panda/single/vit_small_patch16_224/events_30112026_163742.jsonl",
    "logs/verode/panda/single/vit_base_patch16_224.augreg2_in21k_ft_in1k/events_29112026_223539.jsonl",
    "logs/verode/panda/single/swin_tiny_patch4_window7_224/events_30112026_000123.jsonl",
    "logs/verode/panda/single/swinv2_tiny_window8_256/events_30112026_004311.jsonl",
    "logs/verode/panda/single/convnext_tiny.fb_in22k/events_30112026_012855.jsonl",
    "logs/verode/panda/single/resnet50/events_30112026_020049.jsonl",
    "logs/verode/panda/single/efficientnet_b0/events_30112026_023926.jsonl",
    "logs/verode/panda/single/swin_tiny_patch4_window7_224/events_30112026_143324.jsonl",
]
SHORT = {"vit_small_patch16_224": "ViT-S", "vit_base_patch16_224.augreg2_in21k_ft_in1k": "ViT-B",
         "swin_tiny_patch4_window7_224": "Swin-T", "swinv2_tiny_window8_256": "SwinV2-T",
         "convnext_tiny.fb_in22k": "ConvNeXt-T", "resnet50": "ResNet-50",
         "efficientnet_b0": "EfficientNet-B0"}
#: Runs whose parameter groups are one LLRD block each, all of the same size, and the schedule's
#: exponent per block (build_llrd_optimizer: 1 in a ViT). Swin, ConvNeXt and EfficientNet log
#: one group per stage; ResNet logs one per block, but its blocks grow from 70k to 4.5M
#: parameters, so ‖Δw‖ mixes the LR with the size of the block (the layers events carry no
#: parameter count to normalise it).
LLRD_SCALE = {"ViT-S": 1.0, "ViT-B": 1.0}
ALERT_ES = {"loss_divergence": "divergencia de la pérdida", "overfitting": "sobreajuste",
            "grad_explosion": "explosión del gradiente"}
#: A drop of the mean log10 gradient RMS larger than this below its level of epochs 2-4.
GRAD_DROP_DEX = 0.3


def load(path: Path) -> list[dict]:
    with open_events(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _cfg(events: list[dict]) -> dict:
    start = next((e for e in events if e.get("type") == "run_start"), {})
    cfg = start.get("config") or {}
    return cfg if isinstance(cfg, dict) else {}


def curves(events: list[dict]) -> dict[str, np.ndarray]:
    ends = [e for e in events if e.get("type") == "epoch_end"]
    return {"epoch": np.array([e["epoch"] for e in ends]),
            "train_loss": np.array([e["train"]["loss"] for e in ends]),
            "val_loss": np.array([e["val"]["loss"] for e in ends]),
            "qwk": np.array([e["val"].get("qwk", math.nan) for e in ends])}


def first_alert(events: list[dict], code: str) -> int | None:
    eps = [e["epoch"] for e in events if e.get("type") == "alert" and e.get("code") == code]
    return min(eps) if eps else None


def row(name: str, events: list[dict]) -> dict:
    c = curves(events)
    decay = float(_cfg(events).get("training", {}).get("llrd_decay") or 0.0)
    chk = ls.llrd_check(events, decay, LLRD_SCALE[name]) if name in LLRD_SCALE else None
    rank = ls.activation_series(events, "eff_rank_frac")
    last = int(rank.epoch.max())
    r1, rend = ls.depth_profile(rank, [1]), ls.depth_profile(rank, [last])
    ent = ls.entropy_series(events)
    s = ls.summary_by_epoch(events)
    g = s["grad_rms"]
    base = float(np.nanmedian(g[1:4]))
    drop = next((int(e) for e, v in zip(s["epoch"], g) if e > 4 and v < base - GRAD_DROP_DEX),
                None)
    corr = float(np.corrcoef(np.log10(c["train_loss"]), g[:len(c["train_loss"])])[0, 1])
    out = {"model": name, "epochs": len(c["epoch"]),
           "val_loss_min_epoch": int(np.argmin(c["val_loss"])) + 1,
           "qwk_best_epoch": int(np.nanargmax(c["qwk"])) + 1,
           "qwk_best": round(float(np.nanmax(c["qwk"])), 3),
           "overfitting_alert_epoch": first_alert(events, "overfitting"),
           "llrd_fraction": round(chk.fraction, 3) if chk else None,
           "llrd_r2": round(chk.r2, 3) if chk else None,
           "rank_min_start": round(float(np.nanmin(r1)), 3),
           "rank_min_end": round(float(np.nanmin(rend)), 3),
           "rank_mean_change": round(float(np.nanmean(rend - r1)), 3),
           "entropy_min_end": None, "entropy_mean_change": None,
           "grad_drop_epoch": drop, "corr_grad_rms_train_loss": round(corr, 2)}
    if not ent.empty:
        e1, eend = ls.depth_profile(ent, [1]), ls.depth_profile(ent, [last])
        out["entropy_min_end"] = round(float(np.nanmin(eend)), 3)
        out["entropy_mean_change"] = round(float(np.nanmean(eend - e1)), 3)
    return out


def figures(runs: dict[str, list[dict]], out: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    out.mkdir(parents=True, exist_ok=True)
    written = []

    # 1. LLRD: step size per block against the schedule.
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=False)
    for ax, name in zip(axes, [n for n in LLRD_SCALE if n in runs]):
        ev = runs[name]
        s = ls.group_series(ev, ls.STEP)
        prof = ls.depth_profile(s, range(2, int(s.epoch.max()) + 1))
        y = np.log10([v for n, v in zip(s.names, prof) if ls.is_llrd_unit(n)])
        x = np.arange(len(y))
        decay = float(_cfg(ev)["training"]["llrd_decay"])
        expected = -math.log10(decay) * LLRD_SCALE[name]
        ax.plot(x, y, "o", color="black", ms=4, label="medido")
        ax.plot(x, y.mean() + expected * (x - x.mean()), "--", color="0.5", label="programa LLRD")
        chk = ls.llrd_check(ev, decay, LLRD_SCALE[name])
        ax.set_title(f"{name}: {chk.fraction:.0%} del programa, R² {chk.r2:.2f}")
        ax.set_xlabel("bloque (entrada → salida)")
    axes[0].set_ylabel("log10 ‖Δw‖ por paso")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    written.append(out / "llrd.png")
    fig.savefig(written[-1], dpi=150)
    plt.close(fig)

    # 2. Effective rank by relative depth: first epoch and last.
    names = list(runs)
    cols = 4
    rows_ = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows_, cols, figsize=(10, 2.4 * rows_), sharey=True)
    for ax, name in zip(np.ravel(axes), names):
        s = ls.activation_series(runs[name], "eff_rank_frac")
        x = (np.arange(len(s.names)) + 1) / len(s.names)
        ax.plot(x, ls.depth_profile(s, [1]), "o-", color="0.6", ms=3, label="época 1")
        ax.plot(x, ls.depth_profile(s, [int(s.epoch.max())]), "o-", color="black", ms=3,
                label="última época")
        ax.set_title(name)
        ax.set_ylim(0, 1)
    for ax in np.ravel(axes)[len(names):]:
        ax.set_visible(False)
    np.ravel(axes)[0].legend(frameon=False)
    fig.supxlabel("profundidad relativa del bloque o etapa")
    fig.supylabel("rango efectivo / min(tokens, canales)")
    fig.tight_layout()
    written.append(out / "rango_efectivo.png")
    fig.savefig(written[-1], dpi=150)
    plt.close(fig)

    # 3. ViT-B: curves, gradient RMS and alerts per epoch.
    if "ViT-B" in runs:
        ev = runs["ViT-B"]
        c = curves(ev)
        s = ls.summary_by_epoch(ev)
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True)
        a1.plot(c["epoch"], c["train_loss"], "o-", color="0.6", ms=3, label="pérdida de entrenamiento")
        a1.plot(c["epoch"], c["val_loss"], "o-", color="black", ms=3, label="pérdida de validación")
        a1b = a1.twinx()
        a1b.plot(c["epoch"], c["qwk"], "s--", color="0.35", ms=3, label="QWK de validación")
        a1b.set_ylabel("QWK")
        a1.set_ylabel("pérdida")
        a1.legend(frameon=False, loc="upper center")
        a1b.legend(frameon=False, loc="lower right")
        a2.plot(s["epoch"], s["grad_rms"], "o-", color="black", ms=3)
        a2.set_ylabel("media de log10 RMS del\ngradiente de los bloques")
        a2.set_xlabel("época")
        for code, style in (("loss_divergence", "-"), ("overfitting", "--"),
                            ("grad_explosion", ":")):
            ep = first_alert(ev, code)
            if ep is not None:
                for ax in (a1, a2):
                    ax.axvline(ep, color="0.3", ls=style, lw=0.8)
                a2.text(ep, a2.get_ylim()[1], ALERT_ES[code], rotation=90,
                        va="top", ha="right", fontsize=7)
        fig.tight_layout()
        written.append(out / "vit_b_alertas.png")
        fig.savefig(written[-1], dpi=150)
        plt.close(fig)

    # 4. Layer x epoch maps of ViT-B: change of each statistic against epoch 1.
    if "ViT-B" in runs:
        metrics = ["act_rms", "grad_rms", "eff_rank_frac", ls.ENTROPY]
        fig, axes = plt.subplots(1, len(metrics), figsize=(11, 3.2))
        for ax, metric in zip(axes, metrics):
            s = ls.series(runs["ViT-B"], metric)
            ep, m = ls.epoch_matrix(s)
            if metric in ls.LOG_METRICS:
                d, label = np.log10(m / m[0]), "log10 del cociente con la época 1"
            else:
                d, label = m - m[0], "diferencia con la época 1"
            lim = float(np.nanmax(np.abs(d))) or 1.0
            im = ax.imshow(d.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-lim,
                           vmax=lim, extent=(ep[0] - 0.5, ep[-1] + 0.5, -0.5, len(s.names) - 0.5))
            ax.set_title(metric)
            ax.set_xlabel("época")
            fig.colorbar(im, ax=ax, label=label, fraction=0.05)
        axes[0].set_ylabel("bloque (0 = junto a la entrada)")
        fig.tight_layout()
        written.append(out / "vit_b_capa_epoca.png")
        fig.savefig(written[-1], dpi=150)
        plt.close(fig)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="*", help="events_*.jsonl files (default: the PANDA runs)")
    ap.add_argument("--csv", default="docs/research/datos/estudio_capas.csv")
    ap.add_argument("--figures", default="docs/img/estudio_capas")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    runs: dict[str, list[dict]] = {}
    for p in args.runs or DEFAULT_RUNS:
        ev = load(ROOT / p if not Path(p).is_absolute() else Path(p))
        model = next(e["model"] for e in ev if e.get("type") == "run_start")
        name = SHORT.get(model, model)
        while name in runs:          # a repeated model (second seed or run)
            name += "'"
        runs[name] = ev
    rows = [row(n.rstrip("'"), ev) | {"model": n} for n, ev in runs.items()]
    out = ROOT / args.csv
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    if not args.no_figures:
        for p in figures(runs, ROOT / args.figures):
            print("figure:", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
