"""Compare the three-term throughput model with simple reference models.

Same measurements as ``predictor_architecture_study.py`` (512 px, AMP, batch 16, three GPUs:
``docs/research/datos/throughput_arquitecturas_amp.csv``), two protocols with calibration and
validation apart (``src/analysis/baselines.py``): leave one model out (per GPU) and leave one
GPU out (constants moved by the datasheets). Prints a Markdown table of the mean absolute
relative error and the 90th percentile, per GPU and overall.

    uv run python scripts/predictor_baselines.py
    uv run python scripts/predictor_baselines.py --csv resultados.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.baselines import (  # noqa: E402
    BASELINES, Datasheet, leave_one_gpu_out, leave_one_model_out, load_sweep, summarize,
)
from src.performance_model import gpu_spec  # noqa: E402

DATA = ROOT / "docs/research/datos/throughput_arquitecturas_amp.csv"
PROTOCOLS = {"modelo fuera": leave_one_model_out, "GPU fuera": leave_one_gpu_out}


def datasheets(names, common_pi: float | None = None) -> dict[str, Datasheet]:
    out = {}
    for n in names:
        g = gpu_spec(n)
        pi = g.tensor_speedup if common_pi is None else common_pi
        out[n] = Datasheet(g.fp32_tflops * pi * 1e3, g.mem_bw_gbs)
    return out


def compute(points, common_pi: float | None = None):
    ds = datasheets(sorted({p.gpu for p in points}), common_pi)
    gpus = sorted(ds)
    rows = []
    for proto, fn in PROTOCOLS.items():
        for base in BASELINES:
            errs = fn(points, ds, base)
            for scope in [*gpus, "global"]:
                s = summarize(errs, None if scope == "global" else scope)
                rows.append((proto, base.name, scope, s.mae, s.p90, s.n))
    return gpus, rows


def markdown(gpus, rows) -> str:
    out = []
    for proto in PROTOCOLS:
        out += [f"**{proto}** (error medio absoluto / percentil 90)", "",
                "| Modelo | " + " | ".join([*gpus, "global"]) + " |",
                "|---|" + "---|" * (len(gpus) + 1)]
        for base in BASELINES:
            cells = [f"{r[3]:.0%} / {r[4]:.0%}" for r in rows if r[0] == proto and r[1] == base.name]
            out.append(f"| `{base.name}` | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", type=Path, help="escribe también los resultados en este CSV")
    ap.add_argument("--common-pi", type=float, help="mismo π en todas las GPU (1 = solo TFLOPS fp32 de la hoja); "
                    "por defecto, el π medido de cada GPU")
    args = ap.parse_args()
    points = load_sweep(DATA)
    gpus, rows = compute(points, args.common_pi)
    print(markdown(gpus, rows))
    if args.csv:
        out = os.path.realpath(args.csv)          # only inside the repository
        if os.path.commonpath([out, str(ROOT)]) != str(ROOT):
            raise SystemExit(f"--csv must be inside the repository ({ROOT})")
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["protocol", "model", "scope", "mae", "p90", "n"])
            w.writerows((*r[:3], f"{r[3]:.4f}", f"{r[4]:.4f}", r[5]) for r in rows)


if __name__ == "__main__":
    main()
