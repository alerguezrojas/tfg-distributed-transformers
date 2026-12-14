"""Speedup of the selected runs against a baseline run, without Streamlit: which run is the natural
baseline, what to say about each run's speedup, and the benchmark's predicted 2-GPU speedup.

Pure (pandas, no I/O beyond the benchmark CSVs): shared by the Streamlit tab and the web v2 API.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from src.web.benchmark_parser import parse_benchmark_csv, parse_ddp_scenarios
from src.web.compare_summary import precision_of
from src.i18n import cat, tr
from src.run_manifest import read_config_line
from src.training.ddp_options import config_line_variant
from src.web.run_registry import RunInfo

#: Strategies that run on several workers (the ones drawn against the perfect-scaling line).
DISTRIBUTED_MODES = ("ddp", "fsdp", "ddp_hetero", "model_parallel", "pipeline")
#: Speedup within this distance of 1 counts as "the same" (grey, not green or red).
SAME_SPEED = 0.05
#: A DDP run within this percentage of the predicted speedup counts as predicted.
PREDICTION_TOLERANCE = 15.0

MODEL_PARALLEL_NOTE = ("Model parallelism is expected to give about 1x: the stages run in "
                       "sequence and one GPU is idle while the other computes. Its purpose is to "
                       "train models that do not fit on one GPU.")
HETERO_NOTE = ("Heterogeneous DDP is slower than the GPU alone. Synchronous DDP runs at the pace "
               "of the slowest worker (here a CPU, about 50x slower).")
_NOTE_ES = {
    MODEL_PARALLEL_NOTE: (
        "Con paralelismo de modelo se espera un speedup de en torno a 1x: las etapas se ejecutan "
        "en secuencia y una GPU queda parada mientras la otra calcula. Su finalidad es entrenar "
        "modelos que no caben en una sola GPU."),
    HETERO_NOTE: (
        "El DDP heterogéneo es más lento que la GPU sola. El DDP síncrono avanza al ritmo del "
        "worker más lento (aquí una CPU, unas 50 veces más lenta)."),
}


def note_text(note: str) -> str:
    """``MODEL_PARALLEL_NOTE`` or ``HETERO_NOTE`` in the language of the request."""
    return cat(note, _NOTE_ES)


def ddp_variant(r: RunInfo) -> str:
    """ZeRO / compressed-gradient flags of a ``ddp`` run ("" for plain DDP or any other mode)."""
    return config_line_variant(read_config_line(r.log_path)) if r.mode == "ddp" else ""


def is_plain_ddp(r: RunInfo) -> bool:
    return r.mode == "ddp" and not ddp_variant(r)


def baseline_rank(r: RunInfo) -> tuple:
    """Order of candidates for the baseline: a single-GPU fp32 simple-trace run (the natural
    1.00x reference) first; ties broken by recency. The best one is the ``max``."""
    return (r.mode == "single", precision_of(r) == "fp32", r.trace_mode != "deep", r.sort_key)


def speedup_notes(r: RunInfo, base: RunInfo, speedup: float) -> list[str]:
    """What to keep in mind when reading the speedup of ``r`` against ``base``."""
    notes = []
    other_machine = r.env != base.env
    if other_machine:
        notes.append(tr("different machine ({a} vs {b}), not comparable",
                        "otra máquina ({a} frente a {b}), no comparable", a=r.env, b=base.env))
    if r.model != base.model:
        notes.append(tr("different model, not directly comparable",
                        "otro modelo, no comparable directamente"))
    if precision_of(r) != precision_of(base):
        notes.append(tr("precision {a} vs {b} (Tensor cores about 3 to 4x)",
                        "precisión {a} frente a {b} (los Tensor Cores aportan unas 3 a 4 veces)",
                        a=precision_of(r), b=precision_of(base)))
    if r.mode == "ddp" and ddp_variant(r):
        notes.append(tr("DDP with {v}: not the plain DDP the predictor models",
                        "DDP con {v}: no es el DDP simple que modela el predictor",
                        v=ddp_variant(r)))
    elif r.mode == "ddp":
        # % of ideal only makes sense vs a same-precision baseline on the same machine: otherwise
        # the Tensor-core effect or the other GPUs pollute the DDP efficiency.
        if precision_of(r) == precision_of(base) and not other_machine:
            notes.append(tr("{p}% of ideal 2x", "{p} % del 2x ideal", p=f"{speedup / 2 * 100:.0f}"))
    elif r.mode == "fsdp":
        notes.append(tr("FSDP shards the model: it trades speed for memory, not predicted",
                        "FSDP reparte el modelo: cambia velocidad por memoria, sin predicción"))
    elif r.mode == "ddp_hetero":
        notes.append(tr("synchronous + imbalanced hardware", "síncrono con hardware desequilibrado"))
    elif r.mode == "model_parallel":
        notes.append(tr("naive pipeline, about 1x expected", "pipeline simple, se espera cerca de 1x"))
    elif r.mode == "pipeline":
        notes.append(tr("GPipe micro-batches, between 1x and 2x", "micro-batches de GPipe, entre 1x y 2x"))
    if r.trace_mode == "deep" and base.trace_mode != "deep":
        notes.append(tr("deep trace, about 20% overhead", "traza deep, en torno a un 20 % de sobrecoste"))
    return notes


def predicted_2gpu_speedup(csvs: Iterable[Path], env: str, model: str) -> float | None:
    """The benchmark's predicted 2-GPU speedup for this env/model, if any."""
    for p in csvs:
        try:
            if p.parent.parent.name != env:
                continue
            meta, _ = parse_benchmark_csv(p)
            if meta.get("model_name") != model:
                continue
            scen = parse_ddp_scenarios(meta)
            if not scen.empty and {"n_gpus", "speedup"}.issubset(scen.columns):
                r2 = scen[scen["n_gpus"] == 2]
                if not r2.empty:
                    return float(r2.iloc[0]["speedup"])
        except Exception:
            pass
    return None
