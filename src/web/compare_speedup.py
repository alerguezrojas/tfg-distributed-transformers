"""Speedup of the selected runs against a baseline run, without Streamlit: which run is the natural
baseline, what to say about each run's speedup, and the benchmark's predicted 2-GPU speedup.

Pure (pandas, no I/O beyond the benchmark CSVs): shared by the Streamlit tab and the web v2 API.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from src.web.benchmark_parser import parse_benchmark_csv, parse_ddp_scenarios
from src.web.compare_summary import precision_of
from src.web.run_registry import RunInfo

#: Strategies that run on several workers (the ones drawn against the perfect-scaling line).
DISTRIBUTED_MODES = ("ddp", "ddp_hetero", "model_parallel", "pipeline")
#: Speedup within this distance of 1 counts as "the same" (grey, not green or red).
SAME_SPEED = 0.05
#: A DDP run within this percentage of the predicted speedup counts as predicted.
PREDICTION_TOLERANCE = 15.0

MODEL_PARALLEL_NOTE = ("Model parallelism is expected to give about 1x: the stages run in "
                       "sequence and one GPU is idle while the other computes. Its purpose is to "
                       "train models that do not fit on one GPU.")
HETERO_NOTE = ("Heterogeneous DDP is slower than the GPU alone. Synchronous DDP runs at the pace "
               "of the slowest worker (here a CPU, about 50x slower).")


def baseline_rank(r: RunInfo) -> tuple:
    """Order of candidates for the baseline: a single-GPU fp32 simple-trace run (the natural
    1.00x reference) first; ties broken by recency. The best one is the ``max``."""
    return (r.mode == "single", precision_of(r) == "fp32", r.trace_mode != "deep", r.sort_key)


def speedup_notes(r: RunInfo, base: RunInfo, speedup: float) -> list[str]:
    """What to keep in mind when reading the speedup of ``r`` against ``base``."""
    notes = []
    other_machine = r.env != base.env
    if other_machine:
        notes.append(f"different machine ({r.env} vs {base.env}), not comparable")
    if r.model != base.model:
        notes.append("different model, not directly comparable")
    if precision_of(r) != precision_of(base):
        notes.append(f"precision {precision_of(r)} vs {precision_of(base)} "
                     "(Tensor cores about 3 to 4x)")
    if r.mode == "ddp":
        # % of ideal only makes sense vs a same-precision baseline on the same machine: otherwise
        # the Tensor-core effect or the other GPUs pollute the DDP efficiency.
        if precision_of(r) == precision_of(base) and not other_machine:
            notes.append(f"{speedup / 2 * 100:.0f}% of ideal 2x")
    elif r.mode == "ddp_hetero":
        notes.append("synchronous + imbalanced hardware")
    elif r.mode == "model_parallel":
        notes.append("naive pipeline, about 1x expected")
    elif r.mode == "pipeline":
        notes.append("GPipe micro-batches, between 1x and 2x")
    if r.trace_mode == "deep" and base.trace_mode != "deep":
        notes.append("deep trace, about 20% overhead")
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
