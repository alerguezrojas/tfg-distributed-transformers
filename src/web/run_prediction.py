"""What the predictor needs to know about a real run (pure: no Streamlit, no torch).

The rules the Predictor page uses to set a run next to its estimate: which run is left out (a
linear probe), the per-GPU batch and split sizes it recorded, and which benchmark report goes
with it. They read the run's ``Configuración:`` line as a dict (``run_manifest.read_config_line``)
so the Streamlit tab and the web v2 API share them.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

#: The empirical F1 prior (``performance_model.expected_best_f1``) is anchored to BigEarthNet.
PRIOR_DATASET = "bigearthnet"


def _first_int(value: Any) -> int | None:
    m = re.search(r"\d+", str(value)) if value is not None else None
    return int(m.group()) if m else None


def is_linear_probe(config: Mapping[str, str]) -> bool:
    """A frozen-backbone run (``freeze_backbone=true`` in its config line): its cost is not the
    full fine-tuning the analytic predictor models, so it is left out of the comparison."""
    return str(config.get("freeze_backbone", "")).lower() == "true"


def run_batch(config: Mapping[str, str]) -> int | None:
    """Per-GPU batch the run used (from its config line), to match the benchmark row of the SAME
    batch (the benchmark is single-GPU, at that per-GPU batch)."""
    return _first_int(config.get("batch", ""))


def run_sizes(config: Mapping[str, str], meta: Mapping | None) -> tuple[int | None, int | None]:
    """``(n_train, n_val)`` of the run: from its config line, else the benchmark meta.

    ``(None, None)`` when the size is genuinely unknown (no config line and a benchmark with no
    ``#sizes``): it is NOT guessed, because a wrong size makes the estimate wildly off. ``n_val``
    falls back to about 0.51 x ``n_train`` (the BigEarthNet ratio)."""
    n_train = _first_int(config.get("train")) or (_first_int(meta.get("n_train")) if meta else None)
    n_val = _first_int(config.get("val")) or (_first_int(meta.get("n_val")) if meta else None)
    if n_train is None:
        return None, None
    return n_train, (n_val or round(n_train * 0.51))


def select_benchmark(parsed: Sequence[tuple], env: str, model: str, batch: int | None):
    """The best benchmark report for a run from ``parsed`` (a list of ``(env, model, meta,
    table)``). The same model is required; among those, prefer one with the run's batch size,
    then the same environment, then one that records its dataset size (``#sizes``). Returns
    ``(meta, table)`` or ``(None, None)``."""
    cands = [(e, mo, m, df) for (e, mo, m, df) in parsed if mo == model
             and df is not None and "batch_size" in getattr(df, "columns", [])]
    if not cands:
        return None, None

    def _score(item):
        e, _mo, m, df = item
        has_batch = bool(batch) and (df["batch_size"] == batch).any()
        return (has_batch, e == env, m.get("n_train") is not None)

    _e, _mo, m, df = max(cands, key=_score)
    return m, df


def benchmark_gpu(meta: Mapping | None) -> tuple[str, str] | None:
    """``(GPU name, where it comes from)`` of the benchmark report of the same model: the fallback
    when the run's manifest does not name its device. The environment is never used to guess."""
    if meta and meta.get("hardware_name"):
        return str(meta["hardware_name"]), "benchmark report of the same model"
    return None


def machine_gpu(parsed: Sequence[tuple], env: str, model: str) -> tuple[str, str] | None:
    """Like ``benchmark_gpu``, from the reports of ``model`` written on the run's own environment,
    and only if they all name the same GPU: a report of another machine says nothing about it."""
    names = {str(m["hardware_name"]) for e, mo, m, _df in parsed
             if e == env and mo == model and m.get("hardware_name")}
    return (names.pop(), "benchmark report of the same model") if len(names) == 1 else None


def real_energy_per_epoch(frame) -> float | None:
    """Mean measured energy per epoch (Wh) from an epoch table: train (J to Wh) plus eval (Wh);
    None when the run measured neither."""
    total, have = 0.0, False
    if "energy_train_j" in frame.columns and frame["energy_train_j"].notna().any():
        total += float(frame["energy_train_j"].mean()) / 3600.0
        have = True
    if "energy_eval_wh" in frame.columns and frame["energy_eval_wh"].notna().any():
        total += float(frame["energy_eval_wh"].mean())
        have = True
    return total if have else None
