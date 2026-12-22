"""A finished run against what was expected of it: the predictor's answer and a benchmark of the
same setup, next to what the run measured (pure: no Streamlit, no torch, no files but one table).

The three sources are independent: the prediction is a formula fed with the run's own setup, the
benchmark is a few steps timed on the same GPU model, and the run is the whole training. They are
only set side by side when they talk about the same thing, so ``match_benchmark`` asks for the same
network, GPU, input size, memory options, batch and precision, and says which of them is missing when there is no
such report instead of taking the closest one.
"""
from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.i18n import tr
from src.performance_model import eval_power_fraction_for, gpu_spec
from src.web.run_estimate import RunEstimate, RunEstimateInputs

#: Input size of the reports written before they recorded it, by model and MFLOPs per image: the
#: size whose operation count is the recorded one (``ModelAnalyzer`` at 224, 256, 384, 448 and 512
#: px, 22/12/2026; every report matched exactly one).
_SIZES_FILE = Path(__file__).with_name("benchmark_sizes.json")

_MB, _GB = 2 ** 20, 1e9
_SPEEDUP_DECIMALS = 2


@lru_cache(maxsize=1)
def _known_sizes() -> dict[str, dict[str, int]]:
    return json.loads(_SIZES_FILE.read_text(encoding="utf-8"))


def report_img_size(meta: Mapping) -> int | None:
    """Side of the images the report measured with: recorded, else from its operation count."""
    if meta.get("img_size"):
        return int(meta["img_size"])
    return _known_sizes().get(str(meta.get("model_name")), {}).get(str(meta.get("flops_mflops")))


def architecture(model: str) -> str:
    """The network without the tag of its pretrained weights: they do not change its cost."""
    return model.split(".", 1)[0]


def _float(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ── The benchmark of a run ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Measured:
    """What a benchmark says about one run: one GPU at the run's batch and precision, spread over
    its GPUs with the report's scaling when it trains on several."""
    report: str
    train_s: float | None
    eval_s: float | None
    img_s: float | None              # one GPU, training
    energy_wh: float | None
    vram_gb: float | None
    notes: tuple[str, ...] = ()

    @property
    def epoch_s(self) -> float | None:
        if self.train_s is None or self.eval_s is None:
            return None
        return self.train_s + self.eval_s


def _same_gpu(meta: Mapping, gpu: str) -> bool:
    mine, theirs = gpu_spec(gpu), gpu_spec(str(meta.get("hardware_name", "")))
    return mine is not None and theirs is not None and mine.name == theirs.name


def _row_of(table, batch: int) -> Mapping | None:
    """The row of that batch that fitted in memory, the one without tracing first."""
    if table is None or "batch_size" not in getattr(table, "columns", []):
        return None
    rows = [r for r in table.to_dict("records")
            if _float(r.get("batch_size")) is not None and int(r["batch_size"]) == batch
            and str(r.get("oom", "no")) != "yes"]
    rank = {"off": 0, "simple": 1}
    return min(rows, key=lambda r: rank.get(str(r.get("trace_mode")), 2), default=None)


def _precision_factor(meta: Mapping, precision: str) -> float | None:
    """How much faster the run's precision is than the report's main table: 1 when it is the same,
    the measured speedup when the report compared both, None when it says nothing about it."""
    if str(meta.get("precision") or "fp32") == precision:
        return 1.0
    cmp = meta.get("precision_cmp") or {}
    if str(meta.get("precision") or "fp32") == "fp32" and str(cmp.get("tc_precision")) == precision:
        return _float(cmp.get("speedup"))
    return None


def _ddp_speedup(meta: Mapping, n_gpus: int) -> float | None:
    for s in meta.get("ddp_scenarios") or []:
        if _float(s.get("n_gpus")) is not None and int(float(s["n_gpus"])) == n_gpus:
            return _float(s.get("speedup"))
    return None


def _memory_options(meta: Mapping) -> tuple[bool, int]:
    """``(gradient checkpointing, accumulation steps)`` of a report; those of before 22/12/2026 do
    not say, and were made with the default configs: none."""
    return bool(meta.get("grad_checkpointing")), int(meta.get("grad_accum_steps") or 1)


def _options_text(inp: RunEstimateInputs) -> str:
    return tr("gradient checkpointing {c} and {k} accumulation step(s)",
              "gradient checkpointing {c} y {k} paso(s) de acumulación",
              c=tr("on", "activado") if inp.grad_checkpointing else tr("off", "desactivado"), k=inp.grad_accum_steps)


def _stamp(meta: Mapping) -> tuple:
    """Sort key: the date of a report (``benchmark_DDMMYYYY_HHMMSS``), the latest last."""
    parts = str(meta.get("report_id", "")).split("_")
    if len(parts) != 3 or len(parts[1]) != 8:
        return ("", "")
    day = parts[1]
    return day[4:] + day[2:4] + day[:2], parts[2]


def match_benchmark(reports: Sequence[tuple], inp: RunEstimateInputs) -> tuple[Measured | None, str]:
    """``(what the benchmark says, "")`` for the run's setup, or ``(None, why there is none)``.

    ``reports`` are ``(env, model, meta, table)``. Among the reports of the same setup the latest
    wins, one measured in the run's own precision before one converted from fp32."""
    if inp.strategy not in ("single", "ddp"):
        return None, tr("A benchmark measures one GPU, so it says nothing about {s}.",
                        "Un benchmark mide una GPU, así que no dice nada de {s}.", s=inp.strategy)
    if not (inp.gpu and inp.batch_per_gpu and inp.n_train):
        return None, tr("The run did not record its GPU, batch or dataset size.",
                        "El run no registró su GPU, su batch o el tamaño del dataset.")
    left = [(m, t) for _env, model, m, t in reports if architecture(model) == architecture(inp.model)]
    if not left:
        return None, tr("Nobody has measured this network yet.", "Esta red todavía no se ha medido.")
    steps = (
        (lambda m, t: _same_gpu(m, inp.gpu),
         tr("This network has been measured, but not on a {g}.",
            "Esta red se ha medido, pero no en una {g}.", g=inp.gpu)),
        (lambda m, t: report_img_size(m) == inp.img_size,
         tr("It has been measured on this GPU, but not with images of {s} px.",
            "Se ha medido en esta GPU, pero no con imágenes de {s} px.", s=inp.img_size)),
        (lambda m, t: _memory_options(m) == (inp.grad_checkpointing, inp.grad_accum_steps),
         tr("It has been measured on this GPU, but not with {o}.",
            "Se ha medido en esta GPU, pero no con {o}.", o=_options_text(inp))),
        (lambda m, t: _precision_factor(m, inp.precision) is not None,
         tr("It has been measured on this GPU, but not in {p}.",
            "Se ha medido en esta GPU, pero no en {p}.", p=inp.precision)),
        (lambda m, t: _row_of(t, inp.batch_per_gpu) is not None,
         tr("It has been measured on this GPU, but not with a batch of {b}.",
            "Se ha medido en esta GPU, pero no con un batch de {b}.", b=inp.batch_per_gpu)),
        (lambda m, t: inp.strategy == "single" or _ddp_speedup(m, inp.n_gpus or 1) is not None,
         tr("No report says how it scales to {n} GPUs.",
            "Ningún informe dice cómo escala a {n} GPU.", n=inp.n_gpus)),
    )
    for keeps, why in steps:
        left = [(m, t) for m, t in left if keeps(m, t)]
        if not left:
            return None, why
    meta, table = max(left, key=lambda c: (str(c[0].get("precision") or "fp32") == inp.precision,
                                           _stamp(c[0])))
    return _measured(meta, _row_of(table, inp.batch_per_gpu), inp), ""


def _measured(meta: Mapping, row: Mapping, inp: RunEstimateInputs) -> Measured:
    notes = []
    faster = _precision_factor(meta, inp.precision) or 1.0
    if str(meta.get("precision") or "fp32") != inp.precision:
        notes.append(tr("Measured in fp32 and converted to {p} with the speedup of the same report (x{f}).",
                        "Medido en fp32 y pasado a {p} con la aceleración del mismo informe (x{f}).",
                        p=inp.precision, f=round(faster, _SPEEDUP_DECIMALS)))
    spread = 1.0
    if inp.strategy == "ddp":
        spread = _ddp_speedup(meta, inp.n_gpus or 1) or 1.0
        notes.append(tr("Measured on one GPU and spread over {n} with the scaling the report expects (x{f}).",
                        "Medido en una GPU y repartido entre {n} con el escalado que prevé el informe (x{f}).",
                        n=inp.n_gpus, f=round(spread, _SPEEDUP_DECIMALS)))
    ips = _float(row.get("imgs_per_s_train")) or _float(row.get("imgs_per_s"))
    ips_eval = _float(row.get("imgs_per_s_eval"))
    ips = ips * faster if ips else None
    ips_eval = ips_eval * faster if ips_eval else None
    one_train = inp.n_train / ips if ips else None
    one_eval = inp.n_val / ips_eval if ips_eval and inp.n_val else None
    power = _float(row.get("avg_power_w"))
    energy = None
    if power and one_train is not None and one_eval is not None:
        # The same work in total whatever the number of GPUs: the energy is not divided. With several it
        # is a lower bound (they also draw power while they wait for each other): 10, 28 and 14 % under
        # in the three runs that can tell, 22/12/2026; too few to fit how much.
        energy = power * (one_train + eval_power_fraction_for(inp.gpu) * one_eval) / 3600.0
    vram = _float(row.get("peak_vram_gb"))
    if str(meta.get("precision") or "fp32") != inp.precision:
        # The memory of the other precision is only known at the batch both were compared with.
        cmp = meta.get("precision_cmp") or {}
        batch = _float(cmp.get("batch_size"))
        same_batch = batch is not None and int(batch) == inp.batch_per_gpu
        vram = _float(cmp.get("tc_vram_gb")) if same_batch else None
    return Measured(report=str(meta.get("report_id", "")),
                    train_s=one_train / spread if one_train is not None else None,
                    eval_s=one_eval / spread if one_eval is not None else None,
                    img_s=ips, energy_wh=energy, vram_gb=vram, notes=tuple(notes))


# ── What the run measured ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RunMeasures:
    """Typical epoch of a run (medians without the first epoch, which pays the warm-up)."""
    epoch_s: float | None = None
    train_s: float | None = None
    eval_s: float | None = None
    img_s: float | None = None       # one process, as its step timer measured it
    vram_gb: float | None = None     # peak of the GPU that used most, decimal GB
    energy_wh: float | None = None
    f1: float | None = None


#: Until this day the power sampler read one GPU, so a run on several recorded a part of its energy
#: (docs/historial_tfg.md, "Fix de energía multi-GPU"): that figure is not comparable with anything.
_ENERGY_OF_ALL_GPUS_SINCE = "20260624"


def counts_every_gpu(run_id: str, n_gpus: int | None) -> bool:
    """Whether the energy a run recorded is that of all its GPUs."""
    day = run_id.split("_")[0]
    if (n_gpus or 1) <= 1 or len(day) != 8 or not day.isdigit():
        return True
    iso = day if day.startswith("20") and day[4:6] <= "12" else day[4:] + day[2:4] + day[:2]
    return iso >= _ENERGY_OF_ALL_GPUS_SINCE


def typical(values: Sequence[Any]) -> float | None:
    """Median without the first value; with a single one, that one. None without any."""
    vals = [_float(v) for v in values]
    rest = [v for v in vals[1:] if v is not None and v > 0]
    if rest:
        return statistics.median(rest)
    first = vals[0] if vals else None
    return first if first is not None and first > 0 else None


def run_measures(frame, epoch_ends: Sequence[Mapping], energy_wh: float | None) -> RunMeasures:
    """The typical epoch of a run from its epoch table and, for what it lacks, its events."""
    def column(name: str) -> list:
        return frame[name].tolist() if name in getattr(frame, "columns", []) else []

    train = [ev.get("train") or {} for ev in epoch_ends]
    epoch_s = typical(column("epoch_time")) or typical([ev.get("epoch_time_s") for ev in epoch_ends])
    train_s = typical(column("time_train_s")) or typical([m.get("time") for m in train])
    eval_s = typical(column("time_eval_s"))
    if eval_s is None and epoch_s and train_s and epoch_s > train_s:
        eval_s = epoch_s - train_s
    peak = [v for v in (_float(m.get("gpu_peak_alloc_mb")) for m in train) if v]
    f1 = [v for v in (_float(x) for x in column("val_f1")) if v is not None]
    return RunMeasures(
        epoch_s=epoch_s, train_s=train_s, eval_s=eval_s,
        img_s=typical([m.get("samples_per_s") for m in train]),
        vram_gb=max(peak) * _MB / _GB if peak else None, energy_wh=energy_wh,
        f1=max(f1) if f1 else None)


# ── Side by side ───────────────────────────────────────────────────────────────────────────

def error_pct(expected: float | None, measured: float | None) -> float | None:
    """Signed (expected - measured) / measured, in percent; None without both."""
    if expected is None or not measured:
        return None
    return (expected - measured) / measured * 100.0


@dataclass(frozen=True)
class CheckRow:
    key: str                         # epoch | train | eval | img_s | vram | energy | f1
    predicted: float | None
    benchmark: float | None
    measured: float | None

    @property
    def predicted_error(self) -> float | None:
        return error_pct(self.predicted, self.measured)

    @property
    def benchmark_error(self) -> float | None:
        return error_pct(self.benchmark, self.measured)


def check_rows(est: RunEstimate, bench: Measured | None, run: RunMeasures,
               expected_f1: float | None = None) -> list[CheckRow]:
    """One row per quantity the run measured and at least one of the other two talks about."""
    ok = est.predicted_s is not None
    rows = [
        CheckRow("epoch", est.predicted_s, bench and bench.epoch_s, run.epoch_s),
        CheckRow("train", est.train_s, bench and bench.train_s, run.train_s),
        CheckRow("eval", est.eval_s, bench and bench.eval_s, run.eval_s),
        CheckRow("img_s", est.process_rate, bench and bench.img_s, run.img_s),
        CheckRow("vram", est.vram_gb, bench and bench.vram_gb, run.vram_gb),
        CheckRow("energy", est.energy_wh if ok else None, bench and bench.energy_wh, run.energy_wh),
        CheckRow("f1", expected_f1, None, run.f1 if expected_f1 is not None else None),
    ]
    return [r for r in rows if r.measured is not None
            and (r.predicted is not None or r.benchmark is not None)]
