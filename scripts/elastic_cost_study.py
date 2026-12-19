"""Coste medido frente a predicho de un ViT con el FFN anidado (MatViT), por ancho de FFN.

Para tiny/small/base y los cuatro anchos del FFN (dff/8, dff/4, dff/2, dff) mide, con lotes
sintéticos, el paso de entrenamiento (ms por paso e img/s: calentamiento, ``cuda.synchronize`` y
mediana de varios bloques de pasos), el pico de VRAM y la potencia media (NVML, si está) de:

* ``independent``: cada red pequeña real (``matvit_*.ffnNN`` y el ``vit_*`` completo);
* ``elastic_fixed``: el modelo elástico con el ancho fijado (separa el coste del recorte del FFN);
* ``elastic_sampled``: el modelo elástico con un ancho distinto por paso. En cada bloque de pasos
  sale exactamente la misma cantidad de cada ancho (barajados con semilla y fijados con
  ``set_width``): así lo medido y la media de tiempos predicha comparan lo mismo.

Cada caso se repite (``--repeats``), recorriendo la lista en orden inverso en las repeticiones
impares, para no confundir la deriva térmica con el coste del recorte; el calentamiento y la medida
duran como mínimo ``--min-warmup-s`` y ``--min-measure-s`` segundos. Escribe un CSV con lo medido junto a lo predicho por ``src/performance_model.py`` (params, GFLOPs,
GB guardados, img/s, VRAM) y el error en %. Las predicciones del elástico son una HIPÓTESIS aún
por contrastar (``docs/performance_model.md`` §10): tiempo medio ``Σ p_i·t_i`` con los ``t_i`` de
los submodelos y VRAM del modelo completo (pesos completos, activaciones del ancho). Un OOM no
tumba el estudio: la fila queda como ``oom``. El CSV se escribe fila a fila y se **añade** a uno
existente (misma cabecera) salvo con ``--overwrite``.

    # 3060 Ti (8 GB): tiny y small a lote 32 con AMP; base con lote pequeño, en otra tanda
    python scripts/elastic_cost_study.py --models tiny small --batches 32 --precision amp
    python scripts/elastic_cost_study.py --models base --batches 16 --precision amp
    # V100 (VERODE): bajo srun, con el entorno de cluster/README.md
    python scripts/elastic_cost_study.py --models tiny small base --batches 32 64 --precision amp
    # Prueba sin GPU
    python scripts/elastic_cost_study.py --device cpu --models tiny --batches 2 --img-size 64 \\
        --steps 4 --blocks 1 --warmup 1 --min-warmup-s 0 --min-measure-s 0 --repeats 1 \\
        --out /tmp/elastico.csv
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import random
import statistics
import sys
import threading
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from src import precision as precision_mod  # noqa: E402
from src.model_profile import resolve_model_spec  # noqa: E402
from src.models.elastic import FFN_WIDTHS, SIZES, match_width, submodel_name  # noqa: E402
from src.models.vit import TimmClassifier  # noqa: E402
from src.performance_model import (estimate_vram_gb, gpu_spec, inactive_weights_step_s,  # noqa: E402
                                   train_throughput)

DATA = REPO / "docs" / "research" / "datos"
KINDS = ("independent", "elastic_fixed", "elastic_sampled")
POWER_PERIOD_S = 0.05
FIELDS = ["gpu", "device", "torch", "timm", "size", "kind", "model", "width", "batch", "img_size",
          "precision", "rep", "order", "steps", "blocks", "warmup_s", "measure_s", "status",
          "params_m", "active_params_m", "gflops", "saved_gb",
          "step_ms", "ips", "vram_gb", "power_w", "mix", "pred_step_ms", "pred_ips",
          "pred_vram_gb", "pred_ips_mix", "err_ips_pct", "err_vram_pct", "err_ips_mix_pct",
          "gpu_calibrated", "note"]


def gpu_slug(gpu: str) -> str:
    """Etiqueta de fichero de una GPU: ``NVIDIA GeForce RTX 3060 Ti`` -> ``3060ti``."""
    name = gpu.lower()
    for prefix in ("nvidia ", "geforce ", "tesla ", "rtx "):
        name = name.removeprefix(prefix)
    return "".join(ch for ch in name if ch.isalnum())


def error_pct(predicted: float, measured: float) -> float:
    """(predicho − medido) / medido en %; NaN si falta alguno."""
    if not (math.isfinite(predicted) and math.isfinite(measured)) or measured <= 0:
        return math.nan
    return 100.0 * (predicted - measured) / measured


def model_name(size: str, width: float) -> str:
    """El ``vit_*`` completo o el submodelo ``matvit_*.ffnNN`` de esa anchura."""
    return SIZES[size] if match_width(width) >= FFN_WIDTHS[-1] else submodel_name(f"matvit_{size}_patch16_224",
                                                                         width)


# ── Medida ───────────────────────────────────────────────────────────────────────

class PowerSampler:
    """Media de la potencia (W) que da NVML mientras corre el bloque ``with``; ``None`` sin NVML o
    en CPU. Hilo aparte: no añade llamadas al bucle medido."""

    def __init__(self, device: torch.device):
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle = self._open(device) if device.type == "cuda" else None

    @staticmethod
    def _open(device: torch.device):
        try:
            import pynvml
            pynvml.nvmlInit()
            index = device.index if device.index is not None else torch.cuda.current_device()
            try:
                uuid = torch.cuda.get_device_properties(index).uuid
                return pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
            except Exception:  # noqa: BLE001 — torch sin ``uuid``: por índice
                return pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception:  # noqa: BLE001 — sin pynvml, sin driver o sin permiso
            return None

    def _run(self) -> None:
        import pynvml
        while not self._stop.wait(POWER_PERIOD_S):
            try:
                self.samples.append(pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0)
            except Exception:  # noqa: BLE001
                return

    def __enter__(self):
        if self._handle is not None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()

    @property
    def mean_w(self) -> float | None:
        return statistics.fmean(self.samples) if self.samples else None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def width_schedule(steps: int, block: int, seed: int = 0) -> list[float]:
    """Anchos de un bloque de ``steps`` pasos: ``steps / 4`` de cada uno, barajados con una semilla
    por bloque (``steps`` debe ser múltiplo del número de anchos)."""
    if steps % len(FFN_WIDTHS):
        raise ValueError(f"--steps ({steps}) debe ser múltiplo de {len(FFN_WIDTHS)} anchos")
    widths = [w for w in FFN_WIDTHS for _ in range(steps // len(FFN_WIDTHS))]
    random.Random(seed * 1_000_003 + block).shuffle(widths)
    return widths


def measure(model: nn.Module, batch: int, img_size: int, precision: str, device: torch.device,
            num_classes: int, steps: int, blocks: int, warmup: int, min_warmup_s: float = 0.0,
            min_measure_s: float = 0.0, scheduled: bool = False) -> dict:
    """Paso de entrenamiento real (AdamW, pérdida BCE, ``GradScaler`` si la precisión lo pide)
    sobre un lote sintético fijo. Calentamiento de ``warmup`` pasos como mínimo y ``min_warmup_s``
    segundos; después, mediana de bloques de ``steps`` pasos: ``blocks`` como mínimo y los que
    hagan falta para sumar ``min_measure_s`` segundos. Con ``scheduled`` (modelo elástico) cada
    paso fija el ancho que toca de :func:`width_schedule`; si no, el modelo hace lo suyo. Devuelve
    también los anchos usados (``widths``) y las duraciones reales."""
    precision = precision if device.type == "cuda" else "fp32"
    precision_mod.apply_backend_flags(precision)
    dtype = precision_mod.autocast_dtype(precision)
    use_amp = dtype is not None and device.type == "cuda"
    scaler_on = precision_mod.needs_scaler(precision) and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_on)
    except (AttributeError, TypeError):        # torch antiguo
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_on)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(batch, 3, img_size, img_size, device=device)
    y = torch.randint(0, 2, (batch, num_classes), device=device).float()
    backbone = getattr(model, "backbone", None)
    widths: list[float] = []

    def step(width: float | None = None) -> None:
        if width is not None:
            backbone.set_width(width)
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=dtype):
                loss = criterion(model(x), y)
        else:
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if getattr(backbone, "elastic", False):
            widths.append(backbone.last_width)

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    done = 0
    while done < warmup or time.perf_counter() - t_start < min_warmup_s:
        step(FFN_WIDTHS[done % len(FFN_WIDTHS)] if scheduled else None)   # todas las formas
        done += 1
        if done % 5 == 0:
            _sync(device)
    _sync(device)
    warmup_s = time.perf_counter() - t_start
    widths.clear()
    per_step_ms: list[float] = []
    t_measure = 0.0
    with PowerSampler(device) as power:
        while len(per_step_ms) < blocks or t_measure < min_measure_s:
            plan = width_schedule(steps, len(per_step_ms)) if scheduled else [None] * steps
            _sync(device)
            t0 = time.perf_counter()
            for w in plan:
                step(w)
            _sync(device)
            dt = time.perf_counter() - t0
            t_measure += dt
            per_step_ms.append(1e3 * dt / steps)
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else math.nan
    step_ms = statistics.median(per_step_ms)
    return {"step_ms": step_ms, "ips": 1e3 * batch / step_ms, "vram_gb": peak,
            "power_w": power.mean_w, "widths": list(widths), "blocks": len(per_step_ms),
            "warmup_s": warmup_s, "measure_s": t_measure}


def release(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ── Predicción ───────────────────────────────────────────────────────────────────

class Predictor:
    """Lo que dice ``src/performance_model.py`` de cada ancho: img/s por paso (tres términos con
    AMP), VRAM, y el elástico como hipótesis (media de tiempos de los anchos; VRAM con los pesos
    del completo y las activaciones del ancho que corre)."""

    def __init__(self, gpu_name: str, size: str, batch: int, precision: str, num_classes: int,
                 img_size: int):
        self.gpu = gpu_spec(gpu_name)
        self.batch, self.precision = batch, precision
        self.specs = {w: resolve_model_spec(model_name(size, w), 3, num_classes, img_size)
                      for w in FFN_WIDTHS}
        self._ips: dict[float, float] = {}
        self._calibrated: dict[float, bool] = {}
        if self.gpu is not None:
            for w, spec in self.specs.items():
                if spec is not None:
                    ips, _, calibrated = train_throughput(spec, self.gpu, precision, batch)
                    self._ips[w], self._calibrated[w] = ips, calibrated

    def calibrated(self, width: float | None = None) -> bool:
        """Si la GPU tiene ajuste propio para ese ancho (``None``: para todos, el elástico)."""
        keys = list(FFN_WIDTHS) if width is None else [match_width(width)]
        return bool(self._calibrated) and all(self._calibrated.get(k, False) for k in keys)

    def features(self, kind: str, width: float | None) -> tuple[float, float, float, float]:
        """``(params_m, active_params_m, GFLOPs, GB guardados)``. ``params_m`` son los del modelo
        medido (el completo en el elástico); lo demás, los del ancho que corre (la media de los
        anchos en ``elastic_sampled``)."""
        full = self.specs[1.0]
        widths = list(FFN_WIDTHS) if width is None else [match_width(width)]
        specs = [self.specs[w] for w in widths]
        if full is None or any(s is None for s in specs):
            return (math.nan,) * 4
        mean = statistics.fmean
        own = full.params_m if kind != "independent" else specs[0].params_m
        return (own, mean(s.params_m for s in specs), mean(s.gflops_fwd for s in specs),
                mean(s.saved_gb_per_img or math.nan for s in specs))

    def ips(self, width: float, elastic: bool = False) -> float:
        """img/s de la red de ``width``; con ``elastic``, la del elástico con ese ancho activo: el
        mismo paso más lo que cuestan los pesos que no usa (:func:`inactive_weights_step_s`)."""
        ips = self._ips.get(match_width(width), math.nan)
        full, spec = self.specs[1.0], self.specs[match_width(width)]
        if not elastic or math.isnan(ips) or full is None or spec is None or self.gpu is None:
            return ips
        extra = inactive_weights_step_s(full, spec, self.gpu)
        return ips if extra is None else self.batch / (self.batch / ips + extra)

    def vram(self, width: float, elastic: bool = False) -> float:
        """VRAM del modelo de ``width``; con ``elastic``, la de entrenar el completo con ese ancho
        activo (pesos, gradientes y Adam de la red entera; activaciones del ancho)."""
        spec = self.specs[match_width(width)]
        if spec is None:
            return math.nan
        if elastic and self.specs[1.0] is not None:
            spec = replace(self.specs[1.0], saved_gb_per_img=spec.saved_gb_per_img,
                           saved_amp_gb_per_img=spec.saved_amp_gb_per_img)
        return estimate_vram_gb(spec, self.batch, self.precision)

    def joint_ips(self, widths: dict[float, float]) -> float:
        """Paso medio ``Σ p_i·t_i`` con ``t_i = batch / ips_i`` del elástico con el ancho ``i``
        (pesos inactivos incluidos) y ``widths`` = {ancho: p_i}."""
        if any(math.isnan(self.ips(w, elastic=True)) for w in widths):
            return math.nan
        step_s = sum(p * self.batch / self.ips(w, elastic=True) for w, p in widths.items())
        return self.batch / step_s


def mix_of(widths: list[float]) -> dict[float, float]:
    count = Counter(widths)
    return {w: count[w] / len(widths) for w in sorted(count)}


def mix_text(mix: dict[float, float]) -> str:
    return "|".join(f"{w:g}:{p:.2f}" for w, p in mix.items())


# ── CSV ──────────────────────────────────────────────────────────────────────────

class CsvSink:
    """CSV al que se añade cada fila en cuanto termina (con ``flush``): una tanda interrumpida no
    pierde lo medido y otra tanda no lo pisa. Un fichero existente con otra cabecera se rechaza."""

    def __init__(self, path: Path, overwrite: bool = False):
        path.parent.mkdir(parents=True, exist_ok=True)
        append = path.exists() and path.stat().st_size > 0 and not overwrite
        if append:
            with path.open() as f:
                header = f.readline().strip().split(",")
            if header != FIELDS:
                raise ValueError(f"{path} existe con otra cabecera: use otro --out o --overwrite")
        self._file = path.open("a" if append else "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS, lineterminator="\n", restval="")
        if not append:
            self._writer.writeheader()
            self._file.flush()
        self.appended = append

    def write(self, row: dict) -> None:
        self._writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v)
                               for k, v in row.items()})
        self._file.flush()

    def close(self) -> None:
        self._file.close()


# ── Estudio ──────────────────────────────────────────────────────────────────────

def base_row(env: dict, case: tuple, name: str, args, rep: int, order: int) -> dict:
    size, batch, kind, width = case
    return {**env, "size": size, "kind": kind, "model": name,
            "width": width if isinstance(width, str) else f"{width:g}", "batch": batch,
            "img_size": args.img_size, "rep": rep, "order": order, "steps": args.steps}


def fill(row: dict, result: dict | None, pred: Predictor, kind: str, width: float | None,
         pred_ips: float, pred_vram: float, status: str = "ok", note: str = "") -> dict:
    """Completa la fila con lo medido (si lo hay), lo predicho y los errores."""
    (row["params_m"], row["active_params_m"], row["gflops"],
     row["saved_gb"]) = pred.features(kind, width)
    row["gpu_calibrated"] = pred.calibrated(width)
    row["pred_ips"], row["pred_vram_gb"] = pred_ips, pred_vram
    row["pred_step_ms"] = 1e3 * pred.batch / pred_ips if pred_ips > 0 else math.nan
    row["status"], row["note"] = status, note
    if result is not None:
        row.update({k: result[k] for k in ("step_ms", "ips", "vram_gb", "power_w", "blocks",
                                           "warmup_s", "measure_s")})
        row["err_ips_pct"] = error_pct(pred_ips, result["ips"])
        row["err_vram_pct"] = error_pct(pred_vram, result["vram_gb"])
    return row


def run_case(model_factory, row: dict, args, device: torch.device, pred: Predictor, kind: str,
             width: float | None, pred_ips: float, pred_vram: float, fixed_width=None,
             scheduled: bool = False) -> dict:
    """Mide un modelo; un OOM deja la fila como ``oom`` y el estudio sigue."""
    model = result = None
    try:
        model = model_factory().to(device)
        if fixed_width is not None:
            model.backbone.set_width(fixed_width)
        result = measure(model, row["batch"], args.img_size, row["precision"], device,
                         args.num_classes, args.steps, args.blocks, args.warmup,
                         args.min_warmup_s, args.min_measure_s, scheduled)
    except Exception as exc:  # noqa: BLE001 — solo se traga el OOM
        if not is_oom(exc):
            raise
    if result is None:          # fuera del ``except``: así el traceback ya no retiene la memoria
        del model
        release(device)
        return fill(row, None, pred, kind, width, pred_ips, pred_vram, status="oom",
                    note="sin memoria en la GPU")
    row = fill(row, result, pred, kind, width, pred_ips, pred_vram)
    mix = mix_of(result["widths"]) if result["widths"] else {}
    if mix:
        row["mix"] = mix_text(mix)
        row["pred_ips_mix"] = pred.joint_ips(mix)
        row["err_ips_mix_pct"] = error_pct(row["pred_ips_mix"], result["ips"])
    del model
    release(device)
    return row


def build_cases(args) -> list[tuple]:
    """``(tamaño, lote, tipo, ancho)`` de una pasada: ``'sampled'`` en el elástico con reparto."""
    cases = []
    for size in args.models:
        for batch in args.batches:
            if "independent" in args.kinds:
                cases += [(size, batch, "independent", w) for w in FFN_WIDTHS]
            if "elastic_fixed" in args.kinds:
                cases += [(size, batch, "elastic_fixed", w) for w in FFN_WIDTHS]
            if "elastic_sampled" in args.kinds:
                cases.append((size, batch, "elastic_sampled", "sampled"))
    return cases


def run_one(case: tuple, env: dict, args, device: torch.device, pred: Predictor, rep: int,
            order: int) -> dict:
    size, _, kind, width = case

    def new_model(n: str) -> TimmClassifier:
        return TimmClassifier(n, num_classes=args.num_classes, pretrained=False,
                              img_size=args.img_size)
    elastic = f"matvit_{size}_patch16_224"
    if kind == "independent":
        name = model_name(size, width)
        row = base_row(env, case, name, args, rep, order)
        return run_case(lambda: new_model(name), row, args, device, pred, kind, width,
                        pred.ips(width), pred.vram(width))
    row = base_row(env, case, elastic, args, rep, order)
    if kind == "elastic_fixed":
        return run_case(lambda: new_model(elastic), row, args, device, pred, kind, width,
                        pred.ips(width, elastic=True), pred.vram(width, elastic=True),
                        fixed_width=width)
    uniform = {w: 1 / len(FFN_WIDTHS) for w in FFN_WIDTHS}
    return run_case(lambda: new_model(elastic), row, args, device, pred, kind, None,
                    pred.joint_ips(uniform), pred.vram(1.0, elastic=True), scheduled=True)


def study(args, device: torch.device, env: dict, sink: CsvSink) -> list[dict]:
    """Todos los casos, ``args.repeats`` veces; las repeticiones impares en orden inverso."""
    cases = build_cases(args)
    predictors: dict[tuple, Predictor] = {}
    rows: list[dict] = []
    for rep in range(1, args.repeats + 1):
        for case in (cases if rep % 2 else cases[::-1]):
            size, batch = case[:2]
            pred = predictors.setdefault((size, batch), Predictor(
                env["gpu"], size, batch, env["precision"], args.num_classes, args.img_size))
            row = run_one(case, env, args, device, pred, rep, len(rows) + 1)
            rows.append(row)
            sink.write(row)
            report(row)
    return rows


def report(row: dict) -> None:
    def num(key: str, spec: str) -> str:
        v = row.get(key)
        return "-" if v is None or v == "" or (isinstance(v, float) and math.isnan(v)) else format(v, spec)
    print(f"  r{row['rep']} {row['size']:<5} b{row['batch']:<4} {row['kind']:<16} "
          f"w={row['width']:<7} {row['status']:<3} {num('step_ms', '.1f')} ms  "
          f"{num('ips', '.0f')} img/s (pred {num('pred_ips', '.0f')}, {num('err_ips_pct', '+.0f')} %)  "
          f"VRAM {num('vram_gb', '.2f')} GB (pred {num('pred_vram_gb', '.2f')}, "
          f"{num('err_vram_pct', '+.0f')} %)  {num('power_w', '.0f')} W", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=list(SIZES), default=list(SIZES),
                    help="tamaños del ViT (tiny, small, base)")
    ap.add_argument("--batches", nargs="+", type=int, default=[32], help="tamaños de lote")
    ap.add_argument("--img-size", type=int, default=224, help="resolución de entrada")
    ap.add_argument("--precision", choices=["fp32", "tf32", "amp", "bf16"], default="amp",
                    help="precisión del entrenamiento (en CPU siempre fp32)")
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS),
                    help="qué medir: redes independientes, elástico con ancho fijo, elástico "
                         "con el reparto exacto de anchos")
    ap.add_argument("--steps", type=int, default=20,
                    help="pasos por bloque de medida (múltiplo de 4 con elastic_sampled)")
    ap.add_argument("--blocks", type=int, default=5, help="bloques como mínimo; se da la mediana")
    ap.add_argument("--warmup", type=int, default=5, help="pasos de calentamiento como mínimo")
    ap.add_argument("--min-warmup-s", type=float, default=5.0,
                    help="duración mínima del calentamiento, en segundos")
    ap.add_argument("--min-measure-s", type=float, default=10.0,
                    help="duración mínima de la medida (se añaden bloques hasta sumarla)")
    ap.add_argument("--repeats", type=int, default=2,
                    help="pasadas por la lista de casos; las impares van en orden inverso")
    ap.add_argument("--num-classes", type=int, default=7)
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None,
                    help="por omisión, la GPU si hay")
    ap.add_argument("--out", type=Path, default=None,
                    help="CSV de salida (por omisión docs/research/datos/costes_elasticos_<gpu>.csv); "
                         "si existe, se añaden filas")
    ap.add_argument("--overwrite", action="store_true", help="sustituir el CSV en vez de añadir")
    args = ap.parse_args(argv)
    if min(args.steps, args.blocks, args.repeats, *args.batches) < 1 or args.warmup < 0 \
            or min(args.min_warmup_s, args.min_measure_s) < 0:
        ap.error("--steps, --blocks, --repeats y todos los --batches deben ser >= 1; "
                 "--warmup y las duraciones mínimas, >= 0")
    if "elastic_sampled" in args.kinds and args.steps % len(FFN_WIDTHS):
        ap.error(f"--steps ({args.steps}) debe ser múltiplo de {len(FFN_WIDTHS)} (los anchos) "
                 "para repartirlos por igual en cada bloque")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    want = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if want == "cuda" and not torch.cuda.is_available():
        print("--device cuda sin GPU disponible", file=sys.stderr)
        return 1
    device = torch.device(want)
    import timm
    gpu = torch.cuda.get_device_name(device) if want == "cuda" else "cpu"
    env = {"gpu": gpu, "device": want, "torch": torch.__version__, "timm": timm.__version__,
           "precision": args.precision if want == "cuda" else "fp32"}
    out = args.out or DATA / f"costes_elasticos_{gpu_slug(gpu)}.csv"
    try:
        sink = CsvSink(out, args.overwrite)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"{gpu} · torch {env['torch']} · timm {env['timm']} · {env['precision']} · "
          f"{args.steps} pasos × {args.blocks}+ bloques · {args.repeats} pasadas · "
          f"{'se añade a' if sink.appended else 'nuevo'} {out}")
    if gpu_spec(gpu) is None:
        print(f"[aviso] '{gpu}' no está en GPU_TABLE: se mide, pero sin predicción")
    try:
        rows = study(args, device, env, sink)
    finally:
        sink.close()
    print(f"\n{len(rows)} filas en {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
