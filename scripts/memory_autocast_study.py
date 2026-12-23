"""AMP memory from the bytes autograd saves UNDER AUTOCAST (docs/performance_model.md §3.1).

The AMP memory estimate was ``18·P + K · saved_fp32 · batch`` with ``K`` = 0.52 (0.64 for Swin):
one share of the fp32 saved bytes for every architecture. Fitted model by model, that share goes
from 0.50 (ResNet, EfficientNet) to 0.59 (ViT, DeiT, ConvNeXt) and 0.67 (Swin), because what
autocast keeps in 2 B depends on the operations (LayerNorm and softmax stay in fp32, BatchNorm
does not). Counting the saved bytes under CPU autocast (``saved_activation_gb(..., amp=True)``)
measures that share instead of assuming it. This study:

* ``measure`` (torch, CPU): adds ``saved_amp_gb_per_img`` to the calibration CSV
  (``memoria_bytes_guardados.csv``) and writes the validation CSV
  (``memoria_autocast_validacion.csv``): real training runs never used to calibrate (the peak of
  their ``events_*.jsonl``), the 1536 px V100 probe and the 2 × T4 Kaggle runs of single GPU, DDP
  and DDP with ZeRO-1;
* ``report`` (pure): fits ``K`` with the static term fixed at ``BYTES_PER_PARAM_GRAD_OPT``
  (16 B/param) on the AMP calibration points, checks it leaving out each family, and compares the
  predictor before (fp32 saved bytes, two K) and after on the calibration and validation points.

    python scripts/memory_autocast_study.py measure       # both CSVs (CPU, ~10 min)
    python scripts/memory_autocast_study.py validation    # only the validation CSV
    python scripts/memory_autocast_study.py report

maxvit has no autocast figure: its attention with a bias mask cannot run through the flash kernel
on CPU, and the default one keeps the N×N matrix the GPU kernel does not (counted anyway, it is
over-predicted by ~44 %), so ``saved_activation_gb(..., amp=True)`` refuses it and its AMP memory
keeps the fp32 count × 0.52.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import performance_model as pm  # noqa: E402
from src.log_storage import event_files, plain_name, read_event_text  # noqa: E402

DATA = ROOT / "docs" / "research" / "datos"
CALIBRATION = DATA / "memoria_bytes_guardados.csv"
VALIDATION = DATA / "memoria_autocast_validacion.csv"
PROBE = DATA / "sonda_memoria_1536_v100.csv"
KAGGLE = DATA / "estrategias_t4_kaggle.csv"
ELASTIC = ("costes_elasticos_3060ti.csv", "costes_elasticos_v100.csv")
AMP_COLUMN = "saved_amp_gb_per_img"
SUBMODEL = re.compile(r"\.ffn\d+$")      # matvit_*.ffn25: a network of its own, not a weights tag
MIB_TO_GB = 1024**2 / 1e9
GIB_TO_GB = 1024**3 / 1e9
BENCHMARK_CLASSES = 19      # the benchmark CSVs of the calibration train a 19-class head

# Real runs (AMP, single GPU; run_peak drops those with the monitor or --xray, whose hooks hold extra
# tensors, and those with gradient checkpointing). HistoEncoder prostate_s is
# an XCiT-S/16 and is measured as one (same blocks; its peaks equal those of the XCiT runs).
VALIDATION_RUNS: dict[str, str] = {
    "logs/*/medmnist_path/single/vit_small_patch16_224": "vit_small_patch16_224",
    "logs/*/medmnist_path/single/matvit_small_patch16_224": "matvit_small_patch16_224",
    "logs/*/medmnist_path/single/matvit_small_patch16_224.ffn50": "matvit_small_patch16_224.ffn50",
    "logs/*/medmnist_path/single/matvit_small_patch16_224.ffn25": "matvit_small_patch16_224.ffn25",
    "logs/*/medmnist_path/single/matvit_small_patch16_224.ffn12": "matvit_small_patch16_224.ffn12",
    "logs/*/panda/single/xcit_small_12_p16_224.fb_in1k": "xcit_small_12_p16_224.fb_in1k",
    "logs/*/panda/single/histoencoder_prostate_s": "xcit_small_12_p16_224.fb_in1k",
}
VALIDATION_FIELDS = ["gpu", "model", "arch", "strategy", "img_size", "batch", "optimizer_shards",
                     "peak_gb", "params_m", "saved_gb_per_img", AMP_COLUMN, "source"]
# The 2 × T4 Kaggle runs (DermaMNIST, 224 px, AMP) of the strategies the predictor models; batch is
# per GPU and ZeRO-1 splits Adam's state among them.
KAGGLE_STRATEGIES = {("single", "plain"), ("ddp", "plain"), ("ddp", "zero1")}
KAGGLE_CLASSES = 7
# The standalone networks of the elastic-cost study (synthetic batches, AdamW, AMP, peak of
# max_memory_allocated in GB): ViT-Ti/S/B and their MatViT FFN widths on the 3060 Ti and the V100.
ELASTIC_KIND = "independent"
ELASTIC_CLASSES = 7          # elastic_cost_study.py --num-classes (default, used in both campaigns)


# ── Pure part ─────────────────────────────────────────────────────────────────────────────────

def family(model: str) -> str:
    """Architecture without the weights tag; the FFN-width submodels keep their suffix."""
    return model if SUBMODEL.search(model) else model.split(".", 1)[0]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def amp_points(rows: list[dict]) -> list[dict]:
    """AMP calibration points with the autocast figure (maxvit has none)."""
    return [r for r in rows if r["precision"] == "amp" and r.get(AMP_COLUMN)]


def fit_k(points: list[dict], static_b: float = pm.BYTES_PER_PARAM_GRAD_OPT) -> float:
    """Least squares on the RELATIVE error of ``static_b·P + K · saved_amp · batch``."""
    num = den = 0.0
    for r in points:
        peak = float(r["peak_gb"])
        x = float(r[AMP_COLUMN]) * int(r["batch"])
        y = peak - static_b * float(r["params_m"]) / 1e3
        num += x * y / peak**2
        den += x * x / peak**2
    return num / den


def fit_free(points: list[dict], column: str = AMP_COLUMN) -> tuple[float, float]:
    """(B per parameter, K) of ``c·P + K · saved · batch`` with both free, least squares on the
    relative error."""
    a = np.array([[float(r["params_m"]) / 1e3, float(r[column]) * int(r["batch"])] for r in points])
    peak = np.array([float(r["peak_gb"]) for r in points])
    c, k = np.linalg.lstsq(a / peak[:, None], np.ones(len(points)), rcond=None)[0]
    return float(c), float(k)


def family_slopes(rows: list[dict], column: str) -> dict[str, float]:
    """Per family with at least three distinct ``saved · batch``: the slope of the peak against
    ``saved · batch`` (ordinary least squares with an intercept), the share alive at the peak."""
    out = {}
    for fam in sorted({family(r["model"]) for r in rows}):
        pts = [r for r in rows if family(r["model"]) == fam]
        x = np.array([float(r[column]) * int(r["batch"]) for r in pts])
        if len(set(np.round(x, 6))) < 3:
            continue
        out[fam] = float(np.polyfit(x, [float(r["peak_gb"]) for r in pts], 1)[0])
    return out


def spec_of(r: dict, autocast: bool) -> pm.ModelSpec:
    """The ModelSpec the predictor would see: without the autocast figure it falls back to the
    previous AMP memory (fp32 saved bytes × 0.52 / 0.64)."""
    spec = pm.ModelSpec(r["model"], float(r["params_m"]), 1.0, 0.05, calibrated=False,
                        saved_gb_per_img=float(r["saved_gb_per_img"]))
    return replace(spec, saved_amp_gb_per_img=float(r[AMP_COLUMN])) if autocast else spec


def rel_error(r: dict, autocast: bool) -> float:
    pred = pm.estimate_vram_gb(spec_of(r, autocast), int(r["batch"]), "amp",
                               optimizer_shards=int(r.get("optimizer_shards") or 1))
    return (pred - float(r["peak_gb"])) / float(r["peak_gb"])


def leave_one_family_out(points: list[dict]) -> list[tuple[str, float, list[float]]]:
    """(family, K fitted without it, relative errors of its points with that K)."""
    out = []
    for fam in sorted({family(r["model"]) for r in points}):
        k = fit_k([r for r in points if family(r["model"]) != fam])
        errs = []
        for r in (r for r in points if family(r["model"]) == fam):
            peak = float(r["peak_gb"])
            pred = (pm.BYTES_PER_PARAM_GRAD_OPT * float(r["params_m"]) / 1e3
                    + k * float(r[AMP_COLUMN]) * int(r["batch"]))
            errs.append((pred - peak) / peak)
        out.append((fam, k, errs))
    return out


def summary(errors: list[float]) -> str:
    a = np.abs(errors) * 100
    return f"mean |error| {a.mean():4.1f} %, max {a.max():4.1f} % (n = {len(a)})"


def print_report(calibration: list[dict], validation: list[dict]) -> None:
    pts = amp_points(calibration)
    amp_rows = [r for r in calibration if r["precision"] == "amp"]
    print("Share of the fp32 saved bytes alive at the peak, per family (slope with intercept):")
    for fam, k in family_slopes(amp_rows, "saved_gb_per_img").items():
        print(f"  {fam:34s} {k:.3f}")
    print("Same with the autocast count:")
    for fam, k in family_slopes(pts, AMP_COLUMN).items():
        print(f"  {fam:34s} {k:.3f}")
    c_free, k_free = fit_free(pts)
    print(f"\nK fitted on {len(pts)} AMP points (static 16 B/param): {fit_k(pts):.4f}"
          f"  (in the predictor: {pm.K_SAVED_AUTOCAST}); both free: {c_free:.1f} B/param, K {k_free:.3f}")
    print("\nCalibration (in-sample), AMP:")
    print(f"  before (fp32 saved bytes, K 0.52/0.64): {summary([rel_error(r, False) for r in pts])}")
    print(f"  after  (saved bytes under autocast)   : {summary([rel_error(r, True) for r in pts])}")
    print("\nLeaving out each family (K fitted without it):")
    lofo = leave_one_family_out(pts)
    for fam, k, errs in lofo:
        print(f"  {fam:34s} K {k:.3f}  mean error {np.mean(errs) * 100:+5.1f} %")
    print(f"  all points: {summary([e for _, _, errs in lofo for e in errs])}")
    print("\nPer family (in-sample), mean error before → after:")
    for fam in sorted({family(r["model"]) for r in pts}):
        rows = [r for r in pts if family(r["model"]) == fam]
        before = np.mean([rel_error(r, False) for r in rows]) * 100
        after = np.mean([rel_error(r, True) for r in rows]) * 100
        print(f"  {fam:34s} {before:+5.1f} % → {after:+5.1f} %")
    measured = [r for r in validation if r["peak_gb"]]
    print("\nValidation (out-of-sample), per configuration (mean over its runs):")
    groups: dict[tuple, list[dict]] = {}
    for r in measured:
        key = (r["gpu"], r["arch"], r["strategy"], r["optimizer_shards"], r["img_size"], r["batch"])
        groups.setdefault(key, []).append(r)
    for (gpu, arch, strategy, shards, img, batch), rows in sorted(groups.items()):
        peak = np.mean([float(r["peak_gb"]) for r in rows])
        b = np.mean([rel_error(r, False) for r in rows]) * 100
        a = np.mean([rel_error(r, True) for r in rows]) * 100
        label = strategy + (" ZeRO-1" if shards != "1" else "")
        print(f"  {gpu:12s} {arch:32s} {label:11s} {img:>4s} px b{batch:>3s}  {peak:6.2f} GB"
              f"  before {b:+6.1f} %  after {a:+6.1f} %  (n = {len(rows)})")
    # Each configuration counts once (the seeds of one setup give the same peak).
    configs = [(key[2], rows) for key, rows in groups.items()]
    for name, subset in (("single GPU", [g for g in configs if g[0] == "single"]),
                         ("DDP", [g for g in configs if g[0] == "ddp"]),
                         ("all", configs)):
        for label, autocast in (("before", False), ("after ", True)):
            errs = [float(np.mean([rel_error(r, autocast) for r in rows])) for _, rows in subset]
            print(f"  {name:10s} {label}: {summary(errs).replace('(n =', '(configurations =')}")
    for r in (r for r in validation if not r["peak_gb"]):
        usable = pm.gpu_spec(r["gpu"]).vram_gb * pm.USABLE_VRAM_FRACTION
        for label, autocast in (("before", False), ("after", True)):
            pred = pm.estimate_vram_gb(spec_of(r, autocast), int(r["batch"]), "amp")
            print(f"  {r['gpu']} {r['arch']} {r['img_size']} px b{r['batch']}: OOM measured; {label} "
                  f"{pred:.1f} GB vs {usable:.1f} usable → {'OOM' if pred > usable else 'fits'}")


# ── Measurement (torch, CPU) ──────────────────────────────────────────────────────────────────

def measure_calibration(path: Path = CALIBRATION) -> None:
    from src.model_profile import saved_activation_gb
    rows = read_csv(path)
    fields = list(rows[0])
    if AMP_COLUMN not in fields:
        fields.insert(fields.index("saved_gb_per_img") + 1, AMP_COLUMN)
    for r in rows:
        try:
            r[AMP_COLUMN] = f"{saved_activation_gb(r['model'], 3, BENCHMARK_CLASSES, int(r['img_size']), amp=True):.4f}"
        except ValueError:      # no flash attention (maxvit): no autocast figure
            r[AMP_COLUMN] = ""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run_peak(events: Path) -> tuple[dict, float] | None:
    """(run_start event, peak training memory in GB) of a finished AMP run, None otherwise."""
    start, peaks = None, []
    for line in read_event_text(events).splitlines():
        e = json.loads(line)
        if e.get("type") == "run_start":
            start = e
        elif e.get("type") == "epoch_end" and (e.get("train") or {}).get("gpu_peak_alloc_mb"):
            peaks.append(e["train"]["gpu_peak_alloc_mb"])
    if not start or not peaks:
        return None
    cfg = start["config"]
    if (cfg["training"].get("precision") != "amp" or (cfg.get("monitor") or {}).get("enabled")
            or cfg["training"].get("grad_checkpointing")):
        return None
    return start, max(peaks) * MIB_TO_GB


def _gpu(device: str) -> str:
    spec = pm.gpu_spec(device)
    return spec.name if spec else device


def _row(gpu: str, model: str, arch: str, img: int, batch: int, peak, params_m, saved, ncls: int,
         source: str, strategy: str = "single", shards: int = 1) -> dict:
    """A validation row; ``saved`` is the fp32 count (None: measured here) and the autocast count
    is always measured here."""
    from src.model_profile import _saved_gb_at
    if saved is None:
        saved = round(_saved_gb_at(arch, 3, ncls, img), 4)
    return {"gpu": gpu, "model": model, "arch": arch, "strategy": strategy, "img_size": img,
            "batch": batch, "optimizer_shards": shards, "peak_gb": peak, "params_m": params_m,
            "saved_gb_per_img": saved, AMP_COLUMN: round(_saved_gb_at(arch, 3, ncls, img, amp=True), 4),
            "source": source}


def _params_m(arch: str, ncls: int, img: int) -> float:
    from src.model_profile import profile_model
    name = arch if "matvit" in arch else arch.split(".")[0]
    return round(profile_model(name, 3, ncls, img).params_m, 3)


def _run_rows(root: Path) -> list[dict]:
    rows = []
    for pattern, arch in VALIDATION_RUNS.items():
        for events in (e for d in sorted(root.glob(pattern)) for e in event_files(d, recursive=False)):
            got = run_peak(events)
            if got is None:
                continue
            start, peak = got
            cfg = start["config"]
            img = int(cfg["data"].get("image_size") or cfg["model"].get("img_size") or 224)
            ncls = len(start["classes"])
            rows.append(_row(_gpu(start["env"]["devices"][0]), start["model"], arch, img,
                             cfg["training"]["batch_size"], round(peak, 3), _params_m(arch, ncls, img),
                             None, ncls, plain_name(events).relative_to(root).as_posix()))
    return rows


def _probe_rows() -> list[dict]:
    rows = []
    for r in read_csv(PROBE):
        if r["checkpointing"] != "False":
            continue
        peak = "" if r["peak_gib"] == "OOM" else round(float(r["peak_gib"]) * GIB_TO_GB, 3)
        rows.append(_row(_gpu(r["gpu"]), r["model"], r["model"], int(r["img_size"]), int(r["batch"]),
                         peak, r["params_m"], r["saved_gb_per_img"], int(r["num_classes"]),
                         PROBE.relative_to(ROOT).as_posix()))
    return rows


def _kaggle_rows() -> list[dict]:
    rows = []
    for r in read_csv(KAGGLE):
        if (r["strategy"], r["variant"]) not in KAGGLE_STRATEGIES:
            continue
        gpus, arch = int(r["gpus"]), r["model"]
        rows.append(_row("Tesla T4", arch, arch, 224, int(r["global_batch"]) // gpus,
                         round(int(r["peak_alloc_mib"]) * MIB_TO_GB, 3),
                         _params_m(arch, KAGGLE_CLASSES, 224), None, KAGGLE_CLASSES, r["run_manifest"],
                         strategy=r["strategy"], shards=gpus if r["variant"] == "zero1" else 1))
    return rows


def _elastic_rows() -> list[dict]:
    rows = []
    for name in ELASTIC:
        for r in read_csv(DATA / name):
            if r["kind"] != ELASTIC_KIND or r["status"] != "ok" or r["precision"] != "amp":
                continue
            rows.append(_row(_gpu(r["gpu"]), r["model"], r["model"], int(r["img_size"]),
                             int(r["batch"]), round(float(r["vram_gb"]), 4), r["params_m"],
                             r["saved_gb"], ELASTIC_CLASSES, f"docs/research/datos/{name}"))
    return rows


def config_key(r: dict) -> tuple:
    """(GPU, architecture without the weights tag, px, batch): two rows with the same key measured
    the same setup."""
    return r["gpu"], family(r.get("arch") or r["model"]), int(r["img_size"]), int(r["batch"])


def validation_rows(root: Path = ROOT) -> list[dict]:
    """Every validation row whose setup is not in the calibration (the elastic study measured again
    some setups of the calibration benchmark: those would leak)."""
    calibrated = {config_key(r) for r in read_csv(CALIBRATION) if r["precision"] == "amp"}
    rows = _run_rows(root) + _probe_rows() + _kaggle_rows() + _elastic_rows()
    return [r for r in rows if config_key(r) not in calibrated]


def write_validation(path: Path = VALIDATION) -> None:
    rows = validation_rows()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=VALIDATION_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("mode", choices=["measure", "validation", "report"],
                   help="measure: both CSVs; validation: only the validation CSV; report: pure")
    args = p.parse_args(argv)
    if args.mode == "measure":
        measure_calibration()
    if args.mode in ("measure", "validation"):
        write_validation()
    else:
        print_report(read_csv(CALIBRATION), read_csv(VALIDATION))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
