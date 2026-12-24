"""Vistas de la pestaña Errors que salen de las probabilidades: ROC y PR, calibración, punto de operación
y subgrupos. Las cuentas son de ``src/analysis`` y ``src/views/inspector_stats.py``."""
from __future__ import annotations

from typing import Callable, Literal

import numpy as np

from src.analysis.calibration import (
    adaptive_ece,
    calibration,
    calibration_curve_stats,
    per_class_calibration,
)
from src.analysis.clinical import clinical_cutoffs
from src.analysis.curves import per_class_curves
from src.analysis.subgroups import SUBGROUP_METRICS, subgroup_metrics
from src.analysis.thresholds import threshold_sweep
from src.api import error_schemas as S
from src.api.error_data import (
    ALL_CURVE_CLASSES,
    CURVE_POINTS,
    RESULTS,
    BadRequest,
    Loaded,
    Unavailable,
    cached,
    class_names,
    epoch_arrays,
    float_list,
    header_of,
    interval_of,
    needs_groups,
    pick_arrays,
    resolve_threshold,
    threshold_text,
    warning_of,
)
from src.api.service import _num, _version
from src.i18n import fmt_int, tr
from src.views.inspector_stats import (
    DEFAULT_SEED,
    bin_groups,
    ci_note,
    class_ci,
    clinical_report,
    interpret_citl,
    interpret_slope,
    macro_ci,
    subgroup_label,
)

# ── ROC and PR ─────────────────────────────────────────────────────────────────────────────

N_BOOT_CHOICES = (0, 200, 1000, 2000)


def _check_boot(n_boot: int) -> int:
    if n_boot not in N_BOOT_CHOICES:
        raise BadRequest(tr("n_boot must be one of {c}", "`n_boot` debe ser uno de {c}", c=list(N_BOOT_CHOICES)))
    return n_boot


def _curve(x, y, score) -> S.Curve:
    return S.Curve(x=float_list(x), y=float_list(y), score=_num(score))


def _curves_of(entry: dict, name: str) -> S.ClassCurves:
    roc, pr = entry["roc"], entry["pr"]
    return S.ClassCurves(name=name, roc=_curve(roc["fpr"], roc["tpr"], roc["auc"]),
                         pr=_curve(pr["recall"], pr["precision"], pr["ap"]))


def _macro(p, y, task: str) -> dict:
    return per_class_curves(p, y, max_points=2)["macro"]


def curves_view(ld: Loaded, data: str | None, threshold: float | None, n_boot: int,
                per_class_ci: bool) -> S.CurvesResult:
    n_boot = _check_boot(n_boot)
    p, y, used = pick_arrays(ld, data, "full")
    curves = cached(ld, "curves", used, make=lambda: per_class_curves(p, y, max_points=CURVE_POINTS))
    names = class_names(ld)
    sweep = cached(ld, "sweep", used, make=lambda: threshold_sweep(p, y, ld.task))
    thr = resolve_threshold(ld, threshold)
    if thr is not None and threshold is None and ld.threshold is None:
        thr = float(sweep["best"]["threshold"])           # nothing recorded: the best F1
    res = S.CurvesResult(
        **header_of(ld, used, len(p)), task=ld.task,
        macro_auc=_num(curves["macro"]["auc"]), micro_auc=_num(curves["micro"]["roc"]["auc"]),
        macro_ap=_num(curves["macro"]["ap"]), micro_ap=_num(curves["micro"]["pr"]["ap"]),
        micro=_curves_of(curves["micro"], "micro"), threshold=thr)
    if len(names) <= ALL_CURVE_CLASSES:
        res.classes = [_curves_of(c, names[i]) for i, c in enumerate(curves["classes"])]
    if ld.task != "multiclass":
        sw = sweep
        res.sweep = S.Sweep(
            thresholds=float_list(sw["thresholds"]), f1=float_list(sw["f1"]),
            precision=float_list(sw["precision"]), sensitivity=float_list(sw["sensitivity"]),
            specificity=float_list(sw["specificity"]), best_threshold=float(sw["best"]["threshold"]),
            best_f1=float(sw["best"]["f1"]))
        if ld.threshold is not None:
            res.threshold_note = threshold_text(ld, float(ld.threshold))
            res.threshold_warning = warning_of(ld)
    use = 0.5 if thr is None else thr
    cis = None
    if n_boot:
        macro = cached(ld, "macro_ci", used, use, n_boot,
                        make=lambda: macro_ci(p, y, ld.task, use, n_boot, DEFAULT_SEED))
        res.intervals = S.Intervals(n_boot=n_boot, seed=DEFAULT_SEED, note=ci_note(n_boot),
                                    metrics={k: interval_of(v) for k, v in macro.items()})
        if per_class_ci:
            cis = cached(ld, "class_ci", used, use, n_boot,
                          make=lambda: class_ci(p, y, ld.task, use, n_boot, DEFAULT_SEED))
    grid = None if thr is None else [thr]
    at = threshold_sweep(p, y, ld.task, grid=grid)["per_class"]
    support = (np.asarray(y) > 0).sum(axis=0)
    res.table = [
        S.ClassMetrics(
            name=names[i], support=int(support[i]), auc=_num(curves["auc"][i]), ap=_num(curves["ap"][i]),
            f1=_num(at["f1"][0][i]), sensitivity=_num(at["sensitivity"][0][i]),
            specificity=_num(at["specificity"][0][i]), precision=_num(at["precision"][0][i]),
            ci=None if cis is None else {k: interval_of(v) for k, v in cis[i].items()})
        for i in range(len(names))]
    res.evolution = _evolution(ld, used, lambda a, b: _macro(a, b, ld.task), {
        "Macro AUC": lambda m: m["auc"], "Macro AP": lambda m: m["ap"]})
    return res


def _evolution(ld: Loaded, used: str, compute: Callable, series: dict[str, Callable]
               ) -> S.Evolution | None:
    """A summary at each inspected epoch up to the chosen one (validation only; one evaluation
    has nothing to follow). ``None`` with fewer than two epochs."""
    if ld.is_test or ld.epoch is None:
        return None
    eps: list[int] = []
    results = []
    for e in ld.epochs:
        if e > ld.epoch:
            break
        arrays = epoch_arrays(ld, e, used)
        if arrays is None:
            continue
        eps.append(e)
        key = ("evolution", ld.directory, e, used, _version(ld.files[e]))
        results.append(RESULTS.get(key + (compute.__qualname__,), lambda a=arrays: compute(*a)))
    if len(eps) < 2:
        return None
    return S.Evolution(epochs=eps, series={k: [_num(f(r)) for r in results] for k, f in series.items()})


# ── Calibration ────────────────────────────────────────────────────────────────────────────

def calibration_view(ld: Loaded, data: str | None, bins: int) -> S.CalibrationResult:
    p, y, used = pick_arrays(ld, data, "full")
    names = class_names(ld)
    cal = calibration(p, y, ld.task, bins)
    stats = cached(ld, "slope", used, make=lambda: calibration_curve_stats(p, y, ld.task))
    extra = cached(ld, "calextra", used, bins, make=lambda: {
        "adaptive": adaptive_ece(p, y, ld.task, bins),
        "ace": adaptive_ece(p, y, ld.task, bins, classwise=True),
        "per_class": per_class_calibration(p, y, ld.task, bins)})
    level, text = interpret_slope(stats["slope"], stats["slope_se"])
    pc = extra["per_class"]
    fits = stats["per_class"]
    ace = extra["ace"]["per_class"]
    basis = (tr("Top label: each sample is one prediction, with the highest probability as its "
                "confidence.", "Etiqueta principal: cada muestra es una predicción, con la "
                "probabilidad más alta como confianza.") if ld.task == "multiclass" else
             tr("Every (sample, class) is a yes/no prediction (positive when p is at least 0.5) "
                "with confidence max(p, 1-p), so the bins below 0.5 stay empty.",
                "Cada par (muestra, clase) es una predicción de sí o no (positiva cuando p es al "
                "menos 0.5) con confianza max(p, 1-p), así que los intervalos por debajo de 0.5 "
                "quedan vacíos."))
    res = S.CalibrationResult(
        **header_of(ld, used, len(p)), task=ld.task, n_bins=bins,
        bins=[S.CalBin(lower=b["lower"], upper=b["upper"], count=b["count"],
                       confidence=_num(b["confidence"]), accuracy=_num(b["accuracy"]))
              for b in cal["bins"]],
        ece=_num(cal["ece"]), mce=_num(cal["mce"]), brier=_num(cal["brier"]),
        slope=_num(stats["slope"]), slope_se=_num(stats["slope_se"]),
        intercept=_num(stats["intercept_citl"]), adaptive_ece=_num(extra["adaptive"]["ece"]),
        classwise_ece=_num(pc["sce"]), level=level, reading=f"{text} {interpret_citl(stats['intercept_citl'])}",
        basis=basis,
        classes=[S.CalClass(name=names[i], positives=int(pc["n_pos"][i]), ece=_num(pc["ece"][i]),
                            mce=_num(pc["mce"][i]), brier=_num(pc["brier"][i]),
                            ace=_num(ace[i]) if i < len(ace) else None,
                            slope=_num(fits[i]["slope"]), intercept=_num(fits[i]["intercept_citl"]))
                 for i in range(len(names))])

    def at_epoch(a, b):
        c = calibration(a, b, ld.task, bins)
        return {"ECE": c["ece"], "MCE": c["mce"], "Brier": c["brier"],
                "Slope": calibration_curve_stats(a, b, ld.task)["slope"]}

    ev = _evolution_dict(ld, used, bins, at_epoch)
    res.evolution = ev
    return res


def _evolution_dict(ld: Loaded, used: str, bins: int, compute: Callable) -> S.Evolution | None:
    if ld.is_test or ld.epoch is None:
        return None
    eps, rows = [], []
    for e in ld.epochs:
        if e > ld.epoch:
            break
        arrays = epoch_arrays(ld, e, used)
        if arrays is None:
            continue
        eps.append(e)
        rows.append(RESULTS.get(("calepoch", str(ld.directory), e, used, bins, _version(ld.files[e])),
                                 lambda a=arrays: compute(*a)))
    if len(eps) < 2:
        return None
    return S.Evolution(epochs=eps, series={k: [_num(r[k]) for r in rows] for k in rows[0]})


# ── Operating point ────────────────────────────────────────────────────────────────────────

CRITERIA = ("fixed", "validation", "sensitivity", "youden")
Criterion = Literal["fixed", "validation", "sensitivity", "youden"]
SENS_TARGETS = (0.80, 0.90, 0.95, 0.99)
_METRICS = ("sensitivity", "specificity", "ppv", "npv", "f1", "accuracy")


def operating_view(ld: Loaded, data: str | None, cls: int, criterion: str, threshold: float | None,
                   target: float, prevalence: float | None, n_boot: int) -> S.OperatingResult:
    n_boot = _check_boot(n_boot)
    p, y, used = pick_arrays(ld, data, "full")
    names = class_names(ld)
    if not 0 <= cls < len(names):
        raise BadRequest(tr("cls must be between 0 and {n}", "`cls` debe estar entre 0 y {n}", n=len(names) - 1))
    recorded = ld.threshold is not None and ld.task != "multiclass"
    criteria = [c for c in CRITERIA if c != "validation" or recorded]
    if criterion not in criteria:
        raise BadRequest(tr("criterion must be one of {c}", "`criterion` debe ser uno de {c}", c=criteria))
    thr = 0.5 if threshold is None else threshold
    if criterion == "validation":
        thr = float(ld.threshold)
    base = S.OperatingResult(**header_of(ld, used, len(p)), classes=names, cls=cls, criteria=criteria,
                             criterion=criterion, sens_target=target)
    if ld.ordinal and len(names) > 1:
        base.cutoffs = [S.Cutoff(label=c["label"], n_pos=c["n_pos"], n_neg=c["n_neg"],
                                 sensitivity=_num(c["sensitivity"]), specificity=_num(c["specificity"]),
                                 ppv=_num(c["ppv"]), npv=_num(c["npv"]), auc=_num(c["auc"]))
                        for c in clinical_cutoffs(p, y, names)]
    r = cached(ld, "clinical", used, cls, criterion, round(thr, 6), target, prevalence, n_boot,
                make=lambda: clinical_report(p, y, cls, criterion, thr, target, prevalence, n_boot,
                                             DEFAULT_SEED))
    if not r["ok"]:
        base.available = False
        base.reason = r["reason"]
        return base
    if criterion == "validation":
        base.threshold_note = threshold_text(ld, thr)
        base.threshold_warning = warning_of(ld)
    base.threshold = float(r["threshold"])
    base.counts = r["counts"]
    base.metrics = {m: interval_of(r["metrics"][m]) for m in _METRICS}
    base.prevalence_observed, base.prevalence_used = r["prevalence"]["observed"], r["prevalence"]["used"]
    base.n_boot = r["n_boot"]
    base.interval_note = ci_note(r["n_boot"], seed=r["seed"]) if r["n_boot"] else None
    base.roc_x, base.roc_y, base.auc = float_list(r["roc"]["fpr"]), float_list(r["roc"]["tpr"]), _num(r["roc"]["auc"])
    base.point = [float(r["point"][0]), float(r["point"][1])]
    return base


# ── Subgroups ──────────────────────────────────────────────────────────────────────────────

def _group_row(e: dict) -> S.GroupRow:
    return S.GroupRow(group=tr("All samples", "Todas las muestras") if e["group"] is None else str(e["group"]), n=e["n"],
                      small=bool(e["small"]), metrics={m: _num(e["metrics"][m]) for m in SUBGROUP_METRICS},
                      ci=None if not e["ci"] else {m: [_num(e["ci"][m][0]), _num(e["ci"][m][1])]
                                                   for m in SUBGROUP_METRICS})


def subgroups_view(ld: Loaded, variable: str | None, bins: int, threshold: float | None,
                   min_size: int, n_boot: int) -> S.SubgroupResult:
    if n_boot not in (0, 200, 1000):
        raise BadRequest(tr("n_boot must be 0, 200 or 1000", "`n_boot` debe ser 0, 200 o 1000"))
    if not ld.groups:
        raise Unavailable(tr("This run has no group metadata. ", "Este run no tiene metadatos de grupo. ")
                          + needs_groups())
    variables = list(ld.groups)
    chosen = variables[0] if variable is None else variable
    if chosen not in ld.groups:
        raise BadRequest(tr("variable must be one of {v}", "`variable` debe ser una de {v}", v=variables))
    labels = bin_groups(ld.groups[chosen], bins)
    thr = resolve_threshold(ld, threshold)
    use = 0.5 if thr is None else thr
    res = cached(ld, "subgroups", chosen, bins, round(use, 6), min_size, n_boot,
                  make=lambda: subgroup_metrics(ld.probs, ld.targets, ld.task, labels, use,
                                                min_size, n_boot, seed=DEFAULT_SEED))
    gaps = [S.GroupGap(metric=subgroup_label(m), gap=_num(g["gap"]),
                       high_group=None if g["max_group"] is None else str(g["max_group"]),
                       high=_num(g["max"]),
                       low_group=None if g["min_group"] is None else str(g["min_group"]),
                       low=_num(g["min"])) for m, g in res["gap"].items()]
    where = (tr("the test set", "el conjunto de test") if ld.is_test
             else tr("the monitored subset", "el subconjunto monitorizado"))
    n = res["overall"]["n"]
    return S.SubgroupResult(
        **{**header_of(ld, "test" if ld.is_test else "subset", n),
           "note": tr("Computed on {w} ({n} samples, the ones the groups are aligned with), so "
                      "small groups are noisy.",
                      "Calculado sobre {w} ({n} muestras, las que tienen grupos alineados), así "
                      "que los grupos pequeños son ruidosos.", w=where, n=fmt_int(n))},
        variables=variables, variable=chosen, threshold=thr, min_size=min_size, n_boot=n_boot,
        interval_note=ci_note(n_boot) if n_boot else None, overall=_group_row(res["overall"]),
        groups=[_group_row(e) for e in res["groups"]], gaps=gaps)
