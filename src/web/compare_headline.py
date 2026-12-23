"""The sentence that opens the Compare page: who is better, by how much and whether it is real.

Pure (NumPy and pandas, no Streamlit). The caller supplies each series' numbers as an
:class:`Entry` and, when the runs saved paired test predictions (``eval --save-predictions``),
the result of :func:`paired_difference`. Without them the sentence says the gap is not tested
instead of claiming significance. The ranking uses the test value when every run has one and the
validation value otherwise, and says which.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.analysis.compare import METRICS, check_aligned, paired_bootstrap
from src.analysis.io import load_predictions
from src.analysis.verdict import compare_verdict
from src.i18n import is_es, tr
from src.web.run_meta import MetricInfo
from src.web.run_summary import energy_kwh, held_out_metric
from src.web.seed_agg import Series, mean_std, run_numbers

#: Below this gap the three decimals shown are the same: the runs tie.
TIE = 0.0005
_SAME_COST = 5.0            # percent: closer than this is "about the same"
_HALF, _DOUBLE = (0.45, 0.55), (1.8, 2.2)
_PERCENT = 100.0
_VALIDATION, TEST_BASIS = "validation", "test"
_TEST = TEST_BASIS
N_BOOT = 1000
_MULTICLASS = "multiclass"


@dataclass(frozen=True)
class Entry:
    """What the sentence needs of one series (a run, or the seeds of one configuration)."""
    label: str
    val: float | None = None            # best validation value of the main metric
    test: float | None = None           # held-out test value of the same metric
    time_s: float | None = None         # training time
    energy_kwh: float | None = None
    setup: tuple[str, bool] | None = None   # (machine, deep trace): what makes costs comparable
    finished: bool = True               # every run of the series got to its end


@dataclass(frozen=True)
class Paired:
    """Paired bootstrap of the difference of two series on the test set (first minus second)."""
    diff: float
    lo: float
    hi: float
    metric: str                         # name of the metric in the sentence


def _mean(values) -> float | None:
    mean, _std, n = mean_std(values)
    return mean if n else None


def distinct_labels(names: Sequence[str]) -> list[str]:
    """``names`` ('vit_small, AMP, deep, 512 px') without the parts every one of them has, so the
    sentence names what tells the runs apart. A name that would be empty keeps its text."""
    parts = [n.split(", ") for n in names]
    common = set.intersection(*(set(p) for p in parts)) if len(parts) > 1 else set()
    out = []
    for name, p in zip(names, parts):
        kept = [x for x in p if x not in common]
        out.append(", ".join(kept) if kept else name)
    return out


def _setup_of(s: Series) -> tuple[str, bool] | None:
    """Machine and deep trace of the series, or None when its runs do not share them."""
    setups = {(r.env, r.trace_mode == "deep") for r in s.runs}
    return setups.pop() if len(setups) == 1 else None


def _finished(s: Series) -> bool:
    """False if a run of the series has fewer epochs than planned and no sign of having ended, or
    if its time or energy budget cut it."""
    for r, df in zip(s.runs, s.dfs):
        m = r.meta
        if m is not None and m.budget_stop:      # cut by its budget: its cost is not the whole one
            return False
        if m is None or m.epochs is None or m.log_finished or m.early_stop_epoch is not None:
            continue
        if len(df) < m.epochs:
            return False
    return True


def series_entries(series: Sequence[Series], metric: MetricInfo,
                   tests: Mapping[str, float | None]) -> list[Entry]:
    """One :class:`Entry` per series. ``tests`` maps a run's timestamp to its held-out value;
    a seed group averages the runs that have one. Series are named by what tells them apart."""
    names = distinct_labels([s.runs[0].short_name(with_seed=s.n == 1) for s in series])
    names = [f"{name} ({s.runs[0].started})" if names.count(name) > 1 else name
             for name, s in zip(names, series)]          # same setup, different day: add when
    out = []
    for s, name in zip(series, names):
        nums = [run_numbers(d, metric.column) for d in s.dfs]
        out.append(Entry(
            label=name if s.n == 1 else f"{name} \u00d7{s.n}",
            val=_mean(n.get("best") for n in nums),
            test=_mean(tests.get(r.run_id) for r in s.runs),
            time_s=_mean(n.get("duration_s") for n in nums),
            energy_kwh=_mean(energy_kwh(d) for d in s.dfs),
            setup=_setup_of(s), finished=_finished(s)))
    return out


def paired_difference(probs_a: Sequence[np.ndarray], probs_b: Sequence[np.ndarray],
                      targets_a: Sequence[np.ndarray], targets_b: Sequence[np.ndarray],
                      ordinal: bool, n_boot: int = N_BOOT) -> Paired | None:
    """Paired bootstrap of A minus B on the test set, or None when the predictions are not paired.

    Each side is a list of runs (several when it aggregates seeds); their value is the mean of the
    runs. The metric is QWK for an ordinal task and accuracy otherwise (the two that
    ``src.analysis.compare`` defines for a multiclass task). All runs must have been evaluated on
    the same samples in the same order."""
    try:
        check_aligned([*targets_a, *targets_b])
    except ValueError:
        return None
    key, name = ("qwk", "QWK") if ordinal else ("accuracy", "accuracy")
    fn, targets = METRICS[key][0], np.asarray(targets_a[0])
    probs_a = [np.asarray(p, dtype=np.float64) for p in probs_a]
    probs_b = [np.asarray(p, dtype=np.float64) for p in probs_b]

    def stat(group):
        return lambda idx: float(np.mean([fn(p[idx], targets[idx]) for p in group]))

    res = paired_bootstrap(stat(probs_a), stat(probs_b), targets.shape[0], n_boot=n_boot)
    return Paired(res["diff"], res["lo"], res["hi"], f"test {name}")


_NOUN_ES = {"energy": "energía", "training time": "tiempo de entrenamiento"}
_NOUN_ES_DEF = {"energy": "la energía", "training time": "el tiempo de entrenamiento"}


def _relative(a: float, b: float, noun: str) -> str:
    """'half the energy', '12 % more time', 'about the same energy' of ``a`` against ``b``."""
    ratio = a / b
    if is_es():
        n = _NOUN_ES[noun]
        if _HALF[0] <= ratio <= _HALF[1]:
            return ("la mitad de " + _NOUN_ES_DEF[noun]).replace("de el ", "del ")
        if _DOUBLE[0] <= ratio <= _DOUBLE[1]:
            return f"el doble de {n}"
        delta = (ratio - 1.0) * _PERCENT
        if abs(delta) < _SAME_COST:
            return ("una energía parecida" if noun == "energy"
                    else "un tiempo de entrenamiento parecido")
        return f"un {abs(delta):.0f} % {'menos' if delta < 0 else 'más'} de {n}"
    if _HALF[0] <= ratio <= _HALF[1]:
        return f"half the {noun}"
    if _DOUBLE[0] <= ratio <= _DOUBLE[1]:
        return f"twice the {noun}"
    delta = (ratio - 1.0) * _PERCENT
    if abs(delta) < _SAME_COST:
        return f"about the same {noun}"
    return f"{abs(delta):.0f} % {'less' if delta < 0 else 'more'} {noun}"


def cost_clause(best: Entry, other: Entry) -> str | None:
    """'Compared with B, it used half the energy and 12 % more training time.' (None without either).

    Nothing is said when the costs do not compare: another machine, the deep trace in only one of
    them, an unknown or mixed setup, or a run that has not finished."""
    if best.setup is None or best.setup != other.setup or not (best.finished and other.finished):
        return None
    parts = []
    for noun, a, b in (("energy", best.energy_kwh, other.energy_kwh),
                       ("training time", best.time_s, other.time_s)):
        if a is not None and b:
            parts.append(_relative(a, b, noun))
    if not parts:
        return None
    return tr("Compared with {o}, it used {p}.", "Frente a {o}, usó {p}.", o=other.label,
              p=tr(" and ", " y ").join(parts))


def basis_of(entries: Sequence[Entry]) -> str:
    """'test' when every series has a test value, else 'validation'."""
    return _TEST if all(e.test is not None for e in entries) else _VALIDATION


def _value(e: Entry, basis: str) -> float | None:
    return e.test if basis == _TEST else e.val


def ranked(entries: Sequence[Entry]) -> tuple[str, list[Entry]]:
    """The basis of the comparison and the series that have a value on it, best first."""
    basis = basis_of(entries)
    return basis, sorted((e for e in entries if _value(e, basis) is not None),
                         key=lambda e: _value(e, basis), reverse=True)


def top_two(entries: Sequence[Entry]) -> tuple[Entry, Entry] | None:
    """The two best series of :func:`ranked`, or None if fewer than two have a value."""
    order = ranked(entries)[1]
    return (order[0], order[1]) if len(order) >= 2 else None


def _where(basis: str, metric: str) -> str:
    """'test QWK' / 'QWK de test' (basis ``test`` or ``validation``)."""
    return tr("{b} {m}", "{m} de {b}", b=basis if not is_es() else
              ("test" if basis == _TEST else "validación"), m=metric)


def metric_phrase(text: str) -> str:
    """A paired metric ('test QWK', 'test accuracy') as it reads in the language of the request."""
    if not is_es() or not text.startswith(f"{_TEST} "):
        return text
    name = text[len(_TEST) + 1:]
    return f"{'exactitud' if name == 'accuracy' else name} de test"


def _lead(best: Entry, second: Entry, basis: str, metric: str, gap: float, n: int) -> str:
    where = _where(basis, metric)
    if gap < TIE:
        return tr("{a} and {b} tie on {w}.", "{a} y {b} empatan en {w}.", a=best.label,
                  b=second.label, w=where)
    among = "" if n == 2 else tr(", the best of {n} runs", ", el mejor de {n} runs", n=n)
    return tr("{a} leads on {w} by {g:.3f} over {b}{among}.",
              "{a} lidera en {w} por {g:.3f} sobre {b}{among}.", a=best.label, w=where, g=gap,
              b=second.label, among=among)


def _not_paired() -> str:
    return tr("No paired test predictions to tell whether the gap is real.",
              "No hay predicciones de test emparejadas para saber si la diferencia es real.")


def _verdict(best: Entry, second: Entry, paired: Paired, n: int) -> str:
    """The bootstrap's verdict of the two best series ('A beats B on test QWK by +0.021 ...')."""
    say = compare_verdict(best.label, second.label, paired.diff, paired.lo, paired.hi,
                          metric_phrase(paired.metric))
    return say if n == 2 else tr("Best of {n} runs: {s}", "Mejor de {n} runs: {s}", n=n, s=say)


def compare_sentence(entries: Sequence[Entry], metric: str, paired: Paired | None = None,
                     test_metric: str | None = None) -> str:
    """The opening sentence(s) of Compare for two or more series (empty if none can be ranked).

    ``metric`` is the name of the validation metric ('QWK') and ``test_metric`` the one of the
    test values (the same unless the validation table lacks the dataset's main metric). ``paired`` is the bootstrap of the best
    series minus the second one, if their test predictions are paired. The paired result takes
    part only when the ranking is on test."""
    basis, order = ranked(entries)
    if len(order) < 2:
        return ""
    metric = test_metric or metric if basis == _TEST else metric
    best, second = order[0], order[1]
    if paired is not None and basis == _TEST and paired.metric == f"{_TEST} {metric}":
        sentences = [_verdict(best, second, paired, len(order)) + "."]
    else:
        gap = _value(best, basis) - _value(second, basis)
        sentences = [_lead(best, second, basis, metric, gap, len(order))]
        if basis == _VALIDATION and any(e.test is not None for e in entries):
            sentences.append(tr("Compared on validation, as not every run has test results.",
                                "Se compara en validación porque no todos los runs tienen "
                                "resultados de test."))
        if paired is not None and basis == _TEST:
            sentences.append(_verdict(best, second, paired, 2) + ".")
        else:
            sentences.append(_not_paired())
    cost = cost_clause(best, second)
    if cost:
        sentences.append(cost)
    return " ".join(sentences)


# -- Test predictions of the series (what the bootstrap needs) ---------------------------------

def test_preds_path(run) -> Path | None:
    """``test_preds_<ts>.npz`` of ``eval --save-predictions`` next to the run's log."""
    path = Path(run.log_path).parent / f"test_preds_{run.timestamp}.npz"
    return path if path.is_file() else None


def held_out_values(series: Sequence[Series], metric: MetricInfo,
                    parse: Callable) -> dict[str, float | None]:
    """``{run id: held-out value of metric}`` of every run of the series. ``parse`` reads a
    test CSV (``parse_eval_csv``, or a cached version of it)."""
    return {r.run_id: held_out_metric(r, parse, metric.key) for s in series for r in s.runs}


def pred_paths(s: Series) -> tuple[str, ...] | None:
    """The test predictions of every run of the series, None if any run has none."""
    paths = [test_preds_path(r) for r in s.runs]
    return None if any(p is None for p in paths) else tuple(str(p) for p in paths)


def paired_paths(series: Sequence[Series], entries: Sequence[Entry]
                 ) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Prediction files of the best series and the second one, when both have them and the
    comparison is on test (``entries`` are one per series, in the same order)."""
    pair = top_two(entries)
    if pair is None or basis_of(entries) != TEST_BASIS:
        return None
    paths = [pred_paths(series[next(i for i, x in enumerate(entries) if x is e)]) for e in pair]
    return None if paths[0] is None or paths[1] is None else (paths[0], paths[1])


def load_paired(paths_a: tuple[str, ...], paths_b: tuple[str, ...]) -> Paired | None:
    """Paired bootstrap of A minus B from their ``test_preds`` files; None if unreadable, not a
    multiclass task or not paired."""
    try:
        a = [load_predictions(p) for p in paths_a]
        b = [load_predictions(p) for p in paths_b]
    except (OSError, ValueError, KeyError):
        return None
    if any(p.task != _MULTICLASS for p in (*a, *b)):
        return None
    return paired_difference([p.probs for p in a], [p.probs for p in b],
                             [p.targets for p in a], [p.targets for p in b], a[0].ordinal)
