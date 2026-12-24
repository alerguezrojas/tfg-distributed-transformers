"""The sentence that opens Compare (src/views/compare_headline.py) and the best of each column."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.views.compare_headline import (Entry, Paired, compare_sentence, cost_clause,
                                      distinct_labels, paired_difference, series_entries,
                                      top_two)
from src.views.compare_tables import best_positions
from src.runs.run_meta import QWK as QWK_METRIC
from src.runs.seed_agg import Series

QWK = "QWK"
NOT_PAIRED = "No paired test predictions to tell whether the gap is real."


def _entry(label, val=None, test=None, time_s=None, energy=None):
    return Entry(label, val=val, test=test, time_s=time_s, energy_kwh=energy, setup=("local", False))


def _onehot(labels, n_classes=4):
    return np.eye(n_classes)[labels]


def _noisy(targets, accuracy, seed):
    """Probabilities that point at the true class with the given accuracy, else a neighbour."""
    rng = np.random.default_rng(seed)
    n_classes = targets.shape[1]
    true = targets.argmax(axis=1)
    wrong = np.clip(true + rng.choice([-1, 1], size=true.size), 0, n_classes - 1)
    pred = np.where(rng.random(true.size) < accuracy, true, wrong)
    return _onehot(pred, n_classes) * 0.9 + 0.025


def _targets(n=300, seed=0):
    return _onehot(np.random.default_rng(seed).integers(0, 4, size=n))


def test_test_ranking_with_a_real_gap_says_who_beats_whom_and_what_it_cost():
    targets = _targets()
    paired = paired_difference([_noisy(targets, 0.95, 1)], [_noisy(targets, 0.55, 2)],
                               [targets], [targets], ordinal=True, n_boot=200)
    assert paired.lo > 0 and paired.metric == "test QWK"
    entries = [_entry("Swin", test=0.9, energy=0.5, time_s=3600),
               _entry("ViT", test=0.8, energy=1.0, time_s=3000)]
    sentence = compare_sentence(entries, QWK, paired)
    assert sentence.startswith("Swin beats ViT on test QWK by +")
    assert sentence.endswith("Compared with ViT, it used half the energy and 20 % more training time.")


def test_a_gap_inside_the_interval_is_not_called_real():
    entries = [_entry("A", test=0.833), _entry("B", test=0.812)]
    sentence = compare_sentence(entries, QWK, Paired(0.021, -0.003, 0.046, "test QWK"))
    assert sentence == ("No significant difference between A and B on test QWK "
                        "(+0.021, 95% CI -0.003 to +0.046).")


def test_test_ranking_without_paired_predictions_does_not_claim_significance():
    sentence = compare_sentence([_entry("A", test=0.833), _entry("B", test=0.812)], QWK, None)
    assert sentence == f"A leads on test QWK by 0.021 over B. {NOT_PAIRED}"


def test_validation_when_not_every_run_has_a_test_value_and_says_so():
    entries = [_entry("A", val=0.80, test=0.85), _entry("B", val=0.78)]
    sentence = compare_sentence(entries, QWK, None)
    assert sentence == ("A leads on validation QWK by 0.020 over B. "
                        f"Compared on validation, as not every run has test results. {NOT_PAIRED}")


def test_validation_only_comparison():
    sentence = compare_sentence([_entry("A", val=0.70), _entry("B", val=0.75)], "AUC")
    assert sentence == f"B leads on validation AUC by 0.050 over A. {NOT_PAIRED}"


def test_the_test_metric_can_differ_from_the_validation_one():
    entries = [_entry("A", val=0.6, test=0.83), _entry("B", val=0.7, test=0.81)]
    assert "on test QWK" in compare_sentence(entries, "F1", None, test_metric=QWK)
    assert "on validation F1" in compare_sentence([_entry("A", val=0.6), _entry("B", val=0.7)],
                                                  "F1", None, test_metric=QWK)


def test_another_paired_metric_is_stated_after_the_ranking_metric():
    entries = [_entry("A", test=0.93), _entry("B", test=0.91)]
    sentence = compare_sentence(entries, "AUC", Paired(0.012, 0.002, 0.021, "test accuracy"))
    assert sentence.startswith("A leads on test AUC by 0.020 over B. A beats B on test accuracy "
                               "by +0.012")


def test_three_or_more_runs_compare_the_two_best():
    entries = [_entry("A", val=0.5), _entry("B", val=0.9), _entry("C", val=0.8)]
    assert compare_sentence(entries, QWK).startswith("B leads on validation QWK by 0.100 over C, "
                                                     "the best of 3 runs.")
    assert [e.label for e in top_two(entries)] == ["B", "C"]
    paired = Paired(0.1, 0.05, 0.15, "test QWK")
    tested = [_entry("A", test=0.5), _entry("B", test=0.9), _entry("C", test=0.8)]
    assert compare_sentence(tested, QWK, paired).startswith("Best of 3 runs: B beats C on test QWK")


def test_a_tie_and_a_lone_run():
    assert compare_sentence([_entry("A", val=0.8301), _entry("B", val=0.8302)], QWK
                            ).startswith("B and A tie on validation QWK.")
    assert compare_sentence([_entry("A", val=0.8), _entry("B")], QWK) == ""
    assert top_two([_entry("A", val=0.8)]) is None


def test_cost_clause_says_half_twice_percent_or_same():
    best = _entry("A", energy=0.2, time_s=100)
    assert cost_clause(best, _entry("B", energy=0.4, time_s=100)) == (
        "Compared with B, it used half the energy and about the same training time.")
    assert cost_clause(_entry("A", energy=1.0), _entry("B", energy=0.5)) == (
        "Compared with B, it used twice the energy.")
    assert cost_clause(_entry("A", time_s=60), _entry("B", time_s=100)) == (
        "Compared with B, it used 40 % less training time.")
    assert cost_clause(_entry("A"), _entry("B", energy=1.0)) is None


def test_cost_is_not_compared_across_machines_deep_trace_or_unfinished_runs():
    here, there = ("local", False), ("verode", False)
    a = Entry("A", time_s=60, setup=here)
    assert cost_clause(a, Entry("B", time_s=100, setup=here)) is not None
    assert cost_clause(a, Entry("B", time_s=100, setup=there)) is None
    assert cost_clause(a, Entry("B", time_s=100, setup=("local", True))) is None
    assert cost_clause(a, Entry("B", time_s=100, setup=here, finished=False)) is None
    assert cost_clause(Entry("A", time_s=60), Entry("B", time_s=100)) is None       # setups unknown


def test_series_entries_know_the_setup_and_whether_the_run_ended():
    df = pd.DataFrame({"epoch": [1, 2], "val_qwk": [0.5, 0.6]})

    def meta(epochs, **kw):
        return SimpleNamespace(**{"epochs": epochs, "log_finished": False, "early_stop_epoch": None,
                                  "budget_stop": False, **kw})

    cases = [meta(2), meta(3), meta(3, early_stop_epoch=2), meta(3, log_finished=True), None,
             meta(3, early_stop_epoch=2, log_finished=True, budget_stop=True)]
    series = []
    for i, m in enumerate(cases):
        run = _fake_run(str(i), f"day {i}")
        run.meta = m
        series.append(Series(str(i), [run], [df]))
    entries = series_entries(series, QWK_METRIC, {})
    assert [e.finished for e in entries] == [True, False, True, True, True, False]
    assert entries[0].setup == ("local", False)


def test_paired_difference_needs_the_same_test_samples():
    a, b = _targets(seed=1), _targets(seed=2)
    assert paired_difference([_noisy(a, 0.9, 1)], [_noisy(b, 0.9, 2)], [a], [b], True) is None


def test_paired_difference_averages_the_seeds_of_a_group():
    targets = _targets()
    runs_a = [_noisy(targets, 0.95, s) for s in (1, 2)]
    runs_b = [_noisy(targets, 0.5, s) for s in (3, 4)]
    res = paired_difference(runs_a, runs_b, [targets] * 2, [targets] * 2, ordinal=False,
                            n_boot=200)
    assert res.metric == "test accuracy" and res.lo > 0


def test_series_are_named_by_what_tells_them_apart():
    assert distinct_labels(["swin, AMP, deep, 512 px", "vit_small, AMP, deep, 512 px"]) == [
        "swin", "vit_small"]
    assert distinct_labels(["vit, AMP", "vit, AMP"]) == ["vit, AMP", "vit, AMP"]
    assert distinct_labels(["vit, AMP"]) == ["vit, AMP"]


def test_best_of_each_column_is_marked_and_ties_or_single_values_are_not():
    frame = pd.DataFrame({
        "Run": ["a", "b", "c"], "Best val QWK": ["0.800", "0.820 ± 0.010", "0.700"],
        "Test QWK": ["0.8", "0.8", "0.8"], "Energy (kWh)": ["0.30", "0.20", "-"],
        "Train time": ["1h", "2h", "3h"], "Best epoch": ["3", "9", "1"]})
    best = best_positions(frame, [3600.0, 7200.0, None])
    assert best == {"Best val QWK": {1}, "Energy (kWh)": {1}, "Train time": {0}}


def _fake_run(ts, started, name="vit_tiny, AMP"):
    return SimpleNamespace(timestamp=ts, run_id=ts, started=started, env="local", trace_mode="off",
                           meta=None, short_name=lambda with_seed=True: name)


def test_series_entries_carry_the_numbers_and_tell_same_setups_apart_by_start():
    df = pd.DataFrame({"epoch": [1, 2], "val_qwk": [0.5, 0.6], "epoch_time": [10.0, 20.0],
                       "energy_train_j": [3600.0, 3600.0]})
    series = [Series("a", [_fake_run("1", "30 Nov 14:33")], [df]),
              Series("b", [_fake_run("2", "30 Nov 18:51")], [df])]
    entries = series_entries(series, QWK_METRIC, {"1": 0.8, "2": None})
    assert [e.label for e in entries] == ["vit_tiny, AMP (30 Nov 14:33)",
                                          "vit_tiny, AMP (30 Nov 18:51)"]
    first = entries[0]
    assert (first.val, first.test, first.time_s) == (0.6, 0.8, 30.0)
    assert abs(first.energy_kwh - 0.002) < 1e-9
    assert entries[1].test is None
