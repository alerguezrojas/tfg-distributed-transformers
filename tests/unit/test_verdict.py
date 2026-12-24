"""Run verdict (src/analysis/verdict.py) and its adapters (src/runs/verdict_adapters.py)."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from src.analysis.verdict import (
    EpochPoint, RunSnapshot, State, compare_verdict, group_alerts, loss_rise_from, problem_levels,
    verdict,
)
from src.analysis.verdict import _rise_start, _with_rise_from
from src.run_manifest import read_manifest
from src.runs.events_reader import RunState
from src.runs.run_meta import resolve_meta
from src.runs.run_meta import QWK
from src.runs.verdict_adapters import snapshot_from_frame, snapshot_from_state

NOW = datetime(2026, 11, 30, 15, 0, 0)
_LOGS = Path(__file__).resolve().parents[2] / "logs/verode/panda/single/vit_base_patch16_224.augreg2_in21k_ft_in1k"
_RUN = "29112026_223539"


def _snap(values, *, planned=15, epoch_time=60.0, **kw) -> RunSnapshot:
    eps = [EpochPoint(i + 1, 1.0 / (i + 1), 1.0, v, epoch_time) for i, v in enumerate(values)]
    kw.setdefault("last_event_time", NOW - timedelta(seconds=10))
    return RunSnapshot(epochs=eps, metric_name="QWK", planned_epochs=planned, **kw)


def _alert(code, epoch=None, **kw) -> dict:
    return {"type": "alert", "level": "warning", "code": code, "epoch": epoch, **kw}


def test_no_data():
    v = verdict(RunSnapshot(), NOW)
    assert v.state is State.NO_DATA
    assert v.tone == "info"


def test_started_without_epochs():
    v = verdict(RunSnapshot(started_at=NOW - timedelta(seconds=30)), NOW)
    assert v.headline == "Started at 14:59, first epoch not finished yet."


def test_started_without_epochs_has_its_own_state():
    v = verdict(RunSnapshot(started_at=NOW - timedelta(seconds=30)), NOW)
    assert v.state is State.STARTING


def test_improving_with_eta():
    v = verdict(_snap([0.5, 0.6, 0.7, 0.72, 0.75, 0.78, 0.8]), NOW)
    assert v.state is State.RUNNING_IMPROVING
    assert v.tone == "ok"
    assert v.headline == ("Epoch 7 of 15. Val QWK 0.800, improving over the last 3 epochs. "
                          "Expected to finish at 15:08.")


def test_eta_is_mean_of_last_three_epochs():
    snap = _snap([0.5, 0.6, 0.7, 0.8])
    snap.epochs[0] = EpochPoint(1, None, None, 0.5, 9999.0)        # outside the window
    snap.epochs[-3:] = [EpochPoint(e.epoch, None, None, e.metric, t)
                        for e, t in zip(snap.epochs[-3:], (30.0, 60.0, 90.0))]
    v = verdict(snap, NOW)
    assert v.eta == NOW + timedelta(seconds=60.0 * 11)


def test_plateau():
    v = verdict(_snap([0.6, 0.7, 0.79, 0.78, 0.77, 0.775], planned=15), NOW)
    assert v.state is State.RUNNING_PLATEAU
    assert v.headline == "Epoch 6 of 15. No improvement since epoch 3 (val QWK 0.790)."
    assert v.best_epoch == 3
    assert v.best_metric == pytest.approx(0.79)


def test_lower_is_better_metric():
    snap = _snap([0.9, 0.7, 0.5, 0.4], higher_is_better=False)
    snap.metric_name = "loss"
    v = verdict(snap, NOW)
    assert v.state is State.RUNNING_IMPROVING
    assert v.best_epoch == 4
    worse = _snap([0.4, 0.5, 0.6, 0.7], higher_is_better=False)
    assert verdict(worse, NOW).state is State.RUNNING_PLATEAU
    assert verdict(worse, NOW).best_epoch == 1


def test_serious_recent_alert_is_problem():
    alerts = [_alert("grad_explosion", 7)]
    v = verdict(_snap([0.5, 0.6, 0.7, 0.8, 0.82, 0.83, 0.84], alerts=alerts), NOW)
    assert v.state is State.RUNNING_PROBLEM
    assert v.tone == "warn"
    assert v.problems == ("Gradient explosion at epoch 7",)
    assert "Gradient explosion at epoch 7" in v.headline


def test_old_serious_alert_does_not_make_a_problem():
    v = verdict(_snap([0.5, 0.6, 0.7, 0.8, 0.82, 0.83], alerts=[_alert("grad_explosion", 2)]), NOW)
    assert v.state is State.RUNNING_IMPROVING
    assert v.problems == ("Gradient explosion at epoch 2",)


def test_informative_alert_is_not_a_problem():
    alerts = [_alert("update_ratio_out_of_range", 6, group="norm")]
    v = verdict(_snap([0.5, 0.6, 0.7, 0.8, 0.82, 0.83], alerts=alerts), NOW)
    assert v.state is State.RUNNING_IMPROVING
    assert v.problems == ("Update/weight ratio out of range at epoch 6",)


def test_alert_grouping():
    alerts = [_alert("overfitting", 14, threshold=3.0), _alert("overfitting", 15, threshold=3.0),
              _alert("grad_explosion", 15), _alert("grad_explosion", 16),
              _alert("throughput_drop", 3)]
    out = group_alerts(alerts)
    # Overfitting is told first: it explains the run; gradient spikes are the least telling.
    assert out[0] == "Overfitting since epoch 12 (val loss up 3 epochs while train loss falls)"
    assert out[1] == "Gradient explosion from epoch 15 to 16 (2 times)"
    assert out[2] == "Throughput drop at epoch 3"


def test_clipped_gradient_spikes_are_informative():
    alerts = [_alert("grad_explosion", 13), _alert("grad_explosion", 14),
              _alert("overfitting", 11, threshold=3.0)]
    out = group_alerts(alerts, grad_clip=1.0)
    assert out[0].startswith("Overfitting")
    assert out[1] == "Gradient spikes from epoch 13, 2 times (clipped to 1, so harmless)"


def test_clipped_spikes_do_not_make_a_running_run_a_problem():
    snap = _snap([0.5, 0.6, 0.7, 0.72, 0.75])
    snap.alerts = [_alert("grad_explosion", 5)]
    snap.grad_clip = 1.0
    assert verdict(snap, NOW).state is State.RUNNING_IMPROVING
    snap.grad_clip = None
    assert verdict(snap, NOW).state is State.RUNNING_PROBLEM


def test_trend_wording_needs_earlier_epochs():
    one = verdict(_snap([0.70]), NOW).headline
    two = verdict(_snap([0.70, 0.90]), NOW).headline
    assert "improving" not in one
    assert ", improving." in two
    assert "over the last" not in two


def test_stalled():
    snap = _snap([0.5, 0.6], last_event_time=NOW - timedelta(minutes=25))
    v = verdict(snap, NOW)
    assert v.state is State.STALLED
    assert v.headline == "No updates since 14:35 (25 min ago)."


def test_epoch_seconds_are_accepted():
    snap = _snap([0.5, 0.6], last_event_time=(NOW - timedelta(seconds=5)).timestamp())
    assert verdict(snap, NOW.timestamp()).state is not State.STALLED


def test_finished_with_test():
    snap = _snap([0.7, 0.8, 0.831, 0.82], planned=4, epoch_time=480.0, ended=True,
                 end_status="completed", test_metric=0.826)
    snap.epochs[2] = EpochPoint(13, None, None, 0.831, 480.0)
    v = verdict(snap, NOW)
    assert v.state is State.FINISHED
    assert v.headline == "Finished in 32 min. Best val QWK 0.831 at epoch 13; test 0.826."


def test_finished_early_stopped_uses_run_end_time():
    snap = _snap([0.7, 0.8, 0.79], ended=True, end_status="early_stopped",
                 early_stopped=True, total_time_s=3900.0)
    v = verdict(snap, NOW)
    assert v.headline.startswith("Finished in 1 h 05 min (early stopped at epoch 3).")


def test_failed_oom():
    snap = _snap([0.5, 0.6], ended=True, end_status="failed",
                 error="torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB")
    v = verdict(snap, NOW)
    assert v.state is State.FAILED
    assert v.tone == "error"
    assert "ran out of memory" in v.headline
    assert "after 2 epochs" in v.headline


def test_failed_generic_and_interrupted():
    err = verdict(_snap([0.5], ended=True, end_status="failed", error="ValueError: bad"), NOW)
    assert err.headline == "Run failed after 1 epoch: ValueError: bad"
    cut = verdict(_snap([0.5], ended=True, end_status="interrupted", error="KeyboardInterrupt"), NOW)
    assert cut.state is State.FAILED
    assert cut.headline == "Run interrupted after 1 epoch."


def test_compare_verdict():
    assert compare_verdict("A", "B", 0.021, 0.004, 0.038) == (
        "A beats B on test QWK by +0.021 (95% CI +0.004 to +0.038)")
    assert compare_verdict("A", "B", -0.021, -0.038, -0.004).startswith("B beats A")
    assert compare_verdict("A", "B", 0.01, -0.01, 0.03).startswith("No significant difference")


# ── Adapters ──────────────────────────────────────────────────────────────────

def _state() -> RunState:
    st = RunState()
    st.apply({"type": "run_start", "time": NOW.timestamp() - 600, "epochs": 4, "dataset": "panda",
              "select_metric": "qwk", "ordinal": True})
    for i, q in enumerate((0.5, 0.6, 0.7), 1):
        st.apply({"type": "epoch_end", "time": NOW.timestamp() - 30 + i, "epoch": i, "epochs": 4,
                  "train": {"loss": 1.0 / i}, "val": {"loss": 1.0, "qwk": q, "f1": 0.1},
                  "epoch_time_s": 100.0})
    st.apply({"type": "alert", "time": NOW.timestamp(), "code": "overfitting", "epoch": 3,
              "threshold": 3.0})
    return st


def test_snapshot_from_state():
    snap = snapshot_from_state(_state())
    assert snap.metric_name == "QWK"
    assert [e.metric for e in snap.epochs] == [0.5, 0.6, 0.7]
    assert snap.planned_epochs == 4
    v = verdict(snap, NOW)
    # The overfitting alert comes while QWK (the selection metric) still improves: informative.
    assert v.state is State.RUNNING_IMPROVING
    assert v.problems[0].startswith("Val loss rising since epoch 1")
    assert v.best_epoch == 3


def test_snapshot_from_state_run_end():
    st = _state()
    st.apply({"type": "run_end", "time": NOW.timestamp(), "status": "completed",
              "total_time_s": 400.0})
    v = verdict(snapshot_from_state(st), NOW)
    assert v.state is State.FINISHED
    assert v.headline.startswith("Finished in 7 min. Best val QWK 0.700 at epoch 3")


@pytest.mark.skipif(not (_LOGS / f"epoch_metrics_{_RUN}.csv").exists(), reason="logs not present")
def test_real_run_from_logs():
    manifest = read_manifest(_LOGS / f"run_{_RUN}.json")
    meta = resolve_meta(manifest=manifest, run_start=None, log_path=None, dataset="panda")
    frame = pd.read_csv(_LOGS / f"epoch_metrics_{_RUN}.csv")
    snap = snapshot_from_frame(frame, meta)
    v = verdict(snap, NOW)
    assert v.state is State.FINISHED
    assert v.best_epoch == 14
    assert v.best_metric == pytest.approx(0.827902)
    assert "Best val QWK 0.828 at epoch 14" in v.headline


def test_snapshot_from_frame_reads_either_epoch_time_column():
    import pandas as pd
    df = pd.DataFrame({"epoch": [1, 2], "val_qwk": [0.5, 0.6], "epoch_time": [30.0, 30.0]})
    snap = snapshot_from_frame(df, metric=QWK)
    assert snap.metric_name == "QWK" and snap.ended and snap.planned_epochs == 2
    assert [e.epoch_time_s for e in snap.epochs] == [30.0, 30.0]
    csv_like = df.rename(columns={"epoch_time": "epoch_time_s"})
    assert snapshot_from_frame(csv_like, metric=QWK).epochs[0].epoch_time_s == 30.0


def test_snapshot_from_frame_of_a_run_still_written_and_of_an_empty_table():
    import pandas as pd
    df = pd.DataFrame({"epoch": [1], "val_f1": [0.4]})
    snap = snapshot_from_frame(df, ended=False, last_event_time=NOW.timestamp() - 5)
    assert not snap.ended and snap.metric_name == "F1"
    assert verdict(snap, NOW).state is State.RUNNING_IMPROVING
    empty = snapshot_from_frame(pd.DataFrame(), ended=False)
    assert empty.epochs == [] and verdict(empty, NOW).state is State.NO_DATA


def test_overfitting_while_the_selection_metric_improves_is_informative():
    # PANDA (docs/estudio_capas.md): val loss rises from epoch 5 while QWK keeps improving.
    alerts = [_alert("overfitting", 7, threshold=3.0)]
    v = verdict(_snap([0.5, 0.6, 0.7, 0.72, 0.75, 0.78, 0.8], alerts=alerts), NOW)
    assert v.state is State.RUNNING_IMPROVING
    assert v.problems == ("Val loss rising since epoch 5 while the selection metric still "
                          "improves (best at epoch 7); the kept checkpoint is not affected",)


def test_overfitting_after_the_best_epoch_is_still_a_problem():
    alerts = [_alert("overfitting", 7, threshold=3.0)]
    v = verdict(_snap([0.5, 0.6, 0.8, 0.7, 0.7, 0.69, 0.68], alerts=alerts), NOW)
    assert v.state is State.RUNNING_PROBLEM
    assert v.problems[0].startswith("Overfitting since epoch 5")
    assert group_alerts(alerts, best_epoch=3)[0].startswith("Overfitting")
    assert group_alerts(alerts, best_epoch=6)[0].startswith("Val loss rising")
    # A best at the very epoch the rise began improved nothing after it.
    assert group_alerts(alerts, best_epoch=5)[0].startswith("Overfitting")


def test_a_later_real_overfitting_is_not_hidden_by_an_earlier_harmless_one():
    # Best at 7: the alert at 7 (rise from 5) is harmless, the one at 12 (rise from 10) is not.
    alerts = [_alert("overfitting", 7, threshold=3.0), _alert("overfitting", 12, threshold=3.0)]
    out = group_alerts(alerts, best_epoch=7)
    assert out == ["Overfitting since epoch 10 (val loss up 3 epochs while train loss falls)"]
    assert group_alerts(alerts, best_epoch=11)[0].startswith("Val loss rising since epoch 5")


def test_rise_start_with_a_fractional_or_missing_threshold_is_the_alert_epoch():
    alerts = [_alert("overfitting", 4, threshold=0.5)]
    assert group_alerts(alerts)[0].startswith("Overfitting since epoch 4")
    assert group_alerts(alerts, best_epoch=5)[0].startswith("Val loss rising since epoch 4")
    assert not group_alerts(alerts, best_epoch=4)[0].startswith("Val loss rising")


def _loss_snap(val_losses, metric_best_epoch, alerts) -> RunSnapshot:
    """Run whose selection metric rises until ``metric_best_epoch``; the val loss is given."""
    eps = [EpochPoint(i + 1, 1.0 / (i + 1), v, 0.5 + 0.01 * min(i + 1, metric_best_epoch), 60.0)
           for i, v in enumerate(val_losses)]
    return RunSnapshot(epochs=eps, metric_name="QWK", planned_epochs=len(eps), alerts=alerts,
                       ended=True, end_status="completed", last_event_time=NOW - timedelta(seconds=10))


# ViT-B of 29/11 (logs/.../29112026_223539): minimum at epoch 5, epochs 6-8 above it but noisy, so
# the alert (3 rises in a row) only fires at epoch 11, which puts the naive start at epoch 9.
_VIT_B_LOSS = [1.209, 1.185, 0.987, 1.103, 0.985, 1.107, 1.188, 1.155, 1.546, 2.028, 2.369, 2.594]


def test_loss_rise_starts_after_the_minimum_not_at_the_threshold():
    snap = _loss_snap(_VIT_B_LOSS, 12, [_alert("overfitting", 11, threshold=3.0)])
    assert loss_rise_from(snap) == 6
    v = verdict(snap, NOW)
    assert v.loss_rise_from == 6
    assert v.problems[0].startswith("Val loss rising since epoch 6 while")


def test_loss_rise_keeps_the_threshold_start_when_the_loss_only_just_turned():
    # Minimum right before the rise: both ways of counting give epoch 9.
    snap = _loss_snap([1.0, 0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.5, 0.6, 0.7],
                      12, [_alert("overfitting", 12, threshold=3.0)])
    assert loss_rise_from(snap) == 10


def test_loss_rise_ignores_an_isolated_spike_within_the_noise():
    # ViT-B of 27/11 10:45: 1.016 at epoch 5 is 4 % above the minimum (0.979 at epoch 3), noise
    # in PANDA (3-7 %), so the rise starts after epoch 7 (1.010), not at epoch 4.
    snap = _loss_snap([1.239, 1.175, 0.979, 1.117, 1.016, 1.026, 1.010, 1.118, 1.667, 1.760, 2.019],
                      11, [_alert("overfitting", 10, threshold=3.0)])
    assert loss_rise_from(snap) == 8


def test_a_rearmed_overfitting_alert_does_not_inherit_the_first_rise():
    # Minimum at epoch 3, alerts at 6 and 11, best QWK at 7: the second rise starts at 9 (its own
    # threshold start; its own minimum is epoch 9), not at 4, and after the best it is overfitting.
    loss = [1.0, 0.9, 0.8, 0.9, 1.0, 1.1, 1.0, 0.95, 0.9, 1.0, 1.2, 1.4]
    alerts = [_alert("overfitting", 6, threshold=3.0), _alert("overfitting", 11, threshold=3.0)]
    snap = _loss_snap(loss, 7, alerts)
    out = _with_rise_from(snap)
    assert [_rise_start(a) for a in out] == [4, 9]
    assert verdict(snap, NOW).problems[0].startswith("Overfitting since epoch 9")


def test_the_level_keeps_the_threshold_start_whatever_the_curve_says():
    # Best at 7, threshold start 9 (alert at 11): serious, even if the curve puts the rise at 6.
    snap = _loss_snap(_VIT_B_LOSS, 7, [_alert("overfitting", 11, threshold=3.0)])
    assert loss_rise_from(snap) == 6
    assert problem_levels(snap) == ["serious"]
    assert verdict(snap, NOW).problems[0].startswith("Overfitting since epoch 6")


def test_problem_levels_tell_serious_from_informative():
    # Overfitting after the best epoch is serious; clipped spikes and the update ratio are notes.
    alerts = [_alert("overfitting", 7, threshold=3.0), _alert("grad_explosion", 7),
              _alert("update_ratio_out_of_range", 7, group="norm")]
    snap = _snap([0.5, 0.6, 0.8, 0.7, 0.7, 0.69, 0.68], alerts=alerts)
    snap.grad_clip = 1.0
    v = verdict(snap, NOW)
    levels = problem_levels(snap)
    assert len(levels) == len(v.problems) == 3
    assert levels[0] == "serious" and v.problems[0].startswith("Overfitting")
    assert set(levels[1:]) == {"info"}


def test_overfitting_while_the_metric_still_improves_is_informative():
    alerts = [_alert("overfitting", 7, threshold=3.0), _alert("nan_loss", 2)]
    snap = _snap([0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9], alerts=alerts)
    assert problem_levels(snap) == ["serious", "info"]  # NaN first; the harmless overfit last


def test_unclipped_gradient_spikes_are_serious():
    snap = _snap([0.5, 0.6], alerts=[_alert("grad_explosion", 2)])
    assert problem_levels(snap) == ["serious"]


# ── Data audit of the web v2 (fix/web-datos) ────────────────────────────────

def _finished_snap(n, planned, **kw):
    return _snap([0.5 + 0.01 * i for i in range(n)], planned=planned, ended=True,
                 end_status="early_stopped", early_stopped=True, **kw)


def test_early_stop_on_the_last_planned_epoch_is_a_completed_run():
    v = verdict(_finished_snap(15, 15), NOW)
    assert "early stopped" not in v.headline
    cut = verdict(_finished_snap(12, 15), NOW)
    assert "early stopped at epoch 12" in cut.headline


def test_vit_b_divergence_that_the_metric_survived_is_informative():
    # logs 29112026_223539: QWK peaks at epoch 14, val loss diverges at 10 and overfits from 9.
    qwk = [0.70, 0.71, 0.77, 0.76, 0.79, 0.80, 0.80, 0.80, 0.806, 0.804, 0.810, 0.819, 0.819,
           0.828, 0.816]
    alerts = [_alert("loss_divergence", 10, value=2.03, threshold=1.97),
              _alert("overfitting", 11, threshold=3.0)]
    v = verdict(_snap(qwk, alerts=alerts, ended=True, end_status="completed"), NOW)
    assert v.levels == ("info",)
    # One sentence for the two alerts of the same rise.
    assert v.problems == (
        "Validation loss rose from epoch 9 and diverged at epoch 10, while the selection metric "
        "kept improving (best at epoch 14); the kept checkpoint is not affected",)


def test_divergence_after_the_best_epoch_is_still_serious():
    alerts = [_alert("loss_divergence", 10)]
    v = verdict(_snap([0.5, 0.6, 0.7, 0.8, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7], alerts=alerts), NOW)
    assert v.levels == ("serious",)
    assert v.problems[0] == "Validation loss diverged at epoch 10"


def test_best_at_the_start_of_the_rise_is_not_still_improving():
    # Kaggle ViT-S 23112026_222556: the rise starts at 7, QWK peaks at 7 and never beats it.
    qwk = [0.59, 0.68, 0.72, 0.77, 0.75, 0.79, 0.80, 0.77, 0.77, 0.78, 0.80, 0.797]
    v = verdict(_snap(qwk, alerts=[_alert("overfitting", 9, threshold=3.0)]), NOW)
    assert v.levels == ("serious",)
    assert v.problems[0].startswith("Overfitting since epoch 7")


def test_repeated_alert_over_several_epochs_says_where_it_starts_and_ends():
    alerts = [_alert("update_ratio_out_of_range", e) for e in (1, 1, 2, 3, 6)]
    out = group_alerts(alerts)
    assert out == ["Update/weight ratio out of range from epoch 1 to 6 (5 times)"]
    same = [_alert("update_ratio_out_of_range", 1)] * 2
    assert group_alerts(same) == ["Update/weight ratio out of range at epoch 1 (2 times)"]


def test_a_collapsed_attention_is_serious_and_counted_by_blocks():
    alerts = [_alert("attention_uniform", 1, group=f"blocks.{i}") for i in (9, 10, 11, 11)]
    snap = _snap([0.6, 0.5], alerts=[*alerts, _alert("units_off", 2, group="blocks.9.mlp.act")])
    assert verdict(snap, NOW).state is State.RUNNING_PROBLEM
    assert problem_levels(snap) == ["serious", "info"]
    assert group_alerts(snap.alerts) == [
        "The attention became uniform in 3 parts of the network, from epoch 1",
        "Almost all the neurons are silent in 1 part of the network, from epoch 2"]
