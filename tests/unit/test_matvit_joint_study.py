"""scripts/matvit_joint_study.py: lectura de los runs y época conjunta a partir de lo medido."""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import matvit_joint_study as mjs  # noqa: E402
from src.models.elastic import FFN_WIDTHS, width_at  # noqa: E402

FFN12, FFN25 = 0.125, 0.25


def _events(path: Path, *, precision="amp", start=1000.0, completed=True, run_id="r1", seed=42,
            epochs=2, train_s=10.0, power=(100.0, 200.0)) -> list[dict]:
    events = [{"type": "run_start", "time": start, "run_id": run_id,
               "config": {"training": {"precision": precision, "batch_size": 128, "seed": seed}}}]
    t = start
    for e in range(1, epochs + 1):
        events.append({"type": "epoch_start", "time": t, "epoch": e})
        events.append({"type": "system", "time": t + 1, "gpus": [{"power_w": power[0]}]})
        events.append({"type": "system", "time": t + train_s - 1, "gpus": [{"power_w": power[1]}]})
        # Muestra durante la validación: no cuenta en la potencia del entrenamiento.
        events.append({"type": "system", "time": t + train_s + 2, "gpus": [{"power_w": 999.0}]})
        events.append({"type": "epoch_end", "time": t + train_s + 3, "epoch": e, "best": 0.9 + e / 100,
                       "train": {"time": train_s, "samples_per_s": 700.0, "data_wait_frac": 0.01,
                                 "gpu_peak_alloc_mb": 2048.0}})
        t += train_s + 4
    if completed:
        events.append({"type": "run_end", "time": t, "status": "completed"})
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return events


def test_width_counts_cover_every_step_and_follow_the_draw():
    counts = mjs.width_counts(2, 100)
    assert sum(counts.values()) == 100
    assert set(counts) <= set(FFN_WIDTHS)
    expected = sum(1 for s in range(100, 200) if width_at(s) == FFN25)
    assert counts[FFN25] == expected


def test_width_counts_of_the_real_pathmnist_run():
    # Run 19122026_125929 (3060 Ti): 704 pasos por época; el checkpoint guarda 3520 pasos.
    assert dict(mjs.width_counts(1, 704)) == {1.0: 170, FFN12: 195, 0.5: 168, FFN25: 171}


def test_steps_per_epoch_keeps_the_last_partial_batch(tmp_path):
    log = tmp_path / "train_x.log"
    log.write_text("2026 [INFO ] Configuración: modelo=m | batch=128/GPU | train=89996 | val=10004\n",
                   encoding="utf-8")
    assert mjs.steps_per_epoch(log, 128) == 704
    log.write_text("sin la línea\n", encoding="utf-8")
    with pytest.raises(ValueError):
        mjs.steps_per_epoch(log, 128)


def test_parse_run_averages_power_only_while_training(tmp_path):
    events = _events(tmp_path / "events_a.jsonl")
    run = mjs.parse_run("m", events, steps=10)
    assert len(run.epochs) == 2
    assert run.epochs[0].power_w == pytest.approx(150.0)
    # 2048 MiB de los eventos = 2,147 GB decimales, la unidad del predictor.
    assert run.epochs[0].peak_gb == pytest.approx(2048 * 1024 ** 2 / 1e9)
    assert run.best == pytest.approx(0.92)
    assert run.step_s == pytest.approx(1.0)


def test_latest_events_skips_fp32_unfinished_and_other_seeds(tmp_path):
    _events(tmp_path / "events_old.jsonl", start=1000.0, run_id="old")
    _events(tmp_path / "events_fp32.jsonl", start=2000.0, precision="fp32")
    _events(tmp_path / "events_cut.jsonl", start=3000.0, completed=False)
    _events(tmp_path / "events_s43.jsonl", start=4000.0, seed=43)
    assert mjs.latest_events(tmp_path).name == "events_old.jsonl"
    assert mjs.latest_events(tmp_path, 43).name == "events_s43.jsonl"
    assert mjs.latest_events(tmp_path / "nada") is None


def test_test_metrics_reads_the_aggregate_line_of_the_run_csv(tmp_path):
    (tmp_path / "ffn25_test_r1.csv").write_text(
        "class_idx,class_name,f1,precision,recall\n0,a,0.9,0.9,0.9\n\n"
        "# aggregate,loss=0.2,f1_t05=0.8800,accuracy=0.9000,precision=0.9,recall=0.9,auc=0.9900\n",
        encoding="utf-8")
    got = mjs.test_metrics(tmp_path, "r1", FFN25)
    assert got == {"accuracy": 0.9, "f1": 0.88, "auc": 0.99}
    assert mjs.test_metrics(tmp_path, "r1") == {}
    assert mjs.test_metrics(tmp_path, "r2", FFN25) == {}


def test_paired_differences_match_joint_and_standalone_of_the_same_seed():
    def row(seed, kind, width, acc):
        return {"seed": seed, "kind": kind, "width": width, "test_accuracy": acc}
    rows = [row(42, mjs.STANDALONE_KIND, FFN12, 0.80), row(42, mjs.JOINT_KIND, FFN12, 0.78),
            row(43, mjs.STANDALONE_KIND, FFN12, 0.70), row(43, mjs.JOINT_KIND, FFN12, 0.75),
            row(43, mjs.JOINT_KIND, 1.0, 0.9),          # sin su independiente: no cuenta
            row(42, "conjunto_desde_medidas", "", "")]
    got = mjs.paired_differences(rows)
    assert list(got) == [FFN12]
    assert got[FFN12] == pytest.approx([-0.02, 0.05])


def test_joint_from_measured_is_counts_times_standalone_step_plus_inactive(tmp_path):
    steps = 50
    joint = mjs.Run("j", "r", steps, [mjs.Epoch(1.0, 1, 0, 1, 1)] * 2)
    standalone = {w: mjs.Run(str(w), "r", steps, [mjs.Epoch(steps * w, 1, 0, 1, 1)])
                  for w in FFN_WIDTHS}
    extra = {w: 0.01 for w in FFN_WIDTHS}
    got = mjs.joint_from_measured(joint, standalone, extra)
    for e, value in enumerate(got, start=1):
        counts = mjs.width_counts(e, steps)
        assert value == pytest.approx(sum(n * (w + 0.01) for w, n in counts.items()))


def test_err_pct_and_format():
    assert mjs.err_pct(110.0, 100.0) == pytest.approx(10.0)
    assert math.isnan(mjs.err_pct(1.0, 0.0))
    assert mjs._fmt(math.nan) == ""
    assert mjs._fmt("") == ""
    assert mjs._fmt(1.23456, 2) == "1.23"
