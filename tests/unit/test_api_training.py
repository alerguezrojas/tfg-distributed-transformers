"""Pestañas Training y Log de la API (src/api/training.py) y refresco de un run en curso."""
from __future__ import annotations

import json
import os
import time

import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import ROOT, create_app  # noqa: E402
from src.api.training import MAX_POINTS, NEEDS_PACE, NEEDS_SYSTEM, _pace, _thin  # noqa: E402

STAMP = "02122026_090000"
FOLDER = ("logs", "local", "medmnist_breast", "single", "vit_tiny_patch16_224")


def _ev(type_, t=1_800_000_000.0, **fields):
    return {"v": 1, "type": type_, "time": t, **fields}


def _epoch(ep, n=3):
    return _ev("epoch_end", epoch=ep, epochs=n, epoch_time_s=10.0 + ep,
               train={"loss": 1.0 / ep, "samples_per_s": 100.0 * ep, "data_wait_frac": 0.05},
               val={"loss": 1.1 / ep, "auc": 0.5 + 0.1 * ep}, best=0.5 + 0.1 * ep, is_best=True)


def _gpu(t, util, mem, power, temp=50):
    return _ev("system", t, gpus=[{"index": 0, "name": "Tesla V100", "util_pct": util,
                                   "mem_used_mb": mem, "mem_total_mb": 1000.0, "power_w": power,
                                   "temp_c": temp, "sm_clock_mhz": 1200}],
               cpu_pct=10.0, ram_used_pct=20.0, proc_cpu_pct=100.0, proc_rss_mb=2000.0)


def _write(root, events, log="Iniciando entrenamiento\n", stamp=STAMP):
    folder = root.joinpath(*FOLDER)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"train_{stamp}.log").write_text(log, encoding="utf-8")
    path = folder / f"events_{stamp}.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return folder, path


def _start(n=3):
    return _ev("run_start", run_id=STAMP, dataset="medmnist_breast", task="binary", ordinal=False,
               classes=["malignant"], model="vit_tiny_patch16_224", mode="single", world_size=1,
               select_metric="auc", epochs=n, config={"training": {"epochs": n}})


def _client(root):
    return TestClient(create_app(root, dist=root / "no-dist"), base_url="http://127.0.0.1")


@pytest.fixture
def full(tmp_path):
    """A finished run with per-batch pace, system samples and an anomaly in its log."""
    evs = [_start(), _ev("epoch_start", epoch=1, epochs=3)]
    evs += [_ev("batch", epoch=1, batch=b, n_batches=10,
                metrics={"batch_loss": 0.5, "samples_per_s": 100.0 + b, "step_time_s": 0.1 * b,
                         "data_time_s": 0.01})
            for b in (2, 4, 6, 8, 10)]
    evs += [_epoch(e) for e in (1, 2, 3)]
    evs += [_gpu(1_800_000_000.0 + 2 * i, util=10 * (i + 1), mem=100.0 * (i + 1), power=100.0)
            for i in range(4)]
    evs.append(_ev("run_end", status="completed", total_time_s=40.0))
    _write(tmp_path, evs, log="Iniciando\nEpoch 1/3\nWARNING gradiente EXPLODE en blocks.0\nfin\n")
    return _client(tmp_path)


@pytest.fixture
def bare(tmp_path):
    """A finished run with only epoch events: no batches, no system samples."""
    evs = [_start(), *[_epoch(e) for e in (1, 2, 3)], _ev("run_end", status="completed", total_time_s=40.0)]
    _write(tmp_path, [{**e, "train": {"loss": 1.0}} if e["type"] == "epoch_end" else e for e in evs])
    return _client(tmp_path)


# ── Training ───────────────────────────────────────────────────────────────────────────────

def test_pace_per_epoch_and_per_batch(full):
    d = full.get(f"/api/runs/{STAMP}/training").json()
    pace = d["pace"]
    assert d["run_id"] == STAMP and d["live"] is False and pace["available"]
    assert pace["epochs"]["epochs"] == [1, 2, 3]
    assert pace["epochs"]["time_s"] == pytest.approx([11.0, 12.0, 13.0])
    assert pace["epochs"]["samples_per_s"] == pytest.approx([100.0, 200.0, 300.0])
    b = pace["batches"]
    assert b["n_events"] == 5 and b["progress"] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert b["step_time_s"] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    k = pace["kpis"]
    assert k["mean_samples_per_s"] == pytest.approx(106.0)             # mean of the batch values
    assert k["median_step_ms"] == pytest.approx(600.0) and k["data_wait_frac"] == pytest.approx(0.05)
    assert pace["diagnosis"]["level"] == "ok" and pace["batch_hint"] == ""


def test_pace_phases_none_in_an_old_run_and_series_in_a_new_one(full, tmp_path_factory):
    # `full` predates the split: the five series exist and are all None.
    b = full.get(f"/api/runs/{STAMP}/training").json()["pace"]["batches"]
    for k in ("prep", "fwd", "bwd", "opt", "other"):
        assert b[f"{k}_time_s"] == [None] * 5
    root = tmp_path_factory.mktemp("phases")
    phases = {"prep_time_s": 0.01, "fwd_time_s": 0.02, "bwd_time_s": 0.04, "opt_time_s": 0.0,
              "other_time_s": 0.03}
    evs = [_start(), _ev("epoch_start", epoch=1, epochs=1)]
    evs += [_ev("batch", epoch=1, batch=i, n_batches=2,
                metrics={"samples_per_s": 90.0, "step_time_s": 0.1, "data_time_s": 0.01, **phases})
            for i in (1, 2)]
    evs += [_epoch(1), _ev("run_end", status="completed", total_time_s=5.0)]
    _write(root, evs)
    b = _client(root).get(f"/api/runs/{STAMP}/training").json()["pace"]["batches"]
    assert b["bwd_time_s"] == pytest.approx([0.04, 0.04]) and b["opt_time_s"] == [0.0, 0.0]


def test_system_series_and_summary(full):
    s = full.get(f"/api/runs/{STAMP}/training").json()["system"]
    assert s["available"] and s["n_samples"] == 4 and s["thinned"] is False
    g = s["gpus"][0]
    assert g["name"] == "Tesla V100" and g["mem_total_mb"] == 1000.0
    assert g["t_s"] == pytest.approx([0, 2, 4, 6]) and g["util_pct"] == pytest.approx([10, 20, 30, 40])
    sm = s["summary"][0]
    assert sm["util_mean_pct"] == pytest.approx(25.0) and sm["util_peak_pct"] == 40
    assert sm["mem_peak_mb"] == 400.0 and sm["power_mean_w"] == 100.0
    assert sm["energy_wh"] == pytest.approx(100.0 * 6 / 3600)          # 100 W for 6 s
    assert s["total_energy_wh"] == pytest.approx(sm["energy_wh"]) and s["mean_total_power_w"] == 100.0
    assert s["host"]["cpu_pct"] == [10.0] * 4 and s["host"]["proc_rss_mb"][0] == 2000.0


def test_views_without_data_say_what_produces_them(bare):
    d = bare.get(f"/api/runs/{STAMP}/training").json()
    assert d["system"]["available"] is False and d["system"]["needs"] == NEEDS_SYSTEM
    assert d["system"]["gpus"] == [] and d["system"]["host"] is None
    pace = d["pace"]
    assert pace["available"] and pace["batches"] is None and "batch-monitor" in pace["batch_hint"]
    assert pace["epochs"]["time_s"] == pytest.approx([11.0, 12.0, 13.0])
    assert pace["epochs"]["samples_per_s"] == [None, None, None]
    assert pace["diagnosis"]["level"] == "none"
    assert d["curves"]["available"] and d["curves"]["epochs"] == [1, 2, 3] and d["curves"]["lr"] is None


def test_pace_unavailable_without_times_or_batches(tmp_path):
    _write(tmp_path, [_start(), _ev("epoch_start", epoch=1, epochs=3)])
    d = _client(tmp_path).get(f"/api/runs/{STAMP}/training").json()
    assert d["pace"]["available"] is False and d["pace"]["needs"] == NEEDS_PACE
    assert d["curves"]["available"] is False and d["curves"]["epochs"] == []


def test_long_system_series_are_thinned_but_summarised_whole(tmp_path):
    n = 3 * MAX_POINTS
    evs = [_start(), _epoch(1)] + [_gpu(1_800_000_000.0 + i, util=i % 100, mem=1.0, power=50.0)
                                   for i in range(n)]
    _write(tmp_path, evs)
    s = _client(tmp_path).get(f"/api/runs/{STAMP}/training").json()["system"]
    assert s["n_samples"] == n and s["thinned"] is True
    g = s["gpus"][0]
    assert len(g["t_s"]) <= MAX_POINTS and g["t_s"][0] == 0 and g["t_s"][-1] == n - 1
    assert s["summary"][0]["util_peak_pct"] == 99 and s["host"] and len(s["host"]["t_s"]) <= MAX_POINTS


def test_thin_keeps_the_ends_and_never_exceeds_the_limit():
    assert _thin(5, 10) == [0, 1, 2, 3, 4]
    idx = _thin(10_000, 600)
    assert len(idx) <= 600 and idx[0] == 0 and idx[-1] == 9_999 and idx == sorted(set(idx))


def test_lr_per_epoch_when_the_table_has_it(tmp_path):
    folder, _ = _write(tmp_path, [_start(), *[_epoch(e) for e in (1, 2, 3)]])
    (folder / f"epoch_metrics_{STAMP}.csv").write_text(
        "epoch,train_loss,val_loss,val_auc,lr\n1,1.0,1.1,0.6,0.001\n2,0.5,0.55,0.7,0.0005\n"
        "3,0.3,0.4,0.8,0.0001\n", encoding="utf-8")
    d = _client(tmp_path).get(f"/api/runs/{STAMP}/training").json()
    assert d["curves"]["lr"] == pytest.approx([0.001, 0.0005, 0.0001])


def test_training_of_an_unknown_run_is_404(full):
    assert full.get("/api/runs/99999999_999999/training").status_code == 404
    assert full.get("/api/runs/..%2fx/training").status_code == 404


# ── Log ────────────────────────────────────────────────────────────────────────────────────

def test_log_tail_total_and_anomalies(full):
    d = full.get(f"/api/runs/{STAMP}/log").json()
    assert d["available"] and d["name"] == f"train_{STAMP}.log"
    assert d["lines"][0] == "Iniciando" and d["total_lines"] == 4 and d["truncated"] is False
    assert d["first_line"] == 1 and d["anomalies"] == ["WARNING gradiente EXPLODE en blocks.0"]
    assert d["n_anomalies"] == 1 and d["size_bytes"] > 0


def test_log_returns_only_the_last_lines_and_says_so(tmp_path):
    _write(tmp_path, [_start()], log="".join(f"line {i}\n" for i in range(1, 101)))
    c = _client(tmp_path)
    d = c.get(f"/api/runs/{STAMP}/log?lines=10").json()
    assert d["lines"] == [f"line {i}" for i in range(91, 101)]
    assert d["total_lines"] == 100 and d["first_line"] == 91 and d["truncated"] is True
    assert c.get(f"/api/runs/{STAMP}/log?lines=0").status_code == 422
    assert c.get(f"/api/runs/{STAMP}/log?lines=999999").status_code == 422


def test_log_over_the_size_limit_is_not_read(tmp_path, monkeypatch):
    _write(tmp_path, [_start()], log="x" * 5000 + "\n")
    monkeypatch.setenv("PARAVIT_WEB_MAX_BYTES", "1000")
    d = _client(tmp_path).get(f"/api/runs/{STAMP}/log").json()
    assert d["available"] is False and d["lines"] == [] and "too large" in d["note"]


def test_one_enormous_line_is_cut(tmp_path):
    _write(tmp_path, [_start()], log="a" * 100_000 + "\nfin\n")
    d = _client(tmp_path).get(f"/api/runs/{STAMP}/log").json()
    assert len(d["lines"][0]) == 4000 and d["lines"][1] == "fin"


def test_the_log_flags_its_anomalies(tmp_path):
    lines = ["ok", "gradiente explosivo", "  OOM when allocating  ", "VANISH", "todo bien"]
    _write(tmp_path, [_start()], log="\n".join(lines) + "\n")
    d = _client(tmp_path).get(f"/api/runs/{STAMP}/log").json()
    assert d["anomalies"] == ["gradiente explosivo", "OOM when allocating", "VANISH"]
    assert d["n_anomalies"] == 3


def test_log_of_an_unknown_run_is_404(full):
    assert full.get("/api/runs/99999999_999999/log").status_code == 404
    assert full.get("/api/runs/..%2f..%2fetc%2fpasswd/log").status_code == 404


# ── A run in progress ──────────────────────────────────────────────────────────────────────

def test_a_growing_run_is_never_served_frozen(tmp_path):
    """The events file grows between two calls (with the same mtime, as on a coarse clock): every
    endpoint must show the new epoch, the new samples and the new log lines."""
    evs = [_start(), _ev("epoch_start", epoch=1, epochs=3),
           _ev("batch", epoch=1, batch=5, n_batches=10, metrics={"samples_per_s": 90.0, "step_time_s": 0.1}),
           _epoch(1), _ev("epoch_start", epoch=2, epochs=3),
           _ev("batch", epoch=2, batch=3, n_batches=10, metrics={"samples_per_s": 95.0, "step_time_s": 0.1}),
           _gpu(1_800_000_000.0, 10, 100.0, 80.0)]
    folder, events = _write(tmp_path, evs)
    log = folder / f"train_{STAMP}.log"
    c = _client(tmp_path)
    mtime = time.time()
    for p in (events, log):
        os.utime(p, (mtime, mtime))

    first = c.get(f"/api/runs/{STAMP}").json()
    assert first["run"]["state"] == "running" and first["run"]["epochs_done"] == 1
    assert first["live"] == {"epoch": 2, "epochs": 3, "batch": 3, "n_batches": 10}
    assert [x["epoch"] for x in first["curves"]] == [1]
    t1 = c.get(f"/api/runs/{STAMP}/training").json()
    assert t1["live"] is True and len(t1["system"]["gpus"][0]["t_s"]) == 1
    assert t1["pace"]["batches"]["n_events"] == 2
    assert c.get(f"/api/runs/{STAMP}/log").json()["total_lines"] == 1

    more = [_ev("batch", epoch=2, batch=9, n_batches=10, metrics={"samples_per_s": 99.0, "step_time_s": 0.1}),
            _epoch(2), _ev("epoch_start", epoch=3, epochs=3), _gpu(1_800_000_005.0, 20, 200.0, 90.0)]
    with events.open("a", encoding="utf-8") as fh:
        fh.writelines(json.dumps(e) + "\n" for e in more)
    with log.open("a", encoding="utf-8") as fh:
        fh.write("Epoch 2/3 listo\n")
    for p in (events, log):
        os.utime(p, (mtime, mtime))                 # same timestamp: only the size tells

    second = c.get(f"/api/runs/{STAMP}").json()
    assert second["run"]["epochs_done"] == 2                       # the cached summary was refreshed
    assert [x["epoch"] for x in second["curves"]] == [1, 2]
    assert second["live"]["epoch"] == 3 and second["live"]["batch"] is None   # no batch of epoch 3 yet
    t2 = c.get(f"/api/runs/{STAMP}/training").json()
    assert len(t2["system"]["gpus"][0]["t_s"]) == 2 and t2["pace"]["batches"]["n_events"] == 3
    assert t2["pace"]["epochs"]["epochs"] == [1, 2]
    assert c.get(f"/api/runs/{STAMP}/log").json()["lines"][-1] == "Epoch 2/3 listo"


def test_a_finished_run_has_no_live_block(full):
    assert full.get(f"/api/runs/{STAMP}").json()["live"] is None


def test_api_answers_are_not_cacheable(full):
    for path in ("/api/runs", f"/api/runs/{STAMP}", f"/api/runs/{STAMP}/training", f"/api/runs/{STAMP}/log"):
        assert full.get(path).headers["Cache-Control"] == "no-store"


# ── Real runs (skipped when the checkout has no events files: they are not committed) ──────

REAL = ROOT / "logs" / "verode" / "panda" / "single" / "vit_base_patch16_224.augreg2_in21k_ft_in1k"


@pytest.mark.skipif(not (REAL / "events_29112026_223539.jsonl").exists(), reason="events are not committed")
def test_real_run_with_system_samples():
    c = TestClient(create_app(ROOT, dist=ROOT / "no-dist"), base_url="http://127.0.0.1")
    d = c.get("/api/runs/29112026_223539/training").json()
    assert d["system"]["available"] and d["system"]["n_samples"] == 622
    assert d["system"]["gpus"][0]["name"] == "Tesla V100-PCIE-32GB"
    assert d["pace"]["epochs"]["time_s"][:2] == pytest.approx([211.43534183502197, 193.28], abs=0.01)
    assert d["pace"]["epochs"]["samples_per_s"][0] == pytest.approx(38.09246363677783)


def test_an_older_run_with_its_batch_table_is_not_asked_for_the_batch_monitor():
    frame = pd.DataFrame({"epoch": [1], "epoch_time": [10.0]})
    assert "batch-monitor" in _pace(None, frame).batch_hint
    assert _pace(None, frame, batch_table=True).batch_hint == ""
