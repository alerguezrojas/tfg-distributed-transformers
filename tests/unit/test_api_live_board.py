"""Lo que se está ejecutando ahora (src/api/live_board.py y la ruta /api/live)."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import live_board  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.api.service import RunStore  # noqa: E402
from src.jobs import runner  # noqa: E402
from src.jobs.wrap import EXIT_FILE, JOB_FILE  # noqa: E402

NOW = time.time()
HOUR = 3600.0


def _ev(kind: str, t: float, **fields) -> dict:
    return {"v": 1, "type": kind, "time": t, **fields}


def _run(root: Path, stamp: str, events: list[dict], *, written: float | None = None,
         model: str = "vit_tiny_patch16_224", env: str = "local") -> None:
    folder = root / "logs" / env / "toydata" / "single" / model
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"train_{stamp}.log"
    ev = folder / f"events_{stamp}.jsonl"
    log.write_text("Iniciando entrenamiento\n", encoding="utf-8")
    ev.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    if written is not None:
        for p in (log, ev):
            os.utime(p, (written, written))


def _start(t: float, epochs: int = 4) -> list[dict]:
    return [_ev("run_start", t, dataset="toydata", task="multiclass", classes=["a", "b"],
                model="vit_tiny_patch16_224", mode="single", world_size=1, select_metric="f1",
                epochs=epochs)]


def _epoch(t: float, epoch: int, f1: float, epochs: int = 4) -> list[dict]:
    return [_ev("epoch_start", t, epoch=epoch, epochs=epochs),
            _ev("epoch_end", t + 10, epoch=epoch, epochs=epochs, epoch_time_s=10.0,
                train={"loss": 1.0, "samples_per_s": 250.0}, val={"loss": 1.0, "f1": f1},
                best=f1, is_best=True)]


def _job(root: Path, job_id: str, started: float, *, exit_code: int | None = None,
         run_stamp: str | None = None) -> None:
    folder = root / "jobs" / job_id
    folder.mkdir(parents=True)
    record = runner.JobRecord(id=job_id, command=["python", "-m", "src.cli", "train"], pid=0, pgid=0,
                              gpus=[0], started=started, user="u", git=None, run_stamp=run_stamp,
                              spec={"strategy": "single", "config": "configs/x.yaml",
                                    "model": "vit_tiny_patch16_224"})
    (folder / JOB_FILE).write_text(json.dumps(asdict(record)))
    (folder / runner.LOG_FILE).write_text("x\n")
    if exit_code is not None:
        (folder / EXIT_FILE).write_text(json.dumps({"exit_code": exit_code}))


@pytest.fixture(autouse=True)
def _job_status(monkeypatch):
    """No real processes: a job is running until it has an exit file."""
    def status(job_id, jobs_dir=None):
        done = runner.exit_info(job_id, jobs_dir)
        if done is None:
            return runner.RUNNING
        return runner.FINISHED if done.get("exit_code") == 0 else runner.FAILED
    monkeypatch.setattr(runner, "status", status)


def _board(root: Path):
    return live_board.board(RunStore(root), root / "jobs", root / "logs", now=NOW)


def test_a_running_run_comes_with_its_progress_gpus_rate_and_alerts(tmp_path):
    t0 = NOW - 60
    events = _start(t0) + _epoch(t0, 1, 0.5) + [
        _ev("epoch_start", NOW - 30, epoch=2, epochs=4),
        _ev("batch", NOW - 20, epoch=2, batch=40, n_batches=100,
            metrics={"batch_loss": 0.9, "samples_per_s": 312.5}),
        _ev("system", NOW - 15, gpus=[{"name": "RTX", "util_pct": 97, "mem_used_mb": 5000,
                                        "mem_total_mb": 8192, "power_w": 180, "temp_c": 66}]),
        _ev("alert", NOW - 12, level="warning", code="dataloader_bound", message="waits", epoch=1),
        _ev("alert", NOW - 10, level="critical", code="nan_loss", message="loss is NaN", epoch=2),
    ]
    _run(tmp_path, "20122026_100000", events)
    b = _board(tmp_path)
    assert [i.run.id for i in b.active] == ["20122026_100000"] and not b.ended and not b.jobs
    item = b.active[0]
    assert item.run.state == "running" and item.run.best_val == pytest.approx(0.5)
    assert (item.progress.epoch, item.progress.epochs, item.progress.batch,
            item.progress.n_batches) == (2, 4, 40, 100)
    assert item.samples_per_s == pytest.approx(312.5)          # the latest batch, not the epoch
    assert item.started_at == pytest.approx(t0) and item.last_event_at == pytest.approx(NOW - 10)
    assert item.gpus[0].util_pct == 97 and item.gpus[0].mem_total_mb == 8192
    assert item.gpus_at == pytest.approx(NOW - 15)
    assert (item.warnings, item.criticals) == (1, 1)
    assert item.last_alert.code == "nan_loss" and item.last_alert.level == "critical"
    assert item.ended_at is None


def test_the_rate_falls_back_to_the_latest_epoch_without_batch_events(tmp_path):
    _run(tmp_path, "20122026_100000", _start(NOW - 60) + _epoch(NOW - 60, 1, 0.5))
    item = _board(tmp_path).active[0]
    assert item.samples_per_s == pytest.approx(250.0) and item.gpus == [] and item.last_alert is None


def test_ended_runs_are_listed_only_for_the_last_hours(tmp_path):
    def ended(stamp, t_end, status="completed"):
        t0 = t_end - 100
        _run(tmp_path, stamp, _start(t0, 1) + _epoch(t0, 1, 0.7, 1)
             + [_ev("run_end", t_end, status=status, total_time_s=100.0)])
    ended("20122026_080000", NOW - 2 * HOUR)
    ended("20122026_090000", NOW - 1 * HOUR, "failed")
    ended("19122026_080000", NOW - 20 * HOUR)       # file fresh (a copy), event old: left out
    b = _board(tmp_path)
    assert not b.active
    assert [i.run.id for i in b.ended] == ["20122026_090000", "20122026_080000"]   # newest first
    assert b.ended[0].run.state == "failed" and b.ended[0].progress is None
    assert b.ended[1].ended_at == pytest.approx(NOW - 2 * HOUR)


def test_a_silent_run_stays_listed_for_a_day(tmp_path):
    _run(tmp_path, "20122026_070000", _start(NOW - 2 * HOUR) + _epoch(NOW - 2 * HOUR, 1, 0.5),
         written=NOW - 2 * HOUR + 10)
    _run(tmp_path, "18122026_070000", _start(NOW - 30 * HOUR) + _epoch(NOW - 30 * HOUR, 1, 0.5),
         written=NOW - 30 * HOUR)
    b = _board(tmp_path)
    assert [(i.run.id, i.run.state) for i in b.active] == [("20122026_070000", "stalled")]
    assert b.active[0].progress is None and b.active[0].eta is None


def test_a_copy_with_fresh_dates_is_not_taken_for_a_live_run(tmp_path):
    # Copied without its dates (cp, scp without -p): the files are new, the events are not.
    _run(tmp_path, "20122026_060000", _start(NOW - 3 * HOUR) + _epoch(NOW - 3 * HOUR, 1, 0.5))
    _run(tmp_path, "18122026_060000", _start(NOW - 30 * HOUR) + _epoch(NOW - 30 * HOUR, 1, 0.5))
    b = _board(tmp_path)
    assert [(i.run.id, i.run.state, i.run.state_label) for i in b.active] == [
        ("20122026_060000", "stalled", "Stalled")]
    assert b.active[0].progress is None and b.active[0].eta is None


def test_a_run_too_large_to_read_is_placed_by_its_file(tmp_path, monkeypatch):
    _run(tmp_path, "20122026_100000", _start(NOW - 60) + _epoch(NOW - 60, 1, 0.5))
    monkeypatch.setenv("PARAVIT_WEB_MAX_BYTES", "10")
    item = _board(tmp_path).active[0]
    assert item.run.state == "running" and item.progress is None and item.gpus == []


def test_the_latest_critical_alert_is_kept_apart_from_the_latest_alert(tmp_path):
    events = _start(NOW - 60) + _epoch(NOW - 60, 1, 0.5) + [
        _ev("alert", NOW - 12, level="critical", code="nan_loss", message="loss is NaN", epoch=1),
        _ev("alert", NOW - 10, level="warning", code="gpu_temp_high", message="hot", epoch=1)]
    _run(tmp_path, "20122026_100000", events)
    item = _board(tmp_path).active[0]
    assert item.last_alert.code == "gpu_temp_high" and item.last_critical.code == "nan_loss"


def test_old_runs_are_skipped_without_reading_them(tmp_path, monkeypatch):
    _run(tmp_path, "10122026_070000", _start(NOW - 240 * HOUR), written=NOW - 240 * HOUR)
    store = RunStore(tmp_path)
    monkeypatch.setattr(RunStore, "summary", lambda *a: pytest.fail("an old run was summarised"))
    b = live_board.board(store, tmp_path / "jobs", tmp_path / "logs", now=NOW)
    assert not b.active and not b.ended


def test_jobs_without_a_run_are_listed_and_the_others_name_their_run(tmp_path):
    _run(tmp_path, "20122026_100000", _start(NOW - 60) + _epoch(NOW - 60, 1, 0.5))
    _job(tmp_path, "20122026_095950_aa11", NOW - 70, run_stamp="20122026_100000")   # has its run
    _job(tmp_path, "20122026_100100_bb22", NOW - 5)                                 # starting
    _job(tmp_path, "20122026_090000_cc33", NOW - HOUR, exit_code=1)                 # failed early
    _job(tmp_path, "15122026_090000_dd44", NOW - 120 * HOUR, exit_code=1)           # too old
    b = _board(tmp_path)
    assert b.active[0].job_id == "20122026_095950_aa11"
    assert [(j.id, j.status) for j in b.jobs] == [("20122026_100100_bb22", "running"),
                                                   ("20122026_090000_cc33", "failed")]


def test_the_route_answers_and_launches_nothing(tmp_path):
    _run(tmp_path, "20122026_100000", _start(NOW - 60) + _epoch(NOW - 60, 1, 0.5))
    client = TestClient(create_app(tmp_path, dist=tmp_path / "nodist", read_only=True),
                        base_url="http://127.0.0.1")
    data = client.get("/api/live").json()
    assert [i["run"]["id"] for i in data["active"]] == ["20122026_100000"]
    assert data["recent_hours"] == live_board.RECENT_HOURS and data["jobs"] == []
    assert client.post("/api/live").status_code == 405


def _remote_state(root: Path, name: str = "verode", **over) -> None:
    folder = root / "jobs" / "remote"
    folder.mkdir(parents=True, exist_ok=True)
    state = {"name": name, "env": "verode", "last_try": NOW - 5, "last_ok": NOW - 5, "ok": True,
             "error": None, "files_copied": 3, "bytes": 1200, "runs": ["20122026_100000"],
             "queue": [{"id": "4711", "name": "vit", "state": "RUNNING", "elapsed": "0:12:03",
                        "where": "nodo01"}], "queue_at": NOW - 5, **over}
    (folder / f"{name}.json").write_text(json.dumps(state))


def test_remotes_come_from_their_state_files_and_without_any_there_are_none(tmp_path):
    assert _board(tmp_path).remotes == []
    _remote_state(tmp_path)
    (tmp_path / "jobs" / "remote" / "roto.json").write_text("{no json")
    remotes = _board(tmp_path).remotes
    assert [r.name for r in remotes] == ["verode"]
    assert remotes[0].queue[0].where == "nodo01" and remotes[0].files_copied == 3
    assert runner.list_jobs(tmp_path / "jobs") == []          # the folder is not a job


def test_a_failed_sync_is_reported_with_its_short_error(tmp_path):
    _remote_state(tmp_path, ok=False, error="No SSH connection", error_code="no_connection", queue=None)
    r = _board(tmp_path).remotes[0]
    assert (r.ok, r.error_code, r.queue) == (False, "no_connection", None)


@pytest.mark.parametrize("offset", [-600.0, 600.0])
def test_the_clock_offset_of_a_remote_decides_if_its_run_is_alive(tmp_path, offset):
    # Events 2 min old on the cluster's clock; rsync -a leaves the files with the cluster's mtime.
    t = NOW + offset - 120
    _run(tmp_path, "20122026_100000", _start(t - 60) + _epoch(t - 60, 1, 0.5), env="verode",
         written=t + 10)
    _remote_state(tmp_path, clock_offset_s=offset)
    item = _board(tmp_path).active[0]
    assert item.run.state in ("running", "waiting") and item.run.env == "verode"
    assert item.last_event_at == pytest.approx(NOW - 120 - 50)      # shown on this machine's clock
    assert item.started_at == pytest.approx(NOW - 180)


def test_a_remote_run_silent_on_the_cluster_clock_is_stalled_and_a_local_one_is_unchanged(tmp_path):
    t = NOW - 700
    _run(tmp_path, "20122026_100000", _start(t - 60) + _epoch(t - 60, 1, 0.5), env="verode", written=t)
    _remote_state(tmp_path, clock_offset_s=0.0)
    assert _board(tmp_path).active[0].run.state == "stalled"
    _run(tmp_path, "20122026_110000", _start(NOW - 60) + _epoch(NOW - 60, 1, 0.5))
    states = {i.run.id: i.run.state for i in _board(tmp_path).active}
    assert states["20122026_110000"] == "running"


def test_the_route_returns_the_remotes(tmp_path):
    _remote_state(tmp_path)
    client = TestClient(create_app(tmp_path, dist=tmp_path / "nodist", read_only=True),
                        base_url="http://127.0.0.1")
    assert client.get("/api/live").json()["remotes"][0]["queue"][0]["state"] == "RUNNING"
