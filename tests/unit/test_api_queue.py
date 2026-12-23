"""API de la cola (src/api/queue_routes.py) y del prellenado de Launch (src/api/prefill.py).

Como en test_api_launch.py: nada se lanza de verdad (``runner.launch`` falso, sin GPU real) y el
trabajador de la cola no arranca (``job_queue.ensure_worker`` falso).
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import prefill  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.jobs import hardware, job_queue as q, preflight, runner  # noqa: E402
from src.jobs.preflight import Check  # noqa: E402
from src.jobs.spec import JobSpec  # noqa: E402
from tests.unit import test_api_launch as base  # noqa: E402

env = base.env                                  # the fixture of the Launch tests
GOOD, HOST, KEY, TRAIN = base.GOOD, base.HOST, base.KEY, base.TRAIN
form, post, _gpu = base.form, base.post, base._gpu

QUEUE = {**GOOD, "X-Paravit-Action": "queue"}


@pytest.fixture
def started(env):
    """The ``env`` of the Launch tests plus a fake worker launcher that records its calls."""
    env.workers = []
    env.mp.setattr(q, "ensure_worker", lambda jobs_dir=None, **k: env.workers.append(jobs_dir) or True)
    return env


def add(env, key=KEY, headers=QUEUE, **over):
    return env.client.post("/api/queue", json={**form(**over), "idempotency_key": key}, headers=headers)


def queue(env):
    return env.client.get("/api/queue").json()


# ── Add ───────────────────────────────────────────────────────────────────────────────────

def test_add_stores_the_entry_starts_the_worker_and_launches_nothing(started):
    r = add(started)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["item"]["position"] == 1 and out["item"]["strategy"] == "single" and out["already_queued"] is False
    assert out["worker_started"] is True and started.workers
    assert [i["id"] for i in queue(started)["pending"]] == [out["item"]["id"]]
    assert started.calls["launch"] == []                       # the worker launches, not the API
    assert q.pending(started.app.state.launch.jobs_dir)[0]["spec"]["epochs"] == 1


def test_add_twice_with_the_same_key_queues_once(started):
    first = add(started).json()
    again = add(started)
    assert again.status_code == 200 and again.json()["already_queued"] is True
    assert again.json()["item"]["id"] == first["item"]["id"]
    assert len(queue(started)["pending"]) == 1


def test_the_same_key_with_another_form_is_a_conflict(started):
    add(started)
    r = add(started, epochs=2)
    assert r.status_code == 409 and "idempotency" in r.json()["detail"]


def test_a_retry_after_the_entry_left_the_queue_gets_that_entry_back(started):
    first = add(started).json()["item"]["id"]
    jobs = started.app.state.launch.jobs_dir
    q.finish(q.claim_next(jobs), job_id="06122026_100000_ab12", jobs_dir=jobs)
    again = add(started)
    assert again.status_code == 200 and again.json()["already_queued"] is True
    assert again.json()["item"]["id"] == first and again.json()["item"]["position"] == 0
    assert queue(started)["pending"] == []


def test_a_retry_after_the_entry_was_removed_is_a_conflict(started):
    first = add(started).json()["item"]["id"]
    started.client.delete(f"/api/queue/{first}", headers=QUEUE)
    assert add(started).status_code == 409


def test_a_running_job_on_the_gpu_explains_its_memory_but_a_stranger_does_not(started):
    started.gpus[:] = [_gpu(0, used=9000)]
    running = [{"id": "06122026_100000_ab12", "status": runner.RUNNING, "state": "started", "started": time.time(), "gpus": [0]}]
    started.mp.setattr(runner, "list_jobs", lambda d=None: running)
    check = post(started, "/api/launch/check", form(), {**GOOD, "X-Paravit-Action": "check"}).json()
    assert check["queue_needs_confirmation"] is False and check["needs_confirmation"] is True
    assert add(started).status_code == 200                      # no warning to confirm
    running.clear()
    assert post(started, "/api/launch/check", form(), {**GOOD, "X-Paravit-Action": "check"}).json()["queue_needs_confirmation"] is True


def test_entries_damaged_by_hand_do_not_break_the_read(started):
    jobs = started.app.state.launch.jobs_dir
    add(started)
    (jobs / "queue" / "999999999999999_bbbbbbbb.json").write_text(json.dumps({"id": "bbbbbbbb", "spec": ["x"], "queued": 1}))
    (jobs / "queue" / "999999999999998_cccccccc.json").write_text("{not json")
    assert len(queue(started)["pending"]) == 1


def test_the_fixed_reason_of_an_interrupted_entry_is_translated(started):
    jobs = started.app.state.launch.jobs_dir
    _enq(jobs, 1)
    q.claim_next(jobs)
    q.mark_interrupted(jobs)
    es = started.client.get("/api/queue", headers={"X-Paravit-Lang": "es"}).json()["done"][0]
    assert es["state"] == "interrupted" and "trabajador" in es["reason"]
    assert "worker ended" in started.client.get("/api/queue").json()["done"][0]["reason"]


def test_without_fcntl_the_queue_refuses_writes_with_503_but_reads_and_the_web_work(started):
    started.mp.setitem(__import__("sys").modules, "fcntl", None)
    r = add(started)
    assert r.status_code == 503 and "fcntl" in r.json()["detail"]
    assert started.client.delete("/api/queue/aaaaaaaa", headers=QUEUE).status_code == 503
    assert queue(started)["worker"] == "stopped"
    check = post(started, "/api/launch/check", form(), {**GOOD, "X-Paravit-Action": "check"}).json()
    assert check["can_launch"] is True and check["can_queue"] is False


def test_the_launch_key_and_the_queue_key_do_not_collide(started):
    assert post(started, "/api/launch", {**form(), "idempotency_key": KEY}).status_code == 200
    assert add(started).json()["already_queued"] is False


def test_an_invalid_form_is_refused_and_nothing_is_stored(started):
    r = add(started, epochs=0)
    assert r.status_code == 422 and queue(started)["pending"] == []


def test_a_job_running_on_the_same_gpus_does_not_block_queueing(started):
    started.mp.setattr(preflight, "_check_jobs", lambda spec, d: Check("no clash with other jobs", False, "already running on them: x"))
    assert post(started, "/api/launch", {**form(), "idempotency_key": KEY}).status_code == 422
    check = post(started, "/api/launch/check", form(), {**GOOD, "X-Paravit-Action": "check"}).json()
    assert check["can_launch"] is False and check["can_queue"] is True
    assert add(started, key="q" * 24).status_code == 200


def test_warnings_need_confirmation_also_in_the_queue(started):
    started.gpus[:] = [_gpu(0, used=900, processes=(123,))]
    check = post(started, "/api/launch/check", form(), {**GOOD, "X-Paravit-Action": "check"}).json()
    assert check["queue_needs_confirmation"] is True
    refused = add(started)
    assert refused.status_code == 409 and "warnings" in refused.json()["detail"]
    assert queue(started)["pending"] == []
    ok = started.client.post("/api/queue", json={**form(), "idempotency_key": KEY, "confirm_warnings": True}, headers=QUEUE)
    assert ok.status_code == 200


def test_paused_queue_does_not_start_a_worker_through_ensure_worker(env, monkeypatch):
    """The real ``ensure_worker`` returns False while paused (no process is spawned)."""
    jobs = env.app.state.launch.jobs_dir
    q.pause(jobs)
    spawned = []
    assert q.ensure_worker(jobs, spawn=lambda *a, **k: spawned.append(a)) is False and spawned == []


# ── Read ──────────────────────────────────────────────────────────────────────────────────

def test_get_queue_lists_pending_in_order_worker_state_and_the_last_ten_done(started):
    jobs = started.app.state.launch.jobs_dir
    for i in range(12):
        _enq(jobs, i)
        q.finish(q.claim_next(jobs), job_id=f"06122026_10{i:02d}00_ab12", jobs_dir=jobs)
    bad = _enq(jobs, 99)
    q.finish(q.claim_next(jobs), reason="config gone", jobs_dir=jobs)
    a, b = _enq(jobs, 1), _enq(jobs, 2)
    out = queue(started)
    assert [i["position"] for i in out["pending"]] == [1, 2]
    assert [i["id"] for i in out["pending"]] == [a["id"], b["id"]]
    assert out["worker"] == "stopped"
    assert len(out["done"]) == 10 and out["done"][0]["reason"] == "config gone" and out["done"][0]["state"] == "discarded"
    assert out["done"][1]["job_id"].startswith("06122026_") and out["done"][1]["state"] == "launched"
    assert bad["id"] == out["done"][0]["id"]
    q.pause(jobs)
    assert queue(started)["worker"] == "paused"
    lock = q.acquire_worker_lock(jobs)
    q.resume(jobs)
    assert queue(started)["worker"] == "running"
    lock.close()


def _enq(jobs, seed):
    return q.enqueue(JobSpec(config=TRAIN, model="vit_tiny_patch16_224", epochs=1, seed=seed, gpus=(0,)), jobs)


# ── Edit ──────────────────────────────────────────────────────────────────────────────────

def test_delete_removes_a_pending_entry_and_404s_the_second_time(started):
    one = add(started).json()["item"]["id"]
    r = started.client.delete(f"/api/queue/{one}", headers=QUEUE)
    assert r.status_code == 200 and r.json()["pending"] == []
    assert started.client.delete(f"/api/queue/{one}", headers=QUEUE).status_code == 404
    assert started.client.delete("/api/queue/not-an-id", headers=QUEUE).status_code == 422


def test_move_reorders_and_reports_the_ends_and_missing_entries(started):
    a = add(started, key="a" * 24, seed=1).json()["item"]["id"]
    b = add(started, key="b" * 24, seed=2).json()["item"]["id"]
    r = post(started, f"/api/queue/{b}/move", {"direction": "up"}, QUEUE)
    assert r.status_code == 200 and [i["id"] for i in r.json()["pending"]] == [b, a]
    assert post(started, f"/api/queue/{b}/move", {"direction": "up"}, QUEUE).status_code == 409
    assert post(started, f"/api/queue/{a}/move", {"direction": "down"}, QUEUE).status_code == 409
    assert post(started, "/api/queue/0000abcd/move", {"direction": "up"}, QUEUE).status_code == 404
    assert post(started, f"/api/queue/{a}/move", {"direction": "left"}, QUEUE).status_code == 422


def test_pause_and_resume(started):
    add(started)
    started.workers.clear()
    assert post(started, "/api/queue/pause", {}, QUEUE).json()["worker"] == "paused"
    assert started.workers == []
    out = post(started, "/api/queue/resume", {}, QUEUE).json()
    assert out["worker"] in ("stopped", "running") and started.workers          # resume starts the worker


def test_resume_with_an_empty_queue_starts_no_worker(started):
    post(started, "/api/queue/pause", {}, QUEUE)
    post(started, "/api/queue/resume", {}, QUEUE)
    assert started.workers == []


# ── Guard ─────────────────────────────────────────────────────────────────────────────────

def test_every_write_needs_the_guard_headers(started):
    one = add(started).json()["item"]["id"]
    for method, path, body in (("post", "/api/queue", {**form(), "idempotency_key": "z" * 24}),
                               ("delete", f"/api/queue/{one}", None),
                               ("post", f"/api/queue/{one}/move", {"direction": "up"}),
                               ("post", "/api/queue/pause", {}), ("post", "/api/queue/resume", {})):
        call = getattr(started.client, method)
        kw = {} if body is None else {"json": body}
        assert call(path, headers={"Content-Type": "application/json"}, **kw).status_code == 403, path
        assert call(path, headers={**GOOD, "X-Paravit-Action": "launch"}, **kw).status_code == 403, path
        assert call(path, headers={**QUEUE, "Origin": "http://evil.example"}, **kw).status_code == 403, path
    assert len(queue(started)["pending"]) == 1


def test_read_only_mode_refuses_the_queue_writes_but_not_the_read(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "gpus", lambda runner=None: [_gpu(0)])
    monkeypatch.setattr(q, "ensure_worker", lambda *a, **k: pytest.fail("read-only starts no worker"))
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x", read_only=True), base_url=HOST)
    assert c.get("/api/queue").status_code == 200
    for method, path, body in (("post", "/api/queue", {**form(), "idempotency_key": KEY}),
                               ("delete", "/api/queue/0000abcd", None),
                               ("post", "/api/queue/0000abcd/move", {"direction": "up"}),
                               ("post", "/api/queue/pause", {}), ("post", "/api/queue/resume", {})):
        kw = {} if body is None else {"json": body}
        r = getattr(c, method)(path, headers=QUEUE, **kw)
        assert r.status_code == 403 and "read-only" in r.json()["detail"], path
    check = c.post("/api/launch/check", json=form(), headers={**GOOD, "X-Paravit-Action": "check"}).json()
    assert check["can_queue"] is False
    assert not (tmp_path / "jobs" / "queue").exists()


# ── Prefill ───────────────────────────────────────────────────────────────────────────────

def test_prefill_from_a_job_uses_its_spec(started):
    body = {**form(epochs=3, seed=7, logging={"preset": "full"}), "idempotency_key": KEY}
    job_id = post(started, "/api/launch", body).json()["job"]["id"]
    r = started.client.get("/api/launch/prefill", params={"job": job_id})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["source"] == {"kind": "job", "id": job_id, "label": job_id}
    f = out["form"]
    assert (f["strategy"], f["config"], f["epochs"], f["seed"], f["gpus"]) == ("single", TRAIN, 3, 7, [0])
    assert f["logging"]["preset"] == "full" and out["notes"] == []
    assert started.calls["launch"] and len(started.calls["launch"]) == 1          # nothing launched by prefill


def test_prefill_notes_what_the_form_cannot_carry(started):
    jobs = started.app.state.launch.jobs_dir
    spec = JobSpec(config=TRAIN, model="vit_tiny_patch16_224", gpus=(0, 5), xray=True, machine="verode",
                   layers=("plot",), overrides=("training.lr=0.001",), trace="deep")
    job = _fake_job(jobs, spec)
    out = started.client.get("/api/launch/prefill", params={"job": job}).json()
    notes = " ".join(out["notes"])
    assert out["form"]["gpus"] == [0] and "5" in notes and "--xray" in notes and "verode" in notes
    assert out["form"]["logging"]["preset"] == "custom" and out["form"]["logging"]["layers"] == ["plot"]
    assert out["form"]["overrides"] == {"training.lr": "0.001"}


def _fake_job(jobs, spec, job_id="06122026_101010_ab12"):
    folder = jobs / job_id
    folder.mkdir(parents=True)
    record = runner.JobRecord(id=job_id, command=["python"], pid=0, pgid=0, gpus=list(spec.gpus), started=1.0,
                              user="u", git=None, spec=spec.to_dict())
    from dataclasses import asdict
    (folder / "job.json").write_text(json.dumps(asdict(record)))
    return job_id


def test_prefill_errors(started):
    get = started.client.get
    assert get("/api/launch/prefill").status_code == 422
    assert get("/api/launch/prefill", params={"job": "06122026_101010_ab12", "run": "x"}).status_code == 422
    assert get("/api/launch/prefill", params={"job": "06122026_101010_ab12"}).status_code == 404
    assert get("/api/launch/prefill", params={"job": "../etc"}).status_code == 422
    assert get("/api/launch/prefill", params={"run": "20990101_000000"}).status_code == 404


def run_with(tmp_path, manifest, **attrs):
    path = tmp_path / "run_20261201_100000.json"
    if manifest is not None:
        path.write_text(json.dumps({"v": 1, "type": "run_manifest", **manifest}))
    base = dict(run_id="20261201_100000", label="1 Dec 10:00 vit_tiny", model="vit_tiny_patch16_224",
                mode="single", env="local", manifest_path=path if manifest is not None else None)
    return SimpleNamespace(**{**base, **attrs})


def test_prefill_from_a_run_reads_its_command_and_manifest(started, tmp_path):
    command = ("scripts/train_single_gpu.py --config configs/train.yaml --model vit_small_patch16_224 "
               "--epochs 12 --seed 5 --trace deep --monitor --layers plot confusion --fn timing "
               "--precision amp --batch-size 16 --set training.lr=0.002 --set data.root=/x --resume ck.pt")
    run = run_with(tmp_path, {"mode": "single", "command": command, "world_size": 1,
                              "config": {"training": {"epochs": 99}}})
    started.mp.setattr(started.app.state.store, "get", lambda rid: run)
    out = started.client.get("/api/launch/prefill", params={"run": run.run_id}).json()
    f = out["form"]
    assert out["source"] == {"kind": "run", "id": run.run_id, "label": run.label}
    assert (f["strategy"], f["config"], f["model"], f["epochs"], f["seed"]) == ("single", TRAIN, "vit_small_patch16_224", 12, 5)
    assert (f["precision"], f["batch_size"], f["overrides"]) == ("amp", 16, {"training.lr": "0.002"})
    assert f["logging"] == {"preset": "custom", "monitor": True, "trace": "deep", "layers": ["plot", "confusion"],
                            "fn": ["timing"], "inspect": []}
    notes = " ".join(out["notes"])
    assert "data.root" in notes and "--resume" in notes


def test_prefill_puts_the_sets_the_scripts_record_back_in_their_fields(started, tmp_path):
    # As a real manifest records it: the CLI turns --epochs/--model/... into --set.
    command = ("train_single_gpu.py --config configs/train.yaml --set training.epochs=3 "
               "--set model.name=vit_small_patch16_224 --set training.batch_size=128 "
               "--set training.precision=amp --set training.seed=7 --set training.lr=0.002 --trace simple")
    run = run_with(tmp_path, {"mode": "single", "command": command, "config": {"training": {"epochs": 99}}})
    started.mp.setattr(started.app.state.store, "get", lambda rid: run)
    out = started.client.get("/api/launch/prefill", params={"run": run.run_id}).json()
    f = out["form"]
    assert (f["model"], f["epochs"], f["batch_size"], f["precision"], f["seed"]) == (
        "vit_small_patch16_224", 3, 128, "amp", 7)
    assert f["overrides"] == {"training.lr": "0.002"}
    assert not any("--set" in n for n in out["notes"])


def test_prefill_from_a_run_prefers_its_job_when_job_json_exists(started, tmp_path):
    jobs = started.app.state.launch.jobs_dir
    job = _fake_job(jobs, JobSpec(config=TRAIN, model="vit_tiny_patch16_224", epochs=4, gpus=(0,)))
    run = run_with(tmp_path, {"mode": "single", "command": "x.py --epochs 99", "job_id": job})
    started.mp.setattr(started.app.state.store, "get", lambda rid: run)
    f = started.client.get("/api/launch/prefill", params={"run": run.run_id}).json()["form"]
    assert f["epochs"] == 4 and f["gpus"] == [0]


def test_prefill_from_a_run_of_another_environment_with_a_missing_config(started, tmp_path):
    run = run_with(tmp_path, {"mode": "ddp", "world_size": 4, "command": "scripts/train_ddp.py --config configs/gone.yaml"},
                   env="verode")
    started.mp.setattr(started.app.state.store, "get", lambda rid: run)
    out = started.client.get("/api/launch/prefill", params={"run": run.run_id}).json()
    notes = " ".join(out["notes"])
    assert out["form"]["config"] == "" and "configs/gone.yaml" in notes and "verode" in notes
    assert out["form"]["strategy"] == "ddp"


def test_prefill_from_a_run_without_manifest_recovers_only_the_model(started, tmp_path):
    run = run_with(tmp_path, None)
    started.mp.setattr(started.app.state.store, "get", lambda rid: run)
    out = started.client.get("/api/launch/prefill", params={"run": run.run_id}).json()
    assert out["form"]["model"] == "vit_tiny_patch16_224" and "no manifest" in " ".join(out["notes"])


def test_parse_command_handles_equals_quotes_and_unknown_flags():
    values, ignored = prefill.parse_command("a.py --config=configs/x.yaml --epochs 3 --set 'a=b c' --foo 1 2 --xray")
    assert values["config"] == "configs/x.yaml" and values["epochs"] == "3"
    assert values["overrides"] == ["a=b c"] and values["xray"] is True and ignored == ["--foo"]
