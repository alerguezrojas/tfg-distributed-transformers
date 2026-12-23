"""API de los barridos (src/api/sweep_routes.py). Nada se lanza: ni trabajador ni GPU reales."""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from src.jobs import job_queue as q, runner  # noqa: E402
from tests.unit import test_api_launch as base  # noqa: E402
from tests.unit.test_api_queue import QUEUE, started  # noqa: E402,F401

env, form, KEY = base.env, base.form, base.KEY
CHECK = {**base.GOOD, "X-Paravit-Action": "check"}
LR = ["1e-4", "0.0003"]


def body(key="training.lr", values=LR, **over):
    return {"form": form(**over), "key": key, "values": list(values)}


def add(env, headers=QUEUE, idem=KEY, confirm=False, **kw):
    return env.client.post("/api/sweeps", json={**body(**kw), "idempotency_key": idem, "confirm_warnings": confirm}, headers=headers)


def check(env, lang="en", **kw):
    r = env.client.post("/api/sweeps/check", json=body(**kw), headers={**CHECK, "X-Paravit-Lang": lang})
    assert r.status_code == 200, r.text
    return r.json()


def test_check_reads_each_value_and_queues_nothing(started):  # noqa: F811
    out = check(started)
    assert out["can_queue"] is True and out["problem"] == "" and [i["value"] for i in out["items"]] == ["0.0001", "0.0003"]
    assert all(i["problems"] == [] for i in out["items"])
    assert q.pending(started.app.state.launch.jobs_dir) == []


def test_the_total_is_the_sum_and_missing_if_one_is(started):  # noqa: F811
    out = check(started, key="epochs", values=["1", "3"], n_train=1000)
    times = [i["estimate"]["total_s"] for i in out["items"]]
    assert out["total_s"] == pytest.approx(sum(times)) and times[1] > 2 * times[0] > 0
    unknown = check(started, key="model", values=["vit_tiny_patch16_224", "no_such_model"], n_train=1000)
    assert unknown["total_s"] is None


def test_check_says_what_is_wrong(started):  # noqa: F811
    assert "repetidos" in check(started, "es", values=["1e-4", "0.0001"])["problem"]
    out = check(started, key="batch_size", values=["8", "99999"])
    assert out["can_queue"] is False and out["items"][0]["problems"] == [] and "99999" in out["items"][1]["problems"][0]


def test_add_queues_one_per_value_and_starts_the_worker(started):  # noqa: F811
    r = add(started)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["first_position"] == 1 and out["worker_started"] is True and started.workers
    pending = q.pending(started.app.state.launch.jobs_dir)
    assert [e["spec"]["overrides"] for e in pending] == [["training.lr=0.0001"], ["training.lr=0.0003"]]
    [view] = started.client.get("/api/sweeps").json()
    assert view["id"] == out["sweep_id"] and [i["state"] for i in view["items"]] == ["waiting", "waiting"]
    again = add(started).json()
    assert again["already_queued"] is True and again["sweep_id"] == out["sweep_id"]
    assert len(q.pending(started.app.state.launch.jobs_dir)) == 2
    assert add(started, values=["0.1", "0.2"]).status_code == 409            # same key, another sweep


def test_add_refuses_what_check_refuses(started):  # noqa: F811
    assert add(started, values=["0.1"]).status_code == 422
    assert add(started, key="batch_size", values=["8", "99999"]).status_code == 422
    assert add(started, key="data.root", values=["/a", "/b"]).status_code == 422
    assert q.pending(started.app.state.launch.jobs_dir) == []


def test_writing_goes_through_the_guard(started):  # noqa: F811
    assert add(started, headers=base.GOOD).status_code == 403
    sweep = add(started).json()["sweep_id"]
    assert started.client.delete(f"/api/sweeps/{sweep}", headers=base.GOOD).status_code == 403
    started.app.state.launch.read_only = True
    assert add(started).status_code == 403 and check(started)["can_queue"] is False
    assert started.client.get("/api/sweeps").status_code == 200


def test_the_result_of_a_value_comes_from_its_run(started, monkeypatch):  # noqa: F811
    add(started)
    state, store = started.app.state.launch, started.app.state.store
    jobs = state.jobs_dir
    job_id = "06122026_100000_ab12"
    q.finish(q.claim_next(jobs), job_id=job_id, jobs_dir=jobs)
    monkeypatch.setattr(runner, "status", lambda *a, **k: "finished")
    monkeypatch.setattr(runner, "load", lambda *a, **k: runner.JobRecord(
        id=job_id, command=[], pid=0, pgid=0, gpus=[], started=0.0, user="u", git=None, spec={}, run_stamp="r1"))
    row = type("Row", (), {"metric_name": "AUC", "best_val": 0.9, "epochs_done": 3, "duration_s": 60.0})
    monkeypatch.setattr(type(store), "get", lambda self, run_id: object() if run_id == "r1" else None)
    monkeypatch.setattr(type(store), "row", lambda self, run: row)
    first, second = started.client.get("/api/sweeps").json()[0]["items"]
    assert (first["state"], first["run_id"], first["metric_name"], first["best_val"]) == ("finished", "r1", "AUC", 0.9)
    assert (second["state"], second["run_id"], second["best_val"]) == ("waiting", None, None)


def test_cancel_takes_out_what_is_left(started):  # noqa: F811
    sweep = add(started).json()["sweep_id"]
    r = started.client.delete(f"/api/sweeps/{sweep}", headers=QUEUE)
    assert r.status_code == 200 and [i["state"] for i in r.json()[0]["items"]] == ["removed", "removed"]
    assert started.client.delete("/api/sweeps/20200101_000000_abcd", headers=QUEUE).status_code == 404
