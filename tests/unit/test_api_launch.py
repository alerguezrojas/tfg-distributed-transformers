"""API de la página Launch (src/api/launch*.py): opciones, comprobación, lanzamiento y jobs.

Nunca se lanza un entrenamiento de verdad: ``runner.launch`` / ``runner.stop`` y
``hardware.gpus`` se sustituyen (monkeypatch) y las carpetas ``jobs/`` y ``logs/`` son temporales.
Cada rechazo de la guardia de seguridad de las rutas que escriben tiene su test.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import launch as launch_mod  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.jobs import hardware, preflight, runner  # noqa: E402
from src.jobs.preflight import Check  # noqa: E402
from src.jobs.wrap import EXIT_FILE, JOB_FILE  # noqa: E402

HOST = "http://127.0.0.1"
GOOD = {"X-Paravit-Action": "launch", "Content-Type": "application/json"}
KEY = "k" * 24
TRAIN = "configs/train.yaml"


def _gpu(index=0, used=100, processes=()):
    return hardware.GpuInfo(index, "Tesla T4", 15360, used, 0, tuple(processes), f"GPU-{index}")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """App on a temp root with one free GPU, a fake runner and a dataset check that passes."""
    calls = {"launch": [], "stop": []}
    gpus = [_gpu(0)]
    monkeypatch.setattr(hardware, "gpus", lambda runner=None: list(gpus))
    monkeypatch.setattr(preflight, "_check_dataset", lambda spec: Check("dataset", True, "data.root found"))

    def fake_launch(spec, jobs_dir=None):
        calls["launch"].append(spec)
        job_id = f"06122026_10{len(calls['launch']):02d}00_ab{len(calls['launch']):02d}"
        folder = Path(jobs_dir) / job_id
        folder.mkdir(parents=True)
        record = runner.JobRecord(id=job_id, command=["python", "-m", "x", "--model", "m"], pid=0, pgid=0,
                                  gpus=list(spec.gpus), started=time.time(), user="u", git="abc",
                                  spec=spec.to_dict())
        (folder / JOB_FILE).write_text(json.dumps(asdict(record)))
        (folder / runner.LOG_FILE).write_text("line 1\nline 2\n")
        return record

    def fake_stop(job_id, timeout=None, jobs_dir=None):
        calls["stop"].append(job_id)
        (Path(jobs_dir) / job_id / EXIT_FILE).write_text(json.dumps({"exit_code": -9, "stopped": True}))
        return runner.FAILED

    monkeypatch.setattr(runner, "launch", fake_launch)
    monkeypatch.setattr(runner, "stop", fake_stop)
    app = create_app(tmp_path, dist=tmp_path / "no-dist")
    client = TestClient(app, base_url=HOST)
    return type("Env", (), {"client": client, "calls": calls, "gpus": gpus, "root": tmp_path,
                            "app": app, "mp": monkeypatch})


def form(**over):
    base = {"strategy": "single", "config": TRAIN, "model": "vit_tiny_patch16_224", "epochs": 1,
            "gpus": [0], "logging": {"preset": "basic"}}
    return {**base, **over}


def post(env, path, body, headers=None, **kw):
    return env.client.post(path, json=body, headers=GOOD if headers is None else headers, **kw)


# ── Options ───────────────────────────────────────────────────────────────────────────────

def test_options_lists_configs_strategies_gpus_and_presets(env):
    out = env.client.get("/api/launch/options").json()
    assert out["read_only"] is False
    assert TRAIN in [c["path"] for c in out["configs"]]
    assert not any("eval_" in c["path"] or "demo" in c["path"] for c in out["configs"])
    by = {s["name"]: s for s in out["strategies"]}
    assert by["single"]["enabled"] and not by["ddp"]["enabled"]            # one GPU only
    assert "Needs 2 GPUs" in by["ddp"]["reason"]
    assert out["gpus"][0]["name"] == "Tesla T4" and out["gpus"][0]["free"]
    assert out["default_gpus"]["single"] == [0]
    assert out["presets"]["full"]["monitor"] is True and out["presets"]["basic"]["trace"] == "simple"
    assert "data.num_workers" in out["override_keys"] and "off" not in out["traces"]


def test_options_without_gpu_say_so_and_disable_every_strategy(env):
    env.gpus.clear()
    out = env.client.get("/api/launch/options", headers={"X-Paravit-Lang": "es"}).json()
    assert out["gpus"] == [] and "ninguna GPU" in out["gpus_note"]
    assert not any(s["enabled"] for s in out["strategies"])


# ── Check ─────────────────────────────────────────────────────────────────────────────────

def test_check_of_a_valid_form_gives_command_and_no_errors(env):
    r = post(env, "/api/launch/check", form(), headers={**GOOD, "X-Paravit-Action": "check"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["problems"] == [] and out["can_launch"] is True and out["needs_confirmation"] is False
    assert out["command"][:2] == ["python", "-m"] or "python" in out["command"][0]
    assert out["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert out["command_text"].startswith("CUDA_VISIBLE_DEVICES=0 ")
    assert {c["level"] for c in out["checks"]} == {"ok"}
    assert env.calls["launch"] == []                                       # a check never launches


def test_check_reports_invalid_values_without_a_command(env):
    out = post(env, "/api/launch/check", form(epochs=0, precision="fp64"),
               headers={**GOOD, "X-Paravit-Action": "check"}).json()
    assert any("epochs" in p for p in out["problems"]) and any("precision" in p for p in out["problems"])
    assert out["command"] == [] and out["can_launch"] is False
    assert out["checks"][0]["level"] == "error"


def test_check_rejects_a_config_outside_configs_and_unknown_overrides(env):
    h = {**GOOD, "X-Paravit-Action": "check"}
    out = post(env, "/api/launch/check", form(config="../../etc/passwd.yaml"), headers=h).json()
    assert out["can_launch"] is False and any("configs" in p for p in out["problems"])
    out = post(env, "/api/launch/check", form(overrides={"model.name": "x"}), headers=h).json()
    assert any("model.name" in p for p in out["problems"])
    out = post(env, "/api/launch/check", form(model="--rm -rf"), headers=h).json()
    assert out["can_launch"] is False


def test_check_without_gpu_blocks_the_launch_but_keeps_the_command(env):
    env.gpus.clear()
    out = post(env, "/api/launch/check", form(gpus=[]), headers={**GOOD, "X-Paravit-Action": "check"}).json()
    assert out["can_launch"] is False and out["command"]
    assert any(c["id"] == "machine" and c["level"] == "error" for c in out["checks"])


def test_busy_gpu_is_a_warning_that_needs_confirmation(env):
    env.gpus[:] = [_gpu(0, used=9000)]
    out = post(env, "/api/launch/check", form(), headers={**GOOD, "X-Paravit-Action": "check"}).json()
    assert out["can_launch"] is True and out["needs_confirmation"] is True
    assert [c["level"] for c in out["checks"] if c["id"] == "gpus-free"] == ["warn"]


def test_check_estimate_uses_the_predictor(env):
    out = post(env, "/api/launch/check", form(n_train=5000, batch_size=32, epochs=2),
               headers={**GOOD, "X-Paravit-Action": "check"}).json()
    est = out["estimate"]
    if est["skipped"]:                 # the dataset profile needs a child process with torch
        pytest.skip(est["skipped"])
    assert est["epoch_s"] > 0 and est["total_s"] == pytest.approx(est["epoch_s"] * 2, rel=0.2)
    assert est["fits"] is True and est["time_error"]


def test_check_estimate_is_skipped_for_an_unknown_model(env):
    out = post(env, "/api/launch/check", form(model="resnet50_made_up"),
               headers={**GOOD, "X-Paravit-Action": "check"}).json()
    assert "Predictor" in out["estimate"]["skipped"]


# ── Launch ────────────────────────────────────────────────────────────────────────────────

def test_launch_starts_the_job_with_the_validated_spec(env):
    r = post(env, "/api/launch", {**form(epochs=3, seed=7), "idempotency_key": KEY})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["already_launched"] is False and out["job"]["id"].startswith("06122026_")
    assert out["job"]["tail"].startswith("line 1")
    (spec,) = env.calls["launch"]
    assert (spec.strategy, spec.epochs, spec.seed, spec.gpus) == ("single", 3, 7, (0,))
    assert spec.model is None or spec.model == "vit_tiny_patch16_224"


def test_launch_never_trusts_an_earlier_check(env):
    r = post(env, "/api/launch", {**form(epochs=0), "idempotency_key": KEY})
    assert r.status_code == 422 and "epochs" in r.json()["detail"]
    r = post(env, "/api/launch", {**form(config="configs/../pyproject.toml"), "idempotency_key": KEY})
    assert r.status_code == 422
    assert env.calls["launch"] == []


def test_launch_with_warnings_needs_explicit_confirmation(env):
    env.gpus[:] = [_gpu(0, used=9000)]
    r = post(env, "/api/launch", {**form(), "idempotency_key": KEY})
    assert r.status_code == 409 and env.calls["launch"] == []
    r = post(env, "/api/launch", {**form(), "idempotency_key": KEY, "confirm_warnings": True})
    assert r.status_code == 200 and len(env.calls["launch"]) == 1


def test_launch_with_a_preflight_error_is_refused(env):
    env.mp.setattr(preflight, "_check_dataset", lambda spec: Check("dataset", False, "data.root not found: /x"))
    r = post(env, "/api/launch", {**form(), "idempotency_key": KEY})
    assert r.status_code == 422 and "dataset folder" in r.json()["detail"] and env.calls["launch"] == []


def test_double_submit_returns_the_same_job_and_launches_once(env):
    body = {**form(), "idempotency_key": KEY}
    first = post(env, "/api/launch", body).json()
    second = post(env, "/api/launch", body).json()
    assert second["already_launched"] is True and second["job"]["id"] == first["job"]["id"]
    assert len(env.calls["launch"]) == 1
    other = post(env, "/api/launch", {**form(epochs=9), "idempotency_key": KEY})
    assert other.status_code == 409 and len(env.calls["launch"]) == 1      # same key, other form


def test_a_key_that_is_not_generated_by_a_client_is_refused(env):
    assert post(env, "/api/launch", {**form(), "idempotency_key": "short"}).status_code == 422
    assert post(env, "/api/launch", {**form(), "idempotency_key": "a/../b" * 6}).status_code == 422
    assert post(env, "/api/launch", form()).status_code == 422


def test_unknown_fields_and_wrong_types_are_refused(env):
    assert post(env, "/api/launch", {**form(), "idempotency_key": KEY, "machine": "evil"}).status_code == 422
    assert post(env, "/api/launch", {**form(epochs="3"), "idempotency_key": KEY}).status_code == 422
    assert post(env, "/api/launch", {**form(gpus=[True]), "idempotency_key": KEY}).status_code == 422
    assert env.calls["launch"] == []


# ── The guard: one test per rejection ────────────────────────────────────────────────────

def _launch(env, headers):
    return env.client.post("/api/launch", json={**form(), "idempotency_key": KEY}, headers=headers)


def test_guard_rejects_a_missing_action_header(env):
    r = _launch(env, {"Content-Type": "application/json"})
    assert r.status_code == 403 and "X-Paravit-Action" in r.json()["detail"]
    assert env.calls["launch"] == []


def test_guard_rejects_the_action_header_of_another_route(env):
    assert _launch(env, {**GOOD, "X-Paravit-Action": "stop"}).status_code == 403
    assert env.calls["launch"] == []


def test_guard_rejects_a_foreign_origin(env):
    for origin in ("https://evil.example", "http://127.0.0.1:9999", "null", "http://localhost.evil.com"):
        assert _launch(env, {**GOOD, "Origin": origin}).status_code == 403, origin
    assert env.calls["launch"] == []


def test_guard_accepts_the_own_origin_with_either_name(env):
    assert _launch(env, {**GOOD, "Origin": "http://127.0.0.1"}).status_code == 200


def test_guard_checks_the_origin_against_the_configured_port(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "gpus", lambda runner=None: [_gpu(0)])
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x", port=8600), base_url="http://127.0.0.1:8600")
    body = {**form(), "idempotency_key": KEY}
    bad = c.post("/api/launch", json=body, headers={**GOOD, "Origin": "http://127.0.0.1:8601"})
    assert bad.status_code == 403
    good = c.post("/api/launch", json=body, headers={**GOOD, "Origin": "http://localhost:8600"})
    assert good.status_code != 403


def test_guard_rejects_cross_site_fetch_metadata(env):
    for site in ("cross-site", "same-site", "none"):
        assert _launch(env, {**GOOD, "Sec-Fetch-Site": site}).status_code == 403, site
    assert _launch(env, {**GOOD, "Sec-Fetch-Site": "same-origin"}).status_code == 200


def test_guard_rejects_other_content_types(env):
    for ct in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
        r = env.client.post("/api/launch", content=json.dumps({**form(), "idempotency_key": KEY}),
                            headers={"X-Paravit-Action": "launch", "Content-Type": ct})
        assert r.status_code == 415, ct
    assert env.calls["launch"] == []


def test_guard_accepts_json_with_a_charset(env):
    r = _launch(env, {**GOOD, "Content-Type": "application/json; charset=utf-8"})
    assert r.status_code == 200


def test_guard_rejects_an_oversized_body(env):
    r = env.client.post("/api/launch", content=b"{" + b" " * 70_000 + b"}", headers=GOOD)
    assert r.status_code == 413


def test_there_is_no_cors(env):
    r = env.client.options("/api/launch", headers={"Origin": "https://evil.example",
                                                   "Access-Control-Request-Method": "POST",
                                                   "Access-Control-Request-Headers": "x-paravit-action"})
    assert "access-control-allow-origin" not in r.headers and r.status_code in (400, 404, 405)


def test_a_foreign_host_header_is_refused_before_anything(env):
    r = env.client.post("/api/launch", json={**form(), "idempotency_key": KEY}, headers={**GOOD, "Host": "evil.example"})
    assert r.status_code == 400 and env.calls["launch"] == []


def test_read_only_mode_refuses_the_writes_with_a_clear_message(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(hardware, "gpus", lambda runner=None: [_gpu(0)])
    monkeypatch.setattr(runner, "launch", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(runner, "stop", lambda *a, **k: calls.append(a))
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x", read_only=True), base_url=HOST)
    assert c.get("/api/launch/options").json()["read_only"] is True
    r = c.post("/api/launch", json={**form(), "idempotency_key": KEY}, headers=GOOD)
    assert r.status_code == 403 and "read-only" in r.json()["detail"]
    r = c.post("/api/jobs/06122026_100000_ab12/stop", json={}, headers={**GOOD, "X-Paravit-Action": "stop"})
    assert r.status_code == 403
    es = c.post("/api/launch", json={}, headers={**GOOD, "X-Paravit-Lang": "es"})
    assert "solo lectura" in es.json()["detail"]
    ok = c.post("/api/launch/check", json=form(), headers={**GOOD, "X-Paravit-Action": "check"})
    assert ok.status_code == 200 and ok.json()["can_launch"] is False      # a check still works
    assert calls == []


def test_every_route_that_is_not_a_get_goes_through_the_guard():
    """A new POST/PUT/DELETE added to the API without ``write_guard`` fails here."""
    from src.api import app as app_mod, errors, launch_routes, predictor_routes
    seen = []
    for router in (app_mod.router, errors.router, predictor_routes.router, launch_routes.router):
        for route in router.routes:
            if set(route.methods) - {"GET", "HEAD", "OPTIONS"}:
                deps = [d.call.__qualname__ for d in route.dependant.dependencies]
                assert any("write_guard" in d for d in deps), (route.path, deps)
                seen.append(route.path)
    assert sorted(seen) == ["/api/jobs/{job_id}/stop", "/api/launch", "/api/launch/check"]


# ── Jobs ──────────────────────────────────────────────────────────────────────────────────

def _job_on_disk(env, job_id="06122026_100000_ab12", log="x\n" * 5, exit_code=None):
    folder = env.root / "jobs" / job_id
    folder.mkdir(parents=True)
    record = runner.JobRecord(id=job_id, command=["python", "-m", "src.cli", "train"], pid=0, pgid=0,
                              gpus=[0], started=time.time(), user="u", git=None,
                              spec={"strategy": "single", "config": TRAIN, "model": "vit_tiny_patch16_224"})
    (folder / JOB_FILE).write_text(json.dumps(asdict(record)))
    (folder / runner.LOG_FILE).write_text(log)
    if exit_code is not None:
        (folder / EXIT_FILE).write_text(json.dumps({"exit_code": exit_code}))
    return job_id


def test_jobs_list_and_detail(env):
    jid = _job_on_disk(env, exit_code=0)
    rows = env.client.get("/api/jobs").json()
    assert [r["id"] for r in rows] == [jid] and rows[0]["status"] == "finished" and rows[0]["run_id"] is None
    assert rows[0]["strategy"] == "single" and "src.cli" in rows[0]["command_short"]
    detail = env.client.get(f"/api/jobs/{jid}").json()
    assert detail["tail"].count("x") == 5 and detail["command"][0] == "python"
    assert env.client.get(f"/api/jobs/{jid}?lines=2").json()["tail"].count("x") == 2


def test_job_detail_is_404_for_an_unknown_job_and_422_for_a_bad_id(env):
    assert env.client.get("/api/jobs/06122026_100000_ab12").status_code == 404
    for bad in ("..", "%2e%2e%2fetc", "06122026_100000_AB12", "x", "06122026_100000_ab12%00"):
        assert env.client.get(f"/api/jobs/{bad}").status_code in (404, 422), bad
    assert env.client.get("/api/jobs/06122026_100000_ab12?lines=100000").status_code == 422


def test_job_links_its_run_once_the_manifest_exists(env):
    jid = _job_on_disk(env)
    stamp = "06122026_100500"
    logs = env.root / "logs" / "local" / "single" / "m"
    logs.mkdir(parents=True)
    (logs / f"run_{stamp}.json").write_text(json.dumps({"job_id": jid, "run_id": stamp}))
    env.mp.setattr(env.app.state.store, "get", lambda rid: object() if rid == stamp else None)
    assert env.client.get(f"/api/jobs/{jid}").json()["run_id"] == stamp
    assert env.client.get("/api/jobs").json()[0]["run_id"] == stamp


def test_job_tail_is_capped(env):
    jid = _job_on_disk(env, log="y" * 200_000)
    out = env.client.get(f"/api/jobs/{jid}?lines=1000").json()
    assert out["tail_truncated"] is True and len(out["tail"]) == launch_mod.MAX_TAIL_CHARS


def test_stop_calls_the_runner_only_for_a_running_job(env):
    jid = _job_on_disk(env)
    h = {**GOOD, "X-Paravit-Action": "stop"}
    assert env.client.post(f"/api/jobs/{jid}/stop", json={}, headers=h).status_code == 409   # not running
    env.mp.setattr(runner, "status", lambda job_id, jobs_dir=None: runner.RUNNING
                   if not (Path(jobs_dir) / job_id / EXIT_FILE).exists() else runner.FAILED)
    r = env.client.post(f"/api/jobs/{jid}/stop", json={}, headers=h)
    assert r.status_code == 200 and env.calls["stop"] == [jid] and r.json()["status"] == "failed"


def test_stop_rejects_bad_ids_and_the_guard(env):
    h = {**GOOD, "X-Paravit-Action": "stop"}
    assert env.client.post("/api/jobs/..%2f..%2fetc/stop", json={}, headers=h).status_code in (404, 422)
    assert env.client.post("/api/jobs/not-an-id/stop", json={}, headers=h).status_code == 422
    jid = _job_on_disk(env)
    assert env.client.post(f"/api/jobs/{jid}/stop", json={}, headers=GOOD).status_code == 403
    assert env.client.post(f"/api/jobs/{jid}/stop", json={}, headers={**h, "Origin": "https://evil.example"}).status_code == 403
    assert env.client.post(f"/api/jobs/{jid}/stop", json={"x": 1}, headers=h).status_code == 422
    assert env.calls["stop"] == []
    assert env.client.post("/api/jobs/06122026_100000_ffff/stop", json={}, headers=h).status_code == 404


def test_spanish_phrases_come_from_the_server(env):
    out = post(env, "/api/launch/check", form(epochs=2), headers={**GOOD, "X-Paravit-Action": "check", "X-Paravit-Lang": "es"}).json()
    assert out["checks"][0]["label"] == "Formulario" and out["checks"][0]["detail"] == "Válido."
