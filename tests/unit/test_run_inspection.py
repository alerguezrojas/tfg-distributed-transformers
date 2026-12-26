"""Completar un run con sus pesos desde la web (src/jobs/inspections.py, src/api/inspection_routes.py): qué se
ofrece, cuándo está ocupada la GPU y cómo se sigue. No se lee ningún peso: el proceso es un script falso; el de
verdad está en tests/integration/test_afterwards.py."""
from __future__ import annotations

import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from src.api import cases, inspection_routes  # noqa: E402
from src.api.app import create_app  # noqa: E402
from src.cli import app as cli  # noqa: E402
from src.commands import build_inspect_cmd  # noqa: E402
from src.jobs import hardware, inspections, preflight, runner  # noqa: E402
from src.runs import weights  # noqa: E402
from tests.unit.test_api_classify import FOLDER, HOST, TS, make_run  # noqa: E402

GOOD = {"X-Paravit-Action": "inspect", "X-Paravit-Lang": "es"}
SLOW = "import time; print('Validación 1/4', flush=True); time.sleep(30)"


def _gpu(index=0, used=100, processes=()):
    return hardware.GpuInfo(index, "RTX 3060 Ti", 8192, used, 0, tuple(processes), f"GPU-{index}")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A run with its weights, whose inspection runs ``script`` instead of the real one."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(hardware, "gpus", lambda runner=None: [_gpu()])
    monkeypatch.setattr(inspection_routes, "downloaded_models", set)        # not what this machine has
    make_run(tmp_path)
    log = tmp_path.joinpath("logs", "local", *FOLDER, f"train_{TS}.log")
    os.utime(log, (time.time() - 86_400,) * 2)              # a log just written is a run in progress
    asked = []

    def fake(script):
        def command(run_id, root, device):
            asked.append(device)
            return [sys.executable, "-u", "-c", script]
        monkeypatch.setattr(inspections, "command", command)
    fake("print('ok')")
    client = TestClient(create_app(tmp_path, dist=tmp_path / "none"), base_url=HOST)
    run_id = client.get("/api/runs").json()[0]["id"]
    yield client, f"/api/runs/{run_id}/inspection", tmp_path, fake, asked
    jobs = tmp_path / "jobs" / "inspections"
    for job in runner.list_jobs(jobs) if jobs.is_dir() else []:
        if preflight.occupies(job):
            runner.stop(job["id"], jobs_dir=jobs)


def _wait(client, url, state):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        j = client.get(url, headers=GOOD).json()
        if j["state"] == state and (state != "running" or j["share"]):
            return j
        time.sleep(0.05)
    raise AssertionError(j)


def _inspected(root, *, blocks, after=None):
    """The folder of the monitor, with three epochs."""
    folder = root.joinpath("logs", "local", *FOLDER, f"inspect_{TS}")
    folder.mkdir()
    np.savez(folder / "monitor_set.npz", task=np.array("multiclass"))
    for e in (1, 2, 3):
        np.savez(folder / f"epoch_{e:03d}.npz", probs=np.ones(2), **({"depth_plane": np.zeros(1)} if e in blocks else {}))
    if after:
        (folder / "after.json").write_text(json.dumps(after), encoding="utf-8")
    return folder


# ── What is offered ─────────────────────────────────────────────────────────────

def test_a_run_with_weights_and_no_monitor_can_be_completed(env):
    client, url, *_ = env
    assert client.get(url).json() == {"missing": "everything", "possible": True, "state": "none", "share": None, "error": "", "added": None}


@pytest.mark.parametrize("blocks, after, missing, added", [
    ((), None, "blocks", None),
    ((1, 3), None, "nothing", None),
    ((2,), {"epoch": 2, "added": ["depth_blocks"]}, "nothing", {"epoch": 2, "everything": False}),
    ((2,), {"epoch": 2, "added": ["all"]}, "nothing", {"epoch": 2, "everything": True}),
    ((), {"epoch": "?"}, "blocks", None),
    ((1, 2, 3), {"epoch": 2, "added": ["depth_same"]}, "nothing", None),
])
def test_what_a_monitored_run_lacks(env, blocks, after, missing, added):
    client, url, root, *_ = env
    _inspected(root, blocks=blocks, after=after)
    j = client.get(url).json()
    assert (j["missing"], j["added"], j["possible"]) == (missing, added, missing != "nothing")


@pytest.mark.parametrize("change, here, missing", [
    ({}, True, "start"), ({}, False, "nothing"), ({"pretrained": False}, True, "nothing"), ({"resume": True}, True, "nothing"),
    ({"ckpt": False}, True, "nothing"), ({"start": True}, True, "nothing"),
])
def test_how_it_was_before_training_is_offered_if_it_can_be_read(env, monkeypatch, change, here, missing):
    client, url, root, *_ = env
    folder = _inspected(root, blocks=(1, 2, 3))
    model = FOLDER[-1]
    monkeypatch.setattr(inspection_routes, "downloaded_models", lambda: {f"{model}.a_tag"} if here else {"other.a_tag"})
    path = root.joinpath("logs", "local", *FOLDER, f"run_{TS}.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if "pretrained" in change:
        manifest["config"]["model"]["pretrained"] = False
    if "resume" in change:
        manifest["command"] = "scripts/train_single_gpu.py --resume x"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    if "ckpt" in change:
        root.joinpath("checkpoints", "local", *FOLDER, TS, "best.pt").unlink()
    if "start" in change:
        (folder / "start.npz").touch()
    j = client.get(url).json()
    assert (j["missing"], j["possible"]) == (missing, missing == "start")


@pytest.mark.parametrize("model, here", [
    ("convnext_tiny.fb_in22k", True), ("convnext_tiny.fb_in1k", False), ("convnext_tiny", True), ("resnet50", False)])
def test_the_weights_it_started_from_are_the_ones_of_its_tag(monkeypatch, model, here):
    monkeypatch.setattr(inspection_routes, "downloaded_models", lambda: {"convnext_tiny.fb_in22k"})
    monkeypatch.setattr(inspection_routes, "read_manifest", lambda path: {"config": {"model": {"pretrained": True}}})
    assert inspection_routes._start_here(SimpleNamespace(model=model, manifest_path=None)) is here


def test_nothing_is_offered_without_the_weights(env):
    client, url, root, _, asked = env
    root.joinpath("checkpoints", "local", *FOLDER, TS, "best.pt").unlink()
    assert client.get(url).json()["possible"] is False
    r = client.post(url, json={}, headers=GOOD)
    assert r.status_code == 409 and "checkpoint" in r.json()["detail"] and not asked


def test_a_run_that_already_has_it_is_left_alone(env):
    client, url, root, _, asked = env
    _inspected(root, blocks=(1,))
    r = client.post(url, json={}, headers=GOOD)
    assert r.status_code == 409 and r.json()["detail"] == "Este run ya lo tiene." and not asked


def test_the_routes_are_guarded(env):
    client, url, root, _, asked = env
    assert client.post(url, json={}).status_code == 403                                     # no header of the page
    assert client.post(url, json={}, headers={**GOOD, "Origin": "http://evil.example"}).status_code == 403
    assert client.get("/api/runs/31122099_000000/inspection").status_code == 404
    assert client.post("/api/runs/31122099_000000/inspection", json={}, headers=GOOD).status_code == 404
    reading = TestClient(create_app(root, dist=root / "none", read_only=True), base_url=HOST)
    assert reading.post(url, json={}, headers=GOOD).status_code == 403 and not asked


# ── The process ─────────────────────────────────────────────────────────────────

def test_it_is_followed_and_not_started_twice(env):
    client, url, root, fake, asked = env
    fake(SLOW)
    assert client.post(url, json={}, headers=GOOD).json()["state"] == "running"
    assert _wait(client, url, "running")["share"] == 0.25
    assert client.post(url, json={}, headers=GOOD).status_code == 200 and asked == ["cuda"]
    jobs = root / "jobs"
    assert [j["spec"]["run_id"] for j in preflight.occupying(jobs)] == [runner.list_jobs(jobs / "inspections")[0]["spec"]["run_id"]]
    with pytest.raises(inspections.Busy) as busy:           # nor another run while the GPU is taken
        inspections.start("other", root, jobs)
    assert busy.value.job


def test_a_failure_says_why_and_can_be_tried_again(env):
    client, url, root, fake, _ = env
    fake("import sys; sys.exit('ERROR: los pesos no dan las respuestas. No se ha guardado nada.')")
    client.post(url, json={}, headers=GOOD)
    assert _wait(client, url, "failed")["error"] == "los pesos no dan las respuestas."      # the page says the rest
    fake("import os; print('Validación 3/4', flush=True); os.kill(os.getpid(), 9)")
    client.post(url, json={}, headers=GOOD)
    assert _wait(client, url, "failed")["error"] == "el proceso se cortó sin terminar."
    fake("raise ValueError('bad file')")
    client.post(url, json={}, headers=GOOD)
    assert _wait(client, url, "failed")["error"] == "ValueError: bad file"
    fake(SLOW)
    assert client.post(url, json={}, headers=GOOD).json()["state"] == "running"
    assert len(runner.list_jobs(root / "jobs" / "inspections")) == 1                        # only the last try is kept


@pytest.mark.parametrize("gpus, device", [([], ["cpu"]), ([_gpu(0, used=6000, processes=("python",)), _gpu(1)], ["cuda"])])
def test_where_it_runs(env, monkeypatch, gpus, device):
    client, url, root, _, asked = env
    monkeypatch.setattr(hardware, "gpus", lambda runner=None: gpus)
    assert client.post(url, json={}, headers=GOOD).status_code == 200
    assert asked == device


def test_it_waits_for_a_gpu_that_another_process_uses(env, monkeypatch):
    client, url, _, _, asked = env
    monkeypatch.setattr(hardware, "gpus", lambda runner=None: [_gpu(used=6000, processes=("python",))])
    r = client.post(url, json={}, headers=GOOD)
    assert r.status_code == 409 and "GPU" in r.json()["detail"] and not asked


# ── The pieces ──────────────────────────────────────────────────────────────────

def test_the_command_goes_to_the_script_of_this_code(tmp_path):
    cmd = inspections.command(TS, tmp_path, "cpu")
    assert cmd[2].endswith("scripts/inspect_run.py") and cmd[3:] == [TS, "--root", str(tmp_path), "--device", "cpu"]
    assert build_inspect_cmd(TS, device="cpu", batch_size=8, machine="local")[1:] == [
        "scripts/inspect_run.py", TS, "--device", "cpu", "--batch-size", "8", "--machine", "local"]
    assert build_inspect_cmd(TS)[1:] == ["scripts/inspect_run.py", TS]
    res = CliRunner().invoke(cli, ["inspect", TS, "--dry-run"])
    assert res.exit_code == 0 and "not executed" in res.output


def test_a_run_in_progress_is_not_read(env):
    client, url, root, *_ = env
    root.joinpath("logs", "local", *FOLDER, f"train_{TS}.log").touch()
    assert client.get(url).json()["possible"] is False
    assert client.post(url, json={}, headers=GOOD).json()["detail"] == "El run no ha terminado."


def test_the_epoch_completed_later_counts_although_it_is_in_the_middle(tmp_path):
    root = tmp_path
    root.joinpath("logs", "local", *FOLDER).mkdir(parents=True)
    folder = _inspected(root, blocks=(2,))
    assert not cases.with_key(folder, "depth_plane")       # only the first and the last are opened
    (folder / "after.json").write_text('{"epoch": 2, "added": ["depth_blocks"]}', encoding="utf-8")
    assert cases.with_key(folder, "depth_plane") and cases.added_after(folder) == (2, False)
    (folder / "after.json").write_text("half a fi", encoding="utf-8")
    assert cases.added_after(folder) is None and cases.added_after(None) is None


@pytest.mark.parametrize("epoch, metrics, found", [
    (2, {"loss": 0.5, "f1": 0.7}, 2),
    (12, {"loss": 0.50001, "f1": 0.7, "accuracy": 0.1}, 2),      # resumed: 10 epochs before; the log rounds
    (3, {"f1": 0.7}, 3),                                          # two epochs would do and it says which
    (13, {"f1": 0.7}, None),
    (1, {"loss": 0.5, "f1": 0.7}, 2),
    (2, {"loss": 0.6, "f1": 0.7}, None),
    (2, {"qwk": 0.3}, None),                                      # nothing in common with the table
    (2, {"loss": float("nan")}, None),
])
def test_which_epoch_the_weights_are_of(epoch, metrics, found):
    table = pd.DataFrame({"epoch": [1, 2, 3], "val_loss": [0.9, 0.5, 0.4], "val_f1": [0.2, 0.7, 0.7]})
    assert weights.epoch_of(table, epoch, metrics) == found
    assert weights.epoch_of(pd.DataFrame(), epoch, metrics) is None


def test_which_weights_are_taken(tmp_path):
    assert weights.in_folder(tmp_path) is None
    for name in ("checkpoint_epoch_002.pt", "last.pt", "best.pt"):
        (tmp_path / name).touch()
        assert weights.in_folder(tmp_path).name == name
