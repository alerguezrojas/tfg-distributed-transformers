"""Disk space per run and the deletion of its checkpoints. Everything on temporary folders."""
import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from src import disk_usage
from src.api.app import create_app
from src.disk_usage import CheckpointFile, RunRef
from src.jobs import runner

A, B = "01122026_100000", "02122026_100000"
HEADERS = {"X-Paravit-Action": "disk-delete"}
URL = "/api/disk/checkpoints/delete"


def _write(path, size=8192, age=7200):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(os.urandom(size))
    _age(path, age)
    return path


def _age(path, seconds=7200):
    t = time.time() - seconds
    os.utime(path, (t, t))


def _blocks(*paths):
    return sum(p.stat().st_blocks * 512 for p in paths)


def _run(root, stamp, env="local", model="vit", manifest=None, age=7200):
    folder = root / "logs" / env / "single" / model
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"train_{stamp}.log"
    log.write_text("Entrenamiento completado\n", encoding="utf-8")
    run = folder / f"run_{stamp}.json"
    run.write_text(json.dumps({"type": "run_manifest", "v": 1, "run_id": stamp, "model": model,
                               **(manifest or {})}), encoding="utf-8")
    _age(log, age)
    _age(run, age)
    return folder


def _ckpt(root, stamp, env="local", model="vit", names=("best.pt", "last.pt"), **kw):
    folder = root / "checkpoints" / env / "single" / model / stamp
    for name in names:
        _write(folder / name, **kw)
    return folder


def _refs(root, *stamps, env="local"):
    return [RunRef(s, root / "logs" / env / "single" / "vit", s) for s in stamps]


def _snapshot(folder):
    return sorted((str(p), p.lstat().st_size) for p in folder.rglob("*"))


# ── accounting ────────────────────────────────────────────────────────────────

def test_sizes_per_run_and_hard_links_counted_once(tmp_path):
    folder = _run(tmp_path, A)
    _run(tmp_path, B)
    one = _write(folder / f"inspect_{A}" / "monitor_set.npz", 40_000)
    two = folder / f"inspect_{B}" / "monitor_set.npz"
    two.parent.mkdir()
    os.link(one, two)
    own = _write(folder / f"inspect_{B}" / "epoch_001.npz", 20_000)
    bench = _write(tmp_path / "logs" / "local" / "benchmark" / "benchmark_03122026_100000.csv")
    ck = _ckpt(tmp_path, A)
    scan = disk_usage.scan(tmp_path, _refs(tmp_path, A, B))

    a, b = scan.runs[A], scan.runs[B]
    a_logs = _blocks(folder / f"train_{A}.log", folder / f"run_{A}.json", one)
    b_logs = _blocks(folder / f"train_{B}.log", folder / f"run_{B}.json", two, own)
    assert (a.logs_bytes, b.logs_bytes) == (a_logs, b_logs)
    assert a.shared_bytes == b.shared_bytes == _blocks(one)
    assert a.checkpoints_bytes == _blocks(ck / "best.pt", ck / "last.pt")
    assert a.total_bytes == a.logs_bytes + a.checkpoints_bytes
    assert scan.other_logs_bytes == _blocks(bench)
    assert scan.logs_bytes == a_logs + b_logs + _blocks(bench) - _blocks(one)      # once
    assert scan.total_bytes == scan.logs_bytes + scan.checkpoints_bytes
    assert [(f.name, f.size) for f in a.files] == [("best.pt", 8192), ("last.pt", 8192)]
    assert b.files == [] and b.folder is None


def test_first_level_links_are_followed_and_deeper_ones_are_not(tmp_path):
    _run(tmp_path, A)
    disk = tmp_path / "other_disk"
    outside = _write(tmp_path / "elsewhere" / "secret.pt", 50_000)
    _write(disk / "single" / "vit" / A / "best.pt")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "local").symlink_to(disk)
    (disk / "single" / "vit" / A / "last.pt").symlink_to(outside)
    (disk / "deeper").symlink_to(outside.parent)
    scan = disk_usage.scan(tmp_path, _refs(tmp_path, A))
    assert [f.name for f in scan.runs[A].files] == ["best.pt"]
    assert scan.checkpoints_bytes == _blocks(disk / "single" / "vit" / A / "best.pt")
    assert scan.unassigned == []
    assert any("checkpoints/local" in f.paths for f in scan.filesystems)
    assert all(f.free_bytes > 0 for f in scan.filesystems)


def test_a_link_to_the_project_or_into_logs_is_not_walked(tmp_path):
    folder = _run(tmp_path, A)
    _write(folder / "stray.pt")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "up").symlink_to(tmp_path)
    (tmp_path / "checkpoints" / "local").symlink_to(tmp_path / "logs" / "local")
    scan = disk_usage.scan(tmp_path, _refs(tmp_path, A))
    assert scan.checkpoints_bytes == 0 and scan.runs[A].folder is None


def test_checkpoints_of_no_run_are_apart(tmp_path):
    _run(tmp_path, A)
    loose = _write(tmp_path / "checkpoints" / "single_gpu" / "checkpoint_epoch_001.pt")
    old = _ckpt(tmp_path, B, names=("best.pt",))
    scan = disk_usage.scan(tmp_path, _refs(tmp_path, A))
    assert {(u.folder, u.files, u.bytes) for u in scan.unassigned} == {
        ("checkpoints/single_gpu", 1, _blocks(loose)),
        (f"checkpoints/local/single/vit/{B}", 1, _blocks(old / "best.pt"))}


def test_the_folder_comes_from_the_config_only_inside_checkpoints(tmp_path):
    _run(tmp_path, A, env="kaggle")
    _write(tmp_path / "checkpoints" / "t4" / "single" / "vit" / A / "best.pt")
    ref = RunRef(A, tmp_path / "logs" / "kaggle" / "single" / "vit", A, "checkpoints/t4")
    assert disk_usage.scan(tmp_path, [ref]).runs[A].folder is not None
    for bad in ("checkpoints/../checkpoints/t4", "logs/kaggle", "checkpoints", "<data_root:x>/checkpoints/t4"):
        ref = RunRef(A, tmp_path / "logs" / "kaggle" / "single" / "vit", A, bad)
        assert disk_usage.scan(tmp_path, [ref]).runs[A].folder is None, bad


def test_a_folder_that_several_runs_claim_has_no_owner(tmp_path):
    _ckpt(tmp_path, A)
    local = RunRef("own", _run(tmp_path, A), A, "checkpoints/local")
    copy = RunRef("copy", _run(tmp_path, A, env="pc"), A, "checkpoints/local")
    scan = disk_usage.scan(tmp_path, [local, copy])
    assert scan.runs["own"].shared_folder and scan.runs["copy"].shared_folder    # the env decides nothing
    assert scan.runs["own"].files == scan.runs["copy"].files
    # Also when it is only the second place where the other run could have written.
    _ckpt(tmp_path, A, env="pc")
    other = RunRef("other", tmp_path / "logs" / "local" / "single" / "vit", A, "checkpoints/pc")
    scan = disk_usage.scan(tmp_path, [other, RunRef("pc", copy.log_dir, A)])
    assert scan.runs["pc"].shared_folder and scan.runs["other"].shared_folder


def test_an_absolute_config_folder_inside_checkpoints(tmp_path, monkeypatch):
    log_dir = _run(tmp_path, A, env="kaggle")
    disk = tmp_path / "other_disk"
    _write(disk / "single" / "vit" / A / "best.pt")
    _write(tmp_path / "outside" / "single" / "vit" / A / "best.pt")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "t4").symlink_to(disk)
    monkeypatch.setenv("HOME", str(tmp_path))
    for good in (str(tmp_path / "checkpoints" / "t4"), str(disk), "~/checkpoints/t4"):
        assert disk_usage.scan(tmp_path, [RunRef(A, log_dir, A, good)]).runs[A].folder, good
    for bad in (str(tmp_path / "outside"), str(tmp_path / "checkpoints" / "t4" / ".." / "outside"), "~nobody_x/y"):
        assert disk_usage.scan(tmp_path, [RunRef(A, log_dir, A, bad)]).runs[A].folder is None, bad


def test_delete_checks_everything_before_touching_anything(tmp_path):
    folder = _ckpt(tmp_path, A)
    before = _snapshot(folder)
    best, last = CheckpointFile("best.pt", 8192), CheckpointFile("last.pt", 8192)
    for wrong in ([best], [best, last, CheckpointFile("x.pt", 1)], [best, CheckpointFile("last.pt", 1)],
                  [best, best, last], [CheckpointFile("../best.pt", 8192), last], []):
        with pytest.raises(disk_usage.FilesChanged):
            disk_usage.delete_checkpoints(folder, wrong)
    assert _snapshot(folder) == before


def test_delete_refuses_a_folder_that_became_a_link(tmp_path):
    folder = _ckpt(tmp_path, A)
    link = tmp_path / "link"
    link.symlink_to(folder)
    with pytest.raises(OSError):
        disk_usage.delete_checkpoints(link, [CheckpointFile("best.pt", 8192), CheckpointFile("last.pt", 8192)])
    assert (folder / "best.pt").exists()


def test_delete_leaves_links_other_files_and_other_names(tmp_path):
    folder = _ckpt(tmp_path, A)
    outside = _write(tmp_path / "outside.pt")
    (folder / "linked.pt").symlink_to(outside)
    preds = _write(folder / "test_preds.npz")
    nested = _write(folder / "sub" / "deep.pt")
    keep = tmp_path / "copy.pt"
    os.link(folder / "best.pt", keep)
    freed = disk_usage.delete_checkpoints(
        folder, [CheckpointFile("best.pt", 8192), CheckpointFile("last.pt", 8192)])
    assert freed == _blocks(outside)            # only last.pt: best.pt keeps its other name
    assert not (folder / "best.pt").exists() and not (folder / "last.pt").exists()
    assert keep.exists() and outside.exists() and preds.exists() and nested.exists()
    assert (folder / "linked.pt").is_symlink()


# ── API ───────────────────────────────────────────────────────────────────────

def _client(root, **kw):
    return TestClient(create_app(root, root / "no-dist", **kw), base_url="http://127.0.0.1:8600")


@pytest.fixture
def project(tmp_path):
    _run(tmp_path, A)
    _ckpt(tmp_path, A)
    return tmp_path


def _body(client, run_id=A):
    row = next(r for r in client.get("/api/disk").json()["runs"] if r["id"] == run_id)
    return {"run_id": run_id, "files": row["files"]}


def test_view_and_delete(project):
    client = _client(project)
    view = client.get("/api/disk").json()
    (row,) = view["runs"]
    assert row["blocked"] is None and row["freeable_bytes"] == row["checkpoints_bytes"] > 0
    assert view["total_bytes"] == row["total_bytes"]
    assert client.get("/api/disk/compact").json() == {"freed_bytes": 0}
    logs = _snapshot(project / "logs")
    out = client.post(URL, json=_body(client), headers=HEADERS)
    assert out.status_code == 200 and out.json()["freed_bytes"] == row["checkpoints_bytes"]
    assert list((project / "checkpoints").rglob("*.pt")) == []
    assert (project / "checkpoints" / "local" / "single" / "vit" / A).is_dir()      # no tree removed
    assert _snapshot(project / "logs") == logs
    after = client.get("/api/disk").json()["runs"][0]
    assert after["files"] == [] and after["checkpoints_bytes"] == 0


def _refused(client, project, status=409, body=None, **kw):
    before = _snapshot(project / "checkpoints")
    res = client.post(URL, json=body or _body(client), headers=kw.get("headers", HEADERS))
    assert res.status_code == status, res.text
    assert _snapshot(project / "checkpoints") == before
    return res.json()["detail"]


def test_a_list_that_no_longer_matches(project):
    client = _client(project)
    body = _body(client)
    _write(project / "checkpoints" / "local" / "single" / "vit" / A / "best.pt", 100)
    assert "no longer" in _refused(client, project, body=body)


def test_paths_never_come_from_the_client(project):
    client = _client(project)
    outside = _write(project / "outside.pt")
    body = {"run_id": A, "files": [{"name": "../../../../../outside.pt", "size": 8192}]}
    _refused(client, project, body=body)
    assert outside.exists()


def test_a_run_in_progress_or_just_stopped(tmp_path):
    folder = _run(tmp_path, A)
    _ckpt(tmp_path, A)
    events = folder / f"events_{A}.jsonl"
    events.write_text(json.dumps({"v": 1, "type": "run_start", "time": time.time()}) + "\n", encoding="utf-8")
    client = _client(tmp_path)
    assert client.get("/api/disk").json()["runs"][0]["blocked"] == "running"
    assert "in progress" in _refused(client, tmp_path)
    _age(events, 1800)                              # silent for half an hour
    client = _client(tmp_path)
    assert client.get("/api/disk").json()["runs"][0]["blocked"] == "recent"
    assert "less than an hour" in _refused(client, tmp_path)
    _age(events)
    assert _client(tmp_path).get("/api/disk").json()["runs"][0]["blocked"] is None


def test_a_checkpoint_written_just_now(project):
    _age(project / "checkpoints" / "local" / "single" / "vit" / A / "last.pt", 60)
    assert "less than an hour" in _refused(_client(project), project)


def test_a_run_whose_job_is_alive(tmp_path, monkeypatch):
    _run(tmp_path, A, manifest={"job_id": "job-1"})
    _ckpt(tmp_path, A)
    monkeypatch.setattr(runner, "status", lambda job, jobs_dir=None: runner.RUNNING)
    assert "in progress" in _refused(_client(tmp_path), tmp_path)


def test_a_finished_copy_of_a_run_in_progress_is_not_deleted(tmp_path):
    config = {"config": {"checkpoint": {"dir": "checkpoints/local"}}}
    _run(tmp_path, A, env="local", manifest=config)                     # finished
    going = _run(tmp_path, A, env="pc", manifest=config)                # the same stamp, training
    (going / f"events_{A}.jsonl").write_text(
        json.dumps({"v": 1, "type": "run_start", "time": time.time()}) + "\n", encoding="utf-8")
    _ckpt(tmp_path, A)
    client = _client(tmp_path)
    rows = client.get("/api/disk").json()["runs"]
    assert len(rows) == 2 and all(r["blocked"] in ("shared", "running") for r in rows)
    for row in rows:
        _refused(client, tmp_path, body=_body(client, row["id"]))


def test_the_row_says_how_far_the_run_got(tmp_path):
    folder = _run(tmp_path, A)
    _ckpt(tmp_path, A, names=("best.pt",))
    _write(tmp_path / "checkpoints" / "local" / "single" / "vit" / A / "last.pt.tmp")
    events = folder / f"events_{A}.jsonl"
    lines = [{"v": 1, "type": "run_start", "time": 1.0, "epochs": 30},
             *({"v": 1, "type": "epoch_end", "time": 2.0, "epoch": e, "train_loss": 1.0, "val_loss": 1.0}
               for e in range(1, 6)),
             {"v": 1, "type": "run_end", "time": 3.0, "status": "completed"}]      # stopped by max_hours
    events.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    _age(events)
    (row,) = _client(tmp_path).get("/api/disk").json()["runs"]
    assert (row["epochs_done"], row["planned_epochs"]) == (5, 30) and row["state_label"]
    assert [f["name"] for f in row["leftovers"]] == ["last.pt.tmp"]
    assert [f["name"] for f in row["files"]] == ["best.pt"]


@pytest.mark.parametrize("job_id, content", [
    ("../../etc", None),                                        # not a job id: ValueError
    ("01122026_100000_abcd", '{"id": "01122026_100000_abcd"}'),  # half a record: TypeError
    ("01122026_100000_abcd", '{"id": "0112'),                    # cut off
    (7, None),
])
def test_a_job_that_cannot_be_read_blocks_only_its_run(tmp_path, job_id, content):
    _run(tmp_path, A, manifest={"job_id": job_id})
    _run(tmp_path, B)
    _ckpt(tmp_path, A)
    _ckpt(tmp_path, B)
    if content:
        (tmp_path / "jobs" / job_id).mkdir(parents=True)
        (tmp_path / "jobs" / job_id / "job.json").write_text(content, encoding="utf-8")
    client = _client(tmp_path)
    res = client.get("/api/disk")
    assert res.status_code == 200
    assert {r["id"]: r["blocked"] for r in res.json()["runs"]} == {A: "job_unknown", B: None}
    assert "cannot be read" in _refused(client, tmp_path, body=_body(client))


def test_a_deletion_that_stops_halfway_says_what_is_left(project, monkeypatch):
    client = _client(project)
    body = _body(client)
    unlink = os.unlink

    def fail(path, *args, **kw):
        if path == "last.pt":
            raise PermissionError(13, "no")
        unlink(path, *args, **kw)

    monkeypatch.setattr(disk_usage.os, "unlink", fail)
    res = client.post(URL, json=body, headers=HEADERS)
    assert res.status_code == 500
    assert res.json()["detail"] == "The deletion stopped halfway. Deleted: best.pt. Still there: last.pt."
    folder = project / "checkpoints" / "local" / "single" / "vit" / A
    assert [p.name for p in folder.iterdir()] == ["last.pt"]


def test_invented_and_empty_requests(project):
    other = _run(project, B)                    # a run with no checkpoints of its own
    client = _client(project)
    files = _body(client)["files"]
    for run_id in ("03122026_100000", "../logs"):
        _refused(client, project, 404, {"run_id": run_id, "files": files})
    _refused(client, project, 422, {"run_id": A, "files": []})
    _refused(client, project, 409, {"run_id": B, "files": files})
    assert other.exists()


def test_the_write_guard(project):
    client = _client(project)
    body = _body(client)
    _refused(client, project, 403, body, headers={})
    _refused(client, project, 403, body, headers={"X-Paravit-Action": "note"})
    _refused(client, project, 403, body, headers={**HEADERS, "Origin": "http://evil.example"})
    assert "read-only" in _refused(_client(project, read_only=True), project, 403, body)
    _refused(_client(project, token="t"), project, 403, body)
