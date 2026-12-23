"""Benchmarks desde la web (src/jobs/benchmarks.py, src/api/benchmark_routes.py): qué se acepta, cuándo
está ocupada la GPU, cómo se lee el avance y las rutas. No se mide nada: el proceso es un script falso."""
from __future__ import annotations

import sys
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.jobs import benchmarks, hardware, preflight, queue_worker, runner  # noqa: E402
from src.jobs.spec import JobSpec  # noqa: E402

CONFIG = "configs/train.yaml"
MEASURE = {"X-Paravit-Action": "benchmark"}
STOP = {"X-Paravit-Action": "stop"}
REPORT = "benchmark_22122026_101112"
OUTPUT = f"""Cargando modelo vit_tiny_patch16_224...
Perfilando CPU y disco...
Benchmark 1/2: batch=16, trace=off...
Benchmark 2/2: batch=32, trace=off...
  → CSV guardado: logs/local/benchmark/{REPORT}.csv"""


def _gpu(used=100, processes=()):
    return hardware.GpuInfo(0, "RTX 3060 Ti", 8192, used, 0, tuple(processes), "GPU-0")


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A temporary project whose benchmarks run ``script`` instead of measuring."""
    monkeypatch.setattr(hardware, "gpus", lambda runner=None: [_gpu()])

    def fake(script: str):
        monkeypatch.setattr(benchmarks.BenchSpec, "command", lambda self: [sys.executable, "-u", "-c", script])

    fake(f"print({OUTPUT!r})")
    return tmp_path, fake


def _wait(jobs_dir, status, what=lambda b: True):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        b = benchmarks.recent(jobs_dir)[0]
        if b.status == status and what(b):
            return b
        time.sleep(0.05)
    raise AssertionError(benchmarks.recent(jobs_dir)[0])


def _spec(**over):
    return benchmarks.BenchSpec(**{"config": CONFIG, "batch_sizes": (32, 16), **over})


def test_the_command_is_that_of_the_cli_unbuffered():
    cmd = _spec(model="vit_tiny_patch16_224", precision="amp", compare_precision=True, tracing=True).command()
    assert cmd[1:3] == ["-u", "scripts/benchmark.py"]
    text = " ".join(cmd[3:])
    assert text == ("--epochs 30 --config configs/train.yaml --model vit_tiny_patch16_224 --batch-sizes 16 32 "
                    "--trace-modes off simple --precision amp --compare-precision")
    assert "--trace-modes off --" in " ".join(_spec(precision="amp").command())


def test_the_options_of_a_run_reach_the_command():
    changed = ("model.img_size=384", "training.grad_checkpointing=true")
    assert " ".join(_spec(overrides=changed).command()).endswith(
        "--set model.img_size=384 --set training.grad_checkpointing=true")


def test_it_measures_with_the_options_of_a_run_that_change_its_speed(machine):
    root, _ = machine
    c = _client(root)
    body = {"config": CONFIG, "batch_sizes": [16], "overrides": {"model.img_size": "384"}}
    job = c.post("/api/benchmarks", json=body, headers=MEASURE).json()
    _wait(root / "jobs", runner.FINISHED)
    kept = next(j for j in runner.list_jobs(benchmarks.folder(root / "jobs")) if j["id"] == job["id"])
    assert kept["spec"]["overrides"] == ["model.img_size=384"]
    for bad in ({"output.env": "x"}, {"training.lr": "1"}, {"model.img_size": "-1"}):
        assert c.post("/api/benchmarks", json={**body, "overrides": bad}, headers=MEASURE).status_code == 422


def test_nobody_starts_on_the_gpu_while_somebody_else_checks_it(machine):
    import threading

    from src.jobs import job_queue
    root, _ = machine
    done = threading.Event()

    def start():
        benchmarks.start(_spec(), root)
        done.set()
    with job_queue.launching(root):
        threading.Thread(target=start, daemon=True).start()
        assert not done.wait(0.4)
    assert done.wait(10)


@pytest.mark.parametrize("over", [
    {"config": "../etc/passwd"}, {"config": "configs/no_such.yaml"}, {"model": "--device"}, {"model": "a;b"},
    {"batch_sizes": ()}, {"batch_sizes": (0,)}, {"batch_sizes": tuple(range(1, 10))}, {"precision": "int8"}, {"gpu": -1}])
def test_what_is_not_on_the_whitelist_is_refused(tmp_path, over):
    with pytest.raises(benchmarks.Refused):
        benchmarks.start(_spec(**over), tmp_path)
    assert not benchmarks.folder(tmp_path).exists()


def test_it_follows_the_steps_and_finds_the_report(machine):
    root, _ = machine
    benchmarks.start(_spec(), root)
    b = _wait(root, runner.FINISHED)
    assert (b.step, b.steps, b.batch, b.report, b.error) == (2, 2, 32, REPORT, "")
    assert b.batch_sizes == [32, 16] and b.gpu == 0


def test_a_failure_gives_its_last_line(machine):
    root, fake = machine
    fake("import sys; print('Cargando modelo x...'); sys.exit('[error] no hay particion')")
    benchmarks.start(_spec(), root)
    b = _wait(root, runner.FAILED)
    assert b.error == "[error] no hay particion" and b.report is None and b.step == 0


def test_the_gpu_has_to_be_free_and_trainings_see_the_benchmark(machine, monkeypatch):
    root, fake = machine
    fake("import time; print('Benchmark 1/2: batch=16, trace=off...'); time.sleep(60)")
    job = benchmarks.start(_spec(), root)
    b = _wait(root, runner.RUNNING, lambda b: b.step == 1)
    assert b.batch == 16
    try:
        with pytest.raises(benchmarks.Busy) as err:
            benchmarks.start(_spec(), root)
        assert (err.value.by, err.value.detail) == ("job", job)
        # The queue waits for it and Launch says it clashes on that GPU.
        assert queue_worker.busy(root)
        check = {c.name: c for c in preflight.preflight(JobSpec(config=CONFIG, gpus=(0,)), [_gpu()], root)}[preflight.CLASH]
        assert not check.ok and job in check.detail
        # It is no training: the list of jobs does not show it.
        assert runner.list_jobs(root) == []
    finally:
        benchmarks.stop(job, root)
    b = benchmarks.recent(root)[0]
    assert b.stopped and b.status == runner.FAILED and b.error == ""
    assert not queue_worker.busy(root)

    monkeypatch.setattr(hardware, "gpus", lambda runner=None: [_gpu(3000, [(1, "python")])])
    with pytest.raises(benchmarks.Busy) as err:
        benchmarks.start(_spec(), root)
    assert (err.value.by, err.value.detail) == ("other", "3000")
    monkeypatch.setattr(hardware, "gpus", lambda runner=None: [])
    with pytest.raises(benchmarks.Busy) as err:
        benchmarks.start(_spec(), root)
    assert err.value.by == "missing"


def _client(root, **kwargs):
    return TestClient(create_app(root, root / "dist", **kwargs), base_url="http://127.0.0.1")


def test_the_routes_start_list_and_stop(machine):
    root, fake = machine
    fake("import time; time.sleep(60)")
    c = _client(root)
    assert c.get("/api/benchmarks").json() == []
    body = {"config": CONFIG, "batch_sizes": [16, 32], "model": "vit_tiny_patch16_224", "precision": "amp"}
    assert c.post("/api/benchmarks", json=body).status_code == 403                       # without the header
    job = c.post("/api/benchmarks", json=body, headers=MEASURE).json()
    assert job["status"] == "running" and job["precision"] == "amp" and job["step"] == 0
    again = c.post("/api/benchmarks", json=body, headers={**MEASURE, "X-Paravit-Lang": "es"})
    assert again.status_code == 409 and job["id"] in again.json()["detail"] and "Un benchmark necesita" in again.json()["detail"]
    assert c.post(f"/api/benchmarks/{job['id']}/stop", json={}, headers=STOP).json()["stopped"]
    assert c.post("/api/benchmarks/01012026_000000_abcd/stop", json={}, headers=STOP).status_code == 404
    assert c.post("/api/benchmarks", json={**body, "config": "configs/x.yaml"}, headers=MEASURE).status_code == 422
    assert c.post("/api/benchmarks", json={**body, "batch_sizes": []}, headers=MEASURE).status_code == 422
    assert c.post("/api/benchmarks", json={**body, "device": 1}, headers=MEASURE).status_code == 422


def test_read_only_never_measures(machine):
    root, _ = machine
    c = _client(root, read_only=True)
    assert c.post("/api/benchmarks", json={"config": CONFIG, "batch_sizes": [16]}, headers=MEASURE).status_code == 403
    assert not benchmarks.folder(root / "jobs").exists()
