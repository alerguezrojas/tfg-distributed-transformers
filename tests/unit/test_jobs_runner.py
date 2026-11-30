"""src/jobs/runner.py y preflight.py con comandos falsos (sin GPU; no dejan procesos vivos)."""
import os
import sys
import time
from dataclasses import replace

import pytest

from src import cli
from src.jobs import hardware, runner
from src.jobs.preflight import preflight
from src.jobs.spec import JobSpec

CONFIG = "configs/train.yaml"
SLEEP = [sys.executable, "-c", "import time; time.sleep(30)"]
EXIT3 = [sys.executable, "-c", "import sys; sys.exit(3)"]
OK = [sys.executable, "-c", "print('hola')"]
TIMEOUT_S = 15
STAMP_FORMAT = "%d%m%Y_%H%M%S"
CLASH = "no clash with other jobs"
NO_PROFILE = lambda *a, **k: None  # noqa: E731


@pytest.fixture
def fake_cmd(monkeypatch):
    """Sustituye el comando de entrenamiento por uno falso (``box['cmd']``)."""
    box = {"cmd": OK}
    monkeypatch.setattr(cli, "build_train_cmd", lambda *a, **k: list(box["cmd"]))
    return box


@pytest.fixture
def started(tmp_path):
    """Lista de jobs lanzados; al terminar el test se paran todos."""
    records = []
    yield records
    for rec in records:
        runner.stop(rec.id, timeout=3, jobs_dir=tmp_path)


def _wait(job_id, tmp_path, until):
    deadline = time.monotonic() + TIMEOUT_S
    while time.monotonic() < deadline:
        if runner.status(job_id, tmp_path) in until:
            return
        time.sleep(0.05)
    pytest.fail("timeout esperando al job")


def test_launch_writes_job_json_and_finishes(fake_cmd, tmp_path, started):
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.FINISHED})
    assert (tmp_path / rec.id / "output.log").read_text().strip() == "hola"
    assert runner.exit_info(rec.id, tmp_path)["exit_code"] == 0
    loaded = runner.load(rec.id, tmp_path)
    assert loaded.pid == rec.pid
    assert loaded.command[0] == "python"
    assert sys.executable not in loaded.command


def test_failed_exit_code(fake_cmd, tmp_path, started):
    fake_cmd["cmd"] = EXIT3
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.FAILED})
    assert runner.exit_info(rec.id, tmp_path)["exit_code"] == 3


def test_stop_kills_the_whole_group(fake_cmd, tmp_path, started):
    fake_cmd["cmd"] = SLEEP
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.RUNNING})
    assert runner.stop(rec.id, timeout=5, jobs_dir=tmp_path) == runner.FAILED
    assert runner.exit_info(rec.id, tmp_path)["stopped"] is True
    with pytest.raises(ProcessLookupError):
        os.killpg(rec.pgid, 0)


def test_launch_sets_cuda_visible_devices(fake_cmd, tmp_path, started):
    fake_cmd["cmd"] = [sys.executable, "-c",
                       "import os; print(os.environ['CUDA_VISIBLE_DEVICES'])"]
    rec = runner.launch(JobSpec(strategy="ddp", n_gpus=2, gpus=(1, 3), config=CONFIG), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.FINISHED})
    assert (tmp_path / rec.id / "output.log").read_text().strip() == "1,3"


def test_launch_rejects_invalid_spec(tmp_path):
    with pytest.raises(ValueError):
        runner.launch(JobSpec(config="../x.yaml"), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_unknown_and_bad_ids(tmp_path):
    assert runner.status("01012026_000000_abcd", tmp_path) == runner.UNKNOWN
    with pytest.raises(ValueError):
        runner.status("../etc", tmp_path)
    with pytest.raises(ValueError):
        runner.stop("01012026_000000_abcd", jobs_dir=tmp_path)


def test_list_jobs_newest_first(fake_cmd, tmp_path, started):
    first = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(first)
    second = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(second)
    ids = [j["id"] for j in runner.list_jobs(tmp_path)]
    assert set(ids) == {first.id, second.id}
    assert ids == sorted(ids, reverse=True)


def test_never_signals_own_group():
    with pytest.raises(ValueError):
        runner._signal_group(os.getpgrp(), 0)


def _fake_run(logs, stamp):
    folder = logs / "local" / "single" / "m"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"run_{stamp}.json").write_text("{}")


def _stamp_after(rec, seconds):
    return time.strftime(STAMP_FORMAT, time.localtime(rec.started + seconds))


def test_attach_run_from_logs_folder(fake_cmd, tmp_path, started):
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    logs = tmp_path / "logs"
    _fake_run(logs, "01012000_000000")                      # anterior al job: se ignora
    assert runner.attach_run(rec.id, tmp_path, logs) is None
    stamp = _stamp_after(rec, 5)
    _fake_run(logs, stamp)
    assert runner.attach_run(rec.id, tmp_path, logs) == stamp
    assert runner.load(rec.id, tmp_path).run_stamp == stamp


def test_attach_run_prefers_the_stamp_in_the_log(fake_cmd, tmp_path, started):
    fake_cmd["cmd"] = [sys.executable, "-c", "print('log: train_05052030_101010.log')"]
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.FINISHED})
    logs = tmp_path / "logs"
    _fake_run(logs, "05052030_101010")
    assert runner.attach_run(rec.id, tmp_path, logs) == "05052030_101010"


def test_attach_run_skips_stamps_of_other_jobs(fake_cmd, tmp_path, started):
    first = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(first)
    second = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(second)
    logs = tmp_path / "logs"
    early, late = _stamp_after(second, 5), _stamp_after(second, 9)
    _fake_run(logs, early)
    _fake_run(logs, late)
    assert runner.attach_run(first.id, tmp_path, logs) == early
    assert runner.attach_run(second.id, tmp_path, logs) == late


# ── preflight ────────────────────────────────────────────────────────────────────────────

def _gpu(index, used):
    return hardware.GpuInfo(index, "Fake", 8000, used, 0)


def _by_name(checks):
    return {c.name: c for c in checks}


def test_preflight_ok(monkeypatch, tmp_path):
    monkeypatch.setattr("src.machine.select_machine", NO_PROFILE)
    checks = _by_name(preflight(JobSpec(config=CONFIG, gpus=(0,)), [_gpu(0, 10)], tmp_path))
    assert checks["spec"].ok
    assert checks["gpus exist"].ok
    assert checks["gpus free"].ok
    assert checks[CLASH].ok


def test_preflight_busy_and_missing_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr("src.machine.select_machine", NO_PROFILE)
    checks = _by_name(preflight(JobSpec(config=CONFIG, gpus=(0, 5)), [_gpu(0, 4000)], tmp_path))
    assert not checks["gpus exist"].ok
    assert not checks["gpus free"].ok


def test_preflight_clash_with_running_job(monkeypatch, fake_cmd, tmp_path, started):
    monkeypatch.setattr("src.machine.select_machine", NO_PROFILE)
    fake_cmd["cmd"] = SLEEP
    spec = JobSpec(config=CONFIG, gpus=(0,))
    rec = runner.launch(spec, tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.RUNNING})
    assert not _by_name(preflight(spec, [_gpu(0, 10)], tmp_path))[CLASH].ok
    other = replace(spec, gpus=(1,))
    assert _by_name(preflight(other, [_gpu(1, 10)], tmp_path))[CLASH].ok


def test_preflight_missing_data_root(monkeypatch, tmp_path):
    monkeypatch.setattr("src.machine.select_machine", NO_PROFILE)
    monkeypatch.setattr("src.config_io.load_config",
                        lambda p: {"data": {"root": str(tmp_path / "no-existe")}})
    assert not _by_name(preflight(JobSpec(config=CONFIG), [], tmp_path))["dataset"].ok
    monkeypatch.setattr("src.config_io.load_config", lambda p: {"data": {"root": str(tmp_path)}})
    assert _by_name(preflight(JobSpec(config=CONFIG), [], tmp_path))["dataset"].ok
