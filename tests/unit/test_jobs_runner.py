"""src/jobs/runner.py y preflight.py con comandos falsos (sin GPU; no dejan procesos vivos)."""
import json
import os
import signal
import stat
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from src import commands
from src.jobs import hardware, runner
from src.jobs.preflight import preflight
from src.jobs.spec import JobSpec
from src.jobs.wrap import write_exit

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
    monkeypatch.setattr(commands, "build_train_cmd", lambda *a, **k: list(box["cmd"]))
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
    assert ids == [second.id, first.id]


def test_never_signals_own_group():
    with pytest.raises(ValueError):
        runner._signal_group(os.getpgrp(), 0)


def _manifest(logs, stamp, job_id=None):
    folder = logs / "local" / "single" / "m"
    folder.mkdir(parents=True, exist_ok=True)
    data = {"run_id": stamp, **({"job_id": job_id} if job_id else {})}
    (folder / f"run_{stamp}.json").write_text(json.dumps(data))


def _record(**kw):
    base = dict(id="01012026_000000_abcd", command=[], pid=1, pgid=1, gpus=[], started=0.0,
                user="u", git=None, spec={})
    return runner.JobRecord(**{**base, **kw})


def _log_text(tmp_path, rec):
    return (tmp_path / rec.id / "output.log").read_text().strip()


def test_attach_run_matches_the_job_id_exactly(fake_cmd, tmp_path, started):
    first = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(first)
    second = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(second)
    logs = tmp_path / "logs"
    _manifest(logs, "01012030_000001")                       # a run launched by hand
    _manifest(logs, "01012030_000002", job_id=second.id)
    assert runner.attach_run(first.id, tmp_path, logs) is None
    assert runner.load(first.id, tmp_path).run_stamp is None
    assert runner.attach_run(second.id, tmp_path, logs) == "01012030_000002"
    assert runner.load(second.id, tmp_path).run_stamp == "01012030_000002"


def test_attach_run_without_manifest_persists_nothing(fake_cmd, tmp_path, started):
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    assert runner.attach_run(rec.id, tmp_path, tmp_path / "no-logs") is None


def test_job_id_is_in_the_child_environment(fake_cmd, tmp_path, started):
    fake_cmd["cmd"] = [sys.executable, "-c", "import os; print(os.environ['PARAVIT_JOB_ID'])"]
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.FINISHED})
    assert _log_text(tmp_path, rec) == rec.id


def test_cuda_device_order_is_pci(fake_cmd, tmp_path, started):
    fake_cmd["cmd"] = [sys.executable, "-c", "import os; print(os.environ['CUDA_DEVICE_ORDER'])"]
    rec = runner.launch(JobSpec(config=CONFIG, gpus=(0,)), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.FINISHED})
    assert _log_text(tmp_path, rec) == "PCI_BUS_ID"


# ── identity, stop and files ─────────────────────────────────────────────────────────────

def test_record_has_boot_id_and_start_time(fake_cmd, tmp_path, started):
    fake_cmd["cmd"] = SLEEP
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    assert rec.boot_id == runner.boot_id()
    assert rec.starttime == runner.start_time(rec.pid)


def test_reused_pid_is_not_alive_and_not_signalled(tmp_path):
    other = subprocess.Popen(SLEEP, start_new_session=True)
    try:
        record = _record(pid=other.pid, pgid=other.pid, boot_id=runner.boot_id(),
                         starttime=runner.start_time(other.pid) + 1)    # another process
        assert not runner._verified(record)
        assert not runner._alive(record)
        folder = tmp_path / record.id
        folder.mkdir()
        (folder / "job.json").write_text(json.dumps(asdict(record)))
        assert runner.stop(record.id, timeout=0.2, jobs_dir=tmp_path) == runner.UNKNOWN
        assert other.poll() is None                          # still running: it was not killed
    finally:
        other.kill()
        other.wait()


def test_different_boot_id_is_not_verified():
    record = _record(pid=os.getpid(), boot_id="otro-arranque",
                     starttime=runner.start_time(os.getpid()))
    assert not runner._verified(record)


def test_without_proc_nothing_is_verified(monkeypatch):
    monkeypatch.setattr(runner, "_PROC", Path("/no/proc"))
    assert not runner._verified(_record(pid=os.getpid()))
    assert runner.job_processes("01012026_000000_abcd") == {}


def test_stat_fields_skip_the_comm():
    assert runner.start_time(os.getpid()) is not None
    assert runner._stat_fields(os.getpid())[0] in "RSDT"


def test_alive_does_not_reap_foreign_children():
    foreign = subprocess.Popen([sys.executable, "-c", "pass"])
    time.sleep(0.5)                                           # it ends: a zombie of ours
    record = _record(pid=foreign.pid, boot_id=runner.boot_id(),
                     starttime=runner.start_time(foreign.pid))
    assert not runner._alive(record)
    assert foreign.wait() == 0                                # its exit code was not stolen


def test_signal_swallows_permission_error(monkeypatch):
    def deny(*_):
        raise PermissionError
    monkeypatch.setattr(os, "kill", deny)
    monkeypatch.setattr(os, "killpg", deny)
    runner._signal(12345, signal.SIGTERM)
    runner._signal_group(12345, signal.SIGTERM)


def test_stop_reaches_workers_in_their_own_session(fake_cmd, tmp_path, started):
    spawn = ("import subprocess, sys, time\n"
             "w = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
             " start_new_session=True)\n"
             "print(w.pid, flush=True)\n"
             "time.sleep(60)\n")
    fake_cmd["cmd"] = [sys.executable, "-c", spawn]
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    log = tmp_path / rec.id / "output.log"
    deadline = time.monotonic() + TIMEOUT_S
    while not log.read_text().strip() and time.monotonic() < deadline:
        time.sleep(0.05)
    worker = int(log.read_text().split()[0])
    worker_start = runner.start_time(worker)
    assert os.getpgid(worker) != rec.pgid                     # not in the job's group
    runner.stop(rec.id, timeout=3, jobs_dir=tmp_path)
    assert runner._still_there({worker: worker_start}) == {}


def test_stop_finds_orphans_when_the_wrapper_is_gone(fake_cmd, tmp_path, started):
    fake_cmd["cmd"] = SLEEP
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.RUNNING})
    deadline = time.monotonic() + TIMEOUT_S
    while len(runner.job_processes(rec.id)) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)                                      # wrapper and its child
    os.kill(rec.pid, signal.SIGKILL)                          # the wrapper dies, the child lives
    _wait(rec.id, tmp_path, {runner.UNKNOWN})
    assert runner.job_processes(rec.id)                       # the orphan carries the job id
    runner.stop(rec.id, timeout=3, jobs_dir=tmp_path)
    assert runner.job_processes(rec.id) == {}


def test_default_stop_timeout_is_longer_for_torchrun():
    assert runner.default_stop_timeout(_record(spec={"strategy": "ddp"})) >= 35
    assert runner.default_stop_timeout(_record(spec={"strategy": "single"})) == 10


def test_exit_json_first_writer_wins(tmp_path):
    assert write_exit(tmp_path, 3)
    assert not write_exit(tmp_path, -9, stopped=True)
    assert json.loads((tmp_path / "exit.json").read_text())["exit_code"] == 3


def test_job_files_are_private(fake_cmd, tmp_path, started):
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    assert stat.S_IMODE((tmp_path / rec.id).stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / rec.id / "output.log").stat().st_mode) == 0o600


def test_no_temp_file_is_left(fake_cmd, tmp_path, started):
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.FINISHED})
    assert sorted(p.name for p in (tmp_path / rec.id).iterdir()) == [
        "exit.json", "job.json", "output.log"]


def test_tail_reads_from_the_end(tmp_path):
    folder = tmp_path / "01012026_000000_abcd"
    folder.mkdir()
    (folder / "output.log").write_text("".join(f"line {i}\n" for i in range(5000)))
    assert runner.tail(folder.name, 3, tmp_path) == "line 4997\nline 4998\nline 4999"
    assert runner.tail(folder.name, 0, tmp_path).count("\n") == 5000
    assert runner.tail("01012026_000001_abcd", 3, tmp_path) is None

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


def test_stop_on_a_finished_job_sweeps_nothing(fake_cmd, tmp_path, started):
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.FINISHED})
    env = {**os.environ, runner.JOB_ENV: rec.id}              # a bystander with the same id
    bystander = subprocess.Popen(SLEEP, env=env, start_new_session=True)
    try:
        assert runner.stop(rec.id, timeout=0.2, jobs_dir=tmp_path) == runner.FINISHED
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


def test_stop_ignores_unrelated_tagged_processes(fake_cmd, tmp_path, started):
    fake_cmd["cmd"] = SLEEP
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.RUNNING})
    env = {**os.environ, runner.JOB_ENV: rec.id}
    bystander = subprocess.Popen(SLEEP, env=env, start_new_session=True)   # ours, not the job's
    try:
        runner.stop(rec.id, timeout=3, jobs_dir=tmp_path)
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


def test_targets_exclude_the_caller_and_its_ancestors(monkeypatch):
    record = _record(pid=os.getpid(), boot_id=runner.boot_id(),
                     starttime=runner.start_time(os.getpid()))
    monkeypatch.setattr(runner, "job_processes",
                        lambda job_id: {os.getpid(): runner.start_time(os.getpid())})
    assert os.getpid() not in runner._targets(record)


def test_finished_job_leaves_no_popen_in_the_registry(fake_cmd, tmp_path, started):
    rec = runner.launch(JobSpec(config=CONFIG), tmp_path)
    started.append(rec)
    _wait(rec.id, tmp_path, {runner.FINISHED})
    runner.status(rec.id, tmp_path)
    assert rec.pid not in runner._CHILDREN


def test_preflight_counts_a_starting_job_as_busy(monkeypatch, tmp_path):
    monkeypatch.setattr("src.machine.select_machine", NO_PROFILE)
    folder = tmp_path / "01012026_000000_abcd"
    folder.mkdir()
    record = _record(id=folder.name, gpus=[0], started=time.time(), state="starting", pid=0)
    (folder / "job.json").write_text(json.dumps(asdict(record)))
    checks = _by_name(preflight(JobSpec(config=CONFIG, gpus=(0,)), [_gpu(0, 10)], tmp_path))
    assert not checks[CLASH].ok


def test_exit_falls_back_to_exclusive_create_without_hard_links(monkeypatch, tmp_path):
    def no_links(*_):
        raise PermissionError("links not supported")
    monkeypatch.setattr(os, "link", no_links)
    assert write_exit(tmp_path, 3)
    assert not write_exit(tmp_path, -9)
    assert json.loads((tmp_path / "exit.json").read_text())["exit_code"] == 3


# ── Wrapper: it only takes a job folder and runs the command recorded there ──────────

def test_wrap_rejects_folders_that_are_not_jobs(tmp_path):
    from src.jobs import wrap
    assert wrap.main([], cwd=tmp_path) == 2                     # name is not a job id
    folder = tmp_path / "30112026_120000_abcd"
    folder.mkdir()
    assert wrap.main([], cwd=folder) == 2                        # no job.json
    (folder / wrap.JOB_FILE).write_text(json.dumps({"command": ["python", "-c", "print(1)"]}))
    assert wrap.main([sys.executable, "-c", "print(1)"], cwd=folder) == 2   # no arguments
    (folder / wrap.JOB_FILE).unlink()
    assert not (folder / wrap.EXIT_FILE).exists()


def test_wrap_runs_the_recorded_command(tmp_path):
    from src.jobs import wrap
    folder = tmp_path / "30112026_120000_abcd"
    folder.mkdir()
    (folder / wrap.JOB_FILE).write_text(json.dumps({"command": ["python", "-c", "raise SystemExit(3)"]}))
    assert wrap.recorded_command(folder)[0] == sys.executable
    assert wrap.main([], cwd=folder) == 1
    assert json.loads((folder / wrap.EXIT_FILE).read_text())["exit_code"] == 3


def test_wrap_refuses_a_job_without_command(tmp_path):
    from src.jobs import wrap
    folder = tmp_path / "30112026_120000_abcd"
    folder.mkdir()
    (folder / wrap.JOB_FILE).write_text(json.dumps({"command": "rm -rf /"}))
    assert wrap.main([], cwd=folder) == 2


class _ClosingChild:
    """A child that already wrote exit.json but is still closing: ``poll`` says running, a short
    ``wait`` sees it end (the race the CI hit once)."""

    def __init__(self):
        self.waited = []

    def poll(self):
        return None

    def wait(self, timeout=None):
        self.waited.append(timeout)
        return 0


def test_status_reaps_a_job_that_wrote_exit_but_is_still_closing(tmp_path, monkeypatch):
    folder = tmp_path / "01012026_000000_abcd"
    folder.mkdir()
    rec = _record(id=folder.name, pid=424242)
    (folder / "job.json").write_text(json.dumps(asdict(rec)))
    assert write_exit(folder, 0)
    child = _ClosingChild()
    monkeypatch.setitem(runner._CHILDREN, rec.pid, child)
    assert runner.status(rec.id, tmp_path) == runner.FINISHED
    assert rec.pid not in runner._CHILDREN
    assert child.waited and child.waited[-1] > 0


def test_jobs_are_listed_by_date_also_across_the_new_year(tmp_path):
    from datetime import datetime
    days = {"31122026_235900_aaaa": datetime(2026, 12, 31, 23, 59), "02012027_100000_bbbb": datetime(2027, 1, 2, 10),
            "20122026_100000_cccc": datetime(2026, 12, 20, 10)}
    for job_id, when in days.items():
        record = runner.JobRecord(id=job_id, command=["x"], pid=0, pgid=0, gpus=[], started=when.timestamp(),
                                  user="u", git=None, spec={}, state="started")
        (tmp_path / job_id).mkdir()
        (tmp_path / job_id / "job.json").write_text(json.dumps(asdict(record)))
    assert [j["id"][:8] for j in runner.list_jobs(tmp_path)] == ["02012027", "31122026", "20122026"]
