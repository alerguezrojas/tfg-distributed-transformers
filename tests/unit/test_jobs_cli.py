"""paravit train --detach y paravit jobs (CLI) con un job falso."""
import sys
import time

from typer.testing import CliRunner

from src import cli, cli_jobs, commands
from src.jobs import runner

CONFIG = "configs/train.yaml"
OK = [sys.executable, "-c", "print('hola')"]


def test_train_without_detach_is_unchanged(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "run_command", lambda cmd, dry: seen.append(cmd))
    result = CliRunner().invoke(cli.app, ["train", "--config", CONFIG, "--dry-run"])
    assert result.exit_code == 0
    assert seen[0][1].endswith(".py")


def test_detach_dry_run_does_not_launch(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "JOBS_DIR", tmp_path)
    result = CliRunner().invoke(cli.app, ["train", "--config", CONFIG, "--detach", "--dry-run"])
    assert result.exit_code == 0
    assert list(tmp_path.iterdir()) == []


def test_detach_rejects_unsupported_options():
    result = CliRunner().invoke(cli.app, ["train", "--config", CONFIG, "--detach",
                                          "--resume", "x"])
    assert result.exit_code != 0


def test_detach_rejects_invalid_spec():
    result = CliRunner().invoke(cli.app, ["train", "--config", "../x.yaml", "--detach"])
    assert result.exit_code != 0


def test_detach_then_jobs_commands(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(runner, "LOGS_DIR", tmp_path / "no-logs")      # not the real logs/
    monkeypatch.setattr(commands, "build_train_cmd", lambda *a, **k: list(OK))
    cli_runner = CliRunner()
    result = cli_runner.invoke(cli.app, ["train", "--config", CONFIG, "--detach"])
    assert result.exit_code == 0
    job_id = next(tmp_path.iterdir()).name
    assert job_id in result.output
    for _ in range(100):
        if runner.status(job_id, tmp_path) == runner.FINISHED:
            break
        time.sleep(0.1)
    assert job_id in cli_runner.invoke(cli.app, ["jobs", "list"]).output
    assert "finished" in cli_runner.invoke(cli.app, ["jobs", "status", job_id]).output
    assert "hola" in cli_runner.invoke(cli.app, ["jobs", "log", job_id, "--tail", "5"]).output
    assert cli_runner.invoke(cli.app, ["jobs", "status", "../x"]).exit_code != 0


def test_gpus_is_applied_in_the_foreground(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "run_command", lambda cmd, dry, env=None: seen.append(env))
    result = CliRunner().invoke(cli.app, ["train", "--config", CONFIG, "--gpus", "1"])
    assert result.exit_code == 0
    assert seen == [{"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}]


def test_foreground_dry_run_shows_the_environment():
    result = CliRunner().invoke(cli.app, ["train", "--config", CONFIG, "--gpus", "0",
                                          "--dry-run"])
    assert "CUDA_VISIBLE_DEVICES=0" in result.output
    assert "CUDA_DEVICE_ORDER=PCI_BUS_ID" in result.output


def test_detach_dry_run_shows_the_environment():
    result = CliRunner().invoke(cli.app, ["train", "--config", CONFIG, "--detach", "--gpus", "0",
                                          "--dry-run"])
    assert "CUDA_VISIBLE_DEVICES=0" in result.output


def test_bad_gpus_is_an_error():
    result = CliRunner().invoke(cli.app, ["train", "--config", CONFIG, "--gpus", "a"])
    assert result.exit_code != 0


def test_detach_warns_about_precision_in_heterogeneous():
    result = CliRunner().invoke(cli.app, ["train", "--config", CONFIG, "--strategy",
                                          "heterogeneous", "--precision", "amp", "--detach",
                                          "--dry-run"])
    assert "ignored" in result.output


def test_foreground_gpus_follow_the_strategy_rules():
    for extra in (["--strategy", "ddp", "--n-gpus", "2", "--gpus", "0"],
                  ["--strategy", "ddp", "--n-gpus", "2", "--gpus", "0,0"],
                  ["--strategy", "single", "--gpus", "0,1"]):
        result = CliRunner().invoke(cli.app, ["train", "--config", CONFIG, "--dry-run", *extra])
        assert result.exit_code != 0


# ── --queue y `paravit jobs queue` ─────────────────────────────────────────────────────────

def _queue_env(monkeypatch, tmp_path):
    from src.jobs import job_queue
    monkeypatch.setattr(runner, "JOBS_DIR", tmp_path)
    started = []
    monkeypatch.setattr(job_queue, "ensure_worker", lambda *a, **k: started.append(1) or True)
    return job_queue, started


def test_train_queue_enqueues_without_launching(monkeypatch, tmp_path):
    job_queue, started = _queue_env(monkeypatch, tmp_path)
    launched = []
    monkeypatch.setattr(runner, "launch", lambda *a, **k: launched.append(a))
    result = CliRunner().invoke(cli.app, ["train", "--config", CONFIG, "--epochs", "2", "--queue"])
    assert result.exit_code == 0 and "Queued" in result.output
    assert launched == [] and started
    (entry,) = job_queue.pending()
    assert entry["spec"]["epochs"] == 2 and entry["source"] == "cli"


def test_train_queue_dry_run_and_invalid_spec_queue_nothing(monkeypatch, tmp_path):
    job_queue, _ = _queue_env(monkeypatch, tmp_path)
    runner_ = CliRunner()
    assert runner_.invoke(cli.app, ["train", "--config", CONFIG, "--queue", "--dry-run"]).exit_code == 0
    assert runner_.invoke(cli.app, ["train", "--config", "../x.yaml", "--queue"]).exit_code != 0
    assert runner_.invoke(cli.app, ["train", "--config", CONFIG, "--queue", "--detach"]).exit_code != 0
    assert job_queue.pending() == []


def test_train_sweep_queues_one_per_value(monkeypatch, tmp_path):
    job_queue, started = _queue_env(monkeypatch, tmp_path)
    c = CliRunner()
    base = ["train", "--config", CONFIG, "--sweep", "training.lr=1e-4,0.0003"]
    assert c.invoke(cli.app, base).exit_code != 0                        # needs --queue
    dry = c.invoke(cli.app, [*base, "--queue", "--dry-run"])
    assert dry.exit_code == 0 and job_queue.pending() == []
    assert c.invoke(cli.app, ["train", "--config", CONFIG, "--queue", "--sweep", "training.lr=1"]).exit_code != 0
    done = c.invoke(cli.app, [*base, "--queue"])
    assert done.exit_code == 0 and started == [1], done.output
    assert [e["spec"]["overrides"] for e in job_queue.pending()] == [["training.lr=0.0001"], ["training.lr=0.0003"]]
    listed = c.invoke(cli.app, ["jobs", "sweeps"])
    assert "0.0003" in listed.output and "waiting" in listed.output
    sweep_id = job_queue.pending()[0]["sweep"]["id"]
    assert "2 training(s)" in c.invoke(cli.app, ["jobs", "sweeps", "--cancel", sweep_id]).output
    assert job_queue.pending() == [] and c.invoke(cli.app, ["jobs", "sweeps", "--cancel", "x"]).exit_code == 1


def test_jobs_queue_lists_removes_pauses_and_resumes(monkeypatch, tmp_path):
    job_queue, started = _queue_env(monkeypatch, tmp_path)
    c = CliRunner()
    c.invoke(cli.app, ["train", "--config", CONFIG, "--queue"])
    c.invoke(cli.app, ["train", "--config", CONFIG, "--seed", "3", "--queue"])
    first, second = (e["id"] for e in job_queue.pending())
    out = c.invoke(cli.app, ["jobs", "queue"]).output
    assert "pending: 2" in out and first in out and second in out
    assert c.invoke(cli.app, ["jobs", "queue", "--remove", first]).exit_code == 0
    assert [e["id"] for e in job_queue.pending()] == [second]
    assert c.invoke(cli.app, ["jobs", "queue", "--remove", first]).exit_code == 1
    assert "paused" in c.invoke(cli.app, ["jobs", "queue", "--pause"]).output
    assert job_queue.is_paused()
    started.clear()
    c.invoke(cli.app, ["jobs", "queue", "--resume"])
    assert not job_queue.is_paused() and started
    assert c.invoke(cli.app, ["jobs", "queue", "--pause", "--resume"]).exit_code != 0


def test_queue_errors_name_the_queue_option_not_detach():
    import typer
    import pytest
    opts = {**cli_jobs._NOT_DETACHABLE, "queue": True, "detach": False, "resume": "x"}
    with pytest.raises(typer.BadParameter, match="^--queue does not support --resume"):
        cli_jobs.detach_train(opts)
    with pytest.raises(typer.BadParameter, match="^--detach does not support --resume"):
        cli_jobs.detach_train({**opts, "queue": False, "detach": True})


def test_jobs_queue_survives_damaged_entries_and_a_missing_fcntl(monkeypatch, tmp_path):
    job_queue, _ = _queue_env(monkeypatch, tmp_path)
    c = CliRunner()
    c.invoke(cli.app, ["train", "--config", CONFIG, "--queue"])
    (tmp_path / "queue" / "999999999999999_bbbbbbbb.json").write_text('{"id": "bbbbbbbb", "spec": ["x"], "queued": "x"}')
    assert "pending: 1" in c.invoke(cli.app, ["jobs", "queue"]).output
    monkeypatch.setitem(sys.modules, "fcntl", None)
    out = c.invoke(cli.app, ["jobs", "queue", "--remove", "aaaaaaaa"])
    assert out.exit_code != 0 and "fcntl" in out.output
    assert c.invoke(cli.app, ["train", "--config", CONFIG, "--queue"]).exit_code != 0
