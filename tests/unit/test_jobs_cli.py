"""paravit train --detach y paravit jobs (CLI) con un job falso."""
import sys
import time

from typer.testing import CliRunner

from src import cli
from src.jobs import runner

CONFIG = "configs/train.yaml"
OK = [sys.executable, "-c", "print('hola')"]


def test_train_without_detach_is_unchanged(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_run", lambda cmd, dry: seen.append(cmd))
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
    monkeypatch.setattr(cli, "build_train_cmd", lambda *a, **k: list(OK))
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
    monkeypatch.setattr(cli, "_run", lambda cmd, dry, env=None: seen.append(env))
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
