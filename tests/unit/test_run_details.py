"""Settings of a run for the Details tab (src/runs/run_details.py)."""
from __future__ import annotations

from pathlib import Path

from src.run_manifest import build_manifest, write_manifest
from src.runs.run_details import command_of, flatten_config, run_settings
from src.runs.run_meta import RunMeta
from src.runs.run_registry import RunInfo


def _run(tmp_path: Path, **kw) -> RunInfo:
    log = tmp_path / "train_17102026_100000.log"
    log.write_text("2026-10-17 10:00:00 [INFO ] Configuración: batch=32/GPU | lr=0.0001\n",
                   encoding="utf-8")
    return RunInfo(timestamp="17102026_100000", log_path=log, trace_mode="simple",
                   model="vit_tiny_patch16_224", dataset="panda", **kw)


def test_flatten_config_joins_nested_keys_and_lists():
    rows = flatten_config({"training": {"lr": 0.1, "epochs": 3}, "data": {"splits": ["a", "b"]},
                           "seed": 7})
    assert rows == [("training.lr", "0.1"), ("training.epochs", "3"), ("data.splits", "a, b"),
                    ("seed", "7")]


def test_settings_of_a_run_with_a_manifest_use_its_config(tmp_path):
    run = _run(tmp_path)
    run.manifest_path = write_manifest(tmp_path / "run_17102026_100000.json",
                                       build_manifest({"config": {"training": {"epochs": 3}}}))
    run.meta = RunMeta(dataset="panda", task="multiclass", ordinal=True, seed=42, command="x.py")
    rows = dict(run_settings(run))
    assert rows["Dataset"] == "panda" and rows["Task"] == "multiclass (ordered classes)"
    assert rows["Seed"] == "42" and rows["training.epochs"] == "3"
    assert "lr" not in rows                              # the log line is only the last resort
    assert command_of(run) == "x.py"


def test_settings_fall_back_to_the_events_then_to_the_log_line(tmp_path):
    run = _run(tmp_path)
    from_events = dict(run_settings(run, {"config": {"model": {"name": "vit"}}}))
    assert from_events["model.name"] == "vit"
    from_log = dict(run_settings(run))
    assert from_log["lr"] == "0.0001" and from_log["batch"] == "32/GPU"
    assert from_log["Environment"] == "local" and command_of(run) is None
