"""Lógica pura de la web: selector de runs, enlaces directos, test por dataset, GPUs, clases."""
from pathlib import Path

import yaml

from src.run_manifest import build_manifest, write_manifest
from src.explore.data_paths import bigearthnet_paths
from src.runs.run_registry import RunInfo
from src.runs.run_select import (
    gpu_count, order_classes, run_classes)

NAV = ["overview", "run", "compare"]


def _run(ts, env="local", dataset="bigearthnet", model="vit_tiny_patch16_224", mode="single",
         log_path=None,
         **kw):
    return RunInfo(timestamp=ts, log_path=log_path or Path(f"/nonexistent/train_{ts}.log"),
                   trace_mode="simple", env=env, dataset=dataset, model=model, mode=mode, **kw)


RUNS = [_run("17102026_100000"),
        _run("17102026_110000", dataset="panda", model="vit_small_patch16_224", mode="ddp"),
        _run("17102026_120000", env="kaggle", dataset="panda", model="vit_small_patch16_224")]


def _log(tmp_path, ts, batch):
    p = tmp_path / f"train_{ts}.log"
    p.write_text(f"2026-11-19 [INFO ] Configuración: modelo=x | batch={batch} | epochs=1\n")
    return p


def test_gpu_count_from_config_line_manifest_and_mode(tmp_path):
    ddp = _run("17102026_100000", mode="ddp", log_path=_log(tmp_path, "a", "16/GPU (global=32, 2 GPUs)"))
    assert gpu_count(ddp) == 2
    single = RunInfo(timestamp="b", log_path=_log(tmp_path, "b", "32/GPU (global=32)"),
                     trace_mode="simple", mode="single")
    assert gpu_count(single) == 1
    unknown = RunInfo(timestamp="c", log_path=_log(tmp_path, "c", "8/GPU"), trace_mode="simple",
                      mode="ddp")
    assert gpu_count(unknown) is None
    man = write_manifest(tmp_path / "run_c.json", build_manifest({"world_size": 4}))
    unknown.manifest_path = man
    assert gpu_count(unknown) == 4


def test_gpu_count_heterogeneous_is_one_gpu_whatever_its_world_size(tmp_path):
    run = RunInfo(timestamp="h", log_path=_log(tmp_path, "h", "8/GPU (global=16, 2 GPUs)"),
                  trace_mode="simple", mode="heterogeneous")
    run.manifest_path = write_manifest(tmp_path / "run_h.json", build_manifest({"world_size": 2}))
    assert gpu_count(run) == 1          # GPU + CPU worker: one GPU draws the time


def test_gpu_count_ddp_hetero_folder_is_one_gpu_too(tmp_path):
    # The strategy writes its runs to `ddp_hetero` (src/training/strategies.py), not `heterogeneous`.
    run = RunInfo(timestamp="d", log_path=_log(tmp_path, "d", "8/GPU (global=16, 2 GPUs)"),
                  trace_mode="simple", mode="ddp_hetero")
    run.manifest_path = write_manifest(tmp_path / "run_d.json", build_manifest({"world_size": 2}))
    assert gpu_count(run) == 1


def test_gpu_count_model_parallel_counts_only_cuda_devices(tmp_path):
    p = tmp_path / "train_e.log"
    p.write_text("Configuración: modelo=x | devices=cuda:0+cpu | batch=8 (global)\n")
    run = RunInfo(timestamp="e", log_path=p, trace_mode="simple", mode="model_parallel")
    assert gpu_count(run) == 1


def test_gpu_count_model_parallel_devices(tmp_path):
    p = tmp_path / "train_d.log"
    p.write_text("Configuración: modelo=x | devices=cuda:0+cuda:1 | batch=8 (global)\n")
    run = RunInfo(timestamp="d", log_path=p, trace_mode="simple", mode="model_parallel")
    assert gpu_count(run) == 2


def test_run_classes_prefers_manifest_then_bigearthnet_then_empty():
    from src.runs.run_meta import RunMeta
    panda = _run("17102026_110000", dataset="panda",
                 meta=RunMeta(dataset="panda", classes=("ISUP 0", "ISUP 1")))
    assert run_classes(panda) == ("ISUP 0", "ISUP 1")
    assert len(run_classes(RUNS[0])) == 19
    assert run_classes(RUNS[2]) == ()


def test_order_classes_follows_dataset_order_or_keeps_given():
    from src.runs.run_meta import RunMeta
    panda = _run("17102026_110000", dataset="panda",
                 meta=RunMeta(dataset="panda", classes=("b", "a", "c")))
    assert order_classes(panda, ["a", "b", "c"]) == ["b", "a", "c"]
    assert order_classes(panda, ["a", "z"]) == ["a", "z"]


def _profiles(tmp_path, root, meta_dir):
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(
        {"env": "p", "data_roots": {"bigearthnet": {"root": str(root), "metadata_dir": str(meta_dir)}}}))
    return tmp_path


def test_bigearthnet_paths_come_from_profiles(tmp_path):
    root, meta = tmp_path / "S2", tmp_path / "meta"
    root.mkdir(), meta.mkdir()
    (meta / "metadata.parquet").write_bytes(b"")
    machines = _profiles(tmp_path, root, meta)
    paths = bigearthnet_paths(environ={"PARAVIT_MACHINE": "p"}, machines_dir=machines)
    assert paths.root == str(root) and paths.metadata == str(meta / "metadata.parquet")


def test_bigearthnet_paths_missing_data_gives_none(tmp_path):
    machines = _profiles(tmp_path, tmp_path / "no", tmp_path / "no")
    paths = bigearthnet_paths(environ={}, machines_dir=machines)
    assert paths.root is None and paths.metadata is None
    assert bigearthnet_paths(environ={"PARAVIT_MACHINE": "ghost"}, machines_dir=machines).root is None


def test_gpu_count_of_split_strategies_ignores_world_size(tmp_path):
    p = tmp_path / "train_p.log"
    p.write_text("Configuración: modelo=x | paralelismo=pipeline(GPipe) | devices=cuda:0+cuda:1\n")
    run = RunInfo(timestamp="p", log_path=p, trace_mode="simple", mode="pipeline")
    run.manifest_path = write_manifest(tmp_path / "run_p.json", build_manifest({"world_size": 1}))
    assert gpu_count(run) == 2          # one process, two GPUs
