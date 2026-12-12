"""Pure parts of the Kaggle kernel kaggle/estrategias_t4/run.py (no GPU, no Kaggle)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def kernel():
    spec = importlib.util.spec_from_file_location("estrategias_t4", ROOT / "kaggle/estrategias_t4/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_same_global_batch_for_every_timing_strategy(kernel):
    for name, strategy, overrides in kernel.BATCHES["timing"]:
        per_process = overrides["training"]["batch_size"]
        processes = 2 if strategy.split(":")[0] in ("ddp", "fsdp") else 1
        assert per_process * processes == kernel.GLOBAL_BATCH, name


def test_experiment_names_are_unique(kernel):
    names = [name for batch in kernel.BATCHES.values() for name, _, _ in batch]
    assert len(names) == len(set(names))


def test_configs_are_valid_for_their_strategy(kernel):
    from src.training.config_validator import validate_config

    for batch in kernel.RUN_BATCHES:
        for name, strategy, overrides in kernel.BATCHES[batch]:
            cfg = kernel.build_config(ROOT, name, overrides)
            assert cfg["data"]["root"] == str(kernel.DATA)
            assert cfg["output"]["env"] == "kaggle"
            mode = strategy.split(":")[0]
            validate_config(cfg, model_parallel=mode == "pipeline", strategy=mode)   # raises if not


def test_build_config_does_not_share_state_between_experiments(kernel):
    a = kernel.build_config(ROOT, "a", {"distributed": {"zero_optimizer": True}})
    b = kernel.build_config(ROOT, "b", {})
    assert a.get("distributed", {}).get("zero_optimizer") is True
    assert "zero_optimizer" not in b.get("distributed", {})


def test_train_command_per_strategy(kernel):
    cfg = Path("/tmp/c.yaml")
    cmd, env = kernel.train_command(cfg, "single", python="py")
    assert cmd[1] == "scripts/train_single_gpu.py"
    assert env == {"CUDA_VISIBLE_DEVICES": "0"}
    cmd, env = kernel.train_command(cfg, "fsdp", python="py")
    assert "scripts/train_fsdp.py" in cmd
    assert "--nproc_per_node=2" in cmd
    assert env is None
    cmd, _ = kernel.train_command(cfg, "pipeline:4", python="py")
    assert cmd[cmd.index("--micro-batches") + 1] == "4"
    for c in (kernel.train_command(cfg, s, python="py")[0] for s in ("single", "ddp", "fsdp", "pipeline:4")):
        assert "--monitor" not in c
        assert c[c.index("--precision") + 1] == "amp"
    with pytest.raises(ValueError):
        kernel.train_command(cfg, "zero", python="py")


def test_summarize_events(kernel, tmp_path):
    events = tmp_path / "events_1.jsonl"
    lines = [{"type": "run_start"}]
    for epoch, (t, sps, mem) in enumerate([(90.0, 70.0, 9000.0), (60.0, 120.0, 9500.0),
                                           (62.0, 118.0, 9400.0)], start=1):
        lines.append({"type": "epoch_end", "epoch": epoch, "epoch_time_s": t,
                      "train": {"samples_per_s": sps, "gpu_peak_alloc_mb": mem,
                                "gpu_peak_reserved_mb": mem + 500},
                      "val": {"auc": 0.8 + epoch / 100}})
    events.write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n")
    s = kernel.summarize_events(events)
    assert s["epochs_run"] == 3
    assert s["epoch_time_s"] == pytest.approx(61.0)          # the first epoch is left out
    assert s["samples_per_s"] == pytest.approx(119.0)
    assert s["gpu_peak_alloc_mb"] == pytest.approx(9500.0)
    assert s["gpu_peak_reserved_mb"] == pytest.approx(10000.0)
    assert s["val_auc"] == pytest.approx(0.83)
    assert kernel.summarize_events(None)["epochs_run"] == 0


def test_is_oom(kernel):
    assert kernel.is_oom("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")
    assert not kernel.is_oom("Epoch 1/1 done")
