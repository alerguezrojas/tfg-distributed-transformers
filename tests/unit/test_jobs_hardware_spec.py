"""src/jobs/hardware.py y spec.py: nvidia-smi falso y validación por lista blanca."""
import subprocess

import pytest

from src import commands
from src.jobs import hardware
from src.jobs.spec import PRESETS, JobSpec, gpu_env

ONE = "0, NVIDIA GeForce RTX 3060 Ti, GPU-aaa, 8192, 1024, 35\n"
TWO = ONE + "1, Tesla T4, GPU-bbb, 15360, 2, 0\n"
APPS = "GPU-aaa, 4242, 900\nGPU-aaa, 4343, 100\n"
CONFIG = "configs/train.yaml"
TINY = "vit_tiny_patch16_224"


def _fake(gpu_text, apps_text=""):
    def run(cmd):
        return gpu_text if "--query-gpu" in cmd[1] else apps_text
    return run


def test_parse_one_gpu():
    assert len(hardware.parse_query_gpu(ONE)) == 1


def test_parse_two_gpus():
    found = hardware.parse_query_gpu(TWO)
    assert [g.index for g in found] == [0, 1]
    assert found[1].name == "Tesla T4"
    assert found[0].memory_used_mb == 1024


def test_parse_empty_and_garbage():
    assert hardware.parse_query_gpu("") == []
    assert hardware.parse_query_gpu("No devices were found\n") == []


def test_gpus_assigns_processes_by_uuid():
    found = hardware.gpus(_fake(TWO, APPS))
    assert found[0].processes == (4242, 4343)
    assert found[1].processes == ()


def test_gpus_without_nvidia_smi_is_empty():
    def boom(cmd):
        raise FileNotFoundError("nvidia-smi")
    assert hardware.gpus(boom) == []


def test_gpus_on_error_is_empty():
    def fail(cmd):
        raise subprocess.CalledProcessError(9, cmd)
    assert hardware.gpus(fail) == []


def test_default_spec_is_valid():
    assert JobSpec(config=CONFIG).validate() == []


def test_command_equals_build_train_cmd():
    spec = JobSpec(strategy="single", config=CONFIG, model=TINY, epochs=2, seed=3,
                   precision="amp", layers=("plot",), fn=("timing",), monitor=True)
    expected = commands.build_train_cmd("single", CONFIG, model=TINY, epochs=2, seed=3,
                                   precision="amp", layers=["plot"], fn=["timing"],
                                   monitor=True, n_gpus=2)
    assert spec.command() == expected


@pytest.mark.parametrize("config", ["../etc/passwd.yaml", "configs/../setup.yaml",
                                    "configs/nope.yaml", "pyproject.toml",
                                    "/etc/hostname", "README.md"])
def test_config_outside_configs_is_rejected(config):
    assert JobSpec(config=config).validate()


@pytest.mark.parametrize("model", ["--help", "a b", "x;rm", "$(id)", "-m"])
def test_bad_model_is_rejected(model):
    assert JobSpec(config=CONFIG, model=model).validate()


@pytest.mark.parametrize("model", [TINY, "hf:org/name-1.0"])
def test_good_model_is_accepted(model):
    assert JobSpec(config=CONFIG, model=model).validate() == []


@pytest.mark.parametrize("name,value", [("epochs", 0), ("epochs", 1001), ("batch_size", 0),
                                        ("batch_size", 4097), ("seed", -1),
                                        ("seed", 2 ** 31 + 1), ("n_gpus", 0), ("n_gpus", 17)])
def test_ranges(name, value):
    assert JobSpec(config=CONFIG, **{name: value}).validate()


@pytest.mark.parametrize("kwargs", [{"precision": "fp8"}, {"trace": "all"},
                                    {"layers": ("x",)}, {"fn": ("power",)},
                                    {"inspect": ("shell",)}, {"strategy": "nope"},
                                    {"machine": "-x"}])
def test_closed_sets(kwargs):
    assert JobSpec(config=CONFIG, **kwargs).validate()


@pytest.mark.parametrize("item", ["checkpoint.dir=/tmp", "training.lr", "training.lr=-1",
                                  "training.lr=", "foo=1"])
def test_bad_overrides(item):
    assert JobSpec(config=CONFIG, overrides=(item,)).validate()


def test_good_override():
    assert JobSpec(config=CONFIG, overrides=("training.lr=0.0001",)).validate() == []


def test_gpus_rules():
    assert JobSpec(config=CONFIG, gpus=(0, 0)).validate()
    assert JobSpec(config=CONFIG, gpus=(-1,)).validate()
    assert JobSpec(config=CONFIG, strategy="ddp", n_gpus=2, gpus=(0,)).validate()
    assert JobSpec(config=CONFIG, strategy="ddp", n_gpus=2, gpus=(0, 1)).validate() == []


def test_validate_lists_every_problem():
    problems = JobSpec(config="x.txt", epochs=0, precision="no").validate()
    assert len(problems) >= 3


def test_unsupported_option_for_strategy_is_a_problem():
    assert JobSpec(config=CONFIG, strategy="heterogeneous", batch_size=8).validate()


def test_command_raises_when_invalid():
    with pytest.raises(ValueError):
        JobSpec(config=CONFIG, epochs=0).command()


def test_presets_and_roundtrip():
    full = JobSpec.preset("full", config=CONFIG)
    assert full.monitor
    assert full.validate() == []
    assert set(PRESETS) == {"basic", "full"}
    assert JobSpec.from_dict(full.to_dict()) == full


def test_n_gpus_none_is_rejected():
    assert JobSpec(config=CONFIG, n_gpus=None).validate()


def test_default_n_gpus_matches_the_cli():
    assert JobSpec().n_gpus == 2


def test_gpu_env_pins_pci_order():
    assert gpu_env((1, 3)) == {"CUDA_VISIBLE_DEVICES": "1,3", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    assert gpu_env(()) == {}


def test_trace_off_is_rejected_for_a_detached_job():
    assert "manifest" in " ".join(JobSpec(config=CONFIG, trace="off").validate())


@pytest.mark.parametrize("used,processes,taken", [
    (645, (), False),           # the desktop of the author's PC, nothing training
    (645, (123,), True), (100, (123,), False), (4300, (), True)])
def test_the_desktop_does_not_take_the_gpu(used, processes, taken):
    from src.jobs.hardware import GpuInfo
    from src.jobs.preflight import is_taken
    assert is_taken(GpuInfo(0, "NVIDIA GeForce RTX 3060 Ti", 8192, used, 0, processes)) is taken
