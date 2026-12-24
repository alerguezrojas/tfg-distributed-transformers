"""Registro de estrategias (StrategySpec), opciones comunes del lanzador y líneas de configuración."""
import pytest

from src.cli import STRATEGIES
from src.commands import build_train_cmd
from src.training.launch import build_parser, check_options
from src.training.strategies import (
    LaunchContext, StrategySpec, available_strategies, get_strategy, register_strategy)

CANONICAL = ["single", "ddp", "fsdp", "heterogeneous", "model_parallel", "pipeline"]
COMMON_OPTIONS = ["--config", "--epochs", "--model", "--precision", "--batch-size", "--monitor", "--xray",
                  "--trace", "--inspect", "--layers", "--fn", "--metrics", "--batch-log-every",
                  "--resume", "--data-root", "--seed", "--machine", "--set"]


# ── Registro ──────────────────────────────────────────────────────────────────

def test_registry_lists_the_canonical_names():
    assert available_strategies() == CANONICAL
    assert list(STRATEGIES) == CANONICAL            # the CLI reads them from the registry


@pytest.mark.parametrize("alias,name", [
    ("model-parallel", "model_parallel"), ("Model_Parallel", "model_parallel"), ("mp", "model_parallel"),
    ("heterogeneous_ddp", "heterogeneous"), ("hetero", "heterogeneous"),
    ("single_gpu", "single"), ("ddp", "ddp")])
def test_aliases_resolve_to_the_canonical_spec(alias, name):
    assert get_strategy(alias).name == name


def test_unknown_strategy_lists_the_available_ones():
    with pytest.raises(ValueError, match="available"):
        get_strategy("quantum")


def _spec(name="demo", **kw):
    hook = lambda ctx: None  # noqa: E731
    return StrategySpec(name=name, description="d", script="scripts/x.py", default_config="c.yaml",
                        init_env=hook, make_loaders=hook, make_builder=hook,
                        config_line=hook, **kw)


def test_register_rejects_duplicates_and_taken_aliases():
    register_strategy(spec := _spec())
    try:
        assert register_strategy(spec) is spec           # idempotent for the same object
        with pytest.raises(ValueError, match="already registered"):
            register_strategy(_spec())
        with pytest.raises(ValueError, match="alias"):
            register_strategy(_spec("other", aliases=("mp",)))
    finally:
        from src.training import strategies
        strategies._REGISTRY.pop("demo", None)


def test_spec_validates_its_name_and_launcher():
    with pytest.raises(ValueError, match="lowercase"):
        _spec("Model-Parallel")
    with pytest.raises(ValueError, match="launcher"):
        _spec(launcher="mpirun")
    with pytest.raises(ValueError, match="distributed"):
        _spec(launcher="torchrun")


def test_launch_modes():
    assert [get_strategy(n).torchrun for n in CANONICAL] == [False, True, True, True, False, False]
    assert get_strategy("heterogeneous").nproc == 1 and get_strategy("ddp").nproc is None


# ── Opciones comunes ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", CANONICAL)
def test_every_strategy_accepts_every_common_option(name):
    parser = build_parser(get_strategy(name))
    flags = {opt for action in parser._actions for opt in action.option_strings}
    assert set(COMMON_OPTIONS) <= flags


def test_model_parallel_has_its_own_options_and_nobody_else():
    """The split options belong to the two split strategies; --micro-batches only to pipeline."""
    split, micro = {"--split-block", "--devices"}, {"--micro-batches"}
    for name in CANONICAL:
        flags = {o for a in build_parser(get_strategy(name))._actions for o in a.option_strings}
        assert split <= flags if name in ("model_parallel", "pipeline") else not (split & flags)
        assert micro <= flags if name == "pipeline" else not (micro & flags)


def test_default_config_is_per_strategy():
    defaults = {n: build_parser(get_strategy(n)).parse_args([]).config for n in CANONICAL}
    assert defaults["single"] == "configs/train.yaml"
    assert defaults["ddp"] == "configs/train_cluster.yaml"
    assert defaults["heterogeneous"] == "configs/train_heterogeneous_ddp.yaml"
    assert defaults["model_parallel"] == "configs/train_model_parallel_kaggle.yaml"


def test_model_parallel_has_no_deep_trace():
    with pytest.raises(SystemExit):
        build_parser(get_strategy("model_parallel")).parse_args(["--trace", "deep"])
    build_parser(get_strategy("ddp")).parse_args(["--trace", "deep"])


@pytest.mark.parametrize("name,argv,flag", [
    ("heterogeneous", ["--precision", "amp"], "--precision"),
    ("heterogeneous", ["--batch-size", "8"], "--batch-size"),
    ("model_parallel", ["--inspect", "anomalies"], "--inspect")])
def test_an_option_the_strategy_cannot_honour_is_an_error(name, argv, flag, capsys):
    strategy = get_strategy(name)
    parser = build_parser(strategy)
    with pytest.raises(SystemExit) as exc:
        check_options(strategy, parser.parse_args(argv), parser)
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize("name", CANONICAL)
def test_options_that_every_strategy_supports_are_accepted(name, capsys):
    strategy = get_strategy(name)
    parser = build_parser(strategy)
    check_options(strategy, parser.parse_args(["--resume", "x.pt", "--layers", "plot"]), parser)


# ── CLI: nombres canónicos y alias ────────────────────────────────────────────

def test_cli_accepts_aliases_and_canonical_names():
    assert (build_train_cmd("model-parallel", "c.yaml") == build_train_cmd("model_parallel", "c.yaml")
            == build_train_cmd("mp", "c.yaml"))
    assert "scripts/train_heterogeneous_ddp.py" in build_train_cmd("hetero", "c.yaml")


def test_cli_forwards_the_new_options_after_the_old_ones():
    cmd = build_train_cmd("ddp", "c.yaml", layers=["plot"], batch_size=16, resume="run/",
                          inspect=["anomalies"])
    assert cmd[-8:] == ["--layers", "plot", "--batch-size", "16", "--resume", "run/",
                        "--inspect", "anomalies"]


def test_cli_rejects_a_trace_mode_the_strategy_lacks():
    with pytest.raises(ValueError, match="--trace deep"):
        build_train_cmd("model-parallel", "c.yaml", trace="deep")
    from typer.testing import CliRunner
    from src.cli import app
    out = CliRunner().invoke(app, ["train", "--strategy", "mp", "--trace", "deep", "--dry-run"])
    assert out.exit_code == 2 and "Traceback" not in out.output


def test_estimate_with_an_unknown_strategy_is_a_usage_error_not_a_traceback():
    from typer.testing import CliRunner
    from src.cli import app
    out = CliRunner().invoke(app, ["estimate", "--strategy", "foo"])
    assert out.exit_code == 2 and "unknown strategy" in out.output


def test_cli_rejects_what_the_strategy_cannot_do():
    with pytest.raises(ValueError, match="--batch-size"):
        build_train_cmd("heterogeneous", "c.yaml", batch_size=8)
    with pytest.raises(ValueError, match="--inspect"):
        build_train_cmd("model_parallel", "c.yaml", inspect=["anomalies"])


# ── Línea `Configuración:` con valores que el test de instantánea no cubre ────

def _ctx(name, cfg_training=None, **kw):
    from types import SimpleNamespace
    from src.training.tasks import get_task
    dataset = SimpleNamespace(name="toy", make_task=lambda: get_task("multilabel"))
    cfg = {"training": {"epochs": 3, "lr": 0.001, **(cfg_training or {})}, "model": {}}
    return LaunchContext(strategy=get_strategy(name), args=SimpleNamespace(split_block=None),
                         cfg=cfg, dataset=dataset, model_name="m", train_ds=range(90),
                         val_ds=range(10), **kw)


_BACKBONE = "freeze_backbone=false | backbone=timm"


def test_ddp_line_counts_the_gpus():
    ctx = _ctx("ddp", {"batch_size": 4, "precision": "amp"}, world_size=2)
    assert get_strategy("ddp").config_line(ctx) == (
        "modelo=m | batch=4/GPU (global=8, 2 GPUs) | epochs=3 | lr=0.001 | precision=amp | "
        f"loss=bce | train=90 | val=10 | dataset=toy | seed=None | {_BACKBONE}")


def test_heterogeneous_line_with_a_gpu_and_a_cpu_rank():
    ctx = _ctx("heterogeneous", {"pos_weight": [1.0]}, world_size=2,
               extras={"ranks_cfg": [{"batch_size": 64}, {"batch_size": 8}],
                       "train_sampler": range(80)})
    assert get_strategy("heterogeneous").config_line(ctx) == (
        "modelo=m | batch=GPU 64 / CPU 8 (global=72) | reparto=GPU 89% (~80 img) / "
        "CPU 11% (~10 img) | epochs=3 | lr=0.001 | loss=bce+pos_weight | train=90 | val=10 | "
        f"dataset=toy | seed=None | {_BACKBONE}")


def test_model_parallel_line_names_devices_and_split():
    ctx = _ctx("model_parallel", {"batch_size": 8}, extras={"devices": ["cuda:0", "cuda:1"]})
    ctx.args.split_block = 6
    assert get_strategy("model_parallel").config_line(ctx).startswith(
        "modelo=m | paralelismo=modelo(pipeline) | devices=cuda:0+cuda:1 | split_block=6 | "
        "batch=8 (global) | epochs=3")


def test_pipeline_strategy_builds_the_command_with_micro_batches():
    from src.commands import build_train_cmd
    cmd = build_train_cmd("gpipe", "configs/train_model_parallel_kaggle.yaml", micro_batches=8)
    assert cmd[1].endswith("scripts/train_pipeline.py")
    assert cmd[-2:] == ["--micro-batches", "8"]
    with pytest.raises(ValueError, match="micro-batches"):
        build_train_cmd("ddp", "configs/train.yaml", micro_batches=8)


# ── FSDP ──────────────────────────────────────────────────────────────────────

def test_fsdp_is_a_torchrun_strategy_with_its_alias():
    spec = get_strategy("fsdp2")
    assert spec.name == "fsdp"
    assert spec.torchrun
    assert spec.distributed
    cmd = build_train_cmd("fsdp", "c.yaml")
    assert "torch.distributed.run" in cmd
    assert "scripts/train_fsdp.py" in cmd


@pytest.mark.parametrize("flag", ["monitor", "xray"])
def test_fsdp_rejects_the_monitors_with_a_reason(flag):
    spec = get_strategy("fsdp")
    parser = build_parser(spec)
    check_options(spec, parser.parse_args([]), parser)           # sin el flag: bien
    with_flag = parser.parse_args([f"--{flag}"])
    with pytest.raises(SystemExit):
        check_options(spec, with_flag, parser)
    with pytest.raises(ValueError, match=f"--{flag} is not available in strategy 'fsdp'"):
        build_train_cmd("fsdp", "c.yaml", **{flag: True})


def test_fsdp_rejects_inspect():
    with pytest.raises(ValueError, match="--inspect"):
        build_train_cmd("fsdp", "c.yaml", inspect=["anomalies"])


def test_the_monitor_flags_still_work_with_ddp():
    spec = get_strategy("ddp")
    parser = build_parser(spec)
    check_options(spec, parser.parse_args(["--monitor", "--xray"]), parser)
    assert "--monitor" in build_train_cmd("ddp", "c.yaml", monitor=True)


def test_estimate_says_fsdp_is_not_modelled():
    from typer.testing import CliRunner
    from src.cli import app
    result = CliRunner().invoke(app, ["estimate", "--strategy", "fsdp", "--n-gpus", "2"])
    assert result.exit_code == 0
    assert "FSDP todavía no está modelado" in result.output
    from src.performance_model import STRATEGIES, predict
    assert "fsdp" not in STRATEGIES
    assert predict("fsdp", "vit_base_patch16_224", "Tesla T4", 2) is None


def test_fsdp_has_no_deep_trace():
    spec = get_strategy("fsdp")
    assert spec.trace_choices == ("off", "simple")
    parser = build_parser(spec)
    with pytest.raises(SystemExit):
        parser.parse_args(["--trace", "deep"])
    with pytest.raises(ValueError, match="--trace deep"):
        build_train_cmd("fsdp", "c.yaml", trace="deep")


def test_jobspec_and_web_reject_deep_for_fsdp():
    from src.jobs.spec import JobSpec
    from src.views import launch_form as lf
    assert lf.trace_choices("fsdp") == ("simple",)
    assert not lf.monitor_supported("fsdp")
    assert lf.monitor_supported("ddp")
    assert not lf.logging_for_preset("Full", "fsdp", None).monitor
    problems = JobSpec(strategy="fsdp", config="configs/train_fsdp_kaggle.yaml",
                       trace="deep", n_gpus=2).validate()
    assert any("deep" in p for p in problems)
    gpu_problems = JobSpec(strategy="fsdp", config="configs/train_fsdp_kaggle.yaml",
                           n_gpus=2, gpus=(0,)).validate()
    assert any(p.startswith("fsdp needs as many gpus") for p in gpu_problems)
