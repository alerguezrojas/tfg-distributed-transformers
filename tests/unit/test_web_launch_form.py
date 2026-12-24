"""Logic of the Launch page (src/views/launch_form.py): options, JobSpec and estimate. CPU only."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.jobs.hardware import GpuInfo
from src.views import launch_form as lf

FREE = GpuInfo(0, "NVIDIA GeForce RTX 3060 Ti", 8192, 10, 0)
BUSY = GpuInfo(1, "NVIDIA GeForce RTX 3060 Ti", 8192, 4765, 87, (123,))
VIT_B = "vit_base_patch16_224"


def _cfg(**kw):
    base = dict(path="configs/train.yaml", dataset="bigearthnet", model=VIT_B,
                epochs=30, batch_size=32, seed=None, img_size=None)
    return lf.ConfigOption(**{**base, **kw})


def test_train_configs_excludes_eval_demo_and_test():
    configs = lf.train_configs()
    names = {c.path.split("/")[-1] for c in configs}
    assert "train.yaml" in names
    assert not [n for n in names if n.startswith("eval_") or "demo" in n or "test" in n]
    assert configs[0].path == "configs/train.yaml" and configs[0].dataset == "bigearthnet"
    assert any(c.dataset == "panda" for c in configs)


def test_strategy_options_follow_the_gpus():
    none = {o.name: o for o in lf.strategy_options([])}
    assert not any(o.enabled for o in none.values())
    one = {o.name: o for o in lf.strategy_options([FREE])}
    assert one["single"].enabled and not one["ddp"].enabled and not one["pipeline"].enabled
    assert "2 GPUs" in one["ddp"].reason
    two = {o.name: o for o in lf.strategy_options([FREE, BUSY])}
    assert two["ddp"].enabled and two["model_parallel"].enabled


def test_default_gpus_are_the_free_ones():
    assert lf.default_gpus("single", [BUSY, FREE]) == [0]
    assert lf.default_gpus("single", [BUSY]) == []
    assert lf.default_gpus("ddp", [FREE]) == []                   # needs two free
    assert lf.default_gpus("ddp", [FREE, GpuInfo(2, "x", 8192, 0, 0)]) == [0, 2]


def test_gpu_selection_problems():
    assert lf.gpu_selection_problems("single", []) == ["Select at least one GPU."]
    assert lf.gpu_selection_problems("ddp", [0])
    assert lf.gpu_selection_problems("single", [0, 1])
    assert lf.gpu_selection_problems("ddp", [0, 1]) == []


def test_build_spec_leaves_config_defaults_out():
    v = lf.FormValues("single", "configs/train.yaml", VIT_B, (0,), 30, 32, "fp32")
    spec = lf.build_spec(v, _cfg())
    assert spec.model is None and spec.epochs is None and spec.batch_size is None
    assert spec.precision is None and spec.gpus == (0,)
    assert spec.validate() == []


def test_build_spec_with_changes_and_overrides():
    log = lf.logging_for_preset("Full", "single")
    v = lf.FormValues("single", "configs/train.yaml", "vit_tiny_patch16_224", (0,), 2, 16, "amp",
                      7, log, overrides={"training.lr": "0.0002", "data.num_workers": " ",
                                         "bad.key": "1"})
    spec = lf.build_spec(v, _cfg())
    assert (spec.model, spec.epochs, spec.batch_size, spec.precision, spec.seed) == \
        ("vit_tiny_patch16_224", 2, 16, "amp", 7)
    assert spec.overrides == ("training.lr=0.0002",)
    assert spec.monitor and spec.trace == "simple" and "model-summary" in spec.inspect
    assert spec.validate() == []
    cmd = spec.command()
    assert "--precision" in cmd and "amp" in cmd and "--monitor" in cmd


def test_ddp_counts_the_gpus_and_hetero_ignores_batch_and_precision():
    v = lf.FormValues("ddp", "configs/train.yaml", None, (0, 1), batch_size=8)
    assert lf.build_spec(v, _cfg()).n_gpus == 2
    v = lf.FormValues("heterogeneous", "configs/train_heterogeneous_ddp.yaml", None, (0,),
                      batch_size=8, precision="amp")
    spec = lf.build_spec(v, None)
    assert spec.batch_size is None and spec.precision is None and spec.validate() == []


def test_logging_presets_are_trimmed_by_strategy():
    assert lf.logging_for_preset("Basic", "single") == lf.Logging()
    full = lf.logging_for_preset("Full", "pipeline")
    assert full.inspect == () and full.monitor
    custom = lf.Logging(True, "deep", ("plot",), (), ("anomalies",))
    assert lf.logging_for_preset("Custom", "single", custom) == custom
    assert lf.logging_for_preset("Custom", "model_parallel", custom).trace == "simple"
    assert "deep" not in lf.trace_choices("pipeline") and "off" not in lf.trace_choices("single")


def test_form_problems_collects_gpu_and_spec_errors():
    v = lf.FormValues("single", "configs/nope.yaml", None, ())
    problems = lf.form_problems(v, lf.build_spec(v, None))
    assert any("GPU" in p for p in problems) and any("config" in p for p in problems)


def _kw(**extra):
    return dict(gpu_name=FREE.name, n_train=5000, n_val=1500, in_chans=3, num_classes=19,
                img_size=224, model_name=VIT_B, epochs=3, batch_size=16, **extra)


def test_estimate_with_fake_hardware():
    spec = lf.build_spec(lf.FormValues("single", "configs/train.yaml", None, (0,),
                                       precision="amp"), _cfg())
    est = lf.estimate(spec, free_gb=lf.free_gb_of(FREE), **_kw())
    assert not est.skipped and est.fits
    assert est.total_s == pytest.approx(3 * est.epoch_s, rel=0.05)
    assert est.calibrated and est.time_error == "about 11 %" and lf.memory_advice(est, "amp") == ""
    tight = lf.estimate(spec, free_gb=1.0, **_kw())
    assert not tight.fits and tight.max_batch < 16
    advice = lf.memory_advice(tight, "amp")
    assert "1.0 GB free" in advice and "gradient checkpointing" in advice
    assert "mixed precision" not in advice                       # already amp
    assert "mixed precision" in lf.memory_advice(tight, "fp32")


def test_the_estimate_has_a_range_only_for_what_the_predictor_counts():
    spec = lf.build_spec(lf.FormValues("single", "configs/train.yaml", None, (0,), precision="amp"), _cfg())
    big = {**_kw(), "img_size": 512}                             # limited by the GPU, not by the disk
    est = lf.estimate(spec, **big)
    assert est.total_range_s == pytest.approx((0.92 * est.total_s, 1.39 * est.total_s))
    assert lf.estimate(spec, **_kw()).total_range_s is None
    assert lf.estimate(spec, uncounted=True, **big).total_range_s is None
    for extra in ({"trace": "deep"}, {"inspect": ("grad-monitor",)}, {"inspect": ("model-summary", "anomalies")},
                  {"inspect": ("batch-table",)}, {"overrides": ("training.grad_checkpointing=true",)},
                  {"overrides": ("training.grad_checkpointing=yes",)}, {"overrides": ("training.lr=[",)}):
        assert lf.estimate(replace(spec, **extra), **big).total_range_s is None, extra
    plain = replace(spec, inspect=("model-summary",), overrides=("training.lr=0.0002",))
    assert lf.estimate(plain, **big).total_range_s is not None


@pytest.mark.parametrize("extra, expected", [
    ("", False), ("model:\n  freeze_backbone: true", True), ("data:\n  color_jitter: 0.4", True),
    ("training:\n  grad_checkpointing: true", True), ("distributed:\n  comm_hook: fp16", True),
    ("distributed:\n  comm_hook: none", False)])
def test_a_config_says_whether_it_does_work_that_is_not_predicted(tmp_path, extra, expected):
    path = tmp_path / "c.yaml"
    path.write_text(f"seed: 1\n{extra}\n", encoding="utf-8")
    assert lf.config_option(path).uncounted is expected


def test_estimate_skips_without_inputs_or_unknown_gpu():
    spec = lf.build_spec(lf.FormValues("single", "configs/train.yaml", None, (0,)), _cfg())
    assert "training images" in lf.estimate(spec, **{**_kw(), "n_train": None}).skipped
    assert "not in the predictor" in lf.estimate(spec, **{**_kw(), "gpu_name": "Foo 9000"}).skipped
    assert "cannot be profiled" in lf.estimate(spec, resolve=lambda *a: None, **_kw()).skipped


def test_error_text_distinguishes_calibrated_extrapolated_and_flops_only():
    assert lf.time_error_text("RTX 3060 Ti", "amp", "three-term") == ("about 11 %", True)
    assert lf.time_error_text("A100 40GB", "amp", "three-term")[1] is False
    assert lf.time_error_text("RTX 3060 Ti", "bf16", "mfu")[1] is False
    assert lf.time_error_text("RTX 3060 Ti", "fp32", "three-term", "convnext_tiny") == ("up to 3 times slower", True)
    assert lf.time_error_text("RTX 3060 Ti", "amp", "three-term", "convnext_tiny")[0] == "about 11 %"
    assert lf.time_error_text("V100-PCIE", "fp32", "three-term") == ("about 14 %", True)


def test_sizes_come_from_the_config_then_from_runs_of_the_same_config(tmp_path):
    import pandas as pd
    meta = tmp_path / "metadata.parquet"
    pd.DataFrame({"split": ["train"] * 7 + ["validation"] * 3 + ["test"]}).to_parquet(meta)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"data:\n  metadata: '{meta}'\n", encoding="utf-8")
    size = lf.sizes_from_config(cfg, environ={"PARAVIT_MACHINE": "none"})
    assert (size.n_train, size.n_val, size.source) == (7, 3, "the config's metadata")
    cfg.write_text("data:\n  metadata: '/nonexistent.parquet'\n", encoding="utf-8")
    assert lf.sizes_from_config(cfg, environ={"PARAVIT_MACHINE": "none"}) is None

    def run(ts, cmd, n):
        return SimpleNamespace(sort_key=ts, meta=SimpleNamespace(n_train=n, n_val=n // 2, command=cmd))
    runs = [run("1", "x --config configs/a.yaml", 100), run("2", "x --config configs/a.yaml", 200),
            run("3", "x --config configs/b.yaml", 5)]
    assert lf.sizes_from_runs(runs, "configs/a.yaml").n_train == 200
    assert lf.sizes_from_runs(runs, "configs/c.yaml") is None


def test_default_precision_is_amp_unless_the_config_says_otherwise():
    assert lf.default_precision(_cfg()) == "amp"
    assert lf.default_precision(_cfg(precision="fp32")) == "fp32"


def test_small_helpers():
    assert lf.format_duration(45) == "45 s" and lf.format_duration(750) == "12 min 30 s"
    assert lf.format_duration(3900) == "1 h 05 min"
    assert lf.short_command(["python", "a.py", "--x", "y" * 200], 20).endswith("...")
    assert lf.image_size(_cfg(img_size=512), {"model.img_size": "384"}) == 384
    assert lf.image_size(_cfg(img_size=512), {}) == 512
    assert "mymodel" in lf.frequent_models(["mymodel"]) and VIT_B in lf.frequent_models()


def test_estimate_uses_the_zero_optimizer_of_the_config_only_with_ddp():
    kw = {**_kw(), "batch_size": 32}
    ddp = lf.build_spec(lf.FormValues("ddp", "configs/train.yaml", None, (0, 1),
                                      precision="amp"), _cfg())
    plain = lf.estimate(ddp, **kw)
    zero = lf.estimate(ddp, zero_optimizer=True, **kw)
    assert zero.vram_gb < plain.vram_gb
    single = lf.build_spec(lf.FormValues("single", "configs/train.yaml", None, (0,),
                                         precision="amp"), _cfg())
    assert (lf.estimate(single, zero_optimizer=True, **kw).vram_gb
            == lf.estimate(single, **kw).vram_gb)


def test_estimate_has_no_disk_floor_for_a_dataset_in_memory():
    """The same answer before launching as the console gives once launched (run_estimate.disk_of)."""
    single = lf.build_spec(lf.FormValues("single", "configs/train.yaml", None, (0,),
                                         precision="amp"), _cfg())
    on_disk = lf.estimate(single, **_kw())
    in_memory = lf.estimate(single, dataset="medmnist_derma", **_kw())
    assert lf.estimate(single, dataset="bigearthnet", **_kw()).epoch_s == on_disk.epoch_s
    assert in_memory.epoch_s < on_disk.epoch_s


def test_config_option_reads_zero_optimizer(tmp_path):
    cfg = tmp_path / "z.yaml"
    cfg.write_text("data: {name: bigearthnet}\nmodel: {name: vit_tiny_patch16_224}\n"
                   "training: {epochs: 1, batch_size: 8}\ndistributed: {zero_optimizer: true}\n")
    assert lf.config_option(cfg).zero_optimizer is True
