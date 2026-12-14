"""Unit tests for src/training/config_validator.py"""
import pytest

try:
    from src.training.config_validator import validate_config, ConfigError
except ImportError:
    pytest.skip("config_validator not available in this branch", allow_module_level=True)


def _base_cfg(**overrides):
    cfg = {
        "data": {"root": "/tmp/ds", "metadata": "/tmp/meta.parquet", "num_workers": 4},
        "model": {"name": "vit_tiny_patch16_224", "num_classes": 19},
        "training": {"epochs": 10, "batch_size": 32, "lr": 0.0001, "warmup_epochs": 3},
    }
    for k, v in overrides.items():
        cfg["training"][k] = v
    return cfg


class TestValidConfig:
    def test_minimal_valid(self):
        validate_config(_base_cfg())  # should not raise

    def test_full_valid(self):
        cfg = _base_cfg(
            weight_decay=0.05, lr_min=1e-6, grad_clip=1.0,
            label_smoothing=0.1, mixup_alpha=0.2,
            early_stopping_patience=10,
        )
        validate_config(cfg)

    def test_optional_fields_missing(self):
        cfg = {"data": {"root": "/x", "metadata": "/y"},
               "model": {"name": "vit_tiny", "num_classes": 19},
               "training": {"epochs": 5, "batch_size": 32, "lr": 0.0001}}
        validate_config(cfg)

    def test_valid_distributed(self):
        cfg = _base_cfg()
        cfg["distributed"] = {
            "backend": "nccl",
            "ranks": [{"device": "cuda", "batch_size": 64, "compute_weight": 16},
                      {"device": "cpu", "batch_size": 4, "compute_weight": 1}],
        }
        validate_config(cfg)


class TestMissingRequired:
    def test_missing_data_section(self):
        cfg = {"model": {"name": "x", "num_classes": 19},
               "training": {"epochs": 5, "batch_size": 32, "lr": 0.0001}}
        with pytest.raises(ConfigError, match="data"):
            validate_config(cfg)

    def test_missing_model_section(self):
        cfg = {"data": {"root": "/x", "metadata": "/y"},
               "training": {"epochs": 5, "batch_size": 32, "lr": 0.0001}}
        with pytest.raises(ConfigError, match="model"):
            validate_config(cfg)

    def test_missing_lr(self):
        cfg = _base_cfg()
        del cfg["training"]["lr"]
        with pytest.raises(ConfigError, match="lr"):
            validate_config(cfg)

    def test_missing_epochs(self):
        cfg = _base_cfg()
        del cfg["training"]["epochs"]
        with pytest.raises(ConfigError, match="epochs"):
            validate_config(cfg)


class TestTypeErrors:
    def test_string_lr(self):
        cfg = _base_cfg()
        cfg["training"]["lr"] = "1e-4"
        with pytest.raises(ConfigError, match="string"):
            validate_config(cfg)

    def test_string_weight_decay(self):
        cfg = _base_cfg()
        cfg["training"]["weight_decay"] = "5e-2"
        with pytest.raises(ConfigError, match="string"):
            validate_config(cfg)

    def test_negative_epochs(self):
        cfg = _base_cfg()
        cfg["training"]["epochs"] = -1
        with pytest.raises(ConfigError):
            validate_config(cfg)

    def test_zero_batch_size(self):
        cfg = _base_cfg()
        cfg["training"]["batch_size"] = 0
        with pytest.raises(ConfigError):
            validate_config(cfg)

    def test_invalid_num_classes(self):
        cfg = _base_cfg()
        cfg["model"]["num_classes"] = 0
        with pytest.raises(ConfigError, match="num_classes"):
            validate_config(cfg)

    def test_dropout_out_of_range(self):
        cfg = _base_cfg()
        cfg["model"] = {"name": "x", "num_classes": 19, "dropout": 1.5}
        with pytest.raises(ConfigError, match="dropout"):
            validate_config(cfg)


class TestWarmupVsEpochs:
    def test_warmup_equals_epochs_raises(self):
        cfg = _base_cfg()
        cfg["training"]["epochs"] = 5
        cfg["training"]["warmup_epochs"] = 5
        with pytest.raises(ConfigError, match="warmup_epochs"):
            validate_config(cfg)

    def test_warmup_greater_than_epochs_raises(self):
        cfg = _base_cfg()
        cfg["training"]["epochs"] = 3
        cfg["training"]["warmup_epochs"] = 5
        with pytest.raises(ConfigError, match="warmup_epochs"):
            validate_config(cfg)

    def test_warmup_less_than_epochs_ok(self):
        cfg = _base_cfg()
        cfg["training"]["epochs"] = 10
        cfg["training"]["warmup_epochs"] = 3
        validate_config(cfg)


class TestDistributedConfig:
    def test_invalid_backend(self):
        cfg = _base_cfg()
        cfg["distributed"] = {"backend": "invalid"}
        with pytest.raises(ConfigError, match="backend"):
            validate_config(cfg)

    def test_invalid_rank_device(self):
        cfg = _base_cfg()
        cfg["distributed"] = {"ranks": [{"device": "tpu"}]}
        with pytest.raises(ConfigError, match="device"):
            validate_config(cfg)

    def test_negative_compute_weight(self):
        cfg = _base_cfg()
        cfg["distributed"] = {"ranks": [{"device": "cuda", "compute_weight": -1}]}
        with pytest.raises(ConfigError, match="compute_weight"):
            validate_config(cfg)


@pytest.mark.parametrize("select_by", ["f1", "f1_optimal", "auc"])
def test_select_by_accepted_values(select_by):
    from src.training.config_validator import validate_config
    cfg = _base_cfg()
    cfg["training"]["select_by"] = select_by
    validate_config(cfg)


def test_select_by_unknown_rejected():
    from src.training.config_validator import validate_config, ConfigError
    cfg = _base_cfg()
    cfg["training"]["select_by"] = "loss"
    with pytest.raises(ConfigError, match="select_by"):
        validate_config(cfg)


class TestMonitorSection:
    def _with(self, monitor):
        cfg = _base_cfg()
        cfg["monitor"] = monitor
        return cfg

    def test_valid_monitor(self):
        validate_config(self._with({"enabled": True, "samples": 256, "gradcam": 0,
                                    "system_interval_s": 2.5, "layers": False}))

    def test_absent_or_empty_monitor_is_fine(self):
        validate_config(_base_cfg())
        validate_config(self._with(None))

    @pytest.mark.parametrize("monitor, message", [
        ({"sampels": 10}, "not a known key"),
        ({"samples": 0}, "must be >= 1"),
        ({"enabled": "yes"}, "must be bool"),
        ({"samples": 2.5}, "must be int"),
        ({"gradcam": True}, "must be int"),
        ({"system_interval_s": -1}, "must be >= 0"),
    ])
    def test_invalid_monitor(self, monitor, message):
        with pytest.raises(ConfigError, match=message):
            validate_config(self._with(monitor))

    def test_monitor_must_be_a_mapping(self):
        with pytest.raises(ConfigError, match="mapping"):
            validate_config(self._with([1, 2]))

    def test_valid_xray(self):
        validate_config(self._with({"xray": {"enabled": True, "samples": 2, "attention_rows": 2,
                                             "step": False, "key_grid": 8}}))
        validate_config(self._with({"xray": None}))

    @pytest.mark.parametrize("xray, message", [
        ({"smaples": 1}, "monitor.xray.smaples is not a known key"),
        ({"samples": 0}, "monitor.xray.samples must be >= 1"),
        ({"step": 1}, "monitor.xray.step must be bool"),
        ({"histogram_bins": 1}, "must be >= 2"),
        ({"samples": 2, "attention_rows": 3}, "attention_rows must be <= samples"),
        ([1], "monitor.xray must be a mapping"),
    ])
    def test_invalid_xray(self, xray, message):
        cfg = self._with({"xray": xray})
        with pytest.raises(ConfigError, match=message):
            validate_config(cfg)


class TestCheckpointKeep:
    @pytest.mark.parametrize("keep", ["best_last", "all", None])
    def test_valid(self, keep):
        cfg = _base_cfg()
        cfg["checkpoint"] = {"dir": "checkpoints/local", "keep": keep}
        validate_config(cfg)

    def test_absent_is_valid(self):
        validate_config({**_base_cfg(), "checkpoint": {"dir": "checkpoints/local"}})

    @pytest.mark.parametrize("keep", ["best", "last", "ALL", True, 3])
    def test_invalid(self, keep):
        cfg = _base_cfg()
        cfg["checkpoint"] = {"keep": keep}
        with pytest.raises(ConfigError, match="checkpoint.keep"):
            validate_config(cfg)


class TestDDPOptions:
    """distributed.zero_optimizer / comm_hook / powersgd_*: valores y solo con ddp."""

    @staticmethod
    def _cfg(**dist):
        return {**_base_cfg(), "distributed": dist}

    @pytest.mark.parametrize("dist", [
        {}, {"zero_optimizer": True}, {"comm_hook": "fp16"},
        {"comm_hook": "powersgd", "powersgd_rank": 4, "powersgd_warmup_steps": 50}])
    def test_valid_with_ddp(self, dist):
        validate_config(self._cfg(**dist), strategy="ddp")

    @pytest.mark.parametrize("dist,message", [
        ({"comm_hook": "bf16"}, "bf16 is not supported"),
        ({"comm_hook": "gzip"}, "distributed.comm_hook"),
        ({"zero_optimizer": "yes"}, "distributed.zero_optimizer"),
        ({"powersgd_rank": 0}, "distributed.powersgd_rank"),
        ({"powersgd_warmup_steps": 1}, "distributed.powersgd_warmup_steps"),
        ({"powersgd_warmup_steps": 2.5}, "distributed.powersgd_warmup_steps")])
    def test_invalid_values(self, dist, message):
        cfg = self._cfg(**dist)
        with pytest.raises(ConfigError, match=message):
            validate_config(cfg, strategy="ddp")

    @pytest.mark.parametrize("strategy", ["single", "heterogeneous", "model_parallel"])
    def test_rejected_outside_ddp(self, strategy):
        cfg = self._cfg(zero_optimizer=True, comm_hook="fp16")
        with pytest.raises(ConfigError, match="only apply to the 'ddp' strategy"):
            validate_config(cfg, strategy=strategy)

    def test_defaults_are_fine_outside_ddp(self):
        validate_config(self._cfg(zero_optimizer=False, comm_hook="none"), strategy="single")

    def test_log_fields_only_when_not_default(self):
        from src.training.ddp_options import log_fields
        assert log_fields({}) == ""
        assert log_fields(self._cfg(zero_optimizer=True, comm_hook="fp16")) == \
            " | zero=1 | comm_hook=fp16"
        assert log_fields(self._cfg(comm_hook="powersgd", powersgd_rank=3,
                                    powersgd_warmup_steps=20)) == \
            " | comm_hook=powersgd | powersgd_rank=3 | powersgd_warmup=20"


class TestFSDPOptions:
    @staticmethod
    def _cfg(**section):
        return {**_base_cfg(), "fsdp": section}

    @pytest.mark.parametrize("value", [True, False])
    def test_reshard_after_forward_valid(self, value):
        validate_config(self._cfg(reshard_after_forward=value), strategy="fsdp")

    @pytest.mark.parametrize("section,message", [
        ({"reshard_after_forward": "yes"}, "fsdp.reshard_after_forward must be true or false"),
        ({"offload": True}, "fsdp.offload is not a known key")])
    def test_invalid(self, section, message):
        cfg = self._cfg(**section)
        with pytest.raises(ConfigError, match=message):
            validate_config(cfg, strategy="fsdp")

    def test_only_with_fsdp(self):
        cfg = self._cfg(reshard_after_forward=False)
        with pytest.raises(ConfigError, match="only applies to the 'fsdp' strategy"):
            validate_config(cfg, strategy="ddp")

    def test_ddp_only_options_are_rejected_with_fsdp(self):
        cfg = {**_base_cfg(), "distributed": {"zero_optimizer": True}}
        with pytest.raises(ConfigError, match="only apply to the 'ddp' strategy"):
            validate_config(cfg, strategy="fsdp")

    def test_builder_rejects_the_monitor_with_fsdp(self):
        import torch
        from src.training.builder import TrainingSessionBuilder
        cfg = {**_base_cfg(), "monitor": {"enabled": True}}
        builder = TrainingSessionBuilder(cfg, torch.device("cpu"), distributed=True).with_fsdp()
        with pytest.raises(ConfigError, match="monitors"):
            builder.build()

    @pytest.mark.parametrize("kwargs", [{"trace": "deep"}, {"inspect": ["anomalies"]}])
    def test_builder_rejects_deep_trace_and_inspect_with_fsdp(self, kwargs):
        import torch
        from src.training.builder import TrainingSessionBuilder
        builder = TrainingSessionBuilder(_base_cfg(), torch.device("cpu"), distributed=True).with_fsdp()
        builder = builder.with_trace(kwargs["trace"]) if "trace" in kwargs else builder.with_inspect(
            *kwargs["inspect"])
        with pytest.raises(ConfigError, match="trace simple"):
            builder.build()
