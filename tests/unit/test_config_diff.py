"""Diferencias de configuración y entorno entre runs (src/analysis/config_diff.py)."""
from src.analysis.config_diff import diff_settings, run_config, run_environment


def test_only_differing_settings_are_changed():
    a = {"lr": "0.1", "size": "512", "seed": "1"}
    b = {"lr": "0.1", "size": "768", "seed": "1"}
    changed, same = diff_settings([a, b])
    assert [(r.key, r.values) for r in changed] == [("size", ("512", "768"))]
    assert [r.key for r in same] == ["lr", "seed"]


def test_three_runs_with_one_odd_value():
    changed, same = diff_settings([{"x": "1"}, {"x": "1"}, {"x": "2"}])
    assert changed[0].values == ("1", "1", "2") and not same


def test_a_missing_value_is_absent_not_a_difference():
    changed, same = diff_settings([{"a": "1", "git_dirty": "false"}, {"a": "1"}])
    assert not changed
    assert [(r.key, r.values) for r in same] == [("a", ("1", "1")), ("git_dirty", ("false", None))]


def test_missing_key_in_a_complete_config_is_a_difference():
    changed, _ = diff_settings([{"a": "1", "accum": "2"}, {"a": "1"}], missing_differs=True)
    assert [(r.key, r.values) for r in changed] == [("accum", ("2", None))]


def test_a_run_without_settings_never_causes_a_difference():
    changed, same = diff_settings([{"a": "1"}, {}, {"a": "1"}], missing_differs=True)
    assert not changed and same[0].values == ("1", None, "1")


def test_run_config_uses_the_trained_model_and_strategy():
    manifest = {"model": "resnet50", "mode": "ddp", "world_size": 2}
    out = run_config(manifest, [("model.name", "vit_small"), ("training.lr", "0.1")], {"lr": "x"})
    assert out == {"model.name": "resnet50", "training.lr": "0.1", "strategy": "ddp",
                   "world_size": "2"}


def test_run_config_falls_back_to_the_log_line():
    assert run_config({}, [], {"lr": "0.1"}) == {"lr": "0.1"}


def test_run_environment_fields_and_gpu_count():
    env = {"host": "local", "python": "3.12.3", "torch": "2.9.0", "timm": "1.0.20",
           "git_commit": "abc1234", "git_dirty": True, "devices": ["Tesla T4", "Tesla T4"]}
    out = run_environment(env)
    assert out == {"gpu": "Tesla T4", "n_gpus": "2", "python": "3.12.3", "torch": "2.9.0",
                   "timm": "1.0.20", "git_commit": "abc1234", "git_dirty": "true"}
    assert "host" not in out


def test_run_environment_old_run_has_no_git_dirty_and_none_is_not_a_value():
    out = run_environment({"git_commit": "abc", "git_dirty": None, "devices": []})
    assert out == {"git_commit": "abc"}
    assert run_environment(None) == {}
