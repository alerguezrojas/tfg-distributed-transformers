"""Diferencias de configuración y entorno entre runs (src/analysis/config_diff.py)."""
from src.analysis.config_diff import (
    diff_settings,
    is_complete,
    is_path_setting,
    run_config,
    run_environment,
    split_paths,
)


def test_only_differing_settings_are_changed():
    a = {"lr": "0.1", "size": "512", "seed": "1"}
    b = {"lr": "0.1", "size": "768", "seed": "1"}
    changed, same, single = diff_settings([a, b])
    assert [(r.key, r.values) for r in changed] == [("size", ("512", "768"))]
    assert [r.key for r in same] == ["lr", "seed"] and not single


def test_three_runs_with_one_odd_value():
    changed, same, _ = diff_settings([{"x": "1"}, {"x": "1"}, {"x": "2"}])
    assert changed[0].values == ("1", "1", "2") and not same


def test_not_recorded_is_not_a_difference_and_one_value_is_not_the_same():
    changed, same, single = diff_settings([{"a": "1", "git_dirty": "false"}, {"a": "1"}])
    assert not changed
    assert [(r.key, r.values) for r in same] == [("a", ("1", "1"))]
    assert [(r.key, r.values, r.unset) for r in single] == [
        ("git_dirty", ("false", None), (False, False))]


def test_not_set_in_a_complete_config_is_a_difference():
    changed, _, _ = diff_settings([{"a": "1", "accum": "2"}, {"a": "1"}], [True, True])
    assert [(r.key, r.values, r.unset) for r in changed] == [("accum", ("2", None), (False, True))]


def test_an_incomplete_config_never_causes_a_difference():
    """A manifest rebuilt from the log has a part of the keys: what it lacks was not recorded."""
    changed, same, single = diff_settings([{"a": "1", "accum": "2"}, {"a": "1"}], [True, False])
    assert not changed and [r.key for r in same] == ["a"] and [r.key for r in single] == ["accum"]


def test_completeness_is_per_run():
    runs = [{"a": "1", "b": "2"}, {"a": "1"}, {"a": "1", "b": "2"}]
    changed, _, _ = diff_settings(runs, [True, False, True])
    assert not changed
    changed, _, _ = diff_settings(runs, [True, True, True])
    assert changed[0].unset == (False, True, False)


def test_complete_manifests_are_the_ones_written_by_the_run():
    assert is_complete({"source": "training", "config": {"a": 1}})
    assert is_complete({"source": "events", "config": {"a": 1}})
    assert not is_complete({"source": "log", "config": {"training": {}}})
    assert not is_complete({"source": "training", "config": {}})
    assert not is_complete(None)


def test_paths_are_told_apart_by_key_and_by_value():
    for key in ("checkpoint.dir", "data.root", "data.metadata", "output.log_dir", "x.img_path"):
        assert is_path_setting(key, "x")
    assert is_path_setting("other.name", "/abs/x") and is_path_setting("other.name", "~/x")
    assert not is_path_setting("training.lr", "0.1")
    assert not is_path_setting("data.mosaics", "mosaics_l1_36x256")


def test_split_paths_moves_a_key_in_every_run_if_it_is_a_path_in_any():
    others, paths = split_paths([{"data.root": "<data_root:x>", "lr": "1"}, {"data.root": "~/x"}])
    assert others == [{"lr": "1"}, {}] and paths == [{"data.root": "<data_root:x>"}, {"data.root": "~/x"}]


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
