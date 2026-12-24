"""El benchmark no asume BigEarthNet: tamaños de split, perfil de I/O, predicción y resolución."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.benchmark import BenchmarkChecker, ReportFormatter
from src.benchmark.dataset_sizes import (BIGEARTHNET_TRAIN, BIGEARTHNET_VAL,
                                         resolve_split_sizes)


_MODEL = "vit_tiny_patch16_224"


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    """Tests run on CPU (AGENTS.md): even if a GPU is there (and busy training), do not use it."""
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _panda_root(tmp_path, n_train=7, n_val=3):
    n = n_train + n_val
    ids = [f"img{i}" for i in range(n)]
    pd.DataFrame({"image_id": ids, "data_provider": ["karolinska"] * n,
                  "isup_grade": [i % 6 for i in range(n)]}).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"image_id": ids,
                  "split": ["train"] * n_train + ["val"] * n_val}).to_csv(tmp_path / "splits.csv", index=False)
    return {"data": {"name": "panda", "root": str(tmp_path)}}


def test_panda_sizes_come_from_the_partition(tmp_path):
    assert resolve_split_sizes(_panda_root(tmp_path)) == (7, 3)


def test_explicit_sizes_win(tmp_path):
    cfg = _panda_root(tmp_path)
    assert resolve_split_sizes(cfg, 100, 50) == (100, 50)
    assert resolve_split_sizes(cfg, train_size=100) == (100, 3)


def test_unreadable_non_bigearthnet_is_an_error_not_a_guess(tmp_path):
    cfg = {"data": {"name": "panda", "root": str(tmp_path / "no_existe")}}
    with pytest.raises(ValueError, match="--train-size"):
        resolve_split_sizes(cfg)
    assert resolve_split_sizes(cfg, 10, 5) == (10, 5)


def test_bigearthnet_keeps_its_defaults():
    assert resolve_split_sizes({}) == (BIGEARTHNET_TRAIN, BIGEARTHNET_VAL)
    cfg = {"data": {"name": "bigearthnet", "metadata": "/no/existe.parquet"}}
    assert resolve_split_sizes(cfg) == (237871, 122342)


def _run(cfg):
    checker = BenchmarkChecker(_MODEL, [2], [1], ["off"], 100, 50,
                               profile_disk=False, analyze_ddp=False, config=cfg)
    report = checker.run()
    fmt = ReportFormatter()
    fmt.print(report)
    return report, "\n".join(fmt._lines)


def test_non_bigearthnet_has_no_f1_prior():
    cfg = {"data": {"name": "medmnist_breast"}, "model": {"img_size": 32}}
    report, text = _run(cfg)
    assert report.performance_prediction is None
    assert "Sin prior calibrado" in text and "medmnist_breast" in text
    assert "Val F1 esperado" not in text
    assert "Patches encontrados" not in text


def test_bigearthnet_still_predicts_f1():
    report, text = _run({"model": {"img_size": 32}})
    assert report.performance_prediction is not None
    assert "Val F1 esperado" in text
    assert "Sin prior calibrado" not in text


def test_benchmark_uses_model_img_size():
    from src.models.vit import build_model, input_size
    cfg = {"data": {"name": "medmnist_breast"}, "model": {"img_size": 64}}
    checker = BenchmarkChecker(_MODEL, [2], [1], ["off"], 100, 50, config=cfg)
    model = build_model(model_name=_MODEL, pretrained=False,
                        num_classes=checker._spec.num_classes, in_chans=checker._spec.in_channels,
                        img_size=checker._img_size)
    assert input_size(model) == 64
    assert checker._benchmarker(model, "fp32")._side == 64


def test_random_targets_include_auxiliary_columns():
    from src.training.tasks import get_task
    plain = get_task("multiclass").random_targets(5, 6)
    assert plain.shape == (5, 6)
    aux = get_task("multiclass", aux_sizes=(4, 4), num_main=6).random_targets(5, 6)
    assert aux.shape == (5, 14)
    for lo, hi in ((0, 6), (6, 10), (10, 14)):
        assert aux[:, lo:hi].sum(dim=1).eq(1).all()


def _gleason_cfg(aux):
    return {"data": {"name": "panda", "aux_gleason": aux, "root": "/no/existe"},
            "model": {"img_size": 32, "pretrained": False}, "training": {"lr": 0.0001}}


def test_the_study_starts_from_the_weights_of_the_config(monkeypatch):
    from src.benchmark import checker as module
    asked = []

    def build(**kw):
        asked.append(kw["pretrained"])
        if len(asked) > 1:
            raise OSError("no network")
        return "pretrained model"

    monkeypatch.setattr(module, "build_model", build)

    def study_model(model_cfg):
        config = {"data": {"name": "medmnist_breast"}, **({"model": model_cfg} if model_cfg else {})}
        return BenchmarkChecker(_MODEL, [2], [1], ["off"], 100, 50, config=config)._study_model("random model")

    assert study_model({"pretrained": False}) == study_model(None) == ("random model", False)
    assert asked == []
    assert study_model({"img_size": 32}) == ("pretrained model", True)       # the default of a training
    assert study_model({"pretrained": True}) == ("random model", False)      # they could not be downloaded


def test_convergence_study_works_with_auxiliary_heads():
    from src.models.vit import build_model
    cfg = _gleason_cfg(True)
    checker = BenchmarkChecker(_MODEL, [2], [1], ["off"], 100, 50,
                               config=cfg, convergence_study=True, study_steps=3)
    assert checker._task.aux_columns == 8
    model = build_model(model_name=_MODEL, pretrained=False,
                        num_classes=checker._spec.head_outputs(cfg["data"]),
                        in_chans=checker._spec.in_channels, img_size=32)
    assert checker._run_convergence_study(model) is not None


def test_the_report_keeps_the_input_and_the_memory_options_it_was_measured_with(tmp_path, monkeypatch):
    from src.runs.benchmark_parser import parse_benchmark_csv
    monkeypatch.chdir(tmp_path)
    report, _ = _run({"model": {"img_size": 32}, "training": {"grad_checkpointing": True, "grad_accum_steps": 2}})
    ReportFormatter().write_csv(report)
    meta, _table = parse_benchmark_csv(next(tmp_path.rglob("benchmark_*.csv")))
    assert (meta["img_size"], meta["grad_checkpointing"], meta["grad_accum_steps"]) == (32, 1, 2)


def test_task_without_auxiliary_heads_is_unchanged():
    cfg = _gleason_cfg(False)
    checker = BenchmarkChecker(_MODEL, [2], [1], ["off"], 100, 50, config=cfg)
    assert checker._task.aux_columns == 0
    assert checker._spec.head_outputs(cfg["data"]) == checker._spec.num_classes


def test_run_with_auxiliary_heads_completes_the_study():
    checker = BenchmarkChecker(_MODEL, [2], [1], ["off"], 100, 50, profile_disk=False,
                               analyze_ddp=False, config=_gleason_cfg(True),
                               convergence_study=True, study_steps=3)
    report = checker.run()
    assert report.study_report is not None
    assert not report.results[0].oom
