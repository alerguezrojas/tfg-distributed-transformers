"""Métrica principal fija por dataset (``DatasetCard.primary_metric``) sobre runs de verdad en disco:
``RunStore.ranking_rows`` busca el mejor valor de esa métrica en el CSV por época aunque el run eligiera
su mejor época con otra, y solo adjunta el test si es el de esa misma época."""
from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.api.best import best_by_dataset  # noqa: E402
from src.api.service import RunStore  # noqa: E402
from src.data.cards import CARDS  # noqa: E402

FOLDER = ("logs", "local", "medmnist_derma", "single", "vit_tiny_patch16_224")


def _run(root, stamp, f1, auc, *, select, test_auc=None):
    """A finished DermaMNIST run: one value of F1 and of AUC per epoch (``auc=None``: not logged)."""
    folder = root.joinpath(*FOLDER)
    folder.mkdir(parents=True, exist_ok=True)
    cols = "epoch,train_loss,val_loss,val_f1" + ("" if auc is None else ",val_auc")
    rows = [f"{i + 1},1.0,1.0,{f}" + ("" if auc is None else f",{auc[i]}") for i, f in enumerate(f1)]
    (folder / f"epoch_metrics_{stamp}.csv").write_text("\n".join([cols, *rows]) + "\n", encoding="utf-8")
    (folder / f"train_{stamp}.log").write_text("Entrenamiento completado\n", encoding="utf-8")
    manifest = {"v": 1, "type": "run_manifest", "run_id": stamp, "dataset": "medmnist_derma", "model": "vit_tiny_patch16_224",
                "mode": "single", "config": {"training": {"epochs": len(f1), "select_by": select}, "output": {"env": "local"}}}
    (folder / f"run_{stamp}.json").write_text(json.dumps(manifest), encoding="utf-8")
    if test_auc is not None:
        (folder / f"test_{stamp}.csv").write_text(
            f"class_idx,class_name,f1\n0,a,0.5\n\n# aggregate,loss=0.6,f1_t05=0.55,auc={test_auc}\n", encoding="utf-8")
    for f in folder.glob(f"*{stamp}*"):
        os.utime(f, (1.7e9, 1.7e9))                 # long finished: not a running run


def _by_id(root):
    return {r.id: r for r in RunStore(root).ranking_rows()}


def test_the_value_is_the_best_auc_even_if_the_run_chose_its_epoch_with_f1(tmp_path):
    _run(tmp_path, "01102026_100000", f1=[0.2, 0.6, 0.5], auc=[0.80, 0.90, 0.95], select="f1")
    plain = {r.id: r for r in RunStore(tmp_path).rows()}["01102026_100000"]
    row = _by_id(tmp_path)["01102026_100000"]
    assert (plain.metric_name, plain.best_val) == ("F1", pytest.approx(0.6))        # the table keeps the selection metric
    assert (row.metric_name, row.best_val) == ("AUC", pytest.approx(0.95))


def test_the_test_is_attached_only_when_it_is_the_same_epoch(tmp_path):
    # Selected epoch 2 (best F1) evaluated on test; the best AUC is epoch 3: no test for that figure.
    _run(tmp_path, "01102026_100000", f1=[0.2, 0.6, 0.5], auc=[0.80, 0.90, 0.95], select="f1", test_auc=0.91)
    # Same, but the best AUC is also epoch 2: its test is the one of that epoch.
    _run(tmp_path, "02102026_100000", f1=[0.2, 0.6, 0.5], auc=[0.80, 0.95, 0.90], select="f1", test_auc=0.93)
    rows = _by_id(tmp_path)
    assert rows["01102026_100000"].test is None
    assert rows["02102026_100000"].test == pytest.approx(0.93)


def test_a_run_that_selected_with_auc_keeps_its_own_figures(tmp_path):
    _run(tmp_path, "01102026_100000", f1=[0.2, 0.6], auc=[0.80, 0.90], select="auc", test_auc=0.88)
    row = _by_id(tmp_path)["01102026_100000"]
    assert (row.best_val, row.test) == (pytest.approx(0.90), pytest.approx(0.88))


def test_a_run_without_the_metric_is_left_out_and_counted(tmp_path):
    _run(tmp_path, "01102026_100000", f1=[0.2, 0.6], auc=[0.80, 0.90], select="auc")
    _run(tmp_path, "02102026_100000", f1=[0.7, 0.8], auc=None, select="f1")        # old run: no AUC column
    rows = _by_id(tmp_path)
    assert (rows["02102026_100000"].metric_name, rows["02102026_100000"].best_val) == ("F1", pytest.approx(0.8))   # its own figures
    top = best_by_dataset(list(rows.values()))[0]
    assert (top.run_id, top.metric_name, top.n_runs, top.n_without_metric) == ("01102026_100000", "AUC", 1, 1)


def test_a_dataset_where_nobody_recorded_the_metric_falls_back_and_says_so(tmp_path):
    _run(tmp_path, "01102026_100000", f1=[0.2, 0.6], auc=None, select="f1")
    client = TestClient(create_app(tmp_path, dist=tmp_path / "no-dist"), base_url="http://127.0.0.1")
    (best,) = client.get("/api/runs/best").json()
    assert (best["metric_name"], best["primary"], best["missing_metric"], best["best_val"]) == ("F1", False, "AUC", 0.6)


def test_the_endpoint_says_which_metric_it_is(tmp_path):
    _run(tmp_path, "01102026_100000", f1=[0.2, 0.6, 0.5], auc=[0.80, 0.90, 0.95], select="f1")
    _run(tmp_path, "02102026_100000", f1=[0.7, 0.8], auc=None, select="f1")
    client = TestClient(create_app(tmp_path, dist=tmp_path / "no-dist"), base_url="http://127.0.0.1")
    (best,) = client.get("/api/runs/best").json()
    assert (best["metric_name"], best["primary"], best["best_val"], best["n_without_metric"]) == ("AUC", True, 0.95, 1)


def test_every_registered_card_fixes_a_known_main_metric():
    assert {n: c.primary_metric for n, c in CARDS.items()} == {
        "bigearthnet": "f1", "panda": "qwk", "sicapv2": "qwk", "arvaniti_tma": "qwk",
        **{f"medmnist_{n}": "auc" for n in ("breast", "derma", "path", "chest", "pneumonia", "retina", "blood", "oct",
                                            "tissue", "organa", "organc", "organs")}}
