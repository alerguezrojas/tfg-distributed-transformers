"""Confusion of a single-label run and the sentence that opens Compare, on a synthetic logs/ tree.

* an ordinal PANDA run (manifest says so) and a multiclass derma run: the confusion view shows the
  matrix with its reading;
* a BigEarthNet run: the co-activation view of the multi-label task, unchanged;
* two PANDA runs with paired test predictions (and a third without): Compare opens with the
  bootstrap's verdict, or says it cannot tell.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(ROOT / "src" / "web" / "app.py")
_PANDA = ("17102026_100000", "vit_tiny_patch16_224")
_PANDA2 = ("17102026_110000", "vit_small_patch16_224")
_DERMA = ("17102026_120000", "vit_tiny_patch16_224")
_BEN = ("17102026_130000", "vit_tiny_patch16_224")
_GRADES = ["ISUP 0", "ISUP 1", "ISUP 2", "ISUP 3"]
_ORDERED = np.array([[0.80, 0.15, 0.03, 0.02],
                     [0.10, 0.70, 0.15, 0.05],
                     [0.01, 0.18, 0.69, 0.12],
                     [0.02, 0.03, 0.05, 0.90]])
_NEVI = ["melanoma", "nevus"]
_CO_ACTIVATION = np.array([[0.9, 0.6, 0.4], [0.5, 0.8, 0.7], [0.3, 0.4, 0.95]])
_CFG = ("2026-10-17 10:00:00 [INFO ] Configuración: modelo={model} | batch=32/GPU (global=32) | "
        "epochs=2 | lr=0.0001 | precision=amp | loss=ce | train=500 | val=100{extra}\n")


def _confusion(path: Path, ts: str, names: list[str], matrix: np.ndarray) -> None:
    rows = [{"epoch": e, "true_class": names[i], "pred_class": names[j],
             "value": float(matrix[i, j])}
            for e in (1, 2) for i in range(len(names)) for j in range(len(names))]
    pd.DataFrame(rows).to_csv(path / f"confusion_matrix_{ts}.csv", index=False)


def _manifest(path: Path, ts: str, dataset: str, task: str, ordinal: bool, names: list[str],
              model: str, select: str) -> None:
    (path / f"run_{ts}.json").write_text(json.dumps({
        "v": 1, "type": "run_manifest", "source": "training", "run_id": ts, "dataset": dataset,
        "task": task, "classes": names, "model": model, "mode": "single", "world_size": 1,
        "select_metric": select, "ordinal": ordinal, "config": {"training": {"select_by": select}},
    }), encoding="utf-8")


def _run_files(folder: Path, ts: str, model: str, qwk: tuple[float, float], extra: str = "") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"train_{ts}.log").write_text(_CFG.format(model=model, extra=extra), encoding="utf-8")
    pd.DataFrame({"epoch": [1, 2], "train_loss": [0.5, 0.4], "val_loss": [0.6, 0.5],
                  "train_f1": [0.3, 0.4], "val_f1": [0.3, 0.4], "val_qwk": list(qwk),
                  "val_acc": [0.5, 0.6], "epoch_time_s": [10.0, 10.0]}
                 ).to_csv(folder / f"epoch_metrics_{ts}.csv", index=False)


def _test_files(folder: Path, ts: str, qwk: float, probs: np.ndarray | None,
                targets: np.ndarray) -> None:
    (folder / f"test_{ts}.csv").write_text(
        f"class_idx,class_name,f1,precision,recall\n0,a,0.5,0.5,0.5\n\n# aggregate,loss=0.2,qwk={qwk}\n",
        encoding="utf-8")
    if probs is not None:
        np.savez_compressed(folder / f"test_preds_{ts}.npz", probs=probs.astype(np.float32),
                            targets=targets.astype(np.uint8), threshold=np.float32(0.5),
                            classes=np.asarray(_GRADES), task=np.asarray("multiclass"),
                            ordinal=np.asarray(True))


def _probs(targets: np.ndarray, accuracy: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    true = targets.argmax(axis=1)
    wrong = np.clip(true + rng.choice([-1, 1], size=true.size), 0, 3)
    pred = np.where(rng.random(true.size) < accuracy, true, wrong)
    return np.eye(4)[pred] * 0.9 + 0.025


@pytest.fixture(scope="module")
def fake_root(tmp_path_factory):
    import streamlit as st
    from src.web.ui import helpers

    root = tmp_path_factory.mktemp("webroot_f")
    logs = root / "logs/local"
    targets = np.eye(4)[np.random.default_rng(0).integers(0, 4, size=300)]
    folders = {}
    for key, (ts, model) in {"panda": _PANDA, "panda2": _PANDA2}.items():
        folder = logs / "panda/single" / model
        folders[key] = folder
        _run_files(folder, ts, model, (0.60, 0.70), " | dataset=panda")
        _manifest(folder, ts, "panda", "multiclass", True, _GRADES, model, "qwk")
        _confusion(folder, ts, _GRADES, _ORDERED)
    _test_files(folders["panda"], _PANDA[0], 0.90, _probs(targets, 0.95, 1), targets)
    _test_files(folders["panda2"], _PANDA2[0], 0.60, _probs(targets, 0.55, 2), targets)
    derma = logs / "medmnist_derma/single" / _DERMA[1]
    _run_files(derma, _DERMA[0], _DERMA[1], (0.0, 0.0), " | dataset=medmnist_derma")
    _manifest(derma, _DERMA[0], "medmnist_derma", "multiclass", False, _NEVI, _DERMA[1], "auc")
    _confusion(derma, _DERMA[0], _NEVI, np.array([[0.64, 0.36], [0.05, 0.95]]))
    ben = logs / "single" / _BEN[1]
    _run_files(ben, _BEN[0], _BEN[1], (0.0, 0.0))
    _confusion(ben, _BEN[0], ["a", "b", "c"], _CO_ACTIVATION)
    old = time.time() - 3600
    for f in logs.rglob("*"):
        if f.is_file():
            os.utime(f, (old, old))
    previous = helpers.ROOT
    helpers.ROOT = root
    st.cache_data.clear()
    yield root
    helpers.ROOT = previous
    st.cache_data.clear()


@pytest.fixture(scope="module")
def labels(fake_root):
    from src.web.run_registry import discover_runs
    by_ts = {r.timestamp: r.label for r in discover_runs(fake_root)}
    return {"panda": by_ts[_PANDA[0]], "panda2": by_ts[_PANDA2[0]], "derma": by_ts[_DERMA[0]],
            "ben": by_ts[_BEN[0]]}


def _errors_page(label: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["tab"] = "run"
    at.session_state["run_label"] = label
    at.session_state["run_tab"] = "Errors"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _bold(at: AppTest) -> list[str]:
    return [m.value for m in at.markdown if m.value.startswith("**")]


def test_ordinal_confusion_shows_the_matrix_with_the_reading_and_one_grade_line(labels):
    at = _errors_page(labels["panda"])
    assert _bold(at) == ["**Most errors are between adjacent grades: "
                         "ISUP 2 predicted as ISUP 1 (18 % of ISUP 2).**"]
    assert any(c.value == "82 % of the errors are within one grade." for c in at.caption)
    assert not any(m.value == "#### Top label confusions" for m in at.markdown)


def test_multiclass_confusion_names_the_most_frequent_mistake(labels):
    at = _errors_page(labels["derma"])
    assert _bold(at) == ["**The most frequent mistake is melanoma predicted as nevus "
                         "(36 % of melanoma).**"]
    assert not any("within one grade" in c.value for c in at.caption)      # not an ordinal task


def test_multilabel_confusion_keeps_the_co_activation_view(labels):
    at = _errors_page(labels["ben"])
    assert any(m.value == "#### Top label confusions" for m in at.markdown)
    assert any("Multi-label task" in c.value for c in at.caption)
    assert not _bold(at)


def _compare_page(label: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.query_params["tab"] = "compare"
    at.session_state["run_label"] = label
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_compare_opens_with_the_paired_verdict_and_the_cost(labels):
    at = _compare_page(labels["panda"])
    first = _bold(at)[0]
    assert first.startswith("**vit_tiny beats vit_small on test QWK by +")
    assert "95% CI" in first
    assert "Compared with vit_small, it used" in first
    table = next(d.value for d in at.dataframe if "Test QWK" in d.value.columns)
    assert sorted(table["Test QWK"]) == ["0.600", "0.900"]


def test_compare_without_paired_predictions_does_not_claim_significance(labels, fake_root):
    folder = fake_root / "logs/local/panda/single" / _PANDA2[1]
    saved = folder / f"test_preds_{_PANDA2[0]}.npz"
    hidden = folder / f"hidden_{_PANDA2[0]}.npz"
    saved.rename(hidden)
    try:
        at = _compare_page(labels["panda"])
    finally:
        hidden.rename(saved)
    first = _bold(at)[0]
    assert first.startswith("**vit_tiny leads on test QWK by 0.300 over vit_small. "
                            "No paired test predictions to tell whether the gap is real.")
    assert "95% CI" not in first
