"""Predicciones de test en el Inspector: dónde se guardan (`test_preds_<ts>.npz`), cómo se
descubren y se leen desde la web (solo dentro de `logs/`) y cómo alimentan las vistas."""
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from src.analysis.io import (
    default_predictions_path, run_location, run_stamp_for,
    save_predictions,
)

CLASSES = ["g0", "g1", "g2"]
PROBS = np.array([[.8, .1, .1], [.2, .7, .1], [.1, .2, .7], [.1, .6, .3]])
TARGETS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])


def _save(path, **kw):
    return save_predictions(path, PROBS, TARGETS, 0.4, CLASSES, "multiclass", **kw)


def _when(stamp: str) -> float:
    return datetime.strptime(stamp, "%d%m%Y_%H%M%S").timestamp()


# ── Convención de ruta ──────────────────────────────────────────────────────────

def test_run_location_swaps_checkpoints_for_logs_when_no_config():
    assert run_location("checkpoints/local/panda/single/vit/checkpoint_epoch_003.pt") \
        == (Path("logs/local/panda/single/vit"), None)
    assert run_location("/data/checkpoints/verode/ddp/m/c.pt") == (Path("/data/logs/verode/ddp/m"),
                                                                    None)
    assert run_location("somewhere/else/c.pt") == (None, None)


def test_run_location_uses_the_stamp_folder_of_new_checkpoints():
    loc = run_location("checkpoints/local/panda/single/vit/20112026_101500/best.pt")
    assert loc == (Path("logs/local/panda/single/vit"), "20112026_101500")


def test_run_location_follows_the_config_not_the_text():
    # checkpoint.dir = checkpoints/vit_tiny, output.env = local (configs/models/vit_tiny.yaml)
    ckpt = "checkpoints/vit_tiny/single/vit_tiny/20112026_101500/last.pt"
    assert run_location(ckpt, "checkpoints/vit_tiny", "local") \
        == (Path("logs/local/single/vit_tiny"), "20112026_101500")
    # un checkpoint fuera de checkpoint.dir cae a la deducción por texto
    assert run_location("elsewhere/x.pt", "checkpoints/vit_tiny", "local") == (None, None)


def test_run_stamp_picks_the_run_that_wrote_the_checkpoint(tmp_path):
    for name in ("train_01112026_100000.log", "train_deep_05112026_100000.log",
                 "events_18112026_090000.jsonl", "train_legacy.log"):
        (tmp_path / name).write_text("")
    assert run_stamp_for(tmp_path, _when("06112026_120000")) == ("05112026_100000", True)
    assert run_stamp_for(tmp_path, _when("20112026_120000")) == ("18112026_090000", True)
    assert run_stamp_for(tmp_path, _when("01102026_000000")) == ("18112026_090000", True)
    assert run_stamp_for(tmp_path) == ("18112026_090000", True)
    assert run_stamp_for(tmp_path / "missing") == (None, False)


def test_run_stamp_single_run_is_not_ambiguous(tmp_path):
    (tmp_path / "train_05112026_100000.log").write_text("")
    assert run_stamp_for(tmp_path, _when("06112026_120000")) == ("05112026_100000", False)
    assert run_stamp_for(tmp_path, _when("01112026_120000")) == ("05112026_100000", True)


def test_default_predictions_path_old_shared_folder_warns_when_ambiguous(tmp_path):
    logs = tmp_path / "logs" / "local" / "single" / "vit"
    logs.mkdir(parents=True)
    for ts in ("05112026_100000", "06112026_100000"):
        (logs / f"train_{ts}.log").write_text("")
    ckpt = tmp_path / "checkpoints" / "local" / "single" / "vit" / "checkpoint_epoch_001.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"")
    os.utime(ckpt, (_when("05112026_150000"),) * 2)
    msgs = []
    assert default_predictions_path(ckpt, warn=msgs.append) == logs / "test_preds_05112026_100000.npz"
    assert len(msgs) == 1 and "05112026_100000" in msgs[0]


def test_default_predictions_path_new_layout_uses_the_stamp_folder(tmp_path):
    ckpt = tmp_path / "checkpoints" / "local" / "single" / "vit" / "20112026_101500" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"")
    msgs = []
    path = default_predictions_path(ckpt, warn=msgs.append)
    assert path == tmp_path / "logs" / "local" / "single" / "vit" / "test_preds_20112026_101500.npz"
    assert msgs == []


def test_default_predictions_path_finds_the_run_by_stamp_outside_checkpoints(tmp_path):
    # Checkpoint saved with --set checkpoint.dir=/elsewhere: only its stamp folder is known.
    logs = tmp_path / "logs" / "local" / "medmnist_derma" / "single" / "vit_tiny"
    logs.mkdir(parents=True)
    (logs / "train_deep_30112026_143343.log").write_text("")
    ckpt = tmp_path / "ssd" / "derma" / "medmnist_derma" / "single" / "vit_tiny" / "30112026_143343" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    msgs = []
    path = default_predictions_path(ckpt, warn=msgs.append, prefix="test", suffix=".csv",
                                    logs_root=tmp_path / "logs")
    assert path == logs / "test_30112026_143343.csv"
    assert msgs == []


def test_find_run_dir_is_none_when_missing_or_duplicated(tmp_path):
    from src.analysis.io import find_run_dir
    for env in ("local", "verode"):
        d = tmp_path / env
        d.mkdir()
        (d / "run_30112026_143343.json").write_text("{}")
    assert find_run_dir("30112026_143343", tmp_path) is None
    assert find_run_dir("01012026_000000", tmp_path) is None
    assert find_run_dir("30112026_143343", tmp_path / "nope") is None


def test_default_predictions_path_falls_back_to_evaluation_stamp(tmp_path):
    now = datetime(2026, 11, 20, 9, 30, 5)
    msgs = []
    path = default_predictions_path(tmp_path / "ckpt.pt", now, warn=msgs.append)  # fuera
    assert path == Path("logs/test_preds_20112026_093005.npz") and msgs
    nolog = tmp_path / "checkpoints" / "local" / "single" / "vit" / "c.pt"   # sin logs
    assert default_predictions_path(nolog, now).name == "test_preds_20112026_093005.npz"


def test_threshold_source_roundtrip_and_old_files(tmp_path):
    from src.analysis.io import load_predictions
    new = _save(tmp_path / "new.npz", threshold_source="test")
    assert load_predictions(new).threshold_source == "test"
    old = _save(tmp_path / "old.npz")          # sin la clave: sigue cargando
    assert load_predictions(old).threshold_source is None


# ── Descubrimiento y lectura segura ─────────────────────────────────────────────

# ── Del .npz a las vistas ───────────────────────────────────────────────────────

def test_default_path_for_the_results_csv_has_the_runs_stamp(tmp_path):
    # `eval --output` without a path: test_<ts>.csv, the name the web pairs with the run
    ckpt = tmp_path / "checkpoints" / "local" / "single" / "vit" / "20112026_101500" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"")
    base = tmp_path / "logs" / "local" / "single" / "vit"
    assert default_predictions_path(ckpt, prefix="test", suffix=".csv") == base / "test_20112026_101500.csv"
    assert default_predictions_path(ckpt, prefix="val", suffix=".csv") == base / "val_20112026_101500.csv"
