"""API de clases y casos (src/api/cases.py): runs sintéticos con ``inspect_<sello>/`` pequeños y,
si está en disco, el run real de PANDA (sus ``inspect_*`` no están en git)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from src.api import cases  # noqa: E402
from src.api.app import ROOT, create_app  # noqa: E402
from src.explore import case_images# noqa: E402

STAMP = "02122026_100000"
N_CLASSES, N_VAL, M, P = 3, 40, 8, 4

# Epoch 1 predicts every sample right; epoch 2 misses one sample by two classes and one by one.
_VAL_TARGETS = np.eye(N_CLASSES, dtype=np.uint8)[np.arange(N_VAL) % N_CLASSES]
_P2 = _VAL_TARGETS.astype(np.float32).copy()
_P2[0] = np.eye(N_CLASSES)[2]          # true 0, predicted 2 (distance 2)
_P2[1] = np.eye(N_CLASSES)[2]          # true 1, predicted 2 (distance 1)
_VAL_PROBS = {1: np.full((N_VAL, N_CLASSES), 1 / 3, np.float32) + 0.1 * _VAL_TARGETS, 2: _P2}


def _events(task, ordinal):
    def ev(t, **f):
        return {"v": 1, "type": t, "time": 1_800_000_000.0, **f}
    out = [ev("run_start", run_id=STAMP, dataset="toydata", task=task, ordinal=ordinal,
              classes=["a", "b", "c"], model="vit_tiny_patch16_224", mode="single",
              world_size=1, select_metric="f1", epochs=2, config={"training": {"epochs": 2}})]
    for ep, f1 in ((1, 0.4), (2, 0.6)):
        out += [ev("epoch_start", epoch=ep, epochs=2),
                ev("epoch_end", epoch=ep, epochs=2, epoch_time_s=1.0, train={"loss": 1.0},
                   val={"loss": 1.0, "f1": f1}, best=f1, is_best=True)]
    return out + [ev("run_end", status="completed", total_time_s=2.0)]


def _make_run(root: Path, *, task="multiclass", ordinal=True, full_val=True, csv=True,
              cam=True) -> None:
    folder = root / "logs" / "local" / "toydata" / "single" / "vit_tiny_patch16_224"
    folder.mkdir(parents=True)
    (folder / f"train_{STAMP}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    (folder / f"events_{STAMP}.jsonl").write_text(
        "\n".join(json.dumps(e) for e in _events(task, ordinal)) + "\n", encoding="utf-8")
    if csv:
        (folder / f"epoch_metrics_{STAMP}.csv").write_text(
            "epoch,train_loss,val_loss,val_f1,val_acc,val_qwk,epoch_time_s\n"
            "1,1.0,1.0,0.4,0.5,0.3,1.0\n2,0.9,0.9,0.6,0.7,0.5,1.0\n", encoding="utf-8")
    d = folder / f"inspect_{STAMP}"
    d.mkdir()
    rng = np.random.default_rng(0)
    targets = np.eye(N_CLASSES, dtype=np.uint8)[rng.integers(0, N_CLASSES, M)]
    thumbs = rng.integers(0, 255, (M, 64, 64, 3), dtype=np.uint8)
    np.savez_compressed(d / "monitor_set.npz", indices=np.arange(M) * 2, targets=targets,
                        thumbs=thumbs, panel=np.array([0, 2, 4, 6]),
                        classes=np.array(["a", "b", "c"]), task=np.array(task))
    for ep in (1, 2):
        arrays = {"probs": rng.random((M, N_CLASSES)).astype(np.float16),
                  "loss": np.zeros(M, np.float32)}
        if cam:
            arrays.update(cam=rng.integers(0, 255, (P, 8, 8), dtype=np.uint8),
                          cam_class=np.zeros(P, np.int64))
        if full_val:
            arrays.update(val_probs=_VAL_PROBS[ep].astype(np.float16), val_targets=_VAL_TARGETS)
        np.savez_compressed(d / f"epoch_{ep:03d}.npz", **arrays)


@pytest.fixture
def make_client(tmp_path):
    def make(**kw):
        _make_run(tmp_path, **kw)
        return TestClient(create_app(tmp_path, dist=tmp_path / "nodist"),
                          base_url="http://127.0.0.1")
    return make


def test_val_metrics_aligned_main_first(make_client):
    data = make_client().get(f"/api/runs/{STAMP}").json()
    series = {m["key"]: m for m in data["val_metrics"]}
    assert data["val_metrics"][0]["key"] == "val_f1"                      # main metric first
    assert set(series) == {"val_f1", "val_acc", "val_qwk"}                # no val_loss
    assert series["val_qwk"]["label"] == "QWK" and series["val_acc"]["label"] == "Accuracy"
    assert series["val_acc"]["values"] == [0.5, 0.7] and series["val_acc"]["higher_is_better"]
    assert len(series["val_f1"]["values"]) == len(data["curves"])


def test_val_metrics_come_from_the_events_without_csv(make_client):
    # no epoch CSV: the series are built from the epoch_end events, under the CSV names
    no_csv = make_client(csv=False).get(f"/api/runs/{STAMP}").json()["val_metrics"]
    assert no_csv and all(m["key"].startswith("val_") and m["key"] != "val_loss" for m in no_csv)


def test_class_report_values(make_client):
    j = make_client().get(f"/api/runs/{STAMP}/classes?epoch=2").json()
    assert j["available"] and j["epoch"] == 2 and j["epochs"] == [1, 2] and j["ordinal"]
    assert j["classes"] == ["a", "b", "c"]
    conf = np.array(j["confusion"])
    assert conf.sum() == N_VAL and conf[0, 2] == 1 and conf[1, 2] == 1
    assert j["support"] == conf.sum(axis=1).tolist()
    assert j["exact"] == pytest.approx((N_VAL - 2) / N_VAL)
    assert j["within_one"] == pytest.approx((N_VAL - 1) / N_VAL)
    assert j["recall"][0] == pytest.approx(conf[0, 0] / conf[0].sum())
    assert j["first"] == {"epoch": 1, "exact": 1.0, "within_one": 1.0}


def test_class_report_default_epoch_is_the_best(make_client):
    assert make_client().get(f"/api/runs/{STAMP}/classes").json()["epoch"] == 2


def test_class_report_non_ordinal_has_no_within_one(make_client):
    j = make_client(ordinal=False).get(f"/api/runs/{STAMP}/classes").json()
    assert j["available"] and j["within_one"] is None and j["first"]["within_one"] is None


def test_class_report_bad_epoch_is_400(make_client):
    c = make_client()
    r = c.get(f"/api/runs/{STAMP}/classes?epoch=9")
    assert r.status_code == 400 and "Epoch 9" in r.json()["detail"]
    assert c.get("/api/runs/nope/classes").status_code == 404


def test_class_report_not_available_for_multilabel(make_client):
    j = make_client(task="multilabel").get(f"/api/runs/{STAMP}/classes").json()
    assert not j["available"] and "single-label" in j["reason"] and j["confusion"] == []


def test_class_report_without_full_val(make_client):
    j = make_client(full_val=False).get(f"/api/runs/{STAMP}/classes").json()
    assert not j["available"] and "full validation" in j["reason"]


def test_cases_from_synthetic_run(make_client):
    j = make_client().get(f"/api/runs/{STAMP}/cases?epoch=1").json()
    assert j["available"] and j["epoch"] == 1 and j["image_source"] == "thumbnail"
    assert len(j["cases"]) == P
    c = j["cases"][1]
    assert c["index"] == 1 and c["sample_id"] is None and c["detail"] is None
    assert c["provider"] is None and c["has_cam"]
    assert len(c["probs"]) == N_CLASSES and c["pred"] == int(np.argmax(c["probs"]))


def test_cases_not_available_for_binary(make_client):
    j = make_client(task="binary").get(f"/api/runs/{STAMP}/cases").json()
    assert not j["available"] and "single-label" in j["reason"]


def test_case_images(make_client):
    c = make_client()
    tissue = c.get(f"/api/runs/{STAMP}/cases/0/image")
    assert tissue.status_code == 200 and tissue.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(tissue.content)).size == (cases.THUMB_SIDE, cases.THUMB_SIDE)
    cam = c.get(f"/api/runs/{STAMP}/cases/2/image?layer=cam&epoch=2")
    assert cam.status_code == 200 and max(Image.open(io.BytesIO(cam.content)).size) <= 512
    assert cam.content != c.get(f"/api/runs/{STAMP}/cases/2/image").content
    for url, code in ((f"/cases/{P}/image", 404), ("/cases/0/image?layer=x", 400),
                      ("/cases/0/image?layer=cam&epoch=9", 400), ("/cases/-1/image", 404)):
        assert c.get(f"/api/runs/{STAMP}{url}").status_code == code, url


def test_cam_image_404_without_maps(make_client):
    assert make_client(cam=False).get(
        f"/api/runs/{STAMP}/cases/0/image?layer=cam").status_code == 404


def _magma_rgb(x):
    return tuple(int(round(float(v))) for v in cases.magma(np.float32(x)))


def test_magma_and_overlay_formula():
    assert _magma_rgb(0.0) == (0, 0, 4) and _magma_rgb(1.0) == (252, 253, 191)
    tissue = np.full((16, 16, 3), 100, np.uint8)
    assert (cases.overlay(tissue, np.zeros((4, 4), np.uint8)) == 100).all()    # c = 0: no overlay
    hot = cases.overlay(tissue, np.full((4, 4), 255, np.uint8))
    expected = 100 * 0.25 + cases.magma(np.float32(1.0)) * 0.75                 # alpha = 0.75
    assert np.abs(hot[0, 0].astype(float) - expected).max() <= 1


# ── Resolver of PANDA images ───────────────────────────────────────────────────────────────

IDS = ["f3", "0a", "9c", "b1", "2e", "d4", "77", "a0"]        # not sorted in train.csv


def _panda_tree(root: Path, mosaics="mosaics_l1_16x256"):
    providers = ["radboud", "karolinska"]
    (root / "train.csv").write_text("image_id,data_provider,isup_grade,gleason_score\n" + "\n".join(
        f"{i},{providers[n % 2]},{n % 6},{3 + n % 2}+{4 - n % 2}" for n, i in enumerate(IDS)) + "\n",
        encoding="utf-8")
    splits = ["val", "train", "val", "test", "val", "val", "train", "val"]
    (root / "splits.csv").write_text("image_id,split\n" + "\n".join(
        f"{i},{splits[n]}" for n, i in enumerate(IDS)) + "\n", encoding="utf-8")
    (root / mosaics).mkdir()
    for i in IDS:
        Image.new("RGB", (8, 8)).save(root / mosaics / f"{i}.jpg")


def test_partition_matches_panda_dataset(tmp_path):
    """The order the web rebuilds is the one of ``PandaDataset`` (sorted by image_id), also with
    a ``data.providers`` filter."""
    pytest.importorskip("torch")
    from src.data import panda
    assert (case_images.DEFAULT_MOSAIC_DIR, case_images.MOSAIC_EXT) == (
        panda.DEFAULT_MOSAIC_DIR, panda.MOSAIC_EXT)
    _panda_tree(tmp_path)
    for cfg in ({}, {"providers": {"val": ["radboud"]}}):
        ds = panda.PandaDataset(tmp_path, "val", None, image_size=8,
                                providers=panda._providers(cfg, "val"))
        part = case_images.val_partition(tmp_path, cfg)
        assert part and [b.image_id for b in part] == ds.image_ids
        assert [b.provider for b in part] == ds.data_provider
    assert case_images.val_partition(tmp_path, {})[0].gleason == "3+4"


def test_mosaic_path(tmp_path):
    _panda_tree(tmp_path)
    assert case_images.mosaic_path(tmp_path, {}, "0a") == tmp_path / "mosaics_l1_16x256" / "0a.jpg"
    assert case_images.mosaic_path(tmp_path, {}, "../train") is None
    assert case_images.mosaic_path(tmp_path, {}, "zz") is None
    other = {"mosaics": "/other/machine/mosaics_l1_16x256"}        # absolute path of another machine
    assert case_images.mosaic_path(tmp_path, other, "0a") == tmp_path / "mosaics_l1_16x256" / "0a.jpg"


# ── The real PANDA run ─────────────────────────────────────────────────────────────────────

REAL = "29112026_223539"
_REAL_DIR = Path("logs/verode/panda/single/vit_base_patch16_224.augreg2_in21k_ft_in1k")


def _real_root() -> Path | None:
    """Repository holding the run's ``inspect_*`` (the main checkout when this is a worktree)."""
    for base in (ROOT, *ROOT.parents):
        if (base / _REAL_DIR / f"inspect_{REAL}" / "monitor_set.npz").is_file():
            return base
    return None


@pytest.fixture(scope="module")
def real_client():
    root = _real_root()
    if root is None:
        pytest.skip("the PANDA run 29112026_223539 (with its inspect_*) is not on disk")
    return TestClient(create_app(root, dist=root / "nodist"), base_url="http://127.0.0.1")


def test_real_run_class_report(real_client):
    j = real_client.get(f"/api/runs/{REAL}/classes?epoch=14").json()
    assert j["exact"] == pytest.approx(0.6755, abs=5e-5)
    assert j["within_one"] == pytest.approx(0.9033, abs=5e-5)
    assert j["confusion"][0] == [370, 55, 3, 1, 4, 1]
    j = real_client.get(f"/api/runs/{REAL}/classes?epoch=1").json()
    assert j["exact"] == pytest.approx(0.5248, abs=5e-5)
    assert j["within_one"] == pytest.approx(0.8067, abs=5e-5)


def test_real_run_cases(real_client):
    if case_images.panda_root() is None:
        pytest.skip("the PANDA dataset is not on this machine")
    j = real_client.get(f"/api/runs/{REAL}/cases?epoch=14").json()
    assert j["image_source"] == "dataset"
    c0, c12 = j["cases"][0], j["cases"][12]
    assert (c0["sample_id"], c0["label"], c0["pred"], c0["detail"]) == (
        "00a7fb880dc12c5de82df39b30533da9", 3, 3, "Gleason 4+3")
    assert (c12["label"], c12["pred"]) == (2, 3)
    assert c12["probs"][3] == pytest.approx(0.839, abs=1e-3)
    r = real_client.get(f"/api/runs/{REAL}/cases/0/image?layer=cam&epoch=14")
    assert r.status_code == 200 and max(Image.open(io.BytesIO(r.content)).size) <= 512


def test_splits_anonymised_in_manifest(tmp_path):
    _panda_tree(tmp_path)
    for name in ("<data_root:panda>/splits.csv", "<abs>/splits.csv", "/other/machine/splits.csv"):
        assert case_images.splits_file(tmp_path, {"splits": name}) == tmp_path / "splits.csv"
    assert case_images.val_partition(tmp_path, {"splits": "<abs>/splits.csv"})


def test_biopsies_dropped_when_partition_does_not_match(tmp_path):
    """A CSV whose grades disagree with the run's labels gives no sample id (never another biopsy's)."""
    _make_run(tmp_path)
    d = next(tmp_path.rglob(f"inspect_{STAMP}"))
    monitor = cases._monitor(d)
    labels = monitor.targets[monitor.panel].argmax(axis=1)
    good = [case_images.Biopsy(f"id{k}", int(g), None, None) for k, g in enumerate(labels)]
    assert cases._consistent(d, monitor, good)
    bad = [case_images.Biopsy("x", (int(labels[0]) + 1) % N_CLASSES, None, None), *good[1:]]
    assert not cases._consistent(d, monitor, bad)
    assert not cases._consistent(d, monitor, [None, *good[1:]])


def test_cam_default_epoch_matches_cases(make_client):
    c = make_client()
    assert c.get(f"/api/runs/{STAMP}/cases").json()["epoch"] == 2
    assert c.get(f"/api/runs/{STAMP}/cases/0/image?layer=cam").status_code == 200
