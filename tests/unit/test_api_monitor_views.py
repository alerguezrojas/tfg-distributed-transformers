"""Embeddings, dinámica y evolución del Grad-CAM de la API (src/api/monitor_views.py): runs sintéticos
con ``inspect_<sello>/`` pequeños; las cifras se comparan con las funciones de ``src/analysis`` sobre
los mismos arrays, y, si está en disco, con el run real de PANDA (sus ``inspect_*`` no están en git)."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.analysis.dynamics import cartography, flips, prob_of_true, sample_correct  # noqa: E402
from src.analysis.io import load_epoch, load_monitor_set  # noqa: E402
from src.analysis.projection import project_2d  # noqa: E402
from src.api import monitor_views  # noqa: E402
from src.api.app import ROOT, create_app  # noqa: E402

STAMP = "03122026_100000"
NC, M, P, D = 3, 24, 4, 6
EPOCHS = (1, 2, 3, 5, 6, 7, 8, 9, 10, 11)   # a gap: epoch 4 was not inspected
EMB_EPOCHS = (1, 3)
CAM_EPOCHS = EPOCHS              # more than the strip holds


def _events(task):
    def ev(t, **f):
        return {"v": 1, "type": t, "time": 1_800_000_000.0, **f}
    out = [ev("run_start", run_id=STAMP, dataset="toydata", task=task, ordinal=False,
              classes=["a", "b", "c"], model="vit_tiny_patch16_224", mode="single",
              world_size=1, select_metric="f1", epochs=5, config={"training": {"epochs": 5}})]
    for ep in range(1, 6):
        out += [ev("epoch_start", epoch=ep, epochs=5),
                ev("epoch_end", epoch=ep, epochs=5, epoch_time_s=1.0, train={"loss": 1.0},
                   val={"loss": 1.0, "f1": 0.1 * ep}, best=0.1 * ep, is_best=True)]
    return out + [ev("run_end", status="completed", total_time_s=2.0)]


def _make_run(root: Path, *, task="multiclass", epochs=EPOCHS, emb=EMB_EPOCHS, cam=CAM_EPOCHS,
              panel=True) -> Path:
    folder = root / "logs" / "local" / "toydata" / "single" / "vit_tiny_patch16_224"
    folder.mkdir(parents=True)
    (folder / f"train_{STAMP}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    (folder / f"events_{STAMP}.jsonl").write_text(
        "\n".join(json.dumps(e) for e in _events(task)) + "\n", encoding="utf-8")
    d = folder / f"inspect_{STAMP}"
    d.mkdir()
    rng = np.random.default_rng(3)
    nc = 1 if task == "binary" else NC
    names = ["malignant"] if task == "binary" else ["a", "b", "c"]
    if task == "multiclass":
        targets = np.eye(NC, dtype=np.uint8)[rng.integers(0, NC, M)]
    else:
        targets = (rng.random((M, nc)) < 0.4).astype(np.uint8)
    extra = {"panel": np.array([0, 5, 9, 14])} if panel else {}
    np.savez_compressed(d / "monitor_set.npz", indices=np.arange(M) * 2, targets=targets,
                        thumbs=rng.integers(0, 255, (M, 64, 64, 3), dtype=np.uint8),
                        classes=np.array(names), task=np.array(task), **extra)
    for ep in sorted(set(epochs) | set(cam)):
        arrays = {"probs": rng.random((M, nc)).astype(np.float16),
                  "loss": np.zeros(M, np.float32), "threshold": np.float32(0.5)}
        if ep in emb:
            arrays["embeddings"] = rng.normal(size=(M, D)).astype(np.float16)
        if ep in cam and panel:
            arrays["cam"] = rng.integers(0, 255, (P, 8, 8), dtype=np.uint8)
            arrays["cam_class"] = np.array([ep % NC, 1, 7, 0], np.int64)   # 7: out of range
        if ep in epochs or ep in cam:
            np.savez_compressed(d / f"epoch_{ep:03d}.npz", **arrays)
    return d


@pytest.fixture
def make_client(tmp_path):
    def make(**kw):
        d = _make_run(tmp_path, **kw)
        c = TestClient(create_app(tmp_path, dist=tmp_path / "nodist"), base_url="http://127.0.0.1")
        c.inspect_dir = d
        return c
    return make


# ── Embeddings ─────────────────────────────────────────────────────────────────────────────

def _check_points(c, j, epoch):
    data, mon = load_epoch(c.inspect_dir, epoch), load_monitor_set(c.inspect_dir)
    xy = project_2d(data.embeddings, "pca")
    assert j["epoch"] == epoch and j["method"] == "pca" and len(j["points"]) == M
    p = j["points"][4]
    assert (p["x"], p["y"]) == (pytest.approx(xy[4, 0]), pytest.approx(xy[4, 1]))
    assert p["true"] == mon.classes[int(mon.targets[4].argmax())] == p["true_group"]
    assert p["pred"] == mon.classes[int(data.probs[4].astype(float).argmax())] == p["pred_group"]
    assert [q["pos"] for q in j["points"]] == list(range(M))
    assert sum(q["correct"] for q in j["points"]) == int(
        sample_correct(data.probs, mon.targets, "multiclass").sum())


def test_embeddings_default_is_the_best_epoch_when_it_has_embeddings(make_client):
    c = make_client(emb=(1, 5))                      # the events' best epoch is 5
    j = c.get(f"/api/runs/{STAMP}/embeddings").json()
    assert j["available"] and j["epochs"] == [1, 5]
    _check_points(c, j, 5)


def test_embeddings_default_falls_back_to_the_last_epoch(make_client):
    c = make_client()                                # the best epoch (5) has none: 1 and 3 do
    j = c.get(f"/api/runs/{STAMP}/embeddings").json()
    assert j["epochs"] == [1, 3]
    _check_points(c, j, 3)


def test_embeddings_taken_out_while_they_are_read(make_client, monkeypatch):
    """The training rewrites an epoch without them (``monitor.embeddings_every``) between the
    listing and the reading: the default goes to another epoch and the asked one is a 400."""
    c = make_client()
    real, url = monitor_views.cases._epoch, f"/api/runs/{STAMP}/embeddings"

    def thinned(directory, files, epoch):
        data = real(directory, files, epoch)
        return replace(data, embeddings=None) if epoch == 3 else data
    monkeypatch.setattr(monitor_views.cases, "_epoch", thinned)
    _check_points(c, c.get(url).json(), 1)
    assert c.get(url + "?epoch=3").status_code == 400


def test_an_epoch_without_data_says_which_have_it(make_client):
    c = make_client(epochs=range(1, 8), emb=(1, 2, 3, 6))
    got = c.get(f"/api/runs/{STAMP}/embeddings?epoch=4")
    assert got.status_code == 400 and "1-3, 6)" in got.json()["detail"]


def test_embeddings_cache_does_not_leak_the_note_between_methods(make_client, monkeypatch):
    monkeypatch.setattr(monitor_views, "has_umap", lambda: False)
    c = make_client()
    url = f"/api/runs/{STAMP}/embeddings"
    assert c.get(url + "?method=pca").json()["note"] is None
    assert "UMAP" in c.get(url + "?method=umap").json()["note"]      # same cached projection
    assert c.get(url + "?method=pca").json()["note"] is None


def test_embeddings_cache_does_not_keep_the_language(make_client, monkeypatch):
    monkeypatch.setattr(monitor_views, "has_umap", lambda: False)
    c = make_client()
    url = f"/api/runs/{STAMP}/embeddings?method=umap"
    assert "not installed" in c.get(url).json()["note"]
    assert "no está instalado" in c.get(url, headers={"X-Paravit-Lang": "es"}).json()["note"]
    assert "not installed" in c.get(url).json()["note"]


def test_embeddings_epochs_list_follows_new_files(make_client):
    c = make_client()
    url = f"/api/runs/{STAMP}/embeddings"
    assert c.get(url).json()["epochs"] == [1, 3]
    rng = np.random.default_rng(0)
    np.savez_compressed(c.inspect_dir / "epoch_012.npz", probs=rng.random((M, NC)).astype(np.float16),
                        loss=np.zeros(M, np.float32), embeddings=rng.normal(size=(M, D)).astype(np.float16))
    j = c.get(url).json()
    assert j["epochs"] == [1, 3, 12] and j["epoch"] == 12


def test_embeddings_binary_colours_the_prediction_by_the_threshold(make_client):
    c = make_client(task="binary")
    j = c.get(f"/api/runs/{STAMP}/embeddings?epoch=3").json()
    probs = load_epoch(c.inspect_dir, 3).probs.astype(np.float32)[:, 0]
    assert [p["pred_group"] for p in j["points"]] == ["malignant" if v > 0.5 else "none" for v in probs]
    assert {p["pred_group"] for p in j["points"]} == {"malignant", "none"}
    assert {p["true"] for p in j["points"]} <= {"positive", "negative"}
    es = c.get(f"/api/runs/{STAMP}/embeddings?epoch=3", headers={"X-Paravit-Lang": "es"}).json()
    assert {p["true"] for p in es["points"]} <= {"positivo", "negativo"}
    d = c.get(f"/api/runs/{STAMP}/dynamics", headers={"X-Paravit-Lang": "es"}).json()
    assert {s["pred"] for s in d["samples"]} <= {"positivo", "negativo"}


def test_half_written_files_are_skipped_not_500(make_client):
    c = make_client()
    (c.inspect_dir / "epoch_020.npz").write_bytes(b"PK\x03\x04 truncated")
    assert c.get(f"/api/runs/{STAMP}/embeddings").json()["epochs"] == [1, 3]
    assert c.get(f"/api/runs/{STAMP}/dynamics").json()["epochs"] == list(EPOCHS)
    (c.inspect_dir / "monitor_set.npz").write_bytes(b"PK\x03\x04 truncated")
    for route in ("embeddings", "dynamics"):
        r = c.get(f"/api/runs/{STAMP}/{route}")
        assert r.status_code == 200 and not r.json()["available"]


def test_dynamics_unreadable_epoch_is_400(make_client):
    c = make_client()
    np.savez_compressed(c.inspect_dir / "epoch_020.npz", probs=np.zeros((M, NC), np.float16))   # no loss
    assert c.get(f"/api/runs/{STAMP}/dynamics").status_code == 400


def test_embeddings_epoch_and_errors(make_client):
    c = make_client()
    j = c.get(f"/api/runs/{STAMP}/embeddings?epoch=1").json()
    assert j["epoch"] == 1
    assert c.get(f"/api/runs/{STAMP}/embeddings?epoch=2").status_code == 400    # no embeddings there
    assert c.get(f"/api/runs/{STAMP}/embeddings?epoch=99").status_code == 400
    assert c.get(f"/api/runs/{STAMP}/embeddings?method=tsne").status_code == 422
    assert c.get("/api/runs/nope/embeddings").status_code == 404


def test_embeddings_umap_falls_back_to_pca_and_says_so(make_client, monkeypatch):
    monkeypatch.setattr(monitor_views, "has_umap", lambda: False)
    j = make_client().get(f"/api/runs/{STAMP}/embeddings?method=umap").json()
    assert j["method"] == "pca" and not j["umap_available"] and "UMAP" in j["note"]


def test_embeddings_umap_used_when_installed(make_client, monkeypatch):
    monkeypatch.setattr(monitor_views, "has_umap", lambda: True)
    seen = []
    monkeypatch.setattr(monitor_views, "project_2d",
                        lambda x, m: seen.append(m) or np.zeros((len(x), 2)))
    j = make_client().get(f"/api/runs/{STAMP}/embeddings?method=umap").json()
    assert seen == ["umap"] and j["method"] == "umap" and j["note"] is None


def test_embeddings_without_them_say_how_to_get_them(make_client):
    j = make_client(emb=()).get(f"/api/runs/{STAMP}/embeddings").json()
    assert not j["available"] and "monitor.embeddings" in j["reason"] and j["points"] == []


def test_embeddings_multilabel_groups(make_client):
    j = make_client(task="multilabel").get(f"/api/runs/{STAMP}/embeddings").json()
    assert j["available"] and j["task"] == "multilabel"
    assert {p["true_group"] for p in j["points"]} <= {"a", "b", "c", "multiple", "none"}


def test_embeddings_without_inspection(tmp_path):
    folder = tmp_path / "logs" / "local" / "toydata" / "single" / "vit_tiny_patch16_224"
    folder.mkdir(parents=True)
    (folder / f"train_{STAMP}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    (folder / f"events_{STAMP}.jsonl").write_text(
        "\n".join(json.dumps(e) for e in _events("multiclass")) + "\n", encoding="utf-8")
    c = TestClient(create_app(tmp_path, dist=tmp_path / "nodist"), base_url="http://127.0.0.1")
    j = c.get(f"/api/runs/{STAMP}/embeddings").json()
    assert not j["available"] and "inspection" in j["reason"]
    assert not c.get(f"/api/runs/{STAMP}/dynamics").json()["available"]


# ── Dynamics ───────────────────────────────────────────────────────────────────────────────

def _expected(d: Path, task="multiclass"):
    mon = load_monitor_set(d)
    probs = [load_epoch(d, e).probs.astype(np.float32) for e in EPOCHS]
    pt = np.stack([prob_of_true(p, mon.targets, task) for p in probs])
    ok = np.stack([sample_correct(p, mon.targets, task, 0.5) for p in probs])
    return mon, probs, cartography(pt, ok)


@pytest.mark.parametrize("task", ["multiclass", "multilabel"])
def test_dynamics_matches_cartography(make_client, task):
    c = make_client(task=task)
    j = c.get(f"/api/runs/{STAMP}/dynamics").json()
    mon, probs, carto = _expected(c.inspect_dir, task)
    assert j["available"] and j["epochs"] == list(EPOCHS) and j["task"] == task
    assert j["counts"] == {r: int((carto["region"] == r).sum()) for r in ("easy", "ambiguous", "hard")}
    assert sum(j["counts"].values()) == M == len(j["samples"])
    for s in j["samples"]:
        i = s["pos"]
        assert s["region"] == carto["region"][i]
        assert s["confidence"] == pytest.approx(carto["confidence"][i])
        assert s["variability"] == pytest.approx(carto["variability"][i])
        assert s["correctness"] == pytest.approx(carto["correctness"][i])
    assert j["variability_cut"] == pytest.approx(carto["thresholds"]["variability"])
    assert j["confidence_cut"] == 0.5 and j["threshold"] == 0.5 and j["has_thumbs"]


def test_dynamics_flips_between_consecutive_inspected_epochs(make_client):
    c = make_client()
    j = c.get(f"/api/runs/{STAMP}/dynamics").json()
    mon, probs, _ = _expected(c.inspect_dir)
    assert [f["epoch"] for f in j["flips"]] == list(EPOCHS[1:])
    for f, (pa, pb) in zip(j["flips"], zip(probs[:-1], probs[1:])):
        fl = flips(pa, pb, mon.targets, "multiclass", 0.5)
        assert (f["to_wrong"], f["to_right"]) == (len(fl["to_wrong"]), len(fl["to_right"]))
    assert sum(f["to_wrong"] + f["to_right"] for f in j["flips"]) > 0


def test_dynamics_needs_two_epochs_and_says_so(make_client):
    j = make_client(epochs=(2,), cam=()).get(f"/api/runs/{STAMP}/dynamics")
    assert j.status_code == 200
    body = j.json()
    assert not body["available"] and "two inspected epochs" in body["reason"]
    assert body["epochs"] == [2] and body["samples"] == []


def test_dynamics_spanish(make_client):
    j = make_client(epochs=(2,), cam=()).get(f"/api/runs/{STAMP}/dynamics",
                                             headers={"X-Paravit-Lang": "es"}).json()
    assert "dos épocas" in j["reason"]


# ── Grad-CAM evolution ─────────────────────────────────────────────────────────────────────

def test_cam_evolution_strip_and_classes(make_client):
    c = make_client()
    j = c.get(f"/api/runs/{STAMP}/cases/0/evolution").json()
    shown = [e["epoch"] for e in j["epochs"]]
    assert j["total"] == len(CAM_EPOCHS) and len(shown) == monitor_views.DEFAULT_STRIP
    assert shown[0] == CAM_EPOCHS[0] and shown[-1] == CAM_EPOCHS[-1] and shown == sorted(shown)
    assert set(shown) <= set(CAM_EPOCHS)
    assert [e["cam_class"] for e in j["epochs"]] == [e % NC for e in shown]
    mon = load_monitor_set(c.inspect_dir)
    assert j["pos"] == 0 and j["label"] == int(mon.targets[0].argmax()) and j["classes"] == ["a", "b", "c"]
    # the panel case 2 stores a class outside `classes`: reported as unknown, not as an error
    assert {e["cam_class"] for e in c.get(f"/api/runs/{STAMP}/cases/2/evolution").json()["epochs"]} == {None}
    # every listed epoch really has a map
    for e in shown:
        assert c.get(f"/api/runs/{STAMP}/cases/0/image?layer=cam&epoch={e}").status_code == 200


def test_cam_evolution_max_epochs_and_errors(make_client):
    c = make_client()
    assert len(c.get(f"/api/runs/{STAMP}/cases/1/evolution?max_epochs=3").json()["epochs"]) == 3
    assert c.get(f"/api/runs/{STAMP}/cases/1/evolution?max_epochs=1").status_code == 422
    assert c.get(f"/api/runs/{STAMP}/cases/{P}/evolution").status_code == 404
    assert c.get(f"/api/runs/{STAMP}/cases/-1/evolution").status_code == 404
    assert c.get("/api/runs/nope/cases/0/evolution").status_code == 404


def test_cam_evolution_only_for_single_label(make_client):
    assert make_client(task="multilabel").get(f"/api/runs/{STAMP}/cases/0/evolution").status_code == 404


def test_cam_evolution_without_panel(make_client):
    assert make_client(panel=False).get(f"/api/runs/{STAMP}/cases/0/evolution").status_code == 404


# ── The real PANDA run ─────────────────────────────────────────────────────────────────────

REAL = "29112026_223539"
_REAL_DIR = Path("logs/verode/panda/single/vit_base_patch16_224.augreg2_in21k_ft_in1k")


def _real_root() -> Path | None:
    for base in (ROOT, *ROOT.parents):
        if (base / _REAL_DIR / f"inspect_{REAL}" / "monitor_set.npz").is_file():
            return base
    return None


@pytest.fixture(scope="module")
def real():
    root = _real_root()
    if root is None:
        pytest.skip("the PANDA run 29112026_223539 (with its inspect_*) is not on disk")
    return TestClient(create_app(root, dist=root / "nodist"), base_url="http://127.0.0.1"), \
        root / _REAL_DIR / f"inspect_{REAL}"


def test_real_run_dynamics_matches_cartography(real):
    client, d = real
    j = client.get(f"/api/runs/{REAL}/dynamics").json()
    assert j["available"]
    mon = load_monitor_set(d)
    probs = [load_epoch(d, e).probs for e in j["epochs"]]
    thr = load_epoch(d, j["epochs"][-1]).threshold or 0.5
    pt = np.stack([prob_of_true(p, mon.targets, mon.task) for p in probs])
    ok = np.stack([sample_correct(p, mon.targets, mon.task, thr) for p in probs])
    carto = cartography(pt, ok)
    assert j["counts"] == {r: int((carto["region"] == r).sum()) for r in ("easy", "ambiguous", "hard")}
    assert len(j["flips"]) == len(j["epochs"]) - 1


def test_real_run_embeddings_and_evolution(real):
    client, d = real
    j = client.get(f"/api/runs/{REAL}/embeddings").json()
    if not j["available"]:
        pytest.skip("this run stored no embeddings")
    data = load_epoch(d, j["epoch"])
    xy = project_2d(data.embeddings, "pca")
    assert len(j["points"]) == len(xy)
    assert j["points"][0]["x"] == pytest.approx(xy[0, 0])
    ev = client.get(f"/api/runs/{REAL}/cases/0/evolution").json()
    assert ev["epochs"] and ev["total"] >= len(ev["epochs"])
