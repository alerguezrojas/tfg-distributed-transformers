"""API de la pestaña Errors (src/api/errors.py): runs sintéticos con ``inspect_<sello>/`` pequeños
(multiclase ordinal, binario y multietiqueta) y ``test_preds_<sello>.npz``. Cada cifra se compara
con un cálculo independiente en NumPy, no con la propia función que la sirve."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from src.analysis.io import save_predictions  # noqa: E402
from src.api.app import create_app  # noqa: E402

STAMP = "03122026_100000"
M = 12                       # monitored samples
C = 3
TRUE = np.arange(M) % C      # 0 1 2 0 1 2 ...


def _probs(wrong: dict[int, int]) -> np.ndarray:
    """One-hot-ish probabilities of the true class, with ``wrong[i]`` predicted for sample i."""
    p = np.full((M, C), 0.1, np.float32)
    for i in range(M):
        p[i, wrong.get(i, TRUE[i])] = 0.8
    return p


# Epoch 1: sample 1 is wrong. Epoch 2: samples 0 (0 as 1), 4 (1 as 2) and 8 (2 as 0) are wrong.
P1, P2 = _probs({1: 0}), _probs({0: 1, 4: 2, 8: 0})
LOSS2 = np.array([5.0, 0.1, 0.1, 0.1, 4.0, 0.1, 0.1, 0.1, 3.0, 0.1, 0.1, 0.1], np.float32)


def _events(task: str, ordinal: bool, classes: list[str]):
    def ev(t, **f):
        return {"v": 1, "type": t, "time": 1_800_000_000.0, **f}
    out = [ev("run_start", run_id=STAMP, dataset="toydata", task=task, ordinal=ordinal,
              classes=classes, model="vit_tiny_patch16_224", mode="single", world_size=1,
              select_metric="f1", epochs=2, config={"training": {"epochs": 2}})]
    for ep, f1 in ((1, 0.4), (2, 0.6)):
        out += [ev("epoch_start", epoch=ep, epochs=2),
                ev("epoch_end", epoch=ep, epochs=2, epoch_time_s=1.0, train={"loss": 1.0},
                   val={"loss": 1.0, "f1": f1}, best=f1, is_best=True)]
    return out + [ev("run_end", status="completed", total_time_s=2.0)]


def _multilabel_probs(seed: int, n: int, c: int):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, c)) < 0.3).astype(np.uint8)
    p = np.clip(0.25 + 0.5 * y + rng.normal(0, 0.2, (n, c)), 0.01, 0.99).astype(np.float32)
    return p, y


def make_run(root: Path, *, task="multiclass", ordinal=True, groups=True, test=True, monitor=True,
             thumbs=True, cam=True) -> Path:
    folder = root / "logs" / "local" / "toydata" / "single" / "vit_tiny_patch16_224"
    folder.mkdir(parents=True)
    names = ["a", "b", "c"] if task != "binary" else ["malignant"]
    if task == "multilabel":
        names = ["a", "b", "c", "d"]
    (folder / f"train_{STAMP}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    (folder / f"events_{STAMP}.jsonl").write_text(
        "\n".join(json.dumps(e) for e in _events(task, ordinal, names)) + "\n", encoding="utf-8")
    (folder / f"epoch_metrics_{STAMP}.csv").write_text(
        "epoch,train_loss,val_loss,val_f1,epoch_time_s\n1,1.0,1.0,0.4,1.0\n2,0.9,0.9,0.6,1.0\n",
        encoding="utf-8")
    rng = np.random.default_rng(1)
    if monitor:
        d = folder / f"inspect_{STAMP}"
        d.mkdir()
        if task == "multiclass":
            targets = np.eye(C, dtype=np.uint8)[TRUE]
            probs = {1: P1, 2: P2}
            n_full = 30
            val_t = np.eye(C, dtype=np.uint8)[np.arange(n_full) % C]
            val_p = {e: _probs_full(n_full, wr) for e, wr in ((1, {1: 0}), (2, {0: 1, 4: 2, 8: 0, 9: 1}))}
        else:
            c = len(names)
            targets = (np.random.default_rng(3).random((M, c)) < 0.4).astype(np.uint8)
            probs = {e: _multilabel_probs(e, M, c)[0] for e in (1, 2)}
            val_p, val_t = {}, None
            for e in (1, 2):
                vp, vt = _multilabel_probs(10 + e, 40, c)
                val_p[e], val_t = vp, vt
        arrays = dict(indices=np.arange(M) * 2, targets=targets, classes=np.array(names),
                      task=np.array(task), panel=np.array([0, 3]))
        if thumbs:
            arrays["thumbs"] = rng.integers(0, 255, (M, 64, 64, 3), dtype=np.uint8)
        np.savez_compressed(d / "monitor_set.npz", **arrays)
        for ep in (1, 2):
            body = {"probs": probs[ep].astype(np.float16),
                    "loss": LOSS2 if ep == 2 else np.full(M, 0.5, np.float32),
                    "val_probs": val_p[ep].astype(np.float16), "val_targets": val_t}
            if task != "multiclass":
                body["threshold"] = np.float32(0.4)
            if cam:
                body.update(cam=rng.integers(0, 255, (2, 8, 8), dtype=np.uint8),
                            cam_class=np.zeros(2, np.int64))
            np.savez_compressed(d / f"epoch_{ep:03d}.npz", **body)
        if groups:
            np.savez_compressed(d / "groups.npz", centre=np.array(["x", "y"] * (M // 2)))
    if test:
        n = 40
        if task == "multiclass":
            t = np.arange(n) % C
            y = np.eye(C, dtype=np.uint8)[t]
            p = np.full((n, C), 0.1, np.float32)
            wrong = {0: 1, 5: 0, 7: 0}
            for i in range(n):
                p[i, wrong.get(i, t[i])] = 0.8
        else:
            p, y = _multilabel_probs(7, n, len(names))
        save_predictions(folder / f"test_preds_{STAMP}.npz", p, y, 0.35, names, task, ordinal,
                         {"centre": np.array(["x", "y"] * (n // 2))} if groups else None,
                         threshold_source="checkpoint")
    return folder


def _probs_full(n: int, wrong: dict[int, int]) -> np.ndarray:
    t = np.arange(n) % C
    p = np.full((n, C), 0.1, np.float32)
    for i in range(n):
        p[i, wrong.get(i, t[i])] = 0.8
    return p


@pytest.fixture
def make_client(tmp_path):
    def make(**kw):
        make_run(tmp_path, **kw)
        return TestClient(create_app(tmp_path, dist=tmp_path / "nodist"),
                          base_url="http://127.0.0.1")
    return make


def url(tail: str = "", **q) -> str:
    qs = "&".join(f"{k}={v}" for k, v in q.items())
    return f"/api/runs/{STAMP}/errors{tail}" + (f"?{qs}" if qs else "")


def auc_rank(s: np.ndarray, y: np.ndarray) -> float:
    """AUC as the share of (positive, negative) pairs ranked right (ties count one half)."""
    pos, neg = s[y > 0], s[y == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


# ── Overview ───────────────────────────────────────────────────────────────────────────────

def test_overview_default_is_the_best_epoch_of_the_validation(make_client):
    j = make_client().get(url()).json()
    assert j["available"] and j["source"] == "val" and j["epochs"] == [1, 2] and j["epoch"] == 2
    assert j["best_epoch"] == 2 and j["task"] == "multiclass" and j["ordinal"] is True
    assert j["classes"] == ["a", "b", "c"] and j["n_monitored"] == M and j["n_full"] == 30
    assert [s["available"] for s in j["sources"]] == [True, True]
    assert j["threshold"] is None                       # multiclass: the argmax, no threshold
    views = {v["key"]: v["available"] for v in j["views"]}
    assert all(views.values()) and len(views) == 8 and j["groups"] == ["centre"] and j["has_thumbs"]


def test_overview_epoch_and_test_source(make_client):
    c = make_client()
    assert c.get(url(epoch=1)).json()["epoch"] == 1
    t = c.get(url(source="test")).json()
    assert t["source"] == "test" and t["epoch"] is None and t["epochs"] == [] and t["n_test"] == 40
    views = {v["key"]: v["available"] for v in t["views"]}
    assert views["curves"] and views["subgroups"] and not views["samples"]
    assert "recorded by `eval`" in t["threshold_note"] if t["threshold"] else True


def test_overview_without_monitor_falls_back_to_test(make_client):
    j = make_client(monitor=False).get(url()).json()
    assert j["source"] == "test" and j["sources"][0]["available"] is False


def test_overview_without_any_data(make_client):
    j = make_client(monitor=False, test=False).get(url()).json()
    assert j["available"] is False and "--monitor" in j["reason"]


def test_overview_bad_epoch_and_unknown_run(make_client):
    c = make_client()
    r = c.get(url(epoch=9))
    assert r.status_code == 400 and "Epoch 9" in r.json()["detail"]
    assert c.get("/api/runs/nope/errors").status_code == 404
    assert c.get(url(source="x")).status_code == 422


def test_views_without_groups_say_what_they_need(make_client):
    j = make_client(groups=False).get(url()).json()
    sub = next(v for v in j["views"] if v["key"] == "subgroups")
    assert not sub["available"] and "groups.npz" in sub["needs"]


# ── Confusion ──────────────────────────────────────────────────────────────────────────────

def test_confusion_counts_match_the_arrays(make_client):
    j = make_client().get(url("/confusion", epoch=2)).json()
    assert j["kind"] == "single" and j["data"] == "subset" and j["n"] == M and j["clickable"]
    expected = np.zeros((C, C), int)
    np.add.at(expected, (TRUE, P2.argmax(axis=1)), 1)
    assert np.array(j["matrix"]).tolist() == expected.tolist()
    row = {c["name"]: c for c in j["per_class"]}
    assert row["a"]["tp"] == 3 and row["a"]["fn"] == 1 and row["a"]["fp"] == 1     # sample 8 is a "a"
    assert "adjacent" in j["reading"] or "most frequent" in j["reading"]
    assert j["reading_detail"] is None or "within one grade" in j["reading_detail"]


def test_confusion_on_the_full_validation_and_on_test(make_client):
    c = make_client()
    full = c.get(url("/confusion", epoch=2, data="full")).json()
    assert full["data"] == "full" and full["n"] == 30 and not full["clickable"]
    assert np.array(full["matrix"]).sum() == 30
    test = c.get(url("/confusion", source="test")).json()
    assert test["data"] == "test" and test["n"] == 40 and not test["clickable"]
    assert np.array(test["matrix"])[0].tolist() == [13, 1, 0]       # 14 samples of "a", sample 0 is read as "b"


def test_confusion_binary_is_a_two_by_two_table(make_client):
    j = make_client(task="binary", ordinal=False, groups=False).get(url("/confusion", epoch=2)).json()
    assert j["kind"] == "binary" and j["classes"] == ["Not malignant", "malignant"]
    m = np.array(j["matrix"])
    assert m.shape == (2, 2) and m.sum() == M and 0.0 < j["threshold"] < 1.0
    pc = j["per_class"][0]
    assert m.tolist() == [[pc["tn"], pc["fp"]], [pc["fn"], pc["tp"]]]


def test_confusion_multilabel_lists_the_pairs_by_lift(make_client):
    j = make_client(task="multilabel", ordinal=False, groups=False).get(url("/confusion", epoch=2)).json()
    assert j["kind"] == "multilabel" and j["reading"] is None
    assert len(j["classes"]) == 4 and np.array(j["matrix"]).shape == (4, 4)
    lifts = [t["lift"] for t in j["top_confusions"]]
    assert lifts == sorted(lifts, reverse=True)
    assert all(t["true"] != t["pred"] for t in j["top_confusions"])


def test_views_without_data_answer_available_false(make_client):
    c = make_client(monitor=False, test=False)
    j = c.get(url("/confusion")).json()
    assert j["available"] is False and "inspection data" in j["reason"] and j["matrix"] == []
    t = c.get(url("/curves", source="test")).json()
    assert t["available"] is False and "test predictions" in t["reason"]


# ── Samples ────────────────────────────────────────────────────────────────────────────────

def test_samples_of_a_cell_are_the_ones_of_the_matrix(make_client):
    c = make_client()
    j = c.get(url("/samples", epoch=2, true=0, pred=1)).json()
    assert j["total"] == 1 and [r["pos"] for r in j["rows"]] == [0]
    row = j["rows"][0]
    assert (row["true"], row["pred"], row["correct"]) == ("a", "b", False)
    assert row["top"][0]["name"] == "b" and row["top"][0]["prob"] == pytest.approx(0.8, abs=1e-3)
    assert c.get(url("/samples", epoch=2, true=2, pred=2)).json()["total"] == 3     # not sample 8


def test_worst_errors_are_the_highest_loss_first(make_client):
    j = make_client().get(url("/samples", epoch=2, sort="loss_desc", limit=3)).json()
    assert [r["pos"] for r in j["rows"]] == [0, 4, 8]
    assert [r["loss"] for r in j["rows"]] == pytest.approx([5.0, 4.0, 3.0])
    assert j["n_right"] == M - 3 and j["n_samples"] == M


def test_samples_filters_and_paging(make_client):
    c = make_client()
    wrong = c.get(url("/samples", epoch=2, outcome="wrong")).json()
    assert sorted(r["pos"] for r in wrong["rows"]) == [0, 4, 8]
    right = c.get(url("/samples", epoch=2, outcome="correct", limit=5, offset=5)).json()
    assert right["total"] == M - 3 and len(right["rows"]) == 4
    flips = c.get(url("/samples", epoch=2, flip="to_wrong")).json()
    assert flips["previous_epoch"] == 1 and sorted(r["pos"] for r in flips["rows"]) == [0, 4, 8]
    assert [r["pos"] for r in c.get(url("/samples", epoch=2, flip="to_right")).json()["rows"]] == [1]
    fn = c.get(url("/samples", epoch=2, cls=0, kind="fn")).json()                 # "a" missed once
    assert [r["pos"] for r in fn["rows"]] == [0]
    fp = c.get(url("/samples", epoch=2, cls=0, kind="fp")).json()
    assert [r["pos"] for r in fp["rows"]] == [8]
    assert c.get(url("/samples", limit=500)).status_code == 422
    assert c.get(url("/samples", true=9)).status_code == 400


def test_binary_cell_filter_uses_the_two_by_two_labels(make_client):
    c = make_client(task="binary", ordinal=False, groups=False)
    m = np.array(c.get(url("/confusion", epoch=2)).json()["matrix"])
    for i in (0, 1):
        for j in (0, 1):
            assert c.get(url("/samples", epoch=2, true=i, pred=j)).json()["total"] == m[i, j]


def test_samples_need_the_monitor(make_client):
    c = make_client(monitor=False)            # only test predictions, which keep no images
    j = c.get(url("/samples")).json()
    assert j["available"] is False and "inspection data" in j["reason"]
    assert c.get(url("/samples/0/image")).status_code == 404


def test_sample_detail_has_the_trajectory_and_the_truth(make_client):
    j = make_client().get(url("/samples/0", epoch=2)).json()
    assert j["row"]["pos"] == 0 and j["epochs"] == [1, 2] and j["has_cam"] and j["cam_class"] == "a"
    lines = {l["name"]: l for l in j["lines"]}
    assert lines["a"]["is_true"] and not lines["b"]["is_true"] and len(lines["a"]["probs"]) == 2
    assert lines["a"]["probs"][0] == pytest.approx(0.8, abs=1e-3)       # right at epoch 1
    assert lines["a"]["probs"][1] == pytest.approx(0.1, abs=1e-3)       # wrong at epoch 2


def test_sample_detail_out_of_range_is_404(make_client):
    assert make_client().get(url("/samples/99", epoch=2)).status_code == 404


def test_sample_images(make_client):
    c = make_client()
    img = c.get(url("/samples/5/image", size=128))
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(img.content)).size == (128, 128)
    cam = c.get(url("/samples/3/image", layer="cam", epoch=2))
    assert cam.status_code == 200 and cam.content != c.get(url("/samples/3/image", size=192)).content
    for tail, code in (("/samples/5/image?layer=cam", 404),       # not in the Grad-CAM panel
                       ("/samples/99/image", 404), ("/samples/-1/image", 404),
                       ("/samples/0/image?layer=x", 422), ("/samples/0/image?size=9999", 422),
                       ("/samples/0/image?epoch=9", 400)):
        assert c.get(f"/api/runs/{STAMP}/errors{tail}").status_code == code, tail


def test_images_without_thumbnails_are_404(make_client):
    c = make_client(thumbs=False)
    assert c.get(url("/samples/0/image")).status_code == 404
    j = c.get(url("/samples", epoch=2)).json()
    assert j["has_thumbs"] is False and len(j["rows"]) > 0


# ── Per class ──────────────────────────────────────────────────────────────────────────────

def test_per_class_matches_a_hand_count(make_client):
    c = make_client()
    j = c.get(url("/per-class", epoch=2, data="subset")).json()
    pred = P2.argmax(axis=1)
    for k, row in enumerate(j["classes"]):
        tp = int(((pred == k) & (TRUE == k)).sum())
        fp = int(((pred == k) & (TRUE != k)).sum())
        fn = int(((pred != k) & (TRUE == k)).sum())
        assert row["support"] == int((TRUE == k).sum())
        assert row["precision"] == pytest.approx(tp / (tp + fp), abs=1e-6)
        assert row["recall"] == pytest.approx(tp / (tp + fn), abs=1e-6)
        assert row["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn), abs=1e-6)
    assert j["trend_epochs"] == [1, 2] and len(j["trend"]) == C
    assert j["data"] == "subset" and j["threshold"] is None


def test_per_class_default_is_the_full_validation_and_threshold_is_a_parameter(make_client):
    c = make_client(task="multilabel", ordinal=False, groups=False)
    low = c.get(url("/per-class", epoch=2, threshold=0.1)).json()
    high = c.get(url("/per-class", epoch=2, threshold=0.9)).json()
    assert low["data"] == "full" and low["n"] == 40 and low["threshold"] == 0.1
    assert sum(r["recall"] for r in low["classes"]) > sum(r["recall"] for r in high["classes"])
    default = c.get(url("/per-class", epoch=2)).json()
    assert default["threshold"] == pytest.approx(0.4)             # the epoch's recorded threshold


# ── ROC and PR ─────────────────────────────────────────────────────────────────────────────

def test_curves_scores_match_the_rank_sum(make_client):
    c = make_client()
    j = c.get(url("/curves", epoch=2, data="subset")).json()
    scores = [auc_rank(P2[:, k], (TRUE == k).astype(int)) for k in range(C)]
    assert [cl["roc"]["score"] for cl in j["classes"]] == pytest.approx(scores)
    assert j["macro_auc"] == pytest.approx(np.mean(scores))
    assert [r["auc"] for r in j["table"]] == pytest.approx(scores)
    roc = j["classes"][0]["roc"]
    assert roc["x"][0] == 0.0 and roc["y"][-1] == 1.0 and j["sweep"] is None
    assert j["evolution"]["epochs"] == [1, 2] and set(j["evolution"]["series"]) == {"Macro AUC", "Macro AP"}


def test_curves_sweep_and_intervals_for_a_threshold_task(make_client):
    c = make_client(task="multilabel", ordinal=False, groups=False)
    j = c.get(url("/curves", epoch=2, threshold=0.3, n_boot=200)).json()
    assert j["sweep"]["thresholds"][0] == 0.05 and len(j["sweep"]["f1"]) == 19
    assert j["threshold"] == 0.3 and j["intervals"]["n_boot"] == 200 and "bootstrap" in j["intervals"]["note"]
    est = j["intervals"]["metrics"]["auc"]
    assert est["lo"] <= est["estimate"] <= est["hi"] and est["estimate"] == pytest.approx(j["macro_auc"])
    assert all(r["ci"] is None for r in j["table"])
    both = c.get(url("/curves", epoch=2, threshold=0.3, n_boot=200, per_class_ci="true")).json()
    assert all(r["ci"] and set(r["ci"]) >= {"auc", "ap"} for r in both["table"])
    assert c.get(url("/curves", n_boot=7)).status_code == 400
    assert c.get(url("/curves", threshold=1.5)).status_code == 422


def test_curves_on_test_have_no_evolution(make_client):
    j = make_client().get(url("/curves", source="test")).json()
    assert j["data"] == "test" and j["evolution"] is None and j["n"] == 40


# ── Calibration ────────────────────────────────────────────────────────────────────────────

def test_calibration_ece_matches_a_hand_computation(make_client):
    j = make_client().get(url("/calibration", epoch=2, data="subset", bins=10)).json()
    stored = P2.astype(np.float16).astype(np.float64)        # the file keeps float16
    conf = stored.max(axis=1)
    right = (stored.argmax(axis=1) == TRUE).astype(float)
    idx = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs(right[idx == b].mean() - conf[idx == b].mean()) * (idx == b).sum() / M
              for b in range(10) if (idx == b).any())
    assert j["ece"] == pytest.approx(ece, abs=1e-4)
    assert sum(b["count"] for b in j["bins"]) == M and j["n_bins"] == 10
    assert j["brier"] == pytest.approx(float(((stored - np.eye(C)[TRUE]) ** 2).sum(axis=1).mean()), abs=1e-4)
    assert j["level"] in ("over", "under", "ok", "none") and j["basis"].startswith("Top label")
    assert [c["name"] for c in j["classes"]] == ["a", "b", "c"]
    assert j["evolution"]["epochs"] == [1, 2] and "ECE" in j["evolution"]["series"]


def test_calibration_bins_are_validated(make_client):
    assert make_client().get(url("/calibration", bins=3)).status_code == 422


# ── Operating point ────────────────────────────────────────────────────────────────────────

def test_operating_point_counts_match_the_arrays(make_client):
    c = make_client(task="multilabel", ordinal=False, groups=False)
    j = c.get(url("/operating-point", epoch=2, data="subset", cls=1, threshold=0.5, n_boot=0)).json()
    p = np.asarray(np.load(_inspect(c) / "epoch_002.npz")["probs"], np.float32)
    y = np.load(_inspect(c) / "monitor_set.npz")["targets"][:, 1] > 0
    pred = p[:, 1] > 0.5
    assert j["counts"] == {"tp": int((pred & y).sum()), "fp": int((pred & ~y).sum()),
                           "fn": int((~pred & y).sum()), "tn": int((~pred & ~y).sum())}
    assert j["metrics"]["sensitivity"]["estimate"] == pytest.approx((pred & y).sum() / y.sum())
    assert j["metrics"]["sensitivity"]["lo"] is None and j["interval_note"] is None
    assert j["auc"] == pytest.approx(auc_rank(p[:, 1], y.astype(int)))
    assert j["criteria"] == ["fixed", "validation", "sensitivity", "youden"]


def _inspect(client) -> Path:
    root = client.app.state.store.root
    return next(root.rglob(f"inspect_{STAMP}"))


def test_operating_point_criteria(make_client):
    c = make_client(task="multilabel", ordinal=False, groups=False)
    val = c.get(url("/operating-point", epoch=2, criterion="validation", n_boot=0)).json()
    assert val["threshold"] == pytest.approx(0.4) and "recorded by the run" in val["threshold_note"]
    sens = c.get(url("/operating-point", epoch=2, criterion="sensitivity", target=0.8, n_boot=0)).json()
    assert sens["metrics"]["sensitivity"]["estimate"] >= 0.8
    yd = c.get(url("/operating-point", epoch=2, criterion="youden", n_boot=0)).json()
    assert yd["available"] and yd["threshold"] is not None
    assert c.get(url("/operating-point", criterion="nope")).status_code == 422
    assert c.get(url("/operating-point", cls=9)).status_code == 400


def test_operating_point_multiclass_has_no_recorded_threshold_and_ordinal_cutoffs(make_client):
    c = make_client()
    j = c.get(url("/operating-point", epoch=2, data="subset", cls=1, n_boot=200)).json()
    assert "validation" not in j["criteria"] and j["n_boot"] == 200
    assert [x["label"] for x in j["cutoffs"]] == [">= b", ">= c"]
    s = j["metrics"]["sensitivity"]
    assert s["lo"] <= s["estimate"] <= s["hi"]
    assert c.get(url("/operating-point", epoch=2, criterion="validation")).status_code == 400


def test_operating_point_prevalence_changes_predictive_values_only(make_client):
    c = make_client(task="multilabel", ordinal=False, groups=False)
    base = c.get(url("/operating-point", epoch=2, cls=0, threshold=0.5, n_boot=0)).json()
    other = c.get(url("/operating-point", epoch=2, cls=0, threshold=0.5, n_boot=0, prevalence=0.01)).json()
    assert other["prevalence_used"] == 0.01 and other["prevalence_observed"] == base["prevalence_observed"]
    assert other["metrics"]["sensitivity"] == base["metrics"]["sensitivity"]
    assert other["metrics"]["ppv"]["estimate"] < base["metrics"]["ppv"]["estimate"]


# ── Subgroups ──────────────────────────────────────────────────────────────────────────────

def test_subgroups_are_computed_on_the_group_labels(make_client):
    j = make_client().get(url("/subgroups", epoch=2, n_boot=0, min_size=2)).json()
    assert j["variables"] == ["centre"] and j["variable"] == "centre" and j["data"] == "subset"
    assert [g["group"] for g in j["groups"]] == ["x", "y"] and [g["n"] for g in j["groups"]] == [6, 6]
    assert j["overall"]["group"] == "All samples" and j["overall"]["n"] == M
    # specificity of the x group by hand (argmax decision, macro of one-vs-rest)
    rows = np.arange(M) % 2 == 0
    pred, true = P2.argmax(axis=1)[rows], TRUE[rows]
    spec = np.mean([((pred != k) & (true != k)).sum() / (true != k).sum() for k in range(C)])
    assert j["groups"][0]["metrics"]["specificity"] == pytest.approx(spec, abs=1e-6)
    assert j["groups"][0]["ci"] is None and j["interval_note"] is None
    assert {g["metric"] for g in j["gaps"]} == {"AUC", "F1", "Sensitivity", "Specificity", "ECE"}
    # the gap names its two groups and is the difference of their values
    spec_gap = next(g for g in j["gaps"] if g["metric"] == "Specificity")
    values = {g["group"]: g["metrics"]["specificity"] for g in j["groups"]}
    assert {spec_gap["high_group"], spec_gap["low_group"]} == {"x", "y"}
    assert spec_gap["high"] == pytest.approx(values[spec_gap["high_group"]], abs=1e-6)
    assert spec_gap["gap"] == pytest.approx(spec_gap["high"] - spec_gap["low"], abs=1e-6)


def test_subgroups_small_groups_and_intervals(make_client):
    c = make_client()
    j = c.get(url("/subgroups", epoch=2, n_boot=200, min_size=20)).json()
    assert all(g["small"] and g["ci"] is None for g in j["groups"])
    assert all(g["gap"] is None for g in j["gaps"])
    k = c.get(url("/subgroups", epoch=2, n_boot=200, min_size=2)).json()
    lo, hi = k["groups"][0]["ci"]["f1"]
    assert lo <= k["groups"][0]["metrics"]["f1"] <= hi and "bootstrap" in k["interval_note"]


def test_subgroups_on_test_use_the_groups_of_the_file(make_client):
    j = make_client().get(url("/subgroups", source="test", n_boot=0, min_size=5)).json()
    assert j["data"] == "test" and [g["n"] for g in j["groups"]] == [20, 20]


def test_subgroups_errors(make_client):
    c = make_client()
    assert c.get(url("/subgroups", variable="nope")).status_code == 400
    assert c.get(url("/subgroups", n_boot=5)).status_code == 400


def test_subgroups_without_groups_say_what_they_need(make_client):
    j = make_client(groups=False).get(url("/subgroups")).json()
    assert j["available"] is False and "groups.npz" in j["reason"]


# ── Behaviour of the whole API ─────────────────────────────────────────────────────────────

def test_threshold_text_for_a_test_set_tuned_on_itself(tmp_path):
    folder = make_run(tmp_path, task="multilabel", ordinal=False, groups=False)
    p, y = _multilabel_probs(7, 40, 4)
    save_predictions(folder / f"test_preds_{STAMP}.npz", p, y, 0.35, ["a", "b", "c", "d"],
                     "multilabel", False, None, threshold_source="test")
    c = TestClient(create_app(tmp_path, dist=tmp_path / "nodist"), base_url="http://127.0.0.1")
    j = c.get(url(source="test")).json()
    assert "optimistic" in j["threshold_warning"] and "tuned on the test set itself" in j["threshold_note"]


def test_a_run_that_grows_is_not_served_frozen(tmp_path):
    folder = make_run(tmp_path)
    c = TestClient(create_app(tmp_path, dist=tmp_path / "nodist"), base_url="http://127.0.0.1")
    assert c.get(url()).json()["epochs"] == [1, 2]
    d = folder / f"inspect_{STAMP}"
    np.savez_compressed(d / "epoch_003.npz", probs=P2.astype(np.float16), loss=LOSS2)
    assert c.get(url()).json()["epochs"] == [1, 2, 3]


def test_responses_have_no_nan(make_client):
    c = make_client(task="multilabel", ordinal=False, groups=False)
    for tail in ("/confusion", "/per-class", "/curves", "/calibration", "/operating-point"):
        text = c.get(url(tail, epoch=2)).text
        assert "NaN" not in text and "Infinity" not in text, tail


# ── Runs with only the CSVs of --layers confusion (no monitor) ─────────────────────────────

def _write_csvs(folder: Path) -> None:
    rows = ["epoch,true_class,pred_class,value"]
    shares = {1: [[0.8, 0.2, 0.0], [0.1, 0.9, 0.0], [0.0, 0.5, 0.5]],
              2: [[0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.25, 0.75]]}
    names = ["a", "b", "c"]
    for ep, m in shares.items():
        for i, t in enumerate(names):
            rows += [f"{ep},{t},{p},{m[i][j]}" for j, p in enumerate(names)]
    (folder / f"confusion_matrix_{STAMP}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pc = ["epoch,class_name,class_idx,f1,precision,recall"]
    for ep, f1 in ((1, (0.7, 0.8, 0.6)), (2, (0.9, 0.85, 0.8))):
        pc += [f"{ep},{n},{k},{f1[k]},{f1[k]},{f1[k]}" for k, n in enumerate(names)]
    (folder / f"perclass_metrics_{STAMP}.csv").write_text("\n".join(pc) + "\n", encoding="utf-8")


@pytest.fixture
def csv_client(tmp_path):
    _write_csvs(make_run(tmp_path, monitor=False, test=False))
    return TestClient(create_app(tmp_path, dist=tmp_path / "nodist"), base_url="http://127.0.0.1")


def test_a_run_with_only_the_csvs_shows_confusion_and_per_class(csv_client):
    ov = csv_client.get(url()).json()
    assert ov["origin"] == "csv" and ov["source"] == "val" and ov["epochs"] == [1, 2]
    ready = {v["key"]: v["available"] for v in ov["views"]}
    assert ready["confusion"] and ready["per-class"]
    assert not any(ready[k] for k in ("curves", "calibration", "samples"))


def test_the_csv_confusion_keeps_the_shares_of_the_chosen_epoch(csv_client):
    j = csv_client.get(url("/confusion", epoch=1)).json()
    assert j["origin"] == "csv" and j["epoch"] == 1 and not j["clickable"]
    assert j["matrix"][2] == [0.0, 0.5, 0.5]
    assert "CSV" in j["origin_note"]


def test_the_csv_per_class_scores_are_the_file_values(csv_client):
    j = csv_client.get(url("/per-class", epoch=2)).json()
    assert [c["f1"] for c in j["classes"]] == [0.9, 0.85, 0.8]
    assert all(c["support"] is None for c in j["classes"])
    assert j["trend_epochs"] == [1, 2] and j["threshold_note"]


def test_the_csv_is_never_used_for_the_test_source(csv_client):
    j = csv_client.get(url("/confusion", source="test")).json()
    assert j["available"] is False


def test_a_run_completed_from_its_weights_keeps_the_epochs_of_the_csvs(tmp_path):
    folder = make_run(tmp_path, test=False)
    _write_csvs(folder)
    inspected = folder / f"inspect_{STAMP}"
    (inspected / "epoch_001.npz").unlink()          # the weights are those of epoch 2
    client = TestClient(create_app(tmp_path, dist=tmp_path / "nodist"), base_url="http://127.0.0.1")
    assert client.get(url()).json()["epochs"] == [2]
    assert client.get(url("/confusion", epoch=1)).status_code == 400
    (inspected / "after.json").write_text('{"epoch": 2, "added": ["all"]}', encoding="utf-8")
    ov = client.get(url()).json()
    assert (ov["epochs"], ov["epoch"], ov["origin"]) == ([1, 2], 2, "monitor") and all(v["available"] for v in ov["views"])
    before = client.get(url(epoch=1), headers={"X-Paravit-Lang": "es"}).json()
    assert (before["epochs"], before["epoch"], before["best_epoch"], before["origin"]) == ([1, 2], 1, 2, "csv")
    views = {v["key"]: v for v in before["views"]}
    assert views["confusion"]["available"] and views["per-class"]["available"]
    assert not views["samples"]["available"] and views["samples"]["needs"] == "Solo la época 2 tiene las predicciones de cada imagen."
    assert client.get(url("/confusion", epoch=1)).json()["matrix"][2] == [0.0, 0.5, 0.5]
    assert client.get(url("/per-class", epoch=1)).json()["origin"] == "csv"
    assert ov["sources"][0]["detail"].startswith("The predictions read from its weights")
    now = client.get(url("/per-class")).json()          # one epoch has predictions: how they moved is in the CSV
    assert (now["origin"], now["epoch"], now["trend_origin"], now["trend_epochs"]) == ("monitor", 2, "csv", [1, 2])
    assert [c["f1"] for c in now["trend"]] == [[0.7, 0.9], [0.8, 0.85], [0.6, 0.8]]
    assert client.get(url("/confusion", epoch=2)).json()["origin"] == "monitor"
    assert client.get(url("/confusion", epoch=9)).status_code == 400
