"""``GET /api/runs/{id}/cloud``: the monitored images as a cloud, epoch by epoch."""
import base64

import numpy as np
import pytest

from src.analysis.io import load_epoch
from src.api import classify, classify_routes
from tests.unit.test_api_monitor_views import D, M, NC, STAMP, make_client  # noqa: F401

URL = f"/api/runs/{STAMP}/cloud"


def _values(blob):
    return np.frombuffer(base64.b64decode(blob["data"]), "<f4").reshape(blob["shape"])


def test_every_epoch_with_embeddings_on_the_same_axes(make_client):  # noqa: F811
    c = make_client(emb=(1, 3, 5))
    j = c.get(URL).json()
    assert j["available"] and [e["epoch"] for e in j["epochs"]] == [1, 3, 5]
    assert j["groups"] == ["a", "b", "c", "multiple", "none"] and j["k"] == 10
    assert j["pos"] == list(range(M)) and all(len(v) == 1 for v in j["labels"])
    last = j["epochs"][-1]
    xyz = _values(last["xyz"])
    assert xyz.shape == (M, 3) and np.allclose(xyz.mean(axis=0), 0, atol=1e-5)
    assert xyz.var(axis=0).tolist() == sorted(xyz.var(axis=0), reverse=True)
    assert 0 < last["kept"] <= 1 and 0 <= last["score"] <= 1
    assert _values(last["share"]).shape == (M,) and len(last["pred"]) == len(last["correct"]) == M
    assert c.get(f"/api/runs/{STAMP}").json()["has_cloud"] is True


def test_binary_and_several_labels_per_image(make_client):  # noqa: F811
    j = make_client(task="binary").get(URL).json()
    assert j["groups"] == ["malignant", "multiple", "none"]
    assert {p for e in j["epochs"] for p in e["pred"]} <= {0, 2}
    assert {tuple(v) for v in j["labels"]} == {(), (0,)}


def test_several_labels_have_no_mixed_classes(make_client):  # noqa: F811
    j = make_client(task="multilabel").get(URL).json()
    assert j["task"] == "multilabel" and all(e["mixed"] == [] for e in j["epochs"])
    assert max(len(v) for v in j["labels"]) > 1


def test_an_epoch_that_diverged_is_left_out_and_said(make_client):  # noqa: F811
    c = make_client()
    bad = np.full((M, D), np.nan, np.float16)
    np.savez_compressed(c.inspect_dir / "epoch_012.npz", probs=np.full((M, NC), 0.3, np.float16),
                        loss=np.zeros(M, np.float32), embeddings=bad)
    j = c.get(URL, headers={"X-Paravit-Lang": "es"}).json()
    assert [e["epoch"] for e in j["epochs"]] == [1, 3] and j["notes"] == ["Sin datos válidos: época 12."]


@pytest.mark.parametrize("damage", ["none", "all"])
def test_without_a_cloud_it_says_why(make_client, damage):  # noqa: F811
    c = make_client(emb=() if damage == "none" else (1, 3))
    if damage == "all":
        for f in c.inspect_dir.glob("epoch_*.npz"):
            np.savez(f, probs=np.zeros((M, NC)), loss=np.zeros(M), embeddings=np.full((M, D), np.inf))
    j = c.get(URL).json()
    assert not j["available"] and j["reason"]
    assert c.get("/api/runs/31122099_000000/cloud").status_code == 404


# ── An image that the monitor does not follow ─────────────────────────────────────────────────────────

METRICS = {"loss": 1.0, "f1": 0.3}                       # those of epoch 3 in the events of the run


@pytest.fixture
def place(make_client, monkeypatch):  # noqa: F811
    """Send an image whose vector, epoch and metrics are given, without running the network."""
    def ask(values, epoch=3, metrics=METRICS, **kw):
        c = make_client(**kw)
        folder = c.inspect_dir.parent
        (folder / f"epoch_metrics_{STAMP}.csv").write_text(
            "epoch,val_loss,val_f1\n" + "".join(f"{e},1.0,{0.1 * e:.1f}\n" for e in range(1, 6)))
        monkeypatch.setattr(classify_routes, "_setup", lambda *_a: None)
        monkeypatch.setattr(classify, "classify", lambda _s, _d, _e, vector: {
            "predicted": ["a"], "classes": [], **({"vector": classify.Vector(np.asarray(values(c)), epoch, metrics)} if vector else {})})
        head = {"X-Paravit-Action": "classify", "Content-Type": "image/png"}
        return c, c.post(f"/api/runs/{STAMP}/classify?place=true", content=b"x", headers=head).json()["place"]
    return ask


def _embeddings(c, epoch=3):
    return load_epoch(c.inspect_dir, epoch).embeddings.astype(np.float64)


def test_an_image_falls_beside_the_one_it_is_like(place):
    c, found = place(lambda c: _embeddings(c)[7] + 1e-3)
    drawn = c.get(URL).json()["epochs"][-1]
    assert drawn["epoch"] == found["epoch"] == found["axes"] == 3 and found["reason"] == ""
    assert found["near"][0] == 7 and len(found["near"]) == 10
    np.testing.assert_allclose(found["xyz"], _values(drawn["xyz"])[7], atol=5e-3)
    assert not found["strange"]


def test_an_image_like_nothing_is_said(place):
    _, found = place(lambda c: _embeddings(c)[7] + 500)
    assert found["strange"] and found["rarity"] == 1


@pytest.mark.parametrize("change, why", [
    ({"metrics": {"loss": 9.0}}, "which epoch"), ({"epoch": 5, "metrics": {"f1": 0.5}}, "does not have epoch 5"),
    ({"values": lambda _c: np.zeros(D + 1)}, "cannot be compared"), ({"values": lambda _c: np.full(D, np.nan)}, "cannot be compared"),
    ({"emb": (), "values": lambda _c: np.zeros(D)}, "did not save embeddings"),
])
def test_why_an_image_cannot_be_placed(place, change, why):
    _, found = place(**{"values": lambda c: _embeddings(c)[7], **change})
    assert why in found["reason"] and found["near"] == []
