"""``GET /api/runs/{id}/cloud``: the monitored images as a cloud, epoch by epoch."""
import base64

import numpy as np
import pytest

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
    assert [e["epoch"] for e in j["epochs"]] == [1, 3] and j["notes"] == ["Sin una nube válida: época 12."]


@pytest.mark.parametrize("damage", ["none", "all"])
def test_without_a_cloud_it_says_why(make_client, damage):  # noqa: F811
    c = make_client(emb=() if damage == "none" else (1, 3))
    if damage == "all":
        for f in c.inspect_dir.glob("epoch_*.npz"):
            np.savez(f, probs=np.zeros((M, NC)), loss=np.zeros(M), embeddings=np.full((M, D), np.inf))
    j = c.get(URL).json()
    assert not j["available"] and j["reason"]
    assert c.get("/api/runs/31122099_000000/cloud").status_code == 404
