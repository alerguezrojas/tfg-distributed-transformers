"""``GET /api/runs/{id}/sheets`` and ``/relief``: the views in 3D of the followed images, epoch by epoch."""
import base64

import numpy as np
import pytest

from src.analysis.io import load_epoch
from src.api import cases, sheets
from tests.unit.test_api_monitor_views import D, M, NC, STAMP, make_client  # noqa: F401

SHEETS, RELIEF = (f"/api/runs/{STAMP}/{name}" for name in ("sheets", "relief"))
ES = {"X-Paravit-Lang": "es"}


def _values(blob):
    return np.frombuffer(base64.b64decode(blob["data"]), f"<{blob['dtype']}").reshape(blob["shape"])


def _planes(epoch, blocks):
    xy = np.random.default_rng(epoch).normal(size=(blocks, M, 2))
    return xy / np.sqrt((xy ** 2).sum(axis=2).mean(axis=1))[:, None, None]


def _add(client, epochs, blocks=4, spoil=None, **more):
    """What the monitor saves of the blocks, also at the start (epoch 0)."""
    for e in epochs:
        path = client.inspect_dir / (f"epoch_{e:03d}.npz" if e else "start.npz")
        if e:
            with np.load(path) as z:
                data = {k: z[k] for k in z.files}
        else:
            rng = np.random.default_rng(9)
            classes = 1 if client.task == "binary" else NC
            data = {"probs": np.full((M, classes), 1 / NC, np.float16), "loss": np.ones(M, np.float32),
                    "embeddings": rng.normal(size=(M, D)).astype(np.float16)}
        data |= {"depth_blocks": np.array([f"backbone.blocks.{i}" for i in range(blocks)]),
                 "depth_plane": _planes(e, blocks).astype(np.float16), "depth_kept": np.linspace(0.8, 0.3, blocks, dtype=np.float32),
                 "depth_near": np.linspace(0.2, 0.8, blocks, dtype=np.float16)[:, None].repeat(M, 1), **more}
        if e:
            data["depth_same"] = np.linspace(1, 0.5, blocks, dtype=np.float32)
        if spoil:
            data[spoil] = np.full_like(data[spoil], np.nan)
        np.savez_compressed(path, **data)


@pytest.fixture
def client(make_client):  # noqa: F811
    def _make(task="multiclass", **kw):
        c = make_client(task=task, **kw)
        c.task = task
        return c
    return _make


# ── The network sheet by sheet ──────────────────────────────────────────────────

@pytest.mark.parametrize("task", ["multiclass", "binary", "multilabel"])
def test_the_images_after_every_block_from_the_start(client, task):
    c = client(task)
    _add(c, (0, 1, 3))
    j = c.get(SHEETS).json()
    assert j["available"] and [e["epoch"] for e in j["epochs"]] == [0, 1, 3]
    assert len(j["blocks"]) == 4 and j["shown"] == [1, 2, 3, 4] and len(j["pos"]) == len(j["labels"]) == M
    assert j["epochs"][0]["same"] == [1, 1, 1, 1] and j["epochs"][2]["same"] == pytest.approx([1, 0.8333, 0.6667, 0.5])
    last = j["epochs"][-1]
    assert last["score"] == pytest.approx([0.2, 0.4, 0.6, 0.8], abs=1e-3) and len(last["pred"]) == M
    xy, mine = _values(last["xy"]).astype(float), _planes(3, 4)
    for a, b in zip(xy, mine):                                          # turned, not deformed
        np.testing.assert_allclose(a @ a.T, b @ b.T, atol=2e-2)
    assert c.get(f"/api/runs/{STAMP}").json()["has_sheets"] is True


def test_a_very_deep_network_shows_some_of_its_blocks(client, monkeypatch):
    monkeypatch.setattr(sheets, "MAX_BLOCKS", 3)
    c = client()
    _add(c, (1,), blocks=9)
    j = c.get(SHEETS).json()
    assert j["shown"] == [1, 5, 9] and j["blocks"][-1] == "backbone.blocks.8" and _values(j["epochs"][0]["xy"]).shape == (3, M, 2)


def test_an_epoch_that_diverged_is_left_out_of_the_sheets(client):
    c = client()
    _add(c, (0, 3))
    _add(c, (1,), spoil="depth_plane")
    j = c.get(SHEETS, headers=ES).json()
    assert [e["epoch"] for e in j["epochs"]] == [0, 3] and j["notes"] == ["Sin datos válidos: época 1."]


def test_without_what_it_started_from_there_is_no_change_to_tell(client):
    c = client()
    _add(c, (1,), depth_same=np.zeros(2))
    path = c.inspect_dir / "epoch_001.npz"
    with np.load(path) as z:
        data = {k: z[k] for k in z.files if k != "depth_same"}
    np.savez(path, **data)
    assert c.get(SHEETS).json()["epochs"][0]["same"] is None


@pytest.mark.parametrize("epochs, spoil", [((), None), ((0,), None), ((0, 1, 3), "depth_near")])
def test_without_sheets_it_says_why(client, epochs, spoil):
    c = client()
    _add(c, epochs, spoil=spoil)
    j = c.get(SHEETS).json()
    assert not j["available"] and j["reason"]
    assert c.get("/api/runs/31122099_000000/sheets").status_code == 404


# ── The relief of errors ────────────────────────────────────────────────────────

@pytest.mark.parametrize("task", ["multiclass", "binary", "multilabel"])
def test_the_heights_of_every_epoch_over_one_map(client, task):
    c = client(task)
    _add(c, (0,))
    j = c.get(RELIEF).json()
    assert j["available"] and [e["epoch"] for e in j["epochs"]][:2] == [0, 1] and j["drawn"] == 3
    assert _values(j["floor"]).shape == (M, 2) and 0 < j["kept"] <= 1
    for e in j["epochs"]:
        h, around = _values(e["height"]).astype(float), _values(e["around"]).astype(float)
        assert h.shape == around.shape == (M,) and h.min() >= 0 and h.max() <= 1 and e["high"] == int((h >= 0.5).sum())
        assert all(h[i] >= 0.5 and around[i] <= 0.251 for i in e["alone"])
        assert all(h[i] >= 0.5 and around[i] >= 0.499 for i in e["together"])


def test_an_epoch_whose_embeddings_were_let_go_still_has_its_heights(client):
    c = client(emb=(1, 3, 5))
    path = c.inspect_dir / "epoch_003.npz"
    with np.load(path) as z:
        data = {k: z[k] for k in z.files if k != "embeddings"}
    np.savez(path, **data)
    j = c.get(RELIEF).json()
    assert {1, 3, 5} <= {e["epoch"] for e in j["epochs"]} and j["drawn"] == 5


def test_the_map_is_of_the_last_epoch_whose_embeddings_can_be_read(client):
    """The network diverged, or the training let them go between the listing and the reading."""
    c = client(emb=(1, 3, 5))
    path = c.inspect_dir / "epoch_005.npz"
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    np.savez(path, **{**data, "embeddings": np.full_like(data["embeddings"], np.nan)})
    j = c.get(RELIEF).json()
    assert j["available"] and j["drawn"] == 3 and 5 in {e["epoch"] for e in j["epochs"]}


def test_without_embeddings_there_is_no_map(client):
    c = client(emb=())
    j = c.get(RELIEF, headers=ES).json()
    assert not j["available"] and "embeddings" in j["reason"]
    assert c.get("/api/runs/31122099_000000/relief").status_code == 404


def test_the_cloud_starts_before_training(client):
    c = client()
    _add(c, (0,))
    j = c.get(f"/api/runs/{STAMP}/cloud").json()
    assert [e["epoch"] for e in j["epochs"]] == [0, 1, 3] and _values(j["epochs"][0]["xyz"]).shape == (M, 3)


def test_the_whole_validation_is_not_read_for_the_views_in_3d(client, monkeypatch):
    """They hold every epoch at once, and with a big validation set it is most of each file."""
    seen = []
    real = cases.load_epoch
    monkeypatch.setattr(cases, "load_epoch", lambda *a: seen.append(real(*a)) or seen[-1])
    c = client()
    _add(c, (0, 1, 3), val_probs=np.zeros((90, NC)), val_targets=np.zeros((90, NC)))
    for view in ("sheets", "relief", "cloud", "depth"):
        assert c.get(f"/api/runs/{STAMP}/{view}").json()["available"], view
    assert seen and all(d.val_probs is None and d.val_targets is None and d.cam is None for d in seen)
    assert load_epoch(c.inspect_dir, 1).val_probs is not None
