"""La red en movimiento en la API (src/api/flow.py). Las cifras se comparan con los arrays
escritos; los ficheros siguen el contrato de docs/diseno_red3d.md."""
from __future__ import annotations

import base64

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from tests.fixtures import make_xray_run as fx  # noqa: E402

URL = f"/api/runs/{fx.STAMP}"
S, B, H, U, D, G = 3, 4, 3, 16, 12, 2          # samples, blocks, heads, neurons, dim, grid side
N = G * G + 1


def snapshot(step: int, epoch: int = 1) -> dict:
    rng = np.random.default_rng(step)
    attn = rng.random((S, B, H, N))
    return {"step": np.int64(step), "epoch": np.int64(epoch), "batch": np.int64(step),
            "positions": np.array(fx.POSITIONS), "grid": np.array([G, G]), "n_prefix": np.int64(1),
            "has_cls": np.bool_(True), "heads": np.int64(H), "dim": np.int64(D),
            "params": np.int64(1000), "attn": (attn / attn.sum(-1, keepdims=True)).astype(np.float16),
            "units": rng.normal(0, 1 + step, (S, B, U)).astype(np.float16),
            "write": (rng.random((B, U)) * 1e-6).astype(np.float32),
            "probs": np.full((S, 3), 1 / 3, np.float32)}


def matrices(step: int) -> dict:
    rng = np.random.default_rng(step)
    out = {"step": np.int64(step), "epoch": np.int64(1), "out": rng.random((N, D)).astype(np.float16)}
    for b in range(B):
        for name in ("x", "ln1", "q", "k", "v", "attn_out", "mid", "ln2", "mlp_out"):
            out[f"b{b:02d}.{name}"] = rng.random((N, D)).astype(np.float16)
        out[f"b{b:02d}.attn"] = rng.random((H, N, N)).astype(np.float16)
        out[f"b{b:02d}.hidden"] = rng.random((N, U)).astype(np.float16)
    return out


def values(blob: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(blob["data"]), "<" + blob["dtype"]).reshape(blob["shape"])


@pytest.fixture
def client(tmp_path):
    d = fx.make_xray_run(tmp_path, "vit")
    for step in (0, 5, 20):
        np.savez(d / f"flow_{step:06d}.npz", **snapshot(step))
    np.savez(d / "tensors_000020.npz", **matrices(20))
    c = TestClient(create_app(tmp_path, dist=tmp_path / "nodist"), base_url="http://127.0.0.1")
    c.dir = d
    return c


def test_index_has_the_sizes_the_steps_and_a_scale_common_to_the_run(client):
    j = client.get(f"{URL}/flow").json()
    assert j["available"] and [s["step"] for s in j["snapshots"]] == [0, 5, 20]
    assert j["shape"] == {"grid": [G, G], "n_prefix": 1, "has_cls": True, "dim": D, "heads": H,
                          "units": U, "blocks": B, "params": 1000}
    assert j["tensor_steps"] == [20] and [s["pos"] for s in j["samples"]] == list(fx.POSITIONS)
    tops = [np.percentile(np.maximum(snapshot(s)["units"][:, 0].astype(np.float32), 0), 99.7)
            for s in (0, 5, 20)]
    assert j["units_scale"][0] == pytest.approx(max(tops), rel=2e-3)
    assert client.get(URL).json()["has_flow"] is True


def test_a_frame_carries_the_stored_values(client):
    j = client.get(f"{URL}/flow/frame", params={"step": 5, "sample": 2}).json()
    z = snapshot(5)
    assert np.array_equal(values(j["units"]), z["units"][2])
    assert np.array_equal(values(j["attn"]), z["attn"][2])
    assert np.array_equal(values(j["write"]), z["write"])


def test_a_neuron_is_followed_through_every_step(client):
    j = client.get(f"{URL}/flow/neuron", params={"sample": 1, "block": 2, "neuron": 7}).json()
    assert j["steps"] == [0, 5, 20]
    assert j["values"] == [float(snapshot(s)["units"][1, 2, 7]) for s in (0, 5, 20)]


def test_the_matrices_of_a_block_end_in_the_input_of_the_next(client):
    z = matrices(20)
    first = client.get(f"{URL}/flow/tensors", params={"step": 20, "block": 0}).json()["arrays"]
    assert np.array_equal(values(first["attn"]), z["b00.attn"])
    assert np.array_equal(values(first["out"]), z["b01.x"])
    last = client.get(f"{URL}/flow/tensors", params={"step": 20, "block": B - 1}).json()["arrays"]
    assert np.array_equal(values(last["out"]), z["out"])


@pytest.mark.parametrize("path", ["frame?step=7", "frame?step=5&sample=3", "tensors?step=5&block=0",
                                  f"tensors?step=20&block={B}", f"neuron?block=0&neuron={U}"])
def test_what_was_not_recorded_is_a_404(client, path):
    assert client.get(f"{URL}/flow/{path}").status_code == 404


def test_a_damaged_snapshot_does_not_hide_the_others(client):
    (client.dir / "flow_000005.npz").write_bytes(b"PK\x03\x04half")
    j = client.get(f"{URL}/flow").json()
    assert [s["step"] for s in j["snapshots"]] == [0, 20] and len(j["notes"]) == 1
    assert client.get(f"{URL}/flow/frame?step=5").status_code == 400


@pytest.mark.parametrize("change", [
    {"units": np.float16(1)}, {"units": np.zeros((S, B, U), "U3")}, {"grid": np.int64(4)},
    {"positions": np.int64(0)}, {"attn": np.zeros((S, B, H))}, {"n_prefix": np.array([1, 2])},
    {"write": np.zeros((B, U - 1))}, {"probs": np.zeros(3)}])
def test_a_snapshot_with_other_shapes_is_reported_not_a_500(client, change):
    np.savez(client.dir / "flow_000005.npz", **{**snapshot(5), **change})
    j = client.get(f"{URL}/flow").json()
    assert [s["step"] for s in j["snapshots"]] == [0, 20] and len(j["notes"]) == 1
    assert client.get(f"{URL}/flow/frame?step=5").status_code == 400
    assert client.get(f"{URL}/flow/neuron?block=0&neuron=0").status_code == 200


def test_a_network_that_diverged_gives_nulls_and_a_finite_scale(client):
    z = snapshot(20)
    z["units"][:, 1], z["probs"][0] = np.nan, np.nan
    np.savez(client.dir / "flow_000020.npz", **z)
    j = client.get(f"{URL}/flow").json()
    assert j["snapshots"][-1]["probs"][0] == [None] * 3 and np.isfinite(j["units_scale"]).all()
    assert client.get(f"{URL}/flow/neuron?block=1&neuron=0").json()["values"][-1] is None


def test_a_snapshot_deleted_while_reading_is_left_out(client, monkeypatch):
    """The training thins the snapshots out: the listing may name one that is no longer there."""
    from src.api import flow
    real = flow._files
    monkeypatch.setattr(flow, "_files", lambda d, prefix: {
        **real(d, prefix), **({7: d / "flow_000007.npz"} if prefix == "flow" else {})})
    j = client.get(f"{URL}/flow").json()
    assert [s["step"] for s in j["snapshots"]] == [0, 5, 20] and j["notes"] == []
    assert client.get(f"{URL}/flow/frame?step=7").status_code == 404
    assert client.get(f"{URL}/flow/neuron?block=0&neuron=0").json()["steps"] == [0, 5, 20]


def test_without_recording_the_index_gives_the_reason(tmp_path):
    fx.make_xray_run(tmp_path, "vit")
    c = TestClient(create_app(tmp_path, dist=tmp_path / "nodist"), base_url="http://127.0.0.1")
    j = c.get(f"{URL}/flow").json()
    assert not j["available"] and "--xray" in j["reason"] and j["model"]
    assert c.get(f"{URL}/flow/frame?step=0").status_code == 404
    assert c.get(URL).json()["has_flow"] is False


def test_tokens_only_brings_what_comes_in_and_goes_out(client):
    arrays = client.get(f"{URL}/flow/tensors?step=20&block=1&tokens=true").json()["arrays"]
    assert set(arrays) == {"x", "out"}
    stored = matrices(20)
    np.testing.assert_array_equal(values(arrays["x"]), stored["b01.x"])
    np.testing.assert_array_equal(values(arrays["out"]), stored["b02.x"])
    assert "attn" in client.get(f"{URL}/flow/tensors?step=20&block=1").json()["arrays"]
