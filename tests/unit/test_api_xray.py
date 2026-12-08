"""Radiografía de la API (src/api/xray.py): ficheros ``xray_*`` y ``step_*`` sintéticos que siguen
el contrato de docs/diseno_radiografia.md (``tests/fixtures/make_xray_run.py``). Las cifras se
comparan con los arrays que se escribieron."""
from __future__ import annotations

import base64
import io

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from src.api.app import create_app  # noqa: E402
from tests.fixtures import make_xray_run as fx  # noqa: E402

ID = fx.STAMP
URL = f"/api/runs/{ID}"


@pytest.fixture
def make_client(tmp_path):
    def make(kind="vit", **kw):
        d = fx.make_xray_run(tmp_path, kind, **kw)
        c = TestClient(create_app(tmp_path, dist=tmp_path / "nodist"), base_url="http://127.0.0.1")
        c.inspect_dir = d
        return c
    return make


def test_index_describes_the_vit_radiograph(make_client):
    j = make_client().get(f"{URL}/xray").json()
    assert j["available"] and j["sample_epochs"] == [1, 3] and j["step_epochs"] == [2, 3]
    assert j["blocks"] == fx.block_names("vit") and j["grid"] == [fx.HW, fx.HW]
    assert j["has_attention"] and j["heads"] == fx.H and j["attn_query"] == "cls"
    assert j["attention_rows"] == fx.R and len(j["query_index"]) == fx.G_SIDE ** 2
    assert j["timer"] == "cuda_event" and j["classes"] == fx.CLASSES
    assert [s["pos"] for s in j["samples"]] == list(fx.POSITIONS)
    assert [s["label"] for s in j["samples"]] == [[p % 3] for p in fx.POSITIONS]


def test_index_thumbnail_is_a_png_of_the_monitor_thumbnail(make_client):
    c = make_client()
    j = c.get(f"{URL}/xray").json()
    uri = j["samples"][1]["thumbnail"]
    assert uri.startswith("data:image/png;base64,")
    img = np.asarray(Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))))
    with np.load(c.inspect_dir / "monitor_set.npz") as z:
        assert np.array_equal(img, z["thumbs"][fx.POSITIONS[1]])


@pytest.mark.parametrize("kind", ["swin", "cnn"])
def test_index_without_attention_for_swin_and_cnn(make_client, kind):
    j = make_client(kind).get(f"{URL}/xray").json()
    assert not j["has_attention"] and j["heads"] is None and j["attention_rows"] == 0
    assert j["query_index"] == [] and j["attn_query"] is None
    assert j["timer"] == ("cpu_wall" if kind == "cnn" else "cuda_event")


def test_run_detail_says_whether_there_is_a_radiograph(make_client):
    assert make_client().get(URL).json()["has_xray"] is True


def test_has_xray_is_false_without_the_files(tmp_path):
    fx.make_xray_run(tmp_path, xray_epochs=(), step_epochs=())
    c = TestClient(create_app(tmp_path, dist=tmp_path / "nodist"), base_url="http://127.0.0.1")
    assert c.get(URL).json()["has_xray"] is False
    j = c.get(f"{URL}/xray").json()
    assert j["available"] is False and "--xray" in j["reason"]
    assert c.get(f"{URL}/xray/step?epoch=1").status_code == 404


def test_has_xray_with_only_the_step(tmp_path):
    fx.make_xray_run(tmp_path, xray_epochs=())
    c = TestClient(create_app(tmp_path, dist=tmp_path / "nodist"), base_url="http://127.0.0.1")
    assert c.get(URL).json()["has_xray"] is True
    j = c.get(f"{URL}/xray").json()
    assert j["available"] and j["sample_epochs"] == [] and j["step_epochs"] == [2, 3]
    assert c.get(f"{URL}/xray/step?epoch=2").status_code == 200
    assert c.get(f"{URL}/xray/sample?epoch=1&sample=0").status_code == 404


def test_sample_matches_the_arrays(make_client):
    c = make_client()
    j = c.get(f"{URL}/xray/sample?epoch=3&sample=1").json()
    z = np.load(c.inspect_dir / "xray_003.npz")
    assert np.allclose(j["token_norm"], z["token_norm"][1].astype(np.float64), rtol=1e-2, atol=1e-3)
    assert np.allclose(j["token_change"], z["token_change"][1].astype(np.float64), rtol=1e-2, atol=1e-3)
    assert np.allclose(j["attn_cls"], z["attn_cls"][1].astype(np.float64), rtol=1e-2, atol=1e-4)
    assert np.array(j["attn_cls"]).shape == (fx.B, fx.H, fx.HW, fx.HW)
    assert np.allclose(j["attn_prefix"], 0.1, atol=1e-3) and np.array(j["rollout"]).sum() == pytest.approx(1, abs=2e-2)
    assert j["pos"] == fx.POSITIONS[1] and j["label"] == [fx.POSITIONS[1] % 3]
    assert j["attn_query"] == "cls" and j["blocks"][0] == "backbone.blocks.0"


def test_sample_prediction_comes_from_the_epoch_file(make_client):
    c = make_client()
    j = c.get(f"{URL}/xray/sample?epoch=3&sample=2").json()
    with np.load(c.inspect_dir / "epoch_003.npz") as z:
        probs = z["probs"][fx.POSITIONS[2]].astype(np.float64)
    assert j["pred"] == [int(probs.argmax())] and np.allclose(j["probs"], probs, atol=1e-3)


def test_sample_prediction_is_empty_when_the_epoch_has_no_predictions(make_client):
    c = make_client(monitor_epochs=(2,))
    j = c.get(f"{URL}/xray/sample?epoch=1&sample=0").json()
    assert j["pred"] == [] and j["probs"] == [] and len(j["token_norm"]) == fx.B


def test_values_are_rounded_to_three_significant_digits(make_client):
    j = make_client().get(f"{URL}/xray/sample?epoch=1&sample=0").json()
    flat = np.array(j["attn_cls"]).ravel()
    assert all(float(f"{v:.2e}") == v for v in flat[:500])


def test_sample_without_attention_has_no_attention_keys(make_client):
    j = make_client("swin").get(f"{URL}/xray/sample?epoch=1&sample=0").json()
    assert j["attn_cls"] is None and j["rollout"] is None and j["attn_prefix"] is None
    assert np.array(j["token_norm"]).shape == (fx.B, fx.HW, fx.HW)


@pytest.mark.parametrize("query", ["epoch=2&sample=0", "epoch=1&sample=3", "epoch=9&sample=0"])
def test_sample_out_of_range_is_404_with_a_reason(make_client, query):
    r = make_client().get(f"{URL}/xray/sample?{query}")
    assert r.status_code == 404 and r.json()["detail"]


def test_sample_negative_values_are_rejected(make_client):
    c = make_client()
    assert c.get(f"{URL}/xray/sample?epoch=1&sample=-1").status_code == 422
    assert c.get(f"{URL}/xray/sample").status_code == 422          # the epoch is required


def test_sample_error_is_in_the_language_asked(make_client):
    r = make_client().get(f"{URL}/xray/sample?epoch=2&sample=0", headers={"X-Paravit-Lang": "es"})
    assert "no tiene radiografía" in r.json()["detail"]


def test_attention_returns_the_rows_of_that_block_and_head(make_client):
    c = make_client()
    j = c.get(f"{URL}/xray/attention?epoch=1&sample=0&block=2&head=1").json()
    z = np.load(c.inspect_dir / "xray_001.npz")
    assert j["keys"] == [fx.KEY_SIDE, fx.KEY_SIDE] and j["query_index"] == z["query_index"].tolist()
    assert np.allclose(j["maps"], z["attn_rows"][0, 2, 1].astype(np.float64), rtol=1e-2, atol=1e-4)
    assert np.array(j["maps"]).shape == (fx.G_SIDE ** 2, fx.KEY_SIDE, fx.KEY_SIDE)


@pytest.mark.parametrize("query", ["sample=1&block=0&head=0",       # only R = 1 rows stored
                                   f"sample=0&block={fx.B}&head=0", f"sample=0&block=0&head={fx.H}"])
def test_attention_out_of_range_is_404(make_client, query):
    r = make_client().get(f"{URL}/xray/attention?epoch=1&{query}")
    assert r.status_code == 404 and "out of range" in r.json()["detail"]


def test_attention_without_rows_is_404(make_client):
    r = make_client("cnn").get(f"{URL}/xray/attention?epoch=1&sample=0&block=0&head=0")
    assert r.status_code == 404 and "attention" in r.json()["detail"]


def test_step_matches_the_arrays_and_computes_the_time_outside_the_modules(make_client):
    c = make_client()
    j = c.get(f"{URL}/xray/step?epoch=2").json()
    z = np.load(c.inspect_dir / "step_002.npz")
    n = len(z["modules"])
    assert [m["name"] for m in j["modules"]] == z["modules"].tolist() and len(j["modules"]) == n
    m = j["modules"][6]
    assert m["act"]["rms"] == pytest.approx(float(z["act"][6, 2]), rel=1e-3)
    assert m["hist"] == z["act_hist"][6].tolist() and j["bins"] == fx.BINS
    assert m["kind"] == "GELU" and m["units_off"] == pytest.approx(0.15) and m["w_rms"] is None
    assert j["modules"][1]["units_off"] is None and j["modules"][1]["w_rms"] is not None   # NaN -> null
    # a block counts once, by its own forward; only the leaf modules outside the blocks add theirs
    measured = float(z["block_fwd_ms"].sum() + z["fwd_ms"][z["block"] < 0].sum() + z["block_bwd_ms"].sum())
    assert j["measured_ms"] == pytest.approx(measured, rel=1e-3)
    assert j["outside_ms"] == pytest.approx(7.5, rel=1e-2) and j["step_ms"] == pytest.approx(float(z["step_ms"]), rel=1e-3)
    assert j["overhead_ms"] == pytest.approx(3.0)       # the cost of the measurement is apart
    assert [b["name"] for b in j["blocks"]] == fx.block_names("vit")
    assert j["blocks"][1]["bwd_ms"] == pytest.approx(float(z["block_bwd_ms"][1]), rel=1e-3)
    assert j["timer"] == "cuda_event" and j["batch"] == 10 and j["epoch"] == 2


def test_step_of_an_epoch_without_it_is_404(make_client):
    r = make_client().get(f"{URL}/xray/step?epoch=1")
    assert r.status_code == 404 and "2, 3" in r.json()["detail"]


def test_a_file_without_the_contract_keys_is_a_400_not_a_500(make_client):
    c = make_client()
    np.savez(c.inspect_dir / "xray_005.npz", positions=np.array([0]))
    r = c.get(f"{URL}/xray/sample?epoch=5&sample=0")
    assert r.status_code == 400 and "token_norm" in r.json()["detail"]


def test_the_result_follows_the_file_when_it_changes(make_client):
    c = make_client()
    before = c.get(f"{URL}/xray/step?epoch=2").json()["step_ms"]
    z = dict(np.load(c.inspect_dir / "step_002.npz"))
    z["step_ms"] = np.float32(before + 100)
    np.savez_compressed(c.inspect_dir / "step_002.npz", **z)
    assert c.get(f"{URL}/xray/step?epoch=2").json()["step_ms"] == pytest.approx(before + 100, rel=1e-3)


def test_the_fixture_follows_the_contract():
    x, s = fx.make_xray_arrays("vit"), fx.make_step_arrays("vit")
    assert x["token_norm"].shape == (fx.S, fx.B, fx.HW, fx.HW) and x["token_norm"].dtype == np.float16
    assert x["attn_cls"].shape == (fx.S, fx.B, fx.H, fx.HW, fx.HW)
    assert x["attn_rows"].shape[:3] == (fx.R, fx.B, fx.H) and x["query_index"].dtype == np.int64
    assert x["rollout"].astype(np.float64).sum(axis=(1, 2)) == pytest.approx(1, abs=1e-2)
    assert not {"attn_cls", "attn_rows", "rollout", "query_index", "heads"} & set(fx.make_xray_arrays("swin"))
    n = len(s["modules"])
    assert s["act"].shape == (n, 6) and s["act_hist"].dtype == np.int32 and s["act_hist"].shape == (n, fx.BINS)
    assert s["block_fwd_ms"].shape == (fx.B,) and s["step_ms"].shape == ()


def test_token_change_not_comparable_is_null_not_zero(make_client):
    j = make_client("cnn").get(f"{URL}/xray/sample?epoch=1&sample=0").json()
    assert all(v is None for row in j["token_change"][2] for v in row)
    assert all(v is not None for row in j["token_change"][1] for v in row)


def test_step_blocks_come_from_the_step_file_and_a_missing_time_is_null(make_client):
    j = make_client("cnn").get(f"{URL}/xray/step?epoch=2").json()
    assert [b["name"] for b in j["blocks"]] == fx.block_names("cnn")
    assert j["blocks"][0]["bwd_ms"] is None and j["blocks"][1]["bwd_ms"] is not None
    assert j["measured_ms"] is not None and j["timer"] == "cpu_wall"


def test_block_forward_is_the_whole_block_and_leaf_time_is_reported_apart(make_client):
    c = make_client()
    j = c.get(f"{URL}/xray/step?epoch=2").json()
    z = np.load(c.inspect_dir / "step_002.npz")
    for i, b in enumerate(j["blocks"]):
        assert b["fwd_ms"] == pytest.approx(float(z["block_fwd_ms"][i]), rel=1e-3)
        assert b["leaf_fwd_ms"] == pytest.approx(float(z["fwd_ms"][z["block"] == i].sum()), rel=1e-3)
        assert b["fwd_ms"] > b["leaf_fwd_ms"]          # what runs between the leaf modules


def test_non_square_grid_keeps_rows_and_columns_apart(make_client):
    """A 4 x 6 grid: a transposed reading would swap the shapes and the place of the bump."""
    c = make_client(grid=(4, 6))
    idx = c.get(f"{URL}/xray").json()
    assert idx["grid"] == [4, 6] and idx["key_grid"] == [4, 3]       # 6 patches by 3 cells: 2 each
    assert idx["query_index"] == [1 * 6 + 1, 1 * 6 + 4, 2 * 6 + 1, 2 * 6 + 4]
    j = c.get(f"{URL}/xray/sample?epoch=3&sample=0").json()
    z = np.load(c.inspect_dir / "xray_003.npz")
    assert np.array(j["token_norm"]).shape == (fx.B, 4, 6) and np.array(j["attn_cls"]).shape == (fx.B, fx.H, 4, 6)
    assert np.array(j["rollout"]).shape == (4, 6)
    m = np.array(j["token_norm"][0])
    row, col = np.unravel_index(m.argmax(), m.shape)
    assert (row, col) == tuple(np.unravel_index(z["token_norm"][0, 0].astype(float).argmax(), (4, 6)))
    assert col > row                                   # the disc of sample 0 is to the right and above
    a = c.get(f"{URL}/xray/attention?epoch=3&sample=0&block=1&head=1").json()
    assert a["grid"] == [4, 6] and a["keys"] == [4, 3]
    assert np.array(a["maps"]).shape == (4, 4, 3)
    assert np.allclose(a["maps"], z["attn_rows"][0, 1, 1].astype(float), rtol=1e-2, atol=1e-4)


def test_key_cells_group_exactly_the_patches():
    assert [fx.key_cells(n) for n in (8, 6, 7, 3, 16)] == [4, 3, 1, 3, 4]


def test_index_skips_an_unreadable_epoch_with_a_note(make_client):
    c = make_client()
    (c.inspect_dir / "xray_005.npz").write_bytes(b"not a zip")
    (c.inspect_dir / "step_006.npz").write_bytes(b"")
    j = c.get(f"{URL}/xray").json()
    assert j["available"] and j["sample_epochs"] == [1, 3] and j["step_epochs"] == [2, 3]
    assert len(j["notes"]) == 2 and "epoch 5" in j["notes"][0] and j["blocks"] == fx.block_names("vit")
    assert j["timer"] == "cuda_event"


def test_index_skips_an_epoch_whose_arrays_disagree(make_client):
    c = make_client()
    z = dict(np.load(c.inspect_dir / "xray_003.npz"))
    z["blocks"] = z["blocks"][:2]                      # B in token_norm is 4
    np.savez_compressed(c.inspect_dir / "xray_004.npz", **z)
    j = c.get(f"{URL}/xray").json()
    assert j["sample_epochs"] == [1, 3] and "contract" in j["notes"][0]
    assert c.get(f"{URL}/xray/sample?epoch=4&sample=0").status_code == 400


def test_step_with_wrong_lengths_is_a_400(make_client):
    c = make_client()
    z = dict(np.load(c.inspect_dir / "step_002.npz"))
    z["grad_rms"] = z["grad_rms"][:-1]
    np.savez_compressed(c.inspect_dir / "step_002.npz", **z)
    assert c.get(f"{URL}/xray/step?epoch=2").status_code == 400
    z = dict(np.load(c.inspect_dir / "step_003.npz"))
    z["step_ms"] = np.array([1.0, 2.0], np.float32)
    np.savez_compressed(c.inspect_dir / "step_003.npz", **z)
    assert c.get(f"{URL}/xray/step?epoch=3").status_code == 400


def test_out_of_range_names_are_translated(make_client):
    r = make_client().get(f"{URL}/xray/attention?epoch=1&sample=0&block=9&head=0", headers={"X-Paravit-Lang": "es"})
    assert r.status_code == 404 and "bloque" in r.json()["detail"]


def test_step_without_overhead_keeps_the_old_outside_time(make_client):
    c = make_client(kind="cnn")                         # a step file of an older capture
    j = c.get(f"{URL}/xray/step?epoch=2").json()
    assert j["overhead_ms"] is None
    assert j["outside_ms"] == pytest.approx(7.5, rel=1e-2)
