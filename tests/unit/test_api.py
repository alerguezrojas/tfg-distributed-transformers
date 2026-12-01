"""API de la web v2 (src/api): runs de juguete en una carpeta temporal, sin torch ni GPU."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import ROOT, create_app  # noqa: E402
from src.api.service import LAYER_METRICS, valid_run_id  # noqa: E402

STAMP = "01122026_100000"
BLOCKS = [f"backbone.blocks.{i}" for i in range(3)]


def _ev(type_, **fields):
    return {"v": 1, "type": type_, "time": 1_800_000_000.0, **fields}


def _events(n_epochs: int = 3, *, with_layers: bool = True) -> list[dict]:
    evs = [_ev("run_start", run_id=STAMP, dataset="medmnist_breast", task="binary", ordinal=False,
               classes=["malignant"], model="vit_tiny_patch16_224", mode="single", world_size=1,
               select_metric="auc", epochs=n_epochs,
               config={"training": {"epochs": n_epochs, "lr": 0.0001}})]
    if with_layers:
        evs.append(_ev("architecture", nodes=[{"id": b, "kind": "block"} for b in BLOCKS]))
    for ep in range(1, n_epochs + 1):
        evs.append(_ev("epoch_start", epoch=ep, epochs=n_epochs))
        evs.append(_ev("batch", epoch=ep, batch=10, n_batches=10, metrics={"loss": 0.5}))
        if with_layers:
            groups = [{"name": b, "grad_norm": 10.0 ** -(i + ep), "weight_norm": 5.0 + i,
                       "update_ratio": 1e-3} for i, b in enumerate(BLOCKS)]
            evs.append(_ev("layers", epoch=ep, batch=5, groups=groups))
            modules = [{"id": b, "act_rms": 0.5 + i, "grad_rms": 1e-4, "rel_update": 0.3,
                        "eff_rank_frac": 0.4} for i, b in enumerate(BLOCKS)]
            modules += [{"id": b + ".attn", "act_rms": 0.1} for b in BLOCKS]    # sub-modules
            attention = [{"id": b, "entropy": [0.2 * ep, 0.4]} for b in BLOCKS]
            evs.append(_ev("activations", epoch=ep, batch=1, modules=modules, attention=attention))
        evs.append(_ev("epoch_end", epoch=ep, epochs=n_epochs, epoch_time_s=2.0,
                       train={"loss": 1.0 / ep}, val={"loss": 1.1 / ep, "auc": 0.5 + 0.1 * ep},
                       best=0.5 + 0.1 * ep, is_best=True))
    evs.append(_ev("run_end", status="completed", total_time_s=6.0))
    return evs


def _make_run(root, stamp=STAMP, *, with_layers=True):
    folder = root / "logs" / "local" / "medmnist_breast" / "single" / "vit_tiny_patch16_224"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"train_{stamp}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    lines = "\n".join(json.dumps(e) for e in _events(with_layers=with_layers))
    (folder / f"events_{stamp}.jsonl").write_text(lines + "\n", encoding="utf-8")


@pytest.fixture
def client(tmp_path):
    _make_run(tmp_path)
    app = create_app(tmp_path, dist=tmp_path / "no-dist")
    return TestClient(app, base_url="http://127.0.0.1")


def test_run_ids():
    assert valid_run_id("01122026_100000")
    for bad in ("../x", "01122026_100000/../a", "", "1122026_100000", "01122026_100000\n"):
        assert not valid_run_id(bad)


def test_runs_table_row(client):
    rows = client.get("/api/runs").json()
    assert [r["id"] for r in rows] == [STAMP]
    row = rows[0]
    assert row["dataset"] == "medmnist_breast" and row["env"] == "local"
    assert row["state"] == "completed" and row["state_label"] == "Finished"
    assert row["metric_name"] == "AUC" and row["best_val"] == pytest.approx(0.8)
    assert row["epochs_done"] == 3 and row["verdict"]
    assert row["started_at"] == "2026-12-01T10:00:00"


def test_run_detail_has_curves_and_settings(client):
    d = client.get(f"/api/runs/{STAMP}").json()
    assert d["run"]["id"] == STAMP and d["has_layers"] is True
    assert [c["epoch"] for c in d["curves"]] == [1, 2, 3]
    assert d["curves"][0]["train_loss"] == pytest.approx(1.0)
    assert d["curves"][2]["val_metric"] == pytest.approx(0.8)
    assert d["verdict"]["best_epoch"] == 3
    assert {"name": "training.lr", "value": "0.0001"} in d["settings"]


def test_layers_heatmaps_in_depth_order(client):
    data = client.get(f"/api/runs/{STAMP}/layers").json()
    assert data["run_id"] == STAMP
    by_key = {m["key"]: m for m in data["metrics"]}
    assert set(by_key) == {m.key for m in LAYER_METRICS}
    g = by_key["grad_norm"]
    assert g["y"] == ["blocks.0", "blocks.1", "blocks.2"] and g["log"] is True
    assert g["x"] == [0.5, 1.5, 2.5]                      # (epoch - 1) + batch 5 / 10 batches
    assert g["z"][0][0] == pytest.approx(1e-1) and g["z"][2][2] == pytest.approx(1e-5)
    # activations keep only the architecture's nodes (no ".attn" sub-modules)
    assert by_key["act_rms"]["y"] == ["blocks.0", "blocks.1", "blocks.2"]
    ent = by_key["entropy"]
    assert ent["unit_range"] is True and ent["z"][0][0] == pytest.approx(0.3)   # mean of heads
    assert all(m["how_to_read"] for m in data["metrics"])


def test_run_without_layer_events(tmp_path):
    _make_run(tmp_path, with_layers=False)
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x"), base_url="http://127.0.0.1")
    assert c.get(f"/api/runs/{STAMP}").json()["has_layers"] is False
    assert c.get(f"/api/runs/{STAMP}/layers").json()["metrics"] == []


@pytest.mark.parametrize("run_id", ["99999999_999999", "..%2f..%2fetc%2fpasswd", "abc", "%2e%2e"])
def test_unknown_or_malicious_ids_are_404(client, run_id):
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    assert client.get(f"/api/runs/{run_id}/layers").status_code == 404


def test_rejects_other_hosts(tmp_path):
    _make_run(tmp_path)
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x"), base_url="http://evil.example")
    assert c.get("/api/runs").status_code == 400


def test_openapi_describes_typed_responses(client):
    spec = client.get("/openapi.json").json()
    assert {"/api/runs", "/api/runs/{run_id}", "/api/runs/{run_id}/layers"} <= set(spec["paths"])
    assert {"RunRow", "RunDetail", "RunLayers", "LayerHeatmap"} <= set(spec["components"]["schemas"])


def test_serves_the_built_frontend_as_spa(tmp_path):
    _make_run(tmp_path)
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>", encoding="utf-8")
    (dist / "assets" / "a.js").write_text("1", encoding="utf-8")
    c = TestClient(create_app(tmp_path, dist=dist), base_url="http://127.0.0.1")
    assert "app" in c.get("/").text
    assert "app" in c.get("/runs/01122026_100000").text           # client-side route
    assert c.get("/assets/a.js").text == "1"
    assert c.get("/api/nope").status_code == 404                  # not the SPA
    assert c.get("/api/runs").json()[0]["id"] == STAMP


def test_api_does_not_load_torch():
    code = ("import sys, pkgutil, importlib, src.api\n"
            "for m in pkgutil.walk_packages(src.api.__path__, 'src.api.'):\n"
            "    importlib.import_module(m.name)\n"
            "print('torch' in sys.modules, 'timm' in sys.modules, 'streamlit' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False", "False"]


def test_frontend_openapi_is_in_sync():
    # frontend/src/api/openapi.json is generated (pnpm gen:api) and committed: it must match the app.
    spec = ROOT / "frontend" / "src" / "api" / "openapi.json"
    assert json.loads(spec.read_text(encoding="utf-8")) == create_app().openapi(), \
        "run `pnpm gen:api` in frontend/"
