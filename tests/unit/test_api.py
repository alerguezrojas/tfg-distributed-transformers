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
from src.analysis import layer_study as ls  # noqa: E402
from src.api import inside  # noqa: E402
from src.runs.events_reader import RunState  # noqa: E402

STAMP = "01122026_100000"
BLOCKS = [f"backbone.blocks.{i}" for i in range(3)]


def _ev(type_, **fields):
    return {"v": 1, "type": type_, "time": 1_800_000_000.0, **fields}


def _events(n_epochs: int = 3, *, with_layers: bool = True) -> list[dict]:
    evs = [_ev("run_start", run_id=STAMP, dataset="medmnist_breast", task="binary", ordinal=False,
               classes=["malignant"], model="vit_tiny_patch16_224", mode="single", world_size=1,
               select_metric="auc", epochs=n_epochs,
               config={"training": {"epochs": n_epochs, "lr": 0.0001, "llrd_decay": 0.75}})]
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
        if with_layers:
            for kind in ("weights", "gradients"):
                groups = [{"name": b, "edges": [-1.0, 0.0, 1.0 * ep], "counts": [3.0, 5.0]} for b in BLOCKS]
                evs.append(_ev("histograms", epoch=ep, kind=kind, groups=groups))
            if ep == 2:
                evs.append(_ev("alert", level="warning", code="grad_explosion", group="total",
                               epoch=ep, batch=7, value=9.5, threshold=3.0, message="Gradient norm spike"))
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
    assert row["note_level"] in ("", "serious", "info") and bool(row["note"]) == bool(row["note_level"])
    assert row["started_at"] == "2026-12-01T10:00:00"
    assert len(row["curve"]) == 3 and max(row["curve"]) == pytest.approx(row["best_val"])


def test_a_run_in_progress_keeps_one_state_not_one_per_write(client):
    store = client.app.state.store
    run = store.get(STAMP)
    first = store.state(run)
    assert store.state(run) is first
    with open(run.events_path, "a", encoding="utf-8") as f:
        f.write("\n")
    assert store.state(run) is not first
    assert [k for k in store._states if k == str(run.events_path)] == [str(run.events_path)] and len(store._states) == 1


def test_warm_reads_every_run_once_in_each_language(client, monkeypatch):
    from src.api import service

    # A run written today is read again every _BUCKET_S seconds: here the clock must not decide.
    monkeypatch.setattr(service, "_BUCKET_S", 10**12)
    store = client.app.state.store
    store.warm().join(timeout=30)
    seen = []
    monkeypatch.setattr(service, "summarize", lambda *a, **k: seen.append(a))
    monkeypatch.setattr(service, "fold_events", lambda *a, **k: seen.append(a))
    for lang in ("en", "es"):
        assert client.get("/api/runs", headers={"X-Paravit-Lang": lang}).json()[0]["id"] == STAMP
    assert seen == []


def test_thin_curve_keeps_the_ends_and_the_best():
    from src.api.service import thin_curve

    values = [i / 1000 for i in range(200)]
    values[101] = 0.95
    thin = thin_curve(values)
    assert len(thin) <= 41 and thin[0] == 0.0 and thin[-1] == 0.199 and 0.95 in thin
    assert thin_curve([0.5, float("nan"), 0.6]) == [0.5, 0.6] and thin_curve([]) == []


def test_run_detail_has_curves_and_settings(client):
    d = client.get(f"/api/runs/{STAMP}").json()
    assert d["run"]["id"] == STAMP and d["has_layers"] is True
    assert [c["epoch"] for c in d["curves"]] == [1, 2, 3]
    assert d["curves"][0]["train_loss"] == pytest.approx(1.0)
    assert d["curves"][2]["val_metric"] == pytest.approx(0.8)
    assert d["verdict"]["best_epoch"] == 3
    assert len(d["verdict"]["problem_levels"]) == len(d["verdict"]["problems"])
    assert {"name": "training.lr", "value": "0.0001"} in d["settings"]


def test_val_metrics_from_events_when_there_is_no_epoch_csv(client):
    d = client.get(f"/api/runs/{STAMP}").json()
    assert [m["key"] for m in d["val_metrics"]] == ["val_auc"]          # val_loss is in `curves`
    auc = d["val_metrics"][0]
    assert auc["label"] == "AUC" and auc["values"] == pytest.approx([0.6, 0.7, 0.8])


def test_val_metrics_of_events_use_the_csv_names_and_put_the_main_one_first(tmp_path):
    folder = tmp_path / "logs" / "local" / "medmnist_breast" / "single" / "vit_tiny_patch16_224"
    folder.mkdir(parents=True)
    (folder / f"train_{STAMP}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    evs = _events(with_layers=False)
    for ev in evs:
        if ev["type"] == "epoch_end":
            ev["val"] = {"loss": 0.5, "f1": 0.3, "accuracy": 0.9, "precision": 0.4, "recall": 0.2,
                         "auc": 0.7, "optimal_threshold": 0.2, "f1_at_optimal_threshold": 0.4}
    (folder / f"events_{STAMP}.jsonl").write_text(
        "\n".join(json.dumps(e) for e in evs) + "\n", encoding="utf-8")
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x"), base_url="http://127.0.0.1")
    keys = [m["key"] for m in c.get(f"/api/runs/{STAMP}").json()["val_metrics"]]
    assert keys == ["val_auc", "val_f1", "val_acc", "val_prec", "val_rec"]


def test_val_metrics_of_a_synthetic_deep_trace_run(tmp_path):
    """Same checks as the real run below, on a small trace that is always in the checkout: events
    only (no CSV), F1 as the selection metric, so F1 goes first and every series has one value per epoch."""
    folder = tmp_path / "logs" / "verode" / "single" / "vit_small_patch16_224"
    folder.mkdir(parents=True)
    (folder / f"train_{STAMP}.log").write_text("Iniciando entrenamiento\n", encoding="utf-8")
    evs = _events(with_layers=False)
    for ev in evs:
        if ev["type"] == "run_start":
            ev["select_metric"] = "f1"
        if ev["type"] == "epoch_end":
            ev["val"] = {"loss": 0.5, "auc": 0.7, "f1": 0.3, "accuracy": 0.9}
    (folder / f"events_{STAMP}.jsonl").write_text(
        "\n".join(json.dumps(e) for e in evs) + "\n", encoding="utf-8")
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x"), base_url="http://127.0.0.1")
    d = c.get(f"/api/runs/{STAMP}").json()
    assert [m["key"] for m in d["val_metrics"]] == ["val_f1", "val_auc", "val_acc"]
    assert all(len(m["values"]) == len(d["curves"]) == 3 for m in d["val_metrics"])


def test_val_metrics_of_the_real_deep_trace_run():   # local only: events_*.jsonl is not committed
    folder = ROOT / "logs" / "verode" / "single" / "vit_small_patch16_224"
    if not (folder / "events_30112026_182719.jsonl").exists():
        pytest.skip("local check: the events of run 30112026_182719 are not committed")
    c = TestClient(create_app(ROOT, dist=ROOT / "no-dist"), base_url="http://127.0.0.1")
    d = c.get("/api/runs/30112026_182719").json()
    assert d["val_metrics"] and d["val_metrics"][0]["key"] == "val_f1"
    assert all(len(m["values"]) == len(d["curves"]) for m in d["val_metrics"])


def test_run_detail_devices_from_manifest(tmp_path, client):
    assert client.get(f"/api/runs/{STAMP}").json()["devices"] == []        # no manifest, no devices
    folder = tmp_path / "logs" / "local" / "medmnist_breast" / "single" / "vit_tiny_patch16_224"
    manifest = {"v": 1, "type": "run_manifest", "run_id": STAMP, "dataset": "medmnist_breast",
                "env": {"host": "pc", "devices": ["Tesla V100-PCIE-32GB"]}}
    (folder / f"run_{STAMP}.json").write_text(json.dumps(manifest), encoding="utf-8")
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x"), base_url="http://127.0.0.1")
    assert c.get(f"/api/runs/{STAMP}").json()["devices"] == ["Tesla V100-PCIE-32GB"]


def test_run_detail_gpus_used_apart_from_the_visible_ones(tmp_path):
    _make_run(tmp_path)
    folder = tmp_path / "logs" / "local" / "medmnist_breast" / "single" / "vit_tiny_patch16_224"
    manifest = {"v": 1, "type": "run_manifest", "run_id": STAMP, "dataset": "medmnist_breast",
                "env": {"host": "pc", "devices": ["Tesla T4", "Tesla T4"]}}
    (folder / f"run_{STAMP}.json").write_text(json.dumps(manifest), encoding="utf-8")
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x"), base_url="http://127.0.0.1")
    d = c.get(f"/api/runs/{STAMP}").json()
    assert d["devices"] == ["Tesla T4", "Tesla T4"] and d["gpus_used"] == 1     # single: one GPU


def test_layers_heatmaps_in_depth_order(client):
    data = client.get(f"/api/runs/{STAMP}/layers").json()
    assert data["run_id"] == STAMP
    by_key = {m["key"]: m for m in data["metrics"]}
    assert set(by_key) == {m.key for m in LAYER_METRICS}
    g = by_key["grad_norm"]
    assert g["y"] == ["blocks.0", "blocks.1", "blocks.2"] and g["log"] is True
    # (epoch - 1) + (batch - 1) / 10 batches: a capture stays inside its own epoch
    assert g["x"] == [0.4, 1.4, 2.4]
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


def test_layer_study_maps_and_readings(client):
    d = client.get(f"/api/runs/{STAMP}/layer-study").json()
    by_key = {m["key"]: m for m in d["maps"]}
    assert {"grad_norm", "step_norm", "act_rms", "attn_entropy"} <= set(by_key)
    g = by_key["grad_norm"]
    assert g["epochs"] == [1, 2, 3] and g["layers"] == ["blocks.0", "blocks.1", "blocks.2"]
    assert g["values"][0] == pytest.approx([1e-1, 1e-2, 1e-3])          # row per layer, column per epoch
    assert g["change"][0] == pytest.approx([0.0, -1.0, -2.0])           # log10 ratio vs epoch 1
    assert g["log"] is True and g["change_label"] == "log10 ratio vs epoch 1"
    e = by_key["attn_entropy"]
    assert e["log"] is False and e["change_label"] == "difference vs epoch 1"
    assert e["change"][0] == pytest.approx([0.0, 0.1, 0.2])             # mean entropy 0.3, 0.4, 0.5
    assert all(m["how_to_read"] for m in d["maps"])
    assert {r["code"] for r in d["readings"]} >= {"min_rank", "min_entropy"}


def test_llrd_says_why_it_does_not_apply(client):
    llrd = client.get(f"/api/runs/{STAMP}/layer-study").json()["llrd"]     # toy run has no spec
    assert llrd["applicable"] is False and "ViT" in llrd["reason"] and llrd["decay"] == 0.75


def _vit_state(decay):
    state = RunState()
    for ev in _events():
        if ev["type"] == "architecture":
            ev = {**ev, "spec": {"family": "vit", "table": []}}
        if ev["type"] == "run_start":
            ev["config"]["training"]["llrd_decay"] = decay
        state.apply(ev)
    return state


def test_llrd_check_of_a_vit():
    state = _vit_state(0.75)
    llrd = inside.llrd_study(state, inside._events(state))
    assert llrd.applicable and llrd.blocks == ["blocks.0", "blocks.1", "blocks.2"]
    assert len(llrd.measured) == len(llrd.schedule) == 3
    assert llrd.expected == pytest.approx(0.1249387, abs=1e-6)          # -log10(0.75)
    assert llrd.sentence.startswith("Step size follows ") and "R\u00b2" in llrd.sentence
    assert not inside.llrd_study(_vit_state(None), []).applicable        # no decay configured
    assert "learning-rate decay" in inside.llrd_study(_vit_state(None), []).reason


def test_architecture_without_spec_falls_back_to_the_node_table(client):
    d = client.get(f"/api/runs/{STAMP}/architecture").json()
    assert d["available"] and d["has_spec"] is False and d["svg"] is None
    assert [s["epoch"] for s in d["samples"]] == [1, 2, 3] and d["sample"] == 2
    assert d["metric"] == "act_rms" and "generic table" in d["note"]
    assert [r["Module"] for r in d["table"]] == ["blocks.0", "blocks.1", "blocks.2"]
    first = client.get(f"/api/runs/{STAMP}/architecture?sample=0&metric=grad_rms").json()
    assert first["sample"] == 0 and first["metric"] == "grad_rms"
    assert client.get(f"/api/runs/{STAMP}/architecture?sample=9").status_code == 422
    assert client.get(f"/api/runs/{STAMP}/architecture?metric=nope").status_code == 422


def test_attention_entropy_per_head(client):
    d = client.get(f"/api/runs/{STAMP}/attention?sample=1").json()
    assert d["available"] and d["blocks"] == ["blocks.0", "blocks.1", "blocks.2"] and d["heads"] == 2
    assert d["z"][0] == pytest.approx([0.4, 0.4]) and d["how_to_read"]
    assert client.get(f"/api/runs/{STAMP}/attention?sample=7").status_code == 422


def test_histograms_by_epoch(client):
    d = client.get(f"/api/runs/{STAMP}/histograms").json()
    assert d["kinds"] == ["weights", "gradients"] and d["data"]["kind"] == "weights"
    shown = [b.removeprefix("backbone.") for b in BLOCKS]          # no ``backbone.`` prefix
    assert d["data"]["groups"] == shown and d["data"]["group"] == shown[len(shown) // 2]
    assert d["data"]["epochs"] == [1, 2, 3] and d["data"]["series"][2]["edges"] == [-1.0, 0.0, 3.0]
    g = client.get(f"/api/runs/{STAMP}/histograms?kind=gradients&group={BLOCKS[1]}").json()
    assert g["data"]["kind"] == "gradients" and g["data"]["group"] == shown[1]
    same = client.get(f"/api/runs/{STAMP}/histograms?group={shown[1]}").json()   # either spelling
    assert same["data"]["group"] == shown[1]
    assert client.get(f"/api/runs/{STAMP}/histograms?group=nope").status_code == 422
    assert client.get(f"/api/runs/{STAMP}/histograms?kind=nope").status_code == 422


def test_alerts_table_and_summary(client):
    d = client.get(f"/api/runs/{STAMP}/alerts").json()
    assert d["n_warning"] == 1 and d["n_critical"] == 0
    a = d["alerts"][0]
    assert (a["code"], a["group"], a["epoch"], a["batch"], a["value"]) == ("grad_explosion", "total", 2, 7, 9.5)
    assert a["time"].endswith("+00:00") and d["summary"]


def test_inside_endpoints_degrade_without_the_monitor(tmp_path):
    _make_run(tmp_path, with_layers=False)
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x"), base_url="http://127.0.0.1")
    study = c.get(f"/api/runs/{STAMP}/layer-study").json()
    assert study["maps"] == [] and study["readings"] == [] and "no layer events" in study["llrd"]["reason"]
    assert c.get(f"/api/runs/{STAMP}/architecture").json()["available"] is False
    assert c.get(f"/api/runs/{STAMP}/attention").json()["available"] is False
    assert c.get(f"/api/runs/{STAMP}/histograms").json() == {
        "run_id": STAMP, "kinds": [], "data": None, "how_to_read": ""}
    assert c.get(f"/api/runs/{STAMP}/alerts").json()["alerts"] == []


@pytest.mark.parametrize("path", ["layer-study", "architecture", "attention", "histograms", "alerts"])
def test_inside_endpoints_reject_unknown_runs(client, path):
    assert client.get(f"/api/runs/99999999_999999/{path}").status_code == 404
    assert client.get(f"/api/runs/..%2f..%2fetc/{path}").status_code == 404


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


def test_built_files_are_kept_by_the_browser_and_the_page_is_not(tmp_path):
    # Vite names them after their content; index.html, which names them, is asked for every time.
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>", encoding="utf-8")
    (dist / "assets" / "a.js").write_text("1", encoding="utf-8")
    c = TestClient(create_app(tmp_path, dist=dist), base_url="http://127.0.0.1")
    assert "immutable" in c.get("/assets/a.js").headers["cache-control"]
    assert c.get("/").headers["cache-control"] == "no-cache"
    assert c.get("/runs").headers["cache-control"] == "no-cache"
    gone = c.get("/assets/old.js")                  # falls back to the page: it must not be kept as the file
    assert "app" in gone.text and gone.headers["cache-control"] == "no-cache"


def test_long_answers_travel_compressed_but_not_the_live_stream(client):
    spec = client.get("/openapi.json", headers={"Accept-Encoding": "gzip"})
    assert spec.headers["content-encoding"] == "gzip" and spec.json()["paths"]
    assert "content-encoding" not in client.get("/openapi.json", headers={"Accept-Encoding": "identity"}).headers
    with client.stream("GET", f"/api/runs/{STAMP}/stream", headers={"Accept-Encoding": "gzip"}) as live:
        assert live.headers["content-type"].startswith("text/event-stream")
        assert "content-encoding" not in live.headers


def test_api_does_not_load_torch():
    code = ("import sys, pkgutil, importlib, src.api\n"
            "for m in pkgutil.walk_packages(src.api.__path__, 'src.api.'):\n"
            "    importlib.import_module(m.name)\n"
            "print('torch' in sys.modules, 'timm' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_frontend_openapi_is_in_sync():
    # frontend/src/api/openapi.json is generated (pnpm gen:api) and committed: it must match the app.
    spec = ROOT / "frontend" / "src" / "api" / "openapi.json"
    assert json.loads(spec.read_text(encoding="utf-8")) == create_app().openapi(), \
        "run `pnpm gen:api` in frontend/"


def test_architecture_svg_escapes_quotes_in_the_model_name():
    from src.views.arch_figure import _attr
    assert _attr('x" onload="alert(1)') == "x&quot; onload=&quot;alert(1)"
    assert _attr("a<b&c") == "a&lt;b&amp;c"


def test_histograms_default_to_a_middle_block():
    from src.api.inside import _default_group
    groups = ["backbone.cls_token", "backbone.patch_embed"] + [f"backbone.blocks.{i}" for i in range(12)]
    assert _default_group(groups) == "backbone.blocks.6"
    assert _default_group(["backbone.layer1.0", "backbone.layer1.1", "head.1"]) == "backbone.layer1.1"
    assert _default_group(["a", "b"]) == "a"


# ── Auditoría de datos (fix/web-datos) ─────────────────────────────────────

def test_run_page_names_the_metric_the_table_and_verdict_use(tmp_path):
    # MedMNIST run of October: its epoch CSV has no val_auc, the table falls back to the F1.
    folder = tmp_path / "logs" / "local" / "medmnist_breast" / "single" / "vit_tiny_patch16_224"
    folder.mkdir(parents=True)
    (folder / f"train_{STAMP}.log").write_text("Iniciando entrenamiento — 2 epochs\n", encoding="utf-8")
    (folder / f"epoch_metrics_{STAMP}.csv").write_text(
        "epoch,train_loss,val_loss,train_f1,val_f1,epoch_time_s\n1,0.5,0.4,0.1,0.039,10\n"
        "2,0.4,0.3,0.1,0.05,10\n", encoding="utf-8")
    c = TestClient(create_app(tmp_path, dist=tmp_path / "no-dist"), base_url="http://127.0.0.1")
    d = c.get(f"/api/runs/{STAMP}").json()
    assert d["run"]["metric_name"] == "F1" and d["metric_name"] == "F1"
    assert d["metric_long_name"] == "F1 (macro)"
    assert d["curves"][0]["val_metric"] == pytest.approx(0.039)


def test_weight_norm_is_on_a_log_scale_like_in_the_study(client):
    by_key = {m["key"]: m for m in client.get(f"/api/runs/{STAMP}/layers").json()["metrics"]}
    assert by_key["weight_norm"]["log"] is True
    assert "weight_norm" in ls.LOG_METRICS


def test_layer_study_leaves_out_layers_without_a_value():
    # Blocks that change shape have no rel_update: a row of NaNs is not drawn, and it is said.
    def act(ep):
        mods = [{"id": f"backbone.blocks.{i}", "rel_update": 0.3 if i != 1 else None,
                 "eff_rank_frac": 0.4} for i in range(3)]
        return _ev("activations", epoch=ep, batch=1, modules=mods)
    maps = {m.key: m for m in inside.epoch_maps([act(1), act(2)])}
    m = maps["rel_update"]
    assert m.layers == ["blocks.0", "blocks.2"] and m.omitted_layers == ["blocks.1"]
    assert len(m.values) == 2 and len(m.change) == 2 and "shape" in m.omitted_note
    assert maps["eff_rank_frac"].omitted_layers == []


def test_attention_entropy_over_time_does_not_depend_on_the_nodes():
    # A Swin's nodes are its stages, its attention is per block: the map must still appear.
    from src.api.service import LAYER_METRICS as METRICS, _heatmap
    state = RunState()
    state.architecture = {"nodes": [{"id": "backbone.layers.0", "kind": "stage"}]}
    state.activations = [
        _ev("activations", epoch=1, batch=1, modules=[],
            attention=[{"id": f"backbone.layers.0.blocks.{i}", "entropy": [0.3, 0.5]}
                       for i in range(2)])]
    hm = _heatmap(next(m for m in METRICS if m.key == "entropy"), state)
    assert hm is not None and hm.y == ["layers.0.blocks.0", "layers.0.blocks.1"]


def test_alert_groups_are_shown_without_the_backbone_prefix():
    state = RunState()
    state.alerts = [_ev("alert", level="warning", code="update_ratio_out_of_range",
                        group="backbone.norm", epoch=1, batch=3)]
    d = inside.alerts_view(STAMP, state, [])
    assert d.alerts[0].group == "norm"


# ── Refuerzos de seguridad (#336) ───────────────────────────────────────────

def _dist_with_theme_script(tmp_path, code="document.documentElement.dataset.x = 1;"):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text(
        f'<html><head><script>{code}</script></head><body>'
        '<script type="module" src="/assets/a.js"></script></body></html>', encoding="utf-8")
    return dist


def test_security_headers_with_the_hash_of_the_inline_script(tmp_path):
    import base64
    import hashlib
    code = "document.documentElement.dataset.x = 1;"
    c = TestClient(create_app(tmp_path, dist=_dist_with_theme_script(tmp_path, code)),
                   base_url="http://127.0.0.1")
    digest = base64.b64encode(hashlib.sha256(code.encode()).digest()).decode()
    for path in ("/", "/api/runs", "/api/nope"):          # page, API and 404 alike
        h = c.get(path).headers
        csp = h["content-security-policy"]
        assert f"script-src 'self' 'sha256-{digest}'" in csp
        for part in ("default-src 'self'", "style-src 'self' 'unsafe-inline'",
                     "img-src 'self' data: blob:", "font-src 'self'", "object-src 'none'",
                     "base-uri 'none'", "frame-ancestors 'none'", "connect-src 'self'"):
            assert part in csp
        assert "unsafe-eval" not in csp and "script-src 'self' 'unsafe-inline'" not in csp
        assert h["x-content-type-options"] == "nosniff"
        assert h["referrer-policy"] == "no-referrer"
        assert h["x-frame-options"] == "DENY"


def test_csp_hash_follows_the_script_and_without_dist_has_none(tmp_path):
    from src.api.app import inline_script_hashes
    a = inline_script_hashes(_dist_with_theme_script(tmp_path, "var a = 1;"))
    (tmp_path / "dist" / "index.html").write_text("<script>var a = 2;</script>", encoding="utf-8")
    b = inline_script_hashes(tmp_path / "dist")
    assert len(a) == len(b) == 1 and a != b                # the module script (src) is not hashed
    assert inline_script_hashes(tmp_path / "nowhere") == []
    c = TestClient(create_app(tmp_path, dist=tmp_path / "nowhere"), base_url="http://127.0.0.1")
    assert "script-src 'self';" in c.get("/api/runs").headers["content-security-policy"]


def test_csp_hash_reads_scripts_with_an_html_parser(tmp_path):
    import base64
    import hashlib

    from src.api.app import inline_script_hashes
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text(
        '<script type="module" src="/a.js"></script><SCRIPT>var t = "<b>";</script >'
        "<script>  </script>", encoding="utf-8")
    digest = base64.b64encode(hashlib.sha256(b'var t = "<b>";').digest()).decode()
    assert inline_script_hashes(dist) == [f"'sha256-{digest}'"]   # src and blank ones skipped


def test_swagger_pages_are_gone_but_openapi_stays(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 200


_BAD_SPEC = {"family": "vit", "table": [{"stage": "x", "params": "many"}], "params": 10,
             "nodes": 3, "detail": []}


def test_malformed_architecture_spec_degrades_without_a_500(tmp_path):
    state = RunState()
    state.architecture = {"model": "m", "family": "vit", "nodes": [{"id": "a", "kind": "block"}],
                          "spec": _BAD_SPEC}
    view = inside.architecture_view(state, None, None, None)
    assert view.available and view.svg is None and view.has_spec is False
    assert "malformed" in view.note


def test_malformed_architecture_spec_through_the_route(tmp_path):
    folder = tmp_path / "logs" / "local" / "medmnist_breast" / "single" / "vit_tiny_patch16_224"
    folder.mkdir(parents=True)
    (folder / f"train_{STAMP}.log").write_text("x\n", encoding="utf-8")
    bad = _ev("architecture", model="m", family="vit", nodes=[{"id": "a", "kind": "block"}],
              spec=_BAD_SPEC)
    (folder / f"events_{STAMP}.jsonl").write_text(json.dumps(bad) + "\n", encoding="utf-8")
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x"), base_url="http://127.0.0.1")
    r = c.get(f"/api/runs/{STAMP}/architecture")
    assert r.status_code == 200 and r.json()["svg"] is None and r.json()["note"]


def test_a_spec_that_breaks_the_drawing_is_caught(monkeypatch):
    def boom(*a, **k):
        raise KeyError("stages")
    monkeypatch.setattr(inside, "render_svg", boom)
    state = RunState()
    state.architecture = {"model": "m", "family": "vit", "nodes": [{"id": "a", "kind": "block"}],
                          "spec": {"family": "vit", "table": [{"stage": "x"}]}}
    view = inside.architecture_view(state, None, None, None)
    assert view.svg is None and "malformed" in view.note


# Sellos duplicados: dos carpetas con el mismo DDMMYYYY_HHMMSS son dos runs.

def _two_runs_same_stamp(root):
    for model in ("vit_tiny_patch16_224", "vit_small_patch16_224"):
        folder = root / "logs" / "local" / "medmnist_breast" / "single" / model
        folder.mkdir(parents=True)
        (folder / f"train_{STAMP}.log").write_text("x\n", encoding="utf-8")
        lines = "\n".join(json.dumps(e) for e in _events(2, with_layers=False))
        (folder / f"events_{STAMP}.jsonl").write_text(lines + "\n", encoding="utf-8")
        (folder / f"epoch_metrics_{STAMP}.csv").write_text(
            "epoch,train_loss,val_loss,val_auc\n1,0.5,0.4,0.6\n", encoding="utf-8")


def test_duplicated_stamps_give_distinct_stable_ids_and_a_warning(tmp_path):
    _two_runs_same_stamp(tmp_path)
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x"), base_url="http://127.0.0.1")
    rows = c.get("/api/runs").json()
    ids = [r["id"] for r in rows]
    assert len(ids) == 2 and len(set(ids)) == 2
    assert all(i.startswith(STAMP + "-") and valid_run_id(i) for i in ids)
    assert all("same timestamp" in r["note"] for r in rows)
    again = TestClient(create_app(tmp_path, dist=tmp_path / "x"), base_url="http://127.0.0.1")
    assert sorted(r["id"] for r in again.get("/api/runs").json()) == sorted(ids)   # stable
    assert c.get(f"/api/runs/{STAMP}").status_code == 404        # the bare stamp is ambiguous
    # each id opens its own run, with its own artifacts
    models = {c.get(f"/api/runs/{i}").json()["run"]["model"] for i in ids}
    assert models == {"vit_tiny_patch16_224", "vit_small_patch16_224"}


def test_run_ids_accept_the_folder_tag_only_in_its_shape():
    assert valid_run_id("01122026_100000-a1b2")
    for bad in ("01122026_100000-", "01122026_100000-A1B2", "01122026_100000-a1b2c",
                "01122026_100000-../x"):
        assert not valid_run_id(bad)


def test_corrupt_nodes_do_not_break_the_caption_or_the_findings():
    state = RunState()
    state.architecture = {"model": "m", "family": "vit",
                          "nodes": [{"id": "a", "kind": "block", "params": "many"}]}
    view = inside.architecture_view(state, None, None, None)
    assert view.available and view.caption == "" and "malformed" in view.note


def test_run_detail_git_state_from_manifest(tmp_path, client):
    d = client.get(f"/api/runs/{STAMP}").json()
    assert d["git_commit"] is None and d["git_dirty"] is None            # nothing recorded: nothing shown
    folder = tmp_path / "logs" / "local" / "medmnist_breast" / "single" / "vit_tiny_patch16_224"
    manifest = {"v": 1, "type": "run_manifest", "run_id": STAMP, "dataset": "medmnist_breast",
                "env": {"git_commit": "abc1234", "git_dirty": True}}
    (folder / f"run_{STAMP}.json").write_text(json.dumps(manifest), encoding="utf-8")
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x"), base_url="http://127.0.0.1")
    d = c.get(f"/api/runs/{STAMP}").json()
    assert (d["git_commit"], d["git_dirty"]) == ("abc1234", True)
    manifest["env"].pop("git_dirty")                                      # a run from before the field
    (folder / f"run_{STAMP}.json").write_text(json.dumps(manifest), encoding="utf-8")
    c = TestClient(create_app(tmp_path, dist=tmp_path / "x2"), base_url="http://127.0.0.1")
    d = c.get(f"/api/runs/{STAMP}").json()
    assert (d["git_commit"], d["git_dirty"]) == ("abc1234", None)
